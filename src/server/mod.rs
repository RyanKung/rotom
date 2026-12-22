//! HTTP server state, router wiring, and endpoint tests.

use crate::{
    codex::{client::CodexClient, convert::normalize_model},
    config::Provider,
    error::{Error, Result},
    forward::{ForwardConfig, model_ids, resolve_model, validate_forwards},
    models::provider_for_model,
    openai::response::ModelList,
    status::StatusClient,
    token::TokenManager,
};
use axum::{
    Router,
    extract::{DefaultBodyLimit, Request},
    middleware::{self, Next},
    response::Response,
    routing::{get, post},
};
use futures_util::future::try_join_all;
use reqwest::Client;
use std::{collections::BTreeMap, net::SocketAddr, sync::Arc};
use tokio::net::TcpListener;

mod auth;
mod model_list;
/// Atomic runtime configuration reload and local control protocol.
pub mod reload;
pub use model_list::resolve_model_list_for_upstreams;
mod forward;
mod handlers;
mod status_response;
mod store;

pub use auth::authorize;

/// Default maximum HTTP request body size accepted by the local server (64 MiB).
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Shared application state used by all HTTP route handlers.
#[derive(Clone)]
pub struct AppState {
    upstreams: Arc<Vec<UpstreamState>>,
    status: Option<StatusClient>,
    forwards: Arc<BTreeMap<String, ForwardConfig>>,
    forward_http: Client,
    api_key: Option<Arc<str>>,
    models: ModelList,
    model_fallback: Option<Arc<str>>,
    small_model_fallback: Option<Arc<str>>,
    model_aliases: Arc<BTreeMap<String, String>>,
    model_windows: Arc<BTreeMap<String, u64>>,
    max_body_bytes: usize,
    responses: store::ResponseStore,
    batches: store::BatchStore,
}

#[derive(Clone)]
/// Runtime state for one authenticated upstream provider.
pub struct UpstreamState {
    /// Provider served by this upstream.
    pub provider: Provider,
    /// Token manager for this provider.
    pub token_manager: TokenManager,
    /// HTTP client for this provider.
    pub client: CodexClient,
}

impl AppState {
    /// Builds application state from the configured token manager, upstream client, and model list.
    #[must_use]
    pub fn new(
        token_manager: TokenManager,
        codex: CodexClient,
        api_key: Option<String>,
        models: ModelList,
    ) -> Self {
        Self::new_with_model_fallback(token_manager, codex, api_key, models, None)
    }

    /// Builds application state and optionally enables Anthropic model fallback.
    #[must_use]
    pub fn new_with_model_fallback(
        token_manager: TokenManager,
        codex: CodexClient,
        api_key: Option<String>,
        models: ModelList,
        model_fallback: Option<String>,
    ) -> Self {
        Self::new_multi_with_model_fallback(
            vec![UpstreamState {
                provider: codex.provider(),
                token_manager,
                client: codex,
            }],
            api_key,
            models,
            model_fallback,
        )
    }

    /// Builds application state from all configured upstream providers.
    ///
    #[must_use]
    pub fn new_multi_with_model_fallback(
        upstreams: Vec<UpstreamState>,
        api_key: Option<String>,
        models: ModelList,
        model_fallback: Option<String>,
    ) -> Self {
        Self::new_multi_with_model_fallback_and_aliases(
            upstreams,
            api_key,
            models,
            model_fallback,
            BTreeMap::new(),
        )
    }

    /// Builds application state with explicit model aliases.
    ///
    /// # Panics
    ///
    /// Panics when called with an empty upstream list.
    #[must_use]
    pub fn new_multi_with_model_fallback_and_aliases(
        upstreams: Vec<UpstreamState>,
        api_key: Option<String>,
        models: ModelList,
        model_fallback: Option<String>,
        model_aliases: BTreeMap<String, String>,
    ) -> Self {
        let status = upstreams
            .iter()
            .find(|upstream| upstream.provider == Provider::Codex)
            .or_else(|| upstreams.first())
            .map(|upstream| {
                StatusClient::new(Client::new(), upstream.client.base_url().to_owned())
            });
        Self {
            upstreams: Arc::new(upstreams),
            status,
            forwards: Arc::new(BTreeMap::new()),
            forward_http: Client::new(),
            api_key: api_key.map(Arc::from),
            models,
            model_fallback: model_fallback.map(Arc::from),
            small_model_fallback: None,
            model_aliases: Arc::new(model_aliases),
            model_windows: Arc::new(BTreeMap::new()),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            responses: store::ResponseStore::default(),
            batches: store::BatchStore::default(),
        }
    }

    /// Configures an optional fallback model specifically for lightweight Anthropic Haiku requests.
    #[must_use]
    pub fn with_small_model_fallback(mut self, small_model_fallback: Option<String>) -> Self {
        self.small_model_fallback = small_model_fallback.map(Arc::from);
        self
    }

    /// Configures optional per-model context windows advertised in `/v1/models`.
    #[must_use]
    pub fn with_model_windows(mut self, model_windows: BTreeMap<String, u64>) -> Self {
        self.model_windows = Arc::new(model_windows);
        self
    }

    /// Configures the maximum HTTP request body size in bytes.
    #[must_use]
    pub const fn with_max_body_bytes(mut self, max_body_bytes: usize) -> Self {
        self.max_body_bytes = max_body_bytes;
        self
    }

    /// Returns the configured maximum HTTP request body size in bytes.
    #[must_use]
    pub const fn max_body_bytes(&self) -> usize {
        self.max_body_bytes
    }

    /// Builds state with providers, forwards, or both.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid forwards, HTTP client setup, or no backends.
    pub fn new_multi_with_forwards(
        upstreams: Vec<UpstreamState>,
        api_key: Option<String>,
        mut models: ModelList,
        model_fallback: Option<String>,
        model_aliases: BTreeMap<String, String>,
        forwards: BTreeMap<String, ForwardConfig>,
    ) -> Result<Self> {
        validate_forwards(&forwards)?;
        if upstreams.is_empty() && forwards.is_empty() {
            return Err(Error::config(
                "no upstream providers or forwards configured",
            ));
        }
        for (name, config) in &forwards {
            let forwarded = ModelList::from_id_owners(
                model_ids(name, config)
                    .into_iter()
                    .map(|id| (id, "forward")),
            );
            for model in forwarded.data {
                if !models.data.iter().any(|listed| listed.id == model.id) {
                    models.data.push(model);
                }
            }
        }

        // Also expose alias keys that point to forward models so they appear in /v1/models
        for (alias, target) in &model_aliases {
            if resolve_model(&forwards, target).is_some()
                && !models.data.iter().any(|listed| listed.id == *alias)
            {
                models.data.push(crate::openai::response::ModelObject {
                    id: alias.clone(),
                    object: "model",
                    owned_by: "forward",
                });
            }
        }
        let mut state = Self::new_multi_with_model_fallback_and_aliases(
            upstreams,
            api_key,
            models,
            model_fallback,
            model_aliases,
        );
        // Forwarding credentials belong to the configured destination only.
        state.forward_http = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        state.forwards = Arc::new(forwards);
        Ok(state)
    }

    /// Rewrites known unsupported Anthropic model ids to the configured fallback.
    pub(crate) fn rewrite_model(&self, model: &mut String) {
        if let Some(source) = self.model_aliases.get(model) {
            source.clone_into(model);
        }
        if provider_for_model(model).is_none() || self.is_unconfigured_forward_model(model) {
            return;
        }
        let normalized = normalize_model(model);
        if self.supports_model(&normalized) || !looks_like_anthropic_model(&normalized) {
            return;
        }

        if looks_like_anthropic_small_model(&normalized)
            && let Some(small_fallback) = self.small_model_fallback.as_deref()
        {
            if self.supports_model(small_fallback) {
                tracing::warn!(
                    requested_model = %model,
                    fallback_model = %small_fallback,
                    "small model fallback applied"
                );
                small_fallback.clone_into(model);
                return;
            }
            tracing::warn!(
                requested_model = %model,
                fallback_model = %small_fallback,
                "small model fallback ignored"
            );
        }

        let Some(fallback) = self.model_fallback.as_deref() else {
            return;
        };

        if !self.supports_model(fallback) {
            tracing::warn!(
                requested_model = %model,
                fallback_model = %fallback,
                "model fallback ignored"
            );
            return;
        }

        tracing::warn!(
            requested_model = %model,
            fallback_model = %fallback,
            "model fallback applied"
        );
        fallback.clone_into(model);
    }

    fn supports_model(&self, candidate: &str) -> bool {
        let candidate = normalize_model_for_support(candidate);
        self.models
            .data
            .iter()
            .any(|model| normalize_model_for_support(&model.id) == candidate)
    }

    pub(crate) fn upstream_for_model(&self, model: &str) -> Option<&UpstreamState> {
        let inferred = provider_for_model(model)?;
        // Explicit local prefixes select their provider even when another
        // provider advertises the same upstream name without a prefix.
        let provider = if model.starts_with("openai-codex/") {
            Provider::Codex
        } else if model.starts_with("vercel/")
            || model.starts_with("kiro/")
            || model.starts_with("xai/")
            || model.starts_with("grok/")
        {
            inferred
        } else {
            self.listed_provider_for_model(model).unwrap_or(inferred)
        };
        self.upstreams
            .iter()
            .find(|upstream| upstream.provider == provider)
            .or_else(|| {
                // Legacy fallback applies only to unqualified Codex-like IDs.
                (provider == Provider::Codex && !model.starts_with("openai-codex/"))
                    .then(|| self.upstreams.first())
                    .flatten()
            })
    }

    pub(super) fn is_unconfigured_forward_model(&self, model: &str) -> bool {
        model
            .split_once('/')
            .is_some_and(|(service, _)| self.forwards.contains_key(service))
            && resolve_model(&self.forwards, model).is_none()
            && !self.has_listed_upstream_for_model(model)
    }

    pub(super) fn has_listed_upstream_for_model(&self, model: &str) -> bool {
        self.listed_provider_for_model(model)
            .and_then(|provider| self.upstream_for_provider(provider))
            .is_some()
    }

    /// Uses the advertised model owner to route configured IDs with unfamiliar names.
    fn listed_provider_for_model(&self, model: &str) -> Option<Provider> {
        let listed = self
            .models
            .data
            .iter()
            .find(|listed| listed.id == model && listed.owned_by != "forward")
            .or_else(|| {
                self.models.data.iter().find(|listed| {
                    listed.owned_by != "forward"
                        && listed
                            .id
                            .strip_prefix("anthropic/")
                            .is_some_and(|id| id == model)
                })
            })
            .or_else(|| {
                let normalized = normalize_model_for_support(model);
                self.models.data.iter().find(|listed| {
                    listed.owned_by != "forward"
                        && normalize_model_for_support(&listed.id) == normalized
                })
            })?;
        match listed.owned_by {
            "openai-codex" => Some(Provider::Codex),
            "xai" => Some(Provider::Grok),
            "kiro" => Some(Provider::Kiro),
            "vercel-ai-gateway" => Some(Provider::Vercel),
            _ => None,
        }
    }

    pub(crate) fn default_upstream(&self) -> Option<&UpstreamState> {
        self.upstreams.first()
    }

    pub(crate) fn upstream_for_provider(&self, provider: Provider) -> Option<&UpstreamState> {
        self.upstreams
            .iter()
            .find(|upstream| upstream.provider == provider)
    }
}

fn looks_like_anthropic_model(model: &str) -> bool {
    model.starts_with("claude-")
        || model.eq_ignore_ascii_case("sonnet")
        || model.eq_ignore_ascii_case("opus")
        || model.eq_ignore_ascii_case("haiku")
        || model.contains("sonnet")
        || model.contains("opus")
        || model.contains("haiku")
}

fn looks_like_anthropic_small_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower == "haiku" || lower.contains("haiku")
}

fn normalize_model_for_support(model: &str) -> String {
    let normalized = normalize_model(model);
    normalized
        .strip_prefix("xai/")
        .or_else(|| normalized.strip_prefix("grok/"))
        .or_else(|| normalized.strip_prefix("kiro/"))
        .or_else(|| normalized.strip_prefix("vercel/"))
        .or_else(|| normalized.strip_prefix("anthropic/"))
        .unwrap_or(&normalized)
        .to_owned()
}

/// Binds the local listener and serves the Axum router until shutdown.
///
/// # Errors
///
/// Returns an error when binding the socket or serving the router fails.
pub async fn serve(addr: SocketAddr, state: AppState) -> Result<()> {
    serve_all(&[addr], state).await
}

/// Binds one local listener per address and serves the Axum router until shutdown.
///
/// # Errors
///
/// Returns an error when no addresses are provided, binding any socket fails,
/// or serving any router fails.
pub async fn serve_all(addrs: &[SocketAddr], state: AppState) -> Result<()> {
    if addrs.is_empty() {
        return Err(Error::config("at least one bind address is required"));
    }

    let mut listeners = Vec::with_capacity(addrs.len());
    for addr in addrs {
        listeners.push(TcpListener::bind(addr).await?);
    }

    let servers = listeners.into_iter().map(|listener| {
        let state = state.clone();
        async move { axum::serve(listener, router(state)).await }
    });
    try_join_all(servers).await?;
    Ok(())
}

/// Builds the HTTP router for all supported endpoints.
pub fn router(state: AppState) -> Router {
    // Keep route registration centralized so the server surface stays easy to audit.
    Router::new()
        .route("/health", get(handlers::health))
        .route("/v1/auth/refresh", post(handlers::manual_refresh))
        .route("/v1/status", get(handlers::status))
        .route("/v1/models", get(handlers::models))
        .route("/v1/evaluations", post(handlers::evaluations))
        .route("/v1/responses", post(handlers::responses))
        .route("/v1/responses/compact", post(handlers::compact_response))
        .route(
            "/v1/responses/input_tokens",
            post(handlers::count_response_input_tokens),
        )
        .route(
            "/v1/responses/{response_id}",
            get(handlers::get_response).delete(handlers::delete_response),
        )
        .route(
            "/v1/responses/{response_id}/cancel",
            post(handlers::cancel_response),
        )
        .route(
            "/v1/responses/{response_id}/input_items",
            get(handlers::list_response_input_items),
        )
        .route("/v1/messages", post(handlers::messages))
        .route(
            "/v1/messages/count_tokens",
            post(handlers::count_message_tokens),
        )
        .route(
            "/v1/messages/batches",
            get(handlers::list_message_batches).post(handlers::create_message_batch),
        )
        .route(
            "/v1/messages/batches/{batch_id}",
            get(handlers::get_message_batch).delete(handlers::delete_message_batch),
        )
        .route(
            "/v1/messages/batches/{batch_id}/cancel",
            post(handlers::cancel_message_batch),
        )
        .route(
            "/v1/messages/batches/{batch_id}/results",
            get(handlers::message_batch_results),
        )
        .route("/v1/chat/completions", post(handlers::chat_completions))
        .route("/v1/images/generations", post(handlers::image_generations))
        .route("/v1/tts", get(handlers::tts_websocket).post(handlers::tts))
        .route("/v1/tts/voices", get(handlers::tts_voices))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            forward::middleware,
        ))
        .layer(DefaultBodyLimit::max(state.max_body_bytes))
        .layer(middleware::from_fn(log_request_summary))
        .with_state(state)
}

async fn log_request_summary(request: Request, next: Next) -> Response {
    let method = request.method().clone();
    let path = request.uri().path().to_owned();
    let response = next.run(request).await;
    tracing::debug!(
        %method,
        path = %path,
        status = response.status().as_u16(),
        "http_request"
    );
    response
}

#[cfg(test)]
mod tests;
