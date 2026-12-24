use std::time::Duration;

use reqwest::StatusCode;
use tafrigh::Utterance;

/// The confirmed prefix of a stream that ended with a provisional result.
/// Never include recognized speech in diagnostics.
pub struct Unfinished {
    pub(crate) confirmed: Vec<Utterance>,
    pub(crate) empty_tail: bool,
}

impl std::fmt::Debug for Unfinished {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Unfinished")
            .field("finals", &self.confirmed.len())
            .field("empty_tail", &self.empty_tail)
            .finish()
    }
}

/// Longest response body kept in [`WitError::Status`].
const MAX_BODY_CHARS: usize = 500;

/// Errors from the Wit recognizer.
///
/// As with [`tafrigh::Error`], messages leave out the underlying cause; print them with
/// [`tafrigh::ErrorChain`] to include it.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum WitError {
    /// The configuration is invalid.
    #[error("{0}")]
    Config(String),

    /// The HTTP client could not be built.
    #[error("could not create HTTP client")]
    Client(#[source] reqwest::Error),

    /// The request could not be sent or its response could not be read.
    #[error("request failed")]
    Request(#[source] reqwest::Error),

    /// Wit answered with an unsuccessful HTTP status.
    #[error("Wit returned HTTP {status}: {body}")]
    Status {
        /// HTTP status code.
        status: u16,
        /// Start of the response body.
        body: String,
        /// Delay requested by a `Retry-After` header.
        retry_after: Option<Duration>,
    },

    /// Wit returned an error object.
    #[error("Wit error {code}: {message}")]
    Api {
        /// Wit's error code, e.g. `rate-limit`.
        code: String,
        /// Wit's error message.
        message: String,
    },

    /// Audio could not be encoded for upload.
    #[error("could not encode audio as Opus with {0}")]
    Encode(String),

    /// The last transcription event was provisional. No partial text is retained.
    #[error("unexpected Wit response: stream ended before a final transcription")]
    Unfinished(Unfinished),

    /// The response could not be parsed.
    #[error("unexpected Wit response: {0}")]
    InvalidResponse(String),

    /// The apps' language could not be determined, or tokens belong to different languages.
    #[error("{0}")]
    Language(String),
}

impl WitError {
    pub(crate) fn status(status: StatusCode, body: &str, retry_after: Option<Duration>) -> Self {
        Self::Status {
            status: status.as_u16(),
            body: body.chars().take(MAX_BODY_CHARS).collect(),
            retry_after,
        }
    }

    /// Whether retrying the same request may succeed.
    pub fn is_retryable(&self) -> bool {
        self.is_overload()
            || self.is_rate_limited()
            || match self {
                Self::Unfinished(_)
                | Self::InvalidResponse(_)
                | Self::Status { status: 425, .. } => true,
                // Wit sometimes reports a dropped upload as a missing body. The `code` field
                // of a JSON error body distinguishes this case from a permanent client error.
                Self::Status {
                    status: 400, body, ..
                } => body_field(body, "code").as_deref() == Some("no-body"),
                _ => false,
            }
    }

    /// Delay the server asked for before retrying, if any.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::Status { retry_after, .. } => *retry_after,
            _ => None,
        }
    }

    /// Whether the failure suggests that Wit or the network is overloaded: timeouts, failed
    /// connections and server errors. Rate limits are handled separately.
    pub(crate) fn is_overload(&self) -> bool {
        match self {
            Self::Request(_) => true,
            Self::Status { status, .. } => matches!(status, 408 | 500..=599),
            Self::Api { code, .. } => {
                let code = code.to_ascii_lowercase();
                code.contains("timeout") || code.contains("unavailable")
            }
            _ => false,
        }
    }

    /// Whether Wit refused the request because a rate limit was reached.
    pub(crate) fn is_rate_limited(&self) -> bool {
        match self {
            Self::Status { status: 429, .. } => true,
            Self::Api { code, .. } => code.to_ascii_lowercase().contains("rate"),
            _ => false,
        }
    }

    /// Whether the rate limit is the account's, shared by all of its apps (tokens).
    pub(crate) fn is_account_limit(&self) -> bool {
        let message = match self {
            Self::Status { body, .. } => body_field(body, "error"),
            Self::Api { message, .. } => Some(message.clone()),
            _ => None,
        };
        message.is_some_and(|message| message.contains("for your account"))
    }
}

/// A string field of a JSON error body.
fn body_field(body: &str, field: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    value.get(field)?.as_str().map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(code: u16, body: &str) -> WitError {
        WitError::status(StatusCode::from_u16(code).unwrap(), body, None)
    }

    #[test]
    fn classifies_rate_limits() {
        let app = status(
            429,
            r#"{"code": "rate-limit", "error": "You have exceeded the limit of 60 requests per minute for your app"}"#,
        );
        let account = status(
            429,
            r#"{"code": "rate-limit", "error": "You have exceeded the limit of 240 requests per minute for your account"}"#,
        );
        assert!(app.is_rate_limited() && !app.is_account_limit());
        assert!(account.is_rate_limited() && account.is_account_limit());
        assert!(!status(503, "").is_rate_limited());
        assert!(!status(429, "not json").is_account_limit());
    }

    #[test]
    fn retries_only_missing_body_client_errors() {
        assert!(
            status(
                400,
                r#"{"code": "no-body", "error": "No request body provided"}"#
            )
            .is_retryable()
        );
        assert!(!status(400, r#"{"code": "bad-request"}"#).is_retryable());
        assert!(!status(400, "no-body").is_retryable());
    }

    #[test]
    fn classifies_overloads() {
        for code in [408, 500, 502, 503, 504] {
            assert!(status(code, "").is_overload(), "HTTP {code}");
        }
        let timeout = WitError::Api {
            code: "timeout".into(),
            message: "Timeout, please try again later".into(),
        };
        assert!(timeout.is_overload());
        assert!(!status(429, "").is_overload());
        assert!(!status(400, r#"{"code": "no-body"}"#).is_overload());
        assert!(!status(400, r#"{"code": "bad-request"}"#).is_overload());
        assert!(!WitError::InvalidResponse("garbled".into()).is_overload());
    }
}
