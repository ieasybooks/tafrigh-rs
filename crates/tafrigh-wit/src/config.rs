use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use crate::{AudioFormat, WitError};

/// Which Wit endpoint transcribes audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Endpoint {
    /// Transcription only (what tafrigh's JS client uses).
    #[default]
    Dictation,
    /// Transcription plus intent and entity extraction.
    Speech,
}

impl Endpoint {
    pub(crate) fn path(self) -> &'static str {
        match self {
            Self::Dictation => "dictation",
            Self::Speech => "speech",
        }
    }

    /// Longest audio per request used when [`WitConfig::max_audio`] is unset: 60s for
    /// dictation (what tafrigh's JS client sends), 20s for speech.
    pub fn default_max_audio(self) -> Duration {
        match self {
            Self::Dictation => Duration::from_mins(1),
            Self::Speech => Duration::from_secs(20),
        }
    }
}

/// Configuration for [`crate::WitRecognizer`]. Start from [`WitConfig::new`] and adjust fields.
#[derive(Clone)]
pub struct WitConfig {
    /// Client access tokens of Wit apps; all must share a language.
    pub tokens: Vec<String>,
    /// The apps' language (e.g. `"ar"`). Looked up from Wit when `None`.
    pub language: Option<String>,
    /// Endpoint that transcribes the audio.
    pub endpoint: Endpoint,
    /// Base URL of the API, e.g. a proxy or a local mock.
    pub api_url: String,
    /// API version, sent as the `v` query parameter.
    pub api_version: String,
    /// Request starts allowed per second for each token.
    pub requests_per_second: f64,
    /// Most concurrent requests per token. The default, 18, is [`Self::concurrency_for`] 1
    /// request a second with requests of up to 16 s. Fewer requests run at once while Wit or
    /// the network seems overloaded: timeouts and server errors halve the requests being sent,
    /// and successes raise the limit again.
    pub max_in_flight_per_token: usize,
    /// Attempts per chunk, including the first.
    pub max_attempts: u32,
    /// Delay before the first retry; doubles on each further retry (with jitter).
    pub retry_base_delay: Duration,
    /// Upper bound for the retry delay.
    pub retry_max_delay: Duration,
    /// Longest a request may take, upload and response included.
    pub request_timeout: Duration,
    /// Time a request may take beyond twice its audio's duration; see
    /// [`WitConfig::timeout_for`].
    pub request_timeout_base: Duration,
    /// Longest audio per request; `None` uses [`Endpoint::default_max_audio`].
    pub max_audio: Option<Duration>,
    /// Format of the audio sent to Wit.
    pub audio_format: AudioFormat,
    /// The `ffmpeg` executable that encodes [`AudioFormat::Opus`].
    pub ffmpeg: PathBuf,
}

pub(crate) fn distinct_tokens(tokens: impl IntoIterator<Item = impl Into<String>>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    tokens
        .into_iter()
        .map(|token| token.into().trim().to_owned())
        .filter(|token| !token.is_empty() && seen.insert(token.clone()))
        .collect()
}

impl WitConfig {
    /// Concurrent requests per token that keep up with `requests_per_second` when each request
    /// carries up to `request` of audio. Wit answers at about the pace of the audio, and upload
    /// and latency add about 2 s, so this is the rate times (request seconds + 2), from 1 to 64.
    pub fn concurrency_for(requests_per_second: f64, request: Duration) -> usize {
        (requests_per_second * (request.as_secs_f64() + 2.0))
            .ceil()
            .clamp(1.0, 64.0) as usize
    }

    /// Defaults for the given tokens. Blank tokens and repeats are dropped.
    pub fn new<I, S>(tokens: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            tokens: distinct_tokens(tokens),
            language: None,
            endpoint: Endpoint::default(),
            api_url: "https://api.wit.ai".into(),
            api_version: "20240304".into(),
            requests_per_second: 1.0,
            max_in_flight_per_token: 18,
            max_attempts: 5,
            retry_base_delay: Duration::from_secs(1),
            retry_max_delay: Duration::from_secs(30),
            request_timeout: Duration::from_mins(1),
            request_timeout_base: Duration::from_secs(15),
            max_audio: None,
            audio_format: AudioFormat::default(),
            ffmpeg: "ffmpeg".into(),
        }
    }

    /// Longest audio per request in effect.
    pub fn audio_limit(&self) -> Duration {
        self.max_audio
            .unwrap_or_else(|| self.endpoint.default_max_audio())
    }

    /// Timeout for a request carrying `audio`: [`Self::request_timeout_base`] plus twice the
    /// audio's duration, at most [`Self::request_timeout`]. Wit answers at about the pace of
    /// the audio, so a request far past that has stalled and is better retried.
    pub fn timeout_for(&self, audio: Duration) -> Duration {
        self.request_timeout_base
            .saturating_add(audio.saturating_mul(2))
            .min(self.request_timeout)
    }

    /// Minimum time between request starts on each token, if representable.
    pub fn request_interval(&self) -> Result<Duration, WitError> {
        Duration::try_from_secs_f64(1.0 / self.requests_per_second).map_err(|_| {
            WitError::Config("the request rate is too small to represent an interval".into())
        })
    }

    /// Checks settings before starting any requests or allocating scheduler permits.
    pub fn validate(&self) -> Result<(), WitError> {
        self.schedule().map(|_| ())
    }

    pub(crate) fn schedule(&self) -> Result<crate::scheduler::Schedule, WitError> {
        let fail = |message: &str| Err(WitError::Config(message.to_owned()));
        if self.tokens.is_empty() {
            return fail("at least one Wit client access token is required");
        }
        if !(self.requests_per_second.is_finite() && self.requests_per_second > 0.0) {
            return fail("requests per second must be positive");
        }
        let interval = self.request_interval()?;
        if self.max_in_flight_per_token == 0 || self.max_attempts == 0 {
            return fail("in-flight requests and attempts must be at least 1");
        }
        if self.audio_limit().is_zero() {
            return fail("the maximum audio per request must be positive");
        }
        crate::scheduler::Schedule::new(self.tokens.len(), self.max_in_flight_per_token, interval)
    }
}

impl fmt::Debug for WitConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WitConfig")
            .field("tokens", &format_args!("[{} redacted]", self.tokens.len()))
            .field("language", &self.language)
            .field("endpoint", &self.endpoint)
            .field("api_url", &self.api_url)
            .field("api_version", &self.api_version)
            .field("requests_per_second", &self.requests_per_second)
            .field("max_in_flight_per_token", &self.max_in_flight_per_token)
            .field("max_attempts", &self.max_attempts)
            .field("retry_base_delay", &self.retry_base_delay)
            .field("retry_max_delay", &self.retry_max_delay)
            .field("request_timeout", &self.request_timeout)
            .field("request_timeout_base", &self.request_timeout_base)
            .field("max_audio", &self.max_audio)
            .field("audio_format", &self.audio_format)
            .field("ffmpeg", &self.ffmpeg)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrency_keeps_up_with_the_request_rate() {
        let concurrency =
            |rate, seconds| WitConfig::concurrency_for(rate, Duration::from_secs(seconds));
        assert_eq!(
            concurrency(1.0, 16),
            WitConfig::new(["t"]).max_in_flight_per_token
        );
        assert_eq!(concurrency(0.5, 5), 4);
        assert_eq!(concurrency(1e-9, 5), 1);
        assert_eq!(concurrency(100.0, 60), 64);
    }

    #[test]
    fn trims_tokens_and_redacts_them() {
        let config = WitConfig::new([" secret-a ", "", "secret-b"]);
        assert_eq!(config.tokens, ["secret-a", "secret-b"]);
        let debug = format!("{config:?}");
        assert!(
            debug.contains("[2 redacted]") && !debug.contains("secret"),
            "{debug}"
        );
    }

    #[test]
    fn repeated_tokens_share_one_budget() {
        let c = WitConfig::new(["token", "other", " token ", "other", ""]);
        assert_eq!(c.tokens, ["token", "other"]);
    }

    #[test]
    fn excessive_concurrency_is_an_error() {
        let mut config = WitConfig::new(["one", "two"]);
        for limit in [usize::MAX, tokio::sync::Semaphore::MAX_PERMITS / 2 + 1] {
            config.max_in_flight_per_token = limit;
            assert!(config.validate().is_err());
        }
    }

    #[test]
    fn validates() {
        assert!(WitConfig::new(["t"]).validate().is_ok());
        assert!(WitConfig::new([""; 0]).validate().is_err());
        let mut config = WitConfig::new(["t"]);
        config.requests_per_second = 0.0;
        assert!(config.validate().is_err());
        config.requests_per_second = 1e-30;
        assert!(config.validate().is_err());
        let mut config = WitConfig::new(["t"]);
        config.endpoint = Endpoint::Speech;
        assert_eq!(config.audio_limit(), Duration::from_secs(20));
        config.max_audio = Some(Duration::ZERO);
        assert!(config.validate().is_err());
    }

    #[test]
    fn timeouts_scale_with_audio() {
        let config = WitConfig::new(["t"]);
        let timeout = |seconds| config.timeout_for(Duration::from_secs(seconds));
        assert_eq!(timeout(0), Duration::from_secs(15));
        assert_eq!(timeout(4), Duration::from_secs(23));
        assert_eq!(timeout(16), Duration::from_secs(47));
        assert_eq!(timeout(60), Duration::from_mins(1));
    }
}
