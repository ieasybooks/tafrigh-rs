//! Integration tests against a mock Wit server.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tafrigh::audio::AudioChunk;
use tafrigh::segment::silero::{SileroConfig, SileroSegmenter};
use tafrigh::{
    ChunkOptions, ChunkRecognition, ChunkRecognizer, ChunkedTranscriber, Error, OnChunkError,
    Recognition, TranscribeEvent, Transcriber,
};
use tafrigh_wit::{AudioFormat, Endpoint, WitConfig, WitError, WitRecognizer};
use wiremock::matchers::{header, method, path, query_param};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

fn config(server: &MockServer, tokens: &[&str]) -> WitConfig {
    let mut config = WitConfig::new(tokens.iter().copied());
    config.api_url = server.uri();
    config.language = Some("en".into());
    config.requests_per_second = 1000.0;
    config.retry_base_delay = Duration::from_millis(5);
    config.retry_max_delay = Duration::from_millis(20);
    // Most tests look into the uploaded WAV.
    config.audio_format = AudioFormat::Wav;
    config
}

fn chunk(samples: usize) -> AudioChunk {
    AudioChunk {
        index: 0,
        start: 1.0,
        end: 1.0 + samples as f64 / 16_000.0,
        lead_in: 0.0,
        samples: vec![7; samples],
    }
}

/// A dictation stream: one partial and one final transcription per `(text, start_ms, end_ms)`.
/// All utterance texts joined with spaces.
fn joined_text(recognition: &Recognition) -> String {
    let texts: Vec<&str> = recognition
        .utterances
        .iter()
        .map(|utterance| utterance.text.as_str())
        .collect();
    texts.join(" ")
}

fn dictation_stream(utterances: &[(&str, u64, u64)]) -> ResponseTemplate {
    let mut objects = Vec::new();
    for (text, start, end) in utterances {
        objects.push(serde_json::json!({
            "speech": {"confidence": 0.5, "tokens": []},
            "text": text.split(' ').next().unwrap(),
            "type": "PARTIAL_TRANSCRIPTION"
        }));
        objects.push(serde_json::json!({
            "is_final": true,
            "speech": {"confidence": 0.9, "tokens": [
                {"token": text, "start": start, "end": end, "confidence": 0.9}
            ]},
            "text": text,
            "type": "FINAL_TRANSCRIPTION"
        }));
    }
    let body: Vec<String> = objects.iter().map(ToString::to_string).collect();
    ResponseTemplate::new(200).set_body_string(body.join("\r\n"))
}

fn dictation(text: &str) -> ResponseTemplate {
    dictation_stream(&[(text, 0, 250)])
}

/// Splits each request's audio into two utterances (first and second half) and records
/// requests. The first utterance's text carries the PCM byte count.
struct Echo {
    seen: Arc<Mutex<Vec<(String, usize)>>>,
}

impl Respond for Echo {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let auth = request
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        assert_eq!(&request.body[..4], b"RIFF", "body must be a WAV file");
        let pcm = request.body.len() - 44;
        self.seen.lock().unwrap().push((auth, request.body.len()));
        let duration_ms = pcm as u64 / 32;
        let half = duration_ms / 2;
        let first = format!("bytes {pcm}");
        dictation_stream(&[(&first, 0, half), ("tail", half, duration_ms)])
    }
}

#[tokio::test]
async fn sends_wav_like_js_tafrigh_and_parses_utterances() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/dictation"))
        .and(query_param("v", "20240304"))
        .and(header("authorization", "Bearer token-a"))
        .and(header("content-type", "audio/wav"))
        .and(header("accept", "application/vnd.wit.20200513+json"))
        .respond_with(dictation_stream(&[
            ("hello there", 0, 250),
            ("again", 400, 700),
        ]))
        .expect(1)
        .mount(&server)
        .await;

    let recognizer = WitRecognizer::new(config(&server, &["token-a"]))
        .await
        .unwrap();
    let recognition = recognizer.recognize(&chunk(1600)).await.unwrap();
    assert_eq!(joined_text(&recognition), "hello there again");
    assert_eq!(recognition.utterances.len(), 2);
    assert!((recognition.utterances[1].words[0].end - 0.7).abs() < 1e-9);

    let body = &server.received_requests().await.unwrap()[0].body;
    assert_eq!(body.len(), 44 + 1600 * 2);
    assert_eq!(&body[..4], b"RIFF");
}

#[tokio::test]
async fn sends_ogg_opus_by_default() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/dictation"))
        .and(header("content-type", "audio/opus"))
        .respond_with(dictation("opus"))
        .expect(1)
        .mount(&server)
        .await;
    let mut config = config(&server, &["t"]);
    config.audio_format = AudioFormat::default();
    let recognizer = WitRecognizer::new(config).await.unwrap();
    let recognition = recognizer.recognize(&chunk(16_000)).await.unwrap();
    assert_eq!(joined_text(&recognition), "opus");

    let body = &server.received_requests().await.unwrap()[0].body;
    assert_eq!(&body[..4], b"OggS");
    assert!(body.windows(8).any(|window| window == b"OpusHead"));
    assert!(body.len() < 16_000 * 2 / 4, "{} bytes", body.len());
}

#[tokio::test]
async fn opus_needs_an_ffmpeg_that_can_encode_it() {
    let server = MockServer::start().await;
    let mut config = config(&server, &["t"]);
    config.ffmpeg = "/nonexistent/ffmpeg".into();
    // WAV does not use ffmpeg.
    assert!(WitRecognizer::new(config.clone()).await.is_ok());
    config.audio_format = AudioFormat::Opus;
    let err = WitRecognizer::new(config).await.unwrap_err();
    assert!(matches!(err, WitError::Encode(_)), "{err:?}");
    // Checked before any request.
    assert_eq!(server.received_requests().await.unwrap().len(), 0);
}

#[tokio::test]
async fn retries_rate_limits_and_server_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "0"))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(502))
        .up_to_n_times(1)
        .with_priority(2)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(dictation("finally"))
        .with_priority(3)
        .mount(&server)
        .await;

    let recognizer = WitRecognizer::new(config(&server, &["t"])).await.unwrap();
    let recognition = recognizer.recognize(&chunk(160)).await.unwrap();
    assert_eq!(joined_text(&recognition), "finally");
    assert_eq!(server.received_requests().await.unwrap().len(), 3);
}

/// Refuses the first request with `Retry-After: 1` and records when each request arrives.
struct RetryAfterOnce {
    arrivals: Arc<Mutex<Vec<std::time::Instant>>>,
}

impl Respond for RetryAfterOnce {
    fn respond(&self, _request: &Request) -> ResponseTemplate {
        let mut arrivals = self.arrivals.lock().unwrap();
        arrivals.push(std::time::Instant::now());
        if arrivals.len() == 1 {
            ResponseTemplate::new(429).insert_header("retry-after", "1")
        } else {
            dictation("ok")
        }
    }
}

#[tokio::test]
async fn retry_after_holds_requests_already_waiting() {
    let server = MockServer::start().await;
    let arrivals = Arc::new(Mutex::new(Vec::new()));
    Mock::given(method("POST"))
        .respond_with(RetryAfterOnce {
            arrivals: arrivals.clone(),
        })
        .mount(&server)
        .await;
    let mut config = config(&server, &["t"]);
    config.requests_per_second = 4.0;
    config.max_in_flight_per_token = 4;
    let recognizer = WitRecognizer::new(config).await.unwrap();
    let chunk = chunk(160);
    // Four requests book starts 250ms apart; the first is told to wait a second.
    let results = futures::future::join_all((0..4).map(|_| recognizer.recognize(&chunk))).await;
    assert!(results.iter().all(Result::is_ok));
    let arrivals = arrivals.lock().unwrap();
    assert_eq!(arrivals.len(), 5);
    for later in &arrivals[1..] {
        let after = *later - arrivals[0];
        assert!(
            after >= Duration::from_millis(950),
            "sent {after:?} after the 429"
        );
    }
}

/// Answers the first `failures` requests with HTTP 503 at once, and later ones with a
/// dictation after `delay`; records when the later ones arrive.
struct OverloadedFirst {
    failures: usize,
    delay: Duration,
    seen: AtomicUsize,
    arrivals: Arc<Mutex<Vec<std::time::Instant>>>,
}

impl Respond for OverloadedFirst {
    fn respond(&self, _request: &Request) -> ResponseTemplate {
        if self.seen.fetch_add(1, Ordering::SeqCst) < self.failures {
            return ResponseTemplate::new(503);
        }
        self.arrivals
            .lock()
            .unwrap()
            .push(std::time::Instant::now());
        dictation("ok").set_delay(self.delay)
    }
}

#[tokio::test]
async fn overloads_send_fewer_requests_at_once() {
    let server = MockServer::start().await;
    let arrivals = Arc::new(Mutex::new(Vec::new()));
    let delay = Duration::from_millis(200);
    Mock::given(method("POST"))
        .respond_with(OverloadedFirst {
            failures: 8,
            delay,
            seen: AtomicUsize::new(0),
            arrivals: arrivals.clone(),
        })
        .mount(&server)
        .await;
    let mut config = config(&server, &["t"]);
    config.max_in_flight_per_token = 8;
    let recognizer = WitRecognizer::new(config).await.unwrap();
    let chunk = chunk(160);
    // All eight first attempts fail; their retries may use at most half of the eight.
    let results = futures::future::join_all((0..8).map(|_| recognizer.recognize(&chunk))).await;
    assert!(results.iter().all(Result::is_ok));
    let arrivals = arrivals.lock().unwrap();
    assert_eq!(arrivals.len(), 8);
    // A request is in flight for at least `delay` after it arrives.
    let most_at_once = arrivals
        .iter()
        .map(|&start| {
            arrivals
                .iter()
                .filter(|&&other| other >= start && other < start + delay)
                .count()
        })
        .max()
        .unwrap();
    assert!(most_at_once <= 4, "{most_at_once} requests at once");
}

fn rate_limit(scope: &str) -> ResponseTemplate {
    ResponseTemplate::new(429).set_body_string(
        serde_json::json!({
            "code": "rate-limit",
            "error": format!("You have exceeded the limit of 60 requests per minute for your {scope}")
        })
        .to_string(),
    )
}

#[tokio::test]
async fn rate_limits_do_not_use_up_attempts() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(rate_limit("app"))
        .up_to_n_times(2)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(rate_limit("account"))
        .up_to_n_times(2)
        .with_priority(2)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(dictation("patience"))
        .with_priority(3)
        .mount(&server)
        .await;
    let mut config = config(&server, &["a", "b"]);
    config.max_attempts = 1;
    let recognizer = WitRecognizer::new(config).await.unwrap();
    let recognition = recognizer.recognize(&chunk(160)).await.unwrap();
    assert_eq!(joined_text(&recognition), "patience");
    assert_eq!(server.received_requests().await.unwrap().len(), 5);
}

#[tokio::test]
async fn endless_rate_limits_eventually_fail() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(rate_limit("app"))
        .expect(31)
        .mount(&server)
        .await;
    let mut config = config(&server, &["t"]);
    config.max_attempts = 1;
    config.retry_max_delay = Duration::from_millis(5);
    let recognizer = WitRecognizer::new(config).await.unwrap();
    let err = recognizer.recognize(&chunk(160)).await.unwrap_err();
    assert!(err.to_string().contains("429"), "{err}");
}

#[tokio::test]
async fn retries_missing_body_responses() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(400)
                .set_body_string(r#"{"code": "no-body", "error": "No request body provided"}"#),
        )
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(dictation("arrived"))
        .with_priority(2)
        .mount(&server)
        .await;

    let recognizer = WitRecognizer::new(config(&server, &["t"])).await.unwrap();
    let recognition = recognizer.recognize(&chunk(160)).await.unwrap();
    assert_eq!(joined_text(&recognition), "arrived");
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
}

#[tokio::test]
async fn stalled_requests_time_out_by_audio_length() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(dictation("stalled").set_delay(Duration::from_secs(5)))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(dictation("prompt"))
        .with_priority(2)
        .mount(&server)
        .await;

    let mut config = config(&server, &["t"]);
    // 0.1s of audio: the request may take 0.2s plus twice that, far below the 60s cap.
    config.request_timeout_base = Duration::from_millis(200);
    let recognizer = WitRecognizer::new(config).await.unwrap();
    let started = std::time::Instant::now();
    let recognition = recognizer.recognize(&chunk(1600)).await.unwrap();
    assert_eq!(joined_text(&recognition), "prompt");
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
}

#[tokio::test]
async fn gives_up_after_max_attempts() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(503))
        .expect(3)
        .mount(&server)
        .await;
    let mut config = config(&server, &["t"]);
    config.max_attempts = 3;
    let recognizer = WitRecognizer::new(config).await.unwrap();
    let err = recognizer.recognize(&chunk(160)).await.unwrap_err();
    assert!(err.to_string().contains("503"), "{err}");
}

#[tokio::test]
async fn does_not_retry_client_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401).set_body_string("bad token"))
        .expect(1)
        .mount(&server)
        .await;
    let recognizer = WitRecognizer::new(config(&server, &["t"])).await.unwrap();
    let err = recognizer.recognize(&chunk(160)).await.unwrap_err();
    assert!(err.to_string().contains("401"), "{err}");
}

#[tokio::test]
async fn normalizes_arabic_question_marks() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(dictation("ما هذا?"))
        .mount(&server)
        .await;
    let mut config = config(&server, &["t"]);
    config.language = Some("ar".into());
    let recognizer = WitRecognizer::new(config).await.unwrap();
    let recognition = recognizer.recognize(&chunk(160)).await.unwrap();
    assert_eq!(recognition.utterances[0].text, "ما هذا؟");
    assert_eq!(recognition.utterances[0].words[0].text, "ما هذا؟");
}

#[tokio::test]
async fn detects_language_and_rejects_mixed_apps() {
    let server = MockServer::start().await;
    for (token, lang) in [("ar-1", "ar"), ("ar-2", "ar"), ("en-1", "en")] {
        Mock::given(method("GET"))
            .and(path("/apps"))
            .and(header("authorization", format!("Bearer {token}").as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {"name": "other", "lang": "fr"},
                {"name": "mine", "lang": lang, "is_app_for_token": true}
            ])))
            .mount(&server)
            .await;
    }
    let mut same = config(&server, &["ar-1", "ar-2"]);
    same.language = None;
    assert_eq!(WitRecognizer::new(same).await.unwrap().language(), "ar");

    let mut mixed = config(&server, &["ar-1", "en-1"]);
    mixed.language = None;
    let err = WitRecognizer::new(mixed).await.unwrap_err();
    assert!(err.to_string().contains("same language"), "{err}");
}

// ---- Full pipeline: real speech → Silero → Wit mock ---------------------------------------

/// Writes the 11s speech fixture as a WAV file and returns its path.
fn wav_fixture() -> tempfile::TempPath {
    let pcm = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tafrigh/tests/fixtures/short.s16le"
    ))
    .unwrap();
    let chunk = AudioChunk {
        index: 0,
        start: 0.0,
        end: 0.0,
        lead_in: 0.0,
        samples: pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| i16::from_le_bytes(b))
            .collect(),
    };
    let path = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .unwrap()
        .into_temp_path();
    std::fs::write(&path, chunk.wav_bytes()).unwrap();
    path
}

/// Spans the Python reference produces for the fixture with a 60 ms speech pad.
const EXPECTED_SPANS: [(usize, usize); 4] = [
    (4_672, 36_800),
    (51_776, 71_616),
    (85_568, 123_328),
    (130_112, 176_000),
];

async fn transcriber(server: &MockServer, options: ChunkOptions) -> ChunkedTranscriber {
    let recognizer = WitRecognizer::new(config(server, &["a", "b"]))
        .await
        .unwrap();
    // The expected spans below come from Silero's own 0.5 threshold.
    let config = SileroConfig {
        threshold: 0.5,
        speech_pad: Duration::from_millis(60),
        ..SileroConfig::default()
    };
    let segmenter = SileroSegmenter::new(config).unwrap();
    ChunkedTranscriber::new(segmenter, recognizer, options).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn transcribes_real_audio_through_silero_and_wit() {
    let server = MockServer::start().await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    Mock::given(method("POST"))
        .respond_with(Echo { seen: seen.clone() })
        .mount(&server)
        .await;

    let options = ChunkOptions {
        padding: None,
        ..ChunkOptions::default()
    };
    let transcriber = transcriber(&server, options).await;
    let events = Mutex::new(Vec::new());
    let segments = transcriber
        .transcribe(&wav_fixture(), &|e: TranscribeEvent| {
            events.lock().unwrap().push(e);
        })
        .await
        .unwrap();

    // Each chunk's two utterances become two segments, bounded by their words.
    assert_eq!(segments.len(), 2 * EXPECTED_SPANS.len());
    for (pair, (start, end)) in segments.chunks(2).zip(EXPECTED_SPANS) {
        let (start, end) = (start as f64 / 16_000.0, end as f64 / 16_000.0);
        let middle = start + ((end - start) * 1000.0 / 2.0).floor() / 1000.0;
        assert!((pair[0].start - start).abs() < 1e-3, "{pair:?}");
        assert!((pair[0].end - middle).abs() < 2e-3, "{pair:?}");
        assert!((pair[1].start - middle).abs() < 2e-3, "{pair:?}");
        assert!((pair[1].end - end).abs() < 2e-3, "{pair:?}");
        let pcm_bytes = ((end - start) * 32_000.0).round() as usize;
        assert_eq!(pair[0].text, format!("bytes {pcm_bytes}"));
        assert_eq!(pair[1].text, "tail");
    }
    // Requests were spread over both tokens.
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 4);
    assert!(seen.iter().any(|(auth, _)| auth == "Bearer a"));
    assert!(seen.iter().any(|(auth, _)| auth == "Bearer b"));

    let events = events.lock().unwrap();
    assert!(
        matches!(events[0], TranscribeEvent::Started { duration: Some(d) } if (d - 11.0).abs() < 0.01)
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, TranscribeEvent::Segmented { chunks: 4 }))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn merges_chunks_and_pads_with_lead_in() {
    let server = MockServer::start().await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    Mock::given(method("POST"))
        .respond_with(Echo { seen: seen.clone() })
        .mount(&server)
        .await;

    let options = ChunkOptions {
        merge: true,
        padding: Some(tafrigh::audio::Padding::white_noise(
            Duration::from_secs(1),
            -30.0,
        )),
        ..ChunkOptions::default()
    };
    let segments = transcriber(&server, options)
        .await
        .transcribe(&wav_fixture(), &tafrigh::NoProgress)
        .await
        .unwrap();

    // The whole 11s clip fits in one 15s chunk: one request, two utterances.
    assert_eq!(seen.lock().unwrap().len(), 1);
    let expected_bytes = 44 + (176_000 - 4672 + 2 * 16_000) * 2;
    assert_eq!(seen.lock().unwrap()[0].1, expected_bytes);
    assert_eq!(segments.len(), 2);
    // Word times inside the 1s lead-in/tail padding are clamped onto the speech.
    assert!((segments[0].start - 4672.0 / 16_000.0).abs() < 1e-9);
    assert!((segments[1].end - 176_000.0 / 16_000.0).abs() < 1e-9);
}

/// Hears only the first third of each request's audio (padding included), like Wit stopping
/// early. The text carries the PCM byte count.
struct FirstThird {
    seen: Arc<Mutex<Vec<usize>>>,
}

impl Respond for FirstThird {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let pcm = request.body.len() - 44;
        self.seen.lock().unwrap().push(pcm);
        let third_ms = pcm as u64 / 32 / 3;
        dictation_stream(&[(&format!("bytes {pcm}"), 0, third_ms)])
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn resends_speech_the_recognizer_skipped() {
    let server = MockServer::start().await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    Mock::given(method("POST"))
        .respond_with(FirstThird { seen: seen.clone() })
        .mount(&server)
        .await;

    // With 0.5s padding, the words leave 1.5s, 1.0s, 1.7s and 2.1s of the four chunks
    // uncovered: all but the second reach 1.2s and go out again.
    let options = ChunkOptions {
        resend_gaps: Some(Duration::from_millis(1200)),
        ..ChunkOptions::default()
    };
    let segments = transcriber(&server, options)
        .await
        .transcribe(&wav_fixture(), &tafrigh::NoProgress)
        .await
        .unwrap();

    assert_eq!(seen.lock().unwrap().len(), 4 + 3);
    assert_eq!(segments.len(), 7);
    assert!(
        segments.windows(2).all(|w| w[0].start <= w[1].start),
        "{segments:?}"
    );
    let texts: Vec<&str> = segments.iter().map(|s| s.text.as_str()).collect();
    for (resent, original) in [(1, 0), (4, 3), (6, 5)] {
        // A resend starts where the chunk's words stopped and carries less audio.
        assert!(
            (segments[resent].start - segments[original].end).abs() < 2e-3,
            "{segments:?}"
        );
        let bytes = |i: usize| {
            texts[i]
                .trim_start_matches("bytes ")
                .parse::<usize>()
                .unwrap()
        };
        assert!(bytes(resent) < bytes(original), "{texts:?}");
    }
    // Resent stretches end where their chunk's speech ends.
    for (resent, (_, end)) in [
        (1, EXPECTED_SPANS[0]),
        (4, EXPECTED_SPANS[2]),
        (6, EXPECTED_SPANS[3]),
    ] {
        let words_end = segments[resent].end;
        assert!(words_end <= end as f64 / 16_000.0 + 1e-9, "{segments:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn chunk_failures_abort_or_skip() {
    let server = MockServer::start().await;
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    Mock::given(method("POST"))
        .respond_with(move |_: &Request| {
            // The second request fails permanently.
            if counter.fetch_add(1, Ordering::SeqCst) == 1 {
                ResponseTemplate::new(400)
            } else {
                dictation("ok")
            }
        })
        .mount(&server)
        .await;

    let one_at_a_time = ChunkOptions {
        max_in_flight: Some(1),
        // Each reply covers 0.25s; resends would shift which request fails.
        ..ChunkOptions::default()
    };
    let err = transcriber(&server, one_at_a_time.clone())
        .await
        .transcribe(&wav_fixture(), &tafrigh::NoProgress)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Recognition { index: 1, .. }), "{err}");

    calls.store(0, Ordering::SeqCst);
    let skipped = Mutex::new(Vec::new());
    let segments = transcriber(
        &server,
        ChunkOptions {
            on_error: OnChunkError::Skip,
            ..one_at_a_time
        },
    )
    .await
    .transcribe(&wav_fixture(), &|e: TranscribeEvent| {
        if let TranscribeEvent::ChunkSkipped { index, .. } = e {
            skipped.lock().unwrap().push(index);
        }
    })
    .await
    .unwrap();
    assert_eq!(segments.len(), 3);
    assert_eq!(*skipped.lock().unwrap(), vec![1]);
}

#[tokio::test]
async fn audio_limits_depend_on_the_endpoint() {
    let server = MockServer::start().await;
    let options = |max_chunk| ChunkOptions {
        max_chunk,
        padding: Some(tafrigh::audio::Padding::silence(Duration::from_secs(1))),
        ..ChunkOptions::default()
    };
    let build = |config: WitConfig, seconds| async move {
        let max_chunk = Duration::from_secs(seconds);
        let recognizer = WitRecognizer::new(config).await.unwrap();
        let segmenter = tafrigh::segment::FixedWindows::new(max_chunk).unwrap();
        ChunkedTranscriber::new(segmenter, recognizer, options(max_chunk))
    };

    // Dictation: up to 60s per request.
    assert!(build(config(&server, &["t"]), 58).await.is_ok());
    let err = build(config(&server, &["t"]), 59).await.err().unwrap();
    assert!(err.to_string().contains("60s limit"), "{err}");

    // Speech: up to 20s per request.
    let mut speech = config(&server, &["t"]);
    speech.endpoint = Endpoint::Speech;
    let err = build(speech, 19).await.err().unwrap();
    assert!(err.to_string().contains("20s limit"), "{err}");
}

fn partial() -> ResponseTemplate {
    ResponseTemplate::new(200)
        .set_body_string(r#"{"type":"PARTIAL_TRANSCRIPTION","text":"never publish"}"#)
}

async fn replies(responses: Vec<ResponseTemplate>) -> MockServer {
    let server = MockServer::start().await;
    let index = AtomicUsize::new(0);
    Mock::given(method("POST"))
        .respond_with(move |_: &Request| {
            responses
                .get(index.fetch_add(1, Ordering::SeqCst))
                .cloned()
                .unwrap_or_else(|| ResponseTemplate::new(418))
        })
        .mount(&server)
        .await;
    server
}

#[tokio::test]
async fn recovery_keeps_finals_and_sends_only_the_padded_tail_as_wav() {
    let unfinished = concat!(
        r#"{"type":"FINAL_TRANSCRIPTION","text":"first","speech":{"tokens":[{"token":"first","start":500,"end":1500}]}}"#,
        r#"{"type":"PARTIAL_TRANSCRIPTION","text":"never publish"}"#
    );
    let server = replies(vec![
        ResponseTemplate::new(200).set_body_string(unfinished),
        dictation("last"),
    ])
    .await;
    let mut cfg = config(&server, &["t"]);
    cfg.audio_format = AudioFormat::Opus;
    let wit = WitRecognizer::new(cfg).await.unwrap();
    let mut input = chunk(4 * 16000);
    input.samples[..8000].fill(1);
    input.samples[8000..24000].fill(2);
    input.samples[56000..].fill(3);
    input.lead_in = 0.5;
    input.end = 4.0;
    let ChunkRecognition::Recovered(parts) = wit.recognize_parts(&input).await.unwrap() else {
        panic!("expected recovery")
    };
    assert_eq!(parts.len(), 2);
    assert_eq!((parts[0].start, parts[0].end), (1.0, 2.0));
    assert_eq!((parts[1].start, parts[1].end), (2.0, 4.0));
    assert_eq!(joined_text(parts[0].recognition.as_ref().unwrap()), "first");
    assert_eq!(joined_text(parts[1].recognition.as_ref().unwrap()), "last");
    let calls = server.received_requests().await.unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].headers["content-type"], "audio/opus");
    assert_eq!(&calls[0].body[..4], b"OggS");
    assert_eq!(calls[1].headers["content-type"], "audio/wav");
    assert_eq!(&calls[1].body[..4], b"RIFF");
    assert_eq!(calls[1].body.len(), 44 + 3 * 32000);
    input.samples.drain(8000..24000);
    assert_eq!(calls[1].body, input.wav_bytes());
}

#[tokio::test]
async fn recovery_bisects_once_and_reserves_the_last_attempt_for_the_right_side() {
    let server = replies(vec![
        partial(),
        partial(),
        partial(),
        partial(),
        dictation("right"),
    ])
    .await;
    let wit = WitRecognizer::new(config(&server, &["t"])).await.unwrap();
    let ChunkRecognition::Recovered(parts) = wit.recognize_parts(&chunk(4 * 16000)).await.unwrap()
    else {
        panic!("expected recovery")
    };
    let calls = server.received_requests().await.unwrap();
    assert_eq!(
        calls
            .iter()
            .map(|r| (r.body.len() - 44) / 32000)
            .collect::<Vec<_>>(),
        [4, 4, 2, 2, 2]
    );
    assert_eq!(parts.len(), 2);
    assert_eq!((parts[0].start, parts[0].end), (1.0, 3.0));
    assert!(parts[0].recognition.is_none());
    assert_eq!((parts[1].start, parts[1].end), (3.0, 5.0));
    assert_eq!(joined_text(parts[1].recognition.as_ref().unwrap()), "right");
}

#[tokio::test]
async fn recovery_never_swallows_systemic_errors_or_malformed_responses() {
    for failure in [
        ResponseTemplate::new(403),
        ResponseTemplate::new(503),
        ResponseTemplate::new(200).set_body_string("{"),
    ] {
        let server = replies(vec![partial(), failure]).await;
        let mut cfg = config(&server, &["t"]);
        cfg.max_attempts = 2;
        let wit = WitRecognizer::new(cfg).await.unwrap();
        wit.recognize_parts(&chunk(16000)).await.unwrap_err();
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }
}

#[tokio::test]
async fn recovery_distinguishes_silence_from_unfinished_audio_and_honors_rate_limits() {
    let empty =
        ResponseTemplate::new(200).set_body_string(r#"{"type":"FINAL_TRANSCRIPTION","text":""}"#);
    let server = replies(vec![
        empty.clone(),
        ResponseTemplate::new(429).insert_header("retry-after", "0"),
        partial(),
        empty,
    ])
    .await;
    let mut cfg = config(&server, &["t"]);
    cfg.max_attempts = 2;
    let wit = WitRecognizer::new(cfg).await.unwrap();
    let input = chunk(16000);
    let ChunkRecognition::Complete(silent) = wit.recognize_parts(&input).await.unwrap() else {
        panic!("expected silence")
    };
    assert_eq!(silent.utterances, []);
    let ChunkRecognition::Recovered(missing) = wit.recognize_parts(&input).await.unwrap() else {
        panic!("expected recovery")
    };
    assert!(missing[0].recognition.is_none());
    assert_eq!(server.received_requests().await.unwrap().len(), 4);
}

#[tokio::test]
async fn recovery_does_not_change_strict_recognition() {
    let server = replies(vec![partial(); 5]).await;
    let wit = WitRecognizer::new(config(&server, &["t"])).await.unwrap();
    let err = wit.recognize(&chunk(4 * 16000)).await.unwrap_err();
    assert!(matches!(
        err.downcast_ref::<WitError>(),
        Some(WitError::Unfinished(_))
    ));
    let calls = server.received_requests().await.unwrap();
    assert_eq!(calls.len(), 5);
    assert!(calls.iter().all(|r| r.body == calls[0].body));
}

#[tokio::test]
async fn failed_gap_resend_splits_the_parent_once_and_reports_the_missing_range() {
    let reply = ResponseTemplate::new(200).set_body_json(serde_json::json!({
        "type": "FINAL_TRANSCRIPTION", "text": "before after",
        "speech": { "tokens": [
            {"token": "before", "start": 0, "end": 1000},
            {"token": "after", "start": 9000, "end": 11000}
        ] }
    }));
    let server = replies(vec![reply, partial()]).await;
    let mut cfg = config(&server, &["t"]);
    cfg.max_attempts = 1;
    let wit = Arc::new(WitRecognizer::new(cfg).await.unwrap());
    let engine = ChunkedTranscriber::new(
        tafrigh::segment::FixedWindows::new(Duration::from_secs(11)).unwrap(),
        wit,
        ChunkOptions {
            padding: None,
            resend_gaps: Some(Duration::from_secs(1)),
            ..Default::default()
        },
    )
    .unwrap();
    let events = Mutex::new(Vec::new());
    let transcript = engine
        .transcribe_with_gaps(&wav_fixture(), &|event| events.lock().unwrap().push(event))
        .await
        .unwrap();
    assert_eq!(
        transcript
            .segments
            .iter()
            .map(|s| (&*s.text, s.start, s.end))
            .collect::<Vec<_>>(),
        [("before", 0.0, 1.0), ("after", 9.0, 11.0)]
    );
    assert_eq!(
        transcript.gaps,
        [tafrigh::RecognitionGap {
            index: 0,
            start: 1.0,
            end: 9.0,
            resend: true
        }]
    );
    assert_eq!(transcript.speech_duration, Duration::from_secs(11));
    assert_eq!(transcript.unresolved_duration, Duration::from_secs(8));
    let events = events.lock().unwrap();
    let order = events
        .iter()
        .filter_map(|event| match event {
            TranscribeEvent::ChunkRecognized { .. } => Some("parent"),
            TranscribeEvent::Unresolved(gap) if gap.resend => Some("resend"),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(order, ["parent", "resend"]);
}

#[tokio::test]
async fn recovered_prefix_still_reports_internal_holes_without_fresh_attempts() {
    let unfinished = ResponseTemplate::new(200).set_body_string(concat!(
        r#"{"type":"FINAL_TRANSCRIPTION","text":"before after","speech":{"tokens":["#,
        r#"{"token":"before","start":0,"end":1000},{"token":"after","start":9000,"end":10000}]}}"#,
        r#"{"type":"PARTIAL_TRANSCRIPTION","text":"never publish"}"#
    ));
    let server = replies(vec![
        unfinished.clone(),
        dictation_stream(&[("tail", 0, 1000)]),
        unfinished,
        partial(),
    ])
    .await;
    let mut cfg = config(&server, &["t"]);
    cfg.max_attempts = 2;
    let engine = ChunkedTranscriber::new(
        tafrigh::segment::FixedWindows::new(Duration::from_secs(11)).unwrap(),
        WitRecognizer::new(cfg).await.unwrap(),
        ChunkOptions {
            padding: None,
            resend_gaps: Some(Duration::from_secs(1)),
            ..Default::default()
        },
    )
    .unwrap();
    let events = Mutex::new(Vec::new());
    let transcript = engine
        .transcribe_with_gaps(&wav_fixture(), &|event| events.lock().unwrap().push(event))
        .await
        .unwrap();
    assert_eq!(
        transcript
            .segments
            .iter()
            .map(|s| (&*s.text, s.start, s.end))
            .collect::<Vec<_>>(),
        [
            ("before", 0.0, 1.0),
            ("after", 9.0, 10.0),
            ("tail", 10.0, 11.0)
        ]
    );
    assert_eq!(
        transcript.gaps,
        [tafrigh::RecognitionGap {
            index: 0,
            start: 1.0,
            end: 9.0,
            resend: false
        }]
    );
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
    events.lock().unwrap().clear();
    let transcript = engine
        .transcribe_with_gaps(&wav_fixture(), &|event| events.lock().unwrap().push(event))
        .await
        .unwrap();
    assert_eq!(transcript.unresolved_duration, Duration::from_secs(9));
    assert_eq!(server.received_requests().await.unwrap().len(), 4);
    let order = events
        .lock()
        .unwrap()
        .iter()
        .filter_map(|event| match event {
            TranscribeEvent::Unresolved(gap) => Some((gap.start, gap.end)),
            TranscribeEvent::ChunkRecognized { start, end, .. } => Some((*start, *end)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(order, [(1., 9.), (10., 11.), (0., 11.)]);
}

#[tokio::test]
async fn malformed_timings_do_not_duplicate_words_and_bad_events_are_fatal() {
    let server = replies(vec![
        ResponseTemplate::new(200).set_body_string(concat!(
            r#"{"type":"FINAL_TRANSCRIPTION","text":"one two","speech":{"tokens":["#,
            r#"{"token":"one","start":0,"end":200},{"token":"two","start":200}]}}"#,
            r#"{"type":"PARTIAL_TRANSCRIPTION","text":"never publish"}"#
        )),
        dictation("one two three"),
        ResponseTemplate::new(200).set_body_string(
            r#"{"type":"FINAL_TRANSCRIPTION","text":"valid"}{"type":"PARTIAL_TRANSCRIPTION"}"#,
        ),
        ResponseTemplate::new(200).set_body_string(r#"{"type":"FINAL_TRANSCRIPTION","text":null}"#),
    ])
    .await;
    let mut cfg = config(&server, &["t"]);
    cfg.max_attempts = 2;
    let wit = WitRecognizer::new(cfg).await.unwrap();
    let input = chunk(16000);
    let ChunkRecognition::Recovered(parts) = wit.recognize_parts(&input).await.unwrap() else {
        panic!("expected retry")
    };
    assert_eq!(parts.len(), 1);
    assert_eq!(
        joined_text(parts[0].recognition.as_ref().unwrap()),
        "one two three"
    );
    let err = wit.recognize_parts(&input).await.unwrap_err();
    assert!(matches!(
        err.downcast_ref::<WitError>(),
        Some(WitError::InvalidResponse(_))
    ));
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[0].body, requests[1].body);
}

#[tokio::test]
async fn isolated_failures_keep_other_chunks_in_source_order() {
    for (index, start, end) in [(0, 0.0, 4.0), (1, 4.0, 8.0), (2, 8.0, 11.0)] {
        let mut responses = vec![dictation("first"), dictation("second"), dictation("third")];
        responses[index] = partial();
        let server = replies(responses).await;
        let mut cfg = config(&server, &["t"]);
        cfg.max_attempts = 1;
        let engine = ChunkedTranscriber::new(
            tafrigh::segment::FixedWindows::new(Duration::from_secs(4)).unwrap(),
            WitRecognizer::new(cfg).await.unwrap(),
            ChunkOptions {
                padding: None,
                max_in_flight: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        let transcript = engine
            .transcribe_with_gaps(&wav_fixture(), &tafrigh::NoProgress)
            .await
            .unwrap();
        assert_eq!(
            transcript.gaps,
            [tafrigh::RecognitionGap {
                index,
                start,
                end,
                resend: false
            }]
        );
        assert_eq!(
            transcript.unresolved_duration,
            Duration::from_secs_f64(end - start)
        );
        let mut expected = vec!["first", "second", "third"];
        expected.remove(index);
        assert_eq!(
            transcript
                .segments
                .iter()
                .map(|s| &*s.text)
                .collect::<Vec<_>>(),
            expected
        );
    }
}

#[tokio::test]
async fn dropping_recovery_during_backoff_releases_the_request_slot() {
    let server = replies(vec![partial(), dictation("next")]).await;
    let mut cfg = config(&server, &["t"]);
    cfg.retry_base_delay = Duration::from_secs(60);
    cfg.retry_max_delay = cfg.retry_base_delay;
    cfg.max_in_flight_per_token = 1;
    let wit = Arc::new(WitRecognizer::new(cfg).await.unwrap());
    let task = tokio::spawn({
        let wit = wit.clone();
        async move { wit.recognize_parts(&chunk(16000)).await }
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        while server.received_requests().await.unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    let next = tokio::time::timeout(Duration::from_secs(5), wit.recognize(&chunk(16000)))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(joined_text(&next), "next");
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
}

#[tokio::test]
async fn short_recovery_of_a_resend_leaves_an_explicit_gap_without_recursing() {
    let server = replies(vec![
        dictation_stream(&[("before", 0, 1000), ("after", 9000, 11000)]),
        partial(),
        dictation_stream(&[("middle", 0, 1000)]),
    ])
    .await;
    let mut cfg = config(&server, &["t"]);
    cfg.max_attempts = 2;
    let engine = ChunkedTranscriber::new(
        tafrigh::segment::FixedWindows::new(Duration::from_secs(11)).unwrap(),
        WitRecognizer::new(cfg).await.unwrap(),
        ChunkOptions {
            padding: None,
            resend_gaps: Some(Duration::from_secs(1)),
            ..Default::default()
        },
    )
    .unwrap();
    let result = engine
        .transcribe_with_gaps(&wav_fixture(), &tafrigh::NoProgress)
        .await
        .unwrap();
    assert_eq!(
        result.gaps,
        [tafrigh::RecognitionGap {
            index: 0,
            start: 2.0,
            end: 9.0,
            resend: true
        }]
    );
    assert_eq!(result.unresolved_duration, Duration::from_secs(7));
    assert_eq!(server.received_requests().await.unwrap().len(), 3);
}

fn unfinished_after(end_ms: u64) -> ResponseTemplate {
    let confirmed = serde_json::json!({
        "type": "FINAL_TRANSCRIPTION", "text": "نعم?",
        "speech": {"tokens": [{"token":"نعم?", "start":0, "end":end_ms}]}
    });
    let tail = r#"{"type":"PARTIAL_TRANSCRIPTION","text":"never publish"}"#;
    ResponseTemplate::new(200).set_body_string(format!("{confirmed}\r\n{tail}"))
}

#[tokio::test]
async fn successive_prefixes_slice_the_original_pcm_without_timestamp_drift() {
    let server = replies(vec![
        unfinished_after(500),
        unfinished_after(250),
        dictation("end"),
    ])
    .await;
    let wit = WitRecognizer::new(config(&server, &["t"])).await.unwrap();
    let mut input = chunk(16000);
    input.start = 0.1;
    input.end = 1.100_031_25;
    let ChunkRecognition::Recovered(parts) = wit.recognize_parts(&input).await.unwrap() else {
        panic!("expected recovery")
    };
    assert_eq!(
        parts.iter().map(|p| (p.start, p.end)).collect::<Vec<_>>(),
        [(0.1, 0.6), (0.6, 0.85), (0.85, input.end)]
    );
    let requests = server.received_requests().await.unwrap();
    assert_eq!(
        requests
            .iter()
            .map(|r| (r.body.len() - 44) / 2)
            .collect::<Vec<_>>(),
        [16000, 8000, 4000]
    );
}

#[tokio::test]
async fn final_words_covering_the_source_need_no_padding_retry() {
    let server = replies(vec![unfinished_after(1000), unfinished_after(1200)]).await;
    let mut cfg = config(&server, &["t"]);
    cfg.language = Some("ar".into());
    let wit = WitRecognizer::new(cfg).await.unwrap();
    let mut input = chunk(24000);
    input.end = 2.0;
    for _ in 0..2 {
        let ChunkRecognition::Recovered(parts) = wit.recognize_parts(&input).await.unwrap() else {
            panic!("expected recovery")
        };
        assert_eq!(parts.len(), 1);
        assert_eq!((parts[0].start, parts[0].end), (1.0, 2.0));
        let confirmed = &parts[0].recognition.as_ref().unwrap().utterances[0];
        assert_eq!(confirmed.text, "نعم؟");
        assert_eq!(confirmed.words[0].text, "نعم؟");
    }
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
}

#[tokio::test]
async fn recovery_uses_a_quiet_cut_between_words_off_center() {
    let server = replies(vec![
        partial(),
        partial(),
        dictation("left"),
        dictation("right"),
    ])
    .await;
    let wit = WitRecognizer::new(config(&server, &["t"])).await.unwrap();
    let mut input = chunk(4 * 16000);
    input.samples[24000 - 160..24000 + 160].fill(0);
    let ChunkRecognition::Recovered(parts) = wit.recognize_parts(&input).await.unwrap() else {
        panic!("expected recovery")
    };
    assert_eq!(
        parts.iter().map(|p| (p.start, p.end)).collect::<Vec<_>>(),
        [(1.0, 2.5), (2.5, 5.0)]
    );
    let calls = server.received_requests().await.unwrap();
    assert_eq!(calls[2].body.len(), 44 + 24000 * 2);
    assert_eq!(calls[3].body.len(), 44 + 40000 * 2);
}

#[tokio::test]
async fn a_split_requires_enough_source_and_two_remaining_attempts() {
    for (size, attempts) in [(31999, 5), (64000, 4)] {
        let mut responses = vec![ResponseTemplate::new(503)];
        responses.extend(vec![partial(); attempts - 1]);
        let server = replies(responses).await;
        let mut cfg = config(&server, &["t"]);
        cfg.max_attempts = attempts as u32;
        let wit = WitRecognizer::new(cfg).await.unwrap();
        let ChunkRecognition::Recovered(parts) = wit.recognize_parts(&chunk(size)).await.unwrap()
        else {
            panic!("expected recovery")
        };
        assert_eq!(parts.len(), 1);
        assert!(parts[0].recognition.is_none());
        let calls = server.received_requests().await.unwrap();
        assert_eq!(calls.len(), attempts);
        assert!(calls.iter().all(|r| r.body == calls[0].body));
    }
}

#[tokio::test]
async fn split_sides_share_the_rate_limit_budget() {
    let limited = ResponseTemplate::new(429).insert_header("retry-after", "0");
    let mut responses = vec![partial(), partial()];
    responses.extend(vec![limited.clone(); 30]);
    responses.extend([dictation("left"), limited, dictation("over budget")]);
    let server = replies(responses).await;
    let mut cfg = config(&server, &["t"]);
    cfg.max_attempts = 4;
    let wit = WitRecognizer::new(cfg).await.unwrap();
    let err = wit.recognize_parts(&chunk(64000)).await.unwrap_err();
    assert!(matches!(
        err.downcast_ref::<WitError>(),
        Some(WitError::Status { status: 429, .. })
    ));
    assert_eq!(server.received_requests().await.unwrap().len(), 34);
}

#[tokio::test]
async fn rejects_inconsistent_pcm_bounds_before_sending_audio() {
    let server = replies(vec![]).await;
    let wit = WitRecognizer::new(config(&server, &["t"])).await.unwrap();
    for lead_in in [-0.1, 0.1, f64::NAN] {
        let input = AudioChunk {
            lead_in,
            ..chunk(16000)
        };
        let err = wit.recognize_parts(&input).await.unwrap_err();
        assert!(matches!(
            err.downcast_ref::<WitError>(),
            Some(WitError::Config(_))
        ));
    }
    assert_eq!(server.received_requests().await.unwrap().len(), 0);
}

#[tokio::test]
async fn missing_tail_of_real_merged_speech_excludes_all_three_pauses() {
    // The first span is 2008 ms. An empty answer on the remaining audio
    // leaves only the other three detected spans unresolved.
    let server = replies(vec![unfinished_after(2008), ResponseTemplate::new(200)]).await;
    let engine = transcriber(
        &server,
        ChunkOptions {
            merge: true,
            padding: None,
            ..Default::default()
        },
    )
    .await;
    let result = engine
        .transcribe_with_gaps(&wav_fixture(), &tafrigh::NoProgress)
        .await
        .unwrap();
    assert_eq!(result.segments.len(), 1);
    assert_eq!(
        result
            .gaps
            .iter()
            .map(|gap| (gap.start, gap.end))
            .collect::<Vec<_>>(),
        EXPECTED_SPANS[1..]
            .iter()
            .map(|&(start, end)| (start as f64 / 16000., end as f64 / 16000.))
            .collect::<Vec<_>>()
    );
    let detected = EXPECTED_SPANS.iter().map(|(a, b)| b - a).sum::<usize>();
    assert_eq!(
        result.speech_duration,
        Duration::from_millis(detected as u64 / 16)
    );
    assert_eq!(
        result.unresolved_duration,
        result
            .speech_duration
            .checked_sub(Duration::from_millis(2008))
            .unwrap()
    );
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
}

#[tokio::test]
async fn clean_gap_resends_are_authoritative_and_systemic_errors_are_fatal() {
    for (resend, succeeds) in [
        (dictation("short answer"), true),
        (ResponseTemplate::new(200), true),
        (ResponseTemplate::new(401), false),
        (ResponseTemplate::new(503), false),
    ] {
        let server = replies(vec![
            dictation_stream(&[("before", 0, 1000), ("after", 9000, 11000)]),
            resend,
        ])
        .await;
        let mut cfg = config(&server, &["t"]);
        cfg.max_attempts = 1;
        let engine = ChunkedTranscriber::new(
            tafrigh::segment::FixedWindows::new(Duration::from_secs(11)).unwrap(),
            WitRecognizer::new(cfg).await.unwrap(),
            ChunkOptions {
                padding: None,
                resend_gaps: Some(Duration::from_secs(1)),
                ..Default::default()
            },
        )
        .unwrap();
        let result = engine
            .transcribe_with_gaps(&wav_fixture(), &tafrigh::NoProgress)
            .await;
        if succeeds {
            assert_eq!(result.unwrap().gaps, []);
        } else {
            assert!(matches!(
                result,
                Err(Error::Recognition {
                    index: 0,
                    start: 1.,
                    end: 9.,
                    ..
                })
            ));
        }
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }
}

#[tokio::test]
async fn only_an_empty_partial_and_completed_silent_retry_confirm_silence() {
    let empty =
        ResponseTemplate::new(200).set_body_string(r#"{"type":"PARTIAL_TRANSCRIPTION","text":""}"#);
    let silent =
        ResponseTemplate::new(200).set_body_string(r#"{"type":"FINAL_TRANSCRIPTION","text":""}"#);
    let prefix = ResponseTemplate::new(200).set_body_string(concat!(
        r#"{"type":"FINAL_TRANSCRIPTION","text":"word","speech":{"tokens":[{"token":"word","start":0,"end":900}]}}"#,
        r#"{"type":"PARTIAL_TRANSCRIPTION","text":""}"#
    ));
    let server = replies(vec![
        empty.clone(),
        silent.clone(),
        prefix,
        silent.clone(),
        partial(),
        empty.clone(),
        silent.clone(),
        empty.clone(),
        empty.clone(),
        empty,
    ])
    .await;
    let mut cfg = config(&server, &["t"]);
    cfg.max_attempts = 3;
    let wit = WitRecognizer::new(cfg).await.unwrap();
    for (expected, confirmed) in [(1, true), (2, true), (1, false), (1, false)] {
        let ChunkRecognition::Recovered(parts) = wit.recognize_parts(&chunk(16000)).await.unwrap()
        else {
            panic!("expected retry")
        };
        assert_eq!(parts.len(), expected);
        if expected == 2 {
            assert_eq!(joined_text(parts[0].recognition.as_ref().unwrap()), "word");
        }
        let tail = parts.last().unwrap().recognition.as_ref();
        assert_eq!(tail, confirmed.then_some(&Recognition::default()));
    }
    assert_eq!(server.received_requests().await.unwrap().len(), 10);
}
