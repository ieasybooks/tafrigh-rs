//! Opt-in smoke test against the real Cohere Arabic model.

use std::path::PathBuf;
use std::time::Duration;

use tafrigh::audio::{AudioChunk, Decoder, SAMPLE_RATE};
use tafrigh::{ChunkRecognizer, Recognition};
use tafrigh_cohere::{CohereConfig, CohereError, CohereRecognizer, Device};

fn config(variable: &str) -> Option<CohereConfig> {
    let mut config = CohereConfig::new(PathBuf::from(std::env::var_os(variable)?));
    config.device = if cfg!(feature = "cuda") {
        Device::GpuIndex(0)
    } else {
        Device::Cpu
    };
    config.threads = 4;
    Some(config)
}

#[tokio::test]
async fn recognizes_short_arabic_clip_when_model_is_configured() {
    let Some(config) = config("TAFRIGH_TEST_COHERE_MODEL") else {
        eprintln!("skipping real Cohere model test; set TAFRIGH_TEST_COHERE_MODEL");
        return;
    };
    let mut missing_gpu = config.clone();
    missing_gpu.device = Device::GpuIndex(usize::MAX);
    assert!(matches!(
        CohereRecognizer::load(missing_gpu).await,
        Err(CohereError::Config(message)) if message.contains("unavailable")
    ));
    let recognizer = CohereRecognizer::load(config).await.unwrap();
    assert_eq!(recognizer.threads(), 4);
    assert_eq!(
        recognizer.batch_size(),
        if cfg!(feature = "cuda") { 8 } else { 1 }
    );
    let backend = recognizer.backend().to_ascii_lowercase();
    assert!(if cfg!(feature = "cuda") {
        backend.starts_with("cuda")
    } else {
        backend == "cpu"
    });
    assert!(!recognizer.word_timings());
    // The supported recognition length is smaller than the native encoder capacity.
    assert_eq!(
        recognizer.max_audio_duration(),
        Some(Duration::from_secs(31))
    );
    let chunk = arabic_clip().await;
    let (first, second) = tokio::join!(recognizer.recognize(&chunk), recognizer.recognize(&chunk));
    for result in [first, second] {
        let Recognition { utterances } = result.unwrap();
        assert_eq!(utterances.len(), 1);
        assert_eq!(utterances[0].words, []);
        assert!(
            utterances[0]
                .text
                .chars()
                .any(|ch| ('\u{0600}'..='\u{06ff}').contains(&ch)),
            "{}",
            utterances[0].text
        );
    }
}

#[tokio::test]
async fn aligns_arabic_words_when_v2_model_is_configured() {
    let Some(config) = config("TAFRIGH_TEST_COHERE_V2_MODEL") else {
        eprintln!("skipping word timing test; set TAFRIGH_TEST_COHERE_V2_MODEL");
        return;
    };
    check_words(config, false).await;
}

#[tokio::test]
async fn tashkeel_preserves_diacritics_in_timed_words() {
    for variable in [
        "TAFRIGH_TEST_TASHKEEL_MODEL",
        "TAFRIGH_TEST_TASHKEEL_NANO_MODEL",
    ] {
        if let Some(config) = config(variable) {
            check_words(config, true).await;
        }
    }
}

async fn check_words(config: CohereConfig, diacritics: bool) {
    let recognizer = CohereRecognizer::load_with_word_timings(config, |_| {})
        .await
        .unwrap();
    assert!(recognizer.word_timings());
    let chunk = arabic_clip().await;
    let (first, second) = tokio::join!(recognizer.recognize(&chunk), recognizer.recognize(&chunk));
    for result in [first, second] {
        let Recognition { utterances } = result.unwrap();
        assert_eq!(utterances.len(), 1);
        let utterance = &utterances[0];
        if diacritics {
            let marks = utterance
                .text
                .chars()
                .filter(|c| ('\u{064b}'..='\u{0652}').contains(c));
            assert!(marks.count() >= 3, "{}", utterance.text);
        }
        assert_ne!(utterance.words, []);
        let mut previous = 0.0;
        for word in &utterance.words {
            assert!(previous <= word.start && word.start < word.end && word.end <= chunk.end);
            assert_eq!(word.confidence, None);
            previous = word.end;
        }
        assert!(
            utterance
                .words
                .iter()
                .flat_map(|w| w.text.split_whitespace())
                .eq(utterance.text.split_whitespace())
        );
    }
}

async fn arabic_clip() -> AudioChunk {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sample1.wav");
    let samples = tokio::task::spawn_blocking(move || {
        let mut reader = Decoder::default().open(&fixture).unwrap();
        let mut samples = Vec::new();
        let mut buffer = Vec::new();
        while reader.read(&mut buffer, SAMPLE_RATE as usize).unwrap() > 0 {
            samples.extend_from_slice(&buffer);
        }
        samples
    })
    .await
    .unwrap();
    AudioChunk {
        index: 0,
        start: 0.0,
        end: samples.len() as f64 / f64::from(SAMPLE_RATE),
        lead_in: 0.0,
        samples,
    }
}
