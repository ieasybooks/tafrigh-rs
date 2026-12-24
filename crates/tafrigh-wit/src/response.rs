//! Parsing Wit transcription responses.
//!
//! Recent API versions stream JSON objects separated by `\r\n`. Each object carries `text`, a
//! `type` (`PARTIAL_TRANSCRIPTION`, `FINAL_TRANSCRIPTION`, and on `/speech` also
//! `FINAL_UNDERSTANDING`) and usually `is_final` and `speech.tokens` with word timings in
//! milliseconds. Wit emits one final transcription per utterance it hears. Older API versions
//! return a single object with `text`.

use serde_json::Value;
use tafrigh::{Utterance, Word};

use crate::WitError;

const FINAL_TRANSCRIPTION: &str = "FINAL_TRANSCRIPTION";

pub(crate) fn parse(body: &[u8], recovering: bool) -> Result<Vec<Utterance>, WitError> {
    let mut objects = Vec::new();
    for value in serde_json::Deserializer::from_slice(body).into_iter::<Value>() {
        let value = value.map_err(|err| WitError::InvalidResponse(err.to_string()))?;
        if let Some(error) = value.get("error") {
            return Err(WitError::Api {
                code: value
                    .get("code")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_owned(),
                message: error
                    .as_str()
                    .map_or_else(|| error.to_string(), str::to_owned),
            });
        }
        // Strict callers historically ignored events with no text. During recovery
        // a malformed transcript must never be taken as confirmed silence.
        let transcription = matches!(
            value["type"].as_str(),
            Some(FINAL_TRANSCRIPTION | "PARTIAL_TRANSCRIPTION" | "PARTIAL_UNDERSTANDING")
        ) || (value.get("type").is_none() && value["is_final"].is_boolean());
        if recovering
            && (transcription || value.get("text").is_some())
            && !value["text"].is_string()
        {
            return Err(WitError::InvalidResponse(
                "transcription has no text string".into(),
            ));
        }
        if value.get("text").is_some() {
            objects.push(value);
        }
    }

    let partial = |v: &Value| {
        matches!(
            v["type"].as_str(),
            Some("PARTIAL_TRANSCRIPTION" | "PARTIAL_UNDERSTANDING")
        ) || v["is_final"] == false
    };
    let unfinished = objects.last().filter(|v| partial(v));
    let final_objects = || objects.iter().filter(|v| !partial(v));

    // Prefer typed final transcriptions (one per utterance). On /speech this skips the
    // FINAL_UNDERSTANDING object, which repeats the text. Fall back to `is_final` objects, then
    // to the last object (legacy single-object responses).
    let typed: Vec<&Value> = final_objects()
        .filter(|o| o.get("type").and_then(Value::as_str) == Some(FINAL_TRANSCRIPTION))
        .collect();
    let chosen = if typed.is_empty() {
        let finals: Vec<&Value> = final_objects()
            .filter(|o| o.get("is_final").and_then(Value::as_bool) == Some(true))
            .collect();
        if finals.is_empty() {
            objects
                .last()
                .filter(|v| v.get("type").is_none() && v.get("is_final").is_none())
                .into_iter()
                .collect()
        } else {
            finals
        }
    } else {
        typed
    };

    let confirmed = chosen
        .into_iter()
        .map(|object| Utterance {
            text: object["text"]
                .as_str()
                .unwrap_or_default()
                .trim()
                .to_owned(),
            words: object
                .pointer("/speech/tokens")
                .and_then(Value::as_array)
                .and_then(|tokens| {
                    // A missing final token must not move the recovery cut into
                    // speech that the same utterance has already confirmed.
                    if unfinished.is_some() {
                        tokens.iter().map(word).collect()
                    } else {
                        Some(tokens.iter().filter_map(word).collect())
                    }
                })
                .unwrap_or_default(),
        })
        .filter(|utterance| !utterance.text.is_empty())
        .collect();
    if unfinished.is_some() {
        // A blank last event must not hide a previous nonempty provisional
        // transcription of the same unconfirmed audio.
        let empty_tail = objects.iter().rev().take_while(|v| partial(v)).all(|v| {
            v["text"]
                .as_str()
                .is_some_and(|text| text.trim().is_empty())
        });
        return Err(WitError::Unfinished(crate::Unfinished {
            confirmed,
            empty_tail,
        }));
    }
    Ok(confirmed)
}

fn word(token: &Value) -> Option<Word> {
    Some(Word {
        text: token.get("token")?.as_str()?.to_owned(),
        start: token.get("start")?.as_f64()? / 1000.0,
        end: token.get("end")?.as_f64()? / 1000.0,
        confidence: token
            .get("confidence")
            .and_then(Value::as_f64)
            .map(|c| c as f32),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(body: &[u8]) -> Result<Vec<Utterance>, WitError> {
        super::parse(body, true)
    }

    #[test]
    fn speech_metadata_is_ignored_but_a_trailing_partial_understanding_is_unfinished() {
        let metadata =
            br#"{"type":"METADATA","is_final":false}{"text":"yes","type":"FINAL_TRANSCRIPTION"}"#;
        let missing =
            br#"{"type":"PARTIAL_TRANSCRIPTION"}{"text":"yes","type":"FINAL_TRANSCRIPTION"}"#;
        assert_eq!(super::parse(missing, false).unwrap()[0].text, "yes");
        for recover in [false, true] {
            assert_eq!(super::parse(metadata, recover).unwrap()[0].text, "yes");
            let err = super::parse(
                br#"{"type":"PARTIAL_UNDERSTANDING","text":"draft"}"#,
                recover,
            )
            .unwrap_err();
            assert!(matches!(err, WitError::Unfinished(_)));
        }
        for body in [
            r#"{"is_final":true}"#,
            r#"{"is_final":false}"#,
            r#"{"type":"PARTIAL_UNDERSTANDING"}"#,
        ] {
            assert!(matches!(
                parse(body.as_bytes()),
                Err(WitError::InvalidResponse(_))
            ));
        }
    }

    #[test]
    fn dictation_stream_with_utterances() {
        // Shape as consumed by tafrigh's JS client: is_final, speech, text, type.
        let body = concat!(
            r#"{"speech":{"confidence":0.5,"tokens":[]},"text":"hello","type":"PARTIAL_TRANSCRIPTION"}"#,
            "\r\n",
            r#"{"is_final":true,"speech":{"confidence":0.9,"tokens":["#,
            r#"{"token":"hello","start":120,"end":480,"confidence":0.95},"#,
            r#"{"token":"world","start":500,"end":900,"confidence":0.85}]},"#,
            r#""text":"hello world","type":"FINAL_TRANSCRIPTION"}"#,
            "\r\n",
            r#"{"speech":{"tokens":[]},"text":"ag","type":"PARTIAL_TRANSCRIPTION"}"#,
            "\r\n",
            r#"{"is_final":true,"speech":{"tokens":[{"token":"again","start":2000,"end":2400}]},"#,
            r#""text":"again","type":"FINAL_TRANSCRIPTION"}"#,
        );
        let utterances = parse(body.as_bytes()).unwrap();
        assert_eq!(utterances.len(), 2);
        assert_eq!(utterances[0].text, "hello world");
        assert_eq!(utterances[0].words.len(), 2);
        assert!((utterances[0].words[1].start - 0.5).abs() < 1e-9);
        assert_eq!(utterances[1].text, "again");
        assert_eq!(utterances[1].words[0].confidence, None);
    }

    #[test]
    fn speech_stream_skips_understanding() {
        let body = concat!(
            r#"{"is_final":true,"text":"turn on","type":"FINAL_TRANSCRIPTION","speech":{"tokens":[]}}"#,
            "\r\n",
            r#"{"is_final":true,"text":"turn on","type":"FINAL_UNDERSTANDING","intents":[]}"#,
        );
        let utterances = parse(body.as_bytes()).unwrap();
        assert_eq!(utterances.len(), 1);
        assert_eq!(utterances[0].text, "turn on");
    }

    #[test]
    fn untyped_finals_and_legacy_object() {
        let body = concat!(
            r#"{"text":"a","is_final":false}"#,
            "\r\n",
            r#"{"text":"a b","is_final":true}"#
        );
        assert_eq!(parse(body.as_bytes()).unwrap()[0].text, "a b");
        let legacy = parse(br#"{"text":" hi there ","intents":[],"entities":{}}"#).unwrap();
        assert_eq!(legacy.len(), 1);
        assert_eq!(legacy[0].text, "hi there");
        assert_eq!(legacy[0].words, []);
    }

    #[test]
    fn unfinished_streams_retain_only_confirmed_speech_and_redact_diagnostics() {
        for (body, finals, empty) in [
            (r#"{"type":"PARTIAL_TRANSCRIPTION","text":""}"#, 0, true),
            (r#"{"text":"private","is_final":false}"#, 0, false),
            (
                r#"{"text":"private","is_final":false}{"text":"","is_final":false}"#,
                0,
                false,
            ),
            (
                r#"{"text":"secret","is_final":true}{"text":"private","is_final":false}"#,
                1,
                false,
            ),
            (
                r#"{"type":"FINAL_TRANSCRIPTION","text":"secret"}{"type":"PARTIAL_TRANSCRIPTION","text":"private"}"#,
                1,
                false,
            ),
            (
                r#"{"text":"secret","is_final":true}{"text":" ","is_final":false}"#,
                1,
                true,
            ),
            (
                r#"{"type":"PARTIAL_TRANSCRIPTION","is_final":true,"text":"private"}"#,
                0,
                false,
            ),
        ] {
            let err = parse(body.as_bytes()).unwrap_err();
            let diagnostic = format!("{err:?} {err}");
            assert!(!diagnostic.contains("secret") && !diagnostic.contains("private"));
            assert!(err.is_retryable() && !err.is_overload());
            let WitError::Unfinished(details) = err else {
                panic!("expected unfinished stream")
            };
            assert_eq!(details.confirmed.len(), finals);
            assert_eq!(details.empty_tail, empty);
        }
    }

    #[test]
    fn empty_and_error_bodies() {
        assert_eq!(parse(b"").unwrap(), []);
        assert_eq!(
            parse(br#"{"text":"","type":"FINAL_TRANSCRIPTION"}"#).unwrap(),
            []
        );
        let err = parse(br#"{"error":"Too many requests","code":"rate-limit"}"#).unwrap_err();
        assert!(err.is_retryable(), "{err}");
        assert!(parse(br#"{"text": "trunc"#).is_err());
    }
}
