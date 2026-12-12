//! `tafrigh`: transcribe with Wit.ai or a local recognizer, or retrieve existing
//! [YouTube](https://www.youtube.com) captions.

mod cli;
mod command;
mod setup;
mod ui;

use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use tafrigh::source::Input;
use tafrigh::{ChunkRecognizer, ChunkedTranscriber, Event, Tafrigh};
#[cfg(feature = "audar")]
use tafrigh_audar::AudarRecognizer;
#[cfg(feature = "cohere")]
use tafrigh_cohere::CohereRecognizer;
#[cfg(feature = "tinyasr")]
use tafrigh_tinyasr::TinyAsrRecognizer;
use tafrigh_wit::{WitError, WitRecognizer};
use tracing_subscriber::EnvFilter;

use crate::setup::{AudioRun, Backend, Plan, Recognizer, Run};
use crate::ui::Ui;

// Exit codes, also declared in `cli` for the Usage spec and reference docs: 0 success, 1 error,
// 2 invalid arguments (Usage's own code).
/// The run finished, but some inputs or items failed.
const EXIT_FAILURES: u8 = 3;
/// Interrupted with Ctrl-C.
const EXIT_INTERRUPTED: u8 = 130;

fn main() -> ExitCode {
    let plan = match command::parse() {
        Ok(plan) => plan,
        Err(code) => return code,
    };
    let result = match plan {
        Plan::Transcribe(run) => return transcribe(*run),
        Plan::Completions(args) => command::completions(&args),
        Plan::Spec => command::spec(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn transcribe(run: Run) -> ExitCode {
    let ui = Arc::new(Ui::new(run.quiet));
    init_logging(run.verbose, &ui);

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    let result = runtime.block_on(async {
        tokio::select! {
            result = start(run, &ui) => result,
            _ = tokio::signal::ctrl_c() => {
                ui.clear();
                eprintln!("interrupted");
                Ok(ExitCode::from(EXIT_INTERRUPTED))
            }
        }
    });
    // Dropping the run closed its channels; decoder threads notice, stop and kill ffmpeg.
    runtime.shutdown_timeout(Duration::from_secs(2));

    result.unwrap_or_else(|err| {
        ui.clear();
        eprintln!("error: {err:#}");
        ExitCode::FAILURE
    })
}

async fn start(run: Run, ui: &Arc<Ui>) -> anyhow::Result<ExitCode> {
    let ytdlp = run.inputs.iter().any(Input::is_url).then_some(&run.ytdlp);
    let builder = match run.backend {
        Backend::Audio(audio_run) => {
            let AudioRun {
                mut audio,
                recognizer,
            } = *audio_run;
            // Before any model download, so a missing program fails fast.
            setup::check_tools(Some(&audio.decoder), ytdlp).await?;
            let ui = ui.clone();
            Tafrigh::lazy(async move {
                let recognizer = load(recognizer, &ui, &mut audio).await?;
                let segmenter = audio.segmenter.build()?;
                Ok::<_, anyhow::Error>(
                    ChunkedTranscriber::new(segmenter, recognizer, audio.chunks)?
                        .with_decoder(audio.decoder),
                )
            })
        }
        Backend::Youtube(captions) => {
            setup::check_tools(None, Some(&run.ytdlp)).await?;
            Tafrigh::captions(captions)
        }
    };

    let tafrigh = builder
        .recursive(run.recursive)
        .output(run.output)
        .output_mode(run.output_mode)
        .ytdlp(run.ytdlp)
        .skip_existing(run.skip_existing)
        .sample(run.sample)
        .build();

    let report = tafrigh
        .run(run.inputs, &|event: Event| ui.handle(event))
        .await?;
    ui.summary(&report);
    Ok(if report.failures() > 0 {
        ExitCode::from(EXIT_FAILURES)
    } else {
        ExitCode::SUCCESS
    })
}

/// Sets up the recognizer, downloading a local model first if needed, and logs what it uses.
#[cfg_attr(
    not(any(feature = "cohere", feature = "audar", feature = "tinyasr")),
    expect(unused_variables, reason = "only local models show download progress")
)]
async fn load(
    recognizer: Recognizer,
    ui: &Ui,
    #[cfg_attr(not(feature = "cohere"), allow(unused_variables))] audio: &mut setup::Audio,
) -> anyhow::Result<Arc<dyn ChunkRecognizer>> {
    Ok(match recognizer {
        Recognizer::Wit(config) => {
            let tokens = config.tokens.len();
            let recognizer = WitRecognizer::new(config)
                .await
                .map_err(|err| match err {
                    WitError::Encode(_) => {
                        anyhow::anyhow!("{err} (pass --wit-audio wav to send WAV instead)")
                    }
                    err => err.into(),
                })
                .context("setting up Wit.ai")?;
            tracing::info!(
                "Wit.ai: {tokens} token(s), language {}",
                recognizer.language()
            );
            Arc::new(recognizer)
        }
        #[cfg(feature = "cohere")]
        Recognizer::Cohere {
            config,
            word_timings,
        } => {
            let model = config.model.clone();
            let recognizer = download(
                ui,
                format!("Cohere Transcribe {model}"),
                |progress| async move {
                    if word_timings {
                        CohereRecognizer::load_with_word_timings(config, progress).await
                    } else {
                        CohereRecognizer::load_with_progress(config, progress).await
                    }
                },
            )
            .await?;
            audio.cohere_window(recognizer.is_v2());
            tracing::info!(
                "Cohere Transcribe {model} on {} ({}), max batch {}, native inference threads {}",
                recognizer.backend(),
                recognizer.device_name(),
                recognizer.batch_size(),
                recognizer.threads()
            );
            Arc::new(recognizer)
        }
        #[cfg(feature = "audar")]
        Recognizer::Audar(config) => {
            let model = config.model.clone();
            let recognizer = download(ui, format!("Audar-ASR V1 {model}"), |progress| async move {
                AudarRecognizer::load_with_progress(config, progress).await
            })
            .await?;
            tracing::info!(
                "Audar-ASR V1 {model} on {} ({}), native inference threads {}",
                recognizer.backend(),
                recognizer.device_name(),
                recognizer.threads()
            );
            Arc::new(recognizer)
        }
        #[cfg(feature = "tinyasr")]
        Recognizer::Tinyasr(config) => {
            let recognizer = download(ui, "TinyASR Arabic".into(), |progress| async move {
                TinyAsrRecognizer::load_with_progress(config, progress).await
            })
            .await?;
            tracing::info!(
                "TinyASR Arabic on the CPU, {} chunks at once",
                recognizer.threads()
            );
            Arc::new(recognizer)
        }
    })
}

/// Loads a local model as `what`, downloading it first if needed, with a progress bar.
#[cfg(any(feature = "cohere", feature = "audar", feature = "tinyasr"))]
async fn download<R, E: Into<anyhow::Error>, F: Future<Output = Result<R, E>> + Send>(
    ui: &Ui,
    what: String,
    load: impl FnOnce(Box<dyn Fn(tafrigh::models::DownloadProgress) + Send + Sync>) -> F,
) -> anyhow::Result<R> {
    let bar = Arc::new(ui.download(what.clone()));
    let updates = bar.clone();
    let loaded = load(Box::new(move |progress| {
        updates.update(progress.downloaded, progress.total);
    }))
    .await;
    bar.finish();
    loaded
        .map_err(Into::into)
        .with_context(|| format!("setting up {what}"))
}

fn init_logging(verbose: u8, ui: &Ui) {
    // A target matches by prefix, so `tafrigh` covers the binary and every `tafrigh_*` library.
    let default = match verbose {
        0 => "warn,tafrigh=info,transcribe_cpp=error",
        1 => "warn,tafrigh=debug,transcribe_cpp=info",
        _ => "info,tafrigh=trace,transcribe_cpp=debug",
    };
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .without_time()
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        .with_writer(ui.log_writer())
        .init();
}
