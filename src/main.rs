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
use tafrigh::{Event, Tafrigh};
#[cfg(feature = "audar")]
use tafrigh_audar::AudarRecognizer;
#[cfg(feature = "cohere")]
use tafrigh_cohere::CohereRecognizer;
#[cfg(feature = "tinyasr")]
use tafrigh_tinyasr::TinyAsrRecognizer;
use tafrigh_wit::{WitError, WitRecognizer};
use tracing_subscriber::EnvFilter;

#[cfg(feature = "audar")]
use crate::setup::AudarRun;
#[cfg(feature = "cohere")]
use crate::setup::CohereRun;
#[cfg(feature = "tinyasr")]
use crate::setup::TinyasrRun;
use crate::setup::{Backend, Plan, Run};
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

async fn start(run: Run, ui: &Ui) -> anyhow::Result<ExitCode> {
    // Before anything touches the network, so a missing program fails fast.
    let ytdlp = run.inputs.iter().any(Input::is_url).then_some(&run.ytdlp);
    let builder = match run.backend {
        Backend::Wit(wit) => {
            let audio = wit.audio.ready(ytdlp).await?;
            let tokens = wit.wit.tokens.len();
            let recognizer = WitRecognizer::new(wit.wit)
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
            audio.pipeline(recognizer)?
        }
        #[cfg(feature = "cohere")]
        Backend::Cohere(run) => {
            let CohereRun { audio, cohere } = *run;
            let audio = audio.ready(ytdlp).await?;
            let model = cohere.model.clone();
            let recognizer = load(ui, format!("Cohere Transcribe {model}"), async |progress| {
                CohereRecognizer::load_with_progress(cohere, progress).await
            })
            .await?;
            tracing::info!(
                "Cohere Transcribe {model} on {} ({}), max batch {}, native inference threads {}",
                recognizer.backend(),
                recognizer.device_name(),
                recognizer.batch_size(),
                recognizer.threads()
            );
            audio.pipeline(recognizer)?
        }
        #[cfg(feature = "audar")]
        Backend::Audar(run) => {
            let AudarRun { audio, audar } = *run;
            let audio = audio.ready(ytdlp).await?;
            let model = audar.model.clone();
            let recognizer = load(ui, format!("Audar-ASR V1 {model}"), async |progress| {
                AudarRecognizer::load_with_progress(audar, progress).await
            })
            .await?;
            tracing::info!(
                "Audar-ASR V1 {model} on {} ({}), native inference threads {}",
                recognizer.backend(),
                recognizer.device_name(),
                recognizer.threads()
            );
            audio.pipeline(recognizer)?
        }
        #[cfg(feature = "tinyasr")]
        Backend::Tinyasr(run) => {
            let TinyasrRun { audio, tinyasr } = *run;
            let audio = audio.ready(ytdlp).await?;
            let recognizer = load(ui, "TinyASR Arabic".into(), async |progress| {
                TinyAsrRecognizer::load_with_progress(tinyasr, progress).await
            })
            .await?;
            tracing::info!(
                "TinyASR Arabic on the CPU, {} chunks at once",
                recognizer.threads()
            );
            audio.pipeline(recognizer)?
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

/// Loads a local model as `what`, downloading it first if needed, with a progress bar.
#[cfg(any(feature = "cohere", feature = "audar", feature = "tinyasr"))]
async fn load<R, E: Into<anyhow::Error>>(
    ui: &Ui,
    what: String,
    load: impl AsyncFnOnce(&(dyn Fn(tafrigh::models::DownloadProgress) + Send + Sync)) -> Result<R, E>,
) -> anyhow::Result<R> {
    let download = ui.download(what.clone());
    let loaded = load(&|progress| download.update(progress.downloaded, progress.total)).await;
    download.finish();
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
