//! Running a transcriber over user inputs and writing transcripts.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::future::{BoxFuture, Shared};
use futures::stream::FuturesOrdered;
use futures::{FutureExt, StreamExt};
use tokio::sync::{Notify, Semaphore};

use crate::error::task_result;
use crate::event::{Event, ItemInfo, Progress, TranscribeEvent};
use crate::output::{
    Layout, OutputMode, OutputWriter, SampleReservoir, SampleRow, Target, unique_name, write_sample,
};
use crate::source::{Input, Media, MediaItem, YtDlp, discover_local};
use crate::{CaptionProvider, Error, Result, Segment, Transcriber};

/// Transcribes inputs (files, folders, URLs) and writes transcripts.
///
/// ```no_run
/// # async fn demo(transcriber: tafrigh::ChunkedTranscriber) -> tafrigh::Result<()> {
/// use tafrigh::output::OutputMode;
/// use tafrigh::source::Input;
/// use tafrigh::{NoProgress, Tafrigh};
///
/// let tafrigh = Tafrigh::builder(transcriber)
///     .output_mode(OutputMode::Flat("transcripts".into()))
///     .skip_existing(true)
///     .build();
/// let report = tafrigh
///     .run([Input::parse("lectures/"), Input::parse("https://youtu.be/…")], &NoProgress)
///     .await?;
/// assert_eq!(report.failures(), 0);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Tafrigh {
    backend: Backend,
    output: OutputWriter,
    output_mode: OutputMode,
    ytdlp: YtDlp,
    recursive: bool,
    skip_existing: bool,
    sample: usize,
}

/// Configures a [`Tafrigh`] run; created by [`Tafrigh::builder`].
#[derive(Debug)]
pub struct TafrighBuilder {
    backend: Backend,
    output: OutputWriter,
    output_mode: OutputMode,
    ytdlp: Option<YtDlp>,
    recursive: bool,
    skip_existing: bool,
    sample: usize,
}

type PendingBackend = Shared<
    BoxFuture<'static, Result<Arc<dyn Transcriber>, Arc<dyn std::error::Error + Send + Sync>>>,
>;

/// A run has exactly one backend. Caption runs never construct or invoke an audio transcriber.
enum Backend {
    Media(Arc<dyn Transcriber>),
    Pending(PendingBackend),
    Captions(Arc<dyn CaptionProvider>),
}

impl std::fmt::Debug for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Media(_) | Self::Pending(_) => "Media",
            Self::Captions(_) => "Captions",
        })
    }
}

/// A download started ahead of its item. Dropping it cancels the download.
struct PrefetchedDownload(tokio::task::JoinHandle<Result<PathBuf>>);

impl PrefetchedDownload {
    async fn wait(mut self) -> Result<PathBuf> {
        task_result((&mut self.0).await)
    }
}

impl Drop for PrefetchedDownload {
    fn drop(&mut self) {
        // Does nothing once the download has finished.
        self.0.abort();
    }
}

impl TafrighBuilder {
    /// Which transcript files are written. Defaults to [`OutputWriter::new`].
    #[must_use]
    pub fn output(mut self, output: OutputWriter) -> Self {
        self.output = output;
        self
    }

    /// Where transcripts go. Defaults to flat output in the current directory. In side-by-side
    /// mode, `sample.csv` goes in the current directory.
    #[must_use]
    pub fn output_mode(mut self, mode: OutputMode) -> Self {
        self.output_mode = mode;
        self
    }

    /// URL handling. Defaults to `yt-dlp` downloading into the output directory.
    #[must_use]
    pub fn ytdlp(mut self, ytdlp: YtDlp) -> Self {
        self.ytdlp = Some(ytdlp);
        self
    }

    /// Include nested directories when resolving local inputs. Defaults to false.
    /// Directory symlinks and a nested output directory are not traversed.
    #[must_use]
    pub fn recursive(mut self, recursive: bool) -> Self {
        self.recursive = recursive;
        self
    }

    /// Skip items when every requested output file already exists.
    #[must_use]
    pub fn skip_existing(mut self, skip: bool) -> Self {
        self.skip_existing = skip;
        self
    }

    /// Write `sample.csv` with this many random segments from the run (0 disables).
    /// Use a numeric suffix when its path belongs to a transcript or directory.
    #[must_use]
    pub fn sample(mut self, count: usize) -> Self {
        self.sample = count;
        self
    }

    /// Finishes configuration.
    pub fn build(self) -> Tafrigh {
        let ytdlp = self
            .ytdlp
            .unwrap_or_else(|| YtDlp::new(self.output_mode.dir().unwrap_or(Path::new("."))));
        Tafrigh {
            backend: self.backend,
            output: self.output,
            output_mode: self.output_mode,
            ytdlp,
            recursive: self.recursive,
            skip_existing: self.skip_existing,
            sample: self.sample,
        }
    }
}

/// Outcome of a run.
#[derive(Debug, Clone, Default)]
pub struct RunReport {
    /// Every item that was attempted, in order.
    pub items: Vec<ItemReport>,
    /// Inputs that could not be resolved into items.
    pub failed_inputs: Vec<FailedInput>,
}

/// An input that could not be resolved into items.
#[derive(Debug, Clone)]
pub struct FailedInput {
    /// The input as given.
    pub input: Input,
    /// Why it failed.
    pub error: Arc<Error>,
}

impl RunReport {
    /// Failed inputs plus failed items.
    pub fn failures(&self) -> usize {
        self.failed_inputs.len()
            + self
                .items
                .iter()
                .filter(|item| matches!(item.status, ItemStatus::Failed(_)))
                .count()
    }
}

/// Outcome for one item.
#[derive(Debug, Clone)]
pub struct ItemReport {
    /// The item.
    pub item: ItemInfo,
    /// What happened to it.
    pub status: ItemStatus,
}

impl ItemReport {
    fn announce(&self, events: &dyn Progress<Event>) {
        let item = self.item.clone();
        events.report(match &self.status {
            ItemStatus::Skipped => Event::ItemSkipped { item },
            ItemStatus::Failed(error) => Event::ItemFailed {
                item,
                error: error.clone(),
            },
            ItemStatus::Transcribed { segments, outputs } => Event::ItemFinished {
                item,
                segments: *segments,
                outputs: outputs.clone(),
            },
        });
    }
}

/// What happened to an item.
#[derive(Debug, Clone)]
pub enum ItemStatus {
    /// Transcribed and written.
    Transcribed {
        /// Number of segments before compaction.
        segments: usize,
        /// Files written.
        outputs: Vec<PathBuf>,
    },
    /// Skipped because its outputs already existed.
    Skipped,
    /// Failed with this error.
    Failed(Arc<Error>),
}

impl Tafrigh {
    /// Starts configuring a run with `transcriber` (which may be an `Arc<dyn Transcriber>`).
    pub fn builder(transcriber: impl Transcriber + 'static) -> TafrighBuilder {
        Self::with_backend(Backend::Media(Arc::new(transcriber)))
    }

    /// Defers transcriber setup until the first item with missing outputs is ready.
    /// All items share the result, including across concurrent calls to [`Self::run`].
    pub fn lazy<T, E>(load: impl Future<Output = Result<T, E>> + Send + 'static) -> TafrighBuilder
    where
        T: Transcriber + 'static,
        E: Into<crate::BoxError>,
    {
        let pending: PendingBackend = async move {
            load.await
                .map(|transcriber| Arc::new(transcriber) as Arc<dyn Transcriber>)
                .map_err(|error| Arc::from(error.into()))
        }
        .boxed()
        .shared();
        Self::with_backend(Backend::Pending(pending))
    }

    /// Configures a run that retrieves existing captions from URLs through `provider`.
    /// Caption runs share output handling with media transcription and never download audio.
    pub fn captions(provider: impl CaptionProvider + 'static) -> TafrighBuilder {
        Self::with_backend(Backend::Captions(Arc::new(provider)))
    }

    fn with_backend(backend: Backend) -> TafrighBuilder {
        TafrighBuilder {
            backend,
            output: OutputWriter::new(),
            output_mode: OutputMode::default(),
            ytdlp: None,
            recursive: false,
            skip_existing: false,
            sample: 0,
        }
    }

    /// Resolves the media items behind an input.
    pub async fn resolve(&self, input: &Input) -> Result<Vec<MediaItem>> {
        if let Backend::Captions(provider) = &self.backend {
            let Input::Url(url) = input else {
                return Err(Error::Source("caption providers require URL inputs".into()));
            };
            return provider.resolve(url, &self.ytdlp).await;
        }
        match input {
            Input::Path(path) => {
                let path = path.clone();
                let recursive = self.recursive;
                let excluded = self.output_mode.dir().map(Path::to_owned);
                task_result(
                    tokio::task::spawn_blocking(move || {
                        discover_local(&path, recursive, excluded.as_deref())
                    })
                    .await,
                )
            }
            Input::Url(url) => self.ytdlp.resolve(url).await,
        }
    }

    /// Processes all inputs in order.
    /// Inputs are resolved before transcription so mirrored directories take precedence
    /// over conflicting transcript file names.
    ///
    /// The next item starts transcribing once the current one has sent all of its audio, so its
    /// requests use the capacity the current one no longer needs while that one waits for its
    /// last answers. At most two items transcribe at once. Their progress events interleave, but
    /// transcripts are saved on completion. Final events and reports remain in input order.
    ///
    /// Input and item failures are reported, not returned. The error case is reserved for
    /// problems with the run itself, such as [`Error::ToolUnavailable`]: a missing `ffmpeg` or
    /// `yt-dlp` stops the run instead of failing every item.
    pub async fn run(
        &self,
        inputs: impl IntoIterator<Item = Input>,
        events: &dyn Progress<Event>,
    ) -> Result<RunReport> {
        let mut report = RunReport::default();
        let inputs: Vec<_> = inputs.into_iter().collect();
        let (queue, layout) = self.prepare_queue(&inputs, events, &mut report).await?;
        let run = RunState {
            layout: Mutex::new(layout),
            slots: Semaphore::new(MAX_TRANSCRIBING),
            events,
        };
        let turns: Vec<Turn> = std::iter::repeat_with(Turn::default)
            .take(queue.len())
            .collect();
        let samples = Mutex::new(SampleReservoir::new(self.sample));
        let mut items: FuturesOrdered<_> = queue
            .into_iter()
            .enumerate()
            .map(|(index, queued)| {
                let previous = index.checked_sub(1).map(|previous| &turns[previous]);
                let task = self.process(queued, previous, &turns[index], &run);
                let samples = &samples;
                async move {
                    let done = task.await;
                    self.finish_item(done, &mut samples.lock().unwrap())
                }
            })
            .collect();
        while let Some(result) = items.next().await {
            let result = result?;
            result.announce(events);
            report.items.push(result);
        }
        drop(items);
        let samples = samples.into_inner().unwrap();

        if self.sample > 0
            && report
                .items
                .iter()
                .any(|item| matches!(item.status, ItemStatus::Transcribed { .. }))
        {
            write_sample(
                &run.layout.lock().unwrap().sample_path()?,
                samples.rows(),
                self.sample,
            )?;
        }
        Ok(report)
    }

    /// Resolve inputs and reserve every known parent directory before choosing file names.
    async fn prepare_queue(
        &self,
        inputs: &[Input],
        events: &dyn Progress<Event>,
        report: &mut RunReport,
    ) -> Result<(Vec<Queued>, Layout)> {
        let mut layout = Layout::new(self.output_mode.clone(), self.output.clone(), inputs);
        let mut resolved = Vec::new();
        for (index, input) in inputs.iter().enumerate() {
            events.report(Event::InputResolving {
                input: input.clone(),
            });
            let items = match self.resolve(input).await {
                Ok(items) => items,
                Err(err @ Error::ToolUnavailable { .. }) => return Err(err),
                Err(err) => {
                    let error = Arc::new(err);
                    events.report(Event::InputFailed {
                        input: input.clone(),
                        error: error.clone(),
                    });
                    report.failed_inputs.push(FailedInput {
                        input: input.clone(),
                        error,
                    });
                    continue;
                }
            };
            events.report(Event::InputResolved {
                input: input.clone(),
                items: items.len(),
            });
            let total = items.len();
            for (position, item) in items.into_iter().enumerate() {
                if let Media::File(path) = &item.media {
                    layout.protect_input(path)?;
                }
                let directory = if matches!(self.backend, Backend::Captions(_))
                    && self.output_mode == OutputMode::SideBySide
                {
                    Some(self.ytdlp.download_dir().to_owned())
                } else {
                    layout.directory(&item, index)
                };
                let directory = directory.map(|dir| layout.require_directory(&dir));
                resolved.push((item, directory, position + 1, total));
            }
        }
        let mut used_ids = HashSet::<Arc<str>>::new();
        let items = resolved
            .into_iter()
            .map(|(item, directory, position, total)| {
                let info = ItemInfo {
                    id: unique_name(&item.id, |id| used_ids.insert(Arc::from(id))).into(),
                    title: item.title.clone(),
                };
                let destination = match directory {
                    None => Destination::AfterDownload,
                    Some(Ok(dir)) => layout
                        .plan(&item, &dir)
                        .map_or_else(Destination::Unusable, Destination::Planned),
                    Some(Err(err)) => Destination::Unusable(err),
                };
                Queued {
                    item,
                    info,
                    destination,
                    position,
                    total,
                }
            })
            .collect();
        Ok((items, layout))
    }

    /// Works through one item. It may download once the previous item has started, and start
    /// once that item has sent all its audio and a slot is free.
    async fn process(
        &self,
        queued: Queued,
        previous: Option<&Turn>,
        turn: &Turn,
        run: &RunState<'_>,
    ) -> Done {
        let Queued {
            item,
            info,
            destination,
            position,
            total,
        } = queued;
        if let Some(previous) = previous {
            previous.started.wait().await;
        }
        let download = self.prefetch(&item, &destination);
        if let Some(previous) = previous {
            previous.sent.wait().await;
        }
        let slot = run.slots.acquire().await.expect("slots are never closed");
        run.events.report(Event::ItemStarted {
            item: info.clone(),
            position,
            total,
        });
        turn.started.fire();

        let link = item.link.clone();
        let outcome = match destination {
            Destination::Unusable(error) => Outcome::Failed(error),
            Destination::Planned(target) if self.skip_existing && target.exists(&self.output) => {
                Outcome::Skipped
            }
            destination => self
                .work(item, &info, destination, download, &turn.sent, run)
                .await
                .unwrap_or_else(Outcome::Failed),
        };
        // Also when it failed before sending everything, or did not transcribe at all.
        turn.sent.fire();
        drop(slot);
        Done {
            info,
            link,
            outcome,
        }
    }

    /// Downloads and transcribes an item that has started.
    async fn work(
        &self,
        mut item: MediaItem,
        info: &ItemInfo,
        destination: Destination,
        mut download: Option<PrefetchedDownload>,
        sent: &Signal,
        run: &RunState<'_>,
    ) -> Result<Outcome> {
        let target = match destination {
            Destination::Planned(target) => target,
            // Side-by-side URLs follow yt-dlp's actual path, including custom output
            // templates. Plan before transcription, so later items claim their names in
            // input order.
            Destination::AfterDownload => {
                let path = self
                    .media_path(&item, info, run.events, download.take())
                    .await?;
                let target = run.layout.lock().unwrap().downloaded(&path)?;
                item.media = Media::File(path);
                if self.skip_existing && target.exists(&self.output) {
                    return Ok(Outcome::Skipped);
                }
                target
            }
            Destination::Unusable(err) => return Err(err),
        };
        let (media, segments, skipped) = self
            .transcribe_item(&item, info, run.events, download, sent)
            .await?;
        Ok(Outcome::Transcribed(Transcript {
            target,
            media,
            skipped,
            segments,
        }))
    }

    /// Starts downloading a remote item ahead of its turn, unless it will not be transcribed.
    fn prefetch(&self, item: &MediaItem, destination: &Destination) -> Option<PrefetchedDownload> {
        let needed = match destination {
            Destination::Planned(target) => !(self.skip_existing && target.exists(&self.output)),
            Destination::AfterDownload => true,
            Destination::Unusable(_) => false,
        };
        if !needed
            || matches!(self.backend, Backend::Captions(_))
            || !matches!(item.media, Media::Remote { .. })
        {
            return None;
        }
        let ytdlp = self.ytdlp.clone();
        let item = item.clone();
        Some(PrefetchedDownload(tokio::spawn(async move {
            ytdlp.download(&item).await
        })))
    }

    /// Downloads if needed and transcribes one item; `sent` fires once all its audio has
    /// gone to the recognizer.
    async fn transcribe_item(
        &self,
        item: &MediaItem,
        info: &ItemInfo,
        events: &dyn Progress<Event>,
        download: Option<PrefetchedDownload>,
        sent: &Signal,
    ) -> Result<(Option<PathBuf>, Vec<Segment>, usize)> {
        let transcriber = match &self.backend {
            Backend::Captions(provider) => {
                events.report(Event::FetchingCaptions { item: info.clone() });
                let segments = provider.fetch(item, &self.ytdlp).await?;
                return Ok((None, segments, 0));
            }
            Backend::Media(transcriber) => transcriber.clone(),
            Backend::Pending(load) => load.clone().await.map_err(Error::Setup)?,
        };
        let path = self.media_path(item, info, events, download).await?;
        let skipped = AtomicUsize::new(0);
        let progress = |event: TranscribeEvent| {
            if matches!(event, TranscribeEvent::ChunkSkipped { .. }) {
                skipped.fetch_add(1, Ordering::Relaxed);
            }
            if matches!(event, TranscribeEvent::Segmented { .. }) {
                sent.fire();
            }
            events.report(Event::Transcribing {
                item: info.clone(),
                event,
            });
        };
        let segments = transcriber.transcribe(&path, &progress).await?;
        Ok((Some(path), segments, skipped.into_inner()))
    }

    async fn media_path(
        &self,
        item: &MediaItem,
        info: &ItemInfo,
        events: &dyn Progress<Event>,
        download: Option<PrefetchedDownload>,
    ) -> Result<PathBuf> {
        Ok(match &item.media {
            Media::File(path) => path.clone(),
            Media::Remote { .. } => {
                events.report(Event::Downloading { item: info.clone() });
                match download {
                    Some(download) => download.wait().await?,
                    None => self.ytdlp.download(item).await?,
                }
            }
        })
    }

    /// Writes a transcribed item. Only errors that should stop the
    /// whole run are returned.
    fn finish_item(&self, done: Done, samples: &mut SampleReservoir) -> Result<ItemReport> {
        let Done {
            info,
            link,
            outcome,
        } = done;
        let written = match outcome {
            Outcome::Skipped => {
                return Ok(ItemReport {
                    item: info,
                    status: ItemStatus::Skipped,
                });
            }
            Outcome::Transcribed(transcript) => {
                let segments = transcript.segments.len();
                self.write_item(&info, link.as_deref(), transcript, samples)
                    .map(|outputs| (segments, outputs))
            }
            Outcome::Failed(err) => Err(err),
        };
        let status = match written {
            Ok((segments, outputs)) => ItemStatus::Transcribed { segments, outputs },
            Err(err @ (Error::ToolUnavailable { .. } | Error::Setup(_))) => return Err(err),
            Err(err) => ItemStatus::Failed(Arc::new(err)),
        };
        Ok(ItemReport { item: info, status })
    }

    /// Writes an item's transcripts and adds its segments to the sample; returns the files.
    fn write_item(
        &self,
        info: &ItemInfo,
        link: Option<&str>,
        transcript: Transcript,
        samples: &mut SampleReservoir,
    ) -> Result<Vec<PathBuf>> {
        let Transcript {
            target,
            media,
            segments,
            skipped,
        } = transcript;
        if self.output.needs_words()
            && !segments.is_empty()
            && segments.iter().all(|s| s.words.is_empty())
        {
            tracing::warn!(
                "{}: the recognizer returned no word timings; word-level files will be empty",
                info.id
            );
        }
        let written =
            self.output
                .write_result(&target.dir, &target.name, &segments, skipped == 0)?;
        if skipped > 0 {
            return Err(Error::Incomplete { skipped });
        }
        if self.sample > 0 {
            for segment in written.segments {
                samples.push(SampleRow {
                    segment,
                    item: info.id.to_string(),
                    link: link.map(str::to_owned),
                    file: media.clone(),
                });
            }
        }
        Ok(written.files)
    }
}

/// Items that may transcribe at once.
const MAX_TRANSCRIBING: usize = 2;

/// What the items of one run share.
struct RunState<'a> {
    layout: Mutex<Layout>,
    /// One permit for each item that may work at once.
    slots: Semaphore,
    events: &'a dyn Progress<Event>,
}

/// Signals from one item to the next.
#[derive(Default)]
struct Turn {
    /// The item has started, so the next one may download ahead.
    started: Signal,
    /// The item has sent all its audio, or finished without needing to, so the next one may
    /// start.
    sent: Signal,
}

/// An event that may fire before its one waiter waits for it.
#[derive(Default)]
struct Signal(Notify);

impl Signal {
    fn fire(&self) {
        self.0.notify_one();
    }

    async fn wait(&self) {
        self.0.notified().await;
    }
}

/// An item waiting to start, with its place in its input.
struct Queued {
    item: MediaItem,
    info: ItemInfo,
    destination: Destination,
    position: usize,
    total: usize,
}

/// Where an item's transcripts go.
enum Destination {
    /// Chosen while planning the run.
    Planned(Target),
    /// Beside the downloaded file of a side-by-side URL; chosen once it is downloaded.
    AfterDownload,
    /// Could not be chosen; the item fails without being transcribed.
    Unusable(Error),
}

/// An item whose work is over, waiting for its turn to be written and reported.
struct Done {
    info: ItemInfo,
    /// Link to the original, for the sample.
    link: Option<String>,
    outcome: Outcome,
}

enum Outcome {
    Skipped,
    Transcribed(Transcript),
    Failed(Error),
}

/// What an item produced, and where it goes.
struct Transcript {
    target: Target,
    /// The media file transcribed; `None` for captions.
    media: Option<PathBuf>,
    skipped: usize,
    segments: Vec<Segment>,
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::time::Duration;

    use super::*;
    use crate::NoProgress;
    use crate::output::BuiltinFormat;

    /// A transcriber that always fails with the error its function builds.
    struct Failing(fn() -> Error);

    #[async_trait::async_trait]
    impl Transcriber for Failing {
        async fn transcribe(
            &self,
            _media: &Path,
            _progress: &dyn Progress<TranscribeEvent>,
        ) -> Result<Vec<Segment>> {
            Err((self.0)())
        }
    }

    #[cfg(unix)]
    struct RecordingTranscriber {
        log: std::path::PathBuf,
    }

    #[cfg(unix)]
    #[async_trait::async_trait]
    impl Transcriber for RecordingTranscriber {
        async fn transcribe(
            &self,
            media: &Path,
            _progress: &dyn Progress<TranscribeEvent>,
        ) -> Result<Vec<Segment>> {
            use std::io::Write;

            let id = media.file_stem().and_then(|stem| stem.to_str()).unwrap();
            let mut log = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.log)
                .unwrap();
            writeln!(log, "transcribe start {id}").unwrap();
            tokio::task::spawn_blocking(|| std::thread::sleep(Duration::from_millis(250)))
                .await
                .unwrap();
            let mut log = std::fs::OpenOptions::new()
                .append(true)
                .open(&self.log)
                .unwrap();
            writeln!(log, "transcribe end {id}").unwrap();
            Ok(vec![Segment::new(0.0, 1.0, id)])
        }
    }

    #[tokio::test]
    async fn missing_tools_stop_the_run_while_other_errors_fail_the_item() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let media = dir.join("a.mp3");
        std::fs::write(&media, b"").unwrap();
        let output = OutputMode::Flat(dir.join("out"));

        let broken_file = Tafrigh::builder(Failing(|| Error::Decode {
            path: "a.mp3".into(),
            message: "Invalid data found when processing input".into(),
        }))
        .output_mode(output.clone())
        .build();
        let report = broken_file
            .run([Input::Path(media.clone())], &NoProgress)
            .await
            .unwrap();
        assert_eq!(report.failures(), 1);

        let no_ffmpeg = Tafrigh::builder(Failing(|| {
            Error::tool(
                "ffmpeg",
                Path::new("ffmpeg"),
                std::io::ErrorKind::NotFound.into(),
            )
        }))
        .output_mode(output)
        .build();
        let err = no_ffmpeg
            .run([Input::Path(media)], &NoProgress)
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::ToolUnavailable { tool: "ffmpeg", .. }),
            "{err:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn prefetches_the_next_remote_download_during_transcription() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let log = dir.join("events.log");
        let script = dir.join("yt-dlp.sh");
        let script_body = r#"#!/bin/sh
if [ "$1" = "--flat-playlist" ]; then
  printf '%s\n' '{"entries":[{"id":"item1","title":"One","webpage_url":"https://example.com/item1"},{"id":"item2","title":"Two","webpage_url":"https://example.com/item2"}]}'
  exit 0
fi
template=
previous=
for arg in "$@"; do
  if [ "$previous" = "-o" ]; then template=$arg; fi
  previous=$arg
done
url=
for arg in "$@"; do url=$arg; done
case "$url" in
  *item1*) id=item1 ;;
  *item2*) id=item2 ;;
  *) exit 1 ;;
esac
path=$(printf '%s' "$template" | sed 's/%(id)s/'"$id"'/g; s/%(ext)s/wav/g')
mkdir -p "$(dirname "$path")"
printf '%s download start %s\n' "$(date +%s)" "$id" >> "__LOG__"
printf 'audio' > "$path"
printf '%s\n' "$path"
"#
        .replace("__LOG__", log.to_str().unwrap());
        std::fs::write(&script, script_body).unwrap();
        let mut permissions = std::fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&script, permissions).unwrap();

        let transcriber = RecordingTranscriber { log: log.clone() };
        let tafrigh = Tafrigh::builder(transcriber)
            .output(OutputWriter::new().formats([BuiltinFormat::Txt]))
            .output_mode(OutputMode::Flat(dir.join("outputs")))
            .ytdlp(YtDlp::new(dir.join("downloads")).program(&script))
            .build();
        let events = Mutex::new(Vec::new());
        let collect = |event: Event| events.lock().unwrap().push(event);
        let report = tafrigh
            .run(
                [Input::Url("https://example.com/playlist".into())],
                &collect,
            )
            .await
            .unwrap();
        assert_eq!(report.items.len(), 2);
        assert!(
            report
                .items
                .iter()
                .all(|item| matches!(item.status, ItemStatus::Transcribed { .. }))
        );

        let log_text = std::fs::read_to_string(&log).unwrap();
        let item2_download = log_text.find("download start item2").unwrap();
        let item1_end = log_text.find("transcribe end item1").unwrap();
        assert!(item2_download < item1_end, "{log_text}");

        let item_events: Vec<_> = events
            .lock()
            .unwrap()
            .iter()
            .filter_map(|event| match event {
                Event::ItemStarted { item, .. } => Some(("started", item.id.to_string())),
                Event::Downloading { item } => Some(("downloading", item.id.to_string())),
                Event::ItemFinished { item, .. } => Some(("finished", item.id.to_string())),
                _ => None,
            })
            .collect();
        assert_eq!(
            item_events,
            vec![
                ("started", "item1".into()),
                ("downloading", "item1".into()),
                ("finished", "item1".into()),
                ("started", "item2".into()),
                ("downloading", "item2".into()),
                ("finished", "item2".into()),
            ]
        );
    }

    /// Reports that all audio was sent, then takes as many milliseconds as the number after
    /// `_` in the file name to finish.
    #[derive(Default)]
    struct Draining {
        log: Mutex<Vec<String>>,
        active: AtomicUsize,
        peak: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Transcriber for Draining {
        async fn transcribe(
            &self,
            media: &Path,
            progress: &dyn Progress<TranscribeEvent>,
        ) -> Result<Vec<Segment>> {
            let id = media.file_stem().unwrap().to_string_lossy().into_owned();
            let millis: u64 = id.split('_').nth(1).unwrap().parse().unwrap();
            let now = self.active.fetch_add(1, SeqCst) + 1;
            self.peak.fetch_max(now, SeqCst);
            self.log.lock().unwrap().push(format!("start {id}"));
            progress.report(TranscribeEvent::Segmented { chunks: 1 });
            tokio::time::sleep(Duration::from_millis(millis)).await;
            self.log.lock().unwrap().push(format!("end {id}"));
            self.active.fetch_sub(1, SeqCst);
            Ok(vec![Segment::new(0.0, 1.0, &id)])
        }
    }

    #[tokio::test]
    async fn next_items_start_while_one_waits_for_its_last_answers() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let inputs: Vec<Input> = ["a_300", "b_50", "c_50", "d_50"]
            .into_iter()
            .map(|name| {
                let path = dir.join(format!("{name}.mp3"));
                std::fs::write(&path, b"").unwrap();
                Input::Path(path)
            })
            .collect();
        let transcriber = Arc::new(Draining::default());
        let tafrigh = Tafrigh::builder(transcriber.clone())
            .output(OutputWriter::new().formats([BuiltinFormat::Txt]))
            .output_mode(OutputMode::Flat(dir.join("out")))
            .build();
        let finished = Mutex::new(Vec::new());
        let collect = |event: Event| {
            if let Event::ItemStarted { ref item, .. } = event
                && &*item.id == "c_50"
            {
                assert!(
                    dir.join("out/b_50.txt").exists(),
                    "the second transcript should already be durable"
                );
            }
            if let Event::ItemFinished { item, .. } = event {
                finished.lock().unwrap().push(item.id.to_string());
            }
        };
        let report = tafrigh.run(inputs, &collect).await.unwrap();

        // The quick items run one after another while the first one finishes; never more
        // than two at once.
        assert_eq!(
            *transcriber.log.lock().unwrap(),
            [
                "start a_300",
                "start b_50",
                "end b_50",
                "start c_50",
                "end c_50",
                "start d_50",
                "end d_50",
                "end a_300"
            ]
        );
        assert_eq!(transcriber.peak.load(SeqCst), 2);
        // Results still come in input order.
        let order = ["a_300", "b_50", "c_50", "d_50"];
        assert_eq!(*finished.lock().unwrap(), order);
        let ids: Vec<&str> = report.items.iter().map(|item| &*item.item.id).collect();
        assert_eq!(ids, order);
        assert!(dir.join("out/d_50.txt").exists());
    }

    #[tokio::test]
    async fn skipped_items_keep_their_place_and_are_left_alone() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let names = ["a_200", "b_10", "c_10", "d_10"];
        // b and d were transcribed by an earlier run.
        for done in ["b_10", "d_10"] {
            std::fs::write(out.join(format!("{done}.txt")), "earlier run").unwrap();
        }
        let inputs: Vec<Input> = names
            .into_iter()
            .map(|name| {
                let path = dir.join(format!("{name}.mp3"));
                std::fs::write(&path, b"").unwrap();
                Input::Path(path)
            })
            .collect();
        let transcriber = Arc::new(Draining::default());
        let tafrigh = Tafrigh::builder(transcriber.clone())
            .output(OutputWriter::new().formats([BuiltinFormat::Txt]))
            .output_mode(OutputMode::Flat(out.clone()))
            .skip_existing(true)
            .build();
        let outcomes = Mutex::new(Vec::new());
        let collect = |event: Event| match event {
            Event::ItemFinished { item, .. } => {
                outcomes
                    .lock()
                    .unwrap()
                    .push(format!("finished {}", item.id));
            }
            Event::ItemSkipped { item, .. } => {
                outcomes
                    .lock()
                    .unwrap()
                    .push(format!("skipped {}", item.id));
            }
            _ => {}
        };
        let report = tafrigh.run(inputs, &collect).await.unwrap();

        // c starts while a finishes; skipped items never reach the transcriber.
        assert_eq!(
            *transcriber.log.lock().unwrap(),
            ["start a_200", "start c_10", "end c_10", "end a_200"]
        );
        assert_eq!(
            *outcomes.lock().unwrap(),
            [
                "finished a_200",
                "skipped b_10",
                "finished c_10",
                "skipped d_10"
            ]
        );
        let statuses: Vec<(&str, bool)> = report
            .items
            .iter()
            .map(|item| (&*item.item.id, matches!(item.status, ItemStatus::Skipped)))
            .collect();
        assert_eq!(
            statuses,
            [
                ("a_200", false),
                ("b_10", true),
                ("c_10", false),
                ("d_10", true)
            ]
        );
        assert_eq!(
            std::fs::read_to_string(out.join("b_10.txt")).unwrap(),
            "earlier run"
        );
        assert!(out.join("c_10.txt").exists());
    }
}
