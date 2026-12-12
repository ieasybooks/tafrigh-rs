# tafrigh

Transcribe audio and video into subtitles and text. A Rust rewrite of [tafrigh](https://github.com/ieasybooks/tafrigh).

- **Transcribers:** [Wit.ai](https://wit.ai) online, or on your own machine: [Cohere Transcribe](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Arabic 07-2026 or 2.0), [Audar-ASR V1](https://github.com/AudarAI/Audar-ASR-V1) or [TinyASR](https://github.com/dkaraush/tinyasr). It can also retrieve existing YouTube captions.
- **Inputs:** files, folders, and URLs supported by yt-dlp.
- **Outputs:** txt, srt, vtt, csv, tsv, and json, with optional word-level timings.

## Install

### Release archives

Download the archive for your platform from the [latest release](https://github.com/ieasybooks/tafrigh-rs/releases/latest), extract it, and put `tafrigh` on your `PATH`.

- Archives include Cohere and Audar, with Metal on macOS.
- On Linux with an NVIDIA GPU, pick the `-cuda12` or `-cuda13` archive that matches your CUDA version ([requirements](docs/guide.md#gpus)).
- Archives don't include TinyASR, because it is GPL-3.0. To use TinyASR, install with Cargo.

### Cargo

Rust 1.99 or newer is required. Wit and YouTube are always included; features add the local transcribers:

```sh
cargo install tafrigh-cli --locked
cargo install tafrigh-cli --locked --features cohere
cargo install tafrigh-cli --locked --features tinyasr
```

- `cohere` and `audar` need CMake and a C++ compiler. `audar` also needs libclang.
- `cuda` adds NVIDIA GPU support to Cohere and Audar, and needs the CUDA toolkit.
- `tinyasr` needs nothing beyond Rust. A build that includes it is GPL-3.0 as a whole.
- Features combine, for example `--features audar,cuda` or `--features cohere,tinyasr`.

### Other tools

- [ffmpeg](https://ffmpeg.org/download.html) to transcribe audio, with any transcriber except YouTube. Wit's default Opus uploads need an ffmpeg with libopus (most builds have it).
- [yt-dlp](https://github.com/yt-dlp/yt-dlp/wiki/Installation) for URLs.
- [Deno](https://deno.com) or [Node.js 22+](https://nodejs.org) for YouTube ([Node setup](https://github.com/ieasybooks/tafrigh-rs/blob/main/docs/guide.md#javascript-runtime-for-youtube)).

From this checkout, `mise install ffmpeg yt-dlp` installs the latest stable ffmpeg and latest nightly yt-dlp. Update them with `mise upgrade ffmpeg yt-dlp`.

## Usage

Choose `--transcriber wit`, `cohere`, `audar`, `tinyasr` or `youtube` explicitly for each run. Backends never switch automatically.

Transcripts go beside the input by default:

- `-o` writes them to a mirrored output folder, and `-r` includes subfolders.
- `--skip-existing` skips an item only when all requested outputs exist. Otherwise, existing outputs are overwritten.

### Wit.ai

1. Create an app on [wit.ai](https://wit.ai) in the language you want to transcribe.
2. Copy its **Client Access Token** from the app's settings.
3. For more throughput, add tokens from more apps in the same language.

```sh
export TAFRIGH_WIT_TOKENS=TOKEN_A,TOKEN_B

tafrigh lecture.mp3 --transcriber wit
tafrigh lectures/ --transcriber wit -r -o transcripts -f srt,txt
tafrigh "https://www.youtube.com/playlist?list=…" --transcriber wit --skip-existing
```

### Cohere Transcribe

Runs on your machine, on its GPU when there is one.

- The default is Cohere Transcribe Arabic 07-2026 (`q8_0`, 2.41 GB). Use `v2-q8_0` for Cohere Transcribe 2.0 (2.35 GB) or `v2-nano-q4_k_m` for the smallest 2.0 Nano model (335 MB). Models download on first use.
- Each chunk becomes one subtitle cue, up to 30 s of speech (29 s for `v2-*` models). V2 and Nano can also write one cue per word with `--words`.

```sh
tafrigh lecture.mp3 --transcriber cohere
tafrigh lecture.mp3 --transcriber cohere --model v2-nano-q4_k_m --device cpu -f srt --words
tafrigh lectures/ --transcriber cohere --model v2-q8_0 -r -o transcripts -f srt,txt
```

See the [Cohere guide](docs/guide.md#cohere-transcribe) for variants, devices and speed.

### Audar-ASR V1

An Arabic transcriber with Turbo and Flash models, included in release archives.

- **First run:** the default Turbo Q8_0 downloads a 2.17 GB decoder and its required 0.64 GB BF16 audio encoder.
- **Output:** one cue per chunk of up to 29 s of speech, without word timings.

```sh
tafrigh lecture.mp3 --transcriber audar
tafrigh lecture.mp3 --transcriber audar --model flash-q8_0
```

See the [Audar guide](docs/guide.md#audar-asr-v1) for accuracy, speed, local model pairs and model license limits.

### TinyASR

Arabic on the CPU, with word timings, using a 31 MB model. It needs a build with the `tinyasr` feature ([Cargo](#cargo)).

```sh
tafrigh lecture.mp3 --transcriber tinyasr -f srt --words
```

See the [TinyASR guide](docs/guide.md#tinyasr).

### YouTube captions

Retrieves existing captions in one subtitle language. It needs yt-dlp, but no Wit tokens or ffmpeg.

```sh
tafrigh "https://www.youtube.com/watch?v=…" --transcriber youtube --language ar -f txt,srt
```

- Manual captions take precedence over original automatic captions.
- Missing captions fail that item; playlists continue.

See the [YouTube captions guide](docs/guide.md#youtube-captions) for word timings and output placement.

## Library

Add the core library, a recognizer (here Wit.ai) and a Tokio runtime to an application:

```sh
cargo add tafrigh tafrigh-wit
cargo add tokio --features macros,rt-multi-thread
```

```rust
use tafrigh::segment::silero::{SileroConfig, SileroSegmenter};
use tafrigh::{ChunkOptions, ChunkedTranscriber, NoProgress, Transcriber};
use tafrigh_wit::{WitConfig, WitRecognizer};

let recognizer = WitRecognizer::new(WitConfig::new(["TOKEN_A", "TOKEN_B"])).await?;
let segmenter = SileroSegmenter::new(SileroConfig::default())?;
let transcriber = ChunkedTranscriber::new(segmenter, recognizer, ChunkOptions::default())?;
let segments = transcriber.transcribe("lecture.mp3".as_ref(), &NoProgress).await?;
for segment in &segments {
    println!("{:.1}-{:.1} {}", segment.start, segment.end, segment.text);
}
```

- `tafrigh-cohere`, `tafrigh-audar`, `tafrigh-tinyasr` and `tafrigh-youtube` provide the other backends.
- `tafrigh::Tafrigh::builder` turns files, folders and URLs into transcript files.

See the [library guide](https://github.com/ieasybooks/tafrigh-rs/blob/main/docs/guide.md#using-it-as-a-library) and the [API documentation](https://docs.rs/tafrigh).

## Documentation

- [User guide](https://github.com/ieasybooks/tafrigh-rs/blob/main/docs/guide.md): output layouts, reusable options, benchmarks, and library examples.
- [CLI reference](docs/cli.md): every option and exit code. Also available through `tafrigh --help`.
- [Man page](docs/tafrigh.1): included in release archives.
- API documentation: [`tafrigh`](https://docs.rs/tafrigh), [`tafrigh-wit`](https://docs.rs/tafrigh-wit), [`tafrigh-cohere`](https://docs.rs/tafrigh-cohere), [`tafrigh-audar`](https://docs.rs/tafrigh-audar), [`tafrigh-tinyasr`](https://docs.rs/tafrigh-tinyasr) and [`tafrigh-youtube`](https://docs.rs/tafrigh-youtube).

Install shell completions, then follow any printed setup instructions (replace `zsh` with your shell):

```sh
tafrigh completions zsh --install
```

## Development

Workspace builds include the Cohere and Audar recognizers and the bundled llama.cpp runtime, which share transcribe.cpp's ggml. They need:

- CMake (pinned in mise)
- a C++ compiler
- libclang with its builtin headers ([native build notes](crates/tafrigh-llama/README.md))

Ordinary tests do not need model weights. Install the configured tools with mise, then run the checks from the repository root:

```sh
mise install
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

See [AGENTS.md](https://github.com/ieasybooks/tafrigh-rs/blob/main/AGENTS.md) for project conventions and the [development notes](https://github.com/ieasybooks/tafrigh-rs/blob/main/docs/guide.md#development) for CLI documentation, fixtures, and releases.

## License

tafrigh is MIT. Its bundled and downloaded parts:

- **Silero model** (bundled): MIT.
- **FireRedVAD model and normalization statistics** (bundled): Apache-2.0 ([sources and licenses](crates/tafrigh/assets/NOTICE.firered-vad.md)).
- **transcribe.cpp and ggml** (Cohere builds, a pinned source bundle with local CUDA fixes): MIT ([third-party notices](crates/tafrigh-cohere/THIRD-PARTY-LICENSES.md)).
- **llama.cpp runtime** (Audar builds): MIT, with Rust bindings under MIT OR Apache-2.0 ([notices](crates/tafrigh-llama/THIRD-PARTY-LICENSES.md)).
- **Cohere weights** (downloaded): Apache-2.0.
- **Audar weights** (downloaded): Turbo uses the AudarAI Community License v1.0 and Flash the AudarAI Open License v1.0 ([Audar license notes](crates/tafrigh-audar/THIRD-PARTY-LICENSES.md)).
- **TinyASR** (optional): the `tafrigh-tinyasr` and `tafrigh-tinyasr-runtime` crates and the models they download are GPL-3.0-or-later. Release archives don't include them, and a build with the `tinyasr` feature is GPL-3.0-or-later as a whole.
