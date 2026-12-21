# <img src="docs/media/icon.svg" alt="" width="40"> metermate

spot parking enforcement vehicles from an IP camera and alert fast enough to move the car.

![metermate dark OLED annotated detection frame](docs/media/hero.webp)

status: active | tags: hardware, ai

a street camera spends almost all day looking at parked cars, so running a detector on every frame wastes CPU and floods notifications. metermate gates inference behind a lightweight substream motion model, pulls full-resolution crops only when something moves, classifies subjects locally with ONNX Runtime, and publishes verdicts in ~1.5s while idling near 4% of one CPU core.

## features

- **gated CPU cascade**: decodes the camera substream for motion (~4% of one CPU core and ~155 MB RSS at idle) and runs YOLO + CLIP only when motion fires inside the ROI; runs on plain CPUs with no GPU required.
- **multi-subject local recognition**: matches configured subjects (such as SFMTA Go-4 interceptors or street sweepers) using local ONNX models and cosine-similarity reference sets, with no cloud calls.
- **protected-vehicle awareness**: tracks whether your parked vehicle occupies its space and attaches proximity (`adjacent`, `near`, `far`, `away`) to each sighting.
- **MQTT, Home Assistant, and ntfy alerts**: emits Home Assistant MQTT auto-discovery topics per subject and outcome, and posts phone alerts with evidence crops via ntfy.
- **built-in browser workspace**: serves a live annotated stream, interactive ROI and perspective-scale editor, harvest crop browser, event clip viewer, and browser labelling loop (`--label`) on one port.
- **scheduled active hours**: restricts crop harvesting, clip recording, or RTSP ingest to local-time windows and can unload model weights while closed.

## quick start

install the prebuilt Linux binary via [reap](https://github.com/khimaros/reap) (or download `metermate-<version>-<target>.tar.gz` and verify `SHA256SUMS` from GitHub Releases):

```sh
reap install github.com/khimaros/metermate
metermate --version
```

prepare configuration and run a dry-run replay without a camera or broker:

```sh
cp metermate.toml metermate.local.toml   # edit camera host, credentials, and topics
make models                              # export models/detector.onnx and models/embedder.onnx once
metermate --source clip.mp4 --dry-run    # preview at http://127.0.0.1:8420/
```

manual tarball verification (matching [.github/release-notes.md](.github/release-notes.md)):

```sh
sha256sum -c SHA256SUMS --ignore-missing
tar -xzf metermate-<version>-<target>.tar.gz
```

## usage

```sh
metermate                                # run against metermate.local.toml (or metermate.toml)
metermate --source clip.mp4 --dry-run    # replay a video file with no camera or MQTT broker
metermate --debug-detector               # show every detector box ungated for camera tuning
metermate --notify-test                  # send a test ntfy notification and print the server reply
metermate --embed                        # pre-embed harvested crops ahead of browser labelling
metermate --label go4                    # label crops in a browser and measure separation
metermate --retrain                      # write trained reference files from current labels
```

see [docs/guide.md](docs/guide.md) for full RTSP/systemd deployment, preview stream modes, event recording, active-hours syntax, MQTT/ntfy payloads, and the labelling/retraining workflow, and [metermate.toml](metermate.toml) for every documented setting.

## architecture

```text
RTSP substream -> motion gate -> ONNX detect -> CLIP classify -> track -> MQTT / HA / ntfy
 640x480 (~6%)    0.2ms/frame    main-stream    local cosine     dwell    ~1.5s latency
                                 gated crop     margin vote
```

metermate probes both RTSP streams at startup so resolution and aspect ratio come from the camera rather than compiled constants. the motion gate absorbs stationary cars into a background model; only moving regions inside the configured ROI trigger a high-resolution crop from the main stream, stage-1 YOLO detection, stage-2 CLIP embedding comparison, and multi-look temporal confirmation before publishing.

caveats:

- **runtime requirements**: Linux with `ffmpeg` on `PATH` and exported ONNX models (`models/detector.onnx`, `models/embedder.onnx`) generated via `make models` or copied from another host.
- **scope**: watches one camera per process and targets daytime enforcement through window glass; night operation and multi-camera support are deferred.
- **privacy by design**: reads no license plates, identifies no individuals, and treats the camera as read-only by default.

## development

toolchains are pinned in [mise.toml](mise.toml):

```sh
mise install
make                      # release binary at target/release/metermate
make lint                 # cargo fmt, clippy, and ruff checks
make test                 # rust unit tests and release/media checks
make test-e2e             # python end-to-end suite (no camera needed)
make precommit            # full pre-commit gate
make media                # regenerate docs/media/hero.webp
make release              # package reap-compatible tarball + SHA256SUMS into dist/
make bump                 # file-only version bump (LEVEL=patch|minor|major or VERSION=X.Y.Z)
make clean                # remove build outputs, dist/, and caches
make clean-intermediates  # remove target/debug and intermediates, keep release binary
```

see [docs/guide.md](docs/guide.md), [REQUIREMENTS.md](REQUIREMENTS.md), [DESIGN.md](DESIGN.md), [ROADMAP.md](ROADMAP.md), and [CONTRIBUTING.md](CONTRIBUTING.md).
