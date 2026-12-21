.DEFAULT_GOAL := build
.PHONY: build dev run test test-e2e test-release bump release media eval transits score endtoend precommit fmt lint clean \
	clean-build clean-intermediates clean-deps models record logo prepare embed label retrain

CARGO ?= cargo
BIN   := target/release/metermate
E2E   := tests/e2e

# `make clean-build`: besides `cargo clean`, release staging and the test
# runner's and ruff's caches, which the next run writes again.
CLEAN_BUILD := dist .pytest_cache .ruff_cache $(E2E)/.pytest_cache $(E2E)/.ruff_cache
# `make clean-intermediates`: target less the files at the top of each
# release/ dir, where $(BIN) is. the next build compiles every crate again
CLEAN_INTERMEDIATES := target
# `make clean-deps`: the e2e uv environment (`make test-e2e` syncs it) and the
# ultralytics checkpoints in models/upstream, which only a re-export reads and
# which `make models/detector.onnx` downloads again. the exported .onnx files
# stay: re-exporting needs a torch download larger than they are, and the
# README says to copy them between machines instead. data/eval and sets/ are
# recordings and hand labels, and no target takes them.
CLEAN_DEPS := $(E2E)/.venv models/upstream

build:
	$(CARGO) build --release

dev:
	$(CARGO) build

run: dev
	$(CARGO) run

# fetch and export both models. offline tooling: the runtime never needs python
# or torch, so this deliberately runs in throwaway uv environments.
#
# the embedder was missing from here for a while, which made it undiscoverable:
# `--label` and `--measure` need it and the only way to get it was to know that
# tools/export_embedder.py existed.
models: models/detector.onnx models/embedder.onnx

models/detector.onnx:
	uv run --with ultralytics --with onnx --with onnxslim --python 3.12 \
		python tools/export_model.py

# 351 MB, and the download of torch to produce it is larger again. on a second
# machine, copying the exported file over is usually faster than re-exporting.
models/embedder.onnx:
	uv run --with torch --with transformers --with onnx --python 3.12 \
		python tools/export_embedder.py

# replay a recorded clip and report what was found. a measurement rather than a
# pass/fail test, so it is not part of precommit:
#   make eval CLIP=data/eval/<stamp>-sub.mp4
# stdlib only, so no dependency list is needed.
eval: build
	uv run --python 3.12 python tools/eval.py $(CLIP) $(EVAL_ARGS)

# record both streams at once into data/eval. the pair matters: the eval needs
# the substream the gate saw and the main stream its crops came from, covering
# the same minutes.
#   make record SECS=600
#   make record RECORD_ARGS="--at 19:30"
SECS ?= 600
record:
	uv run --python 3.12 python tools/record.py --secs $(SECS) $(RECORD_ARGS)

# pull the moments a vehicle actually transits the scene out of a clip, for
# hand labelling. STAMP names a recorded pair in data/eval:
#   make transits STAMP=20260912-103138
transits:
	uv run --with onnxruntime --with numpy --with pillow --with scipy --python 3.12 \
		python tools/label.py data/eval/$(STAMP)-sub.mp4 data/eval/$(STAMP)-main.mp4 \
		data/eval/$(STAMP)-events $(TRANSITS_ARGS)

# recall and false positives, from a manifest whose `truth` fields are filled in.
score:
	uv run --python 3.12 python tools/score.py $(LABELS)

# the same labels, asked of the whole pipeline: did a crop of each transit
# actually reach the harvest, and was each crop taken of something moving.
# builds, because it replays the real binary:
#   make endtoend STAMP=20260912-103138
#
# numpy and scipy are for the precision half, which runs its own motion scan
# rather than trusting the labels. `--no-precision` drops both.
endtoend: build
	uv run --with numpy --with scipy --python 3.12 python tools/endtoend.py \
		$(E2E)/fixtures/labels/$(STAMP).json data/eval/$(STAMP)-sub.mp4 $(E2E_ARGS)

# the four steps of a labelling round, in the order they are run.
#
# everything before these happens in the browser: crops are labelled on the
# preview's crops tab and passages are marked on its events tab. these are
# what turns that into a trained file, and they are apart because the costs
# are: `prepare` is a detector pass per marked passage, `embed` is the
# embedder over every crop it has not seen, `label` is a person looking,
# `retrain` is measuring everything labelled so far.
#
# `embed` and `label` cover the same ground `retrain` does: `[harvest] dir`
# and every set under `[train] sets`. `label` embeds whatever `embed` was
# not run for, so skipping it costs a wait before the page opens and nothing
# else.
#
# **`label` is not optional.** a cut passage arrives unlabelled, and an
# unlabelled crop is counted as street: a retrain straight after a prepare
# scores the go-4 that was just cut as a false positive.
#
#   make prepare    # cut every marked passage into sets/
#   make embed      # embed the harvest and every set, ahead of the browser
#   make label      # label the harvest and every set at once, in the browser
#   make retrain    # then train every configured subject over the lot
#
# SETS narrows `embed` and `label` to the roots it names:
#   make label SUBJECT=waymo SETS=sets/waymo
#   make embed SETS="data/crops sets/go4"
SUBJECT ?= go4
SETS    ?=
ROOTS   := $(addprefix --harvest ,$(SETS))
prepare: build
	$(BIN) --prepare

embed: build
	$(BIN) --embed $(ROOTS)

label: build
	$(BIN) --label $(SUBJECT) $(ROOTS)

retrain: build
	$(BIN) --retrain

# render the mark from the vector.
#
# **assets/logo.svg is the mark**, drawn by hand, and the pngs are renders of
# it -- nothing regenerates the curves. the favicon is compiled into the binary,
# so a rebuild follows this.
logo: assets/logo.png assets/favicon.png

assets/logo.png: assets/logo.svg
	inkscape $< --export-type=png --export-filename=$@ --export-width=512 --export-height=512

assets/favicon.png: assets/logo.svg
	inkscape $< --export-type=png --export-filename=$@ --export-width=64 --export-height=64

test: test-release
	$(CARGO) test

test-release:
	python3 -m unittest discover -s tests -p 'test_*.py'

# regenerate deterministic dark-mode hero media from the real web preview server.
media: build
	python3 tools/capture_media.py

# bump Cargo.toml + local Cargo.lock entry (file-only, no git mutations).
# defaults to a minor bump (patch -> 0); override with LEVEL=patch|minor|major or VERSION=X.Y.Z.
LEVEL   ?= minor
VERSION ?=
bump:
	python3 tools/bump.py --level "$(LEVEL)" $(if $(VERSION),--version "$(VERSION)")

# package a reap-compatible release tarball and SHA256SUMS into dist/.
TARGET ?= $(shell rustc -vV | awk '/^host:/ {print $$2}')
TAG    ?= v$(shell python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["package"]["version"])')
release: build
	@name="metermate-$(TAG)-$(TARGET)"; \
	rm -rf "dist/$$name" "dist/$$name.tar.gz"; \
	mkdir -p "dist/$$name"; \
	cp "$(BIN)" "dist/$$name/"; \
	for f in LICENSE README.md metermate.toml; do [ -f "$$f" ] && cp "$$f" "dist/$$name/"; done; \
	tar -C dist -czf "dist/$$name.tar.gz" "$$name"; \
	rm -rf "dist/$$name"; \
	(cd dist && LC_ALL=C sha256sum metermate-*.tar.gz > SHA256SUMS)

# end to end tests drive the real binary, so they need the release build
test-e2e: build
	cd $(E2E) && uv run pytest -v

fmt:
	$(CARGO) fmt --all

lint:
	$(CARGO) fmt --all -- --check
	$(CARGO) clippy --all-targets -- -D warnings
	cd $(E2E) && uv run ruff check . ../test_release_workflow.py ../test_brand_media.py ../../tools/bump.py ../../tools/capture_media.py
	cd $(E2E) && uv run ruff format --check . ../test_release_workflow.py ../test_brand_media.py ../../tools/bump.py ../../tools/capture_media.py

# builds too, so the release binary on disk always matches what was just
# linted and tested. leaving it out meant measuring a stale binary twice.
precommit: lint test build

clean-build:
	$(CARGO) clean
	rm -rf $(CLEAN_BUILD)
	find . -name __pycache__ -type d -not -path './target/*' -prune -exec rm -rf {} +

clean-intermediates:
	for t in $(CLEAN_INTERMEDIATES); do [ ! -d $$t ] || { \
		find $$t -regextype posix-extended ! -type d ! -name CACHEDIR.TAG \
			\( -name '*.d' -o ! -regex "$$t/([^/]+/)?release/[^/]+" \) -delete && \
		find $$t -mindepth 1 -type d -empty -delete; } || exit 1; done
	find . -name __pycache__ -type d -not -path './target/*' -prune -exec rm -rf {} +

clean-deps:
	rm -rf $(CLEAN_DEPS)

clean: clean-build clean-deps
