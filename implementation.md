# turboCLI implementation

LGPL runner for diffusion image generation: two thin front-ends (`cli.py` one-shot, `server.py`
resident HTTP) over one shared core, engines as **pure declaration modules** discovered at
startup, and weight-placement strategy behind a **string-named backend seam** (`backend/<mode>/`,
external, may be GPL — e.g. `turbo-offloader`). The design goals are fast cold and warm starts,
one code path for CLI and server, and adding a model in a handful of declaration lines.

**Style:** code and comments wrap at 99 columns.

**Scope:** this file describes the code as it is now; measures, comparisons and things tried
go in [doc/observation.md](doc/observation.md).

**New here?** `dummy.md` is the plain-English introduction — what turboCLI does and why, step by
step, no diffusion background required. It is kept up to date with each iteration of this doc.
To use turboCLI rather than read about it, see `MANUAL.md`.

**This document is updated with each turboCLI iteration.** It details the implementation so an
experienced developer (or an LLM) can dig into specifics quickly. For the offload backend's own
internals read `turbo-offloader`'s `implementation.md`; its `dummy.md` explains diffusion and
offloading in plain English. A change to what turboCLI offers (an engine, a capability, a new
benchmark) updates `feature.md` too: its top features, strongest first, and when to use turboCLI
or Comfy CLI. Each claim there is one this document or a measure backs, and ComfyUI is described
as fairly as turboCLI.

## Layout

```
turboCLI/
  runner/            the LGPL Python package
    cli.py           one-shot argv front-end
    server.py        HTTP front-end (threads, preemption, idle release)
    core.py          shared engine: discovery, resident-pipe cache, one generation
    install.py       online installer + engine registry + reference-counted remove
    check.py         install verifier (torch-free)
    align.py         the align fix: an edit's zoom and shift undone (torch-free, cv2)
    color.py         the color fix: an edit's tones matched back (torch-free, numpy)
    preview.py       an image's step previews, in its output file while it samples
    video.py         a video engine's frames and sound written to an mp4 (torch-free, PyAV)
    engine/          one declaration module per engine (+ _*.py helpers, not engines): the mask /
                     mask-apply / mask-birefnet / mask-lucida / mask-inspyrenet, esrgan-upscale and
                     adjust "compute" engines live here too, over the _mask / _apply / _segment /
                     _options helpers; _comfy holds what the comfy engines share
  bash/
    python/          build.sh / check.sh -- bundled standalone CPython + uv
    turbo/           build/install/remove/check/check-model/server/text-to-image/image-to-image/
                     text-to-video/reference-to-video/image-to-mask/image-apply-mask/image-adjust,
                     request.sh the request these last send to a server
  backend/           EMPTY in-repo (a .gitignore placeholder); build.sh grafts the offloader here
  doc/               plan docs, kept as records after implementation; observation.md, the
                     measures, comparisons and takes as recorded
  test/
    unit.sh          the unit tests, their coverage and their benchmarks (test/README.md)
    unit/            a file per module of runner/, a class per function; helper.py what they share,
                     check.py and bench.py against coverage.tsv and benchmark.tsv
    run.sh           the suite: same images, no slower, per engine or all (test/README.md)
    comfy.py         its ComfyUI side: a template graph per comfy engine, PSNR
    fill.py          holds the GPU's memory but what --free leaves
    modal.sh         the suite on Modal GPUs, one container per engine at once
    modal_app.py     the Modal app modal.sh starts: the image, the CPU and GPU containers
    comfyui.sh       ComfyUI as the image holds it, on turboCLI's torch
    reference/       each machine's md5s and timings, committed
    results/         a run's images, logs and summary (not committed)
    old/             the suite's inputs, and a README for the mask checks by hand
```

Deployed layout (created by `bash/turbo/build.sh` under `$SKY_PATH_BIN/gg.omega`):

```
gg.omega/
  python/                          standalone CPython + uv (bash/python/build.sh)
  cache/uv, cache/huggingface      build/download caches (HF cache trimmed after install)
  turbo/
    .commit                        pinned turboCLI commit marker (the check.sh contract)
    .venv/                         relocatable uv venv
    runner/  bash/                 the pinned turboCLI clone
    backend/offloader/             turbo-offloader's package, grafted at build time
    model/<Name>/                  canonical diffusers copies, shared across engines
    model/<Name>/lora/             engine-declared LoRAs beside the base
    engine/<id>/engine.json        per-engine registry (+ scaffold for comfy engines)
```

## The three-stage install

1. **`bash/python/build.sh`** — downloads python-build-standalone + uv into `gg.omega/python`.
   macOS detects the *hardware* arch (`sysctl hw.optional.arm64`) so Rosetta never picks x86_64.
   `bash/python/check.sh` verifies the exact interpreter version.
2. **`bash/turbo/build.sh <cpu|cuda|mps> [latest]`** — deploys turboCLI itself. Shallow-clones
   the pinned turboCLI commit (writes it to `.commit`, strips `.git`), shallow-clones the pinned
   turbo-offloader commit and moves its `offloader/` package to `backend/` (build.sh:203-207),
   creates a relocatable uv venv, then installs the pinned stack: torch from the per-renderer
   wheel index (cu130 / PyPI-mps / cpu), the HF stack, diffusers from a pinned git commit, and
   the comfy wheels (`comfy-kitchen` everywhere, `comfy-aimdo` CUDA-only). Every pin lives
   inline in build.sh — no requirements.txt — "so a build six months from now resolves the same
   stack" (build.sh:43-44). A diffusers bump can add an argument to what its pipelines call on
   the offloader's stand-ins for a transformer (v0.44.0: `cache_context(timestep=)`), so run every
   comfy engine built on a diffusers pipeline. numpy is pinned for numba, which refuses one newer
   than it knows: uv then takes a numba from 2021, which has no build for our Python. `latest`
   drops all pins with a "not reproducible" warning.
   `model/` and `engine/` are detached to `.turbo-model`/`.turbo-engine` before the wipe and
   reattached after (build.sh:178-211), so a rebuild never re-downloads ~20 GB of weights.
3. **`bash/turbo/install.sh <engine> <renderer> [dtype] [inference] [offload] [slicing]
   [ComfyUI dir] [token]`** → `python -m runner.install` — the only ONLINE step (exports `HF_HOME`,
   `hf-transfer`); generation itself runs with `HF_HUB_OFFLINE=1`. The renderer and the three
   options after the dtype download nothing: they are recorded in the engine's registry entry so
   a host can offer them back, see `install.py` below. The token (for a gated repo, e.g. the FLUX.2
   klein 9B ones) is exported as `HF_TOKEN` for that run only: it never reaches the Python argv
   or the record. A gated download without it ends in one actionable message (`_gated_repo`),
   not a traceback.

`bash/turbo/check.sh` (turboCLI installed?) and `check-model.sh` (engine installed? `list`) are
the machine contracts a host app polls: fixed one-line outputs + exit code 0/1, both torch-free
and venv-free so they run under the bundled python. `check-model SETTINGS:<engine>` and
`ENGINES:<mode>` answer in several lines — `key: value` per recorded setting, plus `comfy:
<folder>` for a comfy engine installed inside an existing ComfyUI (so a reinstall passes it again
rather than moving the engine into our own folder), `<id> installed|absent` per engine of the
mode, plus `gated` when its download needs a token (`GATED`) so a host asks before it installs —
which is why they are queries of their own rather than more output on the installed check.
`check.sh` calls turboCLI installed only when the install's `.commit` equals its own pin (the
`commit` build.sh clones too), so an install updated by hand keeps the pinned `.commit`, or a host
reads turboCLI as not up to date.
`INFO:<engine>` prints the engine's `DESCRIPTION` and `URL` as `description:` and `url:`,
installed or not, so a host shows them before it installs one.

## The runner package

### `cli.py` — one-shot front-end

Builds a flat string-valued params dict from 14 argv flags (`cli.py:42-76`; defaults: mode
`text-to-image`, 512x512, duration 5, seed -1, inference -1, renderer `cpu`, offload
`offloader`, slicing `none`) and calls `core.generate(params, emit)`. Every input arrives via argv
flags — no shell interpolation; the wrappers pass `--prompt="$1"` in equals form so a prompt
starting with `-` is not read as a flag (`cli.py:26-28`). Two deliberate orderings:

- `from runner import core` happens **after** argparse (`cli.py:90-95`): importing core runs
  offload-backend discovery before torch (below), and deferring it keeps `--help` instant.
- Exit code is 0 only when `generate` returned True (image saved); an unexpected exception prints
  `ERROR: <traceback>` and exits 1 (`cli.py:97-104`).
- stdout is reconfigured to UTF-8 before anything prints (`cli.py:85`): on Windows, redirected
  stdout (a file, a pipe, Sky's process) defaults to cp1252, and a prompt outside it (Chinese)
  failed at the `generating` line with a UnicodeEncodeError.

Must run from the deployed dir — `backend/` is discovered relative to cwd and `model/`/`engine/`
are deduced from the runner's own path; the wrappers `cd` there (`cli.py:30-32`).

### `server.py` — HTTP front-end

A long-lived host that caches the model across generations. Owns only the server-specific
concerns — HTTP, locks, preemption, the idle watcher — and delegates the work to `core.generate`
(`server.py:23-32`). Its flags are parsed first (`server.py:47-68`): `--disable-pinned-memory`
sets `OFFLOADER_DISABLE_PINNED_MEMORY` for the offloader, as cli.py's does. Importing core
(`server.py:73`) then preserves the pre-torch invariant: nothing above it touches torch.

| endpoint | behavior |
|---|---|
| `GET /health` | `ok` (server.py:160-162) |
| `POST /generate` | urlencoded body → the SAME params dict cli builds (`parse_qs`, server.py:241-243); streams emit lines as a plain-text body |
| `POST /cancel` | bumps `latest_id` + `last_was_cancel`; never blocks (server.py:187-197) |
| `POST /clear` | cancel + acquire `gpu_lock` (30s timeout) + `release_pipe` (server.py:199-218) |
| `POST /shutdown` | responds, then shuts down on a thread (server.py:180-185) |
| `HEAD`, `POST`, `GET /file/<name>` | shared server only: whether its folder has a file, write it, read it (server.py:154-172, 220-239) |

- **Always-200 + streamed body**: the status line is sent before generating, so failure cannot be
  an HTTP code — "the client treats a `Saved:` line as success and anything else as failure"
  (server.py:245-250). TCP_NODELAY is set so each flushed progress line goes out at once
  (server.py:126-130); emit swallows client-gone write errors so the image still saves
  (server.py:252-258).
- **Latest-wins preemption**: requests run in their own threads (`ThreadingHTTPServer`, daemon,
  queue 64) but one generation touches the GPU at a time (`gpu_lock`). Each `/generate` claims
  `my_id = ++latest_id` (server.py:260-264); the in-flight job's `should_stop()` closure compares
  ids each step and returns `"cancel"` or `"supersede"` (server.py:281-286); a request that went
  stale while waiting for the lock emits `SUPERSEDED:` without running (server.py:271-277).
- **Idle watcher**: a daemon thread ticks every 30s and releases the resident pipe once idle
  longer than `--timeout` (default 600s); it *skips* (non-blocking acquire) when busy
  (server.py:97-118).
- **Port scan** (`--scan`): binds the first free port in `[--port, --port + --range - 1]`; the
  probe socket deliberately has no SO_REUSEADDR "so an in-use port reliably fails, including on
  Windows" (server.py:325-344).
- **Shared** (`--share`, `server.sh start <port> share`): for other machines. It listens on every
  interface, and each request but `/health` carries `Authorization: Bearer <TURBOCLI_TOKEN>`, 401
  without (server.py:143-152). Its current folder becomes a temporary one, removed at the end
  (server.py:348-353), so a distant request names its files alone (`output=x.png`) and core opens
  them as any path. Plain HTTP: the HTTPS is the host's, a proxy's or an SSH tunnel's.

### `install.py` — installer and registry

Deliberately does NOT import core: install is online and needs no GPU, so no backend discovery,
no CUDA init (`install.py:52-54`); it duplicates `default_folder()`/`engine_folder()` so
install/check stay torch-free (`install.py:68-82`). Heavy torch/diffusers imports happen only
inside the base-reinstall branch (`install.py:561-562`).

- **Registry**: `engine/<id>/engine.json` is the source of truth for "installed" — model name,
  pinned revision, LoRA list; for a comfy engine its component refs + scaffold source
  (`install.py:40-50`). No per-model-dir markers: a shared dir's revision is derived from any
  engine record referencing it (`_model_revision`, install.py:177). A comfy record whose
  components (role and path) no longer match the engine's `COMFY` is not installed, so an update
  that swaps a file is installed again rather than loading the old one (`_engine_installed`).
- **Run settings ride the record**: the renderer, dtype, inference, offload and slicing the
  install was given land in `settings`, written by `_write_engine` whatever record shape it is
  handed — so every path records them and a reinstall re-assigns them, download or not. They
  download nothing; `check-model SETTINGS:<engine>` reads them back for a host, and a record
  written before the block reads as `SETTINGS_DEFAULT` (`settings()`, install.py:71-90). The
  dtype is a *wish* once a base is present: `base_ok` skips the re-download, so nothing is
  recast and install says to `remove` first.
- **Stock install** (`install.py:655-760`): `--dtype default` copies the pinned repo as
  published into `model/<name>` (`snapshot_download` of `model_index.json` + the component
  folders, or the engine's `MODEL["allow_patterns"]`, no cast, no load: root-level single files
  and legacy formats skipped); a concrete dtype instead runs
  `from_pretrained(repo, revision=pin, torch_dtype=...)` → `save_pretrained` (the re-cast copy),
  for a declaration engine only: one with its own `load()` keeps the published files. Either way
  `model/<name>` is a self-contained canonical copy. Then fetch the engine's declared LoRAs into
  `model/<name>/lora/` and trim the HF cache for everything pulled — disk holds one copy, not
  cache+copy (install.py:747-760). Idempotent and selective: `base_ok` skips the base re-download
  when the registry already records the pinned revision, and only missing LoRAs are fetched
  (install.py:533-546) — installing `-lightning` over an existing base pulls just the LoRA.
- **Comfy install** (`_install_comfy`, install.py:360-459): reuse each COMFY component already
  under the ComfyUI install's `models/` (by its path or its `alias`), `hf_hub_download` only the
  missing ones *into that tree*, fetch the tiny SCAFFOLD (configs/tokenizer/scheduler, no
  weights) into `engine/<id>`, and write engine.json with `external` flagging weights outside our
  model folder. `external` is *diagnostic only* — nothing reads it; what actually protects a
  user's ComfyUI is `_gc`'s live `_under(path, default_folder())` guard, recomputed from the real
  path. Without `--comfy` a self-contained `model/ComfyUI/` layout is used - so a reinstall that
  forgets the folder moves the engine there and downloads every component again, which is why
  `check-model SETTINGS:` hands the folder back as `comfy:`. The scaffold is pruned after the fetch
  (`_prune_scaffold`) so narrowing `SCAFFOLD.allow_patterns` cannot leave orphans behind.
- **Removal and reinstall share one GC** (`_referenced` + `_gc`): delete what a record referenced
  that the registry no longer names — only models / LoRAs / comfy components no surviving engine
  references, and only files under our model folder. `_gc` is the single place expressing that
  policy. The two callers differ only in *when* they ask: `_remove` after dropping the entry (so
  `_registry()` = survivors), `_write_engine` after writing the new record (survivors *plus* it,
  so a plain reinstall never GCs what it just downloaded). Hooking `_write_engine` is what closes
  the old hole where a component dropped from `COMFY` vanished from the registry and could never
  be found again — see `doc/reinstall-prune-plan.md`.

### `check.py` — verifier

Reuses `install._discover` + `install._engine_installed`. "Light by design: no torch/diffusers
import, so it runs under the bundled python without the venv" (check.py:33-35).

### Mask engines — generate + apply as compute engines (image-to-mask / image-apply-mask)

Masks fold into the engine system as **compute engines**: engines that declare a
`run(ctx, params, emit) -> image` hook instead of a diffusers pipeline. `core.generate`
short-circuits to `run` right after mode validation — before the offload ladder and `get_pipe` —
so a mask call never touches the diffusion machinery (no offloader, no `progress_bar`) and leaves
the resident pipe untouched. `"run"` is in `_inherit._INHERITED`, so a variant inherits it. Two
modes, six engines:

- **`image-to-mask`** generates an 8-bit grayscale mask/matte. `mask` (torch-free pixel-diff or
  grown-box masks via `mode=default|region`, `_mask.build_mask`) diffs an edit against its
  reference; the three matte engines segment a subject — `mask-birefnet` + `mask-lucida` via
  transformers' `AutoModelForImageSegmentation`, `mask-inspyrenet` via `transparent-background`'s
  `Remover`; all in `_segment`, torch imported inside the functions. A second image is an optional
  clean **plate** whose cast shadow is recovered by luminance diff and merged in (`build_matte`).
- **`image-apply-mask`** (engine `mask-apply`, `_apply.apply`) lays a mask onto an image:
  `composite` pastes the masked region onto a reference (restore the scene, or a new backdrop);
  `putalpha` writes the mask as the alpha channel (an RGBA cutout). The mask source is irrelevant,
  so a diff mask or a model matte feeds either op. `trim` (`_apply.trim`) takes no mask: it crops
  an image to the pixels that show, keeping at most `pad=N` pixels of transparency around them
  (32 by default). `speck=N` leaves out separate blobs under N pixels, the specks a noisy mask
  scatters (0 by default: off, since a particle could matter), see `doc/image-trim-plan.md`. An
  image where nothing shows is saved whole and logs `apply[trim]: nothing shows`, so a caller
  can drop it (turbopixel does for a selection).
  `putalpha` and `trim` leave every fully transparent pixel blank white, `(255, 255, 255, 0)`
  (`_apply._clear`): a cutout no longer carries the picture it was cut from, a reader that drops
  the alpha sees the subject on white, and the PNG is much lighter.

Inputs ride the comma-separated **`images`** param (ordered), the input always first:
`input,reference` for mask, `input[,plate]` for the matte engines, `input,mask[,reference]` for
apply. Per-call scalars ride a general-purpose **`--options`** field (`key=value,...`): `cutoff=N`
(0-255, higher = fewer pixels/shadow — the mask change threshold / matte shadow floor), `mode`
(`default|region` for mask, `composite|putalpha` for apply), `glow=N` (pixels, `mask`
`mode=default` only, how much thicker the mask gets) and `fade=<l>:<t>:<r>:<b>` (pixels, `mask`
either mode, how far each border of a crop softens; the parser splits on commas before it
reads `=`, so a value that carries several numbers separates them with colons; a key alone, as
`align`, has an empty value: its default). The engine modules
stay torch-free at
import (heavy imports live in `run()`), so discovery and the diffusion path never load the
segmentation stack — the load-bearing zero-regression guarantee.

**Install** (`python -m runner.install <engine>`): `mask` / `mask-apply` are
**register-only** (they own no model — install just writes the engine.json record so check/remove
is uniform). The matte engines add a MODEL `"kind"`: **`snapshot`** (the whole HF repo verbatim,
incl. `trust_remote_code`, into `model/<name>` — birefnet `ZhengPeng7/BiRefNet`, lucida
`egeorcun/lucida`) and **`url`** (a raw GitHub release asset — inspyrenet's `ckpt_base.pth`, pinned
by tag not commit). `mask-lucida` BASE-inherits `mask-birefnet`'s `run` and only swaps the MODEL.
The reference-counted GC is unchanged (it keys off the model-dir name). The turbo venv gains
`timm`/`einops`/`kornia`/`transparent-background` (`bash/turbo/build.sh`); uv keeps the pinned
cu130 torch, so the diffusion stack is unperturbed.

This replaces the old standalone `runner/mask.py`/`apply.py` and the `bash/remove-background` tool,
and is byte-exact with them: `mask`→`mask-apply composite` reproduces the old fused merge and a
matte→`putalpha` the old cutout (verified via `cmp`, including through the server).

BiRefNet always infers at 1024², so input size barely matters. Prefer cuda; cpu is a slow
fallback. Timings: [doc/observation.md](doc/observation.md#mask-engines).

## The engine system

An engine is a plain module of constants plus up to three optional hooks. Hard rule: **no
torch/diffusers imports at top level** — pipeline classes are `"module:Class"` strings resolved
lazily (`_resolve`, core.py:110), "so discovery stays cheap and an unused engine costs nothing"
(engine/__init__.py:23-26). Discovery globs `engine/*.py`, skips `_`-prefixed files, keys by
`ID` (core.py:81-89; mirrored torch-free in `install._discover`).

| symbol | meaning |
|---|---|
| `ID` | registry key + `--engine` value (never inherited) |
| `TYPE` | the backend-seam identity; variants sharing a pipeline family keep the same TYPE (`engine_type`, core.py:262) |
| `BASE` | base engine ID to inherit from (below) |
| `PIPELINE` | `"diffusers:XxxPipeline"` string, resolved lazily |
| `TRANSFORMER` | `"diffusers:XxxTransformer2DModel"`; **presence = offload-wired** (core.py:553-558) |
| `LATENT` | ComfyUI's latent format (its class name) for the step previews; no previews without |
| `DATAWARD` | `True` when the scheduler's velocity points to the image rather than the noise (stock minimax-h3-image), for the same previews. Not inherited |
| `MODES` | wire modes tuple: `"text-to-image"` / `"image-to-image"` / `"text-to-video"` / `"reference-to-video"` / `"image-to-mask"` / `"image-apply-mask"` / `"image-adjust"` |
| `CFG` | one `(kwarg, value)` pair injected into the pipe call (core.py:599-600); the value may be a dict, one per mode (`by_mode`: comfy-moss-image's templates differ) |
| `INFERENCE` | default step count when the caller passes `-1` (fallback 4, core.py:586-587); a dict too, one per mode |
| `MODEL` | install spec `{repository, model, revision}` (stock); optional `kind` = `snapshot`\|`url` picks a non-diffusers install (verbatim HF repo / raw asset); optional `allow_patterns` narrows the diffusers snapshot (default `model_index.json` + every folder; `flux3-6b` takes its components and `modular_model_index.json` only); it only *renames* the folder: omitted, `resolve_model` falls back to `ID` (core.py:173), which is why COMFY engines declare none |
| `COMFY` | ComfyUI-reuse spec `{repository?, revision, components: [{role, path, ...}]}`; presence dispatches both install and `resolve_model` (core.py:177); a component's optional `alias` is the same file under another name, reused when the ComfyUI folder has it |
| `SCAFFOLD` | tiny config-only snapshot spec (`allow_patterns`, no weights); optional, `comfy-esrgan-upscale` reads its file as is |
| `LORAS` | install-time LoRA list `[{repository, file, revision}]` |
| `GATED` | `True` when the download needs a Hugging Face token: `check-model ENGINES:` adds `gated`. Declared by each gated engine, not inherited |
| `DESCRIPTION` | what the engine is about, one string of at most 2 lines (about 180 characters) a host wraps: `check-model INFO:` prints it, and engine.md's rows show it word for word, the engine's name linked to its `URL`. Declared by every engine, not inherited |
| `URL` | the most relevant page: the original model's card (stock and `comfy-` alike), the LoRA's page when the LoRA is the engine's point, the MANUAL's section for an engine with no model. Declared by every engine, not inherited |
| `loras(params)` | runtime preset hook → `[(filename, weight)]`, may be prompt-dependent |
| `extra_key(params)` | extra tuple folded into the pipe cache key (core.py:297-301) |
| `load(ctx, params)` | full custom loader, bypasses `_default_load` |
| `run(ctx, params, emit)` | **compute engine**: owns generation, returns a PIL image; short-circuits before the offload ladder / pipeline (core.py:537-549) — mask / matte / apply engines |
| `weights(model_dir)` | an upscaler compute engine's model file (`esrgan-upscale`, `comfy-esrgan-upscale`), for its `run()` |
| `UPSCALE` | `True` on an upscaler (image-to-image to the output size, from its first input): `check --modes` tags it, and on the diffusion path core puts its first input's alpha back on the result |
| `ANY_SIZE` | `True` on an engine whose pipeline renders any size (minimax-h3-image: a canvas on its grid, resized to the size asked; SeedVR2: padded to the grid, cropped back): core passes the size as given instead of rounding it down to the 16 grid |
| `CRF` | a video engine's H.264 quality (`runner/video.py`), 18 when it declares none, SaveVideo's default; `comfy-minimax-h3-quality` sets the experiment's 12 |
| `OPTIONS` | a video engine's options, `{name: (values...)}` or `{name: (low, high)}` (a pair of floats: any number between), which core checks before loading (`_options.allowed`); none when it declares none |
| `check` | `check(params)`, an engine's own limits on a request, raising ValueError before anything loads (minimax-h3: references alone, no audio guide) |

**Inheritance** (`engine/_inherit.py`, design in `doc/engine-inheritance-plan.md`): a variant
declares `BASE = "<base id>"` and writes only its delta. `resolve()` folds each BASE chain once
right after discovery — missing contract symbols are copied with one-time `setattr`, so
consumers read plain module attributes at zero per-access cost (`_inherit.py:41-71`). Hooks are
copied as function **objects**, so an inherited `load()`/`loras()` keeps the base module's
`__globals__` and still resolves the base's private helpers without copying them
(`_inherit.py:29-33`). Unknown base → `KeyError`, cycle → `ValueError`, both loud at discovery.
To *extend* rather than replace, import the base module (cheap, no torch) and compute:
`LORAS = base.LORAS + [...]` (engine/__init__.py:28-37). A stock variant can never accidentally
gain `COMFY` — its stock base has none.

**Stock vs ComfyUI-reuse**: stock engines resolve to `model/<MODEL["model"]>` (a canonical
diffusers repo, shared and reference-counted across engines); COMFY engines resolve to
`engine/<id>` (scaffold + engine.json pointing at ComfyUI-owned split single files — no second
multi-GB download for a ComfyUI user). Dispatch is purely `hasattr(mod, "COMFY")`.

**Two families on purpose, the best of both.** `comfy-*` engines are for going fast on a
reasonable computer: ComfyUI's own models (`load_pipe_comfy`), its quantized files and its
offloading, at ComfyUI's speed or better. Stock engines (no `comfy-` prefix) are for powerful
hardware: the published diffusers models, full precision, run natively (`none` / `model_cpu` /
`sequential_cpu`) or through the offloader's `load_pipe` (its diffusers-side path, kept for
them); they also keep turboCLI working without ComfyUI. So stock engines never run ComfyUI's
models: never port one onto them to share code or speed, and never remove `load_pipe` or its
diffusers-side helpers. Sharing goes one way only: a comfy engine may build on its
stock sibling (comfy-flux3-6b subclasses flux3-6b's `Flux3Pipe`, comfy-ideogram-4-6
ideogram-4-6's `IdeogramPipe`, comfy-moss-image moss-image's `MOSSPipe`), never the reverse. It may
not, when the two transformers take different inputs: comfy-minimax-h3-image runs a short loop of
its own, since diffusers' H3 transformer takes packed rows and position ids and ComfyUI's packs
them itself.

**The comfy engines keep diffusers' pipelines** around ComfyUI's models. One writes its own loop
only when no pipeline takes its model or gives ComfyUI's image. Dropping diffusers for its import
time was tried and reverted (`doc/observation.md`): more of ComfyUI to follow, for 2 to 3 s a
launch.

**Adding an engine — keep the hand-maintained satellites in sync.** Discovery itself is automatic
(drop the module in `engine/`), but six things are written by hand and rot silently otherwise:

- **`turboCLI.pro`** lists every runner file in `OTHER_FILES`, and `bash/*.pri` lists the scripts —
  a new module missing there ships in no package. Keep the deployed copy in step too.
- **The usage engine lists** in `bash/turbo/install.sh` (everything installable) and the mode
  wrappers `text-to-image.sh` / `image-to-image.sh` / `text-to-video.sh` / `reference-to-video.sh`
  / `image-to-mask.sh` (each mode-filtered).
- **`bash/turbo/README.md`**, which mirrors each script's usage block verbatim — update both or
  they drift.
- **This table**, below, and **[engine.md](engine.md)**, the user-facing list: the engine's
  line under each task it does, with its size, steps and requirements.
- **[feature.md](feature.md)**: the engine count and the models it names, and turbopixel's
  `feature.md` in Sky-pro when the engine shows there.
- **The unit tests**: `test/unit/engine/test_<module>.py` when the engine has code of its own, and
  its functions in `test/unit/benchmark.tsv`. `test_engine.py` reads its declaration by itself.

`check-model.sh` and `remove.sh` deliberately carry *no* list: `runner.check` with no `--engine`
enumerates the registry, so they point at it instead and cannot go stale. Prefer that whenever the
answer is derivable.

| engine | notes |
|---|---|
| `flux2-4b` | TYPE `flux2`, Flux2KleinPipeline, t2i+i2i, 4 steps; pure declaration |
| `flux2-9b` | BASE = flux2-4b; delta: the FLUX.2-klein-9B repo (Qwen3-8B TE, ~35 GB bf16). **Gated** (FLUX Non-Commercial License): install takes an HF token |
| `flux3-6b` | FLUX.3 Image Klein from BFL's diffusers repo, its weights as published (bf16: transformer and Qwen3-VL-4B TE in shards, the FLUX.2 VAE), ~20 GB, `MODEL.allow_patterns` skipping the repo's root BFL copies and fp8/nvfp4 variants. **Gated**. A stock engine: diffusers' own models, with or without the offloader. diffusers ships FLUX.3 as a modular pipeline only, so `Flux3Pipe` (a `DiffusionPipeline` with `Flux3LoraLoaderMixin`) gives it the classic face: `from_pretrained` over the repo's components, an `encode_prompt` on diffusers' Qwen3-VL (the offloader wraps it), a `progress_bar` the runner hooks, the step callback for cancel, `.images`. `load()` takes the offloader's `load_pipe`, as the other stock engines, or `from_pretrained` + `apply_loras` + `apply_offload` without it. comfy-flux3-6b builds on its pipe (`doc/flux3-6b-plan.md`) |
| `ideogram-4-6` | Ideogram 4.6 dev (9.3B, 12 steps, no CFG) from Ideogram's diffusers repo, its weights as published (bf16 transformer, Qwen3-VL-8B TE, its VAE), ~35 GB, `MODEL.allow_patterns` skipping the magic prompt LoRA, t2i+i2i. **Gated** (Ideogram 4.6 Non-Commercial License). A stock engine, with or without the offloader. `IdeogramPipe` is diffusers' `Ideogram46Pipeline` taking the runner's `image` as `reference_images`; an edit at its first reference's size passes no size, so the pipeline renders on the references' 32 px grid and resizes back. Its snapback stays on (the unchanged pixels come back from the source; OpenCV). No magic prompt: the prompt goes as written, a JSON caption included. Needs diffusers v0.44.0 and transformers 5.18.0 (`doc/ideogram-4-6-plan.md`) |
| `z-image-turbo` | TYPE `z-image`, ZImagePipeline, t2i, 8 steps; pure declaration (the README's "sample engine": ~9 lines) |
| `moss-image` | MOSS-Image SFT (~5B) from OpenMOSS's repo, its weights as published (bf16 transformer, Qwen3.5 9B TE, the FLUX.2 small VAE in float32), ~27 GB, t2i only (OpenMOSS publishes no edit model). A stock engine, with or without the offloader. Its pipeline is the repo's own `pipeline_moss_image.py` (Apache-2.0), imported from the pinned install (`official`); `MOSSPipe` keeps its components, encode and decode and gives it the runner's loop: a `progress_bar` the runner hooks, the step callback for cancel, the official CFG in float32 with the uncond pass skipping block 22. Seams for comfy-moss-image: the skip window (`skip_sigmas`), `negative_prompt`, `_decode` and `_before_sampling`. 50 steps, CFG 3, as the README runs it (`doc/moss-image-plan.md`) |
| `minimax-h3-image` | MiniMax-H3-Image (33.1B DiT, 6 steps, one output head per step, no CFG) from MiniMax's repo, its diffusers layout as published (`transformer_diffusers` bf16, H3's Qwen3-VL 32B TE, `vae_diffusers`), ~135 GB, t2i+i2i. A stock engine, with or without the offloader, on diffusers' modular blocks (v0.43.0 or later): `H3Pipe` gives them the classic face as `Flux3Pipe` does, the text encoder's own blocks (an edit's references resized for it first) behind `encode_prompt` so the offloader's encode bridge and cache wrap it, the rest taking its embeddings and token tags. The transformer lives in `transformer_diffusers`, which the pipeline names (`transformer_folder`) for the offloader's `load_pipe`. diffusers' defaults stand: a size under 4 MP renders on a 4 MP canvas and is resized back. MiniMax-H3-Image Community License (excludes the EU, the UK, South Korea and the US); see `doc/minimax-h3-image-plan.md` |
| `qwen-image-edit-2511` | TYPE `qwen-image-edit`, QwenImageEditPlusPipeline, i2i, `true_cfg_scale 1.0`, 40 steps |
| `qwen-image-edit-2511-lightning` | BASE = the above; delta: 4 steps + the lightning LoRA (install `LORAS` + runtime `loras()`) |
| `qwen-image-edit-2511-lightning-angles` | BASE = lightning; adds the angles LoRA for `<sks>` prompts; `extra_key` = the `<sks>` flag so flipping it reloads the pipe |
| `comfy-z-image-turbo` | same weights as z-image-turbo from ComfyUI's 3 single files. The transformer and the Qwen3-4B text encoder are ComfyUI's own models, which the offloader runs behind the pipeline's calls (`{model: "lumina2", file, config}`, `{model: "lumina2", file}`), the files loaded as they are; `ZImagePipe` encodes through ComfyUI's CLIPTextEncode. The VAE is diffusers' `AutoencoderKL` on ComfyUI's `ae.safetensors`. Offloader-only |
| `comfy-flux2-4b` | same weights (and pinned revision) as flux2-4b from ComfyUI's single files: the bf16 DiT (root-level `filename`) and the Qwen3-4B TE, the *same file* comfy-z-image-turbo reuses, so it is often already on disk. The transformer and the text encoder are ComfyUI's own models, which the offloader runs behind the pipeline's calls (`{model: "flux2", file, config}`, `{model: "flux2", file}`), the files loaded as they are; `Flux2Pipe` encodes through ComfyUI's CLIPTextEncode. ComfyUI's `flux2-vae.safetensors` is already in diffusers key layout (251/251 keys), so `_comfy.flux2_vae` loads it straight onto a config-built `AutoencoderKLFlux2`. Offloader-only |
| `comfy-flux2-9b` | BASE = comfy-flux2-4b; delta: the files (and pinned revision) of flux2-9b as ComfyUI single files: bf16 DiT (`flux-2-klein-9b`, root-level `filename`) + bf16 Qwen3-8B TE (`qwen_3_8b`) + the shared `flux2-vae`, ~35 GB. The offloader tells the 8B TE from the 4B by its width, as ComfyUI does. **Gated** (DiT + scaffold): install takes an HF token |
| `comfy-flux2-9b-distilled` | BASE = comfy-flux2-9b (scaffold, pipeline); delta: its files + `_build_vae`. ComfyUI's distilled Klein 9B template, file for file: fp8 DiT (`flux-2-klein-9b-fp8`) + fp8-mixed Qwen3-8B TE, loaded by ComfyUI's own models as they are, + BFL's small decoder VAE (`full_encoder_small_decoder`, decoder widths 96/192/384/384, same encoder and latents; BFL layout, remapped by diffusers' `convert_ldm_vae_checkpoint`), ~18 GB; offloader-only. **Gated** (DiT + scaffold): install takes an HF token |
| `comfy-flux3-6b` | FLUX.3 Image Klein (5.6B), its 16-step distilled flow-map checkpoint (no CFG): text-to-image + image-to-image as ComfyUI's distilled templates, file for file: int8 ConvRot DiT + int8 ConvRot Qwen3-VL 4B TE (both ComfyUI's own models on the offloader) + the FLUX.2 VAE shared with comfy-flux2-4b, ~11 GB. **Gated** (FLUX Kommunity License, both BFL repos). its pipeline is flux3-6b's `Flux3Pipe`, the classic face over diffusers' modular FLUX.3 (`Flux3DistilledAutoBlocks`), encoding through ComfyUI's text encoder: an `encode_prompt` the offloader wraps (encode bridge, node boundary, cache; FLUX.3's own 80-token padding is kept, `install_unpadded_encode` only touching an (embeds, mask) pair), a `progress_bar` the runner hooks, the step callback for cancel, `.images`. The transformer is ComfyUI's own model, which the offloader runs behind the pipeline's calls (`{model: "flux3", file, config}`), its `comfy_attention.config` keys keeping ComfyUI's int8 attention. LoRAs bind as in ComfyUI (its FLUX.3 key map, q/k/v LoRAs on thirds of the fused qkv), and by their diffusers names too (`_lora_names`, BFL's table inverted). References at their own size (the pipeline's, up to 4096²), not ~1 MP as `ReferenceMultiLatent` does. No prompt upsampler yet (BFL recommends one). The scaffold is a modular repo (`modular_model_index.json`, which `_engine_installed` accepts). Needs diffusers 7ecb1e1+; offloader-only (`doc/comfy-flux3-6b-plan.md`) |
| `comfy-ideogram-4-6` | Ideogram 4.6 dev as ComfyUI's two templates run it, file for file, without the magic prompt: int8 ConvRot DiT + int8 ConvRot Qwen3-VL-8B TE (the file of comfy-qwen-image-2-1), both ComfyUI's own models on the offloader (`{model: "ideogram4", ...}`), + the FLUX.2 VAE shared with comfy-flux2-4b, ~19 GB. **Gated** (DiT + scaffold). Its pipeline is ideogram-4-6's `IdeogramPipe` with two methods changed: `encode_prompt` goes through ComfyUI's text encoder and packs with the pipeline's own helpers, `prepare_latents` packs the noise ComfyUI draws. The pipeline reads the latent statistics off the VAE's batch norm, so `_set_statistics` puts Ideogram's there, from ComfyUI's latent format. LoRAs bind by ComfyUI's key map only (no diffusers names). Offloader-only (`doc/ideogram-4-6-plan.md`) |
| `comfy-qwen-image-edit-2511` | the fp8mixed DiT of ComfyUI's template (20.5 GB) + scaled-fp8 Qwen2.5-VL TE, ComfyUI's own models on the offloader (`{model: "qwen_image", ...}`); components span three Comfy-Org repos; the VAE is ComfyUI's own (`comfy_vae`). The edit is ComfyUI's TextEncodeQwenImageEditPlus: each image seen by the TE at about 384² with the prompt and VAE-encoded at about 1024² as a reference (the transformer's `edit`), the references encoded before the text as the node does; then a short loop of its own on the offloader's `comfy_sampler` (KSampler's euler + simple under the template's ModelSamplingAuraFlow(shift 3.1)), VAEDecode and SaveImage. **Offloader-only** |
| `comfy-qwen-image-edit-2511-lightning` | BASE = the above; entire delta = one extra COMFY component (the LoRA, `LORA`) + 4 steps |
| `comfy-qwen-image-edit-2511-quality` | BASE = comfy-qwen-image-edit-2511; delta: the bf16 DiT (40.9 GB), as comfy-minimax-h3-quality is to comfy-minimax-h3 |
| `comfy-qwen-image-edit-2511-quality-lightning` | BASE = -quality; delta: -lightning's `LORA` + 4 steps |
| `comfy-krea2-turbo` | both DiT and TE scaled-fp8, both ComfyUI's own models, which the offloader runs behind the pipeline's calls (its "krea2" model), the files loaded as they are; the pipeline encodes through ComfyUI's text encoder as `CLIPTextEncode` does (`_pipeline_class`), unpadded, and LoRAs bind through ComfyUI's own key map (every published naming); the VAE is ComfyUI's own (the offloader's `comfy_vae`); offloader-only; **Gated** (only the scaffold's krea/Krea-2-Turbo, the Comfy-Org weights are open); the scaffold is the scheduler and configs (`doc/comfy-krea2-turbo-plan.md`) |
| `comfy-krea2-turbo-edit-identity` | BASE = the above, image-to-image; delta = conradlocke's Identity Edit V2 LoRA as a COMFY component (1.83 GB, ComfyUI-native keys; prepended at 1.0) + `Krea2EditPipe` on the base's pipeline: the references to the offloader's text encoder with the prompt (the node pack's grounded encode) and to its transformer (`edit`: the pack's pixel fit, VAE encode and edit forward), the subject beside the target by default (`REF_POSITION`, since `aligned` holds the source's pose) and boosted by 2; the denoise is stock (`doc/comfy-krea2-turbo-edit-identity-plan.md`) |
| `comfy-krea2-turbo-edit-general` | BASE = the above; delta = the General Edit V2 LoRA in place of the identity one (same repo and revision) and the node pack's General Edit presets handed to the base's `load`: `ref_boost` 4, the reference aligned, so what the instruction does not touch keeps its place |
| `comfy-qwen-image-2-1` | Qwen-Image 2.1 (7B, generates and edits with the same weights): text-to-image + image-to-image on `QwenImage21Pipeline`, ComfyUI's three templates file for file: int8 ConvRot DiT + int8 ConvRot Qwen3-VL 8B TE (comfy-kitchen int8 kernels) + the RGBA VAE, ~17.3 GB, ungated. The transformer is ComfyUI's own model, which the offloader runs behind the pipeline's calls (`{model: "qwen_image21", file, config}`), its prefix K/V cache included, so sampling matches ComfyUI's speed; TE flat to nested with an `Identity` lm_head; the VAE is ComfyUI's own Wan 2.2 model, opted in through the offloader's `comfy_vae`, so it decodes as ComfyUI does (1024² whole on a 4 GB card, in row strips). Scheduler pinned to ComfyUI's shift 0.69 + simple, 25 steps; RGBA output (PNG). References sized to the output's area, not ~1 MP (`load()`'s `Pipe` sets `output_resolution`): a reference of the output's size stays as it is, since another size shifts the edit (ComfyUI's `TextEncodeQwenImage21` says so); under 288² a whole factor (2x...) keeps it above the Qwen3-VL processor's 256² minimum, whose enlarging would no longer match the latents. Needs diffusers da1d3829+; offloader-only (`doc/comfy-qwen-image-2-1-plan.md`) |
| `comfy-qwen-image-2-1-turbo` | BASE = the above on Qwen-Image-2.1-Turbo, Qwen's 8-step distillation (CFG 1); entire delta = the transformer component swapped for Comfy-Org's int8 ConvRot Turbo file (same repo, revision-pinned) + `INFERENCE = 8`. TE, VAE and scaffold are the base's (Turbo's transformer config is identical); the schedule is Turbo's own: `load()` wraps the base's and samples `SAMPLE_SIGMAS` unshifted, as Qwen's Turbo `model_index.json` and scheduler config set it and ComfyUI's Turbo templates pass it (`ManualSigmas`), so it always runs those 8 steps (diffusers ignores a requested step count once `sample_sigmas` is set). Its file sets ComfyUI's int8 attention on blocks 1-31, which ComfyUI's own model honors |
| `comfy-moss-image` | MOSS-Image SFT as ComfyUI's two templates run it, file for file: int8 ConvRot DiT + Qwen3.5 9B w4a8 TE (both ComfyUI's own models on the offloader, `{model: "moss_image", ...}`) + the FLUX.2 small VAE, ComfyUI's own too (`comfy_vae`, fp16 where ComfyUI picks it), and Comfy-Org's edit LoRA for image-to-image, ~13.3 GB, ungated. Its pipeline is moss-image's `MOSSPipe`, encoding and decoding through ComfyUI's models, sampled by ComfyUI's own sampler (the offloader's `comfy_sampler`, bit-identical to ComfyUI's on CUDA). An edit is chaotic, so the reference is ComfyUI's encode exactly; its keys and values are computed before sampling, as `extra_conds` does (`_before_sampling`). Each mode is its template: t2i 25 steps, CFG 2.5, er_sde + simple, block 22 skipped for the first half; i2i 30 steps, CFG 4, euler + normal, block 22 skipped throughout, a fixed negative prompt, the source at ~1 MP as the reference (its keys and values computed once, the transformer's `edit`), the LoRA. `INFERENCE` and `CFG` are per mode, `extra_key` reloads the pipe when the mode changes (only edits carry the LoRA). No prompt upsampler. By design, CFG combines the velocities as the official loop does (ComfyUI the denoised, equal but for rounding), and an edit renders at the requested size (the template's latent takes the scaled source's). Offloader-only (`doc/moss-image-plan.md`) |
| `comfy-minimax-h3-image` | MiniMax-H3-Image as ComfyUI's two templates run it, file for file: int8 ConvRot DiT + Qwen3-VL 32B int8 ConvRot TE (both ComfyUI's own models on the offloader, `{model: "minimax_h3_image", ...}`) + the fp16 image VAE, ComfyUI's own too (`comfy_vae`), ~49 GB, ungated. Its pipeline, `ComfyH3Pipe`, is a short loop of its own (MiniMaxH3ImageConditioning, KSampler, VAEDecode): 6 steps, CFG 1 (one pass), euler + simple on the PDD grid the file's metadata declares (`comfy_sampler` reads it off the transformer's file), the schedule passed to the transformer for its heads. An edit's source, at 4 MP on the 32 grid as the edit template sizes it, is `<Picture 1>`: the text encoder sees it at a 1024 short edge, the VAE at a 1024 to 2048 short edge, after the text encoder and before sampling (sized once by the transformer's `edit`, encoded in its `extra_conds`: the H3 VAE sizes its tiles to the free VRAM, and this order gives ComfyUI's images exactly). No prompt expander; an edit renders at the requested size (the template takes the scaled source's). Tested on Modal only, on the 224 GiB container (`modal.sh run --big`); its images run on the 64 GiB one (`--gpu`). MiniMax-H3-Image Community License. Offloader-only (`doc/minimax-h3-image-plan.md`). `reference=match` (2026-12-06): an input image under the template's 4 MP keeps its size (only a larger one shrinks), the VAE still raising it to a 1024 short edge, so the caller sizes its references; default off, as the template. It applies to every reference of a call: a main face reference sent at 4 MP or more is sized as the template does |
| `minimax-h3` | TYPE `minimax-h3`, MiniMax H3 (33B audio-video DiT, Qwen3-VL 32B TE, video and audio VAEs; no CFG) from MiniMaxAI/MiniMax-H3's diffusers layout, the t2va/fl2va half (`transformer/`, not `transformer_ref/`), ~143 GB, text-to-video + reference-to-video: diffusers' modular `MiniMaxH3Blocks` behind `H3VideoPipe` (as minimax-h3-image's H3Pipe: the text encoder split out behind `encode_prompt`, the denoise bar rerouted), its defaults and limits (50 steps, 5 to 15 s at 24 fps, the first input stretched as the first frame, a second cover-cropped as the last); the frames to 8 bits as ComfyUI's save_to does |
| `comfy-minimax-h3` | MiniMax H3 as ComfyUI's templates run it (`video_minimax_h3_t2v` / `_i2v`, the Turbo LoRA off), file for file: int8 ConvRot fl2va DiT + Qwen3-VL 32B NVFP4 TE + int8 ConvRot video VAE + fp32 audio VAE (~40 GB), ComfyUI's own models on the offloader (its `minimax_h3` model, two `comfy_vae`, `comfy_sampler` res_multistep/simple at shift 12): MiniMaxH3ImageToVideo (the duration snapped to the 17k+5 grid, the keyframes sized by the node and encoded by the video VAE), RandomNoise, 20 steps on the flat pack of the video and audio latents, VAEDecode + VAEDecodeAudio (its loudness cap), crf 18; with references `video_minimax_h3_r2v`: the int8 ref2va transformer (`transformer_ref`, ~61 GB in all), MiniMaxH3ReferenceToVideo (`MiniMaxH3.reference_to_video`: pictures, `video=` reference videos as its 330-366 take them, the file's soundtrack as `ref_video_audio`, audio), the frames and an audio guide pinned by MiniMaxH3AddGuide (`add_guide`); see `doc/minimax-h3-video-plan.md` |
| `comfy-minimax-h3-quality` | BASE = comfy-minimax-h3; delta: Comfy-Org's highest precision files (bf16 DiT and TE, fp16 video VAE, ~98 GB), the TE in bf16 (`--bf16-text-enc`), crf 12; with references the bf16 ref2va file and the beta scheduler (the default `scheduler=` overrides): the base and Ref2VA graphs of the experimental H3 (`msvc/experimental/h3`, `remote/gen.py`), the keyframes as given (gen.py's ImageScale center crop left to the source) |
| `comfy-minimax-h3-upscale` | BASE = comfy-minimax-h3; delta: reference-to-video only, the community MiniMax H3 Latent Upscaler (3D)'s file (`upscaler` role, LBH-123-AI's repo, ~0.7 GB), 8 steps, `UPSCALE`, `check` requiring `latent=`: a take's latents (`latent=save`), the request made of its saved settings (`core._take`), enlarged by the node's network (offloader `minimax_h3_upscaler`), then refined by the base pipe at the output size, denoise 0.45 (`REFINE_DENOISE`; option `denoise=` 0 to 1 in its place, `OPTIONS` declaring the range `(0.0, 1.0)`, which core checks as a number (`_options.allowed`); 0 skips the refine and decodes the enlarged take, as ComfyUI's BasicScheduler gives no sigmas at 0), the take's inputs re-applied, its audio latent decoded as it is: the experimental H3's `--from-latent --hires 2`; `scale=1` (`OPTIONS`) renders it at the take's own size, the upscaler skipped (the latent already the target's shape), and a prompt given replaces the take's: the same take, its motion kept, its fine detail redrawn; such a take goes to a 2x as any (`_take`: the upscale engine's own takes accepted, their latent=, scale and denoise left out) |
| `comfy-minimax-h3-quality-upscale` | BASE = comfy-minimax-h3-quality; the same delta, for its takes |
| `mask` | **compute engine** (declares `run`, not a pipeline); mode `image-to-mask`; torch-free pixel-diff / grown-box mask (options `mode=default\|region`); register-only install; options `cutoff=N` (0-255), `glow=N` (pixels, `default` only: the mask grows by about N, graded, which covers the outline a removal leaves where `region` would have boxed the whole footprint. It does not replace `region`, see `doc/mask-glow-plan.md`) and `fade=<l>:<t>:<r>:<b>` (pixels per border, either mode: the borders of a crop ramp to 0 over that many pixels, never more than a quarter of a side, since a grown box fills a crop to its edge, or a change runs off it, and the caller pads it back into a seam. 0 keeps a border hard and the caller owns the distance, see `doc/mask-fade-plan.md`). Both are off unless sent |
| `mask-birefnet` / `mask-lucida` / `mask-inspyrenet` | compute matte engines, mode `image-to-mask`; MODEL `kind` snapshot (birefnet/lucida) or url (inspyrenet); `mask-lucida` BASE = `mask-birefnet`; optional plate keeps the cast shadow; options `cutoff=N` (shadow floor) |
| `esrgan-upscale` / `comfy-esrgan-upscale` | compute upscalers, mode `image-to-image` on the first input (`esrgan_upscale.py`): spandrel loads Real-ESRGAN x4plus (url xinntao release `v0.1.0` / one COMFY component, no scaffold), the model stays resident (one, keyed by file and device), runs fp16 `channels_last` on a GPU in 512 tiles overlapping by 32 with ramp blending (halved on out of memory down to 128: ComfyUI's numbers), then lanczos to the output size. An alpha channel follows at the same size |
| `comfy-seedvr2-3b-upscale` / `comfy-seedvr2-7b-upscale` | ComfyUI's SeedVR2 template (`utility_seedvr2_{3b,7b}_int8_upscale_image`) on Comfy-Org's int8 ConvRot transformer and fp16 VAE, ComfyUI's own models on the offloader (its `seedvr2` model, `comfy_vae`, `comfy_sampler` euler/simple at ×1000): the first input resized to the output size (lanczos), zero padded to the 16 grid, VAEEncode, the latent and a ones mask as the condition, one Euler step from seeded noise with the stored positive embedding (no text encoder, `load_pipe_comfy(..., None, ...)`), VAEDecode, cropped back; the 7B inherits the 3B with its own file (`doc/seedvr2-plan.md`) |
| `mask-apply` | compute engine, mode `image-apply-mask`; applies a mask via `composite` or `putalpha`, or trims an image down to what shows via `trim`; register-only; options `mode=composite\|putalpha\|trim`, `pad=N` and `speck=N` for `trim` |
| `adjust` | compute engine, mode `image-adjust` (`image-adjust.sh`); the align and color steps of image-to-image on an existing image, images `base,reference`, options `align[=<percent>]`, `color[=<levels>]` and/or `transfer[=<strength>]` (the key alone for the default), in that order; transfer grades toward another picture (`runner/transfer.py`, Reinhard in OpenCV's float L\*a\*b\*); register-only; also holds the steps' `parse` and `step`, which `core.generate` imports |

Engine measures and parity, the H3 work tried and not adopted (Open-H3-Regenerate-2K IC, the LMS
and Realism LoRAs, the Fun ControlNet), the previz takes, other services and the H3 2x's costs:
[doc/observation.md](doc/observation.md#the-engine-system).

## The backend seam (runner side)

- **No package scan** — diffusers and transformers each run `importlib.metadata`'s
  `packages_distributions` as they import, to turn an import name into its package's; the top of
  core.py makes it an empty map (core.py:44-48) and both look the import name itself up, with the
  same answers for every package we install.
- **Models imported on use** — diffusers' `models/transformers` and `models/autoencoders`
  packages import every model they hold (79 and 42 modules) where a run needs one or two;
  `_LazyModels` (core.py:51-80), a meta path finder, loads them with their `from .x import Name`
  lines read as a name map, each module imported on first use, so the cost no longer grows with
  each diffusers release. `transformers.models` loads empty the same way: it would read every
  model's source again for the map transformers has just made of them.
- **scipy.stats on use** — 14 diffusers schedulers import it for their beta sigmas only.
  `_LazyStats` (core.py:83-104) gives the module a `__getattr__` that runs it on the first name
  asked. `importlib.util.LazyLoader` does not work here: a second `import scipy.stats` reads the
  lazy module's `__spec__`, which loads it.
- **No Triton kernels in torch** — `TORCH_DISABLE_NATIVE_JIT=1`, set before `import torch`
  (core.py:113-115): on Linux torch swaps a few ops for Triton kernels that each process sets up
  again, for one product in a text encoder's rotary table. The images are the same.
- **peft stays eager** — diffusers' `loaders/lora_base` (every pipeline's LoRA mixin) and
  `hooks/layerwise_casting` `from`-import it at module level, a `from` import runs the module at
  once, its package `__init__` holds code besides imports (`__version__`, which `peft.config`
  reads), and `peft.helpers` pulls most of peft anyway; the stock engines need it for their LoRAs.
- **No background prefetch** — reading a comfy engine's weights in a thread while torch and
  diffusers import slows the imports by what it saves, cold or warm. The weights go straight to
  VRAM instead when the card holds them all (turbo-offloader's `_finalize_pipe`). Measures:
  [doc/observation.md](doc/observation.md#the-backend-seam).
- **Discovery precedes `import torch`** — module-level code at the top of core.py
  (core.py:109-145): every `backend/<mode>/__init__.py` under cwd is a candidate; the dir name IS
  the offload-mode string; `pre_torch_init()` must run before torch initialises (the offloader's
  CUDA allocator hooks can't install afterwards); a failed init is skipped silently. Nothing in
  turboCLI names a specific backend.
- **Seam methods**: `pre_torch_init() / available() / supports(engine_type) /
  load_pipe(model, dtype, pipeline_cls, transformer_cls, device, lora_files) /
  load_pipe_comfy(...) / comfy_vae(...)` plus optional per-generation
  `prepare(pipe)`
  (core.py:727-733),
  `reclaim(pipe)` (core.py:744-752) and `release(pipe)` (core.py:311-327). Class objects flow
  runner→backend, resolved lazily from the engine's declared strings, "so the class table lives
  here, not duplicated in the backend" (core.py:281-289). The backend stays model-agnostic;
  comfy engines name ComfyUI's models as data (model names + file paths + LoRA name maps).
- **Native modes** `none | model_cpu | sequential_cpu` are built in (`Ctx.apply_offload`,
  core.py:239-259: `.to(device)` / `enable_model_cpu_offload` / `enable_sequential_cpu_offload`,
  cuda and mps variants). `Ctx` (core.py:189) is "the firewall handed to an engine's load():
  core helpers only, never backend internals".
- **Validation ladder** in `generate` (core.py:537-567): backend dir present but uninitialised →
  `ERROR: ... unavailable (backend not installed)`; `supports(TYPE)` false → `ERROR: ... does
  not support engine`; engine declares no `TRANSFORMER` → `ERROR: ... not wired for offload` —
  "offload eligibility is a turboCLI-side decision: the (model-agnostic) backend claims every
  engine, but the disk-stream path needs the engine's transformer class to meta-load"
  (core.py:553-555); anything else → `ERROR: unknown offload` listing what IS available. The CLI
  default offload is `offloader`, so a missing backend errors rather than silently degrading.
- **Licensing firewall**: the runner is LGPLv3 (+ private dual license); the backend may be GPL.
  Core reaches it "only by string name + the fixed seam methods, never by importing a backend"
  (core.py:28-30). All GPL-derived code stays in the backend package.

## One generation (`core.generate`)

The **params dict** is flat and string-valued, and identical for CLI and HTTP (the server's
urlencoded fields decode to exactly the dict cli builds): `engine, mode, prompt, images, loras,
options, output, width, height, duration, seed, inference, renderer, offload, slicing`. The model
folder is deliberately NOT a param — `resolve_model()` derives it from the runner's own path
(core.py:515-517); nothing is path-passed, everything is path-deduced. `loras` is comma-separated
`<path>@<weight>` entries; `parse_loras` accepts any finite float (no `[0,1]` clamp — diff-style
patches use >1 and negative, matching ComfyUI).

1. Validate engine + mode, then the offload ladder above (core.py:525-567). An image-to-image
   run's `align[=<percent>]` and `color[=<levels>]` options, a limit given or the default,
   must be positive numbers (`engine/adjust.parse`), checked before any model loads, a compute
   engine's (`esrgan-upscale`) included. reference-to-video takes no option yet: one is refused.
2. `get_pipe` (core.py:447): compare `_engine_key` to the resident key — `(ID, model dir,
   renderer, offload, slicing) + extra_key(params) + (user loras,)` (core.py:297-308); reuse on
   match, else `release_pipe("config changed")` and reload via the engine's `load()` or
   `_default_load`. Slicing `slice` enables attention slicing + VAE slicing/tiling,
   except on ComfyUI's VAE, which tiles by itself when memory runs out
   (core.py:492-496). The safety checker is stubbed out (core.py:489-490).
3. **Seed** (core.py:573-578): `-1` → nondeterministic; else `torch.Generator(device="cpu")` —
   a CPU generator regardless of renderer, for device-independent determinism.
   The size goes down to the models' 16 pixel grid (core.py:870-878): FLUX.3, Krea 2, Z-Image and
   comfy-qwen-image-edit-2511's pipe fail off it; an engine that renders any size
   (`ANY_SIZE`: SeedVR2, minimax-h3-image) keeps the size it was given.
4. **image-to-image** and **reference-to-video** (core.py:638-651): lazy PIL import; each input
   image goes to the pipeline as it is, which sizes it its own way (Qwen and Flux2 to ~1 MP,
   Flux3 only past 4096²). An upscaler (`UPSCALE`) has its first input's alpha put back on its
   result, resized by lanczos, as ESRGAN's run and ComfyUI's SeedVR2 template do.
5. **Progress** (core.py:661-725): diffusers' tqdm bar is kept fully alive but rendered into a
   sink ("a disabled bar computes no stats"), and `progress_bar` is hooked per generation: a
   heartbeat `  0%|step 0/N (00:00)` at bar creation (real loop start, after text-encoding, so
   its 00:00 is truthful), then one line per step emitted *after* `bar.update` so the mirrored
   `format_dict` figures reflect the step just completed. The original method is restored in
   `finally`.
   **Previews** (`runner/preview.py`, on unless `preview=none`): every engine steps its pipeline's
   `scheduler`, so its `step` is hooked for the generation, and `latents - sigma * velocity`, the
   model's estimate of the finished image, goes to the backend's `preview` with the engine's
   `LATENT`. The small image (1/8 or 1/16 of the size) is written to the output file, and the line
   of that step ends with `, preview`; one a second at most (`INTERVAL`), the first a second in,
   since each waits for the GPU. A failure is logged and ends them, never the render. Without an
   image saved (cancelled, superseded, failed) `finish` puts the output file back as it was. An
   output that is one of the inputs gets none. A pipe whose scheduler sits deeper exposes it as
   `scheduler` (`Flux3Pipe`).
6. **Interruption**: `callback_on_step_end` checks `should_stop()` each step and sets
   `pipeline._interrupt` (core.py:643-654); a partial result is discarded and reported as
   `CANCELLED:` or `SUPERSEDED:` (core.py:754-763).
7. **Backend hooks**: `prepare(pipe)` before the call (per-generation load boundary),
   `reclaim(pipe)` in an outer `finally`, after the save and `Saved:` (so the client does not wait
   on it) yet on every path (reclaim errors logged, not raised). The same `finally` then collects
   garbage as ComfyUI does after a prompt (`_collect`: gc + `empty_cache`, at most every 10 s),
   after the result rather than before sampling, which would delay it and make the first step
   reallocate. The call itself runs under
   `torch.inference_mode()` (core.py:735-736).
8. **Align** (image-to-image with `align[=<percent>]`, `runner/align.py`, torch free): the zoom
   and shift an engine adds to its result (Qwen-Image 2.1 does, by a different amount for each
   seed) are measured against the first input, the picture it edits, and undone. Edge maps of
   both, so a relit frame still measures, matched in 64 px tiles by phase correlation on a copy of
   at most 1 MP; a zoom and shift per axis through the tile shifts, outliers dropped, fitted 3
   times on the result warped back. The warp (Lanczos, the edge repeated) is applied only past
   0.75 px at the corners and under a 3% zoom or the given limit (past it the zoom was asked for,
   "zoom out" or a camera that moves), and kept only if it takes a fifth off the tile shifts:
   less, and the engine redrew the frame. One `align:` line says which; any failure is logged and
   the result saved as it came. OpenCV 5's `phaseCorrelate` windows its
   inputs in place, so the overlapping tiles go as copies (`doc/image-align-plan.md`).
   **Color** (`color[=<levels>]`, `runner/color.py`, PIL and numpy) runs after it: one curve per
   channel, the median of the first input's levels in 16 bins of the result's, fitted pixel
   against pixel on 256 px copies, on the pixels the edit left alone (first those within 48
   levels of their reference, then 3 times those the curve explains), so an edit's own colors
   neither steer it nor get undone. Applied with `Image.point`, the alpha untouched. A mean move
   over 16 levels (or the given limit) was asked for ("make it night") and under 1 level is
   nothing: both are left as is. Another picture, a new shot rather than an edit, is skipped
   first: a tone curve keeps the order of the levels, so under a rank correlation of 0.7 between
   the two lightnesses (`MIN_SAME`) the line says `skipped, another picture`. One `color:` line
   gives the mean move of each channel. Each step (`engine/adjust.step`) has its own `try`: a
   failure logs, says `<step>: failed, left as is`, and the next step still runs
   (`doc/image-adjust-plan.md`). Timings and bench figures of both steps:
   [doc/observation.md](doc/observation.md#one-generation).
   reference-to-video (image-to-video until 2026-12-07; an older server refuses the new name, and
   `_take` never reads a take's saved mode) takes references tagged by role
   (`engine/_options.parse_references`): `first=` / `last=` frames (an untagged image a frame),
   `image=`, `video=` and `audio=` references, `guide=<audio>@<seconds>`, and
   `latent=<stem>.video.latent`, a take's latents for an upscale engine. A `latent=` request is
   first made of the take's settings, saved in the latents' metadata (`_take`: its prompt, inputs,
   LoRAs, duration, seed and options, the request's options over them, twice its size (`scale=1`:
   its own), a prompt given in place of its own), the take's engine and `-upscale` naming the
   engine. `source=<video>` goes with it: the video (the take worked on in post) through the video
   VAE in place of the take's video latent (offloader `MiniMaxH3.encode_video`), at the take's
   size, its audio latent kept. Alone (a take without its latents), `_take` leaves the request as
   it is and the engine encodes the video's soundtrack too (the audio VAE, cut or padded to the
   output's length) for the refine, then writes the video's own soundtrack in place of the decoded
   one (`_decode`'s `own`), as the experimental H3's `--from-video` does (msvc/experimental/h3):
   decoded, it comes back late and off.
   `_video_inputs` opens the images and hands the pipeline `image=[first, last]`,
   `references=[image or audio path]`, `guide=(path, seconds)` and `take=(video, audio)`
   (`video.load_latents`, LoadLatent's read); an engine whose references run on another
   transformer folds their presence into `extra_key`.
   A video takes the options its engine declares (`OPTIONS`, each name and its values; the
   comfy-minimax-h3 engines' `attention=cudnn`, `scheduler=simple|beta`, `latent=save` and
   `ref_image_size=match|max`, their upscale engines' `denoise=0-1` too, minimax-h3 none), checked before anything loads with the
   references (a third frame or a guide without its seconds refused) and the engine's own limits
   (`check(params)`, minimax-h3's: references alone, no guide), then passed to the pipeline by
   name. `scheduler` replaces the engine's for the generation (simple, or beta for
   comfy-minimax-h3-quality's references).
   `attention`: the pipes run it inside the transformer's `attention(kind)` (`adapter.BaseModel`),
   cuDNN SDPA ahead of flash and ComfyUI's priority restored after (the experiment's
   cudnn_attention.py node).
9. A video mode passes the pipeline its `duration` (seconds; the engine snaps it to its frame grid)
   and gets back its frames, soundtrack and frame rate (`.videos`, `.audio`, `.fps`), and with
   `latent=save` its latents (`.latents`), which `_save_video` writes first beside the output:
   `<stem>.video.latent` and `.audio.latent`, as ComfyUI's SaveLatent writes what
   LTXVSeparateAVLatent splits off, their metadata the request's settings (`LATENT_SETTINGS`, the
   seed and steps resolved) as JSON under `settings`, each announced by a `Latent: <path>` line. It
   writes the video with `runner/video.py`, ComfyUI's CreateVideo and SaveVideo
   (`VideoFromComponents.save_to`): an mp4, H.264 yuv420p tagged sRGB on BT.709, at the engine's
   `CRF`, the sound in AAC at its rate, no metadata. Byte-identical with ComfyUI's for the same
   frames and sound (PyAV 19.0.2, pinned in build.sh and test/comfyui.sh). Then `Saved:`, as below;
   the align and color steps are an image's.
10. An image: save (PNG at ComfyUI's SaveImage `compress_level=4`, lossless), then emit
   `Saved: <output>` immediately "so the client gets the result as early as possible".
   Steps 8 and 9 are `_save`, which a compute engine's result goes through too, so the steps
   reach `esrgan-upscale`. They take the first input as the pipeline decoded it; a compute
   engine reads its inputs itself, so it is read again then, only when a step is asked.

**The wire contract** (what callers parse, identical on stdout and the HTTP body):

```
loading <id> model (<renderer> / <offload>)...   informational
model ready
loading input: <path>                            i2i and i2v only
generating "<prompt≤60>" (<N> steps)...
  0%|step 0/N (00:00)                            heartbeat
 42%|step 5/12 (00:31, 3.50s/it)                 one line per step, tqdm-native figures
 42%|step 5/12 (00:31, 3.50s/it, preview)        the output file holds an image's step preview
align: zoom <x>% x <y>%, ..., aligned            i2i with align only, informational
color: R <x> G <y> B <z>, matched                i2i with color only, informational
Latent: <path>                                   a video with latent=save, before Saved
Saved: <path>                                    THE success sentinel (exit 0 / HTTP success)
ERROR: <message or traceback>                    validation or unexpected failure
CANCELLED: stopped on request, server is idle
SUPERSEDED: a newer request took over, this one was cancelled
```

Error-handling split: expected/validation failures emit `ERROR:` and return False; unexpected
exceptions propagate — cli prints the traceback and exits 1, the server logs it and streams it
into the body (cli.py:97-104, server.py:297-306).

## Caches

- **Resident pipeline**: module globals `pipe`/`pipe_key` (core.py:104-107). The key holds
  everything that changes pipe identity (see above), so changing a LoRA or flipping `<sks>` on
  the angles engine reloads. `release_pipe` (core.py:311) calls `backend.release(pipe)` first —
  freeing host-pinned weights, file handles and the offloader↔module cycle — then gc + per-device
  `empty_cache`. The server adds idle release and `/clear`.
- **Prompt-encode cache** (`install_encode_cache`, core.py:343-444): wraps `pipe.encode_prompt`,
  keyed on the call's FULL (args, kwargs); an unhashable argument (tensor/image — e.g. an
  image-conditioned edit encode) makes the call uncacheable so it never false-hits. Entries are
  parked on CPU and moved back on a hit (frees the VRAM they would pin); eviction triggers when
  available host RAM drops below `min(10GB, max(2GB, 10% of RAM))`, worst entry first by
  `1.3**generation_age * bytes` with an LRU tiebreak, never evicting the current generation's
  entries. With an idempotent model loader a cached encode means the text encoder is never
  streamed in at all. Installed only for non-backend pipes; a backend may install its own in
  `prepare()` (core.py:498-501).

## Determinism and reproducibility

- A fixed seed is bit-identical across runs (the CPU generator + the offloader's node-boundary
  work; see the offloader doc and `doc/comfy-krea2-turbo-plan.md` for the war stories).
- Everything is pinned: engine `MODEL["revision"]` / LoRA revisions / SCAFFOLD revisions
  (mutable HF repos → reproducible installs, validated by check), every wheel + the diffusers
  git commit + both repo commits in build.sh, the `.commit` marker in the deployed tree
  (`check.sh` compares it to its own pin — "Also update in check.sh", build.sh:35).

## Tests

Two suites. `test/unit.sh` checks the code, without a GPU or a model, and `test/run.sh` the images
and the speed of the models.

### The unit tests

`test/unit.sh` runs the checkout's `runner/` with the install's python, packages and backend: the
install comes last in `PYTHONPATH`, and `PYTHONSAFEPATH` keeps the current folder, the install's,
out of its way. A test checks that it is the checkout's. `coverage` and `pyflakes` go to
`test/results/unit/tools-*`, never in the install.

- **Structure** (`test_unit.py`): every function of `runner/` and of `request.sh` has a test class
  of its name, and is measured in `benchmark.tsv` or named there as trivial.
- **Engines**: the models and the backend are stand-ins (`engine/pipeline.py`), diffusers and
  transformers the real ones, so an update that renames what an engine overrides fails.
  `test_engine.py` reads the declarations of all of them.
- **A whole generation** (`test_core.py`, `Whole`): a Z-Image pipeline of random weights, made by
  `helper.model`, through `generate` on the CPU. Plain and through the offloader, the same image.
- **Server**: `helper.server` starts `runner/server.py` on a free port, `core.generate` replaced.
- **Scripts** (`test_bash.py`): each one alone, to a server and to a distant one, the request
  being the same in the three. One shell starts them all: on a Windows machine in a domain, the
  first shell of a program takes a second.
- **Benchmarks** (`bench.py`): callgrind counts between two `os.getpgrp()`, which nothing else
  calls (`--dump-before`), the peak memory is tracemalloc's (numpy's included, not torch's). The
  environment holds the libraries to one code path, so two processors count alike, and to one
  thread, `OMP_THREAD_LIMIT`: torch starts several whatever `OMP_NUM_THREADS`, and their waiting
  loops are counted too. Each process of valgrind loads the modules of its share only (`SHARES`),
  as torch is slow to load there (`doc/observation.md`). The step previews depend on the clock: a
  measured generation runs without.

### The suite on the models

`test/run.sh` turns that determinism into a check for every update of turboCLI or
turbo-offloader. It runs each installed engine, stock and comfy, in each of its modes at seed 42,
and compares the output's md5 and the sampling time with
this machine's reference (`test/reference/<renderer>-<device>-<size>.txt`, committed, `--record` to
write it). Images are only identical within one machine and stack, hence a reference per machine.
Timings come from the runner's own lines (`model ready`, `generating`, `step 0/N`, `step N/N`,
`Saved:`), each stamped on arrival to the millisecond by perl: load, encode, sampling and decode,
sampling deciding (a mask engine has no steps; its time, mostly start-up, is shown, not judged).
Each run also prints its time from launch to `Saved:`, where a client takes the image, not to the
process's exit. `--cool` and `--repeat` keep a throttling laptop from failing a run that is not
slower. The `adjust` engine has two cases on the knight, a drift and a night (`image-adjust`,
`image-adjust-night`): besides its md5, each must print the line of each fix it expects (aligned
and matched; aligned and left as is), since a fix that stops working still saves an image that
`--record` would keep. `--free <GiB>` (`fill.py`, a coprocess that ends with the script) leaves a
run only so much VRAM, to check on a large GPU what streams on a small one.

The video cases (5 s, the md5 the mp4 file's) are a suite of their own, `--video`, filtered from
the case list either way: MiniMax H3 wants a GPU that holds it, so `modal.sh run --video` takes
B200 containers (`gpu_b200`), and a plain run stays on the image engines.

`--comfy <dir>` also runs each comfy engine through a ComfyUI install (`test/comfy.py`: the
template graph, its files from the engine's `COMFY` declaration, its BASE's folded in), alternating
with turbo, each repeat swapping which goes first, so neither always reads the files cold. With one
repeat the first side still reads them cold, so an engine whose model streams off the Volume in its
first step (the Qwen-Image-Edit-2511 family) is recorded and checked with `--warmup`. ComfyUI's
time runs from its server's launch to the image it returns, started with the flags its engine's
graph asks for (`comfy.py args`: `--bf16-text-enc` for comfy-minimax-h3-quality), and
`--disable-pinned-memory` when turbo runs without the pinned copy
(`OFFLOADER_DISABLE_PINNED_MEMORY=1`, the B200 containers). It compares the two, a video's frames
and sound decoded (its metadata differs); `--comfy-only <dir>` runs ComfyUI alone, for a re-sync of
the vendored ComfyUI. ComfyUI's progress bar shifts its start after the second step
(`model_trange`), so its sampling is timed by the same stamps, from the bar's `0/N` to its `N/N`.
`test/README.md` has the usage and `doc/test-suite-plan.md` the design.

`test/modal.sh` runs it on Modal L40S GPUs, one container per engine at once. A case runs only for
an engine installed on the Volume: one that is not ends its container with no case and no error
(`modal.sh install <engine>` first). Its results, turbo against ComfyUI engine by engine, are in
turbo-offloader's `doc/observation.md` (Benchmarks, the L40S machine), with what to read them
with.

### Testing a new engine at the lowest cost

A port of a published model (as Open-H3-Regenerate-2K IC, in
[doc/observation.md](doc/observation.md#tried-and-reverted-open-h3-regenerate-2k-ic)) is verified
cheapest first, and GPU time only goes to what nothing cheaper can show:

1. **Local, free**: engine discovery and its declaration (`core.ENGINES[...]`: BASE, steps,
   options, files), the request rules with stubbed settings (e.g. `_take`), the constants
   against the reference's (a sigma grid computed as the reference computes it).
2. **Tiny-model parity, free (local CPU)**: the reference's own modules against ours on a random
   model a few layers deep, fp32, the same inputs (LoRA names through ComfyUI's
   `calculate_weight`, an embedder, a hook). Pass: fp32 rounding. It catches a wrong mapping or
   formula before any weight is downloaded.
3. **Modal CPU, no GPU billed**: `modal.sh install <engines>` puts the files on the Volume; a
   header-only `modal.sh exec` builds the real model on the meta device and checks every LoRA
   tensor maps onto a weight of its shape.
4. **GPU, one piece at a time**: the main engine alone first, on a take already rendered (its
   latents in `h3in/`), timed from launch to saved video (the real price) and its step times
   watched; its output validated before the next engine or size. A session script stops at the
   first failure. Nothing left running.
5. **Side by side, free**: the outputs beside the earlier ones (fidelity back at the input's size,
   PSNR / SSIM, and crops by eye), in the plan's Results.

A Modal script's inputs travel with turboCLI's working tree (`modal.sh` ships untracked files):
an untracked folder (`h3in/`) holds the test takes and the session scripts.

### Generating images on Modal: which container

Images are made with `test/modal.sh exec <flag> "<command>"` (containers in
`test/modal_app.py`), the inputs staged in turboCLI's tree, the outputs written to `/src/out/`.
Always:

- **Image engines** (FLUX, Qwen, Z-Image, MOSS, SeedVR2...): `--gpu`, an L40S with 64 GiB, the
  cheapest that holds them.
- **MiniMax-H3-Image** (`comfy-minimax-h3-image`): `--gpu` too; nothing streams off the Volume
  every step. `--big` (224 GiB) stays for timings against the L40S references, recorded there.
  Not `--b200`: a single image is mostly the load of its 49 GB, which the Volume bounds, not the
  GPU. Each reference lengthens the transformer's sequence (the conditioning sizes it to a 1024
  to 2048 short edge, a small crop enlarged too), so the price follows their count.
- **`--b200`**: MiniMax H3 video only, which wants the model resident.

The containers stay on Modal. Prices, billed runs and the RunPod comparison:
[doc/observation.md](doc/observation.md#generating-images-on-modal).

Several images go in one container: each `text-to-image.sh` / `image-to-image.sh` call is a new
process that loads the model again. Either `modal.sh serve --gpu`, and the scripts from here with
the URL it prints (A distant server, in Notes), stopped with `server.sh stop <URL>`; or start
`bash turboCLI/bash/turbo/server.sh start 8080 &` in the exec, wait for
`curl -s 127.0.0.1:8080/health`, pass `8080` as each call's last argument (text-to-image's 13th,
image-to-image's 14th, both after `options`), then `server.sh stop 8080`.
`modal billing report --for today --show-resources` gives the billed costs, by complete hours
only. With `--json` each run (app) comes apart, and its memory cost over its GPU cost tells the
container: 0.26 `--gpu`, 0.92 `--big`, 0.13 `--b200`.
Each container prints `modal:` marks timed from its boot (called, sources unpacked, script
done, volume committed). A server's lines are untimed and the client streams them: time the
client's output with a `while read` loop, never through `tr`, which buffers it to the end.

**Behind an HTTPS-inspecting network.** A company network that re-signs HTTPS with its own
root breaks the Modal CLI's uploads (`Could not connect to the Modal server`,
`CERTIFICATE_VERIFY_FAILED`, now and then: its gRPC uses the system store, its uploads only
certifi's). The fix is per process, nothing system-wide: a folder with the company root exported
from the system store, certifi's bundle plus it (`modal-ca.pem`), a `modal_ca.py` that points
`certifi.where()` at that bundle and runs `modal.__main__.main()`, and a `bin/modal` shim
(`exec python "$(cygpath -w "$(dirname "$0")/../modal_ca.py")" "$@"`); then
`export PATH="<folder>/bin:$PATH"` before `sh test/modal.sh ...`. A browser's "continue" page
only lets the browser through for a while.

## Platform notes

- **Windows**: Git Bash required; `getPath()` runs `cygpath -w` + `\`→`/` ("Python does not
  handle backslash"); venv activation is `.venv/Scripts` vs `.venv/bin`;
  `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` "so large VAE decodes fit and avoid the WDDM
  RAM spill" (text-to-image.sh:291-294); LoRA weights parse after the LAST `@` because Windows
  paths contain `:` but never `@` (core.py:127-153); `core.longpaths=true` for clones; the
  installer drops the pipe before touching the HF cache to avoid a permission error
  (install.py:588-589). The scripts use no `unzip`: Git for Windows 2.56 has none, where
  2.42 did.
- **MPS**: fp16 preferred ("bfloat16 support is patchy"), `PYTORCH_ENABLE_MPS_FALLBACK=1` +
  `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` set by the wrappers.
- **Run-time dtype** is independent of the install dtype: cuda→bf16, mps→fp16, cpu→fp32
  (`_device_dtype`, core.py:117-124); install.sh coerces a float32 install request to bfloat16.
  The matte engines skip that seam - `AutoModelForImageSegmentation` keeps the dtype of the
  checkpoint, and BiRefNet ships fp16 - so `_segment.birefnet_alpha` halves on cuda and calls
  `net.float()` everywhere else, a cpu conv refusing a half bias against a float input.
- **Offline generation**: the wrappers export `HF_HUB_OFFLINE=1` (+ datasets/transformers
  variants) for every run; install is the only online step.

## Notes

- The wrappers' server mode never touches python: `request` (request.sh:205) gives curl one
  `data-urlencode` line per field on its input and reads the streamed lines in the shell, `Saved: `
  the success. Never pass a field or a path as an argument: on Windows curl converts its arguments
  to the ANSI code page, which breaks the accents.
- **A distant server** is one given by its URL. `putFiles` sends each file of `images` and `loras`
  first, named by its `cksum` (checksum and size): a file already there stays there, and a LoRA
  keeps its name, which is in the key of the resident pipe. `getResult` fetches each preview,
  latent and result before it prints its line, so a program that reads the lines finds the file,
  and puts the output file back when the run fails.
- The wrappers stay POSIX: the manual runs them with `sh`, which is dash on Debian and Ubuntu. No
  `${1//a/b}`, `<<<` or `$'\n'`. Those that take files start with `set -f`, which keeps the
  shell from reading `a[1].png` as a pattern.
- `turboCLI.pro` is a Qt Creator subdirs project listing files for IDE navigation; nothing is
  compiled.
- Doc records: `doc/engine-inheritance-plan.md` (the BASE mechanism),
  `doc/comfy-z-image-turbo-plan.md` (the first ComfyUI-reuse engine),
  `doc/comfy-flux2-9b-plan.md` (the klein 9B engines: gated install token, fp8 key companions,
  the small decoder VAE),
  `doc/comfy-krea2-turbo-plan.md` (fp8 engines, the `(1 + weight)` RMSNorm trap, per-step parity
  with ComfyUI), `doc/image-mask-plan.md` + `doc/image-mask-split-plan.md` (the earlier standalone
  mask tool) then `doc/mask-engines-plan.md` (folding mask/matte/apply in as engines) then
  `doc/mask-tolerance-plan.md` (the `cutoff` knob + the mask/region merge),
  `doc/mask-glow-plan.md` (the `glow` thickening, and why it does not retire `region`),
  `doc/mask-fade-plan.md` (the soft border a cropped `region` mask needs),
  `doc/image-trim-plan.md` (the `trim` of image-apply-mask, a cutout cut down to what shows),
  `doc/image-area-plan.md` (each input image keeps its ratio; `IMAGE_AREA` since removed),
  `doc/image-align-plan.md` (the `align` option of image-to-image, an edit put back in place),
  `doc/image-adjust-plan.md` (the `color` option, and `image-adjust.sh` for an existing image),
  `doc/distant-server-plan.md` (the shared server, the files of a distant request),
  `doc/image-preview-plan.md` (the step previews, one scheduler hook for every image engine),
  `doc/moss-image-plan.md` (the stock and comfy MOSS-Image pair, ComfyUI's sampler and
  templates),
  `doc/ideogram-4-6-plan.md` (the stock and comfy Ideogram 4.6 pair, the diffusers v0.44.0 and
  transformers bump),
  `doc/minimax-h3-image-plan.md` (the stock and comfy MiniMax-H3-Image pair, the PDD grid, the
  diffusers bump, the 224 GiB Modal container),
  `doc/IMPLEMENTATION_PLAN.md` (this document's plan), `doc/observation.md` (measures,
  comparisons, takes and things tried, as recorded). Script usage blocks live
  in `bash/README.md`, `bash/turbo/README.md`, `bash/python/README.md`.
- The offload backend's internals — vendored ComfyUI subsystem, native vs VBAR paths, CPU
  stream mode — are documented in `turbo-offloader`'s `implementation.md`, its benchmarks in its
  `doc/observation.md`.
