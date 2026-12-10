# turboCLI implementation

LGPL runner for diffusion image generation: two thin front-ends (`cli.py` one-shot, `server.py`
resident HTTP) over one shared core, engines as **pure declaration modules** discovered at
startup, and weight-placement strategy behind a **string-named backend seam** (`backend/<mode>/`,
external, may be GPL — e.g. `turbo-offloader`). The design goals are fast cold and warm starts,
one code path for CLI and server, and adding a model in a handful of declaration lines.

**Style:** code and comments wrap at 99 columns.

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
    video.py         a video engine's frames and sound written to an mp4 (torch-free, PyAV)
    engine/          one declaration module per engine (+ _*.py helpers, not engines): the mask /
                     mask-apply / mask-birefnet / mask-lucida / mask-inspyrenet, esrgan-upscale and
                     adjust "compute" engines live here too, over the _mask / _apply / _segment /
                     _options helpers; _comfy holds what the comfy engines share
  bash/
    python/          build.sh / check.sh -- bundled standalone CPython + uv
    turbo/           build/install/remove/check/check-model/server/text-to-image/image-to-image/
                     text-to-video/reference-to-video/image-to-mask/image-apply-mask/image-adjust
  backend/           EMPTY in-repo (a .gitignore placeholder); build.sh grafts the offloader here
  doc/               plan docs, kept as records after implementation
  test/
    run.sh           the suite: same images, no slower, per engine or all (test/README.md)
    comfy.py         its ComfyUI side: a template graph per comfy engine, PSNR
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
   stack" (build.sh:43-44). `latest` drops all pins with a "not reproducible" warning.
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

## The runner package

### `cli.py` — one-shot front-end

Builds a flat string-valued params dict from 14 argv flags (`cli.py:42-76`; defaults: mode
`text-to-image`, 512x512, duration 5, seed -1, inference -1, renderer `cpu`, offload
`offloader`, slicing `none`) and calls `core.generate(params, emit)`. Every input arrives via argv
flags — no shell interpolation; the wrappers pass `--prompt="$1"` in equals form so a prompt
starting with `-` is not read as a flag (`cli.py:26-28`). Two deliberate orderings:

- `from runner import core` happens **after** argparse (`cli.py:78-80`): importing core runs
  offload-backend discovery before torch (below), and deferring it keeps `--help` instant.
- Exit code is 0 only when `generate` returned True (image saved); an unexpected exception prints
  `ERROR: <traceback>` and exits 1 (`cli.py:82-89`).
- Open issue (2026-12-07): on Windows, with stdout redirected (a file, a pipe, Sky's process),
  Python writes cp1252, so a prompt outside it (Chinese) fails at the `generating` line with a
  UnicodeEncodeError. `PYTHONIOENCODING=utf-8` gets around it.

Must run from the deployed dir — `backend/` is discovered relative to cwd and `model/`/`engine/`
are deduced from the runner's own path; the wrappers `cd` there (`cli.py:30-32`).

### `server.py` — HTTP front-end

A long-lived host that caches the model across generations. Owns only the server-specific
concerns — HTTP, locks, preemption, the idle watcher — and delegates the work to `core.generate`
(`server.py:23-27`). Its flags are parsed first (`server.py:42-56`): `--disable-pinned-memory`
sets `OFFLOADER_DISABLE_PINNED_MEMORY` for the offloader, as cli.py's does. Importing core
(`server.py:61`) then preserves the pre-torch invariant: nothing above it touches torch.

| endpoint | behavior |
|---|---|
| `GET /health` | `ok` (server.py:130-134) |
| `POST /generate` | urlencoded body → the SAME params dict cli builds (`parse_qs`, server.py:184-190); streams emit lines as a plain-text body |
| `POST /cancel` | bumps `latest_id` + `last_was_cancel`; never blocks (server.py:146-156) |
| `POST /clear` | cancel + acquire `gpu_lock` (30s timeout) + `release_pipe` (server.py:158-177) |
| `POST /shutdown` | responds, then shuts down on a thread (server.py:139-144) |

- **Always-200 + streamed body**: the status line is sent before generating, so failure cannot be
  an HTTP code — "the client treats a `Saved:` line as success and anything else as failure"
  (server.py:192-197). TCP_NODELAY is set so each flushed progress line goes out at once
  (server.py:114-117); emit swallows client-gone write errors so the image still saves
  (server.py:199-205).
- **Latest-wins preemption**: requests run in their own threads (`ThreadingHTTPServer`, daemon,
  queue 64) but one generation touches the GPU at a time (`gpu_lock`). Each `/generate` claims
  `my_id = ++latest_id` (server.py:207-211); the in-flight job's `should_stop()` closure compares
  ids each step and returns `"cancel"` or `"supersede"` (server.py:228-233); a request that went
  stale while waiting for the lock emits `SUPERSEDED:` without running (server.py:218-224).
- **Idle watcher**: a daemon thread ticks every 30s and releases the resident pipe once idle
  longer than `--timeout` (default 600s); it *skips* (non-blocking acquire) when busy
  (server.py:85-106).
- **Port scan** (`--scan`): binds the first free port in `[--port, --port + --range - 1]`; the
  probe socket deliberately has no SO_REUSEADDR "so an in-use port reliably fails, including on
  Windows" (server.py:273-291).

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
  for a declaration engine only: one with its own `load()` keeps the published files. Either way `model/<name>` is a self-contained canonical copy. Then fetch the
  engine's declared LoRAs into `model/<name>/lora/` and trim the HF cache for everything pulled —
  disk holds one copy, not cache+copy (install.py:747-760). Idempotent and selective: `base_ok`
  skips the base re-download when the registry already records the pinned revision, and only
  missing LoRAs are fetched (install.py:533-546) — installing `-lightning` over an existing base
  pulls just the LoRA.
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
  the alpha sees the subject on white, and the PNG is about 7x lighter.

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

**Benchmark** (RTX A1000 laptop; BiRefNet always infers at 1024², so input size barely matters):
matte inference ~0.45s on cuda (half) / ~19s on cpu; a full `image-to-mask mask-birefnet` call is
~7s (cuda) / ~24s (cpu), dominated by per-process ~4.5s torch import + ~1–2s model load.
`mask-birefnet`/`mask-lucida` share those numbers; `mask-inspyrenet` is slower (~2s cuda
inference). The torch-free engines (`mask` / `mask-apply`) are ~1.7s wall-clock —
almost all python + PIL startup, the pixel work is milliseconds. So a cutout is the ~7s matte call
+ ~1.7s apply; a mask/region restore is two ~1.7s calls. Prefer cuda; cpu is a slow fallback.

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
| `MODES` | wire modes tuple: `"text-to-image"` / `"image-to-image"` / `"text-to-video"` / `"reference-to-video"` / `"image-to-mask"` / `"image-apply-mask"` / `"image-adjust"` |
| `CFG` | one `(kwarg, value)` pair injected into the pipe call (core.py:599-600); the value may be a dict, one per mode (`by_mode`: comfy-moss-image's templates differ) |
| `INFERENCE` | default step count when the caller passes `-1` (fallback 4, core.py:586-587); a dict too, one per mode |
| `MODEL` | install spec `{repository, model, revision}` (stock); optional `kind` = `snapshot`\|`url` picks a non-diffusers install (verbatim HF repo / raw asset); optional `allow_patterns` narrows the diffusers snapshot (default `model_index.json` + every folder; `flux3-6b` takes its components and `modular_model_index.json` only); it only *renames* the folder: omitted, `resolve_model` falls back to `ID` (core.py:173), which is why COMFY engines declare none |
| `COMFY` | ComfyUI-reuse spec `{repository?, revision, components: [{role, path, ...}]}`; presence dispatches both install and `resolve_model` (core.py:177); a component's optional `alias` is the same file under another name, reused when the ComfyUI folder has it |
| `SCAFFOLD` | tiny config-only snapshot spec (`allow_patterns`, no weights); optional, `comfy-esrgan-upscale` reads its file as is |
| `LORAS` | install-time LoRA list `[{repository, file, revision}]` |
| `GATED` | `True` when the download needs a Hugging Face token: `check-model ENGINES:` adds `gated`. Declared by each gated engine, not inherited |
| `loras(params)` | runtime preset hook → `[(filename, weight)]`, may be prompt-dependent |
| `extra_key(params)` | extra tuple folded into the pipe cache key (core.py:297-301) |
| `load(ctx, params)` | full custom loader, bypasses `_default_load` |
| `run(ctx, params, emit)` | **compute engine**: owns generation, returns a PIL image; short-circuits before the offload ladder / pipeline (core.py:537-549) — mask / matte / apply engines |
| `weights(model_dir)` | an upscaler compute engine's model file (`esrgan-upscale`, `comfy-esrgan-upscale`), for its `run()` |
| `UPSCALE` | `True` on an upscaler (image-to-image to the output size, from its first input): `check --modes` tags it, and on the diffusion path core puts its first input's alpha back on the result |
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
diffusers-side helpers. flux3-6b was once moved onto ComfyUI's FLUX.3 and made offloader-only,
and had to be rebuilt on diffusers. Sharing goes one way only: a comfy engine may build on its
stock sibling (comfy-flux3-6b subclasses flux3-6b's `Flux3Pipe`, comfy-moss-image
moss-image's `MOSSPipe`), never the reverse. It may not, when the two transformers take different
inputs: comfy-minimax-h3-image runs a short loop of its own, since diffusers' H3 transformer takes
packed rows and position ids and ComfyUI's packs them itself.

**Adding an engine — keep the hand-maintained satellites in sync.** Discovery itself is automatic
(drop the module in `engine/`), but five things are written by hand and rot silently otherwise:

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

`check-model.sh` and `remove.sh` deliberately carry *no* list: `runner.check` with no `--engine`
enumerates the registry, so they point at it instead and cannot go stale. Prefer that whenever the
answer is derivable.

| engine | notes |
|---|---|
| `flux2-4b` | TYPE `flux2`, Flux2KleinPipeline, t2i+i2i, 4 steps; pure declaration |
| `flux2-9b` | BASE = flux2-4b; delta: the FLUX.2-klein-9B repo (Qwen3-8B TE, ~35 GB bf16). **Gated** (FLUX Non-Commercial License): install takes an HF token |
| `flux3-6b` | FLUX.3 Image Klein from BFL's diffusers repo, its weights as published (bf16: transformer and Qwen3-VL-4B TE in shards, the FLUX.2 VAE), ~20 GB, `MODEL.allow_patterns` skipping the repo's root BFL copies and fp8/nvfp4 variants. **Gated**. A stock engine: diffusers' own models, with or without the offloader. diffusers ships FLUX.3 as a modular pipeline only, so `Flux3Pipe` (a `DiffusionPipeline` with `Flux3LoraLoaderMixin`) gives it the classic face: `from_pretrained` over the repo's components, an `encode_prompt` on diffusers' Qwen3-VL (the offloader wraps it), a `progress_bar` the runner hooks, the step callback for cancel, `.images`. `load()` takes the offloader's `load_pipe`, as the other stock engines, or `from_pretrained` + `apply_loras` + `apply_offload` without it. comfy-flux3-6b builds on its pipe (`doc/flux3-6b-plan.md`) |
| `z-image-turbo` | TYPE `z-image`, ZImagePipeline, t2i, 8 steps; pure declaration (the README's "sample engine": ~9 lines) |
| `moss-image` | MOSS-Image SFT (~5B) from OpenMOSS's repo, its weights as published (bf16 transformer, Qwen3.5 9B TE, the FLUX.2 small VAE in float32), ~27 GB, t2i only (OpenMOSS publishes no edit model). A stock engine, with or without the offloader. Its pipeline is the repo's own `pipeline_moss_image.py` (Apache-2.0), imported from the pinned install (`official`); `MOSSPipe` keeps its components, encode and decode and gives it the runner's loop: a `progress_bar` the runner hooks, the step callback for cancel, the official CFG in float32 with the uncond pass skipping block 22. Seams for comfy-moss-image: the skip window (`skip_sigmas`), `negative_prompt`, `_decode` and `_before_sampling`. 50 steps, CFG 3, as the README runs it; on the L40S with the offloader, 33.4 s of sampling at 1024² (`doc/moss-image-plan.md`) |
| `minimax-h3-image` | MiniMax-H3-Image (33.1B DiT, 6 steps, one output head per step, no CFG) from MiniMax's repo, its diffusers layout as published (`transformer_diffusers` bf16, H3's Qwen3-VL 32B TE, `vae_diffusers`), ~135 GB, t2i+i2i. A stock engine, with or without the offloader, on diffusers' modular blocks (v0.43.0, the pin): `H3Pipe` gives them the classic face as `Flux3Pipe` does, the text encoder's own blocks (an edit's references resized for it first) behind `encode_prompt` so the offloader's encode bridge and cache wrap it, the rest taking its embeddings and token tags. The transformer lives in `transformer_diffusers`, which the pipeline names (`transformer_folder`) for the offloader's `load_pipe`. diffusers' defaults stand: a size under 4 MP renders on a 4 MP canvas and is resized back. MiniMax-H3-Image Community License (excludes the EU, the UK, South Korea and the US). On the L40S (224 GiB container), sampling 28.1 s at 1024² (on its 4 MP canvas), 23.3 s at 2048², 86.4 s at 4096² (cold); edits 34.3, 33.6, 119.7 s (`doc/minimax-h3-image-plan.md`) |
| `qwen-image-edit-2511` | TYPE `qwen-image-edit`, QwenImageEditPlusPipeline, i2i, `true_cfg_scale 1.0`, 40 steps |
| `qwen-image-edit-2511-lightning` | BASE = the above; delta: 4 steps + the lightning LoRA (install `LORAS` + runtime `loras()`) |
| `qwen-image-edit-2511-lightning-angles` | BASE = lightning; adds the angles LoRA for `<sks>` prompts; `extra_key` = the `<sks>` flag so flipping it reloads the pipe |
| `comfy-z-image-turbo` | same weights as z-image-turbo from ComfyUI's 3 single files. The transformer and the Qwen3-4B text encoder are ComfyUI's own models, which the offloader runs behind the pipeline's calls (`{model: "lumina2", file, config}`, `{model: "lumina2", file}`), the files loaded as they are; `ZImagePipe` encodes through ComfyUI's CLIPTextEncode. The VAE is diffusers' `AutoencoderKL` on ComfyUI's `ae.safetensors`. Offloader-only. Against ComfyUI at 1024² (seed 42, euler): 49.7 dB, sampling at parity (54-58 s against 52.5-58 s) |
| `comfy-flux2-4b` | same weights (and pinned revision) as flux2-4b from ComfyUI's single files: the bf16 DiT (root-level `filename`) and the Qwen3-4B TE, the *same file* comfy-z-image-turbo reuses, so it is often already on disk. The transformer and the text encoder are ComfyUI's own models, which the offloader runs behind the pipeline's calls (`{model: "flux2", file, config}`, `{model: "flux2", file}`), the files loaded as they are; `Flux2Pipe` encodes through ComfyUI's CLIPTextEncode. ComfyUI's `flux2-vae.safetensors` is already in diffusers key layout (251/251 keys), so `_comfy.flux2_vae` loads it straight onto a config-built `AutoencoderKLFlux2`. Offloader-only. Against ComfyUI at 1024² (seed 42): 48.5 dB, sampling 13 s (21 s) |
| `comfy-flux2-9b` | BASE = comfy-flux2-4b; delta: the files (and pinned revision) of flux2-9b as ComfyUI single files: bf16 DiT (`flux-2-klein-9b`, root-level `filename`) + bf16 Qwen3-8B TE (`qwen_3_8b`) + the shared `flux2-vae`, ~35 GB. The offloader tells the 8B TE from the 4B by its width, as ComfyUI does. **Gated** (DiT + scaffold): install takes an HF token |
| `comfy-flux2-9b-distilled` | BASE = comfy-flux2-9b (scaffold, pipeline); delta: its files + `_build_vae`. ComfyUI's distilled Klein 9B template, file for file: fp8 DiT (`flux-2-klein-9b-fp8`) + fp8-mixed Qwen3-8B TE, loaded by ComfyUI's own models as they are, + BFL's small decoder VAE (`full_encoder_small_decoder`, decoder widths 96/192/384/384, same encoder and latents; BFL layout, remapped by diffusers' `convert_ldm_vae_checkpoint`), ~18 GB; offloader-only. Against ComfyUI at 1024² (seed 42): 48.3 dB, sampling at parity (25.0 s against 25.5 s). **Gated** (DiT + scaffold): install takes an HF token |
| `comfy-flux3-6b` | FLUX.3 Image Klein (5.6B), its 16-step distilled flow-map checkpoint (no CFG): text-to-image + image-to-image as ComfyUI's distilled templates, file for file: int8 ConvRot DiT + int8 ConvRot Qwen3-VL 4B TE (both ComfyUI's own models on the offloader) + the FLUX.2 VAE shared with comfy-flux2-4b, ~11 GB. **Gated** (FLUX Kommunity License, both BFL repos). its pipeline is flux3-6b's `Flux3Pipe`, the classic face over diffusers' modular FLUX.3 (`Flux3DistilledAutoBlocks`), encoding through ComfyUI's text encoder: an `encode_prompt` the offloader wraps (encode bridge, node boundary, cache; FLUX.3's own 80-token padding is kept, `install_unpadded_encode` only touching an (embeds, mask) pair), a `progress_bar` the runner hooks, the step callback for cancel, `.images`. The transformer is ComfyUI's own model, which the offloader runs behind the pipeline's calls (`{model: "flux3", file, config}`), its `comfy_attention.config` keys keeping ComfyUI's int8 attention. LoRAs bind as in ComfyUI (its FLUX.3 key map, q/k/v LoRAs on thirds of the fused qkv), and by their diffusers names too (`_lora_names`, BFL's table inverted). References at their own size (the pipeline's, up to 4096²), not ~1 MP as `ReferenceMultiLatent` does. No prompt upsampler yet (BFL recommends one: short edit prompts barely edit, in ComfyUI too). The scaffold is a modular repo (`modular_model_index.json`, which `_engine_installed` accepts). Needs diffusers 7ecb1e1+; offloader-only (`doc/comfy-flux3-6b-plan.md`) |
| `comfy-qwen-image-edit-2511` | the fp8mixed DiT of ComfyUI's template (20.5 GB) + scaled-fp8 Qwen2.5-VL TE, ComfyUI's own models on the offloader (`{model: "qwen_image", ...}`); components span three Comfy-Org repos; the VAE is ComfyUI's own (`comfy_vae`). The edit is ComfyUI's TextEncodeQwenImageEditPlus: each image seen by the TE at about 384² with the prompt and VAE-encoded at about 1024² as a reference (the transformer's `edit`), the references encoded before the text as the node does; then a short loop of its own on the offloader's `comfy_sampler` (KSampler's euler + simple under the template's ModelSamplingAuraFlow(shift 3.1)), VAEDecode and SaveImage. **Offloader-only**. Against ComfyUI (test/comfy.py `qwen_edit`, the 2511 template, Modal L40S, `--warmup`, 2026-12-08) the four 2511 engines are identical, sampling at par: 51.4 s against 51.9, -lightning 11.7 against 11.9, -quality 52.5 against 53.6, -quality-lightning 14.8 against 15.4. Two fixes got there: the reference framed as sd.py frames it (offloader, see its implementation.md), and ComfyUI's sampler, on diffusers' `QwenImagePipeline` and scheduler 37.8 dB (31.0 before the framing). Both recorded in the L40S reference with `--warmup`. Measured on the bf16 transformer (now -quality's): without it the side that runs first reads the transformer cold in its first step (turbo 28.0 s against ComfyUI's 14.8, +89%). Cold, each side in a fresh container: level, 56.8 s from launch to image against 57.9 in one paired run. Both stream the same bytes to the GPU at the Volume's rate (the text encoder's 8 GB in about 8 s, then the transformer's 36 GB over the first step at about 1.4 GB/s), so the first step swings about 1 s either way between runs (turbo 26.0 to 26.9 s, ComfyUI 25.1 to 27.2). Turbo starts faster (7.6 s to its first log line against ComfyUI's 14.9 s server start), then load() takes about 10 s: 8.7 s of it importing diffusers, peft and scipy (see the backend seam), the model setup itself 1.9 s (the transformer mapped 0.3 s, the text encoder built 0.7 s, the LoRA 0.5 s). So the first weight read starts 17.5 s after launch against ComfyUI's 16.2. The Volume is read only from the text encoder's first read, and the transformer only in the first step (read_file_slice, about 25 s); a prefetch from launch lost more in the imports than it saved (see the backend seam). It first gave the input back unedited with blocky artifacts (9.2 dB): the offloader's `load_clip_sd` read the scaled-fp8 Qwen2.5-VL without its scales (no `convert_old_quants`), so the prompt was lost |
| `comfy-qwen-image-edit-2511-lightning` | BASE = the above; entire delta = one extra COMFY component (the LoRA, `LORA`) + 4 steps. On an RTX A1000 Laptop (4 GB, sm_86: the fp8 dequant emulated, 2026-12-07), a splat LoRA recipe (10 steps, 1376x576): about 36 s a step, 411 s cold and 399 s warm from launch to image, ComfyUI v0.46.4 403 s (35.8 s a step); two runs 30.4 dB apart, not bit-exact as on the L40S, and 22.6 dB from the L40S's fp8 image, the same layout. Against ComfyUI v0.46.4 there (test/comfy.py `qwen_edit`, 512, one run a side, turbo first): 29.4 dB, 32.5 to 36.1 once the offloader frames the reference as ComfyUI does: within ComfyUI's own spread there, two of its runs 33.8 dB apart (with part of the model resident, which LoRA-patched weights are requantized follows the free VRAM, see the offloader's implementation.md; two turbo runs differ for the same reason), the same 13.6 s a step from the second on; turbo 79.9 s from launch to image against 114.6, its first step 18.7 s against 26.6 (ComfyUI's "Model Initializing") and no 12 s server start |
| `comfy-qwen-image-edit-2511-quality` | BASE = comfy-qwen-image-edit-2511; delta: the bf16 DiT (40.9 GB), as comfy-minimax-h3-quality is to comfy-minimax-h3. On a splat LoRA recipe (two images, 10 Lightning steps, 1376x576, Modal L40S, 2026-12-07), fp8mixed against bf16: the same layout, lighting and objects, other fine details (22.0 dB: few steps and two LoRAs let the weights' small differences grow); each run reproducible to the bit; a fresh process 45.8 s then 39.5 s warm, against 65.2 and 44.1 |
| `comfy-qwen-image-edit-2511-quality-lightning` | BASE = -quality; delta: -lightning's `LORA` + 4 steps |
| `comfy-krea2-turbo` | both DiT and TE scaled-fp8, both ComfyUI's own models, which the offloader runs behind the pipeline's calls (its "krea2" model), the files loaded as they are; the pipeline encodes through ComfyUI's text encoder as `CLIPTextEncode` does (`_pipeline_class`), unpadded, and LoRAs bind through ComfyUI's own key map (every published naming); the VAE is ComfyUI's own (the offloader's `comfy_vae`); offloader-only; **Gated** (only the scaffold's krea/Krea-2-Turbo, the Comfy-Org weights are open); the scaffold is the scheduler and configs (`doc/comfy-krea2-turbo-plan.md`) |
| `comfy-krea2-turbo-edit-identity` | BASE = the above, image-to-image; delta = conradlocke's Identity Edit V2 LoRA as a COMFY component (1.83 GB, ComfyUI-native keys; prepended at 1.0) + `Krea2EditPipe` on the base's pipeline: the size snapped down to the stock call's 16 grid, which it requires, the references to the offloader's text encoder with the prompt (the node pack's grounded encode) and to its transformer (`edit`: the pack's pixel fit, VAE encode and edit forward), the subject beside the target by default (`REF_POSITION`, since `aligned` holds the source's pose) and boosted by 2; the denoise is stock (`doc/comfy-krea2-turbo-edit-identity-plan.md`) |
| `comfy-krea2-turbo-edit-general` | BASE = the above; delta = the General Edit V2 LoRA in place of the identity one (same repo and revision) and the node pack's General Edit presets handed to the base's `load`: `ref_boost` 4, the reference aligned, so what the instruction does not touch keeps its place |
| `comfy-qwen-image-2-1` | Qwen-Image 2.1 (7B, generates and edits with the same weights): text-to-image + image-to-image on `QwenImage21Pipeline`, ComfyUI's three templates file for file: int8 ConvRot DiT + int8 ConvRot Qwen3-VL 8B TE (comfy-kitchen int8 kernels) + the RGBA VAE, ~17.3 GB, ungated. The transformer is ComfyUI's own model, which the offloader runs behind the pipeline's calls (`{model: "qwen_image21", file, config}`), its prefix K/V cache included, so sampling matches ComfyUI's speed; TE flat to nested with an `Identity` lm_head; the VAE is ComfyUI's own Wan 2.2 model, opted in through the offloader's `comfy_vae`, so it decodes as ComfyUI does (1024² whole on a 4 GB card, in row strips). Scheduler pinned to ComfyUI's shift 0.69 + simple, 25 steps; RGBA output (PNG). References sized to the output's area, not ~1 MP (`load()`'s `Pipe` sets `output_resolution`): a reference of the output's size stays as it is, since another size shifts the edit (ComfyUI's `TextEncodeQwenImage21` says so); under 288² a whole factor (2x...) keeps it above the Qwen3-VL processor's 256² minimum, whose enlarging would no longer match the latents. Needs diffusers da1d3829+; offloader-only (`doc/comfy-qwen-image-2-1-plan.md`) |
| `comfy-qwen-image-2-1-turbo` | BASE = the above on Qwen-Image-2.1-Turbo, Qwen's 8-step distillation (CFG 1); entire delta = the transformer component swapped for Comfy-Org's int8 ConvRot Turbo file (same repo, revision-pinned) + `INFERENCE = 8`. TE, VAE and scaffold are the base's (Turbo's transformer config is identical); the schedule is Turbo's own: `load()` wraps the base's and samples `SAMPLE_SIGMAS` unshifted, as Qwen's Turbo `model_index.json` and scheduler config set it and ComfyUI's Turbo templates pass it (`ManualSigmas`), so it always runs those 8 steps (diffusers ignores a requested step count once `sample_sigmas` is set). The base's shifted "simple" schedule left grain: fine-grain energy 11.7 against ComfyUI's 8.8, now 8.8 and 33.4 dB from ComfyUI's render. Its file sets ComfyUI's int8 attention on blocks 1-31, which ComfyUI's own model honors |
| `comfy-moss-image` | MOSS-Image SFT as ComfyUI's two templates run it, file for file: int8 ConvRot DiT + Qwen3.5 9B w4a8 TE (both ComfyUI's own models on the offloader, `{model: "moss_image", ...}`) + the FLUX.2 small VAE, ComfyUI's own too (`comfy_vae`, fp16 where ComfyUI picks it), and Comfy-Org's edit LoRA for image-to-image, ~13.3 GB, ungated. Its pipeline is moss-image's `MOSSPipe`, encoding and decoding through ComfyUI's models, sampled by ComfyUI's own sampler (the offloader's `comfy_sampler`, bit-identical to ComfyUI's on CUDA). An edit is chaotic: a 1% difference in its first step's inputs (diffusers' VAE in bf16 against ComfyUI's in fp16) became another picture after 30 steps, ComfyUI's own included, so the reference is ComfyUI's encode exactly; its keys and values are computed before sampling, as `extra_conds` does (`_before_sampling`). Each mode is its template: t2i 25 steps, CFG 2.5, er_sde + simple, block 22 skipped for the first half; i2i 30 steps, CFG 4, euler + normal, block 22 skipped throughout, a fixed negative prompt, the source at ~1 MP as the reference (its keys and values computed once, the transformer's `edit`), the LoRA. `INFERENCE` and `CFG` are per mode, `extra_key` reloads the pipe when the mode changes (only edits carry the LoRA). No prompt upsampler. By design, CFG combines the velocities as the official loop does (ComfyUI the denoised, equal but for rounding), and an edit renders at the requested size (the template's latent takes the scaled source's). Against ComfyUI on the L40S at 1024² (seed 42): t2i 40.4 dB, sampling 9.17 s (9.28 s); i2i 30.8 dB, 11.17 s (11.13 s). Offloader-only (`doc/moss-image-plan.md`) |
| `comfy-minimax-h3-image` | MiniMax-H3-Image as ComfyUI's two templates run it, file for file: int8 ConvRot DiT + Qwen3-VL 32B int8 ConvRot TE (both ComfyUI's own models on the offloader, `{model: "minimax_h3_image", ...}`) + the fp16 image VAE, ComfyUI's own too (`comfy_vae`), ~49 GB, ungated. Its pipeline, `ComfyH3Pipe`, is a short loop of its own (MiniMaxH3ImageConditioning, KSampler, VAEDecode): 6 steps, CFG 1 (one pass), euler + simple on the PDD grid the file's metadata declares (`comfy_sampler` reads it off the transformer's file), the schedule passed to the transformer for its heads. An edit's source, at 4 MP on the 32 grid as the edit template sizes it, is `<Picture 1>`: the text encoder sees it at a 1024 short edge, the VAE at a 1024 to 2048 short edge, after the text encoder and before sampling (sized once by the transformer's `edit`, encoded in its `extra_conds`: the H3 VAE sizes its tiles to the free VRAM, and this order gives ComfyUI's images exactly). No prompt expander; an edit renders at the requested size (the template takes the scaled source's). Tested on Modal only, on the 224 GiB container (`modal.sh run --big`); its images run on the 64 GiB one (`--gpu`). MiniMax-H3-Image Community License. Against ComfyUI on the L40S (224 GiB container), images identical at every size, sampling 5.22 s (5.19 s) at 1024², 8.07 s (8.11 s) at 2048², 19.30 s (19.32 s) at 4096²; edits 8.81 (8.76), 12.29 (12.32), 25.94 (26.53). Offloader-only (`doc/minimax-h3-image-plan.md`). `reference=match` (2026-12-06): an input image under the template's 4 MP keeps its size (only a larger one shrinks), the VAE still raising it to a 1024 short edge, so the caller sizes its references; default off, as the template. Six of 0.2 to 0.75 MP at 2816x5632, two LoRAs: sampled in 48 s against 84 (8.0 s a step against 14.0), as faithful by eye. Four seeds of a medium close-up on them, warm: 54 s an image against 91, the armor, the face and the props alike, but one take of four framed wider (full length), the subject a touch smaller in two; the references' face was small (0.75 MP), so a large face reference stays untested. It applies to every reference of a call: a main face reference sent at 4 MP or more is sized as the template does |
| `minimax-h3` | TYPE `minimax-h3`, MiniMax H3 (33B audio-video DiT, Qwen3-VL 32B TE, video and audio VAEs; no CFG) from MiniMaxAI/MiniMax-H3's diffusers layout, the t2va/fl2va half (`transformer/`, not `transformer_ref/`), ~143 GB, text-to-video + reference-to-video: diffusers' modular `MiniMaxH3Blocks` behind `H3VideoPipe` (as minimax-h3-image's H3Pipe: the text encoder split out behind `encode_prompt`, the denoise bar rerouted), its defaults and limits (50 steps, 5 to 15 s at 24 fps, the first input stretched as the first frame, a second cover-cropped as the last); the frames to 8 bits as ComfyUI's save_to does |
| `comfy-minimax-h3` | MiniMax H3 as ComfyUI's templates run it (`video_minimax_h3_t2v` / `_i2v`, the Turbo LoRA off), file for file: int8 ConvRot fl2va DiT + Qwen3-VL 32B NVFP4 TE + int8 ConvRot video VAE + fp32 audio VAE (~40 GB), ComfyUI's own models on the offloader (its `minimax_h3` model, two `comfy_vae`, `comfy_sampler` res_multistep/simple at shift 12): MiniMaxH3ImageToVideo (the duration snapped to the 17k+5 grid, the keyframes sized by the node and encoded by the video VAE), RandomNoise, 20 steps on the flat pack of the video and audio latents, VAEDecode + VAEDecodeAudio (its loudness cap), crf 18; with references `video_minimax_h3_r2v`: the int8 ref2va transformer (`transformer_ref`, ~61 GB in all), MiniMaxH3ReferenceToVideo (`MiniMaxH3.reference_to_video`: pictures, `video=` reference videos as its 330-366 take them, the file's soundtrack as `ref_video_audio`, audio), the frames and an audio guide pinned by MiniMaxH3AddGuide (`add_guide`). Against ComfyUI on the L40S at 512², 5 s: identical, sampling −1% (t2v) and +0% (i2v) (`doc/minimax-h3-video-plan.md`) |
| `comfy-minimax-h3-quality` | BASE = comfy-minimax-h3; delta: Comfy-Org's highest precision files (bf16 DiT and TE, fp16 video VAE, ~98 GB), the TE in bf16 (`--bf16-text-enc`), crf 12; with references the bf16 ref2va file and the beta scheduler (the default `scheduler=` overrides): the base and Ref2VA graphs of the experimental H3 (`msvc/experimental/h3`, `remote/gen.py`), the keyframes as given (gen.py's ImageScale center crop left to the source); identical with that graph in ComfyUI. References on the fl2va transformer instead were tried and dropped: `comfy-minimax-h3-fl2va-quality` and its `-upscale` (ab86963, reverted), its files without `transformer_ref`, identical to ComfyUI's Ref2VA graph with its unet swapped for fl2va's (B200, 5 s at 1376x576: 44.4 dB). On a car shot its takes were crisper and no longer showed Ref2VA's pinned first frame standing out, but glitchier: Ref2VA's take was the better by eye (fine detail counts rain and noise too). A bf16 hybrid, fl2va with ref2va's `adaln_proj` in blocks 25 to 49 (smhfacct's merge), rendered as fl2va. Its transformers swapped for the pruned int8 ConvRot files (the rest its own, 2026-12-04, B200, a car shot, 5 s at 1376x576, `attention=cudnn`): the same take (30.9 dB, by eye only the wet street's reflections a touch dimmer), but no faster, 2.89 s a step against 2.33 and 2:16 against 2:19 from a cold container: the engine keeps bf16 |
| `comfy-minimax-h3-upscale` | BASE = comfy-minimax-h3; delta: reference-to-video only, the community MiniMax H3 Latent Upscaler (3D)'s file (`upscaler` role, LBH-123-AI's repo, ~0.7 GB), 8 steps, `UPSCALE`, `check` requiring `latent=`: a take's latents (`latent=save`), the request made of its saved settings (`core._take`), enlarged by the node's network (offloader `minimax_h3_upscaler`), then refined by the base pipe at the output size, denoise 0.45 (`REFINE_DENOISE`; option `denoise=` 0 to 1 in its place, `OPTIONS` declaring the range `(0.0, 1.0)`, which core checks as a number (`_options.allowed`); 0 skips the refine and decodes the enlarged take, as ComfyUI's BasicScheduler gives no sigmas at 0; run on a B200 since, 2026-12-04: with `source=` alone, `scale=1` and `latent=save`, an encode and a decode), the take's inputs re-applied, its audio latent decoded as it is: the experimental H3's `--from-latent --hires 2`; `scale=1` (`OPTIONS`) renders it at the take's own size, the upscaler skipped (the latent already the target's shape), and a prompt given replaces the take's: the same take, its motion kept, its fine detail redrawn; such a take goes to a 2x as any (`_take`: the upscale engine's own takes accepted, their latent=, scale and denoise left out) |
| `comfy-minimax-h3-quality-upscale` | BASE = comfy-minimax-h3-quality; the same delta, for its takes |
| `comfy-minimax-h3-fizgig` | BASE = comfy-minimax-h3; delta: text-to-image + image-to-image, a still as ComfyUI-Fizgig-H3-Still renders it (shootthesound's node pack, MIT, @ 10d5171, `test/comfyui.sh` installs it): the 8 MP workflow without its Turbo LoRA, 50 steps, the base's transformers (fl2va, and ref2va for `reference=match`), text encoder and video VAE (~60 GB, no audio VAE). The base's pipe on no duration: FizgigH3StillLatent's one video latent frame (and two audio ones, sampled and dropped, `own` skipping the audio VAE), er_sde + simple (`load`'s `sampler`); input images MiniMaxH3ReferenceToVideo's `<Picture n>` on the fl2va transformer, as the edit workflow, each stretched to the output's size (`_scale`, its AILab_ImageResize; ImageScale in the reference graph). FizgigH3StillDecode, a lone latent decoded as five copies and its fourth frame kept, is ComfyUI v0.46.4's own VAEDecode (`vae.py:1000-1012`): no offloader change. Against ComfyUI on the L40S at 1024² (`--warmup`): identical, sampling 10.74 s (10.86 s) t2i, 24.01 s (24.28 s) i2i. An edit at 2688x1120 (2026-12-04, an original explorer into a temple): a cinematic wide shot, but the subject turned away, the source a casting reference; comfy-minimax-h3-image kept her face and props, more photographic, in 15 s against 1:20. Its text to image is where it shines (`doc/minimax-h3-fizgig-plan.md`). `reference=match` (2026-12-04) is the community's reference workflows: ref2va, each reference at its own shape (`extra_key` picks the transformer, the base's `load` takes it as `ref`), "match" as the offloader sizes them; an image engine's declared options reach its pipe as a video's do (`core.py`). four references of 0.2 to 0.7 MP at 4096x1536, 18 steps of er_sde + beta: sampled in 15 s on the B200 (cudnn) |
| `comfy-minimax-h3-fizgig-turbo` | BASE = comfy-minimax-h3-fizgig; delta: the pack's main workflows, larryvrh's MiniMax H3 Turbo LoRA (v4 step 600 EMA, Apache-2.0, ~0.8 GB) at 0.38, 20 steps. Its 50 `adaln_proj.linear` patches were trained on the full-width AdaLN the pruned file lacks: ComfyUI's lora.py logs an error for each and skips it at the first step (~5 s, both sides, the 96768x2688 product computed before the reshape fails), so only its attention and MLP patches apply. Identical on the L40S at 1024², sampling 9.39 s (9.31 s) t2i, 13.50 s (13.35 s) i2i; its 3 MP edit as the base's, in 35 s |
| `mask` | **compute engine** (declares `run`, not a pipeline); mode `image-to-mask`; torch-free pixel-diff / grown-box mask (options `mode=default\|region`); register-only install; options `cutoff=N` (0-255), `glow=N` (pixels, `default` only: the mask grows by about N, graded, which covers the outline a removal leaves where `region` would have boxed the whole footprint. It does not replace `region`, see `doc/mask-glow-plan.md`) and `fade=<l>:<t>:<r>:<b>` (pixels per border, either mode: the borders of a crop ramp to 0 over that many pixels, never more than a quarter of a side, since a grown box fills a crop to its edge, or a change runs off it, and the caller pads it back into a seam. 0 keeps a border hard and the caller owns the distance, see `doc/mask-fade-plan.md`). Both are off unless sent |
| `mask-birefnet` / `mask-lucida` / `mask-inspyrenet` | compute matte engines, mode `image-to-mask`; MODEL `kind` snapshot (birefnet/lucida) or url (inspyrenet); `mask-lucida` BASE = `mask-birefnet`; optional plate keeps the cast shadow; options `cutoff=N` (shadow floor) |
| `esrgan-upscale` / `comfy-esrgan-upscale` | compute upscalers, mode `image-to-image` on the first input (`esrgan_upscale.py`): spandrel loads Real-ESRGAN x4plus (url xinntao release `v0.1.0` / one COMFY component, no scaffold), the model stays resident (one, keyed by file and device), runs fp16 `channels_last` on a GPU (54 dB from fp32, 3.3x faster on an A1000) in 512 tiles overlapping by 32 with ramp blending (halved on out of memory down to 128: ComfyUI's numbers), then lanczos to the output size. An alpha channel follows at the same size |
| `comfy-seedvr2-3b-upscale` / `comfy-seedvr2-7b-upscale` | ComfyUI's SeedVR2 template (`utility_seedvr2_{3b,7b}_int8_upscale_image`) on Comfy-Org's int8 ConvRot transformer and fp16 VAE, ComfyUI's own models on the offloader (its `seedvr2` model, `comfy_vae` tiled at 512/128, `comfy_sampler` euler/simple at ×1000): the first input resized to the output size (lanczos), zero padded to the 16 grid, VAEEncodeTiled, the latent and a ones mask as the condition, one Euler step from seeded noise with the stored positive embedding (no text encoder, `load_pipe_comfy(..., None, ...)`), VAEDecodeTiled, cropped back; the 7B inherits the 3B with its own file. Against ComfyUI on the L40S: -3% (3B), -5% (7B) (`doc/seedvr2-plan.md`) |
| `mask-apply` | compute engine, mode `image-apply-mask`; applies a mask via `composite` or `putalpha`, or trims an image down to what shows via `trim`; register-only; options `mode=composite\|putalpha\|trim`, `pad=N` and `speck=N` for `trim` |
| `adjust` | compute engine, mode `image-adjust` (`image-adjust.sh`); the align and color steps of image-to-image on an existing image, images `base,reference`, options `align[=<percent>]`, `color[=<levels>]` and/or `transfer[=<strength>]` (the key alone for the default), in that order; transfer grades toward another picture (`runner/transfer.py`, Reinhard in OpenCV's float L\*a\*b\*); register-only; also holds the steps' `parse` and `step`, which `core.generate` imports |

**Tried and reverted: Open-H3-Regenerate-2K IC** (NVlabs/Sana `sol-engine`, in `040516d`, reverted
in `ef9004d`; the plan, the port and the measures in that commit's
`doc/minimax-h3-ic-upscale-plan.md`). NVIDIA's IC LoRA on H3's Ref2VA model, with HyperFlow 8-step
and LMS Sharp, re-renders a take in 3 steps with the take itself as a clean reference video.
Ported as two upscale engines, matched to IC's own code on a tiny model at fp32 rounding. On a
5 s 1376x576 take at 2x on a B200 it was faster than the 2x upscale (160 s against 201 s) and
closer to the take (37.9 dB / SSIM 0.965 against 33.9 / 0.940, scaled back to the take's size).
What was not good:
- concentric ring ("fingerprint") patterns on bright, smooth skin, with or without Sharp, and
  over-sharpened skin: by eye the 2x upscale looks better, despite IC's better measures;
- extra files: the full-form Ref2VA model (66 GB bf16, 34 GB int8) and IC's three LoRAs (12 GB);
- takes of 124 frames at most (about 5 s, IC's trained length).

Untested: a 768-row take (IC's training size), its 4-step sampler, and NVIDIA's own CLI on the
same take, which would tell a gap in the port from IC itself.

**Not adopted: the LMS / Sharpness LoRA** (Alissonerdx/Minimax-H3-ComfyUI,
`minimax_h3_lms_v1.0_r64`, 2026-12-08, read only). A ref2va LoRA (rank 64, full-width AdaLN)
that re-renders a take with the take as a guide over every frame (MiniMaxH3AddGuide at frame 0),
8 steps under a 4-step turbo LoRA. It is a second pass over a take, as the upscale engines are,
and IC's Sharp already over-sharpened skin, so it was left out. turboCLI's guides pin frames
and audio only, so it would need a whole-take guide.

**Not adopted: fal's Realism People LoRA** (fal/MiniMax-H3-Realism-People-LoRA, rank 32, attention
only, 131 MB, trained on fl2va for text to video). It needs no code: `loras=` takes it, and on
comfy-minimax-h3-quality's bf16 ref2va all 104 patches apply. A fedora take with
`in_fedora.png` as an image reference (2026-12-08, B200, 1376x576, 5 s, 20 steps, seed
1791222669, `attention=cudnn`, the trigger word `r34l1sm` in both prompts, `h3in/realism.sh`):
the same shot and performance, the sampling unchanged (2.33 s a step); with it, the skin a little
less glossy, its creases and stubble a little more defined, but the take worse by eye: the face
drifts from the reference (narrower eyes, more generic features) and the picture is flatter and
dimmer. The voice degrades too, the same words and loudness (−17.8 LUFS against −18.4) but its
harmonics smeared and the noise floor 3 dB higher: H3's video and audio share the attention it
patches. A LoRA trained on other people pulls a referenced face toward them.

**Later: the Fun ControlNet Union 2.0** (alibaba-pai's, in Comfy-Org/MiniMax-H3's
`model_patches/`, 2026-12-08, read only). A control video (depth, pose, canny, a 3D blockout's
render) sets the camera and the motion, the prompt and references the look. ComfyUI 0.46.4 has it
(`comfy/ldm/minimax/controlnet.py`, `MiniMaxH3FunControlNetApply` and its patch in
nodes_minimax_h3.py:427-631, the loader in nodes_model_patch.py:306-336): 10 control blocks
added to the video tokens after base blocks 0, 5 ... 45. Both 2.0 files (bf16 8.4 GB, int8
4.5 GB) are `adaln_basis`, the pruned form, which the engines' pruned transformers match
(`init_stream` refuses a full-width base). The vendored model.py honors `patches_replace`, so
the offloader would vendor controlnet.py and mirror the patch; turboCLI a `control=<video>` input
(dropped 2026-12-09: the takes below trade the picture for the camera).
Higgsfield's Blender workflow on Seedance 2.5 is the same idea without a control net (2026-12-09,
@adilinthewild's blog): a greybox viewport render, 1920x1080 at 24 fps, 30 s, given as a
reference video, "SOLE authority for camera and timing", over a video-to-video pass, with stills
for the characters and the place, and a prompt that names each proxy (a red box the hero, its red
face the way he faces) and every beat to the half second. Its use case 1 on
comfy-minimax-h3-quality with the previz as `video=` (2026-12-09, `h3in/blocking.sh`, B200, 10 s
at 1344x768, the previz cut to 512x288: a reference is never enlarged, and at its 1344x768 canvas
a 15 s previz doubled the sequence; 12.55 s a step, 6 min, about $0.80; the prompt in the six
sections of the ref guide, `[reference generation]`, the box mapped to the Hero, the camera path
in the guide's vocabulary): the shot's outline kept, a frontal approach, an arc behind him, a rear
view down the gates with the six ninjas (one on a lintel) and the first attack, one take, the
looks of the three stills held; the camera not frame-aligned, the arc a second early, the high
rear angle and its push in lost. `h3in/blocking_score.py` (camera motion by tracked corners and
RANSAC, take against previz) gives pan r −0.09, zoom −0.04, roll +0.16 against Seedance 2.5's
+0.93, +0.55, +0.32 over the same 10 s: a `video=` reference guides the shot, it does not pin the
camera; that takes the control net, at 5 to 15 s. Its control from a previz without its Blender
scene is a depth video: Depth Anything V2 frame by frame flickers (each frame its own range,
whole-frame brightness swings of 19 to 21 levels where the camera holds), a range smoothed over
a second halves that; Video Depth Anything Small (Apache-2.0, `h3in/blocking_depth.sh`, 39 s on
an L40S) cuts the frame-to-frame change three to five times, normalized once over the video.
A scene's own Z or Mist pass needs none of it. That depth through the 2.0 bf16 patch in stock
ComfyUI (2026-12-09, `h3in/blocking_control.sh`: test/comfy.py's quality Ref2VA graph, the three
stills, MiniMaxH3FunControlNetApply at 1 from 0 to 1, the prompt without `<Video 1>`; B200,
12.06 s a step, 511 s with the patch's first download, about $1.15): pan r +0.93, zoom +0.39,
roll +0.27, Seedance's adherence; the approach, the arc on its second and the rear view down the
corridor where the previz puts them, the looks held. A depth video has no void: the tunnel
stands from the first frame where the previz is empty. The case for the port above. But by eye
the rest worse than the `video=` take: about ten ninjas for six, the picture flatter, the sound
muffled (its noise floor −54 dB against −62, a half of the 200 Hz to 4 kHz energy gone; the
control adds to the video tokens alone, `control_apply_audio = false`, but the audio shares their
attention). At strength 0.8 from 0 to 0.7, the H3 + 3D blockout tutorial's: the sound's
spectrum back, the floor at −58 dB, the camera looser (pan r +0.60, zoom and roll lost), the
ninjas as many; 307 s, about $0.75; by eye much the better take, the settings to start from.
alibaba-pai's card runs it on the base `transformer/` (t2va / fl2va, no references; ComfyUI's
template on ref2va) at 40 steps and scale 1.0. The node fits the control video to the output by
a center crop (nodes_minimax_h3.py:445, `common_upscale` with "center"), never a stretch: on a
2.39 canvas a 16:9 depth gives its middle band. 15 s at 1376x576 so (`prompt_control_15s.txt`,
13.88 s a step, 394 s, about $0.87): pan r +0.35, tilt −0.26, zoom +0.49, roll +0.41 against the
previz cut to that band; the `video=` take beside it (377 s, about $0.84) pan +0.16, zoom −0.16,
the blocking lost as at 10 s. By eye both far below Seedance 2.5's first 15 s: in the fight the
bodies merge and smear from frame to frame, with no weight, where Seedance's keep their shape; 576
rows against its 1080, and a previz framed for 16:9 cropped top and bottom. Of the two, the
`video=` take looked the better overall. Likely why, untested: the depth holds the bodies to the
previz's rigid boxes, where `video=` leaves the model its own motion. Set aside there: the camera
for the picture. The card's own terms (no references, 40 steps) are no way out: without
references nothing holds the characters' looks. A slow scene suits `video=` far better: use case
2's diner (six men at a round table, a 2560x1080 previz, its colored figures one per man), shot
one alone (the previz cuts at 14.0 s, sent at 512x216), the diner and the five men on screen as
pictures (the boss off-screen, his picture left out so nothing pulls him in), the four lines as
`<d>[English] ...</d>` with (S1) to (S4); B200, 14 s at 1376x576, 15.48 s a step, 422 s, about
$0.94, `latent=save` (`blocking.sh` taking the folder and the pictures since). Each man in his
previz seat, the teal back wiping the foreground left to right as in the previz, the waitress's
pour, the frame ending on blue and green, every face held: pan r +0.59 against the tunnel's
−0.09.
The tunnel's 15 s on fal for scale (`h3in/blocking_fal.py`, 16:9, the previz's first 15 s at
1920x1080 as Video 1, the Seedance-style prompt): HappyWan at 720p (about $1.50 at its half-price
launch rate, output and reference seconds billed) pan r +0.91, zoom +0.63, roll +0.55, above
Seedance's +0.88, +0.55, +0.33 on the same previz, its beats where Seedance's are; Magi 2 at
1080p ($1.50, output only, 25 fps) +0.49, +0.44, +0.07, the beats kept, its opening near black.
The diner on HappyWan for the same comparison (its own prompt, our take's beats
in its Image/Video wording; the same 6 pictures, the previz's first 14 s at 1280x540; 21:9, 720p,
14 s): 1470x630, 337 frames, about 12 min from upload to result, $1.40 at the launch rate.
By eye the closest to the previz of the three: the teal back fills the foreground at 3 s and has
wiped to frame right by 5.5 s as in the previz, as in Seedance's, where H3's crosses about 2.5 s
late, at 8 s; the waitress's pour at 10.5 s and the end on blue and green in all three. The pan
score says otherwise (H3 +0.59, Seedance +0.01, HappyWan -0.30): here the big foreground back
carries the corners, so the fitted motion is the wipe's as much as the camera's; on this shot the
score is not a ranking, the sheet is (Desktop/image/h3-blocking/diner).
Prompt adherence of the three on the diner (frames every second and the
transcripts, faster-whisper on Modal's CPU since Hugging Face is blocked here): H3 the closest to
its prompt: every line verbatim, one at a time, each beat in its place (Yellow jabbing the
tabletop, Purple's glass, steam off the cups, Green in from frame right with his toast, the
waitress topping up his cup, the boss off-screen, the end on Blue centred and Green right, the old
man's newspaper, the film look), its misses the boss's line at 8 s over the pour instead of after
it at 10.5 s and the wipe late against the previz. HappyWan the blocking's timing but not the
acting or the look: Yellow sits back smiling instead of jabbing, Green there from the start, the
lines run together from 7 s with no quiet beat, a bright clean image without the 500T grain.
Seedance (its own, longer 30 s prompt) the wipe, the red shoulder sliding out and the lines, the
boss too over the waitress, the first two lines rushed into 6.7 s. HappyWan's price is fal's
launch half: its list rate is $0.10 a second at 720p on output and reference seconds alike, $2.80
for this take (3.0x our $0.94).
HappyWan's take judders: its motion steps every 4 frames (in its busiest second 3.6, 1.4, 1.6,
1.4 px a frame, repeating: the 4th change about 2.5 times the others, a 6 Hz beat), the
timestamps an even 24 fps and no frame repeated; likely its latents' 4 frames each, the jump at
each hand-over. H3's motion is even (frame-to-frame unevenness 0.03 of the motion, HappyWan's
0.55).
The diner take's 2x without its previz (its latents with the saved
settings rewritten, the `video=` input dropped, a prompt without `<Video 1>`; no turboCLI change):
14 s at 2752x1152, 146 s a step, 1,284 s, about $2.85, 131 of 183 GB. Topaz's Iris 3 run on it
by the user (a 2x to 5504x2304, HEVC at 106 Mb/s): faces crisper (eyes, teeth, a name tag
readable), the film grain the prompt asked for cleaned away, contrast and saturation up a touch.
A script renders the whole workflow on the diner as a 139 s explainer (the
frames composed in Python, piped to the Sky runtime's ffmpeg, the take's sound under its plays, the
take's and the 2x's turboCLI command lines on their own slides as we ran them, ComfyUI credited for
the H3 workflow and the offloader, in omega.gg/turbopixel's colors: its #161624 ground, white on
its #008cdc highlight, its wheat (#f5deb3) accent; one line a slide), with the post's Seedance 2.5
render and HappyWan's beside the H3 take, each priced, then each full frame with the previz inset.
No blocking score card (the pan score undersold a take that held its blocking), no URL on screen
(credits name the post, its author and the blog), the final 2x titled. Seedance's: no file of it in
the blog, it is cropped from the post's YouTube video (OiULPvTJ-0E at 8:27, a 1204x504 panel over
its previz, frame for frame with our previz from 507.125 s) into
a 14 s clip with yt-dlp (pip, ffmpeg from the Sky runtime), its sound
under the comparison (each track brought to one loudness: the YouTube mix is about 7 dB louder than
the take). Seedance's price beside ours, at BytePlus's list rates as third-party pages quote them
(the ModelArk table does not come through a fetch): with a video input $6.40 (720p) and $7.00
(1080p) per million tokens, width x height x 24 / 1,024 tokens a second, the output and reference
seconds billed, so a 15 s take with a 15 s reference is about $4.15 at 720p (4.4x our $0.94) and
$10.20 at 1080p (2.7x our $3.79 with the 2x); resellers quote $0.35 to $0.81 a second at 1080p,
Higgsfield 105 credits for 15 s at 720p.
An upscale in windows to
save on the superlinear cost (2026-12-09, the first 10 s): H3's video latent is a 2-latent head
for 5 frames, then 5 latents per 17 frames (ComfyUI nodes_minimax_h3.py:50-63), so a window is
whole blocks behind the take's own head (the take's latents cut there), two
of 158 frames (6 s to H3) overlapping 68 frames, each 2x on its own B200 (40.5 s a step, 434 and
458 s), joined in frames, or in 2x latents (the windows' 2x latents,
then one decode at `scale=1,denoise=0`, 118 s). Aligned to the frame, no jump in the frame-to-frame
change, but not invisible: at denoise 0.45 each refine redraws its own shot (every 2x, the baseline
too, about 5.5 levels from the take at 1/16 size: a head a few pixels over, a background figure
there or not), so the windows disagree in the overlap. The frame crossfade doubles the head and
dips sharpness 35%; the latent one smears it, a 5% dip, the face soft for half a second. Both
windows about 11% less sharp than the baseline on either side (the shift a fixed 12, not the
cause; unexplained).
And no saving at 10 to 15 s: 13.2 s upscaled for 10 s plus a load per run, about $2.24 against
about $2.85 for 14 s, more a second. Invisible joins would take windows inside one sampling run,
their predictions averaged in the overlaps each step (the audio split with the video): an engine
change. sfumato-ai's tela (a C++/CUDA H3 engine, BUSL-1.1, read 2026-12-09) has them
("MultiDiffusion", its plain average measured with a seam jump) but no 2x refine, no B200
(RTX 30 to 50, RTX PRO 6000, DGX Spark only) and no bf16: dense int8 is its best, 4-bit 24.7 dB
from that. Estimated from specs, the diner take on Modal's RTX PRO 6000 in dense int8 about $0.80
against $0.94 here, the gain its 21 GB load against 98 (unconfirmed: our int8 on the B200 started
no faster, 2:16 against 2:19), on the L40S about $1.15; its speed past that is sparse attention
and skipped steps, a quality trade. Not pursued: at bf16 the B200 is the floor, and the savings
are in the workflow (upscale only the takes kept, batch takes to load once).
tela read again 2026-12-10: still no bf16 H3 DiT (its INT8 the oracle its quants are measured
against, attention fp8 by default), still RTX 30 to 50, RTX PRO 6000 (sm_120) and DGX Spark only,
BUSL-1.1 (free under $1M of revenue; a hosted inference offer needs a license). New: native
SeedVR2 (3B, 7B; INT8, the 7B in bf16 too) and RelayVSR upscalers, 1-step restorers rather than
H3's redraw at 2x. At dense int8 its base take should be near ours (our int8 transformers 30.9 dB
from bf16, the same take by eye), for about 15% less; its larger speedups (NVFP4 24.7 dB from its
INT8, Spark sparse attention, reference token pruning, 4-bit or small text encoders) trade
quality. Not the 2x ($2.85 of the diner's $3.79): it has no H3 redraw at 2x, and SeedVR2
upscales below ours (tested before, by the user). On an RTX PRO 6000 ($3.39/h) the base take
would run about 12 min against 7 on the B200; the 2x, compute bound at 4x the tokens, about
3 to 4x slower than the B200's bf16 for half its price an hour: no saving there either.
Seedance 2.5 on fal (2026-12-10, the diner like for like): $0.0128 per
1,000 tokens at 720p with a reference video, about twice BytePlus's list rate: $7.78 for 14 s at
1470x630 with the 14 s previz, 8.3x our base take.
The diner's 2x by its log (2026-12-10): 19.5 of its 21.4 min the 8 steps' sampling (91%), the
load, encode and decode about 2 min (about $0.25): several 2x in one container save that much
each after the first; a slower Modal GPU saves nothing (the B200 the cheapest compute an hour,
the 2x needing 131 GB besides). Parallel containers (a batch spread over N B200s) cut the wait,
not the price; one take over several GPUs (sequence parallel) neither, and is engine work.
Untested, to decide before any overnight batch on owned cards (an RTX 4090, 24 GB, int8 about
4x its bf16): the int8 2x (comfy-minimax-h3-upscale) against the bf16 2x of the same latents at
full size (only its 512 to 1024 identity with ComfyUI was run, 2026-11-23); whether a 15 s 2x
(about 330k video tokens) fits in 24 GB with the weights streamed (a layer's activations about
20 to 30 GB unless the feed-forward runs in token chunks); the NVFP4 text encoder against bf16
(a smaller cold load, a risk to prompt adherence). Estimated from specs: an int8 15 s 2x about
1.5 to 2.5 h on a 4090, 4 to 6 a card a night; bf16 streamed about 6 to 10 h.

## The backend seam (runner side)

- **One package scan** — diffusers and transformers each run `importlib.metadata`'s
  `packages_distributions` as they import (~1.7 s on Windows); the top of core.py caches it, so
  one scan serves both (core.py:46-49).
- **Models imported on use** — diffusers' `models/transformers` and `models/autoencoders`
  packages import every model they hold (79 and 42 modules) where a run needs one or two;
  `_LazyModels` (core.py:52-82), a meta path finder, loads them with their `from .x import Name`
  lines read as a name map, each module imported on first use (5 of the 79 for
  comfy-qwen-image-edit-2511). It saves about 0.3 s today (cProfile: 0.17 s and 0.14 s, the 3.1 s
  once charged to the transformer models being peft; cold on the L40S, load() 10.4 s against
  10.0), and the cost no longer grows with each diffusers release.
- **peft and scipy stay eager** — the next largest imports on that path (Modal cProfile: peft
  2.6 s, 0.9 s of it transformers, scipy.stats 1.4 s), and neither defers cleanly. peft:
  diffusers' `loaders/lora_base` (every pipeline's LoRA mixin) and `hooks/layerwise_casting`
  `from`-import it at module level, a `from` import runs the module at once, its package
  `__init__` holds code besides imports (`__version__`, which `peft.config` reads), and
  `peft.helpers` pulls most of peft anyway; the stock engines need it for their LoRAs. scipy.stats
  (imported by 14 schedulers for their beta sigmas): under `importlib.util.LazyLoader` it ran
  during the imports all the same, since a second `import scipy.stats` reads the lazy module's
  `__spec__` (the import system's initializing check), which loads it, and `single_file_utils`
  (behind the Qwen VAE's `FromOriginalModelMixin`) imports several of them.
- **No background prefetch** — reading a comfy engine's files in a thread from launch, so the
  Volume works while torch and diffusers import (Modal L40S, cold, 2026-12-07), made the run
  slower: 70.4 s launch to image against 61.6 s without it. The reads came back faster (the first
  step 15.9 s against 29.6, encode 6.8 s against 10.7), but launch to the first log line went from
  7.1 s to 31.0 s, about the time the 44 GB take at 1.4 GB/s: the imports seemingly read the
  image's files over the link the Volume saturates. Past the imports, the model's own reads
  already run at the Volume's rate, so there is no idle window left to fill.
- **Discovery precedes `import torch`** — module-level code at the top of core.py
  (core.py:84-118): every `backend/<mode>/__init__.py` under cwd is a candidate; the dir name IS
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
   `_default_load`. Slicing `slice` enables attention slicing + VAE slicing/tiling
   (core.py:492-496). The safety checker is stubbed out (core.py:489-490).
3. **Seed** (core.py:573-578): `-1` → nondeterministic; else `torch.Generator(device="cpu")` —
   a CPU generator regardless of renderer, for device-independent determinism.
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
6. **Interruption**: `callback_on_step_end` checks `should_stop()` each step and sets
   `pipeline._interrupt` (core.py:643-654); a partial result is discarded and reported as
   `CANCELLED:` or `SUPERSEDED:` (core.py:754-763).
7. **Backend hooks**: `prepare(pipe)` before the call (per-generation load boundary),
   `reclaim(pipe)` in an outer `finally`, after the save and `Saved:` (so the client does not wait
   on it, ~0.2 s) yet on every path (reclaim errors logged, not raised). The same `finally` then
   collects garbage as ComfyUI does after a prompt (`_collect`: gc + `empty_cache`, at most every
   10 s); the edit used to collect before sampling, which delayed its result ~0.8 s on an L4 (the
   emptied cache also made the first step reallocate). The call itself runs under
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
   the result saved as it came. 0.1 to 0.4 s on the CPU. OpenCV 5's `phaseCorrelate` windows its
   inputs in place, so the overlapping tiles go as copies (`doc/image-align-plan.md`).
   **Color** (`color[=<levels>]`, `runner/color.py`, PIL and numpy) runs after it: one curve per
   channel, the median of the first input's levels in 16 bins of the result's, fitted pixel
   against pixel on 256 px copies, on the pixels the edit left alone (first those within 48
   levels of their reference, then 3 times those the curve explains), so an edit's own colors
   neither steer it nor get undone. Applied with `Image.point`, the alpha untouched, about 0.1 s
   at 16 MP. A mean move over 16 levels (or the given limit) was asked for ("make it night", 20
   at least on the bench, a drift 11.7 at most) and under 1 level is nothing: both are left as
   is. Another picture, a new shot rather than an edit, is skipped first: a tone curve keeps the
   order of the levels, so under a rank correlation of 0.7 between the two lightnesses
   (`MIN_SAME`; a drift or a night 0.94 to 0.97, a new shot of barnett's dark attic 0.15 to 0.41,
   which otherwise fitted on its many pixels near their reference) the line says `skipped,
   another picture`. One `color:` line gives the mean move of each channel. Each step
   (`engine/adjust.step`) has its own `try`: a failure logs, says `<step>: failed, left as is`,
   and the next step still runs (`doc/image-adjust-plan.md`).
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
   one (`_decode`'s `own`), as the experimental H3's `--from-video` does (msvc/experimental/h3,
   about $0.55 for 5 s measured): decoded, it came back 8 ms late and ~10 dB off.
   `_video_inputs` opens the images and hands the pipeline `image=[first, last]`,
   `references=[image or audio path]`, `guide=(path, seconds)` and `take=(video, audio)`
   (`video.load_latents`, LoadLatent's read); an engine whose references run on another
   transformer folds their presence into `extra_key`.
   A video takes the options its engine declares (`OPTIONS`, each name and its values; the
   comfy-minimax-h3 engines' `attention=cudnn`, `scheduler=simple|beta` and `latent=save`, their
   upscale engines' `denoise=0-1` too, minimax-h3 none), checked before anything loads with the references (a third frame or a guide
   without its seconds refused) and the engine's own limits (`check(params)`, minimax-h3's:
   references alone, no guide), then passed to the pipeline by name. `scheduler` replaces the
   engine's for the generation (simple, or beta for comfy-minimax-h3-quality's references).
   `attention`: the pipes run it inside the transformer's `attention(kind)` (`adapter.BaseModel`),
   cuDNN SDPA ahead of flash and ComfyUI's priority restored after (the experiment's
   cudnn_attention.py node). On a B200 at 1376x576, 2.3 s a step against 4.6, 45.2 dB from the
   experiment's B200 take against 37.3.
9. A video mode passes the pipeline its `duration` (seconds; the engine snaps it to its frame grid)
   and gets back its frames, soundtrack and frame rate (`.videos`, `.audio`, `.fps`), and with
   `latent=save` its latents (`.latents`), which `_save_video` writes first beside the output:
   `<stem>.video.latent` and `.audio.latent`, as ComfyUI's SaveLatent writes what
   LTXVSeparateAVLatent splits off, their metadata the request's settings (`LATENT_SETTINGS`, the
   seed and steps resolved) as JSON under `settings`, each announced by a `Latent: <path>` line. It
   writes the video with `runner/video.py`, ComfyUI's CreateVideo and SaveVideo
   (`VideoFromComponents.save_to`): an mp4, H.264 yuv420p tagged sRGB on BT.709, at the engine's
   `CRF`, the sound in AAC at its rate, no metadata. Byte-identical with ComfyUI's for the same
   frames and sound (PyAV 19.0.1, pinned in build.sh and test/comfyui.sh). Then `Saved:`, as below;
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
into the body (cli.py:82-89, server.py:244-253).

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
`--record` would keep.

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
turbo-offloader's `implementation.md` (Benchmarks, the L40S machine), with what to read them with.

### Testing a new engine at the lowest cost

A port of a published model (as Open-H3-Regenerate-2K IC, after the engine table) is verified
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
  cheapest that holds them: about $2.46/h ($1.95 the GPU, $0.51 the memory at $0.008/GiB/h, the
  billed rates). A 1024² FLUX.3 image in a fresh container is about $0.03-0.05: the edit check
  (turbo's image and ComfyUI's, one container) billed $0.046, 66 s of GPU for 2 x 3.5 s of
  sampling. The upload and scheduling before the container runs are not billed.
- **MiniMax-H3-Image** (`comfy-minimax-h3-image`): `--gpu` too. A 16 MP edit in a fresh
  container billed $0.074 there (2026-11-26: 105 s of GPU, the memory at its 64 GiB, 82.6 s
  launch to image, `SAME`); nothing streams off the Volume every step. `--big` (224 GiB, about
  $3.74/h) only samples 16% faster (25.9 s against 30.3 s), about $0.10 the edit (estimated): it
  stays for timings against the L40S references, recorded there. Not `--b200`: about $7.08/h, and
  a single image is mostly the load of its 49 GB, which the Volume bounds, not the GPU (estimated
  $0.17-0.23, never timed). Each reference lengthens the transformer's sequence (the conditioning
  sizes it to a 1024 to 2048 short edge, a small crop enlarged too), so the price follows their
  count. Billed 2026-12-05 at 2816x5632, two LoRAs, a fresh container each: one
  reference $0.067 (30 s of sampling), three or four $0.077-0.096 (47-56 s), five or six
  $0.11-0.14 (75-93 s), ten $0.18 (158 s). The rest, about 65 s, is the container start, the
  load, the encode, the decode and the exit. With `reference=match` a reference under 4 MP is no
  longer enlarged: six small ones sampled in 48 s against 84, about $0.025 less. Timed 2026-12-06
  with no reference (text to image, same size and LoRAs, 64 s in the container, about $0.045):
  the boot 2 s (8 on a worker without the image), the server 3, the model ready 10.5, the prompt
  encoded 18.7, the first step 10.4 and each next one 2.5, the decode and save 6. Most of it is
  the weights coming off the Volume (the load, the 32B text encoder, the first step), not the
  15 s of sampling: a memory snapshot, which restores as many bytes, would save little. Those
  50 s or so cost the same on any card, so the L40S stays the best value (Modal's list of
  2026-12-06, the 64 GiB added): at six references, a faster card must sample at least 1.5 to
  1.8 times as fast on an A100 80 GB ($3.20/h), 3.8 on an RTX PRO 6000 ($3.90/h), 4 or more on
  an H100 ($4.80/h) to cost no more.
- **`--b200`**: MiniMax H3 video only, which wants the model resident.
- **RunPod instead** (its prices of 2026-12-03, not tried): serverless bills a worker per second
  from start to stop, nothing idle, the L40S $1.89/h (about 23% under `--gpu`) but the B200
  $12.19/h (1.7 times `--b200`). Its pods (start, render, stop) are $1.09/h for an L40S with
  94 GB of RAM ($0.79 on Community Cloud, third-party hosts) and $8.99/h for a B200 ($5.98),
  their stopped disk billed $0.20/GB a month and their GPU not promised on a restart.
  Marginal for images (about 23% on serverless) and dearer for video: the containers stay on
  Modal. Keeping one warm between hop-in images bills its idle too (about $0.41 for 10 minutes
  against a $0.045 cold start).

Several images go in one container: each `text-to-image.sh` / `image-to-image.sh` call is a new
process that loads the model again. Start `bash turboCLI/bash/turbo/server.sh start 8080 &` in
the exec, wait for `curl -s 127.0.0.1:8080/health`, pass `8080` as each call's last argument
(text-to-image's 12th, after `loras`; image-to-image's 14th, after `options`), then
`server.sh stop 8080`. Each further 16 MP H3 edit then costs about 30 s with one reference
(about $0.02 on `--gpu`), 91 s with six, 54 with `reference=match`. These prices are measured
time times list price; `modal billing report --for today --show-resources` gives the billed
ones, by complete hours only. With `--json` each run (app) comes apart, and its memory cost over
its GPU cost tells the container: 0.26 `--gpu`, 0.92 `--big`, 0.13 `--b200`.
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
  RAM spill" (text-to-image.sh:303-305); LoRA weights parse after the LAST `@` because Windows
  paths contain `:` but never `@` (core.py:127-153); `core.longpaths=true` for clones; the
  installer drops the pipe before touching the HF cache to avoid a permission error
  (install.py:588-589).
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

- The wrappers' server mode never touches python: `curl -sS -N` with one `--data-urlencode` per
  field, tee the streamed body, grep `^Saved: ` for success (text-to-image.sh:247-287).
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
  `doc/moss-image-plan.md` (the stock and comfy MOSS-Image pair, ComfyUI's sampler and
  templates),
  `doc/minimax-h3-image-plan.md` (the stock and comfy MiniMax-H3-Image pair, the PDD grid, the
  diffusers bump, the 224 GiB Modal container),
  `doc/IMPLEMENTATION_PLAN.md` (this document's plan). Script usage blocks live
  in `bash/README.md`, `bash/turbo/README.md`, `bash/python/README.md`.
- The offload backend's internals — vendored ComfyUI subsystem, native vs VBAR paths, CPU
  stream mode, benchmarks — are documented in `turbo-offloader`'s `implementation.md`.
