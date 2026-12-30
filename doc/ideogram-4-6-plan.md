# Plan: ideogram-4-6 and comfy-ideogram-4-6, Ideogram 4.6 in turboCLI

## Context

Ideogram released Ideogram 4.6 dev on 2026-12-09: open weights (9.3B, gated), text to image and
editing from one or more references, 12 steps, no CFG. ComfyUI v0.50.0, which we just re-synced
to, runs it natively, and diffusers has it since v0.44.0 (2026-12-29). We add it as a pair, like
FLUX.3:

- **`ideogram-4-6`**: Ideogram's diffusers repo, bf16, on diffusers' own models.
- **`comfy-ideogram-4-6`**: ComfyUI's int8 files as its two templates run them, on ComfyUI's own
  models through turbo-offloader.

Decided with the user:
- **No magic prompt** (the LoRA rewriting a prompt into a JSON caption): prompts go as written, as
  for FLUX.3 and MOSS-Image. A JSON caption still works as the prompt; the manual shows one.
- **Tested on the L40S**, `comfy-ideogram-4-6` against ComfyUI on the same files.
- **This plan is copied to `turboCLI/doc/ideogram-4-6-plan.md`**, the first file written.

## Shared pins (`turboCLI/bash/turbo/build.sh`)

`Ideogram46Pipeline` needs both, and every engine shares them:

| pin | from | to |
|---|---|---|
| diffusers | `423ab905…` (v0.43.0) | `20acd92832a021a50b45a06a7f108dec5a09be24` (v0.44.0) |
| transformers | 5.12.1 | 5.18.0, the pipeline's minimum; every other pin still fits |

This is the one risk for the existing engines: v0.44.0 changes files that FLUX.2, FLUX.3,
Qwen-Image 2.1, Z-Image and MiniMax-H3-Image load. The parts of the modular pipelines our engines
hook into are still there (`prompt_upsampler`, `text_encoder`, `denoise`). Step 4 below checks them.

## turbo-offloader

1. **Vendored verbatim** from v0.50.0: `comfy/ldm/ideogram4/model.py`,
   `comfy/text_encoders/ideogram4.py`, `comfy/latent_formats.py` and the `comfy/nested_tensor.py`
   it imports.
2. **`offloader/ideogram4.py`**, on `adapter.BaseModel` and `adapter.CLIP`, after `flux3.py`:
   - `detect(sd)`: model_detection.py's Ideogram 4 branch, with supported_models.py's settings.
   - `Ideogram4.forward`: takes the packed sequence diffusers' pipeline hands its transformer.
     It reads each grid off the position ids once per run (`adapter.id_grids`), rebuilds the image
     and reference latents, calls ComfyUI's model and returns its output packed again. ComfyUI's
     model drops the prompt's last 3 tokens itself when there are references.
   - `dtype` answers float32, so the pipeline does not round the timestep to bf16; the forward
     casts to the compute dtype as `_apply_model` does.
   - `latent_format`: ComfyUI's `Ideogram46`, which the engine reads for the VAE's statistics.
   - `TextEncoder`: sd.py's IDEOGRAM4 branch for Qwen3-VL-8B (`te_qwen3vl`).
3. `"ideogram4"` in `_COMFY_MODELS`; citations in `resync.md`; `implementation.md`, `README.md`,
   `dummy.md` and `turbo-offloader.pro`.

## turboCLI

### `runner/engine/ideogram_4_6.py` (after `flux3_6b.py`)

- `TYPE "ideogram-4-6"`, both image modes, `CFG ("guidance_scale", 1.0)`, 12 steps, `GATED`.
- `MODEL`: `ideogram-ai/Ideogram-4.6-dev` at `3293483f…`, with `allow_patterns` skipping the
  2.9 GB magic prompt LoRA and the assets (~35 GB).
- `_pipeline_class()`: `Ideogram46Pipeline` with a `__call__` that maps core's `image` to
  `reference_images`. When the size asked is the first reference's, it passes no size: the
  pipeline then sizes the edit itself, so it lines up with its source.
- Snapback stays on (the pipeline's default and the edit template's): the pixels an edit did not
  change come back from the source. It uses OpenCV, already installed.
- `load()`: through `ctx.backend.load_pipe`, or the native offload modes, as `flux3_6b.load`.

### `runner/engine/comfy_ideogram_4_6.py` (after `comfy_flux3_6b.py`)

- `COMFY` components:
  - transformer: `ideogram_4.6_int8_convrot.safetensors` (9.6 GB), `Ideogram-4.6-dev-Comfy` at
    `d93b2476…`;
  - text encoder: `qwen3vl_8b_int8_convrot.safetensors` (9.4 GB), the same file as
    comfy-qwen-image-2-1's, so declared from the same ungated repo and shared on disk;
  - VAE: `flux2-vae.safetensors`, shared with comfy-flux2-4b.
- `SCAFFOLD`: the diffusers repo's `model_index.json`, scheduler and transformer / VAE configs.
- `_pipeline_class()`: the stock one with three changes:
  - `__init__` sets the FLUX.2 VAE's batch norm statistics to Ideogram's (from `latent_format`,
    in the channel order the pipeline reads);
  - `encode_prompt` encodes through ComfyUI's text encoder and packs with the pipeline's own
    `_encode_reference_images` and `_prepare_ids`;
  - `prepare_latents` draws ComfyUI's noise for the seed (channels first), then packs it.
- `load()`: `_comfy.flux2_vae` + `ctx.backend.load_pipe_comfy`. Offloader only.

### Tests, lists and docs

- `test/comfy.py`: one `ideogram` graph for both templates without the magic prompt:
  CLIPTextEncode, BasicGuider, Ideogram4Scheduler (12, 1.25, 2.25, 0.25), euler,
  EmptyFlux2LatentImage; an edit adds ReferenceMultiLatent and Ideogram46Snapback.
- Engine lists: `install.sh`, `text-to-image.sh`, `image-to-image.sh`, `bash/turbo/README.md`
  (with the license: non-commercial, or commercial under US$1M of yearly revenue).
- `engine.md`, `feature.md`, `README.md`, `implementation.md` (engine rows, pins), `turboCLI.pro`,
  and `MANUAL.md` (sizes, references, snapback, a JSON caption example).
- Measures go in each repo's `doc/observation.md`.

Not included: LoRAs trained with diffusers' names on the comfy engine (ComfyUI has no mapping for
this model either), and listing the engines in turbopixel.

## Verification

Quick and incremental, one targeted run per check.

1. **Local, free**
   - pyflakes, `py_compile`, the import smoke test, the vendored files equal to v0.50.0.
   - A tiny random transformer on the CPU: diffusers' model and our adapter around ComfyUI's, with
     the same weights, give the same output for text only, one reference and two references.
   - The statistics computed for the FLUX.2 VAE equal those in Ideogram's own VAE file (168 MB).
2. **`comfy-ideogram-4-6` on the L40S**, both modes, `--warmup --repeat 2 --comfy /opt/ComfyUI`:
   sampling and launch to image level with ComfyUI or faster, images at the level of the other
   comfy engines (about 40 dB or more; an edit can be lower). I look at the images too.
3. **`ideogram-4-6` on the L40S**, both modes: sound images, close in content to the comfy ones.
4. **Existing engines on the new pins, L40S**, text to image, one run each: flux2-4b, flux3-6b,
   z-image-turbo, minimax-h3-image and comfy-qwen-image-2-1-turbo. Each must load, give a sound
   image and not slow down. Images can differ from their old references, some of which predate the
   v0.50 re-sync; I report any that do rather than recording over them.
5. **Record** the two new engines' L40S references, then check that no Modal app is left running.
