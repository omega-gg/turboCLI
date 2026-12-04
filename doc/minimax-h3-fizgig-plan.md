# comfy-minimax-h3-fizgig: MiniMax H3 stills, as ComfyUI-Fizgig-H3-Still renders them

## Context

[ComfyUI-Fizgig-H3-Still](https://github.com/shootthesound/ComfyUI-Fizgig-H3-Still) (MIT,
`10d5171`) makes the MiniMax H3 video model render true single-frame stills. Its author finds
them crisper than a clip's first frame, best from 3 MP up, and sometimes more photographic and
cinematic than MiniMax-H3-Image. The user wants that in turboCLI as text-to-image and
image-to-image (picture references) engines, on par with ComfyUI or faster, with suite cases,
and a comparison with comfy-minimax-h3-image.

The pack is two small nodes on ComfyUI's own H3, and ComfyUI already carries most of it:

- **FizgigH3StillLatent**: an empty latent of one video frame `[1, 24, 1, H/16, W/16]` and two
  audio frames `[1, 32, 2, 2]` (round(1/24 × 40)), packed as ComfyUI's H3 latent. ComfyUI's own
  H3 latents start at 5 frames.
- **FizgigH3StillDecode**: the latent repeated into a 5-latent group, decoded, pixel frame 3
  kept. ComfyUI v0.46.4's own `MiniMaxH3VideoVAE.decode` (vendored,
  `comfy/ldm/minimax/vae.py:1000-1012`) already does exactly this for a one-frame latent:
  `tokens_chunk_size` = ceil(17/4) = 5 copies, `frame_pre_padding` = (-17) % 4 = 3 kept. So
  turbo's VAEDecode is the Still Decode, and the offloader needs no change.

The workflows (`example_workflows/`):

- **Text to image** (`h3_still_text_to_image.json`): the fl2va pruned int8 ConvRot DiT, the
  NVFP4 text encoder and the int8 video VAE (comfy-minimax-h3's files). larryvrh's Turbo LoRA
  `minimax_h3_turbo_v4_step600_ema` at 0.38. MiniMaxH3ImageToVideo for the conditioning only
  (its latent unused), the Still Latent, BasicGuider, er_sde + simple at 20 steps,
  SamplerCustomAdvanced, then the Still Decode.
- **8 MP** (`...-8MP-NoTurboVersion.json`): the same graph with the LoRA at 0 and 50 steps.
- **Edit** (`Edit_Workflow_example.json`): the same as text to image, but the conditioning is
  MiniMaxH3ReferenceToVideo on the fl2va transformer (not ref2va). The photo is `<Picture 1>`,
  scaled up by AILab_ImageResize to the output's size, with `ref_image_size` "match" and
  `length` 124 (unused by an image reference).

The user's decisions:
- `comfy-minimax-h3-fizgig` runs the 50-step workflow without the LoRA, on the int8 files the
  8 MP workflow names. Our 2026-12-04 trial found int8 the same take as bf16, and int8 keeps the
  engine resident on the L40S.
- `comfy-minimax-h3-fizgig-turbo` runs the Turbo workflow: the LoRA at 0.38, 20 steps. This is
  the pattern of the `-lightning` engines.

## Design

The still is comfy-minimax-h3's pipeline with one latent frame. Most of the work is reuse: the
reference path (`MiniMaxH3.reference_to_video`), the sampler (`comfy_sampler` er_sde, already
bit-identical for comfy-moss-image), the LoRA path (`lora_files`, `minimax_h3_image.lora_keys`
maps the LoRA's bare PEFT keys `blocks.N.attn.qkv_proj.lora_A`). The LoRA's
`adaln_proj.linear` patches were trained on the full-width AdaLN the pruned file lacks: they
find the module but not its shape. As run, ComfyUI's lora.py logs an error for each and skips
it, and the vendored copy does the same (~5 s at the first step, both sides).

### turboCLI

1. **`runner/engine/comfy_minimax_h3.py`**, a few lines:
   - **A still:** `_generate` takes `duration=None` as a still: `frame_count` 1, `latent_t` 1
     (FizgigH3StillLatent), `audio_t` = round(1/24 × 40) = 2 as now, and `own = (None, None)`
     so `_decode` skips the audio VAE.
   - **No audio VAE:** the pipe's `audio_vae=None` default; `load` builds it only when the
     record has one.
   - **`load` parameters:** `sampler="res_multistep"` (passed to `comfy_sampler`) and
     `pipeline=None` (the pipe class, `_pipeline_class()` when None).
2. **`runner/engine/comfy_minimax_h3_fizgig.py`** (new, BASE = comfy-minimax-h3):
   - **Declarations:** `MODES` text-to-image and image-to-image. `COMFY` is the base's
     `transformer`, `text_encoder` and `vae`. `INFERENCE = 50`.
   - **The pipe:** `_pipeline_class()` subclasses the base pipe. Its `__call__` stretches each
     input image to the output's size (`base._scale`, lanczos, standing in for the edit
     workflow's AILab_ImageResize) and passes the images as `references`, `duration=None`. It
     returns `SimpleNamespace(images=[Image.fromarray(frame)])` from the decoded frame.
   - **`load`:** `base.load(ctx, params, sampler="er_sde", pipeline=_pipeline_class())`.
   - **The header** cites the pack and its workflows, and the licenses: MiniMax H3 Community,
     the pack's MIT.
3. **`runner/engine/comfy_minimax_h3_fizgig_turbo.py`** (new, BASE = the above):
   - **Declarations:** `INFERENCE = 20`. `COMFY` is the base's, plus a `lora` component:
     larryvrh/MiniMax-H3-Turbo-Lora @ `43a74557ac3f6539db8e0f2a959d03feb7a81480`,
     `loras/minimax_h3_turbo_v4_step600_ema.safetensors`, 780 MB, Apache-2.0.
     `LORA_STRENGTH = 0.38`.
   - **`load`:** prepends `(files["lora"], LORA_STRENGTH)` to `ctx.loras`, as
     comfy-krea2-turbo-edit-identity does, then calls the base's `load`.
4. **`test/comfy.py`**:
   - **`h3_still`**, the pack's graph: UNETLoader; LoraLoaderModelOnly at `LORA_STRENGTH`
     when the engine has a LoRA (the -turbo); CLIPLoader minimax; VAELoader.
   - **Conditioning:** MiniMaxH3ImageToVideo (length 5). For an edit, LoadImage → ImageScale
     (lanczos, to width × height, crop disabled) → MiniMaxH3ReferenceToVideo (length 124,
     match, `ref_images.ref_image_0`).
   - **Sampling and decode:** RandomNoise, KSamplerSelect er_sde, BasicScheduler (simple, the
     engine's INFERENCE), BasicGuider, FizgigH3StillLatent, SamplerCustomAdvanced, and
     FizgigH3StillDecode at node "12".
   - **`GRAPHS`:** the four (engine, mode) pairs.
5. **`test/comfyui.sh`**: pins `fizgig="10d5171f6e45b0757a03df977f53a660e060c33d"` and clones
   the pack into `custom_nodes/`, as the other two packs. The Modal image rebuilds itself.
6. **Docs, short, in the existing style:**
   - **`implementation.md`:** two engine rows after comfy-minimax-h3-quality-upscale (the
     still, the decode being ComfyUI's own, the edit's stretch, the skipped adaln keys, then
     the measured parity and timings).
   - **`engine.md`:** both engines in the text-to-image and image-to-image tables.
   - **`MANUAL.md`:** the references sentence (H3 stills stretch each reference to the
     output's size, so give it the output's shape) and the 3 MP advice.
   - **The engine lists:** `bash/turbo/README.md` and the help of `install.sh`,
     `text-to-image.sh` and `image-to-image.sh`.
   - **`test/README.md`:** the packs `comfyui.sh` installs.
   - **The plan copy:** this plan as `doc/minimax-h3-fizgig-plan.md`.

### turbo-offloader

No change: the one-frame H3 latent, the still decode, er_sde and the LoRA keys are all there.
If a run shows otherwise, the fix goes there with its implementation.md line.

## Verification

Cheapest first, one targeted run each (Modal costs), on Modal's L40S as the user asked:

1. **Local, free:** pyflakes on the edited `.py` files, then `python test/comfy.py cases` and
   `files comfy-minimax-h3-fizgig[-turbo]` (the declarations, the inheritance).
2. **Install:** `test/modal.sh install comfy-minimax-h3-fizgig comfy-minimax-h3-fizgig-turbo`
   (CPU; only the LoRA is new on the Volume).
3. **Parity, Turbo engine:** `test/modal.sh run --comfy /opt/ComfyUI comfy-minimax-h3-fizgig-turbo`
   (L40S, 1024, text-to-image and image-to-image on both sides). It goes first: 20 steps cost
   less than 50, and it covers the LoRA too. turbo's images should be identical to ComfyUI's
   with the Fizgig nodes, sampling on par or faster. A difference is investigated before
   anything else runs (first suspects: the LoRA on the int8 weights, the edit's scale).
4. **Parity, 50-step engine:** only if 3 passes, the same for `comfy-minimax-h3-fizgig`.
5. **The comparison, a high-res edit (the user's ask):** `test/modal.sh exec --gpu`. One photo
   is edited at a high resolution, its own shape at about 3 to 4 MP, with one prompt and seed,
   on comfy-minimax-h3-fizgig, -fizgig-turbo and comfy-minimax-h3-image. Which looks more real?
   The results are copied to Desktop/image with explicit names (`edit-fizgig-<size>.png`, ...),
   and the finding goes in implementation.md.

Nothing is committed or pushed until asked. Recording the L40S reference file is left for once
the images match.
