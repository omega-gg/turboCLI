# turboCLI: step previews of an image in its output file

## Context

An image run shows only a percentage until `Saved:`. A spike on `comfy-qwen-image-2-1-turbo`
(RTX A1000, 1376x576, 8 steps) showed that the framing, pose and light are readable at step 2,
8 s into a 32 s run, so a bad image can be stopped early. Each preview took about 5 ms, the runs
took the same time with and without (31.8 / 32.2 s against 31.1 / 32.6 s) and the final image was
identical to the pixel.

Goal: every diffusion image engine writes its preview to the **output file** while it samples,
replaced by the next one, then by the final image.

Decided with the user:
- on by default, `preview=none` turns it off;
- small, as computed (1/8 or 1/16 of the output): the application scales it;
- it must not slow a run down.

Out of scope: turbopixel, the video modes, the compute engines, SeedVR2 (one step), and the tiny
decoders (sharper, a file to download per model family).

## Design

**One hook for every engine.** Each image engine calls `scheduler.step(v, t, latents)` once per
step, diffusers' pipelines and our own loops alike. Hooking `p.scheduler.step` for one generation,
as `progress_bar` already is, gives the model's estimate of the finished image,
`clean = latents - sigma * v`, with no change to any loop.

**The licence line stays where it is.** ComfyUI's color tables (GPL) are already in
turbo-offloader (`comfy/latent_formats.py`). turboCLI calls them through one new backend
function. The engine names its format, so the backend keeps no list of models.

### 1. turbo-offloader: `preview(latent_format, clean, width, height)`

In `offloader/__init__.py`, about 25 lines, returning a small RGB PIL image. It is ComfyUI's
`Latent2RGBPreviewer` (`latent_preview.py`) on any layout a pipeline samples in:
- a 4D or 5D latent gives its own grid; packed tokens (3D, or H3's 2D rows) have none, so the grid
  is the divisor pair of the token count nearest to the output's shape. That also holds for the
  pipelines that round to 32 pixels (Qwen-Image 2.1, Ideogram);
- `channels / len(latent_rgb_factors)` gives the patch: 1, or 4 for 2x2 patches, unfolded in
  (channel, row, column) order. `Ideogram46` alone is (row, column, channel);
- then the color factors and bias, to 8 bits.

It imports only `comfy.latent_formats`, so it also serves runs without the offloader.

### 2. turboCLI: `runner/preview.py` (new, about 50 lines) and `core.generate`

- Hooks `p.scheduler.step`. At most **one preview per second**, the first a second in: that
  bounds the cost on a fast GPU, where a step takes a fraction of a second. A skipped step does no
  work and no GPU wait.
- Writes the image to `params["output"]`, and the line of that step ends with `, preview`.
- A preview never costs the render: any failure is logged and ends the previews of that run.
- `core.generate` installs it when `mode` is an image mode, the engine declares `LATENT`, a ready
  backend has `preview` (an older one simply gives none) and the options do not say
  `preview=none`. `preview` is taken out of the options before an engine's own are checked.
- **Cancelled, superseded or failed**: the existing outer `finally` puts back the file that was
  there before the run, or deletes the preview. A preview is never left as if it were a result.
- An output that is also one of the inputs gets no preview: the source is not touched before the
  final save, as today.

### 3. turboCLI: the engines, one line each

`LATENT = "<ComfyUI's format>"`, added to `_INHERITED` (`engine/_inherit.py`) so variants get it:

| Engines (stock and `comfy-`) | `LATENT` |
| --- | --- |
| flux2-4b, flux3-6b, moss-image | `Flux2` |
| ideogram-4-6 | `Ideogram46` |
| z-image-turbo | `Flux` |
| krea2-turbo, qwen-image-edit-2511 | `Wan21` |
| qwen-image-2-1 | `QwenImage21` |
| minimax-h3-image | `MiniMaxH3Video` |

Two engines need a second small thing:
- `flux3_6b.py`: its scheduler sits in the inner modular pipeline, so `Flux3Pipe` gets a
  `scheduler` property returning it (`comfy-flux3-6b` inherits it);
- `minimax_h3_image.py` (stock): its scheduler's velocity points the other way
  (`x0 = x + sigma * v`), declared as `DATAWARD = True`.

### 4. The option in the scripts

- `image-to-image.sh`: nothing but its usage text, `options` already goes through.
- `text-to-image.sh` has no options: `[options]` goes in before `[server]`, which stays last
  as in the other scripts: a caller that passes a server moves it from the 12th argument to the
  13th.

## Files

- turbo-offloader: `offloader/__init__.py`, `implementation.md` (the seam table), `resync.md`
  (`latent_preview.py` as mirrored code), `dummy.md` (its count of seam functions).
- turboCLI: `runner/preview.py`, `runner/core.py`, `runner/engine/_inherit.py`, the 16 base
  engines, `bash/turbo/text-to-image.sh`, `bash/turbo/image-to-image.sh`, `turboCLI.pro`.
- turboCLI docs: `implementation.md` (engine symbols, the generation, the wire contract),
  `MANUAL.md` (the lines printed, the option), `bash/turbo/README.md` (usage, word for word),
  `doc/observation.md` (the measures).

## Steps

1. Copy this plan to `turboCLI/doc/image-preview-plan.md`.
2. turbo-offloader's `preview`, checked by A below.
3. `runner/preview.py`, `core.py` and the engine lines, checked by B and C.
4. The scripts and the docs.
5. Report. No commit, no push, no pin bump: each waits for the user.

## Verification

The local install is well behind both repos (diffusers 0.43 against the pinned 0.44), so tests run
on a **separate install** outside the repos, chosen with `SKY_PATH_TURBOCLI`, with both working
trees and the installed models. The user's install is not touched.

- **A. Layouts, on the CPU, every family.** A random latent packed the way each pipeline packs it,
  square, wide and tall: `preview` must equal ComfyUI's `Latent2RGBPreviewer` on the same latent
  unpacked. This covers the engines that are not installed here.
- **B. Real runs, local and free**, one per installed family: flux2-4b (with and without the
  offloader), comfy-flux2-4b, comfy-flux3-6b, comfy-krea2-turbo, comfy-qwen-image-2-1-turbo and
  comfy-qwen-image-edit-2511-lightning. For each: the previews look like the final image, and the
  final image is identical with `preview=none`.
- **C. Behaviour**, on one engine: cancelled with and without a file already there, an output that
  is also an input, `preview=none`, and text to image through a server, now the
  last argument.
- **D. Speed**: on and off alternated, the model warm, three times each, on
  comfy-qwen-image-2-1-turbo and on the installed engine with the shortest step. Pass: the
  difference is within the spread of the runs without previews.
- **E. Not covered locally**: z-image, ideogram, moss and minimax-h3-image are not installed
  here, so only A checks them. A real run of each, and the speed on a fast GPU, needs a paid Modal
  L40S session: asked for separately, with its cost, after the local results.
