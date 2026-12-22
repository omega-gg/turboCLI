# Engine DESCRIPTION and URL

## Context

A host such as turbopixel lists turboCLI's engines by ID only. It can't say what an engine is
about, or link to a page that tells more, without hardcoding that itself. Each engine now carries:
- `DESCRIPTION`: what the engine is about, one string of at most 2 lines (about 180 characters),
  written as two concatenated literals in the source; the host wraps it.
- `URL`: the most relevant page. It is the original model card for stock and `comfy-` engines
  alike, the LoRA's page when the LoRA is the engine's point, and the MANUAL's section for the
  engines with no model (mask, mask-apply, adjust).

A host reads both with `check-model INFO:<engine>`, installed or not, as it reads `SETTINGS:`.

Decisions (asked): `INFO:` exposure; one string, the host wraps; URL = what makes the engine
distinct; MANUAL sections for the no-model engines.

Neither field is inherited, as `ID` and `GATED` are not: a variant always differs in what it
is, and often in its page (comfy-flux2-9b is BASE comfy-flux2-4b, another model). So
`_inherit.py` is unchanged.

## Code

### Each engine, `runner/engine/<engine>.py` (40 files)
After `ID` / `BASE`:
```python
DESCRIPTION = ("FLUX.2 Klein 4B, Black Forest Labs' small, fast generator that also edits from "
               "reference images, on diffusers' weights.")
URL         = "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B"
```

### `runner/check.py`
- `parser.add_argument("--info", default=None)`.
- Before `--settings`:
```python
    # --info: what an engine is about and the page that tells more, installed or not, so a host
    # shows them before it installs one. Every engine declares both (not inherited).
    if args.info is not None:
        mod = engines.get(args.info)

        if mod is None:
            sys.exit(1)

        print("description: %s" % mod.DESCRIPTION)
        print("url: %s" % mod.URL)

        sys.exit(0)
```
- The header's usage list gains `--info <name>`.

### `bash/turbo/check-model.sh`
- `INFO:*) python -m runner.check --info "${engine#INFO:}";;`
- Usage: `[... | SETTINGS:<engine> | INFO:<engine>]` and a paragraph: "INFO: what an engine is
  about and its page, 'description: ...' and 'url: ...', installed or not".

### Docs
- `implementation.md`: two contract table rows after `GATED` (each engine declares them, not
  inherited; `check --info`), and `INFO:` beside `SETTINGS:` where check-model is described.
- `bash/turbo/README.md`: check-model's usage block, as the script prints it.
- `MANUAL.md`, "Choosing and installing an engine": one sentence on `check-model INFO:<engine>`.
- `engine.md` keeps its per-mode table as it is.
- `doc/engine-info-plan.md`: a copy of this plan, the first file written.

## Draft texts and URLs

HF = `https://huggingface.co/`, MANUAL = `https://github.com/omega-gg/turboCLI/blob/master/MANUAL.md`.

| Engine | DESCRIPTION | URL |
|---|---|---|
| `flux2-4b` | FLUX.2 Klein 4B, Black Forest Labs' small, fast generator that also edits from reference images, on diffusers' weights. | HF black-forest-labs/FLUX.2-klein-4B |
| `comfy-flux2-4b` | FLUX.2 Klein 4B from ComfyUI's files: a small, fast generator that also edits from reference images. | HF black-forest-labs/FLUX.2-klein-4B |
| `flux2-9b` | FLUX.2 Klein 9B, the larger Klein: more detail and better prompt following, generates and edits, on diffusers' weights. | HF black-forest-labs/FLUX.2-klein-9B |
| `comfy-flux2-9b` | FLUX.2 Klein 9B from ComfyUI's bf16 files: the larger Klein, generates and edits. | HF black-forest-labs/FLUX.2-klein-9B |
| `comfy-flux2-9b-distilled` | FLUX.2 Klein 9B as ComfyUI's distilled template runs it: fp8 with a small decoder, lighter and faster than bf16. | HF black-forest-labs/FLUX.2-klein-9b-fp8 |
| `flux3-6b` | FLUX.3 Image Klein 5.6B, a 16-step distilled generator that edits from up to 10 reference images, on diffusers' bf16 weights. | HF black-forest-labs/flux-3-image-klein |
| `comfy-flux3-6b` | FLUX.3 Image Klein 5.6B in int8, as ComfyUI's distilled templates run it: generates and edits from up to 10 references. | HF black-forest-labs/flux-3-image-klein |
| `z-image-turbo` | Z-Image-Turbo, Tongyi's fast 8-step distilled generator, photographic, on diffusers' weights. | HF Tongyi-MAI/Z-Image-Turbo |
| `comfy-z-image-turbo` | Z-Image-Turbo from ComfyUI's files: Tongyi's fast 8-step distilled generator. | HF Tongyi-MAI/Z-Image-Turbo |
| `comfy-krea2-turbo` | Krea 2 Turbo, a 12B distilled generator in fp8, 8 steps, as ComfyUI runs it. | HF krea/Krea-2-Turbo |
| `comfy-krea2-turbo-edit-identity` | Krea 2 Turbo restaging a person from a reference photo, with conradlocke's Identity Edit V2 LoRA (personal, non-commercial use). | HF conradlocke/krea2-identity-edit |
| `comfy-krea2-turbo-edit-general` | Krea 2 Turbo editing from a plain instruction (remove, recolor, relight, restyle...), with conradlocke's General Edit V2 LoRA (non-commercial). | HF conradlocke/krea2-identity-edit (same repo) |
| `comfy-qwen-image-2-1` | Qwen-Image 2.1, a 7B model in int8 that generates and edits from up to 10 references with the same weights, with RGBA output. | HF Qwen/Qwen-Image-2.1 |
| `comfy-qwen-image-2-1-turbo` | Qwen-Image-2.1-Turbo, the 8-step distillation of Qwen-Image 2.1, in int8: generates and edits, with RGBA output. | HF Qwen/Qwen-Image-2.1-Turbo |
| `moss-image` | MOSS-Image SFT, OpenMOSS's 5B generator, strong at text and layouts, on its published bf16 weights. | HF OpenMOSS-Team/MOSS-Image-SFT |
| `comfy-moss-image` | MOSS-Image SFT in int8, as ComfyUI's templates run it: generates, and edits from an instruction with Comfy-Org's edit LoRA. | HF OpenMOSS-Team/MOSS-Image-SFT |
| `minimax-h3-image` | MiniMax-H3-Image, a 33B distilled generator and editor made for 4 to 20 MP, on MiniMax's bf16 weights (MiniMax license). | HF MiniMaxAI/MiniMax-H3-Image |
| `comfy-minimax-h3-image` | MiniMax-H3-Image in int8, as ComfyUI's template runs it: generates and edits up to 20 MP, also a strong upscaler. | HF MiniMaxAI/MiniMax-H3-Image |
| `qwen-image-edit-2511` | Qwen-Image-Edit-2511, a 20B model made for editing from reference images, on diffusers' weights. | HF Qwen/Qwen-Image-Edit-2511 |
| `qwen-image-edit-2511-lightning` | Qwen-Image-Edit-2511 in 4 steps with lightx2v's Lightning LoRA, on diffusers' weights. | HF lightx2v/Qwen-Image-Edit-2511-Lightning |
| `qwen-image-edit-2511-lightning-angles` | Lightning plus fal's Multiple-Angles LoRA: the same scene from another camera angle, for prompts starting with `<sks>`. | HF fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA |
| `comfy-qwen-image-edit-2511` | Qwen-Image-Edit-2511 as ComfyUI's template runs it, on the fp8mixed transformer: editing from reference images. | HF Qwen/Qwen-Image-Edit-2511 |
| `comfy-qwen-image-edit-2511-lightning` | ComfyUI's Qwen-Image-Edit-2511 in 4 steps with lightx2v's Lightning LoRA, on the fp8mixed transformer. | HF lightx2v/Qwen-Image-Edit-2511-Lightning |
| `comfy-qwen-image-edit-2511-quality` | Qwen-Image-Edit-2511 on ComfyUI's bf16 transformer: the fp8mixed layout for a seed, with finer details. | HF Qwen/Qwen-Image-Edit-2511 |
| `comfy-qwen-image-edit-2511-quality-lightning` | Qwen-Image-Edit-2511 on ComfyUI's bf16 transformer, in 4 steps with lightx2v's Lightning LoRA. | HF lightx2v/Qwen-Image-Edit-2511-Lightning |
| `minimax-h3` | MiniMax H3, a 33B audio-video generator: 5 to 15 s at 24 fps from a prompt, frames or references, on MiniMax's weights. | HF MiniMaxAI/MiniMax-H3 |
| `comfy-minimax-h3` | MiniMax H3 as ComfyUI's templates run it: int8 transformer and video VAE, NVFP4 text encoder; text or references to video. | HF MiniMaxAI/MiniMax-H3 |
| `comfy-minimax-h3-quality` | MiniMax H3 from ComfyUI's highest precision files (bf16), its text encoder in bf16, saved at crf 12. | HF MiniMaxAI/MiniMax-H3 |
| `comfy-minimax-h3-upscale` | A comfy-minimax-h3 take rendered again at twice its size from its latents, with the community H3 latent upscaler. | HF LBH-123-AI/Minimax_h3_latent_Upscaler |
| `comfy-minimax-h3-quality-upscale` | A comfy-minimax-h3-quality take rendered again at twice its size from its latents, on its bf16 files. | HF LBH-123-AI/Minimax_h3_latent_Upscaler |
| `mask` | A mask of where an edit differs from its reference, as a soft pixel difference or grown boxes. No model, no GPU. | MANUAL#masks-and-mattes |
| `mask-apply` | Applies a mask: composites the edit onto its reference, cuts out an alpha, or trims. No model, no GPU. | MANUAL#masks-and-mattes |
| `adjust` | Fixes an image against its reference: undoes a zoom and shift, matches the colors, or grades toward another picture. | MANUAL#adjusting-an-existing-image |
| `mask-birefnet` | A subject matte (background removal) with BiRefNet. | HF ZhengPeng7/BiRefNet |
| `mask-lucida` | A subject matte with Lucida, a BiRefNet fine-tune for glass, camouflage, text and print. | HF egeorcun/lucida |
| `mask-inspyrenet` | A subject matte (background removal) with InSPyReNet, through transparent-background. | github.com/plemeri/transparent-background |
| `esrgan-upscale` | Real-ESRGAN x4plus: a sharp, fast upscaler that adds no detail the source lacks; no prompt. | github.com/xinntao/Real-ESRGAN |
| `comfy-esrgan-upscale` | Real-ESRGAN x4plus from ComfyUI's file: a sharp, fast upscaler; no prompt. | github.com/xinntao/Real-ESRGAN |
| `comfy-seedvr2-3b-upscale` | SeedVR2 3B in int8, a one-step diffusion restorer: it redraws the detail at the output size; no prompt. | HF ByteDance-Seed/SeedVR2-3B |
| `comfy-seedvr2-7b-upscale` | SeedVR2 7B in int8, the one-step restorer with more detail than the 3B; needs more memory; no prompt. | HF ByteDance-Seed/SeedVR2-7B |

## Order
1. Copy this plan to `doc/engine-info-plan.md`.
2. Check every URL answers (curl `-sI -L`, 200). If the company TLS inspection blocks it, run the
   same check on Modal. Fix any that moved (Qwen-Image-2.1-Turbo's repo, the SeedVR2 names).
3. Add the two fields to the 40 engines, then `check.py`, `check-model.sh` and the docs.

## Verification
- One script over `runner.install._discover()`: every engine has a `DESCRIPTION` of at most 180
  characters and a `URL` starting with `https://`; no source line the change adds is over 99.
- `python -m runner.check --info comfy-seedvr2-7b-upscale` prints the two lines, and an unknown
  ID exits 1. Run locally, no Modal, no GPU.
- `ast.parse` every edited Python file.
- Not in this change: turbopixel's copy of `check-model.sh` (Sky-pro/sky/turbopixel/bash/turbo,
  identical today) and showing the fields in its UI. I ask before touching Sky-pro.
- Commit turboCLI with no Claude attribution, report, end on "Push?".
