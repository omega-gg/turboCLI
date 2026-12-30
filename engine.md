# turboCLI engines

Every engine turboCLI can install, by task, to help you pick one. Install an engine with
`install.sh <engine> <renderer> ...` (see [bash/turbo/README.md](bash/turbo/README.md)).

- **Engine** links to its page: the model's card, the LoRA's when the LoRA is the point, or the
  manual for an engine with no model.
- **Size** counts every file the engine needs. Engines of the same model share files, so once one
  is installed the next one only adds what differs (`comfy-qwen-image-2-1-turbo` adds 7.3 GB to
  `comfy-qwen-image-2-1`).
- **Steps** is the default number of inference steps: fewer is faster.
- **Requirements**: *gated* needs a Hugging Face token from an account that accepted the model's
  license; *offloader* runs only with `offload=offloader`
  ([turbo-offloader](https://omega.gg/turbo-offloader)), because its quantized weights need
  ComfyUI's ops; *MiniMax license*: the
  [MiniMax-H3-Image Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE)
  excludes the EU, the UK, South Korea and the US, and asks for MiniMax's written authorization
  above $1M of annual revenue or for a hosted service; *MiniMax H3 license*: the
  [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
  excludes the same territories, asks for MiniMax's written authorization above $20M of yearly
  revenue, and for "MiniMax H3" on the interface of a commercial product; *Ideogram license*:
  the Ideogram 4.6 Non-Commercial License allows commercial use only under $1M of yearly revenue.
- `comfy-` engines use the model files of a ComfyUI install, the way ComfyUI runs them. Give
  `install.sh` your ComfyUI folder to reuse its files; without one they are downloaded.

## Text-to-image

| Engine | Description | Size | Steps | Requirements |
|---|---|---|---|---|
| [`flux2-4b`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | FLUX.2 Klein 4B, Black Forest Labs' small, fast generator that also edits from reference images, on diffusers' weights. | 15 GB | 4 | |
| [`comfy-flux2-4b`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | FLUX.2 Klein 4B from ComfyUI's files: a small, fast generator that also edits from reference images. | 16 GB | 4 | offloader |
| [`flux2-9b`](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) | FLUX.2 Klein 9B, the larger Klein: more detail and better prompt following, generates and edits, on diffusers' weights. | 35 GB | 4 | gated |
| [`comfy-flux2-9b`](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) | FLUX.2 Klein 9B from ComfyUI's bf16 files: the larger Klein, generates and edits. | 35 GB | 4 | gated, offloader |
| [`comfy-flux2-9b-distilled`](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8) | FLUX.2 Klein 9B as ComfyUI's distilled template runs it: fp8 with a small decoder, lighter and faster than bf16. | 18 GB | 4 | gated, offloader |
| [`flux3-6b`](https://huggingface.co/black-forest-labs/flux-3-image-klein) | FLUX.3 Image Klein 5.6B, a 16-step distilled generator that edits from up to 10 reference images, on diffusers' bf16 weights. | 20 GB | 16 | gated |
| [`comfy-flux3-6b`](https://huggingface.co/black-forest-labs/flux-3-image-klein) | FLUX.3 Image Klein 5.6B in int8, as ComfyUI's distilled templates run it: generates and edits from up to 10 references. | 11 GB | 16 | gated, offloader |
| [`ideogram-4-6`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | Ideogram 4.6 dev 9.3B, a 12-step generator strong at lettering and precise edits from one or more references, on diffusers' bf16 weights. | 35 GB | 12 | gated, Ideogram license |
| [`comfy-ideogram-4-6`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | Ideogram 4.6 dev 9.3B in int8, as ComfyUI's templates run it: strong lettering, and precise edits from one or more references. | 19 GB | 12 | gated, offloader, Ideogram license |
| [`z-image-turbo`](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Z-Image-Turbo, Tongyi's fast 8-step distilled generator, photographic, on diffusers' weights. | 20 GB | 8 | |
| [`comfy-z-image-turbo`](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Z-Image-Turbo from ComfyUI's files: Tongyi's fast 8-step distilled generator. | 21 GB | 8 | offloader |
| [`comfy-krea2-turbo`](https://huggingface.co/krea/Krea-2-Turbo) | Krea 2 Turbo, a 12B distilled generator in fp8, 8 steps, as ComfyUI runs it. | 19 GB | 8 | gated, offloader |
| [`comfy-qwen-image-2-1`](https://huggingface.co/Qwen/Qwen-Image-2.1) | Qwen-Image 2.1, a 7B model in int8 that generates and edits from up to 10 references with the same weights, with RGBA output. | 17 GB | 25 | offloader |
| [`comfy-qwen-image-2-1-turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | Qwen-Image-2.1-Turbo, the 8-step distillation of Qwen-Image 2.1, in int8: generates and edits, with RGBA output. | 17 GB | 8 | offloader |
| [`moss-image`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | MOSS-Image SFT, OpenMOSS's 5B generator, strong at text and layouts, on its published bf16 weights. | 27 GB | 50 | |
| [`comfy-moss-image`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | MOSS-Image SFT in int8, as ComfyUI's templates run it: generates, and edits from an instruction with Comfy-Org's edit LoRA. | 13 GB | 25 | offloader |
| [`minimax-h3-image`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | MiniMax-H3-Image, a 33B distilled generator and editor made for 4 to 20 MP, on MiniMax's bf16 weights (MiniMax license). | 135 GB | 6 | MiniMax license |
| [`comfy-minimax-h3-image`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | MiniMax-H3-Image in int8, as ComfyUI's template runs it: generates and edits up to 20 MP, also a strong upscaler. | 49 GB | 6 | offloader, MiniMax license |

## Image editing

Image-to-image: the prompt describes the change, applied to one or more reference images.

| Engine | Description | Size | Steps | Requirements |
|---|---|---|---|---|
| [`flux2-4b`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | FLUX.2 Klein 4B, Black Forest Labs' small, fast generator that also edits from reference images, on diffusers' weights. | 15 GB | 4 | |
| [`comfy-flux2-4b`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | FLUX.2 Klein 4B from ComfyUI's files: a small, fast generator that also edits from reference images. | 16 GB | 4 | offloader |
| [`flux2-9b`](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) | FLUX.2 Klein 9B, the larger Klein: more detail and better prompt following, generates and edits, on diffusers' weights. | 35 GB | 4 | gated |
| [`comfy-flux2-9b`](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) | FLUX.2 Klein 9B from ComfyUI's bf16 files: the larger Klein, generates and edits. | 35 GB | 4 | gated, offloader |
| [`comfy-flux2-9b-distilled`](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8) | FLUX.2 Klein 9B as ComfyUI's distilled template runs it: fp8 with a small decoder, lighter and faster than bf16. | 18 GB | 4 | gated, offloader |
| [`flux3-6b`](https://huggingface.co/black-forest-labs/flux-3-image-klein) | FLUX.3 Image Klein 5.6B, a 16-step distilled generator that edits from up to 10 reference images, on diffusers' bf16 weights. | 20 GB | 16 | gated |
| [`comfy-flux3-6b`](https://huggingface.co/black-forest-labs/flux-3-image-klein) | FLUX.3 Image Klein 5.6B in int8, as ComfyUI's distilled templates run it: generates and edits from up to 10 references. | 11 GB | 16 | gated, offloader |
| [`ideogram-4-6`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | Ideogram 4.6 dev 9.3B, a 12-step generator strong at lettering and precise edits from one or more references, on diffusers' bf16 weights. | 35 GB | 12 | gated, Ideogram license |
| [`comfy-ideogram-4-6`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | Ideogram 4.6 dev 9.3B in int8, as ComfyUI's templates run it: strong lettering, and precise edits from one or more references. | 19 GB | 12 | gated, offloader, Ideogram license |
| [`comfy-krea2-turbo-edit-identity`](https://huggingface.co/conradlocke/krea2-identity-edit) | Krea 2 Turbo restaging a person from a reference photo, with conradlocke's Identity Edit V2 LoRA (personal, non-commercial use). | 21 GB | 8 | gated, offloader |
| [`comfy-krea2-turbo-edit-general`](https://huggingface.co/conradlocke/krea2-identity-edit) | Krea 2 Turbo editing from a plain instruction (remove, recolor, relight, restyle...), with conradlocke's General Edit V2 LoRA (non-commercial). | 21 GB | 8 | gated, offloader |
| [`comfy-qwen-image-2-1`](https://huggingface.co/Qwen/Qwen-Image-2.1) | Qwen-Image 2.1, a 7B model in int8 that generates and edits from up to 10 references with the same weights, with RGBA output. | 17 GB | 25 | offloader |
| [`comfy-qwen-image-2-1-turbo`](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | Qwen-Image-2.1-Turbo, the 8-step distillation of Qwen-Image 2.1, in int8: generates and edits, with RGBA output. | 17 GB | 8 | offloader |
| [`comfy-moss-image`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | MOSS-Image SFT in int8, as ComfyUI's templates run it: generates, and edits from an instruction with Comfy-Org's edit LoRA. | 13 GB | 30 | offloader |
| [`minimax-h3-image`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | MiniMax-H3-Image, a 33B distilled generator and editor made for 4 to 20 MP, on MiniMax's bf16 weights (MiniMax license). | 135 GB | 6 | MiniMax license |
| [`comfy-minimax-h3-image`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | MiniMax-H3-Image in int8, as ComfyUI's template runs it: generates and edits up to 20 MP, also a strong upscaler. | 49 GB | 6 | offloader, MiniMax license |
| [`qwen-image-edit-2511`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Qwen-Image-Edit-2511, a 20B model made for editing from reference images, on diffusers' weights. | 58 GB | 40 | |
| [`qwen-image-edit-2511-lightning`](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) | Qwen-Image-Edit-2511 in 4 steps with lightx2v's Lightning LoRA, on diffusers' weights. | 59 GB | 4 | |
| [`qwen-image-edit-2511-lightning-angles`](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA) | Lightning plus fal's Multiple-Angles LoRA: the same scene from another camera angle, for prompts starting with <sks>. | 59 GB | 4 | |
| [`comfy-qwen-image-edit-2511`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Qwen-Image-Edit-2511 as ComfyUI's template runs it, on the fp8mixed transformer: editing from reference images. | 30 GB | 40 | offloader |
| [`comfy-qwen-image-edit-2511-lightning`](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) | ComfyUI's Qwen-Image-Edit-2511 in 4 steps with lightx2v's Lightning LoRA, on the fp8mixed transformer. | 31 GB | 4 | offloader |
| [`comfy-qwen-image-edit-2511-quality`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Qwen-Image-Edit-2511 on ComfyUI's bf16 transformer: the fp8mixed layout for a seed, with finer details. | 51 GB | 40 | offloader |
| [`comfy-qwen-image-edit-2511-quality-lightning`](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) | Qwen-Image-Edit-2511 on ComfyUI's bf16 transformer, in 4 steps with lightx2v's Lightning LoRA. | 51 GB | 4 | offloader |

## Text-to-video

A video with its soundtrack, as an mp4. The duration comes after the prompt, 5 seconds by default.

| Engine | Description | Size | Steps | Requirements |
|---|---|---|---|---|
| [`minimax-h3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MiniMax H3, a 33B audio-video generator: 5 to 15 s at 24 fps from a prompt, frames or references, on MiniMax's weights. | 143 GB | 50 | MiniMax H3 license |
| [`comfy-minimax-h3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MiniMax H3 as ComfyUI's templates run it: int8 transformer and video VAE, NVFP4 text encoder; text or references to video. | 40 GB | 20 | offloader, MiniMax H3 license |
| [`comfy-minimax-h3-quality`](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MiniMax H3 from ComfyUI's highest precision files (bf16), its text encoder in bf16, saved at crf 12. | 98 GB | 20 | offloader, MiniMax H3 license |

## Reference-to-video

Its inputs are references tagged by role: `first=` and `last=` frames, `image=` and `audio=`
references (the engine's reference model), `guide=<audio>@<seconds>` for an exact recording.
The sizes count both of MiniMax H3's transformers, the frames' and the references'.

| Engine | Description | Size | Steps | Requirements |
|---|---|---|---|---|
| [`minimax-h3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MiniMax H3, a 33B audio-video generator: 5 to 15 s at 24 fps from a prompt, frames or references, on MiniMax's weights. | 209 GB | 50 | MiniMax H3 license |
| [`comfy-minimax-h3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MiniMax H3 as ComfyUI's templates run it: int8 transformer and video VAE, NVFP4 text encoder; text or references to video. | 61 GB | 20 | offloader, MiniMax H3 license |
| [`comfy-minimax-h3-quality`](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MiniMax H3 from ComfyUI's highest precision files (bf16), its text encoder in bf16, saved at crf 12. | 138 GB | 20 | offloader, MiniMax H3 license |
| [`comfy-minimax-h3-upscale`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) | A comfy-minimax-h3 take rendered again at twice its size from its latents, with the community H3 latent upscaler. | 62 GB | 8 | offloader, MiniMax H3 license |
| [`comfy-minimax-h3-quality-upscale`](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) | A comfy-minimax-h3-quality take rendered again at twice its size from its latents, on its bf16 files. | 139 GB | 8 | offloader, MiniMax H3 license |

## Masking and matting

| Engine | Description | Size | Steps | Requirements |
|---|---|---|---|---|
| [`mask`](https://github.com/omega-gg/turboCLI/blob/master/MANUAL.md#masks-and-mattes) | A mask of where an edit differs from its reference, as a soft pixel difference or grown boxes. No model, no GPU. | none | | no GPU |
| [`mask-apply`](https://github.com/omega-gg/turboCLI/blob/master/MANUAL.md#masks-and-mattes) | Applies a mask: composites the edit onto its reference, cuts out an alpha, or trims. No model, no GPU. | none | | no GPU |
| [`adjust`](https://github.com/omega-gg/turboCLI/blob/master/MANUAL.md#adjusting-an-existing-image) | Fixes an image against its reference: undoes a zoom and shift, matches the colors, or grades toward another picture. | none | | no GPU |
| [`mask-birefnet`](https://huggingface.co/ZhengPeng7/BiRefNet) | A subject matte (background removal) with BiRefNet. | 0.4 GB | | |
| [`mask-lucida`](https://huggingface.co/egeorcun/lucida) | A subject matte with Lucida, a BiRefNet fine-tune for glass, camouflage, text and print. | 0.8 GB | | |
| [`mask-inspyrenet`](https://github.com/plemeri/transparent-background) | A subject matte (background removal) with InSPyReNet, through transparent-background. | 0.4 GB | | |

## Upscaling

Image-to-image engines that make their first input as big as the output size.

| Engine | Description | Size | Steps | Requirements |
|---|---|---|---|---|
| [`esrgan-upscale`](https://github.com/xinntao/Real-ESRGAN) | Real-ESRGAN x4plus: a sharp, fast upscaler that adds no detail the source lacks; no prompt. | 0.07 GB | | |
| [`comfy-esrgan-upscale`](https://github.com/xinntao/Real-ESRGAN) | Real-ESRGAN x4plus from ComfyUI's file: a sharp, fast upscaler; no prompt. | 0.07 GB | | |
| [`comfy-seedvr2-3b-upscale`](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) | SeedVR2 3B in int8, a one-step diffusion restorer: it redraws the detail at the output size; no prompt. | 4.0 GB | 1 | offloader |
| [`comfy-seedvr2-7b-upscale`](https://huggingface.co/ByteDance-Seed/SeedVR2-7B) | SeedVR2 7B in int8, the one-step restorer with more detail than the 3B; needs more memory; no prompt. | 8.8 GB | 1 | offloader |
