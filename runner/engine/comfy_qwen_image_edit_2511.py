#==================================================================================================
#
#   Copyright (C) 2026-2026 turboCLI authors. <https://omega.gg/turboCLI>
#
#   Author: Benjamin Arnaud. <https://bunjee.me> <bunjee@omega.gg>
#
#   This file is part of turboCLI.
#
#   - GNU Lesser General Public License Usage:
#   This file may be used under the terms of the GNU Lesser General Public License version 3 as
#   published by the Free Software Foundation and appearing in the LICENSE.md file included in the
#   packaging of this file. Please review the following information to ensure the GNU Lesser
#   General Public License requirements will be met: https://www.gnu.org/licenses/lgpl.html.
#
#   - Private License Usage:
#   turboCLI licensees holding valid private licenses may use this file in accordance with the
#   private license agreement provided with the Software or, alternatively, in accordance with the
#   terms contained in written agreement between you and turboCLI authors. For further information
#   contact us at contact@omega.gg.
#
#==================================================================================================

# comfy-qwen-image-edit-2511: image-edit on Qwen-Image-Edit-2511, REUSING a ComfyUI install.
#
# Same model as qwen-image-edit-2511, built from the split single files ComfyUI's
# image_qwen_image_edit_2511.json template loads: the fp8mixed transformer (20.5 GB), the
# scaled-fp8 Qwen2.5-VL text encoder and the VAE. comfy-qwen-image-edit-2511-quality runs the bf16
# transformer (40.9 GB) instead.
#
# OFFLOADER-ONLY: the transformer, the text encoder and the VAE are ComfyUI's own models on the
# offloader (its "qwen_image" model, comfy_vae), their files loaded as they are; the sampler is
# ComfyUI's too (comfy_sampler). The edit is ComfyUI's TextEncodeQwenImageEditPlus: each image
# seen by the text encoder at about 384x384 with the prompt, and VAE-encoded at about 1024x1024
# as a reference for the transformer (its `edit`). The pipeline is a short loop of its own, as
# the template samples: KSampler at euler + simple under ModelSamplingAuraFlow(shift 3.1), then
# VAEDecode and SaveImage (_pipeline_class).
#
# install:  runner.install --comfy <ComfyUI dir> reuses the three single files (downloading only
#           the missing ones, each from its own Comfy-Org repo) + the scaffold into engine/<id>.
# check:    runner.check treats a COMFY engine installed when engine.json + its files + scaffold.
#
# IMPORTANT (see engine/__init__.py): no torch/diffusers import at top level, discovery stays
# cheap. The heavy imports live inside load().

import os
from . import _comfy  # cheap: no torch at top level

ID   = "comfy-qwen-image-edit-2511"
TYPE = "qwen-image-edit"  # offloader seam vocabulary (same family as qwen-image-edit-2511)

DESCRIPTION = ("Qwen-Image-Edit-2511 as ComfyUI's template runs it, on the fp8mixed transformer: "
               "editing from reference images.")
URL         = "https://huggingface.co/Qwen/Qwen-Image-Edit-2511"

PIPELINE    = "diffusers:QwenImagePipeline"
TRANSFORMER = "diffusers:QwenImageTransformer2DModel"  # ComfyUI's runs in its place
LATENT      = "Wan21"

MODES = ("image-to-image",)
CFG   = ("true_cfg_scale", 1.0)

INFERENCE = 40

# ComfyUI split single files reused by this engine. The three live in DIFFERENT Comfy-Org repos, so
# each carries its own `repository` (install downloads a missing one from there).
COMFY = {
    "revision": "main",
    "components": [
        {"role": "transformer", "repository": "Comfy-Org/Qwen-Image-Edit_ComfyUI",
         "path": "diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors"},
        {"role": "text_encoder", "repository": "Comfy-Org/HunyuanVideo_1.5_repackaged",
         "path": "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"},
        {"role": "vae", "repository": "Comfy-Org/Qwen-Image_ComfyUI",
         "path": "vae/qwen_image_vae.safetensors"},
    ],
}

# The diffusers scaffolding fetched from the Qwen repo: the index and the VAE's config (its latent
# statistics), no weights. Revision pinned to the stock engine's.
SCAFFOLD = {
    "repository": "Qwen",
    "model": "Qwen-Image-Edit-2511",
    "revision": "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9",
    "allow_patterns": [
        "model_index.json",
        "vae/config.json",
    ],
}


def _pipeline_class():
    """The template's sampling on ComfyUI's models: TextEncodeQwenImageEditPlus, KSampler through
    comfy_sampler, VAEDecode and SaveImage. Built here so diffusers stays out of discovery."""
    from types import SimpleNamespace

    import torch
    from diffusers import DiffusionPipeline, QwenImagePipeline
    from PIL import Image

    class QwenImageEditPipe(DiffusionPipeline):
        model_cpu_offload_seq = "text_encoder->transformer->vae"

        def __init__(self, transformer, text_encoder, scheduler, vae):
            super().__init__()

            self.register_modules(transformer=transformer, text_encoder=text_encoder,
                                  scheduler=scheduler, vae=vae)

            self._interrupt = False

        def encode_prompt(self, prompt, images=(), device=None):
            """The conditioning and its attention mask (None with nothing masked, as ComfyUI's);
            the images go through here so the offloader's cache keys on them too."""
            embeds, mask = self.text_encoder.encode(prompt, images)

            device = device or self._execution_device

            return embeds.to(device), None if mask is None else mask.to(device)

        def _decode(self, latents, height, width):
            """process_latent_out (Wan21's, the statistics of the VAE's config), VAEDecode, then
            SaveImage's 8 bits: each value of the [0, 1] image times 255 and truncated."""
            config = self.vae.config
            latents = QwenImagePipeline._unpack_latents(latents, height, width, 8)
            latents = (latents * torch.tensor(config.latents_std).view(1, -1, 1, 1, 1).to(latents)
                       + torch.tensor(config.latents_mean).view(1, -1, 1, 1, 1).to(latents))

            images = self.vae.decode(latents, return_dict=False)[0][:, :, 0]
            images = ((images + 1.0) / 2.0).clamp(0.0, 1.0)

            pixels = (255.0 * images.movedim(1, -1).float().cpu().numpy()).clip(0, 255)

            return [Image.fromarray(p) for p in pixels.astype("uint8")]

        @torch.no_grad()
        def __call__(self, prompt, image=None, height=1024, width=1024,
                     num_inference_steps=INFERENCE, generator=None, callback_on_step_end=None,
                     **_):
            device = self._execution_device

            if generator is None:
                generator = torch.Generator()
                generator.seed()
            seed = generator.initial_seed()

            scheduler = self.scheduler
            scheduler.seed = seed
            scheduler.set_timesteps(num_inference_steps, device=device)

            # KSampler's noise (sample.py:22-38): the seed's CPU float32 draw over
            # EmptySD3LatentImage, scaled by a first sigma of 1, in the transformer call's tokens.
            noise = torch.randn((1, 16, height // 8, width // 8),
                                generator=torch.Generator().manual_seed(seed))
            latents = QwenImagePipeline._pack_latents(noise, 1, 16, height // 8, width // 8)
            latents = latents.to(device)

            img_shapes = [[(1, height // 16, width // 16)]]

            images = list(image or [])

            # TextEncodeQwenImageEditPlus's order: the references encoded (edit), then the text,
            # both released at its node boundary before sampling.
            with self.transformer.edit(images, self.vae):
                embeds, mask = self.encode_prompt(prompt, images, device)

                with self.progress_bar(total=len(scheduler.timesteps)) as bar:
                    for i, t in enumerate(scheduler.timesteps):
                        v = self.transformer(latents, t[None], embeds, mask, img_shapes)[0]

                        latents = scheduler.step(v, t, latents)[0]

                        if callback_on_step_end is not None:
                            callback_on_step_end(self, i, t, {})

                        bar.update()

                        if self._interrupt:
                            return SimpleNamespace(images=[])

            return SimpleNamespace(images=self._decode(latents, height, width))

    return QwenImageEditPipe


def load(ctx, params):
    """Build the pipeline of _pipeline_class from ComfyUI's single files, the transformer, the text
    encoder and the VAE as ComfyUI's own models on the offloader, sampling as the template does.
    OFFLOADER-ONLY."""
    scaffold = ctx.model  # engine/<id>/ (scaffolding + engine.json); shared by inheriting variants
    files    = _comfy.by_role(scaffold)

    if ctx.backend is None:
        engine_id = os.path.basename(os.path.normpath(scaffold))  # engine/<id> -> <id>
        raise RuntimeError("%s requires an offload backend (offload=offloader): ComfyUI's models "
                           "run on it" % engine_id)

    # An inheriting variant may add a reused "lora" component (see comfy-...-lightning); apply it
    # to the transformer at full strength before user-supplied ctx.loras.
    lora_files = list(ctx.loras)
    if "lora" in files:
        lora_files = [(files["lora"], 1.0)] + lora_files

    return ctx.backend.load_pipe_comfy(
        _pipeline_class(),
        {"model": "qwen_image", "file": files["transformer"], "config": {}},
        {"model": "qwen_image", "file": files["text_encoder"]},
        {"scheduler": ctx.backend.comfy_sampler("qwen_image", "euler", "simple", shift=3.1),
         "vae": _comfy.comfy_vae(scaffold, files["vae"], ctx.backend)},
        ctx.dtype, device=ctx.device, lora_files=lora_files or None)
