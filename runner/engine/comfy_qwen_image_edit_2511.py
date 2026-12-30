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
# as a reference for the transformer. The pipeline is the template as a short loop, without
# diffusers (_pipeline_class): KSampler at euler + simple under ModelSamplingAuraFlow(shift 3.1),
# then VAEDecode and SaveImage.
#
# install:  runner.install --comfy <ComfyUI dir> reuses the three single files (downloading only
#           the missing ones, each from its own Comfy-Org repo), engine.json into engine/<id>.
# check:    runner.check treats a COMFY engine installed when engine.json + its files are there.
#
# IMPORTANT (see engine/__init__.py): no torch import at top level, discovery stays cheap. The
# heavy imports live inside load().

import os
from . import _comfy  # cheap: no torch at top level

ID   = "comfy-qwen-image-edit-2511"
TYPE = "qwen-image-edit"  # offloader seam vocabulary (same family as qwen-image-edit-2511)

DESCRIPTION = ("Qwen-Image-Edit-2511 as ComfyUI's template runs it, on the fp8mixed transformer: "
               "editing from reference images.")
URL         = "https://huggingface.co/Qwen/Qwen-Image-Edit-2511"

TRANSFORMER = "qwen_image"  # ComfyUI's, no diffusers class: marks the engine offload-wired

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

def _pipeline_class():
    """The template's sampling on ComfyUI's models: TextEncodeQwenImageEditPlus, KSampler through
    comfy_sampler, VAEDecode and SaveImage. Built here so torch stays out of discovery."""
    from types import SimpleNamespace

    import torch

    class QwenImageEditPipe(_comfy.Pipe):
        def encode_prompt(self, prompt, images=(), device=None):
            """The conditioning and its attention mask (None with nothing masked, as ComfyUI's);
            the images go through here so the offloader's cache keys on them too."""
            embeds, mask = self.text_encoder.encode(prompt, images)

            device = device or self._execution_device

            return embeds.to(device), None if mask is None else mask.to(device)

        def __call__(self, prompt, height, width, num_inference_steps, image=(), generator=None,
                     callback_on_step_end=None, **_):
            # TextEncodeQwenImageEditPlus's order: the references, then the text.
            refs = [self.transformer.reference(i, self.vae) for i in image]
            context, mask = self.encode_prompt(prompt, image)

            scheduler = self.scheduler
            scheduler.set_timesteps(num_inference_steps, device=context.device)

            x = torch.randn((1, 16, 1, height // 8, width // 8), generator=generator)
            x = x.to(context.device)

            with self.progress_bar(total=num_inference_steps) as bar:
                for i, t in enumerate(scheduler.timesteps):
                    x = scheduler.step(self.transformer(x, t, context, mask, refs), t, x)[0]

                    if callback_on_step_end is not None:
                        callback_on_step_end(self, i, t, {})

                    bar.update()

                    if self._interrupt:
                        return SimpleNamespace(images=[])

            x = self.transformer.latent_format.process_out(x)
            x = self.vae.decode(x, return_dict=False)[0][:, :, 0]

            return SimpleNamespace(images=[_comfy.picture(x)])

    return QwenImageEditPipe


def load(ctx, params):
    """Build the pipeline of _pipeline_class from ComfyUI's single files, the transformer, the text
    encoder and the VAE as ComfyUI's own models on the offloader, sampling as the template does.
    OFFLOADER-ONLY."""
    files = _comfy.by_role(ctx.model)  # engine/<id>/, its engine.json

    if ctx.backend is None:
        engine_id = os.path.basename(os.path.normpath(ctx.model))  # engine/<id> -> <id>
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
         "vae": ctx.backend.comfy_vae(files["vae"], {})},
        ctx.dtype, device=ctx.device, lora_files=lora_files or None)
