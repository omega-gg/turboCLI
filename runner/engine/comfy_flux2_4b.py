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

# comfy-flux2-4b engine: text2img + img2img on FLUX.2-klein-4B, REUSING a ComfyUI install.
#
# Same weights as the flux2-4b engine (same repo, same pinned revision), but loaded from ComfyUI's
# split single files instead of the diffusers repo, so a user who already runs ComfyUI does not
# re-download ~15GB: the bf16 klein transformer and the Qwen3-4B text encoder, the same file
# ComfyUI holds for Z-Image (text_encoders/qwen_3_4b.safetensors).
#
# OFFLOADER-ONLY: the transformer, the text encoder and the VAE are ComfyUI's own models, which the
# offloader runs, the files loaded as they are. The pipeline is ComfyUI's template as a short loop
# (_pipeline_class), without diffusers, whose import a one shot command would wait for.
#
# install:  runner.install --comfy <ComfyUI dir> resolves/downloads the components and writes
#           engine.json into engine/<id> (dispatched on this COMFY declaration).
# check:    runner.check treats a COMFY engine as installed when engine.json + its files are
#           present (no HF revision marker).
#
# IMPORTANT (see engine/__init__.py): no torch import at top level, discovery stays cheap. The
# heavy imports live inside load().

import os
from . import _comfy  # cheap: no torch at top level

ID   = "comfy-flux2-4b"
TYPE = "flux2"  # speak the offloader seam's vocabulary (same pipeline family as flux2-4b)

DESCRIPTION = ("FLUX.2 Klein 4B from ComfyUI's files: a small, fast generator that also edits "
               "from reference images.")
URL         = "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B"

TRANSFORMER = "flux2"  # ComfyUI's Flux, no diffusers class: marks the engine offload-wired

MODES = ("text-to-image", "image-to-image")  # wire values, same as the HTTP API
CFG   = ("guidance_scale", 0.0)              # distilled / CFG-free

INFERENCE = 4

# ComfyUI split single files reused by this engine. `path` is the file's location under ComfyUI's
# models/, `role` the component it feeds. The transformer sits at the ROOT of the BFL repo (not
# under split_files/), so it names `filename` explicitly; the text encoder comes from Comfy-Org's
# split_files/ layout, so its filename defaults. Fetched only when missing.
COMFY = {
    "revision": "main",
    "components": [
        {"role": "transformer", "repository": "black-forest-labs/FLUX.2-klein-4B",
         "revision": "e7b7dc27f91deacad38e78976d1f2b499d76a294",
         "path": "diffusion_models/flux-2-klein-4b.safetensors",
         "filename": "flux-2-klein-4b.safetensors"},
        {"role": "text_encoder", "repository": "Comfy-Org/z_image_turbo",
         "path": "text_encoders/qwen_3_4b.safetensors"},
        {"role": "vae", "repository": "Comfy-Org/flux2-dev",
         "path": "vae/flux2-vae.safetensors"},
    ],
}


def _pipeline_class():
    """ComfyUI's Klein template: CLIPTextEncode, a ReferenceLatent per image, Flux2Scheduler, euler
    and VAEDecode. Built here so torch stays out of engine discovery."""
    import math
    from types import SimpleNamespace

    import torch
    from PIL import Image

    class Flux2Pipe(_comfy.Pipe):
        def encode_prompt(self, prompt, device=None):
            return self.text_encoder.encode(prompt).to(device or self._execution_device)

        def _reference(self, image):
            """An image's latent: brought down to 1024x1024 pixels, cropped to the 16 grid."""
            w, h = image.size
            scale = min(1.0, math.sqrt(1024 * 1024 / (w * h)))
            w, h = int(w * scale), int(h * scale)
            x, y = w % 16 // 2, h % 16 // 2

            image = image.resize((w, h), Image.Resampling.LANCZOS)
            image = image.crop((x, y, x + w // 16 * 16, y + h // 16 * 16))

            latent = self.vae.encode(_comfy.pixels(image), return_dict=False)[0].mode()

            return latent.to(self._execution_device)

        def _sigmas(self, steps, length):
            """Flux2Scheduler's (nodes_flux.py:185-211) for a latent of `length` tokens."""
            mu = 0.00016927 * length + 0.45666666

            if length <= 4300:
                a = (mu - (8.73809524e-05 * length + 1.89833333)) / 190.0
                mu = a * steps + (mu - 200.0 * a)

            return math.exp(mu) / (math.exp(mu) + (1 / torch.linspace(1, 0, steps + 1) - 1))

        def __call__(self, prompt, height, width, num_inference_steps, image=(), generator=None,
                     callback_on_step_end=None, **_):
            context = self.encode_prompt(prompt)
            refs = [self._reference(i) for i in image]

            h, w = height // 16, width // 16
            sigmas = self._sigmas(num_inference_steps, h * w).to(context.device)
            x = torch.randn((1, 128, h, w), generator=generator).to(context.device)

            with self.progress_bar(total=num_inference_steps) as bar:
                for i, sigma in enumerate(sigmas[:-1]):
                    # Euler, in the order of ComfyUI's sampler: its rounding, so its pixels.
                    denoised = x - self.transformer(x, sigma, context, refs) * sigma
                    x = x + (x - denoised) / sigma * (sigmas[i + 1] - sigma)

                    if callback_on_step_end is not None:
                        callback_on_step_end(self, i, sigma, {})

                    bar.update()

                    if self._interrupt:
                        return SimpleNamespace(images=[])

            x = self.vae.decode(x, return_dict=False)[0]

            return SimpleNamespace(images=[_comfy.picture(x)])

    return Flux2Pipe


def load(ctx, params):
    """Build the pipeline of _pipeline_class from ComfyUI's single files, the transformer, the text
    encoder and the VAE as ComfyUI's own models on the offloader. OFFLOADER-ONLY."""
    files = _comfy.by_role(ctx.model)  # engine/<id>/, its engine.json

    if ctx.backend is None:
        engine_id = os.path.basename(os.path.normpath(ctx.model))  # engine/<id> -> <id>
        raise RuntimeError("%s requires an offload backend (offload=offloader): ComfyUI's models "
                           "run on it" % engine_id)

    return ctx.backend.load_pipe_comfy(
        _pipeline_class(),
        {"model": "flux2", "file": files["transformer"], "config": {}},
        {"model": "flux2", "file": files["text_encoder"]},
        {"vae": ctx.backend.comfy_vae(files["vae"], {})},
        ctx.dtype, device=ctx.device, lora_files=ctx.loras or None)
