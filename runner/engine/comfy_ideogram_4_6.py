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

# comfy-ideogram-4-6 engine: text2img + img2img on Ideogram 4.6 dev (9.3B, 12 steps, no CFG),
# REUSING a ComfyUI install file for file, as ComfyUI's two templates run it: the int8 ConvRot
# transformer and Qwen3-VL-8B text encoder (comfy-qwen-image-2-1's), and the FLUX.2 VAE (the same
# component as comfy-flux2-4b). Only configs come from the diffusers repo (the scaffold).
#
# GATED: both Ideogram repos need a Hugging Face token from an account that accepted the Ideogram
# 4.6 Non-Commercial License (install.sh takes it as its last argument).
#
# OFFLOADER-ONLY: int8 needs the comfy quant path, so load() bails out for other offload modes.
# The transformer and the text encoder are ComfyUI's own models, which the offloader runs behind
# the pipeline's calls (its "ideogram4" model).
#
# The pipeline is ideogram-4-6's IdeogramPipe, encoding through ComfyUI's text encoder
# (_pipeline_class). The templates' magic prompt is left out, as ideogram-4-6's is.

import os

from . import ideogram_4_6 as stock  # cheap: no torch at top level
from . import _comfy  # cheap: no torch at top level

ID   = "comfy-ideogram-4-6"
TYPE = "ideogram-4-6"

DESCRIPTION = ("Ideogram 4.6 dev 9.3B in int8, as ComfyUI's templates run it: strong lettering, "
               "and precise edits from one or more references.")
URL         = stock.URL

PIPELINE    = stock.PIPELINE
TRANSFORMER = stock.TRANSFORMER  # ComfyUI's runs in its place
LATENT      = "Ideogram46"

MODES = stock.MODES
CFG   = stock.CFG

INFERENCE = stock.INFERENCE

# GATED (above): a host asks for the Hugging Face token before it installs this engine.
GATED = True

# Revisions pinned.
COMFY = {
    "revision": "main",
    "components": [
        {"role": "transformer", "repository": "ideogram-ai/Ideogram-4.6-dev-Comfy",
         "revision": "d93b2476272e07ca999f8931ed950b7d8691c2ac",
         "path": "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
         "filename": "diffusion_models/ideogram_4.6_int8_convrot.safetensors"},
        # The same file as Ideogram's copy (sha256 8bfd0f6e...).
        {"role": "text_encoder", "repository": "Comfy-Org/Qwen-Image-2.1",
         "revision": "cb504a4090723e43f17ad01cec0359490e2de613",
         "path": "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
         "filename": "text_encoders/qwen3vl_8b_int8_convrot.safetensors"},
        {"role": "vae", "repository": "Comfy-Org/flux2-dev",
         "path": "vae/flux2-vae.safetensors"},
    ],
}

# The diffusers repo, for its configs. Weight-free.
SCAFFOLD = dict(stock.MODEL, allow_patterns=[
    "model_index.json",
    "scheduler/*",
    "transformer/config.json",
    "vae/config.json",
])


def _pipeline_class():
    """ideogram-4-6's IdeogramPipe on ComfyUI's models: the prompt encoded as CLIPTextEncode does,
    the noise RandomNoise draws."""
    import torch
    import torch.nn.functional as F

    class ComfyIdeogramPipe(stock._pipeline_class()):
        def encode_prompt(self, prompt, reference_images, grid_h, grid_w, max_sequence_length,
                          device):
            embeds = self.text_encoder.encode(prompt).to(device)

            references, grids = self._encode_reference_images(reference_images[0], device)

            text = length = embeds.shape[1]

            if references is not None:
                length += references.shape[0]
                references = F.pad(references, (0, 0, text, 0))[None]

            ids = self._prepare_ids([text], [grids], grid_h, grid_w, length, device)

            return (embeds, references, *ids, length)

        def prepare_latents(self, batch_size, num_image_tokens, latent_dim, dtype, device,
                            generator, latents=None):
            # ComfyUI's noise is one (channel, row, column) block, each channel a cell of a 2x2
            # patch: drawn flat, it only has to be packed the pipeline's way.
            noise = torch.randn((latent_dim // 4, 2, 2, num_image_tokens), generator=generator,
                                dtype=dtype)

            noise = noise.permute(3, 1, 2, 0).reshape(1, num_image_tokens, latent_dim).to(device)

            return noise * self.scheduler.sigmas[0]  # as ComfyUI's noise_scaling

    return ComfyIdeogramPipe


def _set_statistics(vae, latent_format):
    """Ideogram's latent statistics on the FLUX.2 VAE's batch norm, where the pipeline reads them:
    latent = flux2 * scale + shift, in the (row, column, channel) order it unpacks."""
    import torch

    def packed(x):
        return x.reshape(-1, 2, 2).permute(1, 2, 0).flatten()

    bn, eps = vae.bn, vae.config.batch_norm_eps

    std  = torch.sqrt(bn.running_var.float().cpu() + eps) / latent_format.scale.flatten()
    mean = bn.running_mean.float().cpu() - latent_format.shift.flatten() * std

    bn.running_mean = packed(mean)
    bn.running_var  = packed(std ** 2 - eps)


def load(ctx, params):
    """Assemble the pipeline of _pipeline_class from ComfyUI's int8 single files via the
    disk-stream offloader. OFFLOADER-ONLY (int8 needs the comfy quant path). The VAE is built
    from the scaffold."""
    scaffold = ctx.model  # engine/<id>/ (scaffolding + engine.json)
    files    = _comfy.by_role(scaffold)

    if ctx.backend is None:
        raise RuntimeError("%s requires an offload backend (offload=offloader); both big models "
                           "are int8 and need the comfy quant path" % ID)

    from diffusers import FlowMatchEulerDiscreteScheduler, Ideogram46Transformer2DModel

    p = ctx.backend.load_pipe_comfy(
        _pipeline_class(),
        {"model": "ideogram4", "file": files["transformer"],
         "config": Ideogram46Transformer2DModel.load_config(os.path.join(scaffold,
                                                                         "transformer"))},
        {"model": "ideogram4", "file": files["text_encoder"]},
        {"tokenizer": None, "vae": _comfy.flux2_vae(scaffold, files["vae"], ctx.dtype),
         "scheduler": FlowMatchEulerDiscreteScheduler.from_pretrained(scaffold,
                                                                      subfolder="scheduler")},
        ctx.dtype, device=ctx.device, lora_files=ctx.loras or None)

    _set_statistics(p.vae, p.transformer.latent_format)

    return p
