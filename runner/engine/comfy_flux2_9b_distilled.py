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

# comfy-flux2-9b-distilled engine: text2img + img2img on FLUX.2-klein-9B, REUSING a ComfyUI
# install, file for file as ComfyUI's distilled Klein 9B template
# (image_flux2_klein_image_edit_9b_distilled): the fp8 transformer (flux-2-klein-9b-fp8, ~9.4GB)
# and the fp8-mixed Qwen3-8B text encoder (qwen_3_8b_fp8mixed, ~8.7GB), both kept fp8 and
# dequantized per forward as ComfyUI does, plus BFL's small decoder VAE
# (full_encoder_small_decoder: same encoder and latents, a narrower ~28M decoder, ~1.4x faster and
# lighter to decode). comfy-flux2-9b is the bf16 sibling with flux2-9b's weights.
#
# GATED: the transformer sits in a black-forest-labs repo that needs a Hugging Face token from an
# account that accepted the FLUX Non-Commercial License (install.sh takes it as its last argument).
# The text encoder and VAE repos are open (the VAE is Apache-2.0).
#
# OFFLOADER-ONLY, as comfy-flux2-4b. Everything but the files is comfy-flux2-9b's (BASE).

from . import comfy_flux2_9b as base

ID   = "comfy-flux2-9b-distilled"
BASE = base.ID

DESCRIPTION = ("FLUX.2 Klein 9B as ComfyUI's distilled template runs it: fp8 with a small "
               "decoder, lighter and faster than bf16.")
URL         = "https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8"

# GATED (above): a host asks for the Hugging Face token before it installs this engine.
GATED = True

# The transformer and the VAE sit at the ROOT of their BFL repos, so they name `filename`; the text
# encoder follows Comfy-Org's split_files/ layout. Revisions pinned.
COMFY = {
    "revision": "main",
    "components": [
        {"role": "transformer", "repository": "black-forest-labs/FLUX.2-klein-9b-fp8",
         "revision": "902d9d510b51533e07729f19211414a3648b77d2",
         "path": "diffusion_models/flux-2-klein-9b-fp8.safetensors",
         "filename": "flux-2-klein-9b-fp8.safetensors"},
        {"role": "text_encoder", "repository": "Comfy-Org/vae-text-encorder-for-flux-klein-9b",
         "revision": "3f62d9d8ae1fec33c6e91453d5c712855b096b55",
         "path": "text_encoders/qwen_3_8b_fp8mixed.safetensors"},
        {"role": "vae", "repository": "black-forest-labs/FLUX.2-small-decoder",
         "revision": "a3efc24f613ef42d9428af62fdbd6f5fd8856c4a",
         "path": "vae/full_encoder_small_decoder.safetensors",
         "filename": "full_encoder_small_decoder.safetensors"},
    ],
}
