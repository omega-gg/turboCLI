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

# z-image-turbo engine -- text2img only on Z-Image-Turbo. Pure declaration; core's default load +
# run path cover it.

ID   = "z-image-turbo"
TYPE = "z-image"

DESCRIPTION = ("Z-Image-Turbo, Tongyi's fast 8-step distilled generator, photographic, on "
               "diffusers' weights.")
URL         = "https://huggingface.co/Tongyi-MAI/Z-Image-Turbo"

PIPELINE    = "diffusers:ZImagePipeline"
TRANSFORMER = "diffusers:ZImageTransformer2DModel" # offloader disk-stream meta-load
LATENT      = "Flux"

MODES = ("text-to-image",)
CFG   = ("guidance_scale", 0.0)

INFERENCE = 8

# Install (python -m runner.install): base model HF repo = "<repository>/<model>". No LoRAs.
# "revision" pins the HF commit (mutable repos -> reproducible installs); check validates it.
MODEL = {"repository": "Tongyi-MAI", "model": "Z-Image-Turbo",
         "revision": "f332072aa78be7aecdf3ee76d5c247082da564a6"}
