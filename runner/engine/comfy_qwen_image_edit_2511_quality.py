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

# comfy-qwen-image-edit-2511-quality engine: comfy-qwen-image-edit-2511 on Comfy-Org's bf16
# transformer (40.9 GB) in place of the template's fp8mixed one (20.5 GB). The same seed draws the
# same layout with other fine details: 22.0 dB apart on the splat LoRA recipe (implementation.md).

from . import comfy_qwen_image_edit_2511 as base  # cheap: no torch at top level

ID   = "comfy-qwen-image-edit-2511-quality"
BASE = base.ID

DESCRIPTION = ("Qwen-Image-Edit-2511 on ComfyUI's bf16 transformer: the fp8mixed layout for a "
               "seed, with finer details.")
URL         = "https://huggingface.co/Qwen/Qwen-Image-Edit-2511"

COMFY = dict(base.COMFY, components=[
    dict(c, path="diffusion_models/qwen_image_edit_2511_bf16.safetensors")
    if c["role"] == "transformer" else c for c in base.COMFY["components"]])
