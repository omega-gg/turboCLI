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

# comfy-qwen-image-edit-2511-quality-lightning engine: comfy-qwen-image-edit-2511-lightning on
# comfy-qwen-image-edit-2511-quality's bf16 transformer.

from . import comfy_qwen_image_edit_2511_quality as base  # cheap: no torch at top level
from . import comfy_qwen_image_edit_2511_lightning as lightning

ID   = "comfy-qwen-image-edit-2511-quality-lightning"
BASE = base.ID

DESCRIPTION = ("Qwen-Image-Edit-2511 on ComfyUI's bf16 transformer, in 4 steps with lightx2v's "
               "Lightning LoRA.")
URL         = "https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning"

INFERENCE = lightning.INFERENCE

COMFY = dict(base.COMFY, components=base.COMFY["components"] + [lightning.LORA])
