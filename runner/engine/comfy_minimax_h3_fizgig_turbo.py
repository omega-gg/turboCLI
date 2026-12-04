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

# comfy-minimax-h3-fizgig-turbo engine: comfy-minimax-h3-fizgig as the pack's main workflows run it
# (h3_still_text_to_image, Edit_Workflow_example): larryvrh's MiniMax H3 Turbo LoRA (v4, step 600,
# EMA; Apache-2.0) at 0.38, 20 steps.

from . import comfy_minimax_h3_fizgig as base  # cheap: no torch at top level
from . import _comfy  # cheap: no torch at top level

ID   = "comfy-minimax-h3-fizgig-turbo"
BASE = base.ID

INFERENCE = 20

LORA = "minimax_h3_turbo_v4_step600_ema.safetensors"

LORA_STRENGTH = 0.38  # the workflows' LoraLoaderModelOnly

# The base's files and the LoRA, at the root of a plain repo (so its `filename`), revision-pinned.
COMFY = dict(base.COMFY, components=base.COMFY["components"] + [
    {"role": "lora", "repository": "larryvrh/MiniMax-H3-Turbo-Lora",
     "revision": "43a74557ac3f6539db8e0f2a959d03feb7a81480",
     "filename": LORA, "path": "loras/" + LORA},
])


def load(ctx, params):
    """The base's assembly, the LoRA first at LORA_STRENGTH (its bare module keys, as ComfyUI's
    model takes them), any user --loras after it."""
    ctx.loras = [(_comfy.by_role(ctx.model)["lora"], LORA_STRENGTH)] + list(ctx.loras)

    return base.load(ctx, params)
