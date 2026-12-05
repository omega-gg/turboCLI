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

# comfy-minimax-h3-fizgig engine: text-to-image and image-to-image on MiniMax H3, the video model,
# as ComfyUI-Fizgig-H3-Still renders its stills (shootthesound's node pack, MIT, @ 10d5171): one
# frame, crisper than a clip's first, best from 3 MP up, on comfy-minimax-h3's int8 ConvRot
# transformer, NVFP4 text encoder and int8 ConvRot video VAE.
#
# LICENSE: the MiniMax H3 Community License (see comfy_minimax_h3.py).
#
# Each mode is the pack's 8 MP workflow (h3_still_text_to_image-8MP-NoTurboVersion, its Turbo LoRA
# off: comfy-minimax-h3-fizgig-turbo has it): MiniMaxH3ImageToVideo for the conditioning alone, or
# with input images Edit_Workflow_example's MiniMaxH3ReferenceToVideo on the same transformer, each
# image stretched to the output's size (the workflow's AILab_ImageResize) as <Picture n>; then
# FizgigH3StillLatent, one video latent frame, 50 steps of er_sde + simple at cfg 1 (BasicGuider),
# and FizgigH3StillDecode, which ComfyUI's own VAEDecode does as well: a lone latent decoded as a
# group of five copies, its fourth frame kept (comfy/ldm/minimax/vae.py:1000-1012). reference=match
# is the community's reference workflows (a character sheet): MiniMaxH3ReferenceToVideo on the
# ref2va transformer, each image at its own shape, down to the output's area.
#
# OFFLOADER-ONLY: comfy-minimax-h3's pipeline, on a still.

from . import comfy_minimax_h3 as base  # cheap: no torch at top level

ID   = "comfy-minimax-h3-fizgig"
BASE = base.ID

MODES = ("text-to-image", "image-to-image")  # wire values, same as the HTTP API

INFERENCE = 50

# The base's options but its latents (a still), and reference=match.
OPTIONS = {"attention": base.OPTIONS["attention"], "scheduler": base.OPTIONS["scheduler"],
           "reference": ("match",)}

# The base's files the workflows load: a still has no soundtrack.
COMFY = dict(base.COMFY, components=[c for c in base.COMFY["components"]
                                     if c["role"] != "audio_vae"])


def extra_key(params):
    """The workflow, which picks the transformer: ref2va for reference=match."""
    from ._options import parse_options

    return (parse_options(params.get("options", "")).get("reference") == "match",)


def _pipeline_class():
    """ComfyH3StillPipe: the base's pipeline on a still (no duration), the input images its
    references, stretched to the output's size but with reference=match. Built here so
    diffusers stays out of engine discovery."""
    from types import SimpleNamespace

    from PIL import Image

    class ComfyH3StillPipe(base._pipeline_class()):
        def __call__(self, prompt, image=None, height=1024, width=1024, reference=None,
                     **kwargs):
            references = [source if reference else base._scale(source, width, height, "disabled")
                          for source in image or ()]

            result = super().__call__(prompt, height=height, width=width, duration=None,
                                      references=references, **kwargs)

            return SimpleNamespace(images=[Image.fromarray(frames[0]) for frames in result.videos])

    return ComfyH3StillPipe


def load(ctx, params):
    return base.load(ctx, params, sampler="er_sde", pipeline=_pipeline_class(),
                     ref=extra_key(params)[0])
