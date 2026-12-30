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

# ideogram-4-6 engine: text2img + img2img on Ideogram 4.6 dev (9.3B, 12 steps, no CFG) from
# Ideogram's diffusers repo, its weights as published (bf16), run by diffusers' own models with or
# without the offloader. comfy-ideogram-4-6 is the same model from ComfyUI's int8 files; it builds
# on this engine's pipe.
#
# GATED: Ideogram's repo needs a Hugging Face token from an account that accepted the Ideogram 4.6
# Non-Commercial License (install.sh takes it as its last argument).
#
# The prompt goes as written: Ideogram's "magic prompt" (a LoRA on the text encoder) is left out. A
# JSON caption, the form the model was trained on, works as the prompt.

ID   = "ideogram-4-6"
TYPE = "ideogram-4-6"

DESCRIPTION = ("Ideogram 4.6 dev 9.3B, a 12-step generator strong at lettering and precise edits "
               "from one or more references, on diffusers' bf16 weights.")
URL         = "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev"

PIPELINE    = "diffusers:Ideogram46Pipeline"           # behind IdeogramPipe
TRANSFORMER = "diffusers:Ideogram46Transformer2DModel"  # offloader disk-stream meta-load
LATENT      = "Ideogram46"

MODES = ("text-to-image", "image-to-image")  # wire values, same as the HTTP API
CFG   = ("guidance_scale", 1.0)              # no CFG: one pass per step

INFERENCE = 12

# GATED (above): a host asks for the Hugging Face token before it installs this engine.
GATED = True

# The pipeline's parts only: the repo also carries the magic prompt LoRA and its demo pictures.
MODEL = {
    "repository": "ideogram-ai",
    "model": "Ideogram-4.6-dev",
    "revision": "3293483fef40536b15b2edbb9696ecb870432493",
    "allow_patterns": [
        "model_index.json",
        "scheduler/*",
        "text_encoder/*",
        "tokenizer/*",
        "transformer/*",
        "vae/*",
    ],
}


def _pipeline_class():
    """diffusers' Ideogram46Pipeline taking the runner's `image` list as its references. Built here
    so diffusers stays out of engine discovery."""
    from diffusers import Ideogram46Pipeline

    class IdeogramPipe(Ideogram46Pipeline):
        def __call__(self, prompt, image=None, height=None, width=None, **kwargs):
            # NOTE: An edit at its source's size leaves the size to the pipeline, which renders on
            #       the references' 32 pixel grid and resizes back: it lines up with the source.
            if image and image[0].size == (width, height):
                height = width = None

            return super().__call__(prompt, reference_images=[image] if image else None,
                                    height=height, width=width, **kwargs)

    return IdeogramPipe


def load(ctx, params):
    """IdeogramPipe from the repo: through the offloader when one is chosen (load_pipe, as the
    other stock engines), else placed by the native offload modes."""
    pipeline_cls = _pipeline_class()

    if ctx.backend is not None:
        from diffusers import Ideogram46Transformer2DModel

        return ctx.backend.load_pipe(ctx.model, ctx.dtype, pipeline_cls,
                                     Ideogram46Transformer2DModel, device=ctx.device,
                                     lora_files=ctx.loras or None)

    p = pipeline_cls.from_pretrained(ctx.model, torch_dtype=ctx.dtype, use_safetensors=True,
                                     low_cpu_mem_usage=True)

    ctx.apply_loras(p, ctx.loras)

    return ctx.apply_offload(p)
