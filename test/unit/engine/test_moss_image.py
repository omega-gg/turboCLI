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

import os

from unittest import mock

import torch

import helper

from engine import pipeline

from runner.engine import moss_image as engine

# What the repository's own module gives.
OFFICIAL = """
import torch
from unittest import mock
from diffusers import DiffusionPipeline
from diffusers.image_processor import VaeImageProcessor

MOSSImageTransformer = mock.Mock()
MOSSImageScheduler   = mock.Mock()

class MOSSImagePipeline(DiffusionPipeline):
    def __init__(self, transformer, scheduler, text_encoder, tokenizer, vae):
        super().__init__()

        self.register_modules(transformer=transformer, scheduler=scheduler, vae=vae,
                              text_encoder=text_encoder, tokenizer=tokenizer)

        self.image_processor = VaeImageProcessor()

    def encode_prompt(self, prompt):
        return torch.full((1, 5, 8), float(len(prompt))), None
"""


def install(test):
    """The folder of the model, with that module."""
    folder = test.folder()

    with open(os.path.join(folder, "pipeline_moss_image.py"), "w") as f:
        f.write(OFFICIAL)

    return folder


def pipe(cls):
    vae = mock.Mock(dtype=torch.float32)

    vae.config.batch_norm_eps = 0.0

    vae.bn.running_mean = torch.zeros(16)
    vae.bn.running_var  = torch.full((16,), 4.0)

    vae.decode.side_effect = lambda latents, return_dict: (
        torch.zeros(1, 3, latents.shape[2] * 8, latents.shape[3] * 8),)

    transformer = pipeline.transformer()

    transformer.config.latent_channels = 16

    return cls(transformer, pipeline.Scheduler(), mock.Mock(), mock.Mock(), vae)


class Official(helper.Test):
    def test_module(self):
        self.assertTrue(hasattr(engine.official(install(self)), "MOSSImagePipeline"))


class PipelineClass(helper.Test):
    def test_class(self):
        cls = engine._pipeline_class(install(self))

        self.assertEqual(cls.__mro__[1].__name__, "MOSSImagePipeline")


class FromPretrained(helper.Test):
    def test_parts(self):
        import diffusers
        import transformers

        parts = {name: self.patch(module, "from_pretrained", mock.Mock()) for name, module in (
            ("text_encoder", transformers.AutoModel), ("tokenizer", transformers.AutoTokenizer),
            ("vae", diffusers.AutoencoderKLFlux2))}

        cls = engine._pipeline_class(install(self))

        parts["transformer"] = cls.transformer_class.from_pretrained

        pipeline.check_parts(self, cls, parts)

        # NOTE: The VAE stays in float32.
        self.assertEqual(parts["vae"].call_args.kwargs["torch_dtype"], torch.float32)


class EncodePrompt(helper.Test):
    def test_encode(self):
        result = pipe(engine._pipeline_class(install(self)))

        self.assertEqual(tuple(result.encode_prompt("a", device="cpu")[0].shape), (1, 5, 8))


class Decode(helper.Test):
    def test_patches(self):
        result = pipe(engine._pipeline_class(install(self)))

        latents = torch.arange(16.0).reshape(1, 16, 1, 1)

        self.assertEqual(result._decode(latents)[0].size, (16, 16))

        # NOTE: The statistics back on, then the 2x2 patches unfolded.
        self.assertEqual(result.vae.decode.call_args.args[0][0, 1].tolist(), [[8, 10], [12, 14]])


class BeforeSampling(helper.Test):
    def test_nothing(self):
        cls = engine._pipeline_class(install(self))

        self.assertIsNone(pipeline.bare(cls)._before_sampling("cpu"))


class Call(helper.Test):
    def test_loop(self):
        result = pipe(engine._pipeline_class(install(self)))

        images = pipeline.check_loop(self, result, prompt="a", height=32, width=64).images

        self.assertEqual([image.size for image in images], [(64, 32)])

        result.transformer.assert_called_with(mock.ANY, mock.ANY, mock.ANY, skip_layers=(22,),
                                              return_dict=False)

    def test_guidance(self):
        result = pipe(engine._pipeline_class(install(self)))

        for scale, count in ((1.0, 2), (3.0, 4)):
            result.transformer.reset_mock()

            result("a", 32, 32, 2, scale)

            self.assertEqual(result.transformer.call_count, count)

        # NOTE: The block is skipped within the sigmas alone.
        result.skip_sigmas = (0, 0.5)

        result.transformer.reset_mock()

        result("a", 32, 32, 2)

        self.assertEqual([call.kwargs["skip_layers"]
                          for call in result.transformer.call_args_list[1::2]], [(), (22,)])


class Load(helper.Test):
    def test_load(self):
        pipeline.load_stock(self, engine, "transformer")
