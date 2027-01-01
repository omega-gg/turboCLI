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

from types import SimpleNamespace
from unittest import mock

import torch

import helper

from engine import pipeline

from runner.engine import comfy_qwen_image_edit_2511 as engine


def pipe():
    """The pipeline on models that leave the noise as it is, which decodes to gray."""
    vae = mock.Mock(config=SimpleNamespace(latents_mean=[0.0] * 16, latents_std=[1.0] * 16))

    vae.decode.side_effect = lambda latents, return_dict: (
        torch.zeros(1, 3, 1, latents.shape[3] * 8, latents.shape[4] * 8),)

    encoder = mock.Mock()

    encoder.encode.return_value = torch.ones(1, 5, 8), None

    return engine._pipeline_class()(pipeline.transformer(), encoder, pipeline.Scheduler(), vae)


class PipelineClass(helper.Test):
    def test_class(self):
        from diffusers import DiffusionPipeline

        self.assertTrue(issubclass(engine._pipeline_class(), DiffusionPipeline))


class Init(helper.Test):
    def test_components(self):
        self.assertEqual(set(pipe().components), {"transformer", "text_encoder", "scheduler",
                                                  "vae"})


class EncodePrompt(helper.Test):
    def test_mask(self):
        result = pipe()

        self.assertIsNone(result.encode_prompt("a")[1])

        result.text_encoder.encode.return_value = torch.ones(1, 5, 8), torch.ones(1, 5)

        self.assertEqual(tuple(result.encode_prompt("a", ["b"])[1].shape), (1, 5))

        result.text_encoder.encode.assert_called_with("a", ["b"])


class Decode(helper.Test):
    def test_levels(self):
        result = pipe()

        result.vae.config.latents_mean = [3.0] * 16
        result.vae.decode.side_effect = None

        # NOTE: -1 is black, 1 white, past them cut, and a level between two goes down.
        values = torch.tensor([-2, -1, 0, 1]).float().reshape(1, 1, 1, 1, 4).expand(1, 3, 1, 1, 4)

        result.vae.decode.return_value = (values,)

        image = result._decode(torch.zeros(1, 4, 64), 32, 32)[0]

        self.assertEqual([image.getpixel((x, 0))[0] for x in range(4)], [0, 0, 127, 255])

        latents = result.vae.decode.call_args.args[0]

        self.assertEqual((tuple(latents.shape), latents.mean().item()), ((1, 16, 1, 4, 4), 3))

    def bench(self):
        result = pipe()

        result.vae.decode.side_effect = None
        result.vae.decode.return_value = (torch.zeros(1, 3, 1, 256, 256),)

        return lambda: result._decode(torch.zeros(1, 256, 64), 256, 256)


class Call(helper.Test):
    def test_loop(self):
        result = pipe()

        images = pipeline.check_loop(self, result, prompt="a", image=["b"], height=32,
                                     width=64).images

        self.assertEqual([image.size for image in images], [(64, 32)])

        self.assertEqual(result.scheduler.seed, 7)

        result.transformer.edit.assert_called_with(["b"], result.vae)

        # NOTE: The noise is the seed's, as ComfyUI draws it.
        noise = torch.randn((1, 16, 4, 8), generator=torch.Generator().manual_seed(7))

        self.assertTrue(torch.equal(result.vae.decode.call_args.args[0][:, :, 0], noise))


class Load(helper.Test):
    def test_load(self):
        folder = pipeline.scaffold(self, engine)

        backend, files = pipeline.load_comfy(self, engine, folder=folder)

        self.assertEqual(files, ["transformer", "text_encoder", [("user", 0.5)]])

        backend.comfy_sampler.assert_called_once_with("qwen_image", "euler", "simple", shift=3.1)

        # NOTE: The engine's own LoRA first, for the one that declares it.
        helper.record(folder, transformer="a", text_encoder="b", vae="c", lora="d")

        self.assertEqual(pipeline.load_comfy(self, engine, folder=folder)[1],
                         ["a", "b", [("d", 1.0), ("user", 0.5)]])
