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

from unittest import mock

import numpy as np
import torch

from PIL import Image

import helper

from engine import pipeline

from runner.engine import comfy_seedvr2_3b_upscale as engine


def pipe():
    """The pipeline on a VAE that keeps the pixels."""
    vae = mock.Mock()

    vae.encode.side_effect = lambda x: mock.Mock(
        latent_dist=mock.Mock(mode=lambda: x.expand(1, 3, 1, *x.shape[3:])))

    vae.decode.side_effect = lambda latents, return_dict: (latents.clone(),)

    return engine._pipeline_class()(pipeline.transformer(), pipeline.Scheduler(), vae)


class PipelineClass(helper.Test):
    def test_class(self):
        from diffusers import DiffusionPipeline

        self.assertTrue(issubclass(engine._pipeline_class(), DiffusionPipeline))


class Init(helper.Test):
    def test_components(self):
        self.assertEqual(set(pipe().components), {"transformer", "scheduler", "vae"})


class Encode(helper.Test):
    def test_padding(self):
        latent = pipe()._encode(Image.new("RGBA", (10, 10), "white"), 40, 24, "cpu")

        height, width = latent.shape[3:]

        self.assertEqual((height % engine.GRID, width % engine.GRID), (0, 0))

        self.assertTrue((latent[..., :24, :40] == 1).all())

        # NOTE: The padding is black.
        self.assertTrue((latent[..., 24:, :] == -1).all())

    def bench(self):
        result, image = pipe(), helper.picture()

        return lambda: result._encode(image, 512, 512, "cpu")


class Decode(helper.Test):
    def test_crop(self):
        image = helper.picture(40, 24)

        result = pipe()

        latent = result._encode(image, 40, 24, "cpu")

        decoded = np.asarray(result._decode(latent, 40, 24)[0], int)

        # NOTE: The levels are cut, not rounded, as ComfyUI's are.
        self.assertLessEqual(abs(decoded - np.asarray(image, int)).max(), 1)

    def bench(self):
        result = pipe()

        latent = result._encode(helper.picture(), 256, 256, "cpu")

        return lambda: result._decode(latent, 256, 256)


class PrepareLatents(helper.Test):
    def test_seed(self):
        latents = [pipe().prepare_latents((1, 2), seed, "cpu") for seed in (1, 1, 2)]

        self.assertTrue(torch.equal(latents[0], latents[1]))
        self.assertFalse(torch.equal(latents[0], latents[2]))


class Call(helper.Test):
    def test_loop(self):
        result = pipe()

        images = pipeline.check_loop(self, result, image=[helper.picture()], height=32,
                                     width=64).images

        self.assertEqual([image.size for image in images], [(64, 32)])
        self.assertEqual(result.scheduler.seed, 7)

        # NOTE: The picture is the condition, with a mask of 1.
        condition = result.transformer.call_args.args[2]

        self.assertTrue((condition[:, -1] == 1).all())
        self.assertEqual(condition.shape[1], 4)


class Load(helper.Test):
    def test_load(self):
        backend, files = pipeline.load_comfy(self, engine)

        self.assertEqual(files, ["transformer", None, [("user", 0.5)]])

        self.assertEqual(backend.comfy_sampler.call_args.args[:3], ("seedvr2", "euler", "simple"))
