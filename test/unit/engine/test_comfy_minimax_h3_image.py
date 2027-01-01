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

import torch

import helper

from engine import pipeline

from runner.engine import comfy_minimax_h3_image as engine


def pipe():
    vae, encoder = mock.Mock(), mock.Mock()

    vae.decode.side_effect = lambda latents, return_dict: (
        torch.full((1, 3, 1, latents.shape[3] * 16, latents.shape[4] * 16), 0.5),)

    encoder.encode.return_value = torch.ones(1, 5, 8), "tags"

    transformer = pipeline.transformer()

    transformer.extra_conds.return_value = {"context": "conds"}

    return engine._pipeline_class()(transformer, encoder, pipeline.Scheduler(), vae)


class PipelineClass(helper.Test):
    def test_class(self):
        from diffusers import DiffusionPipeline

        self.assertTrue(issubclass(engine._pipeline_class(), DiffusionPipeline))


class Init(helper.Test):
    def test_components(self):
        self.assertEqual(set(pipe().components), {"transformer", "text_encoder", "scheduler",
                                                  "vae"})


class EncodePrompt(helper.Test):
    def test_encode(self):
        result = pipe()

        context, tags = result.encode_prompt("a", ["b"])

        self.assertEqual((tuple(context.shape), tags), ((1, 5, 8), "tags"))

        result.text_encoder.encode.assert_called_once_with("a", ["b"])


class Decode(helper.Test):
    def test_levels(self):
        image = pipe()._decode(torch.zeros(1, 24, 1, 2, 4))[0]

        self.assertEqual((image.size, image.getpixel((0, 0))), ((64, 32), (127, 127, 127)))


class Call(helper.Test):
    def test_loop(self):
        for values, image, match in (({}, (), False),
                                     ({"image": ["b"], "reference": "match"}, ["b"], True)):
            result = pipe()

            images = pipeline.check_loop(self, result, prompt="a", height=32, width=64,
                                         **values).images

            self.assertEqual([image.size for image in images], [(64, 32)])
            self.assertEqual(result.scheduler.seed, 7)

            result.transformer.edit.assert_called_with(image, result.vae, match=match)

            self.assertEqual(result.transformer.call_args.kwargs["context"], "conds")


class Load(helper.Test):
    def test_load(self):
        backend, files = pipeline.load_comfy(self, engine)

        self.assertEqual(files, ["transformer", "text_encoder", [("user", 0.5)]])

        self.assertEqual(backend.comfy_sampler.call_args.args[:3],
                         ("minimax_h3_image", "euler", "simple"))
