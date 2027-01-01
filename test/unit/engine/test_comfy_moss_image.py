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
from engine.test_moss_image import install, pipe

from runner.engine import comfy_moss_image as engine


def sampler():
    return mock.Mock(percent_to_sigma=lambda percent: 1 - percent)


def moss(test, mode="text-to-image"):
    return engine._pipeline_class(install(test), mode, sampler())


class PipelineClass(helper.Test):
    def test_templates(self):
        for mode in engine.MODES:
            cls = moss(self, mode)

            low, high = cls.skip_sigmas

            self.assertLess(low, high)
            self.assertEqual(cls.negative_prompt, engine.TEMPLATE[mode]["negative"])


class EncodePrompt(helper.Test):
    def test_encode(self):
        encoder = mock.Mock()

        encoder.encode.return_value = torch.ones(1, 5, 8)

        result = pipeline.bare(moss(self), text_encoder=encoder).encode_prompt("a")

        self.assertEqual((tuple(result[0].shape), result[1]), ((1, 5, 8), None))


class Decode(helper.Test):
    def test_decode(self):
        result = pipe(moss(self))

        self.assertEqual(result._decode(torch.zeros(1, 16, 2, 4))[0].size, (32, 16))


class BeforeSampling(helper.Test):
    def test_conds(self):
        transformer = mock.Mock()

        pipeline.bare(moss(self), transformer=transformer)._before_sampling("cpu")

        transformer.extra_conds.assert_called_once_with("cpu")


class Call(helper.Test):
    def test_loop(self):
        for values in ({}, {"image": ["b"]}):
            result = pipe(moss(self))

            result.text_encoder.encode.return_value = torch.ones(1, 5, 8)

            images = pipeline.check_loop(self, result, prompt="a", height=32, width=64,
                                         **values).images

            self.assertEqual([image.size for image in images], [(64 // 2, 32 // 2)])
            self.assertEqual(result.scheduler.seed, 7)

            self.assertEqual(result.transformer.edit.called, bool(values))


class ExtraKey(helper.Test):
    def test_mode(self):
        self.assertEqual(engine.extra_key({"mode": "a"}), ("a",))


class Load(helper.Test):
    def test_modes(self):
        for mode, loras in (("text-to-image", []), ("image-to-image", [("lora", 1.0)])):
            self.patch(engine, "_pipeline_class", mock.Mock())

            files = pipeline.load_comfy(self, engine, {"mode": mode})[1]

            self.assertEqual(files, ["transformer", "text_encoder", loras + [("user", 0.5)]])
