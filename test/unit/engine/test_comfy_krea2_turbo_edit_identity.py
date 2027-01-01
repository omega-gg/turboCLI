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

from runner.engine import comfy_krea2_turbo_edit_identity as engine


class PipelineClass(helper.Test):
    def test_class(self):
        from diffusers import Krea2Pipeline

        self.assertTrue(issubclass(engine._pipeline_class(1, "a"), Krea2Pipeline))


class Call(helper.Test):
    def setUp(self):
        super().setUp()

        from diffusers import Krea2Pipeline

        self.parent = pipeline.parent_call(self, Krea2Pipeline)

        self.pipe = pipeline.bare(engine._pipeline_class(3.0, "left"), vae="vae",
                                  text_encoder=mock.Mock(), transformer=mock.MagicMock())

        self.pipe.text_encoder.encode.return_value = torch.ones(1, 5, 8), None

    def test_text(self):
        self.pipe("a", height=64, width=64, num_inference_steps=2)

        self.assertEqual(self.parent.call_args.kwargs["prompt"], "a")
        self.pipe.transformer.edit.assert_not_called()

    def test_edit(self):
        self.pipe("a", ["b", "c"], height=64, width=32, num_inference_steps=2)

        self.pipe.transformer.edit.assert_called_once_with(["b", "c"], "vae", 64, 32, [1.0, 3.0],
                                                           ["aligned", "left"])

        self.assertEqual(tuple(self.parent.call_args.kwargs["prompt_embeds_mask"].shape), (1, 5))

    def test_references(self):
        self.pipe("a", ["b"] * 20, height=64, width=64)

        self.assertEqual(len(self.pipe.transformer.edit.call_args.args[0]),
                         engine.MAX_REFERENCES)


class Load(helper.Test):
    def test_load(self):
        files = pipeline.load_comfy(self, engine)[1]

        self.assertEqual(files, ["transformer", "text_encoder", [("lora", 1.0), ("user", 0.5)]])
