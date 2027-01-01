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

from runner.engine import comfy_krea2_turbo as engine


class PipelineClass(helper.Test):
    def test_class(self):
        from diffusers import Krea2Pipeline

        self.assertTrue(issubclass(engine._pipeline_class(), Krea2Pipeline))


class EncodePrompt(helper.Test):
    def test_encode(self):
        cls = engine._pipeline_class()

        pipeline.accepts(self, cls, "encode_prompt")

        pipe = pipeline.bare(cls, text_encoder=mock.Mock())

        embeds = torch.ones(1, 5, 8)

        pipe.text_encoder.encode.return_value = embeds, None

        for values in ({}, {"prompt_embeds": embeds},
                       {"prompt_embeds": embeds, "prompt_embeds_mask": torch.ones(1, 5) > 0}):
            result, mask = pipe.encode_prompt("a", image=["b"], **values)

            self.assertTrue(torch.equal(result, embeds))
            self.assertEqual((tuple(mask.shape), mask.dtype), ((1, 5), torch.bool))

        pipe.text_encoder.encode.assert_called_once_with("a", images=["b"])


class Load(helper.Test):
    def test_load(self):
        backend, files = pipeline.load_comfy(self, engine)

        self.assertEqual(files, ["transformer", "text_encoder", [("user", 0.5)]])

        components = backend.load_pipe_comfy.call_args.args[3]

        self.assertIs(components["vae"], backend.comfy_vae.return_value)
        self.assertEqual((components["is_distilled"], components["patch_size"]), (True, 2))
