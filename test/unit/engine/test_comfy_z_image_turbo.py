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

from runner.engine import comfy_z_image_turbo as engine


class PipelineClass(helper.Test):
    def test_class(self):
        from diffusers import ZImagePipeline

        self.assertTrue(issubclass(engine._pipeline_class(), ZImagePipeline))


class EncodePrompt(helper.Test):
    def test_encode(self):
        cls = engine._pipeline_class()

        pipeline.accepts(self, cls, "_encode_prompt")

        pipe = pipeline.bare(cls, text_encoder=mock.Mock())

        pipe.text_encoder.encode.return_value = torch.ones(1, 5, 8)

        for prompt, count in (("a", 1), (["a", "b"], 2)):
            self.assertEqual([tuple(embeds.shape) for embeds in pipe._encode_prompt(prompt)],
                             [(5, 8)] * count)

        self.assertEqual(pipe._encode_prompt("a", prompt_embeds="b"), "b")


class Load(helper.Test):
    def test_load(self):
        from diffusers import AutoencoderKL

        vae = self.patch(AutoencoderKL, "from_single_file", mock.Mock())

        backend, files = pipeline.load_comfy(self, engine)

        self.assertEqual(files, ["transformer", "text_encoder", [("user", 0.5)]])

        self.assertIs(backend.load_pipe_comfy.call_args.args[3]["vae"], vae.return_value)
