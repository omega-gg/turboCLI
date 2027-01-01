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

from runner.engine import comfy_qwen_image_2_1 as engine


class Load(helper.Test):
    def setUp(self):
        super().setUp()

        from transformers import Qwen3VLProcessor

        self.patch(Qwen3VLProcessor, "from_pretrained", mock.Mock())

    def test_load(self):
        backend, files = pipeline.load_comfy(self, engine)

        self.assertEqual(files, ["transformer", "text_encoder", [("user", 0.5)]])

        config = backend.load_pipe_comfy.call_args.args[3]["scheduler"].config

        self.assertEqual((config.base_shift, config.max_shift, config.shift_terminal),
                         (0.69, 0.69, None))

    def pipe(self, **values):
        backend = pipeline.load_comfy(self, engine)[0]

        return pipeline.bare(backend.load_pipe_comfy.call_args.args[0], **values)


class Call(Load):
    def test_load(self):
        from diffusers import QwenImage21Pipeline

        call = pipeline.parent_call(self, QwenImage21Pipeline)

        pipe = self.pipe()

        # NOTE: The side it works at, a multiple of a small image's own.
        for width, height, side in ((1024, 1024, 1024), (256, 1024, 512), (256, 256, 512)):
            pipe(prompt="a", width=width, height=height)

            self.assertEqual(call.call_args.kwargs["output_resolution"], side)


class EncodePrompt(Load):
    def test_load(self):
        encoder = mock.Mock()

        pipe = self.pipe(text_encoder=encoder)

        pipeline.accepts(self, type(pipe).__mro__[1], "encode_prompt")

        embeds, mask, pad = torch.ones(1, 5, 8), torch.ones(1, 5), torch.zeros(1, 5)

        encoder.encode.return_value = embeds, None, pad

        self.assertEqual([value is None for value in pipe.encode_prompt("a", ["b"])],
                         [False, True, False])

        encoder.encode.assert_called_once_with("a", images=["b"])

        result = pipe.encode_prompt("a", prompt_embeds=embeds, prompt_embeds_mask=mask,
                                    image_pad_mask=pad)

        self.assertTrue(torch.equal(result[1], mask))
