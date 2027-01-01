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

from runner.engine import comfy_flux2_4b as engine


class PipelineClass(helper.Test):
    def test_class(self):
        from diffusers import Flux2KleinPipeline

        self.assertTrue(issubclass(engine._pipeline_class(), Flux2KleinPipeline))


class EncodePrompt(helper.Test):
    def test_encode(self):
        cls = engine._pipeline_class()

        pipeline.accepts(self, cls, "encode_prompt")

        pipe = pipeline.bare(cls, text_encoder=mock.Mock())

        pipe.text_encoder.encode.return_value = torch.ones(1, 5, 8)

        for values in ({}, {"prompt_embeds": torch.ones(1, 5, 8)}):
            embeds, ids = pipe.encode_prompt("a cat", **values)

            self.assertEqual((tuple(embeds.shape), tuple(ids.shape)), ((1, 5, 8), (1, 5, 4)))

        pipe.text_encoder.encode.assert_called_once_with("a cat")


class Load(helper.Test):
    def test_load(self):
        folder = pipeline.scaffold(self, engine)

        pipeline.flux2_vae(folder, os.path.join(folder, "vae.safetensors"))

        helper.record(folder, transformer="transformer", text_encoder="text_encoder",
                      vae="vae.safetensors")

        backend, files = pipeline.load_comfy(self, engine, folder=folder)

        self.assertEqual(files, ["transformer", "text_encoder", [("user", 0.5)]])

        components = backend.load_pipe_comfy.call_args.args[3]

        self.assertEqual(components["vae"].dtype, torch.float32)
        self.assertTrue(components["is_distilled"])
