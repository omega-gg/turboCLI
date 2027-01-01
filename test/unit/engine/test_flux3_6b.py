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

import diffusers
import transformers

import helper

from engine import pipeline

from runner.engine import flux3_6b as engine


def pipe():
    return engine._pipeline_class()(pipeline.Part(), pipeline.Part(), mock.Mock(),
                                    pipeline.Part())


class PipelineClass(helper.Test):
    def test_class(self):
        self.assertTrue(issubclass(engine._pipeline_class(), diffusers.DiffusionPipeline))


class Init(helper.Test):
    def test_blocks(self):
        result = pipe()

        # NOTE: The prompt is encoded apart, where the offloader and the cache see it.
        self.assertNotIn("text_encoder", result._pipe.blocks.sub_blocks)

        self.assertIs(result._pipe.transformer, result.transformer)


class Scheduler(helper.Test):
    def test_scheduler(self):
        # NOTE: The previews hook it.
        self.assertTrue(hasattr(pipe().scheduler, "step"))


class FromPretrained(helper.Test):
    def test_parts(self):
        pipeline.check_parts(self, engine._pipeline_class(), {
            name: self.patch(module, "from_pretrained", mock.Mock()) for name, module in (
                ("transformer", diffusers.Flux3Transformer2DModel),
                ("text_encoder", transformers.Qwen3VLForConditionalGeneration),
                ("tokenizer", transformers.Qwen3VLProcessor),
                ("vae", diffusers.AutoencoderKLFlux2))})


class EncodePrompt(helper.Test):
    def test_encode(self):
        from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep

        encode = mock.create_autospec(Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds)

        self.patch(Flux3TextEncoderStep, "_get_qwen3_vl_prompt_embeds", encode)

        result = pipe()

        self.assertIs(result.encode_prompt("a"), encode.return_value)

        self.assertEqual(encode.call_args.args, (result.text_encoder, result.tokenizer, "a"))


class Bar(helper.Test):
    def test_stop(self):
        pipeline.check_bar(self, pipe())


class Call(helper.Test):
    def test_blocks(self):
        result = pipe()

        result.encode_prompt = lambda prompt, device: "embeds of " + prompt

        made, stopped, values = pipeline.check_modular(self, result, ["image"], prompt="a",
                                                       image=["b"], height=32, width=64)

        self.assertEqual((made.images, stopped.images), (["image"], []))

        self.assertEqual((values["prompt_embeds"], values["image"], values["height"]),
                         ("embeds of a", ["b"], 32))


class Load(helper.Test):
    def test_load(self):
        pipeline.load_stock(self, engine, diffusers.Flux3Transformer2DModel)
