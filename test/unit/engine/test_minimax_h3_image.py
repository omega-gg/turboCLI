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

from runner.engine import minimax_h3_image as engine


def pipe():
    parts = [pipeline.Part() for _ in range(5)]

    return engine._pipeline_class()(*parts, diffusers.MiniMaxH3Scheduler())


class PipelineClass(helper.Test):
    def test_class(self):
        self.assertTrue(issubclass(engine._pipeline_class(), diffusers.DiffusionPipeline))


class Init(helper.Test):
    def test_blocks(self):
        result = pipe()

        self.assertNotIn("text_encoder", result._pipe.blocks.sub_blocks)

        self.assertIs(result._pipe.transformer,    result.transformer)
        self.assertIs(result._encode.text_encoder, result.text_encoder)


class FromPretrained(helper.Test):
    def test_parts(self):
        parts = pipeline.check_parts(self, engine._pipeline_class(), {
            name: self.patch(module, "from_pretrained", mock.Mock()) for name, module in (
                ("transformer", diffusers.MiniMaxH3ImageTransformer2DModel),
                ("text_encoder", transformers.Qwen3VLForConditionalGeneration),
                ("tokenizer", transformers.Qwen2TokenizerFast),
                ("processor", transformers.Qwen3VLProcessor),
                ("vae", diffusers.AutoencoderKLMiniMaxH3Image),
                ("scheduler", diffusers.MiniMaxH3Scheduler))})

        self.assertEqual(parts["vae"].call_args.kwargs["subfolder"], "vae_diffusers")


class Bar(helper.Test):
    def test_stop(self):
        pipeline.check_bar(self, pipe())


class EncodePrompt(helper.Test):
    def test_encode(self):
        result = pipe()

        inputs = {value.name for value in result._encode.blocks.inputs}

        result._encode = mock.Mock(return_value={"prompt_embeds": "a", "text_token_tags": "b"})

        self.assertEqual(result.encode_prompt("prompt", ["image"]), ("a", "b"))

        self.assertLessEqual(set(result._encode.call_args.kwargs) - {"output"}, inputs)


class Call(helper.Test):
    def test_blocks(self):
        result = pipe()

        result.encode_prompt = lambda prompt, image, device: ("embeds of " + prompt, "tags")

        made, stopped, values = pipeline.check_modular(self, result, ["image"], prompt="a",
                                                       image=["b"], height=32, width=64)

        self.assertEqual((made.images, stopped.images), (["image"], []))

        self.assertEqual((values["prompt_embeds"], values["text_token_tags"]),
                         ("embeds of a", "tags"))


class Load(helper.Test):
    def test_load(self):
        pipeline.load_stock(self, engine, diffusers.MiniMaxH3ImageTransformer2DModel)
