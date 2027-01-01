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
import numpy as np
import torch
import transformers

from PIL import Image

import helper

from engine import pipeline

from runner.engine import minimax_h3 as engine


def pipe(ref=False):
    parts = [pipeline.Part() for _ in range(6)]

    return engine._pipeline_class(ref)(*parts, diffusers.MiniMaxH3Scheduler(),
                                       diffusers.MiniMaxH3Scheduler())


class ExtraKey(helper.Test):
    def test_workflow(self):
        for mode, images, ref in (("text-to-video", "", False),
                                  ("reference-to-video", "first=a.png", False),
                                  ("reference-to-video", "image=a.png", True)):
            self.assertEqual(engine.extra_key({"mode": mode, "images": images}), (ref,))


class Check(helper.Test):
    def test_check(self):
        for images in ("", "a.png,b.png", "image=a.png,audio=b.wav"):
            engine.check({"images": images})

        for images in ("guide=a.wav@1", "video=a.mp4", "first=a.png,image=b.png"):
            with self.subTest(images), self.assertRaises(ValueError):
                engine.check({"images": images})


class PipelineClass(helper.Test):
    def test_folder(self):
        for ref, folder in ((False, "transformer"), (True, "transformer_ref")):
            self.assertEqual(engine._pipeline_class(ref).transformer_folder, folder)


class Init(helper.Test):
    def test_blocks(self):
        for ref in (False, True):
            result = pipe(ref)

            self.assertNotIn("text_encoder", result._pipe.blocks.sub_blocks)

            self.assertIs(getattr(result._pipe, result.transformer_folder), result.transformer)
            self.assertIs(result._encode.text_encoder, result.text_encoder)


class FromPretrained(helper.Test):
    def test_parts(self):
        parts = pipeline.check_parts(self, engine._pipeline_class(True), {
            name: self.patch(module, "from_pretrained", mock.Mock()) for name, module in (
                ("transformer", diffusers.MiniMaxH3Transformer3DModel),
                ("text_encoder", transformers.Qwen3VLForConditionalGeneration),
                ("tokenizer", transformers.Qwen2TokenizerFast),
                ("processor", transformers.Qwen3VLProcessor),
                ("vae", diffusers.AutoencoderKLMiniMaxH3),
                ("audio_vae", diffusers.AutoencoderKLMiniMaxH3Audio),
                ("scheduler", diffusers.MiniMaxH3Scheduler))})

        self.assertEqual([call.kwargs["subfolder"] for call in parts["scheduler"].call_args_list],
                         ["scheduler", "audio_scheduler"])


class Bar(helper.Test):
    def test_stop(self):
        pipeline.check_bar(self, pipe())


class Inputs(helper.Test):
    def test_frames(self):
        cls = engine._pipeline_class()

        for image, first, last in ((None, None, None), (["a"], "a", None), (["a", "b"], "a", "b")):
            self.assertEqual(cls._inputs(image, ()), {"image": first, "last_image": last})

    def test_references(self):
        from diffusers.modular_pipelines.minimax_h3 import references

        audio = self.patch(references.MiniMaxH3AudioReference, "from_file", mock.Mock())

        picture = Image.new("RGB", (64, 64))

        result = engine._pipeline_class()._inputs(None, [picture, "a.wav"])["references"]

        self.assertIs(result[0].image, picture)
        self.assertIs(result[1], audio.return_value)


class EncodePrompt(helper.Test):
    def test_encode(self):
        result = pipe()

        names = {value.name for value in result._encode.blocks.inputs}

        result._encode = mock.Mock(return_value={"prompt_embeds": "a", "text_token_tags": "b"})

        self.assertEqual(result.encode_prompt("a", {"image": 1, "last_image": 2}, 32, 64, 5),
                         ("a", "b"))

        self.assertLessEqual(set(result._encode.call_args.kwargs) - {"output"}, names)


class Call(helper.Test):
    def test_blocks(self):
        result = pipe()

        result.encode_prompt = lambda prompt, *args, device: ("embeds", "tags")

        # NOTE: The levels are in [0, 1], those past them cut.
        videos = np.float32([-1, 0, 0.5, 2]).reshape(1, 1, 1, 4, 1).repeat(3, 4)

        outputs = {"videos": videos, "audio": torch.zeros(1, 2, 8), "sampling_rate": 48000}

        made, stopped, values = pipeline.check_modular(self, result, outputs, prompt="a",
                                                       height=32, width=64, duration=2)

        self.assertEqual((stopped.videos, stopped.audio), ([], None))

        self.assertEqual(made.videos[0][0, 0, :, 0].tolist(), [0, 0, 127, 255])
        self.assertEqual((made.audio[0].shape, made.audio[1], made.fps), ((2, 8), 48000,
                                                                          engine.FPS))

        self.assertEqual(values["num_frames"], 2 * engine.FPS)


class Load(helper.Test):
    def test_load(self):
        pipeline.load_stock(self, engine, diffusers.MiniMaxH3Transformer3DModel,
                            {"mode": "reference-to-video", "images": "image=a.png"})

        engine._pipeline_class.assert_called_with(True)
