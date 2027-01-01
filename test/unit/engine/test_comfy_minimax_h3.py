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

import numpy as np
import torch

from PIL import Image

import helper

from engine import pipeline

from runner.engine import comfy_minimax_h3 as engine

# A video of 5 frames, the shortest, at 64x32: its latents.
DURATION = 0.2

SHAPES = (1, 24, 2, 2, 4), (1, 32, 2, 8)


def pipe(upscaler=None):
    vae, audio_vae, encoder = mock.Mock(), mock.Mock(audio_sample_rate=48000), mock.Mock()

    vae.encode.side_effect = lambda x: mock.Mock(latent_dist=mock.Mock(mode=lambda: x.mean()))

    vae.decode.side_effect = lambda latents, return_dict: (torch.full((1, 3, 5, 32, 64), 0.5),)

    audio_vae.decode.side_effect = lambda latents, return_dict: (torch.full((1, 2, 100), 0.5),)

    encoder.encode.return_value = torch.ones(1, 5, 8), "tags"

    transformer = pipeline.transformer()

    transformer.audio_scale = 2.0

    transformer.extra_conds.return_value = {}
    transformer.reference_to_video.return_value = "items", "refs"

    return engine._pipeline_class()(transformer, encoder, pipeline.Scheduler(), vae, audio_vae,
                                    upscaler)


def take(video=SHAPES[0], audio=SHAPES[1]):
    return np.ones(video, np.float32), np.ones(audio, np.float32)


class Frames(helper.Test):
    def test_grid(self):
        for duration, count in ((0, 5), (0.2, 5), (0.25, 22), (1, 39), (5, 124)):
            self.assertEqual(engine.frames(duration), count)
            self.assertEqual(count % 17, 5)


class Scale(helper.Test):
    def test_crop(self):
        # NOTE: Red, green and blue thirds, along the longest side.
        image = Image.new("RGB", (90, 30), "red")

        image.paste("lime", (30, 0, 60, 30))
        image.paste("blue", (60, 0, 90, 30))

        for source, turn in ((image, None), (image.rotate(-90, expand=True), True)):
            result = engine._scale(source, 32, 32, "center")

            self.assertEqual(result.size, (32, 32))
            self.assertEqual(len(result.getcolors()), 1)

        self.assertEqual(engine._scale(image, 32, 32, "disabled").getpixel((1, 16)), (255, 0, 0))

        square = image.crop((0, 0, 30, 30))

        self.assertEqual(engine._scale(square, 30, 30, "center").tobytes(), square.tobytes())

    def bench(self):
        image = helper.picture(512, 256)

        return lambda: engine._scale(image, 256, 256, "center")


class PipelineClass(helper.Test):
    def test_class(self):
        from diffusers import DiffusionPipeline

        self.assertTrue(issubclass(engine._pipeline_class(), DiffusionPipeline))


class Init(helper.Test):
    def test_components(self):
        result = pipe("upscaler")

        self.assertEqual(set(result.components), {"transformer", "text_encoder", "scheduler",
                                                  "vae", "audio_vae"})

        self.assertEqual(result.upscaler, "upscaler")


class EncodePrompt(helper.Test):
    def test_encode(self):
        result = pipe()

        context, tags = result.encode_prompt("a", ["b"], items="c")

        self.assertEqual((tuple(context.shape), tags), ((1, 5, 8), "tags"))

        result.text_encoder.encode.assert_called_once_with("a", ["b"], "c")


class Keyframe(helper.Test):
    def test_levels(self):
        frame = pipe()._keyframe(Image.new("RGB", (10, 10), "red"), 64, 32, "disabled")

        self.assertEqual(tuple(frame.shape), (1, 32, 64, 3))
        self.assertEqual(frame[0, 0, 0].tolist(), [1, 0, 0])

    def bench(self):
        result, image = pipe(), helper.picture(512, 256)

        return lambda: result._keyframe(image, 256, 256, "center")


class PrepareLatents(helper.Test):
    def test_order(self):
        latents = pipe().prepare_latents([(1, 2, 3), (1, 4)], 7, "cpu")

        generator = torch.Generator().manual_seed(7)

        video, audio = (torch.randn(shape, generator=generator) for shape in ((1, 2, 3), (1, 4)))

        self.assertEqual(tuple(latents.shape), (1, 1, 10))

        self.assertTrue(torch.equal(latents[0, 0], torch.cat([video.flatten(), audio.flatten()])))


class Pack(helper.Test):
    def test_pack(self):
        # NOTE: Within the pipeline's class, it is reached through prepare_latents.
        self.assertEqual(tuple(pipe().prepare_latents(SHAPES, 1, "cpu").shape),
                         (1, 1, 24 * 2 * 2 * 4 + 32 * 2 * 8))


class Call(helper.Test):
    def test_attention(self):
        result = pipe()

        result._generate = mock.Mock()

        self.assertIs(result("a", attention="cudnn", width=64), result._generate.return_value)

        result.transformer.attention.assert_called_once_with("cudnn")
        result._generate.assert_called_once_with("a", width=64)


class Generate(helper.Test):
    def generate(self, result, **values):
        """A take of two steps, by this pipeline."""
        return result(**{"prompt": "a", "height": 32, "width": 64, "duration": DURATION,
                         "num_inference_steps": 2, "generator": torch.Generator().manual_seed(7),
                         **values})

    def keyframes(self, result):
        return result.transformer.extra_conds.call_args.args[2]

    def test_loop(self):
        result = pipe()

        video = pipeline.check_loop(self, result, "videos", prompt="a", height=32, width=64,
                                    duration=DURATION)

        self.assertEqual(video.videos[0].shape, (5, 32, 64, 3))
        self.assertEqual((video.audio[0].shape, video.audio[1]), ((2, 100), 48000))
        self.assertEqual((video.fps, video.seed, video.latents), (24, 7, None))

        self.assertEqual(tuple(result.vae.decode.call_args.args[0].shape), SHAPES[0])
        self.assertEqual(tuple(result.audio_vae.decode.call_args.args[0].shape), SHAPES[1])

    def test_length(self):
        result = pipe()

        self.generate(result, duration=1)

        self.assertEqual(result.vae.decode.call_args.args[0].shape[2], 12)

    def test_grid(self):
        with self.assertRaisesRegex(ValueError, "32 pixel grid"):
            self.generate(pipe(), width=48)

    def test_options(self):
        result = pipe()

        video = self.generate(result, scheduler="beta", latent="save")

        self.assertEqual(result.scheduler.scheduler, "beta")
        self.assertEqual(tuple(latent.shape for latent in video.latents), SHAPES)

        # NOTE: The engine's own, for the next one.
        self.generate(result)

        self.assertEqual(result.scheduler.scheduler, "simple")

    def test_frames(self):
        result = pipe()

        image = Image.new("RGB", (64, 32))

        self.generate(result, image=[image, image])

        self.assertEqual([frame["resolved_frame_index"] for frame in self.keyframes(result)],
                         [0, 4])

        # NOTE: Black, for the VAE.
        self.assertEqual(self.keyframes(result)[0]["latent"].item(), -1)

        self.assertEqual(len(result.text_encoder.encode.call_args.args[1]), 2)

        self.generate(result, image=[None, image])

        self.assertEqual([frame["resolved_frame_index"] for frame in self.keyframes(result)], [4])

    def test_references(self):
        result = pipe()

        self.generate(result, references=["b"], image=[None, "last"], ref_image_size="full")

        transformer = result.transformer

        transformer.reference_to_video.assert_called_once_with(
            ["b"], result.vae, result.audio_vae, 64, 32, 5, "full")

        self.assertEqual(result.text_encoder.encode.call_args.args[2], "items")
        self.assertEqual(transformer.extra_conds.call_args.args[-1], "refs")

        self.assertEqual(transformer.add_guide.call_args.args[2], -1)
        self.assertEqual(transformer.add_guide.call_args.kwargs["image"], "last")

    def test_guide(self):
        result = pipe()

        self.generate(result, guide=("a.wav", 0.5))

        call = result.transformer.add_guide.call_args

        self.assertEqual((call.args[2], call.kwargs["audio"]), (12, "a.wav"))

    def test_take(self):
        result = pipe()

        video = self.generate(result, take=take(), latent="save")

        self.assertAlmostEqual(result.scheduler.denoise, engine.REFINE_DENOISE)

        # NOTE: The sound is the take's.
        self.assertEqual(video.latents[1].min(), 1)

        self.generate(result, take=take(), denoise="0.2")

        self.assertEqual(result.scheduler.denoise, 0.2)

    def test_take_decode(self):
        result = pipe()

        video = self.generate(result, take=take(), denoise="0", latent="save")

        result.transformer.assert_not_called()

        self.assertEqual(video.latents[0].min(), 1)

    def test_take_size(self):
        upscaler = mock.Mock(return_value=torch.ones(SHAPES[0]))

        self.generate(pipe(upscaler), take=take((1, 24, 2, 1, 2)))

        self.assertEqual(upscaler.call_args.args[1:], (64, 32))

        with self.assertRaisesRegex(ValueError, "do not match"):
            self.generate(pipe(upscaler), take=take(audio=(1, 32, 2, 9)))

    def test_source(self):
        # NOTE: A video without its take: its own sound stays, or none when it has none.
        sound = {"waveform": torch.ones(1, 2, 50), "sample_rate": 44100}

        for audio, soundtrack, rate in ((torch.ones(1, 32, 2, 5), sound, 44100),
                                        (torch.ones(1, 32, 2, 9), sound, 44100),
                                        (None, None, None)):
            result = pipe()

            result.transformer.encode_video.return_value = (torch.ones(SHAPES[0]), audio,
                                                            soundtrack)

            video = self.generate(result, source="a.mp4")

            self.assertEqual(video.audio and video.audio[1], rate)

            result.transformer.encode_video.assert_called_once_with("a.mp4", result.vae, 5,
                                                                    result.audio_vae)

            result.audio_vae.decode.assert_not_called()

    def test_source_take(self):
        result = pipe()

        result.transformer.encode_video.return_value = torch.ones(SHAPES[0]), None, None

        self.generate(result, source="a.mp4", take=take())

        self.assertIsNone(result.transformer.encode_video.call_args.args[3])

        result.audio_vae.decode.assert_called_once()


class Decode(helper.Test):
    def test_loud(self):
        result = pipe()

        # NOTE: A loud sound is brought down, a quiet one stays.
        for level, peak in ((0.1, 0.1), (10.0, 0.2)):
            result.audio_vae.decode.side_effect = lambda latents, return_dict: (
                torch.tensor([level, -level] * 500).reshape(1, 2, 500),)

            audio = result._decode(torch.zeros(1), torch.zeros(1), 1, None).audio[0]

            self.assertAlmostEqual(abs(audio).max(), peak, delta=0.01)

    def bench(self):
        result = pipe()

        result.audio_vae.decode.side_effect = lambda latents, return_dict: (
            torch.ones(1, 2, 48000),)

        return lambda: result._decode(torch.zeros(1), torch.zeros(1), 1, None)


class Load(helper.Test):
    def test_workflows(self):
        for images, name, scheduler in (("", "transformer", "simple"),
                                        ("image=a.png", "transformer_ref", "beta")):
            backend = mock.Mock()

            folder = pipeline.scaffold(self, engine)

            params = {"engine": "a", "mode": "reference-to-video", "images": images}

            engine.load(pipeline.context(backend, folder), params, "bfloat16", "beta")

            call = backend.load_pipe_comfy.call_args

            self.assertTrue(call.args[1]["file"].endswith(name))
            self.assertEqual(call.args[2]["dtype"], torch.bfloat16)
            self.assertNotIn("upscaler", call.args[3])

            self.assertEqual(backend.comfy_sampler.call_args.args[2], scheduler)

    def test_upscaler(self):
        params = {"engine": "a", "mode": "reference-to-video", "images": ""}

        files = {component["role"]: component["role"] for component in engine.COMFY["components"]}

        folder = self.folder()

        helper.record(folder, **files, upscaler="upscaler")

        backend, files = pipeline.load_comfy(self, engine, params, folder)

        self.assertEqual(files, ["transformer", "text_encoder", [("user", 0.5)]])

        backend.comfy_latent_upscaler.assert_called_once()
