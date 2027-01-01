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

import av
import numpy as np

from safetensors.numpy import save_file

import helper

from runner import video


def latents():
    random = np.random.default_rng(0)

    return tuple(random.random(shape, np.float32) for shape in ((1, 4, 2, 8, 8), (1, 4, 20)))


class Case(helper.Test):
    def setUp(self):
        super().setUp()

        self.path = os.path.join(self.folder(), "a.b.mp4")


class SaveLatents(Case):
    def test_paths(self):
        paths = video.save_latents(self.path, latents(), {})

        self.assertEqual(paths, [self.path[:-4] + ".video.latent",
                                 self.path[:-4] + ".audio.latent"])

    def bench(self):
        arrays = latents()

        return lambda: video.save_latents(self.path, arrays, {})


class LoadLatents(Case):
    def test_same(self):
        path = video.save_latents(self.path, latents(), {})[0]

        for saved, loaded in zip(latents(), video.load_latents(path), strict=True):
            np.testing.assert_array_equal(saved, loaded)

    def test_old(self):
        for kind in ("video", "audio"):
            save_file({"latent_tensor": np.ones((2, 2), np.float32)},
                      self.path + ".%s.latent" % kind)

        for loaded in video.load_latents(self.path + ".video.latent"):
            np.testing.assert_allclose(loaded, 1 / 0.18215)

    def test_name(self):
        with self.assertRaises(ValueError):
            video.load_latents(self.path)

    def bench(self):
        path = video.save_latents(self.path, latents(), {})[0]

        return lambda: video.load_latents(path)


class LoadSettings(Case):
    def test_same(self):
        settings = {"prompt": "\u732b\n", "width": "512"}

        for path in video.save_latents(self.path, latents(), settings):
            self.assertEqual(video.load_settings(path), settings)

    def test_none(self):
        save_file({"a": np.zeros(1)}, self.path)

        self.assertIsNone(video.load_settings(self.path))


class Save(Case):
    def save(self, channels=None, **values):
        frames = np.stack([np.asarray(helper.picture(64, 48, seed=seed)) for seed in range(12)])

        # NOTE: A second of sound for half a second of pictures.
        audio = None if channels is None else np.zeros((channels, 48000), np.float32)

        video.save(self.path, frames, 24.0, audio, 48000, **values)

        return av.open(self.path)

    def test_frames(self):
        with self.save() as result:
            self.assertEqual(len(result.streams), 1)

            stream = result.streams.video[0]

            self.assertEqual((stream.codec_context.name, stream.codec_context.pix_fmt,
                              stream.average_rate, stream.width, stream.height),
                             ("h264", "yuv420p", 24, 64, 48))

            self.assertEqual(len(list(result.decode(video=0))), 12)

    def test_audio(self):
        for channels in (1, 2, 6):
            with self.subTest(channels), self.save(channels) as result:
                stream = result.streams.audio[0]

                self.assertEqual((stream.codec_context.name, stream.channels, stream.rate),
                                 ("aac", channels, 48000))

                self.assertAlmostEqual(float(stream.duration * stream.time_base), 0.5, delta=0.05)

    def test_quality(self):
        sizes = []

        for crf in (18, 40):
            self.save(crf=crf).close()

            sizes.append(os.path.getsize(self.path))

        self.assertLess(sizes[1], sizes[0])

    def bench(self):
        frames = np.zeros((4, 64, 64, 3), np.uint8)

        return lambda: video.save(self.path, frames, 24.0)
