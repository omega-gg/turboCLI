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

from types import SimpleNamespace

import numpy as np

from PIL import Image

import helper

from runner.engine import esrgan_upscale as esrgan


class Model:
    """A model that enlarges by repeating each pixel, so its tiles must join without a trace."""

    scale         = 4
    supports_half = True

    def __init__(self, fail=()):
        import torch

        self.dtype = torch.float32
        self.model = torch.nn.Identity()
        self.calls = []
        self.fail  = list(fail)

    def __call__(self, x):
        import torch

        self.calls.append(tuple(x.shape[2:]))

        if self.fail and self.fail.pop(0):
            raise torch.OutOfMemoryError

        return x.repeat_interleave(4, 2).repeat_interleave(4, 3)

    def to(self, device):
        return self

    def eval(self):
        return self

    def half(self):
        import torch

        self.dtype = torch.float16


def enlarged(image):
    return image.resize((image.width * 4, image.height * 4), Image.NEAREST)


class Weights(helper.Test):
    def test_stock(self):
        folder = self.folder()

        self.assertEqual(esrgan.weights(folder), os.path.join(folder, "RealESRGAN_x4plus.pth"))

    def test_comfy(self):
        folder = self.folder()

        helper.record(folder, upscaler="a.pth")

        self.assertEqual(esrgan.weights(folder), os.path.join(folder, "a.pth"))


class Load(helper.Test):
    def setUp(self):
        super().setUp()

        import spandrel

        self.patch(esrgan, "_resident", None)
        self.patch(spandrel, "ImageModelDescriptor", Model)

        self.loads = []

        def load(loader, file):
            self.loads.append(file)

            return Model() if file != "other" else object()

        self.patch(spandrel.ModelLoader, "load_from_file", load)

    def test_resident(self):
        model = esrgan._load("a", "cpu")

        self.assertIs(esrgan._load("a", "cpu"), model)
        self.assertIsNot(esrgan._load("b", "cpu"), model)

        self.assertEqual(self.loads, ["a", "b"])

    def test_half(self):
        import torch

        self.assertEqual(esrgan._load("a", "cpu").dtype,  torch.float32)
        self.assertEqual(esrgan._load("a", "cuda").dtype, torch.float16)

    def test_other(self):
        with self.assertRaisesRegex(ValueError, "other is not a single image model"):
            esrgan._load("other", "cpu")


class Starts(helper.Test):
    def test_starts(self):
        for size, starts in ((100, [0]), (512, [0]), (513, [0, 1]), (992, [0, 480]),
                             (1000, [0, 480, 488])):
            with self.subTest(size):
                self.assertEqual(esrgan._starts(size, 512, 480), starts)


class Ramp(helper.Test):
    def test_ramp(self):
        self.assertEqual(esrgan._ramp(8, 2, "cpu").tolist(), [0.5, 1, 1, 1, 1, 1, 1, 0.5])

    def test_short(self):
        ramp = esrgan._ramp(3, 8, "cpu")

        self.assertTrue((ramp > 0).all())

    def bench(self):
        return lambda: esrgan._ramp(2048, 128, "cpu")


class Tiled(helper.Test):
    def test_tiles(self):
        import torch

        x = torch.rand(1, 3, 150, 90)

        model = Model()

        result = esrgan._tiled(model, x, 64, "cpu", self.emit)

        self.assertGreater(len(model.calls), 4)
        self.assertEqual(len(self.lines), len(model.calls))
        self.assertIn("100%|step", self.lines[-1])

        torch.testing.assert_close(result, Model()(x)[0], atol=1e-5, rtol=0)

    def bench(self):
        import torch

        x = torch.zeros(1, 3, 128, 128)

        return lambda: esrgan._tiled(Model(), x, 64, "cpu", self.emit)


class Upscale(helper.Test):
    def upscale(self, size, renderer="cpu", fail=()):
        """The result of a picture of that size enlarged by 4, and the model's calls."""
        self.image = helper.picture(600, 300)

        model = Model(fail)

        self.patch(esrgan, "_load", lambda file, device: model)

        return esrgan._upscale(self.image, size, renderer, "a", self.emit), model.calls

    def test_exact(self):
        result = self.upscale((2400, 1200))[0]

        self.assertEqual(result.tobytes(), enlarged(self.image).tobytes())

    def test_size(self):
        self.assertEqual(self.upscale((1000, 500))[0].size, (1000, 500))

    def test_memory(self):
        result, calls = self.upscale((2400, 1200), fail=(True, True))

        self.assertEqual([call[1] for call in calls[:3]], [512, 256, 128])
        self.assertEqual(result.tobytes(), enlarged(self.image).tobytes())

    def test_memory_gpu(self):
        # NOTE: On a GPU, the result goes to the cpu before the tiles get smaller.
        helper.device(self, "cuda")

        calls = self.upscale((2400, 1200), "cuda", (True, True))[1]

        self.assertEqual([call[1] for call in calls[:3]], [512, 512, 256])

    def test_memory_full(self):
        import torch

        with self.assertRaises(torch.OutOfMemoryError):
            self.upscale((2400, 1200), fail=[True] * 9)

    def bench(self):
        image, model = helper.picture(128, 128), Model()

        self.patch(esrgan, "_load", lambda file, device: model)

        return lambda: esrgan._upscale(image, (512, 512), "cpu", "a", self.emit)


class Run(helper.Test):
    def run_image(self, image):
        self.patch(esrgan, "_load", lambda file, device: Model())

        folder = self.folder()

        return esrgan.run(SimpleNamespace(renderer="cpu", model=folder),
                          {"images": helper.save(folder, a=image), "width": "512",
                           "height": "256"}, self.emit)

    def test_run(self):
        image = helper.picture(128, 64)

        self.assertEqual(self.run_image(image).tobytes(), enlarged(image).tobytes())

    def test_alpha(self):
        result = self.run_image(helper.picture(128, 64, "RGBA"))

        self.assertEqual((result.mode, result.size), ("RGBA", (512, 256)))
        self.assertGreater(len(np.unique(result.getchannel("A"))), 50)
