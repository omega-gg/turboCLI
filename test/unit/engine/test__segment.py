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

from PIL import Image

import helper

from runner.engine import _segment


class PickDevice(helper.Test):
    def test_missing(self):
        import torch

        self.patch(torch.cuda, "is_available", lambda: False)
        self.patch(torch.backends.mps, "is_available", lambda: False)

        for name in ("cuda", "mps", "cpu"):
            self.assertEqual(_segment.pick_device(name), "cpu")

    def test_cuda(self):
        helper.device(self, "cuda")

        self.assertEqual(_segment.pick_device("cuda"), "cuda")

    def test_mps(self):
        helper.device(self, "mps")

        self.assertEqual(_segment.pick_device("mps"), "mps")


class BirefnetAlpha(helper.Test):
    def alpha(self, device):
        """The matte of a model that finds what is bright, and the type it ran with."""
        import torch

        from transformers import AutoModelForImageSegmentation

        types = []

        class Net(torch.nn.Module):
            def forward(self, x):
                types.append(x.dtype)

                return [None, x.mean(1, keepdim=True) * 100]

        self.patch(AutoModelForImageSegmentation, "from_pretrained", lambda *_, **__: Net())

        image = Image.new("RGB", (64, 32), "black")

        image.paste("white", (0, 0, 32, 32))

        return _segment.birefnet_alpha(image, device, "model"), types[0]

    def test_cpu(self):
        import torch

        alpha, dtype = self.alpha("cpu")

        self.assertEqual((alpha.shape, dtype), ((32, 64), torch.float32))

        np.testing.assert_array_equal(alpha[:, [0, 20, 40, 63]], [[1, 1, 0, 0]] * 32)

    def test_cuda(self):
        import torch

        helper.device(self, "cuda")

        self.assertEqual(self.alpha("cuda")[1], torch.float16)


class InspyrenetAlpha(helper.Test):
    def test_device(self):
        import transparent_background

        for device, name in (("cuda", "cuda:0"), ("mps", "mps"), ("cpu", "cpu")):
            remover = self.patch(transparent_background, "Remover", mock.Mock())

            remover.return_value.process.return_value = Image.new("RGBA", (4, 2), (9, 9, 9, 51))

            alpha = _segment.inspyrenet_alpha("image", device, "ckpt")

            np.testing.assert_allclose(alpha, np.full((2, 4), 0.2))

            remover.assert_called_once_with(mode="base", ckpt="ckpt", device=name)


def shadow():
    """A scene with a shadow, the same without it, and no subject."""
    plate = Image.new("RGB", (64, 64), (200, 200, 200))
    image = plate.copy()

    image.paste((100, 100, 100), (10, 10, 30, 30))

    return image, plate, np.zeros((64, 64), np.float32)


class PlateShadow(helper.Test):
    def test_shadow(self):
        result = _segment._plate_shadow(*shadow(), 12)

        self.assertAlmostEqual(result[20, 20], _segment.SHAD_MAX, delta=0.01)
        self.assertEqual(result[50, 50], 0)

    def test_subject(self):
        image, plate, subject = shadow()

        self.assertEqual(_segment._plate_shadow(image, plate, subject + 1, 12).max(), 0)

    def test_cutoff(self):
        self.assertEqual(_segment._plate_shadow(*shadow(), 110).max(), 0)

    def bench(self):
        image, plate = helper.picture(512, 512), helper.picture(512, 512, seed=1)

        subject = np.zeros((512, 512), np.float32)

        return lambda: _segment._plate_shadow(image, plate, subject, 12)


class BuildMatte(helper.Test):
    def test_subject(self):
        matte = _segment.build_matte(None, np.float32([[0, 0.5, 1]]), None, 12)

        self.assertEqual((matte.mode, list(matte.tobytes())), ("L", [0, 127, 255]))

    def test_plate(self):
        image, plate, subject = shadow()

        subject[40:] = 1

        matte = _segment.build_matte(image, subject, plate.resize((32, 32)), 12)

        self.assertEqual([matte.getpixel(point) for point in ((50, 20), (5, 50))], [0, 255])
        self.assertAlmostEqual(matte.getpixel((20, 20)), 178, delta=2)

    def bench(self):
        alpha = np.ones((1024, 1024), np.float32)

        return lambda: _segment.build_matte(None, alpha, None, 12)
