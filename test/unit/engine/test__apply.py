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

import numpy as np

from PIL import Image, ImageDraw

import helper

from runner.engine import _apply


def cutout(*boxes, size=(256, 256)):
    """A red picture, only its boxes showing."""
    alpha = Image.new("L", size)

    for box in boxes:
        ImageDraw.Draw(alpha).rectangle(box, fill=255)

    image = Image.new("RGBA", size, "red")

    image.putalpha(alpha)

    return image


class Apply(helper.Test):
    def test_composite(self):
        # NOTE: The source and its mask are smaller than the reference, as an edit is.
        mask = Image.new("L", (64, 64))

        ImageDraw.Draw(mask).rectangle((0, 0, 31, 63), fill=255)

        result = _apply.apply(Image.new("RGB", (64, 64), "red"), mask, "composite",
                              Image.new("RGB", (128, 128), "blue"))

        self.assertEqual(result.size, (128, 128))
        self.assertEqual(result.getpixel((10, 64)), (255, 0, 0))
        self.assertEqual(result.getpixel((120, 64)), (0, 0, 255))

    def test_putalpha(self):
        source = Image.new("RGB", (64, 64), "red")

        mask = Image.new("L", (64, 64))

        mask.putpixel((5, 5), 128)

        result = _apply.apply(source, mask, "putalpha")

        self.assertEqual(result.getpixel((5, 5)), (255, 0, 0, 128))
        self.assertEqual(result.getpixel((6, 6)), (255, 255, 255, 0))

        self.assertEqual(source.mode, "RGB")

    def test_putalpha_size(self):
        result = _apply.apply(Image.new("RGB", (64, 64), "red"), Image.new("L", (32, 32), 255),
                              "putalpha")

        self.assertEqual((result.size, result.getpixel((0, 0))), ((64, 64), (255, 0, 0, 255)))

    def bench(self):
        source, mask, reference = (helper.picture(512, 512, mode, seed)
                                   for seed, mode in enumerate(("RGB", "L", "RGB")))

        return lambda: _apply.apply(source, mask, "composite", reference)


class Trim(helper.Test):
    def test_trim(self):
        self.assertEqual(_apply.trim(cutout((100, 90, 119, 99)), 10).size, (40, 30))

    def test_edge(self):
        self.assertEqual(_apply.trim(cutout((0, 0, 19, 9)), 10).size, (30, 20))

    def test_opaque(self):
        self.assertEqual(_apply.trim(Image.new("RGB", (50, 40))).size, (50, 40))

    def test_empty(self):
        result = _apply.trim(cutout())

        self.assertEqual(result.size, (256, 256))
        self.assertEqual(result.getpixel((0, 0)), (255, 255, 255, 0))

    def test_speck(self):
        image = cutout((100, 100, 139, 139), (4, 4, 7, 7))

        self.assertEqual(_apply.trim(image, 0).size, (136, 136))
        self.assertEqual(_apply.trim(image, 0, 64).size, (40, 40))

    def bench(self):
        image = cutout((100, 100, 400, 400), size=(512, 512))

        return lambda: _apply.trim(image)


class Clear(helper.Test):
    def test_clear(self):
        result = np.asarray(_apply._clear(cutout((0, 0, 9, 9), size=(20, 20))))

        self.assertTrue((result[:10, :10] == (255, 0, 0, 255)).all())
        self.assertTrue((result[10:] == (255, 255, 255, 0)).all())

    def bench(self):
        image = helper.picture(512, 512, "RGBA")

        return lambda: _apply._clear(image)


class SpeckBox(helper.Test):
    def test_box(self):
        shown = cutout((100, 100, 139, 139), (4, 4, 7, 7)).getchannel("A")

        self.assertEqual(_apply._speck_box(shown, 64), (100, 100, 140, 140))

    def test_none(self):
        self.assertIsNone(_apply._speck_box(cutout((4, 4, 7, 7)).getchannel("A"), 64))

    def bench(self):
        shown = cutout((100, 100, 300, 300), size=(512, 512)).getchannel("A")

        return lambda: _apply._speck_box(shown, 64)
