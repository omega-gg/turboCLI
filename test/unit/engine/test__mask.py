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

from runner.engine import _mask


def scene(box=None, size=(256, 256), color="white"):
    """A plain picture, a rectangle drawn on it."""
    image = Image.new("RGB", size, (40, 60, 80))

    if box:
        ImageDraw.Draw(image).rectangle(box, fill=color)

    return image


BOX = (100, 100, 149, 149)


class DiffMask(helper.Test):
    def mask(self, edit, dilate=0, feather=0, glow=0):
        return np.asarray(_mask._diff_mask(edit, scene(), 24, dilate, feather, glow))

    def test_same(self):
        self.assertEqual(self.mask(scene(), 5, 3, 8).max(), 0)

    def test_change(self):
        mask = self.mask(scene(BOX))

        self.assertTrue((mask[100:150, 100:150] == 255).all())
        self.assertEqual((mask > 0).sum(), 2500)

    def test_hole(self):
        edit = scene(BOX)

        edit.putpixel((120, 120), (40, 60, 80))

        self.assertEqual(self.mask(edit)[120, 120], 255)

    def test_speck(self):
        self.assertEqual(self.mask(scene((10, 10, 10, 10))).max(), 0)

    def test_dilate(self):
        # NOTE: An even one goes up to the next odd one, the filter takes no other.
        for dilate, side in ((5, 54), (4, 54)):
            self.assertEqual((self.mask(scene(BOX), dilate) > 0).sum(), side * side)

    def test_feather(self):
        edge = self.mask(scene(BOX), feather=3)[125, 90:110].astype(int)

        self.assertTrue((np.diff(edge) >= 0).all())
        self.assertGreater(len(set(edge)), 5)

    def test_glow(self):
        plain, glow = self.mask(scene(BOX)), self.mask(scene(BOX), glow=16)

        self.assertTrue((glow >= plain).all())
        self.assertGreater(glow[125, 90], 0)

    def bench(self):
        edit, reference = helper.picture(), helper.picture(seed=1)

        return lambda: _mask._diff_mask(edit, reference, 24, 5, 3, 8)


class BlobBoxes(helper.Test):
    def boxes(self, *boxes, min_area=1):
        mask = Image.new("L", (64, 64))

        for box in boxes:
            ImageDraw.Draw(mask).rectangle(box, fill=255)

        return _mask._blob_boxes(mask, min_area)

    def test_boxes(self):
        boxes = [(0, 0, 9, 4), (20, 30, 25, 63)]

        self.assertEqual(self.boxes(*boxes), boxes)

    def test_corner(self):
        # NOTE: Two blobs that only touch by a corner are two blobs.
        self.assertEqual(len(self.boxes((0, 0, 4, 4), (5, 5, 9, 9))), 2)

    def test_area(self):
        self.assertEqual(self.boxes((0, 0, 1, 1), (20, 20, 29, 29), min_area=5),
                         [(20, 20, 29, 29)])

    def test_empty(self):
        self.assertEqual(self.boxes(), [])

    def bench(self):
        mask = Image.new("L", (128, 128))

        ImageDraw.Draw(mask).ellipse((20, 20, 100, 100), fill=255)

        return lambda: _mask._blob_boxes(mask, 400)


class FadeEdges(helper.Test):
    def fade(self, sides, size=(100, 80)):
        return np.asarray(_mask._fade_edges(Image.new("L", size, 255), sides)).astype(int)

    def test_none(self):
        self.assertEqual(self.fade((0, 0, 0, 0)).min(), 255)

    def test_sides(self):
        for index, line in enumerate((lambda m: m[40, :], lambda m: m[:, 50],
                                      lambda m: m[40, ::-1], lambda m: m[::-1, 50])):
            sides = [0] * 4

            sides[index] = 10

            with self.subTest(sides):
                mask = self.fade(sides)

                self.assertEqual(list(line(mask)[:11]), [int(25.5 * i) for i in range(11)])
                self.assertEqual(line(mask)[-1], 255)

    def test_small(self):
        # NOTE: A quarter of each side at most.
        self.assertEqual(self.fade((99, 99, 99, 99), (16, 16))[4:12, 4:12].min(), 255)

    def bench(self):
        mask = Image.new("L", (512, 512), 255)

        return lambda: _mask._fade_edges(mask, (32, 32, 32, 32))


class RegionMask(helper.Test):
    def mask(self, edit, feather=0):
        return _mask._region_mask(edit, scene(), 24, 10, feather, 400)

    def test_box(self):
        self.assertEqual(self.mask(scene(BOX)).getbbox(), (90, 90, 160, 160))

    def test_small(self):
        self.assertIsNone(self.mask(scene((10, 10, 20, 20))).getbbox())

    def test_feather(self):
        left = self.mask(scene(BOX), 5).getbbox()[0]

        self.assertLess(left, 90)

    def bench(self):
        edit, reference = scene(BOX), scene()

        return lambda: _mask._region_mask(edit, reference, 24, 60, 18, 400)


class BuildMask(helper.Test):
    def test_modes(self):
        edit = scene(BOX)

        areas = [np.count_nonzero(_mask.build_mask(scene(), edit, mode, 24))
                 for mode in ("default", "region")]

        self.assertGreater(areas[0], 2500)
        self.assertGreater(areas[1], areas[0])

    def test_size(self):
        mask = _mask.build_mask(scene(size=(512, 512)), scene(), "default", 24)

        self.assertEqual((mask.size, mask.getbbox()), ((256, 256), None))

    def test_fade(self):
        mask = _mask.build_mask(scene(), scene(color="white", box=(0, 0, 255, 255)), "default",
                                24, fade=(20, 0, 0, 0))

        self.assertEqual((mask.getpixel((0, 99)), mask.getpixel((99, 99))), (0, 255))

    def bench(self):
        edit, reference = helper.picture(), helper.picture(seed=1)

        return lambda: _mask.build_mask(reference, edit, "default", 24, 8, (16, 16, 16, 16))
