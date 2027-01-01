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

from PIL import Image

import helper

from runner import color


def rows(seed=0):
    return color._pixels(helper.picture(seed=seed), "RGB", (128, 128))


def moved(image, levels):
    return image.point(lambda v: v + levels)


def soft(mode="RGB"):
    """A picture with room for its levels to move."""
    return helper.picture(mode=mode).point(lambda v: 60 + v // 2)


class Pixels(helper.Test):
    def test_rows(self):
        image = Image.new("RGB", (64, 32), (10, 20, 30))

        pixels = color._pixels(image, "RGB", (16, 8))

        self.assertEqual(pixels.shape, (128, 3))
        self.assertTrue((pixels == (10, 20, 30)).all())

    def test_gray(self):
        self.assertEqual(color._pixels(helper.picture(), "L", (16, 8)).shape, (128, 1))

    def bench(self):
        image = helper.picture(1024, 1024)

        return lambda: color._pixels(image, "RGB", (256, 256))


class Same(helper.Test):
    def test_same(self):
        self.assertAlmostEqual(color._same(rows(), rows() * 0.5 + 20), 1)

    def test_other(self):
        self.assertLess(color._same(rows(), rows(1)), color.MIN_SAME)

    def bench(self):
        source, target = rows(), rows(1)

        return lambda: color._same(source, target)


class Fit(helper.Test):
    def test_shift(self):
        source = rows()

        tables = color._fit(source, source + 10, np.ones(len(source), bool))

        np.testing.assert_allclose(tables, [np.minimum(np.arange(256) + 10.0, 255)] * 3)

    def test_rises(self):
        source = rows()

        tables = color._fit(source, 255 - source, np.ones(len(source), bool))

        self.assertTrue((np.diff(tables) >= -1e-9).all())

    def test_few(self):
        source = np.full((50, 1), 100.0)

        tables = color._fit(source, source + 10, np.ones(50, bool))

        np.testing.assert_array_equal(tables, [np.arange(256)])

    def bench(self):
        source = rows()
        keep   = np.ones(len(source), bool)

        return lambda: color._fit(source, source + 10, keep)


class Run(helper.Test):
    def check(self, image, reference, line, limit=None):
        """The result, its line checked. Only a match makes another image."""
        result = color.run(image, reference, self.emit, limit)

        self.assertEqual(len(self.lines), 1)
        self.assertIn(line, self.lines[0])

        if line != ", matched":
            self.assertIs(result, image)

        return result

    def test_modes(self):
        for mode in ("RGB", "RGBA", "L", "LA"):
            with self.subTest(mode):
                self.lines.clear()

                image  = soft(mode)
                result = self.check(image, moved(image.convert("RGB"), 8), ", matched")

                self.assertEqual(result.mode, mode)

                difference = np.asarray(result, int) - np.asarray(image, int)

                if mode in ("RGBA", "LA"):
                    self.assertTrue((difference[..., -1] == 0).all())

                    difference = difference[..., :-1]

                self.assertLessEqual(abs(difference - 8).max(), 1)

    def test_size(self):
        image = soft()

        result = self.check(image, moved(image, 8).resize((100, 100)), ", matched")

        self.assertEqual(result.size, image.size)

    def test_palette(self):
        self.check(soft().convert("P"), soft(), "P images are not matched")

    def test_other(self):
        self.check(helper.picture(), helper.picture(seed=1), "another picture")

    def test_changed(self):
        self.check(soft(), moved(soft(), 60), "nothing is left")

    def test_over(self):
        self.check(soft(), moved(soft(), 20), "over 16 levels")

    def test_limit(self):
        self.check(soft(), moved(soft(), 20), ", matched", 30)

    def test_under(self):
        self.check(soft(), soft(), "under 1 level")

    def bench(self):
        image = helper.picture(1024, 1024).point(lambda v: 60 + v // 2)

        reference = moved(image, 8)

        return lambda: color.run(image, reference, self.emit)
