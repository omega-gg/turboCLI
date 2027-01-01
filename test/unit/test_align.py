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

import cv2
import numpy as np

from PIL import Image

import helper

from runner import align


def gray(image):
    return np.asarray(image.convert("L"), np.float32)


def edges(width=512, height=512, seed=0):
    return align._edges(gray(helper.picture(width, height, seed=seed)))


def drifted(image, zoom=1.0, x=0.0, y=0.0):
    """The image zoomed and shifted, as an engine gives it back."""
    return Image.fromarray(cv2.warpAffine(np.asarray(image), np.float32([[zoom, 0, x],
                                                                         [0, zoom, y]]),
                                          image.size, flags=cv2.INTER_LANCZOS4,
                                          borderMode=cv2.BORDER_REPLICATE), image.mode)


class Edges(helper.Test):
    def test_plain(self):
        self.assertEqual(align._edges(np.full((64, 64), 9, np.float32)).max(), 0)

    def test_light(self):
        pixels = gray(helper.picture())

        np.testing.assert_allclose(align._edges(pixels * 0.5), align._edges(pixels), atol=0.01)

    def bench(self):
        pixels = gray(helper.picture(512, 512))

        return lambda: align._edges(pixels)


class Tiles(helper.Test):
    def test_shift(self):
        reference = edges()

        points, shifts = align._tiles(reference, np.roll(reference, (2, 3), (0, 1)))

        self.assertGreater(len(points), 100)

        np.testing.assert_allclose(np.median(shifts, 0), (3, 2), atol=0.1)

    def test_plain(self):
        points, shifts = align._tiles(np.zeros((128, 128), np.float32), edges(128, 128))

        self.assertEqual((len(points), len(shifts)), (0, 0))

    def bench(self):
        reference = edges(256, 256)

        return lambda: align._tiles(reference, reference)


class Warp(helper.Test):
    def test_same(self):
        pixels = gray(helper.picture())

        np.testing.assert_array_equal(align._warp(pixels, 1, 1, 0, 0, cv2.INTER_LINEAR), pixels)

    def test_shift(self):
        pixels = gray(helper.picture())

        warped = align._warp(pixels, 1, 1, 5, 0, cv2.INTER_LINEAR)

        np.testing.assert_allclose(warped[:, :-5], pixels[:, 5:], atol=1e-3)

        # NOTE: The edge is repeated.
        np.testing.assert_allclose(warped[:, -1], pixels[:, -1], atol=1e-3)

    def bench(self):
        pixels = np.asarray(helper.picture(512, 512), np.float32)

        return lambda: align._warp(pixels, 1.01, 1.01, 2, 2, cv2.INTER_LANCZOS4)


class Lines(helper.Test):
    def points(self, count):
        points = np.random.default_rng(0).uniform(0, 512, (count, 2))

        return points, points * (0.01, 0.02) + (3, 4), np.ones(count, bool)

    def test_lines(self):
        x, y = align._lines(*self.points(50))

        np.testing.assert_allclose(x, (0.01, 3))
        np.testing.assert_allclose(y, (0.02, 4))

    def test_few(self):
        self.assertIsNone(align._lines(*self.points(align.MIN_TILES - 1)))

    def bench(self):
        points = self.points(200)

        return lambda: align._lines(*points)


class Fit(helper.Test):
    def fit(self, image, other):
        result = gray(other)

        return align._fit(align._edges(gray(image)), result, align._edges(result))

    def test_drift(self):
        image = helper.picture(512, 512)

        fit = self.fit(image, drifted(image, 1.01, 4, -2))

        np.testing.assert_allclose(fit, (1.01, 1.01, 4, -2), atol=0.2)
        np.testing.assert_allclose(fit[:2], (1.01, 1.01), atol=0.001)

    def test_plain(self):
        self.assertIsNone(self.fit(Image.new("RGB", (256, 256)), helper.picture()))

    def test_lost(self):
        # NOTE: Tiles that match once, then too few after the first round.
        tiles = align._tiles(edges(), edges())

        rounds = iter([tiles, tuple(part[:5] for part in tiles)])

        self.patch(align, "_tiles", lambda reference, result: next(rounds))

        self.assertIsNone(self.fit(helper.picture(512, 512), helper.picture(512, 512)))

    def test_scattered(self):
        # NOTE: The tiles kept agree less and less, until too few are left.
        line = (0.0, 0.0), (0.0, 0.0)

        lines = iter([line, line, line, None])

        self.patch(align, "_lines", lambda points, shifts, keep: next(lines))

        self.assertIsNone(self.fit(helper.picture(512, 512), helper.picture(512, 512)))

    def bench(self):
        image = helper.picture(256, 256)

        reference, result = align._edges(gray(image)), gray(drifted(image, 1.01))

        found = align._edges(result)

        return lambda: align._fit(reference, result, found)


class Offset(helper.Test):
    def test_offset(self):
        reference = edges()

        self.assertAlmostEqual(align._offset(reference, np.roll(reference, 4, 1)), 4, delta=0.1)

    def test_plain(self):
        self.assertEqual(align._offset(np.zeros((128, 128), np.float32), edges(128, 128)),
                         float("inf"))

    def bench(self):
        reference = edges(256, 256)

        return lambda: align._offset(reference, reference)


class Run(helper.Test):
    def check(self, image, reference, line, limit=None):
        """The result, its line checked. Only an alignment makes another image."""
        result = align.run(image, reference, self.emit, limit)

        self.assertEqual(len(self.lines), 1)
        self.assertIn(line, self.lines[0])

        self.assertEqual(result is image, line != "px, aligned")

        return result

    def test_modes(self):
        for mode in ("RGB", "RGBA", "L", "LA"):
            with self.subTest(mode):
                self.lines.clear()

                reference = helper.picture(512, 512).convert(mode)

                image = drifted(reference, 1.01, 2, 2)

                result = self.check(image, reference, "px, aligned")

                def difference(other):
                    return abs(np.asarray(other, int) - np.asarray(reference, int)).mean()

                self.assertEqual(result.mode, mode)
                self.assertLess(difference(result), difference(image) / 4)

    def test_large(self):
        # NOTE: Measured on a smaller copy, applied to the whole image.
        reference = helper.picture(1600, 1200)

        result = self.check(drifted(reference, 1.01), reference, "px, aligned")

        self.assertEqual(result.size, reference.size)

    def test_reference_size(self):
        reference = helper.picture(512, 512)

        self.check(drifted(reference, 1.01), reference.resize((1024, 1024)), "px, aligned")

    def test_palette(self):
        self.check(helper.picture(mode="P"), helper.picture(), "P images are not aligned")

    def test_shape(self):
        self.check(helper.picture(512, 512), helper.picture(512, 256), "another shape")

    def test_small(self):
        self.check(helper.picture(200, 200), helper.picture(200, 200), "too small")

    def test_plain(self):
        self.check(Image.new("RGB", (512, 512)), helper.picture(512, 512), "too few edges")

    def test_same(self):
        self.check(helper.picture(512, 512), helper.picture(512, 512), "under 0.75 px")

    def test_over(self):
        reference = helper.picture(512, 512)

        self.check(drifted(reference, 1.02), reference, "over 1%, left as is", 1)

    def test_unexplained(self):
        self.patch(align, "_offset", lambda reference, result: 2.0)

        reference = helper.picture(512, 512)

        self.check(drifted(reference, 1.01), reference, "does not explain the change")

    def bench(self):
        reference = helper.picture(512, 512)

        image = drifted(reference, 1.01, 2, 2)

        return lambda: align.run(image, reference, self.emit)
