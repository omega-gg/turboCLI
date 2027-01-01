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

from runner import transfer


class Levels(helper.Test):
    def test_levels(self):
        for color, levels in (((0, 0, 0), (0, 0, 0)), ((255, 255, 255), (100, 0, 0)),
                              ((255, 0, 0), (53.2, 80.1, 67.2))):
            with self.subTest(color):
                rows = transfer._levels(Image.new("RGB", (4, 2), color))

                self.assertEqual(rows.shape, (8, 3))

                np.testing.assert_allclose(rows, [levels] * 8, atol=0.3)

    def bench(self):
        image = helper.picture(512, 512)

        return lambda: transfer._levels(image)


class Statistics(helper.Test):
    def test_plain(self):
        mean, spread = transfer._statistics(Image.new("L", (1, 2000), 255))

        np.testing.assert_allclose(mean, (100, 0, 0), atol=0.3)

        # NOTE: Never 0, the grade divides by it.
        self.assertTrue((spread > 0).all())

    def bench(self):
        image = helper.picture(1024, 1024)

        return lambda: transfer._statistics(image)


class Run(helper.Test):
    def distance(self, image, reference):
        return abs(transfer._statistics(image)[0] - transfer._statistics(reference)[0]).sum()

    def test_strength(self):
        image     = helper.picture()
        reference = helper.picture(300, 200, seed=1).point(lambda v: 40 + v // 3)

        distances = [self.distance(transfer.run(image, reference, self.emit, strength), reference)
                     for strength in (0.01, 0.5, None)]

        self.assertEqual(distances, sorted(distances, reverse=True))
        self.assertLess(distances[2], distances[0] / 4)

        self.assertIn("strength 1", self.lines[2])

    def test_alpha(self):
        image = helper.picture(mode="RGBA")

        result = transfer.run(image, helper.picture(seed=1), self.emit)

        self.assertEqual(result.mode, "RGBA")
        self.assertEqual(result.getchannel("A").tobytes(), image.getchannel("A").tobytes())

    def test_over(self):
        with self.assertRaises(ValueError):
            transfer.run(helper.picture(), helper.picture(), self.emit, 1.5)

    def bench(self):
        image, reference = helper.picture(512, 512), helper.picture(512, 512, seed=1)

        return lambda: transfer.run(image, reference, self.emit)
