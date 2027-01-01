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

from runner.engine import mask


class Run(helper.Test):
    def images(self):
        edit = Image.new("RGB", (128, 128))

        edit.paste("white", (40, 40, 80, 80))

        return helper.save(self.folder(), a=edit, b=Image.new("RGB", (256, 256)))

    def run_mask(self, options="", count=2):
        images = self.images()

        return np.asarray(mask.run(None, {"images": ",".join(images.split(",")[:count]),
                                          "options": options}, self.emit))

    def test_default(self):
        result = self.run_mask()

        self.assertEqual((result.shape, result[60, 60], result[10, 10]), ((128, 128), 255, 0))
        self.assertIn("mask[default cut=24 glow=0]: masked", self.lines[0])

    def test_options(self):
        plain = self.run_mask().mean()

        self.assertGreater(self.run_mask("glow=10").mean(), plain)
        self.assertGreater(self.run_mask("mode=region").mean(), plain)

        self.assertEqual(self.run_mask("cutoff=255").mean(), 0)
        self.assertEqual(self.run_mask("mode=region,fade=20:0:0:0")[60, 0], 0)

    def test_invalid(self):
        for options, count in (("mode=a", 2), ("fade=1:2", 2), ("fade=1:2:3:-4", 2), ("", 1)):
            with self.subTest(options), self.assertRaises(ValueError):
                self.run_mask(options, count)

    def bench(self):
        params = {"images": self.images(), "options": ""}

        return lambda: mask.run(None, params, self.emit)
