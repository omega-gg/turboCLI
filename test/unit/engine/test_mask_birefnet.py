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

from types import SimpleNamespace

import numpy as np

from PIL import Image

import helper

from runner.engine import _segment, mask_birefnet


class Run(helper.Test):
    engine = mask_birefnet
    matte  = "birefnet_alpha"
    model  = "folder"

    def run_matte(self, count, options=""):
        """The matte of an image whose left half is the subject, its right half in a shadow."""
        alpha = np.zeros((32, 64), np.float32)

        alpha[:, :32] = 1

        self.models = []

        def matte(image, device, model):
            self.models.append((image.mode, device, model))

            return alpha

        self.patch(_segment, self.matte, matte)

        images = helper.save(self.folder(), a=Image.new("RGB", (64, 32), (90, 90, 90)),
                             b=Image.new("RGB", (64, 32), (200, 200, 200)))

        return self.engine.run(SimpleNamespace(renderer="cpu", model="folder"),
                               {"images": ",".join(images.split(",")[:count]),
                                "options": options}, self.emit)

    def test_subject(self):
        result = self.run_matte(1)

        self.assertEqual((result.getpixel((9, 9)), result.getpixel((50, 9))), (255, 0))
        self.assertEqual(self.models, [("RGB", "cpu", self.model)])
        self.assertIn("alpha 50%", self.lines[0])

    def test_plate(self):
        self.assertGreater(self.run_matte(2).getpixel((50, 9)), 100)

        # NOTE: A high cutoff leaves the shadow out.
        self.assertEqual(self.run_matte(2, "cutoff=200").getpixel((50, 9)), 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.run_matte(0)
