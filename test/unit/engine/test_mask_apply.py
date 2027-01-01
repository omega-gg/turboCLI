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

from PIL import Image

import helper

from runner.engine import mask_apply


class Run(helper.Test):
    def run_apply(self, options="", count=3):
        mask = Image.new("L", (64, 64))

        mask.paste(255, (20, 20, 40, 40))

        source = Image.new("RGB", (64, 64), "red")
        cutout = source.copy()

        cutout.putalpha(mask)

        images = helper.save(self.folder(), a=cutout if "trim" in options else source, b=mask,
                             c=Image.new("RGB", (128, 128), "blue"))

        return mask_apply.run(None, {"images": ",".join(images.split(",")[:count]),
                                     "options": options}, self.emit)

    def test_composite(self):
        result = self.run_apply()

        self.assertEqual((result.size, result.getpixel((60, 60)), result.getpixel((5, 5))),
                         ((128, 128), (255, 0, 0), (0, 0, 255)))

        self.assertEqual(self.lines, ["apply[composite]: mask 10%"])

    def test_putalpha(self):
        self.assertEqual(self.run_apply("mode=putalpha", 2).getchannel("A").getbbox(),
                         (20, 20, 40, 40))

    def test_trim(self):
        self.assertEqual(self.run_apply("mode=trim,pad=2", 1).size, (24, 24))
        self.assertEqual(self.lines, ["apply[trim]: 24x24"])

    def test_trim_empty(self):
        self.assertEqual(self.run_apply("mode=trim,speck=5000", 1).size, (64, 64))

        folder = self.folder()

        mask_apply.run(None, {"images": helper.save(folder, a=Image.new("RGBA", (9, 9))),
                              "options": "mode=trim"}, self.emit)

        self.assertEqual(self.lines[1], "apply[trim]: nothing shows")

    def test_invalid(self):
        for options, count in (("mode=a", 3), ("mode=trim", 0), ("", 1), ("", 2)):
            with self.subTest((options, count)), self.assertRaises(ValueError):
                self.run_apply(options, count)

    def bench(self):
        params = {"images": helper.save(self.folder(), a=helper.picture(),
                                        b=helper.picture(mode="L"), c=helper.picture()),
                  "options": ""}

        return lambda: mask_apply.run(None, params, self.emit)
