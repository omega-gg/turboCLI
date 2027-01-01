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

import sys

import helper

from runner import color
from runner.engine import adjust


class Limit(helper.Test):
    def test_limit(self):
        for value, limit in (("", None), ("3", 3.0), ("0.5", 0.5)):
            self.assertEqual(adjust._limit("align", value), limit)

    def test_invalid(self):
        for value in ("a", "0", "-1", "nan"):
            with self.subTest(value), self.assertRaisesRegex(ValueError, "align=" + value):
                adjust._limit("align", value)


class Parse(helper.Test):
    def test_order(self):
        self.assertEqual(adjust.parse({"transfer": "0.5", "color": "", "align": "2", "a": "b"}),
                         [("align", 2.0), ("color", None), ("transfer", 0.5)])


class Step(helper.Test):
    def test_step(self):
        # NOTE: The one asked alone is imported.
        for name in ("align", "transfer"):
            sys.modules.pop("runner." + name, None)

        adjust.step("color", helper.picture(), helper.picture(), None, self.emit)

        self.assertIn("color:", self.lines[0])
        self.assertNotIn("runner.align", sys.modules)


class Run(helper.Test):
    def run_image(self, options, image, reference=None):
        images = helper.save(self.folder(), a=image, b=reference or helper.picture(300, 300))

        return adjust.run(None, {"images": images, "options": options}, self.emit)

    def test_steps(self):
        self.run_image("transfer,color=5,align", helper.picture(300, 300))

        self.assertEqual([line.split(":")[0] for line in self.lines],
                         ["align", "color", "transfer"])

    def test_limit(self):
        steps = []

        self.patch(color, "run", lambda image, reference, emit, limit: steps.append(limit))

        self.run_image("color=5", helper.picture())

        self.assertEqual(steps, [5.0])

    def test_palette(self):
        image = helper.picture().convert("P")

        self.assertEqual(self.run_image("color", image).mode, "RGB")

        image.info["transparency"] = 0

        self.assertEqual(self.run_image("color", image).mode, "RGBA")

    def test_invalid(self):
        for params in ({}, {"images": "a"}, {"images": "a,b"}, {"images": "a,b", "options": "c"}):
            with self.subTest(params), self.assertRaises(ValueError):
                adjust.run(None, params, self.emit)

    def bench(self):
        params = {"images": helper.save(self.folder(), a=helper.picture(), b=helper.picture()),
                  "options": "align,color,transfer"}

        return lambda: adjust.run(None, params, self.emit)
