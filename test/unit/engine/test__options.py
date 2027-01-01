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

import helper

from runner.engine import _options


class ParseOptions(helper.Test):
    def test_options(self):
        for spec, options in (("", {}), (" , =3,", {}), ("align", {"align": ""}),
                              (" cutoff = 40 , mode=region", {"cutoff": "40", "mode": "region"}),
                              ("a=b=c", {"a": "b=c"}), ("a=1,a=2", {"a": "2"})):
            with self.subTest(spec):
                self.assertEqual(_options.parse_options(spec), options)

    def bench(self):
        return lambda: _options.parse_options("cutoff=40,mode=region,align,glow=12")


class Allowed(helper.Test):
    def test_allowed(self):
        for values, value, result in ((("a", "b"), "a", True), (("a", "b"), "c", False),
                                      ((), "a", False), ((0.0, 1.0), "0.5", True),
                                      ((0.0, 1.0), "1", True), ((0.0, 1.0), "1.1", False),
                                      ((0.0, 1.0), "nan", False), ((0.0, 1.0), "a", False)):
            with self.subTest((values, value)):
                self.assertEqual(_options.allowed(values, value), result)


class Describe(helper.Test):
    def test_describe(self):
        for values, text in ((("a", "b"), "a|b"), ((0.0, 1.5), "0-1.5"), ((), "")):
            with self.subTest(values):
                self.assertEqual(_options.describe(values), text)


class ParseReferences(helper.Test):
    def test_references(self):
        for spec, expected in (
                ("", {}),
                ("a.png", {"frames": ["a.png", None]}),
                ("a.png, b.png", {"frames": ["a.png", "b.png"]}),
                ("last=b.png", {"frames": [None, "b.png"]}),
                ("C:/a=1/b.png", {"frames": ["C:/a=1/b.png", None]}),
                ("image=a.png,audio=b.wav,video=c.mp4", {"references": [
                    ("image", "a.png"), ("audio", "b.wav"), ("video", "c.mp4")]}),
                ("guide=a@b.wav@3.5", {"guide": ("a@b.wav", 3.5)}),
                ("latent=a.latent,source=b.mp4", {"latent": "a.latent", "source": "b.mp4"})):
            with self.subTest(spec):
                self.assertEqual(_options.parse_references(spec), {
                    "frames": [None, None], "references": [], "guide": None, "latent": None,
                    "source": None, **expected})

    def test_invalid(self):
        for spec in ("a.png,b.png,c.png", "first=a.png,first=b.png", "a.png,first=b.png",
                     "guide=a.wav", "guide=a.wav@x", "latent=a,latent=b", "source=a,source=b"):
            with self.subTest(spec), self.assertRaises(ValueError):
                _options.parse_references(spec)

    def bench(self):
        return lambda: _options.parse_references("first=a.png,image=b.png,guide=c.wav@3.5")
