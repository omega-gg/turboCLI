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

import helper

from runner.engine import _inherit


class Resolve(helper.Test):
    def test_chain(self):
        # NOTE: The variants come first, a base is resolved before what builds on it.
        engines = {"c": SimpleNamespace(BASE="b", MODES=("c",)),
                   "b": SimpleNamespace(BASE="a", CFG="b"),
                   "a": SimpleNamespace(ID="a", CFG="a", MODES=("a",), LORAS=["a"], other=1)}

        _inherit.resolve(engines)

        self.assertEqual(vars(engines["c"]), {"BASE": "b", "MODES": ("c",), "CFG": "b",
                                              "LORAS": ["a"]})

    def test_twice(self):
        engines = {"b": SimpleNamespace(BASE="a"), "a": SimpleNamespace(CFG="a")}

        _inherit.resolve(engines)
        _inherit.resolve(engines)

        self.assertEqual(engines["b"].CFG, "a")

    def test_unknown(self):
        with self.assertRaisesRegex(KeyError, "'b' BASE unknown engine 'a'"):
            _inherit.resolve({"b": SimpleNamespace(BASE="a")})

    def test_cycle(self):
        with self.assertRaisesRegex(ValueError, "a -> b -> a"):
            _inherit.resolve({"a": SimpleNamespace(BASE="b"), "b": SimpleNamespace(BASE="a")})

    def bench(self):
        def run():
            engines = {str(i): SimpleNamespace(BASE=str(i - 1)) for i in range(1, 50)}

            engines["0"] = SimpleNamespace(CFG=0)

            _inherit.resolve(engines)

        return run
