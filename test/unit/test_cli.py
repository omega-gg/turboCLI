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

import io
import os
import runpy
import sys

import helper

from runner import cli, core


class Main(helper.Test):
    def run_cli(self, generate, *args):
        """The request it makes, what it prints and its exit status."""
        requests = []

        def call(params, emit):
            requests.append(params)

            return generate(emit)

        out = io.BytesIO()

        self.patch(core, "generate", call)
        self.patch(sys, "stdout", io.TextIOWrapper(out, "cp1252"))
        self.patch(sys, "argv", ["cli", "--engine", "a", "--output", "b.png", *args])

        with self.assertRaises(SystemExit) as error:
            cli.main()

        return requests[0], out.getvalue().decode("utf-8"), error.exception.code

    def test_defaults(self):
        params, text, code = self.run_cli(lambda emit: True)

        self.assertEqual((text, code), ("", 0))

        self.assertEqual(params, {
            "engine": "a", "mode": "text-to-image", "prompt": "", "images": "", "loras": "",
            "options": "", "output": "b.png", "width": "512", "height": "512", "duration": "5",
            "seed": "-1", "inference": "-1", "renderer": "cpu", "offload": "offloader",
            "slicing": "none"})

    def test_prompt(self):
        prompt = '--a "b"\n\u732b \u00e9'

        params, text, code = self.run_cli(lambda emit: emit(prompt), "--prompt=" + prompt)

        self.assertEqual(params["prompt"], prompt)
        self.assertEqual(text.replace("\r\n", "\n"), prompt + "\n")

        # NOTE: Nothing was saved.
        self.assertEqual(code, 1)

    def test_error(self):
        text, code = self.run_cli(lambda emit: 1 / 0)[1:]

        self.assertEqual(code, 1)
        self.assertIn("ERROR: Traceback", text)
        self.assertIn("ZeroDivisionError", text)

    def test_memory(self):
        self.patch(os, "environ", dict(os.environ))

        self.run_cli(lambda emit: True, "--disable-pinned-memory")

        self.assertEqual(os.environ["OFFLOADER_DISABLE_PINNED_MEMORY"], "1")

    def test_command(self):
        self.patch(sys, "stdout", io.StringIO())
        self.patch(sys, "argv", ["cli", "--help"])

        with self.assertRaises(SystemExit) as error:
            runpy.run_path(cli.__file__, run_name="__main__")

        self.assertEqual(error.exception.code, 0)
