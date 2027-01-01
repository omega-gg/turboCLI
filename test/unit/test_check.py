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

import json
import os
import runpy
import subprocess
import sys

from types import SimpleNamespace

import helper

from runner import check, install


class Upscaler(helper.Test):
    def test_upscaler(self):
        self.assertTrue(check._upscaler(SimpleNamespace(UPSCALE=True)))
        self.assertFalse(check._upscaler(SimpleNamespace()))


class Main(helper.Test):
    def setUp(self):
        super().setUp()

        self.root = helper.install(self)

        self.patch(check, "default_folder", install.default_folder)

        engines = {"b": dict(MODES=("text-to-image",), GATED=True),
                   "a": dict(MODES=("image-to-image",), UPSCALE=True),
                   "c": dict(MODES=("text-to-image", "image-to-image"))}

        self.patch(check, "_discover", lambda: {name: SimpleNamespace(
            ID=name, DESCRIPTION="About " + name, URL="https://" + name, **values)
            for name, values in engines.items()})

        for name in ("a", "b"):
            install._write_engine(install._stock_record(name, None, None, []))

    def check(self, *args):
        """What the command prints, and its exit status."""
        lines = []

        self.patch(check, "print", lines.append)
        self.patch(sys, "argv", ["check", *args])

        with self.assertRaises(SystemExit) as error:
            check.main()

        return lines, error.exception.code

    def test_installed(self):
        self.assertEqual(self.check(), (["a", "b"], 0))

    def test_engine(self):
        for name, text, code in (("a", "a is installed", 0), ("c", "c is not installed", 1),
                                 ("d", "unknown engine 'd'", 1)):
            self.assertEqual(self.check("--engine", name), ([text], code))

    def test_modes(self):
        for modes, lines in (("text-to-image", ["b"]), ("image-to-image", ["a upscaler"]),
                             (" text-to-image, image-to-image", ["a upscaler", "b"]), ("", [])):
            self.assertEqual(self.check("--modes", modes), (lines, 0))

    def test_engines(self):
        self.assertEqual(self.check("--engines", "text-to-image"),
                         (["b installed gated", "c absent"], 0))

    def test_info(self):
        self.assertEqual(self.check("--info", "c"),
                         (["description: About c", "url: https://c"], 0))

        self.assertEqual(self.check("--info", "d"), ([], 1))

    def test_settings(self):
        lines = ["renderer: cpu", "dtype: default", "inference: -1", "offload: offloader",
                 "slicing: none"]

        self.assertEqual(self.check("--settings", "a"), (lines, 0))

        for name in ("c", "d"):
            self.assertEqual(self.check("--settings", name), ([], 1))

        # NOTE: A ComfyUI of the user is named, our own folder is not.
        self.patch(check, "_engine_installed", lambda mod: True)

        for root, comfy in ((os.path.join(self.root, "model", "ComfyUI"), []),
                            (self.root, ["comfy: " + self.root])):
            install._write_engine({"id": "c", "comfy": {"root": root}})

            self.assertEqual(self.check("--settings", "c"), (lines + comfy, 0))

    def test_command(self):
        self.patch(sys, "argv", ["check", "--info", "a"])

        with self.assertRaises(SystemExit) as error:
            runpy.run_path(check.__file__, run_name="__main__")

        # NOTE: The real engines, which have no such one.
        self.assertEqual(error.exception.code, 1)

    def bench(self):
        return lambda: self.check("--engines", "text-to-image")


class Imports(helper.Test):
    def test_light(self):
        # NOTE: These commands start for each action of a host, torch alone would take seconds.
        code = ("import json, runpy, sys\n"
                "sys.argv = ['check', '--modes', 'text-to-image']\n"
                "try: runpy.run_module('runner.%s', run_name=%r)\n"
                "except SystemExit: pass\n"
                "print(json.dumps(sorted(sys.modules)))")

        for name, run in (("check", "__main__"), ("install", "a"), ("cli", "a")):
            with self.subTest(name):
                result = subprocess.run([sys.executable, "-c", code % (name, run)],
                                        stdout=subprocess.PIPE, text=True, check=True)

                modules = json.loads(result.stdout.splitlines()[-1])

                self.assertEqual({"torch", "diffusers", "transformers", "numpy", "cv2",
                                  "huggingface_hub"} & set(modules), set())
