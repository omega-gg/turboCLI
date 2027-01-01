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

# What every engine declares (runner/engine/__init__.py), against what the rest of turboCLI and
# diffusers have: a name that changes there breaks an engine that nobody runs every day.

import ast
import inspect
import os

import helper

from runner import core, install

ROOT = os.path.dirname(os.path.dirname(core.__file__))

MODES = {"text-to-image", "image-to-image", "text-to-video", "reference-to-video",
         "image-to-mask", "image-apply-mask", "image-adjust"}

ENGINES = install._discover()


def declared(mod):
    """The names a module sets itself, not its base's."""
    with open(mod.__file__, encoding="utf-8") as f:
        return {getattr(target, "id", None) for node in ast.parse(f.read()).body
                if isinstance(node, ast.Assign) for target in node.targets}


def each(name="ID"):
    """The engines that have `name`."""
    return [mod for mod in ENGINES.values() if hasattr(mod, name)]


class Engines(helper.Test):
    def test_names(self):
        folder = os.path.join(ROOT, "runner", "engine")

        self.assertEqual({name.replace("-", "_") + ".py" for name in ENGINES},
                         {name for name in os.listdir(folder) if name[0] != "_"})

        with open(os.path.join(ROOT, "bash", "turbo", "install.sh"), encoding="utf-8") as f:
            words = f.read().replace('"', " ").split()

        for mod in each():
            with self.subTest(mod.ID):
                self.assertIn(mod.ID, words)
                self.assertEqual(mod.ID.replace("-", "_"), mod.__name__.split(".")[-1])

    def test_info(self):
        for mod in each():
            with self.subTest(mod.ID):
                # NOTE: A variant that forgets them would show its base's, or nothing.
                self.assertLessEqual({"ID", "DESCRIPTION", "URL"}, declared(mod))

                self.assertTrue(0 < len(mod.DESCRIPTION) <= 180)
                self.assertTrue(mod.URL.startswith("https://"))

                self.assertTrue(mod.MODES)
                self.assertLessEqual(set(mod.MODES), MODES)

    def test_run(self):
        # NOTE: An engine computes its image, or has all that core needs to load a pipeline.
        for mod in each():
            with self.subTest(mod.ID):
                if hasattr(mod, "run"):
                    self.assertEqual(list(inspect.signature(mod.run).parameters),
                                     ["ctx", "params", "emit"])
                    continue

                self.assertTrue(hasattr(mod, "load") or hasattr(mod, "PIPELINE"))

                name, value = mod.CFG

                self.assertIn(name, ("guidance_scale", "true_cfg_scale"))

                for mode in mod.MODES:
                    self.assertIsInstance(core.by_mode(value, mode), float)
                    self.assertGreater(core.by_mode(mod.INFERENCE, mode), 0)

    def test_classes(self):
        import diffusers

        for name in ("PIPELINE", "TRANSFORMER"):
            for mod in each(name):
                with self.subTest(mod.ID):
                    module, _, cls = getattr(mod, name).partition(":")

                    if module == "diffusers":
                        self.assertTrue(hasattr(diffusers, cls), cls)

    def test_latent(self):
        # NOTE: The preview's colors are ComfyUI's, by the name of its class.
        if not hasattr(core.OFFLOAD_BACKENDS.get("offloader"), "preview"):
            self.skipTest("no previews with this offloader")

        from backend.offloader import comfy  # noqa: F401

        import comfy.latent_formats

        for mod in each("LATENT"):
            with self.subTest(mod.ID):
                self.assertTrue(getattr(comfy.latent_formats, mod.LATENT)().latent_rgb_factors)

    def test_files(self):
        # NOTE: A download is pinned to a commit, so an install is the same a year later.
        for mod in each():
            with self.subTest(mod.ID):
                model    = getattr(mod, "MODEL", None) or {}
                scaffold = getattr(mod, "SCAFFOLD", None) or {}
                comfy    = getattr(mod, "COMFY", None) or {}

                pinned = [*getattr(mod, "LORAS", [])]

                if model and model.get("kind") != "url":
                    pinned.append(model)

                if scaffold:
                    pinned.append(scaffold)

                for entry in pinned:
                    self.assertRegex(entry["revision"], "^[0-9a-f]{40}$")
                    self.assertTrue(entry["repository"])

                parts = comfy.get("components", [])

                self.assertEqual(len({part["path"] for part in parts}), len(parts))

                for part in parts:
                    self.assertTrue(part["role"])
                    self.assertTrue(part.get("repository") or comfy["repository"])

                if mod.ID.startswith("comfy-"):
                    self.assertTrue(parts)
                elif not hasattr(mod, "run"):
                    self.assertTrue(model)
