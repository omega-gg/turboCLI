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
import json
import os
import runpy
import sys
import urllib.request

from types import SimpleNamespace
from unittest import mock

from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

import helper

from runner import install


def stock(engine_id="stock", loras=(), **values):
    """An engine that installs a diffusers repository."""
    return SimpleNamespace(
        ID=engine_id, PIPELINE="diffusers:FluxPipeline",
        MODEL={"repository": "base", "model": "Base", "revision": "1", **values},
        LORAS=[{"repository": "lora/" + name, "file": name} for name in loras])


def comfy(engine_id="comfy", paths=("vae/a.safetensors",), **values):
    """An engine that reads ComfyUI's files."""
    return SimpleNamespace(
        ID=engine_id, COMFY={"repository": "org/files", "revision": "2",
                             "components": [{"role": str(index), "path": path}
                                            for index, path in enumerate(paths)]}, **values)


SCAFFOLD = {"repository": "base", "model": "Base", "revision": "3",
            "allow_patterns": ["model_index.json", "scheduler/*"]}


class Case(helper.Test):
    def setUp(self):
        super().setUp()

        self.root = helper.install(self)
        self.hub  = helper.Hub(self)

        self.hub.files["base/Base"] = ["model_index.json", "vae/a.safetensors", "vae/a.bin",
                                       "scheduler/a.json", "root.safetensors"]

        self.printed = mock.Mock()

        self.patch(install, "print", lambda text, **_: self.printed(text))

        self.patch(install, "_settings", dict(install.SETTINGS_DEFAULT))

    def path(self, *names):
        return os.path.join(self.root, *names)

    def files(self, *names):
        return helper.files(self.path(*names))

    def text(self):
        return "\n".join(call.args[0] for call in self.printed.call_args_list)

    def main(self, mods, *args):
        """Runs the command with these engines."""
        self.patch(install, "_discover", lambda: {mod.ID: mod for mod in mods})
        self.patch(sys, "argv", ["install", *args])

        self.hub.calls.clear()
        self.printed.reset_mock()

        install.main()


class Settings(Case):
    def test_settings(self):
        for record in (None, {}, {"settings": None}):
            self.assertEqual(install.settings(record), install.SETTINGS_DEFAULT)

        self.assertEqual(install.settings({"settings": {"renderer": "cuda"}}),
                         {**install.SETTINGS_DEFAULT, "renderer": "cuda"})


class DefaultFolder(helper.Test):
    def test_folder(self):
        root = os.path.dirname(os.path.dirname(install.__file__))

        self.assertEqual(install.default_folder(), os.path.join(root, "model"))


class EngineFolder(helper.Test):
    def test_folder(self):
        root = os.path.dirname(os.path.dirname(install.__file__))

        self.assertEqual(install.engine_folder(), os.path.join(root, "engine"))


class EngineDir(Case):
    def test_folder(self):
        self.assertEqual(install._engine_dir("a"), self.path("engine", "a"))


class ReadEngine(Case):
    def test_read(self):
        self.assertIsNone(install._read_engine("a"))

        install._write_engine({"id": "a"})

        self.assertEqual(install._read_engine("a")["id"], "a")

    def test_damaged(self):
        helper.write(self.path("engine", "a", "engine.json"))

        with self.assertRaises(json.JSONDecodeError):
            install._read_engine("a")


class WriteEngine(Case):
    def test_settings(self):
        install._write_engine({"id": "a"})

        self.assertEqual(install._read_engine("a")["settings"], install.SETTINGS_DEFAULT)

    def test_replace(self):
        # NOTE: What the new record no longer names goes, what it keeps stays.
        for name in ("a", "b"):
            helper.write(self.path("model", "Base", "lora", name))

        install._write_engine(install._stock_record("a", "Base", "1", stock(loras="ab").LORAS))
        install._write_engine(install._stock_record("a", "Base", "1", stock(loras="a").LORAS))

        self.assertEqual(self.files("model"), ["Base/lora/a"])


class Registry(Case):
    def test_registry(self):
        self.assertEqual(install._registry(), [])

        install._write_engine({"id": "b"})
        install._write_engine({"id": "a"})

        os.mkdir(self.path("engine", "c"))

        self.assertEqual([record["id"] for record in install._registry()], ["a", "b"])

    def bench(self):
        for index in range(20):
            install._write_engine({"id": str(index)})

        return install._registry


class Under(helper.Test):
    def test_under(self):
        for path, root, result in (("a/b", "a", True), ("a", "a", True), ("ab", "a", False),
                                   ("a/../b", "a", False), ("a", "a/b", False)):
            with self.subTest(path):
                self.assertEqual(install._under(path, root), result)


class StockRecord(helper.Test):
    def test_record(self):
        self.assertEqual(install._stock_record("a", "Base", "1", [{"file": "b", "other": 1}]),
                         {"id": "a", "model": "Base", "revision": "1",
                          "loras": [{"file": "b", "revision": None}]})


class KindRecord(helper.Test):
    def test_record(self):
        record = {"id": "a", "model": "Base", "revision": "1", "loras": [], "kind": "url"}

        self.assertEqual(install._kind_record("a", "Base", "1", "url"), record)
        self.assertEqual(install._kind_record("a", "Base", "1", "url", "b"),
                         {**record, "file": "b"})


class InstallSnapshot(Case):
    def snapshot(self, revision="1"):
        self.hub.calls.clear()

        install._install_snapshot(stock(), "Base", revision, self.path("model", "Base"))

        return len(self.hub.calls)

    def test_once(self):
        self.assertEqual([self.snapshot(), self.snapshot(), self.snapshot("2")], [1, 0, 1])

        self.assertIn("Base/root.safetensors", self.files("model"))
        self.assertTrue(install._engine_installed(stock()))

    def test_cache(self):
        self.snapshot()

        self.hub.cache.delete_revisions.assert_called_once_with("base/Base")

    def test_no_cache(self):
        self.hub.cache = None

        self.assertEqual(self.snapshot(), 1)

    def test_failed(self):
        self.hub.files.clear()

        with self.assertRaises(KeyError):
            self.snapshot()

        self.assertFalse(install._engine_installed(stock()))


class InstallUrl(Case):
    def test_once(self):
        retrieve = self.patch(urllib.request, "urlretrieve",
                              mock.Mock(side_effect=lambda url, path: helper.write(path)))

        mod = stock(kind="url", file="a.pth", url="https://a")

        for revision, count in (("1", 1), ("1", 1), ("2", 2)):
            install._install_url(mod, "Base", revision, self.path("model", "Base"))

            self.assertEqual(retrieve.call_count, count)

        self.assertEqual(self.files("model"), ["Base/a.pth"])
        self.assertTrue(install._engine_installed(mod))


class Discover(helper.Test):
    def test_discover(self):
        engines = install._discover()

        self.assertIn("mask", engines)
        self.assertEqual([name for name, mod in engines.items() if mod.ID != name], [])

    def bench(self):
        return install._discover


class Resolve(helper.Test):
    def test_resolve(self):
        self.assertIs(install._resolve("json:JSONDecoder"), json.JSONDecoder)


class ModelRevision(Case):
    def test_revision(self):
        self.assertIsNone(install._model_revision("Base"))

        install._write_engine({"id": "a", "model": "Other", "revision": "2"})
        install._write_engine({"id": "b", "model": "Base",  "revision": "1"})

        self.assertEqual(install._model_revision("Base"), "1")


class HasIndex(helper.Test):
    def test_index(self):
        self.assertFalse(install._has_index(self.folder()))

        for name in ("model_index.json", "modular_model_index.json"):
            folder = self.folder()

            helper.write(os.path.join(folder, name))

            self.assertTrue(install._has_index(folder))


class EngineInstalled(Case):
    def test_stock(self):
        mod = stock(loras="a")

        self.assertFalse(install._engine_installed(mod))

        install._write_engine(install._stock_record("stock", "Base", "1", mod.LORAS))

        for path, installed in ((("model_index.json",), False), (("lora", "a"), True)):
            self.assertFalse(install._engine_installed(mod))

            helper.write(self.path("model", "Base", *path))

            self.assertEqual(install._engine_installed(mod), installed)

    def test_registered(self):
        install._write_engine(install._stock_record("mask", None, None, []))

        self.assertTrue(install._engine_installed(SimpleNamespace(ID="mask")))

    def test_comfy(self):
        mod = comfy(SCAFFOLD=SCAFFOLD)

        install._install_comfy(mod, self.path("comfy"), self.path("engine", "comfy"))

        self.assertTrue(install._engine_installed(mod))

        # NOTE: An update that swaps a file.
        self.assertFalse(install._engine_installed(comfy(paths=("vae/b.safetensors",))))

        os.remove(self.path("engine", "comfy", "model_index.json"))

        self.assertFalse(install._engine_installed(mod))

    def test_comfy_missing(self):
        install._install_comfy(comfy(), self.path("comfy"), self.path("engine", "comfy"))

        os.remove(self.path("comfy", "models", "vae", "a.safetensors"))

        self.assertFalse(install._engine_installed(comfy()))

    def bench(self):
        install._install_comfy(comfy(), self.path("comfy"), self.path("engine", "comfy"))

        return lambda: install._engine_installed(comfy())


class ModelsRoot(helper.Test):
    def test_root(self):
        folder = self.folder()

        self.assertEqual(install._models_root(folder), os.path.join(folder, "models"))

        nested = os.path.join(folder, "ComfyUI", "models")

        os.makedirs(nested)

        self.assertEqual(install._models_root(folder), nested)


class CompPath(helper.Test):
    def test_path(self):
        self.assertEqual(install._comp_path({"root": "a"}, {"path": "b/c"}),
                         os.path.join("a", "b", "c"))


class CompKey(helper.Test):
    def test_key(self):
        self.assertEqual(install._comp_key("a/../b"), install._comp_key(os.path.abspath("b")))


class InstallComfy(Case):
    def install(self, mod):
        self.hub.calls.clear()

        install._install_comfy(mod, self.path("comfy"), self.path("engine", mod.ID))

        return self.hub.calls

    def test_once(self):
        self.assertEqual(self.install(comfy()),
                         [("org/files", "split_files/vae/a.safetensors", "2")])

        self.assertEqual(self.install(comfy()), [])

        self.assertEqual(self.files("comfy"), ["models/vae/a.safetensors"])

        self.assertEqual(install._read_engine("comfy")["comfy"], {
            "root": self.path("comfy"), "external": True, "scaffold": None,
            "components": [{"role": "0", "path": "models/vae/a.safetensors"}]})

    def test_component(self):
        mod = comfy()

        mod.COMFY["components"][0].update(repository="other", revision="9", filename="b")

        self.assertEqual(self.install(mod), [("other", "b", "9")])

        self.assertEqual(self.files("comfy"), ["models/vae/a.safetensors"])

    def test_alias(self):
        mod = comfy()

        mod.COMFY["components"][0]["alias"] = "vae/b.safetensors"

        helper.write(self.path("comfy", "models", "vae", "b.safetensors"))

        self.assertEqual(self.install(mod), [])
        self.assertTrue(install._engine_installed(mod))

    def test_scaffold(self):
        self.install(comfy(SCAFFOLD=SCAFFOLD))

        self.assertEqual(self.files("engine"), ["comfy/engine.json", "comfy/model_index.json",
                                                "comfy/scheduler/a.json"])

        self.hub.cache.delete_revisions.assert_called_once_with("base/Base")

    def test_no_cache(self):
        self.hub.cache = None

        self.install(comfy())

        self.assertTrue(install._engine_installed(comfy()))


class PruneScaffold(Case):
    def test_prune(self):
        for name in ("engine.json", "model_index.json", "old/a.json"):
            helper.write(self.path("engine", "a", *name.split("/")))

        install._prune_scaffold(self.path("engine", "a"), ["model_index.json"])

        self.assertEqual(self.files("engine"), ["a/engine.json", "a/model_index.json"])
        self.assertFalse(os.path.exists(self.path("engine", "a", "old")))


class PruneEmpty(Case):
    def test_prune(self):
        os.makedirs(self.path("a", "b", "c"))

        helper.write(self.path("a", "d", "e"))

        install._prune_empty(self.path("a"))

        self.assertEqual(os.listdir(self.path("a")), ["d"])

        install._prune_empty(self.path("missing"))

    def test_locked(self):
        os.makedirs(self.path("a"))

        self.patch(install.os, "rmdir", mock.Mock(side_effect=OSError))

        install._prune_empty(self.path("a"))

        self.assertTrue(os.path.isdir(self.path("a")))


class Referenced(Case):
    def test_referenced(self):
        install._write_engine(install._stock_record("a", "Base", "1", stock(loras="a").LORAS))
        install._write_engine(install._stock_record("b", None, None, []))

        install._install_comfy(comfy(), self.path("comfy"), self.path("engine", "comfy"))

        self.assertEqual(install._referenced(), ({"Base"}, {("Base", "a")}, {install._comp_key(
            self.path("comfy", "models", "vae", "a.safetensors"))}))

    def bench(self):
        for index in range(20):
            install._write_engine(install._stock_record(str(index), "Base", "1",
                                                        stock(loras="abcd").LORAS))

        return install._referenced


class Gc(Case):
    def test_model(self):
        helper.write(self.path("model", "Base", "a"))

        install._gc({"model": "Base"}, ({"Base"}, set(), set()))

        self.assertEqual(self.files("model"), ["Base/a"])

        install._gc({"model": "Base"}, (set(), set(), set()))

        self.assertEqual(self.files("model"), [])

    def test_loras(self):
        for name in ("a", "b"):
            helper.write(self.path("model", "Base", "lora", name))

        # NOTE: One kept by another engine, one that only this one has, one already gone.
        install._gc({"model": "Base", "loras": [{"file": name} for name in "abc"]},
                    ({"Base"}, {("Base", "a")}, set()))

        self.assertEqual(self.files("model"), ["Base/lora/a"])

    def test_components(self):
        record = {"comfy": {"root": self.path("model", "ComfyUI"),
                            "components": [{"path": "models/a"}, {"path": "models/b"}]}}

        kept = helper.write(self.path("model", "ComfyUI", "models", "a"))

        helper.write(self.path("model", "ComfyUI", "models", "b"))

        install._gc(record, (set(), set(), {install._comp_key(kept)}))

        self.assertEqual(self.files("model"), ["ComfyUI/models/a"])

    def test_external(self):
        # NOTE: The files of the user's own ComfyUI are never removed.
        helper.write(self.path("comfy", "models", "a"))

        install._gc({"comfy": {"root": self.path("comfy"), "components": [{"path": "models/a"}]}},
                    (set(), set(), set()))

        self.assertEqual(self.files("comfy"), ["models/a"])


class Remove(Case):
    def test_shared(self):
        for name in "ab":
            self.main([stock(name, "x" + name)], "--engine", name)

        install._remove("a")

        self.assertEqual([path for path in self.files("model") if "lora" in path],
                         ["Base/lora/b", "Base/lora/x"])

        install._remove("b")

        self.assertEqual(self.files(), [])

    def test_absent(self):
        install._remove("a")

        self.assertEqual(self.text(), "a is not installed")

    def test_no_record(self):
        # NOTE: An install that failed before its record.
        helper.write(self.path("engine", "a", "model_index.json"))

        install._remove("a")

        self.assertEqual((self.files(), self.text()), ([], "Removed a"))


class Main(Case):
    def test_stock(self):
        mod = stock(loras="a")

        self.main([mod], "--engine", "stock", "--renderer", "cuda")

        self.assertEqual(self.hub.calls, [("base/Base", "1"), ("lora/a", "a", None)])

        self.assertEqual(self.files("model"), ["Base/lora/a", "Base/model_index.json",
                                               "Base/scheduler/a.json", "Base/vae/a.safetensors"])

        self.assertEqual(install._read_engine("stock")["settings"]["renderer"], "cuda")

        self.main([mod], "--engine", "stock")

        self.assertEqual(self.hub.calls, [])
        self.assertIn("already installed", self.text())

    def test_lora(self):
        # NOTE: A second engine on the same model only downloads its own LoRA.
        mods = [stock("a", "x"), stock("b", "xy")]

        self.main(mods, "--engine", "a")
        self.main(mods, "--engine", "b")

        self.assertEqual(self.hub.calls, [("lora/y", "y", None)])
        self.assertIn("LoRA already present: x", self.text())

    def test_dtype(self):
        import diffusers

        pipeline = self.patch(diffusers, "FluxPipeline", mock.Mock())

        pipeline.from_pretrained.return_value.save_pretrained = lambda out, **_: helper.write(
            os.path.join(out, "model_index.json"))

        self.main([stock()], "--engine", "stock", "--dtype", "float16")

        self.assertEqual(str(pipeline.from_pretrained.call_args.kwargs["torch_dtype"]),
                         "torch.float16")

        self.main([stock()], "--engine", "stock")

        self.assertIn("The weights keep the dtype", self.text())

    def test_dtype_load(self):
        mod = stock()

        mod.load = None

        self.main([mod], "--engine", "stock", "--dtype", "float16")

        self.assertEqual(self.hub.calls, [("base/Base", "1")])
        self.assertIn("keeps its weights in the dtype", self.text())

    def test_cache(self):
        self.main([stock()], "--engine", "stock")

        self.hub.cache.delete_revisions.assert_called_once_with("base/Base")

    def test_no_cache(self):
        self.hub.cache = None

        self.main([stock()], "--engine", "stock")

        self.assertTrue(install._engine_installed(stock()))

    def test_kinds(self):
        for kind, name in (("snapshot", "_install_snapshot"), ("url", "_install_url")):
            call = self.patch(install, name, mock.Mock())

            self.main([stock(kind=kind)], "--engine", "stock")

            self.assertEqual(call.call_args.args[1:],
                             ("Base", "1", self.path("model", "Base")))

    def test_comfy(self):
        self.main([comfy()], "--engine", "comfy")

        self.assertEqual(self.files("model"), ["ComfyUI/models/vae/a.safetensors"])

        self.main([comfy()], "--engine", "comfy", "--comfy", self.path("other"))

        self.assertEqual(self.files("other"), ["models/vae/a.safetensors"])

        # NOTE: The files of the first install are freed.
        self.assertEqual(self.files("model"), [])

    def test_register(self):
        self.main([SimpleNamespace(ID="mask")], "--engine", "mask")

        self.assertEqual(self.files(), ["engine/mask/engine.json"])

    def test_remove(self):
        self.main([stock()], "--engine", "stock")
        self.main([stock()], "--engine", "stock", "--remove")

        self.assertEqual(self.files(), [])

    def test_model(self):
        mod = stock()

        self.hub.files["base/Other"] = ["model_index.json"]

        self.main([mod], "--engine", "stock", "--model", "Other")

        self.assertEqual(self.files("model"), ["Other/model_index.json"])

    def test_invalid(self):
        unnamed = stock()

        del unnamed.MODEL["model"]

        for mod, args in ((stock(), ("other",)), (stock(), ("stock", "--comfy", "a")),
                          (unnamed, ("stock",))):
            with self.subTest(args), self.assertRaises(SystemExit) as error:
                self.main([mod], "--engine", *args)

            self.assertEqual(error.exception.code, 1)
            self.assertIn("ERROR", self.text())


def refused(kind, status, url="https://huggingface.co/api/models/org/name/tree/main"):
    return kind("", response=mock.Mock(status_code=status, url=url, headers={}))


class GatedRepo(helper.Test):
    def test_gated(self):
        for error, repository in ((refused(GatedRepoError, 403), "org/name"),
                                  (refused(HfHubHTTPError, 401), "org/name"),
                                  (refused(HfHubHTTPError, 401, "https://a"),
                                   "the model repository"),
                                  (refused(HfHubHTTPError, 500), None), (ValueError(), None)):
            with self.subTest(error):
                self.assertEqual(install._gated_repo(error), repository)

    def test_wrapped(self):
        for name in ("__cause__", "__context__"):
            error = OSError()

            setattr(error, name, refused(GatedRepoError, 403))

            self.assertEqual(install._gated_repo(error), "org/name")

    def run_command(self, error):
        # NOTE: The command as the scripts run it, failing before it does anything.
        self.patch(install.argparse.ArgumentParser, "parse_args", mock.Mock(side_effect=error))

        runpy.run_path(install.__file__, run_name="__main__")

    def test_command(self):
        printed = self.patch(sys, "stdout", io.StringIO())

        with self.assertRaises(SystemExit):
            self.run_command(refused(GatedRepoError, 403))

        self.assertIn("org/name is gated", printed.getvalue())

    def test_command_other(self):
        with self.assertRaises(ValueError):
            self.run_command(ValueError())
