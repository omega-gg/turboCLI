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

import importlib
import json
import os
import sys

from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import torch

from PIL import Image

import helper

from runner import core, preview, video


class FindSpec(helper.Test):
    """Both importers, which answer for their own packages alone."""

    def test_models(self):
        finder = core._LazyModels()

        self.assertIsNone(finder.find_spec("diffusers.models", None))

        folder = self.folder()

        self.patch(finder, "PACKAGES", ("package",))

        helper.write(os.path.join(folder, "package", "__init__.py"))

        self.assertIs(finder.find_spec("package", [folder]).loader, finder)

    def test_stats(self):
        import scipy

        finder = core._LazyStats()

        self.assertIsNone(finder.find_spec("scipy", None))

        self.assertIs(finder.find_spec("scipy.stats", scipy.__path__).loader, finder)
        self.assertIsNotNone(finder.loader)


class ExecModule(helper.Test):
    def test_models(self):
        folder = self.folder()

        for name, text in (("__init__", "if True:\n    from .a import A, B\n"
                                        "    from .b import C\n"),
                           ("a", "A, B = 1, 2"), ("b", "1 / 0")):
            with open(os.path.join(folder, name + ".py"), "w") as f:
                f.write(text)

        spec = importlib.util.spec_from_file_location("lazy", os.path.join(folder, "__init__.py"),
                                                      submodule_search_locations=[folder])

        module = importlib.util.module_from_spec(spec)

        self.enterContext(mock.patch.dict(sys.modules, lazy=module))

        # NOTE: b is not imported, it would fail.
        core._LazyModels().exec_module(module)

        self.assertEqual((module.A, module.B), (1, 2))

        with self.assertRaises(AttributeError):
            module.D

    def test_stats(self):
        finder, module = core._LazyStats(), ModuleType("stats")

        finder.loader = mock.Mock()
        finder.loader.exec_module = mock.Mock(side_effect=lambda m: setattr(m, "beta", 1))

        finder.exec_module(module)

        with self.assertRaises(AttributeError):
            module.__path__

        finder.loader.exec_module.assert_not_called()

        self.assertEqual((module.beta, module.beta), (1, 1))

        finder.loader.exec_module.assert_called_once()


class Discovery(helper.Test):
    def test_backends(self):
        # NOTE: One that works, one without its device, one that breaks. None stops the others.
        folder = self.folder()

        for name, text in (("good", "available = lambda: True"), ("bad", "1 / 0"),
                           ("absent", "available = lambda: False")):
            path = os.path.join(folder, "backend", name)

            os.makedirs(path)

            with open(os.path.join(path, "__init__.py"), "w") as f:
                f.write("pre_torch_init = lambda: None\n" + text)

        self.patch(sys, "path", [folder] + sys.path)
        self.patch(sys, "meta_path", list(sys.meta_path))

        self.enterContext(mock.patch.dict(sys.modules))

        for name in [name for name in sys.modules if name.split(".")[0] == "backend"]:
            del sys.modules[name]

        self.addCleanup(os.chdir, os.getcwd())

        os.chdir(folder)

        spec   = importlib.util.spec_from_file_location("runner.core", core.__file__)
        module = importlib.util.module_from_spec(spec)

        spec.loader.exec_module(module)

        self.assertEqual(module.OFFLOAD_MODES, {"good", "bad", "absent"})
        self.assertEqual(list(module.OFFLOAD_BACKENDS), ["good"])
        self.assertEqual(list(module.ENGINES), list(core.ENGINES))


class Log(helper.Test):
    def test_log(self):
        printed = self.patch(core, "print", mock.Mock())

        core.log("a")

        printed.assert_called_once_with("a", flush=True)


class Resolve(helper.Test):
    def test_resolve(self):
        self.assertIs(core._resolve("json:JSONDecoder"), json.JSONDecoder)


class DeviceDtype(helper.Test):
    def test_renderers(self):
        for renderer, result in (("cuda", ("cuda", torch.bfloat16)),
                                 ("mps", ("mps", torch.float16)), ("cpu", ("cpu", torch.float32))):
            self.assertEqual(core._device_dtype(renderer), result)


class ParseLoras(helper.Test):
    def test_loras(self):
        for spec, loras in (("", []), (None, []), (" , ", []), ("a", [("a", 1)]),
                            ("a@0.5, b@-2", [("a", 0.5), ("b", -2)]), ("a@", [("a", 1)]),
                            ("C:/a@b/c.safetensors@1.5", [("C:/a@b/c.safetensors", 1.5)])):
            with self.subTest(spec):
                self.assertEqual(core.parse_loras(spec), loras)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            core.parse_loras("a@b")

    def bench(self):
        return lambda: core.parse_loras("C:/a.safetensors@0.5,C:/b.safetensors")


ROOT = os.path.dirname(os.path.dirname(core.__file__))


class DefaultFolder(helper.Test):
    def test_folder(self):
        self.assertEqual(core.default_folder(), os.path.join(ROOT, "model"))


class EngineFolder(helper.Test):
    def test_folder(self):
        self.assertEqual(core.engine_folder(), os.path.join(ROOT, "engine"))


class ResolveModel(helper.Test):
    def test_model(self):
        for values, path in ((dict(COMFY={}), ("engine", "a")),
                             (dict(MODEL={"model": "b"}), ("model", "b")),
                             (dict(MODEL={}), ("model", "a")), ({}, ("model", "a"))):
            self.assertEqual(core.resolve_model(SimpleNamespace(ID="a", **values), {}),
                             os.path.join(ROOT, *path))


class Init(helper.Test):
    def test_init(self):
        ctx = core.Ctx("cuda", "none", None, "model", (("a", 1),))

        self.assertEqual((ctx.device, ctx.dtype, ctx.loras), ("cuda", torch.bfloat16, [("a", 1)]))


def context(renderer="cpu", offload="none", backend=None, loras=()):
    return core.Ctx(renderer, offload, backend, "model", loras)


class ApplyLoras(helper.Test):
    def test_loras(self):
        pipe = mock.Mock()

        loras = [("a.safetensors", 1), (os.path.join("b", "c.safetensors"), 0.5)]

        self.assertIs(context().apply_loras(pipe, loras), pipe)

        self.assertEqual(pipe.mock_calls, [
            mock.call.load_lora_weights(".", weight_name="a.safetensors", adapter_name="lora0"),
            mock.call.load_lora_weights("b", weight_name="c.safetensors", adapter_name="lora1"),
            mock.call.set_adapters(["lora0", "lora1"], adapter_weights=[1, 0.5])])

    def test_none(self):
        pipe = mock.Mock()

        context().apply_loras(pipe, [])

        self.assertEqual(pipe.mock_calls, [])


class FromPretrained(helper.Test):
    def test_offline(self):
        self.patch(core, "_resolve", mock.Mock())

        pipe = context().from_pretrained("a:B")

        call = core._resolve("a:B").from_pretrained

        self.assertIs(pipe, call.return_value)

        call.assert_called_once_with("model", torch_dtype=torch.float32, use_safetensors=True,
                                     low_cpu_mem_usage=True, local_files_only=True)


class ApplyOffload(helper.Test):
    def test_placement(self):
        call = mock.call

        for renderer, offload, calls in (
                ("cuda", "none", [call.to("cuda")]), ("mps", "none", [call.to("mps")]),
                ("cuda", "model_cpu", [call.enable_model_cpu_offload()]),
                ("cuda", "sequential_cpu", [call.enable_sequential_cpu_offload()]),
                ("mps", "model_cpu", [call.enable_model_cpu_offload(device="mps")]),
                ("mps", "sequential_cpu", [call.enable_sequential_cpu_offload(device="mps")]),
                ("cpu", "model_cpu", [])):
            with self.subTest((renderer, offload)):
                pipe = mock.Mock()

                self.assertIs(context(renderer, offload).apply_offload(pipe), pipe)
                self.assertEqual(pipe.mock_calls, calls)


class EngineType(helper.Test):
    def test_type(self):
        self.assertEqual(core.engine_type(SimpleNamespace(ID="a")), "a")
        self.assertEqual(core.engine_type(SimpleNamespace(ID="a", TYPE="b")), "b")


class ByMode(helper.Test):
    def test_mode(self):
        self.assertEqual(core.by_mode(4, "a"), 4)
        self.assertEqual(core.by_mode({"a": 1, "b": 2}, "b"), 2)


class DefaultLoad(helper.Test):
    def setUp(self):
        super().setUp()

        self.patch(core, "_resolve", lambda spec: spec)

        self.mod = SimpleNamespace(ID="a", PIPELINE="p", loras=lambda params: [("b", 0.5)])

        self.loras = [(os.path.join("model", "lora", "b"), 0.5), ("c", 1)]

    def test_backend(self):
        backend = mock.Mock()

        core._default_load(context(backend=backend, loras=[("c", 1)]), self.mod, {})

        backend.load_pipe.assert_called_once_with("model", torch.float32, "p", None, device="cpu",
                                                  lora_files=self.loras)

        mod = SimpleNamespace(ID="a", PIPELINE="p", TRANSFORMER="t")

        core._default_load(context(backend=backend), mod, {})

        backend.load_pipe.assert_called_with("model", torch.float32, "p", "t", device="cpu",
                                             lora_files=None)

    def test_native(self):
        ctx = context(loras=[("c", 1)])

        for name in ("from_pretrained", "apply_loras", "apply_offload"):
            self.patch(ctx, name, mock.Mock())

        self.assertIs(core._default_load(ctx, self.mod, {}), ctx.apply_offload.return_value)

        pipe = ctx.from_pretrained.return_value

        ctx.from_pretrained.assert_called_once_with("p")
        ctx.apply_loras.assert_called_once_with(pipe, self.loras)
        ctx.apply_offload.assert_called_once_with(pipe)


def request(**values):
    """A request as the server builds it."""
    return {"engine": "a", "mode": "text-to-image", "prompt": "a cat", "images": "", "loras": "",
            "options": "", "output": "a.png", "width": "64", "height": "48", "seed": "1",
            "inference": "2", "renderer": "cpu", "offload": "none", "slicing": "none", **values}


class EngineKey(helper.Test):
    def key(self, mod=SimpleNamespace(ID="a"), **values):
        return core._engine_key(mod, request(**values))

    def test_reload(self):
        # NOTE: What loads the model again, and what doesn't.
        for name, value in (("renderer", "cuda"), ("offload", "model_cpu"), ("slicing", "slice"),
                            ("loras", "b@0.5")):
            self.assertNotEqual(self.key(**{name: value}), self.key())

        for name, value in (("prompt", "b"), ("width", "9"), ("height", "9"), ("seed", "9"),
                            ("inference", "9"), ("output", "b"), ("options", "b=c"),
                            ("images", "b"), ("mode", "image-to-image")):
            self.assertEqual(self.key(**{name: value}), self.key())

        self.assertEqual(self.key(loras="b"), self.key(loras=" b@1.0 "))

    def test_extra(self):
        mod = SimpleNamespace(ID="a", extra_key=lambda params: [params["options"]])

        self.assertNotEqual(self.key(mod, options="b"), self.key(mod))

    def bench(self):
        return lambda: self.key(loras="C:/a.safetensors@0.5")


class Case(helper.Test):
    """A core with no model resident, and an engine "a" on a stand-in pipeline."""

    def setUp(self):
        super().setUp()

        self.patch(core, "pipe", None)
        self.patch(core, "pipe_key", None)
        self.patch(core, "last_collect", 0.0)

        self.logs  = []
        self.loads = []

        self.patch(core, "log", self.logs.append)

        self.root = self.folder()

        self.output = os.path.join(self.root, "a.png")

        self.pipe = helper.Pipeline()

        def load(ctx, params):
            self.loads.append(ctx)

            return self.pipe

        self.mod = SimpleNamespace(ID="a", MODES=("text-to-image", "image-to-image"),
                                   CFG=("guidance_scale", 1.5), load=load)

        self.patch(core, "ENGINES", {"a": self.mod})

    def backend(self, name="offloader", **values):
        backend = mock.Mock(spec=["load_pipe", "prepare", "reclaim", "release", "supports",
                                  *values], **values)

        self.patch(core, "OFFLOAD_MODES", {name})
        self.patch(core, "OFFLOAD_BACKENDS", {name: backend})

        return backend

    def generate(self, should_stop=None, **values):
        self.lines.clear()

        return core.generate(request(output=self.output, **values), self.emit, should_stop)


class ReleasePipe(Case):
    def test_none(self):
        self.assertFalse(core.release_pipe("idle"))

    def test_release(self):
        for renderer, module in (("cuda", torch.cuda), ("mps", torch.mps), ("cpu", None)):
            empty = module and self.patch(module, "empty_cache", mock.Mock())

            pipe = core.pipe = mock.Mock()

            core.pipe_key = ("a", "model", renderer)

            self.assertTrue(core.release_pipe("idle"))
            self.assertIsNone(core.pipe)
            self.assertIsNone(core.pipe_key)

            pipe._offload_backend.release.assert_called_once_with(pipe)

            if module:
                empty.assert_called_once()

    def test_no_backend(self):
        core.pipe, core.pipe_key = object(), ("a", "model", "cpu")

        self.assertTrue(core.release_pipe("idle"))


class InstallEncodeCache(helper.Test):
    def setUp(self):
        super().setUp()

        import psutil

        self.memory = SimpleNamespace(total=100 << 30, available=50 << 30)

        self.patch(psutil, "virtual_memory", lambda: self.memory)

        self.pipe = helper.Pipeline()

        core.install_encode_cache(self.pipe)

    def test_hit(self):
        for device in (None, "cpu"):
            self.pipe._execution_device = device

            results = [self.pipe.encode_prompt("a") for _ in range(2)]

            self.assertEqual(self.pipe.encoded, ["a"])

            torch.testing.assert_close(results[0][0], results[1][0])

            self.assertIsInstance(results[1][1], list)
            self.assertIsNone(results[1][2])

    def test_key(self):
        calls = []

        self.pipe = SimpleNamespace(encode_prompt=lambda *args, **kwargs: calls.append(args) or 1,
                                    device="cpu")

        core.install_encode_cache(self.pipe)

        for args, kwargs, count in ((("a",), {}, 1), (("a",), {"b": 1}, 2),
                                    ((["a", ("b",)],), {"b": torch.float16}, 3),
                                    ((["a", ("b",)],), {"b": torch.float16}, 3),
                                    # NOTE: An image is never taken for another one.
                                    ((torch.ones(1),), {}, 4), ((torch.ones(1),), {}, 5),
                                    (("a",), {"b": [torch.ones(1)]}, 6)):
            self.pipe.encode_prompt(*args, **kwargs)

            self.assertEqual(len(calls), count)

    def test_memory(self):
        self.pipe.encode_prompt("a")
        self.pipe.encode_prompt("b")

        self.memory.available = 0

        # NOTE: The one just made stays, the others go.
        self.pipe.encode_prompt("c")

        for prompt in ("c", "a"):
            self.pipe.encode_prompt(prompt)

        self.assertEqual(self.pipe.encoded, ["a", "b", "c", "a"])

    def test_once(self):
        method = self.pipe.encode_prompt

        core.install_encode_cache(self.pipe)

        self.assertIs(self.pipe.encode_prompt, method)

        core.install_encode_cache(object())

    def bench(self):
        self.pipe.encode_prompt("a")

        return lambda: self.pipe.encode_prompt("a")


class GetPipe(Case):
    def pipes(self, **values):
        return core.get_pipe(self.mod, request(**values), self.emit)

    def test_reuse(self):
        self.assertIs(self.pipes(), self.pipes(prompt="b"))
        self.assertEqual(len(self.loads), 1)

        self.pipes(loras="b@0.5")

        self.assertEqual(len(self.loads), 2)
        self.assertEqual(self.loads[1].loras, [("b", 0.5)])
        self.assertIn("config changed", self.logs[0])

    def test_renderers(self):
        self.patch(torch.cuda, "get_device_name", lambda index: "a GPU")
        self.patch(torch.cuda, "empty_cache", mock.Mock())
        self.patch(torch.mps,  "empty_cache", mock.Mock())

        for renderer, log in (("cuda", "GPU: a GPU"), ("mps", "GPU: Apple MPS")):
            self.pipes(renderer=renderer)

            self.assertEqual(self.logs[-1], log)

    def test_slicing(self):
        self.pipe.enable_attention_slicing = mock.Mock()

        pipe = self.pipes(slicing="slice")

        pipe.enable_attention_slicing.assert_called_once()
        pipe.vae.enable_tiling.assert_called_once()

        self.assertEqual(pipe.safety_checker(["a"]), (["a"], [False]))

    def test_backend(self):
        backend = self.backend()

        pipe = self.pipes(offload="offloader")

        self.assertIs(pipe._offload_backend, backend)

        # NOTE: It has its own cache.
        self.assertFalse(hasattr(pipe, "_encode_cache_installed"))

    def test_default(self):
        del self.mod.load

        load = self.patch(core, "_default_load", mock.Mock(return_value=self.pipe))

        self.assertIs(self.pipes(), self.pipe)

        load.assert_called_once()

    def bench(self):
        self.pipes()

        return self.pipes


class Collect(Case):
    def test_interval(self):
        collect = self.patch(core.gc, "collect", mock.Mock())

        empty = {name: self.patch(module, "empty_cache", mock.Mock())
                 for name, module in (("cuda", torch.cuda), ("mps", torch.mps))}

        for time, device, count in ((5, "cuda", 0), (11, "cuda", 1), (15, "cuda", 1),
                                    (22, "mps", 2), (33, "cpu", 3)):
            self.patch(core.time, "perf_counter", lambda: time)

            core._collect(device)

            self.assertEqual(collect.call_count, count)

        self.assertEqual([call.call_count for call in empty.values()], [1, 1])


class Save(Case):
    def save(self, steps, reference=None):
        images = helper.save(self.root, b=helper.picture())

        self.assertTrue(core._save(helper.picture(), request(output=self.output, images=images),
                                   steps, self.emit, reference))

        with Image.open(self.output) as image:
            self.assertEqual(image.tobytes(), helper.picture().tobytes())

        self.assertEqual(self.lines[-1], "Saved: " + self.output)

    def test_save(self):
        self.save([])

    def test_steps(self):
        self.save([("color", None)])
        self.save([("color", None)], helper.picture())

        self.assertEqual([line.split(":")[0] for line in self.lines], ["color", "Saved"] * 2)

    def test_failure(self):
        # NOTE: The image is saved all the same.
        self.save([("missing", None)])

        self.assertEqual(self.lines[0], "missing: failed, left as is")
        self.assertIn("ModuleNotFoundError", self.logs[0])

    def bench(self):
        image, params = helper.picture(512, 512), request(output=self.output)

        return lambda: core._save(image, params, [], self.emit)


class Preview(Case):
    def preview(self, images=(), **values):
        self.mod.LATENT = "latent"

        return core._preview(self.pipe, self.mod, request(**values), images, 64, 48)

    def test_none(self):
        self.patch(core, "OFFLOAD_BACKENDS", {})

        self.assertIsNone(self.preview())

        self.backend(preview=mock.Mock())

        self.assertIsNone(self.preview(options="preview=none"))
        self.assertIsNone(self.preview(["a.png"], output="a.png"))

        del self.mod.LATENT

        self.assertIsNone(core._preview(self.pipe, self.mod, request(), [], 64, 48))

    def test_preview(self):
        backend = self.backend(preview=mock.Mock())

        result = self.preview()

        self.assertIs(result.draw("clean"), backend.preview.return_value)

        backend.preview.assert_called_once_with("latent", "clean", 64, 48)

        self.assertEqual(result.sign, -1)

        self.mod.DATAWARD = True

        self.assertEqual(self.preview().sign, 1)


class Take(Case):
    def take(self, settings=None, **values):
        """The request an upscale of a take becomes, with the settings the take was saved with."""
        path = os.path.join(self.root, "a.video.latent")

        settings = {"engine": "h3", "prompt": "a cat", "duration": "5", "seed": "7",
                    "width": "640", "height": "480", "images": "first=b.png,latent=c,source=d",
                    "loras": "l@1", "options": "latent=save,scale=1,cfg=2", **(settings or {})}

        video.save_latents(path.replace(".video.latent", ".mp4"), (np.zeros(1), np.zeros(1)),
                           settings)

        images = "latent=" + path

        if "images" in values:
            images += "," + values.pop("images")

        return core._take(request(**{"engine": "h3-upscale", "prompt": "", "images": images,
                                     **values})), path

    def test_plain(self):
        params = request()

        self.assertIs(core._take(params), params)

    def test_take(self):
        params, path = self.take()

        self.assertEqual({name: params[name] for name in (
            "prompt", "loras", "duration", "seed", "width", "height", "images", "options")},
            {"prompt": "a cat", "loras": "l@1", "duration": "5", "seed": "7", "width": "1280",
             "height": "960", "images": "first=b.png,latent=" + path, "options": "cfg=2"})

    def test_request(self):
        params, path = self.take({"engine": "h3-upscale"}, prompt="a dog", images="source=e",
                                 options="scale=1,cfg=3")

        self.assertEqual([params[name] for name in ("prompt", "width", "images", "options")],
                         ["a dog", "640", "first=b.png,latent=%s,source=e" % path,
                          "cfg=3,scale=1"])

    def test_invalid(self):
        with self.assertRaisesRegex(ValueError, "is a h4 take"):
            self.take({"engine": "h4"})

        self.patch(video, "load_settings", lambda path: None)

        with self.assertRaisesRegex(ValueError, "holds no settings"):
            self.take()


class VideoInputs(Case):
    def test_inputs(self):
        from runner.engine._options import parse_references

        frame, picture = helper.save(self.root, a=helper.picture(mode="RGBA"),
                                     b=helper.picture()).split(",")

        latent = video.save_latents(self.output, (np.ones(2), np.ones(3)), {})[0]

        inputs = core._video_inputs(parse_references(
            "last=%s,image=%s,video=v.mp4,audio=a.wav,guide=g.wav@2,latent=%s,source=s.mp4"
            % (frame, picture, latent)), self.emit)

        self.assertIsNone(inputs["image"][0])
        self.assertEqual(inputs["image"][1].mode, "RGB")
        self.assertEqual(inputs["references"][0].size, (256, 256))
        self.assertEqual(inputs["references"][1:], [{"video": "v.mp4"}, "a.wav"])
        self.assertEqual((inputs["guide"], inputs["source"]), (("g.wav", 2), "s.mp4"))
        self.assertEqual([len(array) for array in inputs["take"]], [2, 3])

    def test_none(self):
        from runner.engine._options import parse_references

        self.assertEqual(core._video_inputs(parse_references(""), self.emit),
                         {"image": [None, None], "references": [], "guide": None})


class SaveVideo(Case):
    def save(self, mod=SimpleNamespace(), **values):
        saved = self.patch(video, "save", mock.Mock())

        result = SimpleNamespace(videos=["frames"], fps=24, audio=None, **values)

        self.assertTrue(core._save_video(result, request(output=self.output), mod, self.emit))

        return saved.call_args.args

    def test_video(self):
        self.assertEqual(self.save(), (self.output, "frames", 24, None, None, video.CRF))

        self.assertEqual(self.lines, ["Saved: " + self.output])

    def test_engine(self):
        self.assertEqual(self.save(SimpleNamespace(CRF=5))[-1], 5)

    def test_latents(self):
        self.save(latents=(np.zeros(1), np.zeros(1)))

        self.assertEqual([line.split(":")[0] for line in self.lines],
                         ["Latent", "Latent", "Saved"])

        settings = video.load_settings(self.output[:-4] + ".video.latent")

        self.assertEqual(settings["prompt"], "a cat")
        self.assertNotIn("output", settings)


class Generate(Case):
    def test_image(self):
        self.assertTrue(self.generate())

        with Image.open(self.output) as image:
            self.assertEqual(image.size, (64, 48))

        call = self.pipe.calls[0]

        self.assertEqual((call["prompt"], call["steps"], call["guidance_scale"]),
                         ("a cat", 2, 1.5))

        self.assertEqual(call["generator"].initial_seed(), 1)

        self.assertEqual([line.split(" (")[0] for line in self.lines],
                         ["loading a model", "model ready", 'generating "a cat"',
                          "  0%|step 0/2", " 50%|step 1/2", "100%|step 2/2",
                          "Saved: " + self.output])

    def test_warm(self):
        # NOTE: The model loads once, a prompt is encoded once.
        for prompt in ("a", "a", "b", "a"):
            self.assertTrue(self.generate(prompt=prompt))

        self.assertEqual((len(self.loads), self.pipe.encoded), (1, ["a", "b"]))

        # NOTE: The pipeline is left as it was.
        self.assertNotIn("progress_bar", vars(self.pipe))

    def test_values(self):
        self.mod.INFERENCE = {"text-to-image": 7}

        self.generate(seed="-1", inference="-1", width="70", height="65", prompt="a" * 70)

        call = self.pipe.calls[0]

        self.assertEqual((call["generator"], call["steps"], call["width"], call["height"]),
                         (None, 7, 64, 64))

        self.assertIn('"%s..."' % ("a" * 60), self.lines[2])

        self.mod.ANY_SIZE = True

        self.generate(width="70")

        self.assertEqual(self.pipe.calls[1]["width"], 70)

    def test_images(self):
        images = helper.save(self.root, b=helper.picture(mode="RGBA"), c=helper.picture())

        self.assertTrue(self.generate(mode="image-to-image", images=images, options="color"))

        self.assertEqual([image.mode for image in self.pipe.calls[0]["image"]], ["RGB", "RGB"])
        self.assertIn("color:", self.lines[-2])

        with Image.open(self.output) as image:
            self.assertEqual(image.mode, "RGB")

    def test_upscaler(self):
        self.mod.UPSCALE = True

        images = helper.save(self.root, b=helper.picture(mode="RGBA"))

        self.assertTrue(self.generate(mode="image-to-image", images=images))

        with Image.open(self.output) as image:
            self.assertEqual((image.mode, image.size), ("RGBA", (64, 48)))

    def test_compute(self):
        self.mod.run = lambda ctx, params, emit: helper.picture()

        self.assertTrue(self.generate())

        self.assertEqual(self.loads, [])

    def test_offloader(self):
        backend = self.backend()

        self.mod.TRANSFORMER = "a"

        self.assertTrue(self.generate(offload="offloader"))

        self.assertEqual([call[0] for call in backend.method_calls],
                         ["supports", "prepare", "reclaim"])

        # NOTE: The image is out, a failure to clean up is only logged.
        backend.reclaim.side_effect = ValueError

        self.assertTrue(self.generate(offload="offloader"))
        self.assertIn("ValueError", self.logs[-1])

    def test_invalid(self):
        backend = self.backend()

        for values, error in ((dict(engine="b"), "unknown engine 'b'"),
                              (dict(mode="image-to-mask"), "does not support mode"),
                              (dict(mode="image-to-image", options="align=a"), "align=a is not"),
                              (dict(offload="a"), "unknown offload 'a'"),
                              (dict(offload="offloader"), "is not wired for offload")):
            with self.subTest(error):
                self.assertFalse(self.generate(**values))
                self.assertIn("ERROR: ", self.lines[0])
                self.assertIn(error, self.lines[0])

        backend.supports.return_value = False

        self.assertFalse(self.generate(offload="offloader"))
        self.assertIn("does not support engine", self.lines[0])

        self.patch(core, "OFFLOAD_BACKENDS", {})

        self.assertFalse(self.generate(offload="offloader"))
        self.assertIn("backend not installed", self.lines[0])

        self.assertEqual(self.loads, [])

    def test_stop(self):
        for reason, lines in (("cancel", ("cancelling on request...", "CANCELLED: ")),
                              ("supersede", ("stopping for a newer", "SUPERSEDED: "))):
            self.assertFalse(self.generate(lambda: reason))

            for line in lines:
                self.assertIn(line, "\n".join(self.lines))

            self.assertFalse(os.path.exists(self.output))

        # NOTE: The next one runs to its end.
        self.assertTrue(self.generate())

    def test_error(self):
        self.pipe.fail = ValueError()

        with self.assertRaises(ValueError):
            self.generate()

        self.pipe.fail = None

        self.assertTrue(self.generate())

    def test_rate(self):
        from tqdm import tqdm

        for rate, text in ((None, "(01:05, ?it/s)"), (4, "(01:05, 4.00it/s)"),
                           (0.5, "(01:05, 2.00s/it)")):
            self.patch(tqdm, "format_dict", {"n": 1, "total": 2, "elapsed": 65, "rate": rate})

            self.generate()

            self.assertEqual(self.lines[-2], " 50%|step 1/2 " + text)

    def test_line(self):
        # NOTE: A step line that can't be sent never costs the image.
        def emit(line):
            if "step 1/2" in line:
                raise OSError

        self.emit = emit

        self.assertTrue(self.generate())

    def test_pipeline(self):
        # NOTE: A pipeline that refuses what diffusers' take.
        class Pipeline(helper.Pipeline):
            _interrupt = False

            set_progress_bar_config = None

            def __setattr__(self, name, value):
                if name == "_interrupt":
                    raise AttributeError

                super().__setattr__(name, value)

            def __delattr__(self, name):
                raise AttributeError

        self.pipe = Pipeline()

        self.assertTrue(self.generate())

    def test_preview(self):
        self.patch(preview, "INTERVAL", 0)

        self.backend("other", preview=lambda *_: Image.new("RGB", (8, 8)))

        self.mod.LATENT = "latent"

        self.assertTrue(self.generate())

        self.assertEqual([", preview" in line for line in self.lines[4:6]], [True, True])

        os.remove(self.output)

        # NOTE: A preview doesn't outlive a failure.
        self.pipe.fail = ValueError()

        with self.assertRaises(ValueError):
            self.generate()

        self.assertFalse(os.path.exists(self.output))

    def test_options(self):
        self.mod.OPTIONS = {"cfg": (1.0, 5.0), "sampler": ("a", "b")}

        self.assertTrue(self.generate(options="cfg=2,sampler=a,preview=none"))

        self.assertEqual((self.pipe.calls[0]["cfg"], self.pipe.calls[0]["sampler"]), ("2", "a"))

        self.assertFalse(self.generate(options="cfg=9"))

        self.assertEqual(self.lines, ["ERROR: a takes cfg=1-5, sampler=a|b"])

    def test_video(self):
        self.mod.MODES = core.VIDEO_MODES
        self.mod.check = mock.Mock()

        result = SimpleNamespace(videos=["frames"], fps=24, audio=None, seed=9)

        self.patch(helper.Pipeline, "__call__",
                   lambda pipe, **kwargs: pipe.calls.append(kwargs) or result)

        save = self.patch(core, "_save_video", mock.Mock(return_value=True))

        self.assertTrue(self.generate(mode="text-to-video", duration="3"))
        self.assertTrue(self.generate(mode="reference-to-video", images="audio=a.wav"))

        self.assertEqual([call["duration"] for call in self.pipe.calls], [3, 5])
        self.assertEqual(self.pipe.calls[1]["references"], ["a.wav"])

        self.assertEqual(save.call_args.args[1]["seed"], "9")

        self.assertFalse(self.generate(mode="text-to-video", options="a=b"))
        self.assertEqual(self.lines, ["ERROR: a takes no option"])

        self.mod.check.side_effect = ValueError("too long")

        self.assertFalse(self.generate(mode="text-to-video"))
        self.assertEqual(self.lines, ["ERROR: too long"])

    def bench(self):
        self.generate()

        return lambda: self.generate(inference="8")


class RealCase(Case):
    """A real pipeline on a tiny model with random weights."""

    def setUp(self):
        from runner.engine import z_image_turbo as mod

        super().setUp()

        self.patch(core, "ENGINES", {mod.ID: mod})
        self.patch(core, "default_folder", lambda: self.root)

        self.addCleanup(core.release_pipe, "test")

        helper.model(os.path.join(self.root, mod.MODEL["model"]))

    def generate(self, **values):
        return super().generate(**{"engine": "z-image-turbo", "width": "32", "height": "32",
                                   "offload": "none", **values})

    def image(self, **values):
        self.assertTrue(self.generate(**values), self.lines)

        with Image.open(self.output) as image:
            return np.asarray(image, int)


class Whole(RealCase):
    def test_image(self):
        expected = self.image()

        self.assertGreater(expected.std(), 10)

        # NOTE: The prompt and the model of the first request are kept.
        np.testing.assert_array_equal(self.image(), expected)

        self.assertTrue(self.lines[0].startswith("generating"))

        self.assertFalse(np.array_equal(self.image(seed="2"), expected))

        if "offloader" in core.OFFLOAD_BACKENDS:
            # NOTE: The offloader only moves the weights, and the previews change nothing.
            for _ in range(2):
                np.testing.assert_allclose(self.image(offload="offloader"), expected, atol=1)

    def bench(self):
        self.generate()

        return lambda: self.generate(inference="4", options="preview=none")


class WholeSteps(RealCase):
    def bench(self):
        self.generate()

        return lambda: self.generate(inference="8", options="preview=none")
