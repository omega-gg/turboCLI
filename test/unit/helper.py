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

# What the unit tests share (test/unit.sh).

import importlib.util
import json
import os
import sys
import tempfile
import unittest

from types import SimpleNamespace
from unittest import mock

import numpy as np

from PIL import Image


class Test(unittest.TestCase):
    """The test of one function of runner/, the class named after it: Edges for _edges. Its
    bench(), when the function does real work, returns the call that bench.py measures."""

    bench = None

    def setUp(self):
        self.lines = []  # what the function emits

        self.emit = self.lines.append

    def folder(self):
        """A temporary folder, removed after the test."""
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

        self.addCleanup(folder.cleanup)

        return os.path.realpath(folder.name)

    def patch(self, target, name, value):
        """Replaces an attribute for the time of the test."""
        patch = mock.patch.object(target, name, value, create=True)

        self.addCleanup(patch.stop)

        return patch.start()

    def test_bench(self):
        # NOTE: The benchmarks run once here, so they can't break silently.
        if self.bench:
            self.bench()()


def picture(width=256, height=256, mode="RGB", seed=0):
    """A picture with edges, plain areas and every tone: blocks of random colors, softened."""
    random = np.random.default_rng(seed)

    blocks = random.integers(0, 256, (height // 24 + 2, width // 24 + 2, len(mode)), np.uint8)

    image = np.repeat(np.repeat(blocks, 24, 0), 24, 1)[:height, :width]

    return Image.fromarray(image.squeeze(), mode).resize((width, height), Image.BICUBIC)


def save(folder, **pictures):
    """Saves each picture in the folder as <name>.png. Returns their paths, as images= takes
    them."""
    paths = [os.path.join(folder, name + ".png") for name in pictures]

    for path, image in zip(paths, pictures.values()):
        image.save(path)

    return ",".join(paths)


def device(test, name):
    """Gives the test a GPU, "cuda" or "mps", that the CPU stands in for."""
    import torch

    from torch.overrides import TorchFunctionMode

    def cpu(value):
        found = isinstance(value, (str, torch.device)) and str(value).split(":")[0] == name

        return torch.device("cpu") if found else value

    class Mode(TorchFunctionMode):
        def __torch_function__(self, function, types, args=(), kwargs=None):
            return function(*map(cpu, args),
                            **{key: cpu(value) for key, value in (kwargs or {}).items()})

    test.patch(torch.cuda if name == "cuda" else torch.backends.mps, "is_available",
               lambda: True)

    test.enterContext(Mode())


def record(folder, **files):
    """The engine.json of a comfy engine in the folder, each role with its file there."""
    with open(os.path.join(folder, "engine.json"), "w") as f:
        json.dump({"comfy": {"root": folder, "components": [
            {"role": role, "path": path} for role, path in files.items()]}}, f)


class Hub:
    """Hugging Face, its downloads written from `files`, {repository: [path, ...]}, and kept in
    `calls`. A file holds its own name. `cache` has two repositories, None when there is none."""

    def __init__(self, test):
        import huggingface_hub

        self.files = {}
        self.calls = []
        self.cache = mock.Mock(repos=[
            SimpleNamespace(repo_id=name, revisions=[SimpleNamespace(commit_hash=name)])
            for name in ("base/Base", "other")])

        test.patch(huggingface_hub, "snapshot_download", self.snapshot)
        test.patch(huggingface_hub, "hf_hub_download", self.download)
        test.patch(huggingface_hub, "scan_cache_dir", self.scan)

    def snapshot(self, repo_id, revision, local_dir, allow_patterns=None, ignore_patterns=None):
        from huggingface_hub.utils import filter_repo_objects

        self.calls.append((repo_id, revision))

        for path in filter_repo_objects(self.files[repo_id], allow_patterns=allow_patterns,
                                        ignore_patterns=ignore_patterns):
            write(os.path.join(local_dir, path))

        write(os.path.join(local_dir, ".cache", "a"))

    def download(self, repo_id, filename, revision, local_dir):
        self.calls.append((repo_id, filename, revision))

        return write(os.path.join(local_dir, filename))

    def scan(self):
        from huggingface_hub.errors import CacheNotFound

        if self.cache is None:
            raise CacheNotFound("", "")

        return self.cache


def write(path):
    """Writes a small file, its folders made."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write(os.path.basename(path))

    return path


def files(folder):
    """The files of a folder, in order."""
    return sorted(os.path.relpath(os.path.join(path, name), folder).replace(os.sep, "/")
                  for path, _, names in os.walk(folder) for name in names)


def install(test):
    """An empty install in a temporary folder, its path returned."""
    from runner import install

    folder = test.folder()

    test.patch(install, "default_folder", lambda: os.path.join(folder, "model"))
    test.patch(install, "engine_folder",  lambda: os.path.join(folder, "engine"))

    return folder


class Pipeline:
    """What a generation needs of a diffusers pipeline, without a model: `calls` holds the
    arguments of each run, `encoded` the prompts that went through the text encoder. `fail`
    is raised at the second step."""

    images = None
    fail   = None

    def __init__(self, scheduler=None):
        self.scheduler = scheduler or type("Scheduler", (), {
            "sigmas": [1.0] * 100, "step": lambda self, velocity, timestep, sample: sample})()

        self.vae     = mock.Mock()
        self.device  = "cpu"
        self.calls   = []
        self.encoded = []
        self.config  = {}

    def set_progress_bar_config(self, **config):
        self.config = config

    def progress_bar(self, total):
        from tqdm import tqdm

        return tqdm(total=total, **self.config)

    def encode_prompt(self, prompt):
        import torch

        self.encoded.append(prompt)

        return torch.ones(2), [torch.ones(1, dtype=torch.int64)], None

    def __call__(self, prompt, num_inference_steps, callback_on_step_end, **kwargs):
        self.calls.append(dict(kwargs, prompt=prompt, steps=num_inference_steps))

        self.encode_prompt(prompt)

        size = kwargs["width"], kwargs["height"]

        with self.progress_bar(total=num_inference_steps) as bar:
            for index in range(num_inference_steps):
                if self.fail and index == 1:
                    raise self.fail

                if not self._interrupt:
                    self.scheduler.step(0, 0, 0)

                    callback_on_step_end(self, index, 0, {})
                    bar.update()

        return SimpleNamespace(images=self.images or [Image.new("RGB", size, "red")])


def model(folder):
    """Saves a Z-Image model of a few thousand random weights, as Hugging Face has the real
    one: a generation goes through diffusers, transformers and the offloader for real."""
    import diffusers
    import tokenizers
    import torch
    import transformers

    torch.manual_seed(0)

    words = tokenizers.models.WordLevel({"<pad>": 0, "<unk>": 1, "a": 2, "cat": 3}, "<unk>")

    tokenizer = tokenizers.Tokenizer(words)

    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()

    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer,
                                                     pad_token="<pad>", unk_token="<unk>")

    tokenizer.chat_template = "{% for message in messages %}{{ message.content }}{% endfor %}"

    text_encoder = transformers.Qwen3Model(transformers.Qwen3Config(
        vocab_size=8, hidden_size=16, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8))

    transformer = diffusers.ZImageTransformer2DModel(
        in_channels=16, dim=32, n_layers=2, n_refiner_layers=1, n_heads=2, n_kv_heads=2,
        cap_feat_dim=16, axes_dims=[8, 4, 4], axes_lens=[256, 32, 32])

    vae = diffusers.AutoencoderKL(
        down_block_types=["DownEncoderBlock2D"] * 2, up_block_types=["UpDecoderBlock2D"] * 2,
        block_out_channels=[32, 64], latent_channels=16, scaling_factor=0.36, shift_factor=0.11)

    diffusers.ZImagePipeline(diffusers.FlowMatchEulerDiscreteScheduler(shift=3.0), vae,
                             text_encoder, tokenizer, transformer).save_pretrained(folder)


def server(test, *args, token=""):
    """Starts runner/server.py on a free port, for the time of the test. Returns its module, with
    its `port` and the lines it logs, `logs`."""
    import http.server
    import threading

    from runner import core

    spec = importlib.util.find_spec("runner.server")

    module = importlib.util.module_from_spec(spec)

    module.logs = []

    ready = threading.Event()

    def log(line):
        module.logs.append(line)

        if line.startswith("Press"):
            ready.set()

    class Server(http.server.ThreadingHTTPServer):
        def server_bind(self):
            # NOTE: The tests stay on this machine, a shared server too.
            module.address = self.server_address

            self.server_address = ("127.0.0.1", self.server_address[1])

            super().server_bind()

        def serve_forever(self):
            # NOTE: It stops at once, not after half a second.
            super().serve_forever(0.01)

    test.patch(core, "log", log)
    test.patch(http.server, "ThreadingHTTPServer", Server)
    test.patch(sys, "argv", ["server", "--port", "0", "--timeout", "0", *args])

    test.enterContext(mock.patch.dict(os.environ, TURBOCLI_TOKEN=token))

    thread = threading.Thread(target=spec.loader.exec_module, args=(module,), daemon=True)

    thread.start()

    if not ready.wait(60):
        raise RuntimeError("the server did not start")

    def stop():
        module.httpd.shutdown()

        thread.join()

    test.addCleanup(stop)

    module.port = module.httpd.server_address[1]

    return module
