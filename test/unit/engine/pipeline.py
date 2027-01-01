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

# What the tests of the engines' pipelines share: stand-in models, and the checks that several
# engines need. diffusers and transformers are the real ones.

import ast
import copy
import inspect
import json
import os
import textwrap

from unittest import mock

import torch

import helper

from runner import core


def context(backend=None, model="model", loras=()):
    return core.Ctx("cpu", "offloader" if backend else "none", backend, model, loras)


def flux2_vae(folder, weights):
    """A tiny FLUX.2 VAE: its config in the folder, as a scaffold has it, and its weights."""
    from diffusers import AutoencoderKLFlux2
    from safetensors.torch import save_file

    vae = AutoencoderKLFlux2(block_out_channels=(4,), down_block_types=("DownEncoderBlock2D",),
                             up_block_types=("UpDecoderBlock2D",), latent_channels=4,
                             norm_num_groups=2, layers_per_block=1)

    vae.save_config(os.path.join(folder, "vae"))

    save_file(vae.state_dict(), weights)

    return vae


def scaffold(test, mod):
    """The folder of an installed comfy engine, its files named after their role."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    folder = test.folder()

    helper.record(folder, **{component["role"]: component["role"]
                             for component in mod.COMFY["components"]})

    FlowMatchEulerDiscreteScheduler().save_pretrained(os.path.join(folder, "scheduler"))

    for path, config in (("transformer/config.json", {"a": 1}), ("vae/config.json", {"z_dim": 16}),
                         ("model_index.json", {"is_distilled": True, "patch_size": 2})):
        with open(helper.write(os.path.join(folder, *path.split("/"))), "w") as f:
            json.dump(config, f)

    return folder


def load_comfy(test, mod, params=None, folder=None):
    """Loads a comfy engine on a stand-in backend, with a LoRA of the user. Returns the backend
    and the files it got by name: the transformer's, the text encoder's, the LoRAs."""
    folder = folder or scaffold(test, mod)
    params = params or {"engine": mod.ID, "mode": "text-to-image"}

    with test.assertRaisesRegex(RuntimeError, "requires an offload backend"):
        mod.load(context(model=folder), params)

    backend = mock.Mock()

    result = mod.load(context(backend, folder, [("user", 0.5)]), params)

    test.assertIs(result, backend.load_pipe_comfy.return_value)

    call = backend.load_pipe_comfy.call_args

    models = [model and os.path.basename(model["file"]) for model in call.args[1:3]]

    loras = [(os.path.basename(path), weight) for path, weight in call.kwargs["lora_files"]]

    return backend, models + [loras]


def load_stock(test, mod, transformer, params=None):
    """Loads a stock engine on a stand-in backend, then without one."""
    cls = test.patch(mod, "_pipeline_class", mock.Mock()).return_value

    if isinstance(transformer, str):
        cls.transformer_class = transformer

    backend = mock.Mock()

    mod.load(context(backend, loras=[("user", 0.5)]), params or {})

    backend.load_pipe.assert_called_once_with("model", torch.float32, cls, transformer,
                                              device="cpu", lora_files=[("user", 0.5)])

    pipe = mod.load(context(loras=[("user", 0.5)]), params or {})

    test.assertIs(pipe, cls.from_pretrained.return_value)

    cls.from_pretrained.assert_called_once_with("model", torch_dtype=torch.float32,
                                                use_safetensors=True, low_cpu_mem_usage=True)

    pipe.set_adapters.assert_called_once_with(["lora0"], adapter_weights=[0.5])


def bare(cls, **values):
    """An instance of a pipeline that has no model, with these attributes."""
    return type(cls.__name__, (cls,), {"__init__": lambda self: None,
                                       "_execution_device": torch.device("cpu"), **values})()


def accepts(test, cls, name):
    """Checks that a method our pipeline replaces takes what diffusers' own pipeline gives it."""
    parent = cls.__mro__[1]

    test.assertTrue(hasattr(parent, name))

    source = ast.parse(textwrap.dedent(inspect.getsource(parent)))

    calls = [node for node in ast.walk(source) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == "self." + name]

    test.assertTrue(calls)

    for call in calls:
        inspect.signature(getattr(cls, name)).bind(
            None, *call.args, **{keyword.arg: None for keyword in call.keywords})


def parent_call(test, cls):
    """Replaces the call of the diffusers pipeline under ours. What it gets is checked against
    its real arguments."""
    call = mock.create_autospec(cls.__call__)

    test.patch(cls, "__call__", lambda *args, **kwargs: call(*args, **kwargs))

    return call


def transformer():
    """A stand-in transformer: what it predicts is 0."""
    return mock.MagicMock(side_effect=lambda latents, *_, **__: (torch.zeros_like(latents),))


class Scheduler:
    """A stand-in scheduler, of ComfyUI's or diffusers' kind."""

    scheduler = "simple"
    seed      = None

    def set_timesteps(self, count, device, denoise=1.0):
        self.denoise   = denoise
        self.timesteps = torch.linspace(1, 1 / count, count)
        self.sigmas    = torch.linspace(1, 0, count + 1)

    def step(self, velocity, timestep, latents, return_dict=False):
        return (latents - velocity,)


def check_loop(test, pipe, result="images", **kwargs):
    """Runs a pipeline's own loop: its steps, its seed, a stop. Returns what it makes."""
    steps = []

    def step(pipeline, index, timestep, values):
        steps.append(index)

        pipeline._interrupt = stop

        return values

    stop = False

    kwargs = {"num_inference_steps": 3, **kwargs}

    # NOTE: Without a seed it takes one of its own.
    pipe(**kwargs)

    out = pipe(callback_on_step_end=step, generator=torch.Generator().manual_seed(7), **kwargs)

    test.assertEqual(steps, [0, 1, 2])

    stop = True

    stopped = pipe(callback_on_step_end=step, generator=torch.Generator().manual_seed(7),
                   **kwargs)

    test.assertEqual((steps[3:], getattr(stopped, result)), ([0], []))

    pipe._interrupt = False

    return out


def check_parts(test, cls, parts):
    """Runs a pipeline's from_pretrained: each of the parts, {component: its from_pretrained},
    is read from its folder, offline, and a transformer already there is kept."""
    test.patch(cls, "__init__", lambda self, *args: None)

    for transformer in (None, mock.Mock()):
        for part in parts.values():
            part.reset_mock()

        test.assertIsInstance(cls.from_pretrained("model", transformer, torch.float16), cls)

        for name, part in parts.items():
            test.assertEqual(part.called, name != "transformer" or transformer is None, name)

            for call in part.call_args_list:
                test.assertEqual(call.args, ("model",))

    return parts


def check_bar(test, pipe):
    """A stop ends a pipeline's loop from its progress bar."""
    pipe._interrupt = True

    with test.assertRaises(Exception) as error:
        pipe._bar(total=2).update()

    test.assertEqual(type(error.exception).__name__, "Stop")


class Part(torch.nn.Module):
    """A stand-in component of diffusers' modular pipelines."""

    device = torch.device("cpu")


def check_modular(test, pipe, outputs, **kwargs):
    """Runs a pipeline over diffusers' modular blocks, the blocks giving `outputs`: what they are
    asked is what they take and make, their progress bar is ours, a stop ends them. Returns the
    result, the stopped one and what the blocks got."""
    blocks = pipe._pipe.blocks

    test.assertEqual(str(pipe._pipe._execution_device), "cpu")

    inputs = {value.name for value in blocks.inputs}
    made   = {value.name for value in blocks.outputs}

    workflows = blocks.sub_blocks["denoise"].sub_blocks.values()

    calls = []
    steps = []

    def run(output, **values):
        test.assertLessEqual(set(values), inputs)
        test.assertLessEqual({output} if isinstance(output, str) else set(output), made)

        calls.append(values)

        for workflow in workflows:
            bar = workflow.sub_blocks["denoise"].progress_bar(total=2)

            bar.update()
            bar.update()

        return copy.deepcopy(outputs)

    def step(pipeline, index, timestep, values):
        steps.append(index)

        pipeline._interrupt = stop

    pipe._pipe = run

    stop = False

    pipe(**kwargs)

    test.assertEqual(steps, [])

    result = pipe(callback_on_step_end=step, **kwargs)

    test.assertEqual(steps, list(range(2 * len(workflows))))

    stop = True

    stopped = pipe(callback_on_step_end=step, **kwargs)

    test.assertEqual(steps[-1], 0)

    return result, stopped, calls[0]
