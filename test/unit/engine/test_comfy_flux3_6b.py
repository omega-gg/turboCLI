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

import os

from unittest import mock

import torch

import helper

from engine import pipeline

from runner.engine import _comfy, comfy_flux3_6b as engine, flux3_6b


def keys():
    """The modules of a tiny FLUX.3 transformer, as diffusers names them."""
    from diffusers import Flux3Transformer2DModel

    with torch.device("meta"):
        model = Flux3Transformer2DModel()

    return {name.removesuffix(".weight") for name in model.state_dict()
            if name.endswith(".weight")}


class BflKey(helper.Test):
    def test_names(self):
        for diffusers, bfl in engine._BFL_PREFIXES:
            self.assertEqual(engine._bfl_key(diffusers + "0.a"), bfl + "0.a")

        self.assertEqual(engine._bfl_key("other.weight"), "other.weight")


class DiffusersKey(helper.Test):
    def test_inverse(self):
        names = keys()

        self.assertGreater(len(names), 50)

        for name in names:
            self.assertEqual(engine._diffusers_key(engine._bfl_key(name + ".")[:-1]), name)


class LoraNames(helper.Test):
    def test_names(self):
        name = engine._bfl_key("transformer_blocks.0.attn.to_q.")[:-1]

        names = engine._lora_names({"diffusion_model." + name: "a", "text_encoder.b": "b"})

        self.assertEqual(set(names.values()), {"a"})
        self.assertEqual(len(names), 2)
        self.assertIn("transformer." + engine._diffusers_key(name), names)

    def bench(self):
        names = ["diffusion_model." + engine._bfl_key(
            "transformer_blocks.%d.attn.to_q." % index)[:-1] for index in range(100)]

        return lambda: engine._lora_names(dict.fromkeys(names))


class PipelineClass(helper.Test):
    def test_class(self):
        self.patch(flux3_6b, "_pipeline_class", lambda: mock.Mock)

        self.assertTrue(issubclass(engine._pipeline_class(), mock.Mock))


class EncodePrompt(helper.Test):
    def test_encode(self):
        pipe = pipeline.bare(engine._pipeline_class(), text_encoder=mock.Mock())

        pipe.text_encoder.encode.return_value = torch.ones(1, 5, 8)

        self.assertEqual(tuple(pipe.encode_prompt("a cat").shape), (1, 5, 8))


class Load(helper.Test):
    def test_load(self):
        vae = self.patch(_comfy, "flux2_vae", mock.Mock())

        backend, files = pipeline.load_comfy(self, engine)

        self.assertEqual(files, ["transformer", "text_encoder", [("user", 0.5)]])
        self.assertEqual(os.path.basename(vae.call_args.args[1]), "vae")

        self.assertIs(backend.load_pipe_comfy.call_args.args[1]["lora_names"],
                      engine._lora_names)
