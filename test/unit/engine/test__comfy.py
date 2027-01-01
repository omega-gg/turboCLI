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

from unittest import mock

import helper

from engine import pipeline

from runner.engine import _comfy


class ByRole(helper.Test):
    def test_files(self):
        folder = self.folder()

        helper.record(folder, vae="models/vae/ae.safetensors")

        self.assertEqual(_comfy.by_role(folder),
                         {"vae": os.path.join(folder, "models", "vae", "ae.safetensors")})

    def test_missing(self):
        with self.assertRaises(FileNotFoundError):
            _comfy.by_role(self.folder())


class Flux2Vae(helper.Test):
    def test_vae(self):
        import torch

        folder = self.folder()

        weights = os.path.join(folder, "vae.safetensors")

        vae = pipeline.flux2_vae(folder, weights)

        result = _comfy.flux2_vae(folder, weights, torch.bfloat16)

        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertFalse(result.training)

        for name, tensor in vae.state_dict().items():
            value = result.state_dict()[name]

            # NOTE: The counters stay integers.
            self.assertEqual(value.is_floating_point(), tensor.is_floating_point())
            self.assertTrue(torch.equal(value, tensor.to(value.dtype)))


class ComfyVae(helper.Test):
    def test_config(self):
        folder = self.folder()

        os.mkdir(os.path.join(folder, "vae"))

        with open(os.path.join(folder, "vae", "config.json"), "w") as f:
            json.dump({"z_dim": 16}, f)

        backend = mock.Mock()

        self.assertIs(_comfy.comfy_vae(folder, "a.safetensors", backend),
                      backend.comfy_vae.return_value)

        backend.comfy_vae.assert_called_once_with("a.safetensors", {"z_dim": 16})
