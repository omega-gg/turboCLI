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
import re

from unittest import mock

import torch

from safetensors.torch import save_file

import helper

from engine import pipeline

from runner.engine import comfy_flux2_9b_distilled as engine

# The names of a diffusers VAE, and those of the original one.
NAMES = ((r"down_blocks\.(\d)\.resnets", r"down.\1.block"),
         (r"up_blocks\.(\d)\.resnets", r"up.\1.block"), (r"mid_block\.resnets\.0", "mid.block_1"),
         (r"mid_block\.resnets\.1", "mid.block_2"), (r"mid_block\.attentions\.0", "mid.attn_1"),
         ("group_norm", "norm"), (r"to_([qkv])\.", r"\1."), (r"to_out\.0", "proj_out"),
         ("conv_norm_out", "norm_out"), ("conv_shortcut", "nin_shortcut"),
         ("^quant_conv", "encoder.quant_conv"), ("^post_quant_conv", "decoder.post_quant_conv"))


class BuildVae(helper.Test):
    def test_original(self):
        folder = self.folder()

        vae = pipeline.flux2_vae(folder, os.path.join(folder, "a"))

        self.patch(engine, "SMALL_DECODER", vae.config.block_out_channels)

        weights = {}

        for name, tensor in vae.state_dict().items():
            for pattern, text in NAMES:
                name = re.sub(pattern, text, name)

            # NOTE: Its attention is made of convolutions.
            if re.search(r"attn_1\.(q|k|v|proj_out)\.weight", name):
                tensor = tensor[..., None, None]

            weights[name] = tensor.contiguous()

        path = os.path.join(folder, "b")

        save_file(weights, path)

        result = engine._build_vae(folder, path, torch.float32).state_dict()

        for name, tensor in vae.state_dict().items():
            self.assertTrue(torch.equal(result[name], tensor), name)


class Load(helper.Test):
    def test_load(self):
        load = self.patch(engine.base, "load", mock.Mock())

        engine.load("ctx", "params")

        load.assert_called_once_with("ctx", "params", build_vae=engine._build_vae)
