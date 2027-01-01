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

from types import SimpleNamespace
from unittest import mock

import torch

import helper

from engine import pipeline

from runner.engine import _comfy, comfy_ideogram_4_6 as engine


class PipelineClass(helper.Test):
    def test_class(self):
        from diffusers import Ideogram46Pipeline

        self.assertTrue(issubclass(engine._pipeline_class(), Ideogram46Pipeline))


class EncodePrompt(helper.Test):
    def test_encode(self):
        cls = engine._pipeline_class()

        pipeline.accepts(self, type(cls.__name__, (cls.__mro__[2],), dict(vars(cls))),
                         "encode_prompt")

        for references, grids, length in ((None, [], 5), (torch.ones(3, 8), [(1, 3)], 8)):
            pipe = pipeline.bare(
                cls, text_encoder=mock.Mock(),
                _encode_reference_images=lambda self, images, device: (references, grids))

            pipe.text_encoder.encode.return_value = torch.ones(1, 5, 8)

            result = pipe.encode_prompt("a", [["b"]], 2, 2, 512, torch.device("cpu"))

            self.assertEqual(result[-1], length)

            if references is not None:
                # NOTE: The references come after the text.
                self.assertEqual(result[1][0, :, 0].tolist(), [0] * 5 + [1] * 3)


class PrepareLatents(helper.Test):
    def test_noise(self):
        cls = engine._pipeline_class()

        pipeline.accepts(self, type(cls.__name__, (cls.__mro__[2],), dict(vars(cls))),
                         "prepare_latents")

        pipe = pipeline.bare(cls, scheduler=SimpleNamespace(sigmas=[2.0]))

        def generator():
            return torch.Generator().manual_seed(1)

        latents = pipe.prepare_latents(1, 6, 16, torch.float32, "cpu", generator())

        noise = torch.randn((4, 2, 2, 6), generator=generator())

        self.assertEqual(tuple(latents.shape), (1, 6, 16))
        self.assertEqual(latents[0, 5, 1].item(), noise[1, 0, 0, 5].item() * 2)


class SetStatistics(helper.Test):
    def test_statistics(self):
        random = torch.Generator().manual_seed(0)

        mean, std, scale, shift = (torch.rand(8, generator=random) + 0.1 for _ in range(4))

        vae = SimpleNamespace(config=SimpleNamespace(batch_norm_eps=1e-4), bn=SimpleNamespace(
            running_mean=mean, running_var=std ** 2 - 1e-4))

        engine._set_statistics(vae, SimpleNamespace(scale=scale, shift=shift))

        # NOTE: What the pipeline makes of a latent, in its own order of the channels.
        order = torch.arange(8).reshape(-1, 2, 2).permute(1, 2, 0).flatten()

        latent = torch.rand(8, generator=random)

        result = latent[order] * (vae.bn.running_var + 1e-4).sqrt() + vae.bn.running_mean

        torch.testing.assert_close(result, (((latent - shift) / scale) * std + mean)[order])


class Load(helper.Test):
    def test_load(self):
        self.patch(_comfy, "flux2_vae", mock.Mock())

        statistics = self.patch(engine, "_set_statistics", mock.Mock())

        backend, files = pipeline.load_comfy(self, engine)

        pipe = backend.load_pipe_comfy.return_value

        self.assertEqual(files, ["transformer", "text_encoder", [("user", 0.5)]])

        statistics.assert_called_once_with(pipe.vae, pipe.transformer.latent_format)
