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

import diffusers

from PIL import Image

import helper

from engine import pipeline

from runner.engine import ideogram_4_6 as engine


class PipelineClass(helper.Test):
    def test_class(self):
        self.assertTrue(issubclass(engine._pipeline_class(), diffusers.Ideogram46Pipeline))


class Call(helper.Test):
    def test_size(self):
        call = pipeline.parent_call(self, diffusers.Ideogram46Pipeline)

        pipe = pipeline.bare(engine._pipeline_class())

        image = Image.new("RGB", (64, 32))

        # NOTE: An edit at the size of its input leaves the size to the pipeline.
        for images, width, references, size in ((None, 64, None, (32, 64)),
                                                ([], 64, None, (32, 64)),
                                                ([image], 64, [[image]], (None, None)),
                                                ([image], 96, [[image]], (32, 96))):
            pipe("a", images, 32, width, num_inference_steps=4)

            values = call.call_args.kwargs

            self.assertEqual((values["reference_images"], (values["height"], values["width"])),
                             (references, size))


class Load(helper.Test):
    def test_load(self):
        pipeline.load_stock(self, engine, diffusers.Ideogram46Transformer2DModel)
