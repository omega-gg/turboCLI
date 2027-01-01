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

from unittest import mock

import helper

from runner.engine import comfy_qwen_image_2_1_turbo as engine


class Load(helper.Test):
    def test_schedule(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        pipe = self.patch(engine.base, "load", mock.Mock()).return_value

        pipe.scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, shift=3)

        self.assertIs(engine.load("ctx", "params"), pipe)

        self.assertEqual((pipe.scheduler.config.use_dynamic_shifting,
                          pipe.scheduler.config.shift), (False, 1))

        pipe.register_to_config.assert_called_once_with(sample_sigmas=engine.SAMPLE_SIGMAS)
