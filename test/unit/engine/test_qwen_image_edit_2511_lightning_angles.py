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

import helper

from runner.engine import qwen_image_edit_2511_lightning_angles as engine


class ExtraKey(helper.Test):
    def test_prompt(self):
        # NOTE: The prompt of an angle has its own LoRA, so the model loads again.
        self.assertEqual(engine.extra_key({"prompt": "<sks> front view"}), (True,))
        self.assertEqual(engine.extra_key({"prompt": "a cat"}), (False,))


class Loras(helper.Test):
    def test_declared(self):
        files = [lora["file"] for lora in engine.LORAS]

        for prompt, count in (("a cat", 1), ("<sks> front view", 2)):
            self.assertEqual([name for name, _ in engine.loras({"prompt": prompt})],
                             files[:count])
