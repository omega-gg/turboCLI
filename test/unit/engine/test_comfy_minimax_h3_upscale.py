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

from runner.engine import comfy_minimax_h3_upscale as engine


class Check(helper.Test):
    def test_take(self):
        for images in ("latent=a.video.latent", "source=a.mp4", "image=b.png,source=a.mp4"):
            engine.check({"engine": "a", "images": images})

        for images in ("", "a.png", "video=a.mp4"):
            with self.subTest(images), self.assertRaisesRegex(ValueError, "a renders a take"):
                engine.check({"engine": "a", "images": images})
