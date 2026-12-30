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

# test/run.sh --free: holds the GPU's memory but the given GiB, until its input closes.
#
#   fill.py <GiB>

import sys

import torch

size = torch.cuda.mem_get_info()[0] - int(float(sys.argv[1]) * 2**30)

held = torch.empty(max(size, 0), dtype=torch.uint8, device="cuda")

print("%.1f GiB free" % (torch.cuda.mem_get_info()[0] / 2**30), flush=True)

sys.stdin.read()
