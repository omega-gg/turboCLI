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

# Step previews: while an image samples, a small picture of what it is becoming is written to its
# output file, each one replacing the last until the image itself does. Every engine steps its
# pipeline's scheduler, so one hook there serves them all; the picture comes from an offload
# backend's `preview`, off the engine's LATENT. See doc/image-preview-plan.md.

import time
import traceback
from pathlib import Path

from .core import log

# NOTE: Seconds before the first preview and between two, at least. Each waits for the GPU, which
#       a fast one, with several steps a second, would feel.
INTERVAL = 1.0


class Preview:
    """The previews of one generation, from here to finish(). `draw` makes the picture of a
    denoised estimate; `sign` is the way to it along the velocity."""

    def __init__(self, scheduler, draw, sign, output):
        self.scheduler, self.step = scheduler, scheduler.step
        self.draw, self.sign = draw, sign
        self.output = output

        self.index = 0
        self.fresh = False  # whether the last step wrote one, which its line says
        self.previous = None  # what the first preview replaced, b"" for no file
        self.next = time.perf_counter() + INTERVAL  # when the next preview is due

        scheduler.step = self._step

    def _step(self, velocity, timestep, sample, *args, **kwargs):
        result = self.step(velocity, timestep, sample, *args, **kwargs)
        self.fresh = False

        if time.perf_counter() >= self.next:
            # NOTE: A preview never costs the render: a failure only ends them.
            try:
                sigma = float(self.scheduler.sigmas[self.index])
                image = self.draw(sample + self.sign * sigma * velocity)

                if self.previous is None:
                    path = Path(self.output)
                    self.previous = path.read_bytes() if path.exists() else b""

                image.save(self.output)
                self.fresh = True
                self.next = time.perf_counter() + INTERVAL
            except Exception:
                log(traceback.format_exc())

                self.next = float("inf")

        self.index += 1

        return result

    def finish(self, saved):
        """Unhook the scheduler. Without an image saved, the output file is what it was."""
        del self.scheduler.step

        if saved or self.previous is None:
            return

        if self.previous:
            Path(self.output).write_bytes(self.previous)
        else:
            Path(self.output).unlink(missing_ok=True)
