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

from PIL import Image

import helper

from runner import preview


class Case(helper.Test):
    def setUp(self):
        super().setUp()

        self.output = os.path.join(self.folder(), "a.png")

        self.time = 0.0
        self.logs = []

        self.patch(preview.time, "perf_counter", lambda: self.time)
        self.patch(preview, "log", self.logs.append)

        self.drawn = []

        def draw(clean):
            self.drawn.append(clean)

            return Image.new("RGB", (4, 4))

        # NOTE: The method is the class's, as a scheduler's is.
        self.scheduler = type("Scheduler", (), {"sigmas": [1, 0.5, 0.25, 0],
                                                "step": lambda *args: "result"})()

        self.preview = preview.Preview(self.scheduler, draw, -1, self.output)

    def step(self, time):
        self.time = time

        return self.scheduler.step(2, 0, 10)


class Init(Case):
    def test_hook(self):
        self.assertEqual(self.scheduler.step, self.preview._step)
        self.assertEqual(self.preview.next, preview.INTERVAL)


class Step(Case):
    def test_interval(self):
        fresh = []

        for time in (0.5, 1, 1.5, 2):
            self.assertEqual(self.step(time), "result")

            fresh.append(self.preview.fresh)

        self.assertEqual(fresh, [False, True, False, True])

        # NOTE: The estimate at the sigmas of steps 2 and 4.
        self.assertEqual(self.drawn, [9, 10])

        self.assertTrue(os.path.exists(self.output))

    def test_failure(self):
        self.preview.draw = mock.Mock(side_effect=ValueError)

        for time in (1, 2, 3):
            self.assertEqual(self.step(time), "result")

        self.assertEqual(self.preview.draw.call_count, 1)
        self.assertIn("ValueError", self.logs[0])

    def bench(self):
        self.preview.draw = lambda clean: helper.picture(64, 64)

        def call():
            self.preview.index = 0
            self.preview.next  = 0

            self.step(1)

        return call


class Finish(Case):
    def finish(self, saved):
        self.step(1)

        self.preview.finish(saved)

        self.assertEqual(self.scheduler.step(0, 0, 0), "result")
        self.assertEqual(self.preview.index, 1)

    def test_saved(self):
        self.finish(True)

        self.assertTrue(os.path.exists(self.output))

    def test_new(self):
        self.finish(False)

        self.assertFalse(os.path.exists(self.output))

    def test_previous(self):
        helper.write(self.output)

        self.finish(False)

        with open(self.output) as f:
            self.assertEqual(f.read(), "a.png")

    def test_none(self):
        self.preview.finish(False)

        self.assertFalse(os.path.exists(self.output))
