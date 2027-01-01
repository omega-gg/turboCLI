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

# Checks the coverage report of test/unit.sh: every function called, and no module under its
# minimum in coverage.tsv (module, percents of the lines and branches).
#
#   python check.py <report.json> [module]

import json
import os
import sys


def main(report, only=None):
    with open(os.path.join(os.path.dirname(__file__), "coverage.tsv")) as f:
        minimums = dict(line.split("\t") for line in f.read().splitlines()[1:])

    with open(report) as f:
        files = json.load(f)["files"]

    failed = False

    for path, file in sorted(files.items()):
        module = path.replace("\\", "/").removeprefix("runner/").removesuffix(".py")

        if only not in (None, module.split("/")[-1]):
            continue

        percents = file["summary"]["percent_covered"]
        minimum  = float(minimums.get(module, 100))

        uncalled = [name for name, function in file["functions"].items()
                    if function["summary"]["num_statements"]
                    and not function["summary"]["covered_lines"]]

        ok = percents >= minimum and not uncalled

        failed |= not ok

        print("%-4s %-40s %6.2f%% (%g)" % ("ok" if ok else "FAIL", module, percents, minimum))

        if uncalled:
            print("     never called: %s" % ", ".join(uncalled))

        if file["missing_lines"]:
            print("     lines: %s" % ", ".join(map(str, file["missing_lines"])))

        if file["missing_branches"]:
            print("     branches: %s" % ", ".join("%d-%d" % tuple(branch)
                                                  for branch in file["missing_branches"]))

    return failed


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
