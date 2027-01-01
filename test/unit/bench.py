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

# Counts the instructions and the peak memory of each function that the unit tests measure (the
# bench() of their class), and the instructions and the modules imported by each command when it
# starts. Checks them against benchmark.tsv. A time varies from run to run, these don't. Needs
# valgrind.
#
#   python bench.py <results folder> [module]

import contextlib
import fnmatch
import gc
import glob
import io
import os
import re
import subprocess
import sys
import tracemalloc
import unittest

from concurrent.futures import ThreadPoolExecutor

import helper

UNIT = os.path.dirname(os.path.abspath(__file__))

# NOTE: The percents a value can change by, either way: one that went down has to be kept. The
#       memory can also move by a few KiB, which are Python's own.
TOLERANCE = 5
MARGIN    = 8

# What each command runs before it knows what it is asked, the server up to its port.
STARTS = {
    "cli":     ["--engine", "none", "--output", "none"],
    "check":   [],
    "install": ["--engine", "none"],
    "server":  ["--scan", "--range", "0"]
}

# NOTE: The same code on each processor, where these libraries pick one for it, and one thread:
#       several wait for each other in a loop, which is counted too. Torch makes them whatever
#       OMP_NUM_THREADS, not over the limit.
PROCESSOR = {
    "OMP_THREAD_LIMIT": "1",
    "OPENCV_FOR_THREADS_NUM": "1",
    "ATEN_CPU_CAPABILITY": "default",
    "MKL_CBWR": "COMPATIBLE",
    "OPENBLAS_CORETYPE": "Haswell",
    "GLIBC_TUNABLES": "glibc.cpu.x86_rep_movsb_threshold=0x10000000:"
                      "glibc.cpu.x86_rep_stosb_threshold=0x10000000:"
                      "glibc.cpu.x86_non_temporal_threshold=0x10000000"
}

# The modules of each process, one more has the others. They load what they need: torch takes two
# minutes under valgrind.
SHARES = (("core",), ("comfy_*", "esrgan_upscale", "preview", "server"),
          ("align", "color", "transfer"))


def classes(module="*"):
    """{module.Class: class} of the tests."""
    found = {}

    def visit(suite):
        for test in suite:
            if isinstance(test, unittest.TestSuite):
                visit(test)
            elif isinstance(test, helper.Test):
                found["%s.%s" % (type(test).__module__, type(test).__name__)] = type(test)

    visit(unittest.defaultTestLoader.discover(UNIT, "test_%s.py" % module))

    return {name.replace("test_", "", 1): found[name] for name in sorted(found)}


@contextlib.contextmanager
def ready(test):
    """The call a test measures, made twice already: what it keeps, imports or prepares is
    there."""
    case = test()

    case.setUp()

    try:
        call = case.bench()

        with contextlib.redirect_stdout(io.StringIO()):
            call()
            call()

            gc.collect()

            yield call
    finally:
        case.doCleanups()


def memory(test):
    """The peak memory of a call, in KiB."""
    with ready(test) as call:
        tracemalloc.start()
        call()
        peak = tracemalloc.get_traced_memory()[1] // 1024
        tracemalloc.stop()

    return peak


def run(tests):
    """Under valgrind, which writes its counts and starts over at each getpgrp, a call that
    nothing else makes."""
    gc.disable()

    for test in tests:
        with ready(test) as call:
            os.getpgrp()
            call()
            os.getpgrp()


def valgrind(out, *args, **env):
    """Runs python under callgrind, its counts in the files out*."""
    for path in glob.glob(glob.escape(out) + "*"):
        os.remove(path)

    return subprocess.run(
        ["valgrind", "--tool=callgrind", "--callgrind-out-file=" + out, "--dump-before=getpgrp",
         sys.executable, *args], env={**os.environ, **PROCESSOR, **env}, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True)


def count(path):
    with open(path) as f:
        return int(re.search(r"^(?:totals|summary): (\d+)", f.read(), re.M)[1])


def module_of(name):
    return name.split(".")[-2]


def instructions(results, names):
    """{name: instructions} of the functions, in one process."""
    out = os.path.join(results, "callgrind-" + module_of(names[0]))

    process = valgrind(out, __file__, results, FUNCTIONS=" ".join(names))

    if process.returncode:
        raise RuntimeError(process.stderr)

    return {name: count("%s.%d" % (out, index * 2 + 2)) for index, name in enumerate(names)}


def shares(names):
    """The names of each process."""
    left = list(names)

    for patterns in SHARES:
        share = [name for name in left
                 if any(fnmatch.fnmatch(module_of(name), pattern) for pattern in patterns)]

        left = [name for name in left if name not in share]

        yield share

    yield left


def start(results, name):
    """[instructions, modules] of a command's start."""
    command = ["-m", "runner." + name, *STARTS[name]]

    env = {"PYTHONPYCACHEPREFIX": os.path.join(results, "pycache"),
           "PYTHONDONTWRITEBYTECODE": ""}

    # NOTE: This one also compiles the code, which is not counted after.
    modules = subprocess.run([sys.executable, "-X", "importtime", *command],
                             env={**os.environ, **env}, stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, text=True).stderr.count("import time:")

    out = os.path.join(results, "callgrind-" + name)

    valgrind(out, *command, **env)

    return [count(out), modules]


def measure(results, module, tests):
    """{name: [instructions, KiB or modules]}."""
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        counts = [pool.submit(instructions, results, names) for names in shares(tests) if names]

        starts = {"start." + name: pool.submit(start, results, name)
                  for name in STARTS if module in ("*", "start")}

        counts = {name: value for share in counts for name, value in share.result().items()}

        starts = {name: value.result() for name, value in starts.items()}

    return {**{name: [counts[name], memory(tests[name])] for name in tests}, **starts}


def compare(value, expected):
    """What to say of a value: ok, FAIL, LOWER or NEW."""
    if expected is None:
        return "NEW"

    margins = expected[0] * TOLERANCE / 100, max(expected[1] * TOLERANCE / 100, MARGIN)

    changes = [(now - before) / margin for now, before, margin in zip(value, expected, margins)]

    return "FAIL" if max(changes) > 1 else "LOWER" if min(changes) < -1 else "ok"


def write(path, values, trivial):
    """Writes a benchmark.tsv."""
    with open(path, "w", newline="\n") as f:
        f.write("function\tinstructions\tKiB\n")

        for name, value in sorted(values.items()):
            f.write("%s\t%d\t%d\n" % (name, *value))

        for row in trivial:
            f.write("\t".join(row) + "\n")


def main(results, module="*"):
    if "FUNCTIONS" in os.environ:
        names = os.environ["FUNCTIONS"].split()
        tests = {}

        for name in dict.fromkeys(map(module_of, names)):
            tests.update(classes(name))

        run([tests[name] for name in names])

        return 0

    tests = {name: test for name, test in classes(module).items() if test.bench}

    with open(os.path.join(UNIT, "benchmark.tsv")) as f:
        rows = [line.split("\t") for line in f.read().splitlines()[1:]]

    expected = {row[0]: [int(row[1]), int(row[2])] for row in rows if row[1] != "-"}

    values = measure(results, module, tests)

    failed = False

    for name, value in values.items():
        before = expected.get(name)
        state  = compare(value, before)

        failed |= state != "ok"

        print("%-5s %-48s %15d %9d" % (state, name, *value), end="")

        if before:
            print("   %+.1f%% %+d" % (value[0] * 100 / before[0] - 100, value[1] - before[1]),
                  end="")

        print()

    if failed:
        # NOTE: A change that is meant comes with its new values: this file takes the place of
        #       benchmark.tsv. They don't go up otherwise.
        path = os.path.join(results, "benchmark.tsv")

        write(path, {**expected, **values}, [row for row in rows if row[1] == "-"])

        print("\nFAIL: slower or heavier, LOWER: better, the value to keep, NEW: no value yet.\n"
              "The new values: %s" % path)

    return failed


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
