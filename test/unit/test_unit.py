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


# The unit tests themselves: every function of runner/ and of request.sh has its test class.

import ast
import glob
import os
import re

import bench
import helper

from runner import core

UNIT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(UNIT))


def parse(path):
    with open(path, encoding="utf-8") as f:
        return ast.parse(f.read())


def functions(node):
    """The functions of a module, the methods of its classes included, also those a function
    makes. Not the functions inside another, nor those that do nothing."""
    for child in node.body:
        if isinstance(child, ast.ClassDef):
            yield from functions(child)
        elif isinstance(child, ast.FunctionDef):
            if not isinstance(child.body[0], ast.Pass):
                yield child.name

            for inner in ast.walk(child):
                if isinstance(inner, ast.ClassDef):
                    yield from functions(inner)


def class_name(function):
    """Edges for _edges, DoGET for do_GET, GetPath for getPath."""
    return "".join(word[:1].upper() + word[1:] for word in function.split("_"))


class Structure(helper.Test):
    def check(self, names, *test):
        """The test file has a class for each of the functions."""
        path = os.path.join(UNIT, *test)

        classes = {node.name for node in parse(path).body if isinstance(node, ast.ClassDef)} \
                  if os.path.exists(path) else set()

        self.assertEqual({class_name(name) for name in names} - classes, set())

    def modules(self):
        """Each module of runner/, "engine.mask", and the names of its functions."""
        root = os.path.join(ROOT, "runner")

        return [(os.path.relpath(path, root)[:-3].replace(os.sep, "."),
                 set(functions(parse(path))))
                for path in glob.glob(os.path.join(root, "**", "*.py"), recursive=True)]

    def test_functions(self):
        for module, names in self.modules():
            *folder, name = module.split(".")

            with self.subTest(module):
                self.check(names, *folder, "test_%s.py" % name)

    def test_scripts(self):
        with open(os.path.join(ROOT, "bash", "turbo", "request.sh"), encoding="utf-8") as f:
            self.check(re.findall(r"^(\w+)\(\)$", f.read(), re.M), "test_bash.py")

    def test_checkout(self):
        # NOTE: The tests run in an install, which has a runner of its own.
        self.assertTrue(os.path.samefile(os.path.dirname(core.__file__),
                                         os.path.join(ROOT, "runner")))

    def test_benchmarks(self):
        """Every function is measured, or named as one that only passes values along."""
        with open(os.path.join(UNIT, "benchmark.tsv")) as f:
            rows = [line.split("\t") for line in f.read().splitlines()[1:]]

        measured = {row[0] for row in rows if row[1] != "-"}
        trivial  = {"%s.%s" % (row[0], name) for row in rows if row[1] == "-"
                    for name in row[2].split()}

        tests = {name: test.bench for name, test in bench.classes().items()}

        expected = {"%s.%s" % (module, class_name(name)) for module, names in self.modules()
                    for name in names}

        self.assertEqual(expected - measured - trivial, set())

        # NOTE: And no row is left behind by a function that went away.
        self.assertEqual({name for name in trivial if tests.get(name, True)}, set())

        self.assertEqual({name for name in measured if name.split(".")[0] != "start"},
                         {name for name, test in tests.items() if test})
