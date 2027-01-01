#!/bin/sh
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
set -e

#--------------------------------------------------------------------------------------------------
# Settings
#--------------------------------------------------------------------------------------------------

coverage_version="7.18.1"

pyflakes_version="4.1.0"

#--------------------------------------------------------------------------------------------------
# Functions
#--------------------------------------------------------------------------------------------------

# A path as Python reads it (a Windows one under Git Bash).
getPath()
{
    if [ $os = "windows" ]; then cygpath -m "$1"; else echo "$1"; fi
}

checkCode()
{
    # NOTE: core.py clears 'pipe' to free it, pyflakes takes it for a mistake.
    if "$venv" -m pyflakes "$(getPath "$root/runner")" "$(getPath "$unit")" \
                           "$(getPath "$root")"/test/*.py | grep -v "core.py.*'pipe'"; then

        exit 1
    fi
}

#--------------------------------------------------------------------------------------------------
# Syntax
#--------------------------------------------------------------------------------------------------

if [ $# -lt 1 -o $# -gt 2 ] \
   || [ "$1" != "test" -a "$1" != "coverage" -a "$1" != "bench" ]; then

    echo "Usage: unit <test | coverage | bench> [module]"
    echo ""
    echo "test:     runs the unit tests, without a GPU or a model, and measures what they cover"
    echo "coverage: checks what the last tests covered against test/unit/coverage.tsv"
    echo "bench:    counts the instructions and the memory of each function, and checks them"
    echo "          against test/unit/benchmark.tsv (Linux, valgrind)"
    echo ""
    echo "module: only the tests of that file, test_<module>.py"
    echo ""
    echo "examples:"
    echo "    unit test"
    echo "    unit test color"

    exit 1
fi

#--------------------------------------------------------------------------------------------------
# Configuration
#--------------------------------------------------------------------------------------------------

root="$(cd "$(dirname "$0")/.." && pwd)"

unit="$root/test/unit"

results="$root/test/results/unit"

case `uname` in
    MINGW*|MSYS*|CYGWIN*)
        os="windows"
        sky="$(cygpath -u "$SKY_PATH_BIN")/gg.omega"
        venv="$sky/turbo/.venv/Scripts/python"
        separator=";";;
    *)
        os="$(uname)"
        sky="$SKY_PATH_BIN/gg.omega"
        venv="$sky/turbo/.venv/bin/python"
        separator=":";;
esac

tools="$results/tools-$coverage_version-$pyflakes_version"

# NOTE: The runner is the one of this folder, the backend and the packages are the install's. So
#       the install comes last, where Python would look in the current folder first.
export PYTHONPATH="$(getPath "$root")$separator$(getPath "$unit")$separator$(getPath "$tools")\
$separator$(getPath "$sky/turbo")"

export PYTHONSAFEPATH=1

# NOTE: Nothing is written in the install.
export PYTHONDONTWRITEBYTECODE=1

# NOTE: The instruction counts have to be the same on each run.
export PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1

export HF_HUB_OFFLINE=1

export COVERAGE_RCFILE="$(getPath "$unit/coverage.ini")"

#--------------------------------------------------------------------------------------------------
# Tools
#--------------------------------------------------------------------------------------------------

# NOTE: They stay out of the install. Checking the coverage needs no install, only a Python.
if [ ! -d "$tools" ]; then

    python="$sky/python/bin/python3"

    if [ $os = "windows" ]; then python="$sky/python/python"; fi

    if [ ! -x "$python" ]; then python="python3"; fi

    "$python" -m pip install --quiet --target "$(getPath "$tools")" \
              "coverage==$coverage_version" "pyflakes==$pyflakes_version"
fi

#--------------------------------------------------------------------------------------------------
# Run
#--------------------------------------------------------------------------------------------------

if [ $1 = "test" ]; then

    cd "$sky/turbo"

    checkCode

    COVERAGE_FILE="$(getPath "$results/data.$os")" \
    "$venv" -m coverage run -m unittest discover --buffer -s "$(getPath "$unit")" \
                                                 -p "test_${2:-*}.py"

elif [ $1 = "coverage" ]; then

    if [ ! -x "$venv" ]; then venv="python3"; fi

    cd "$root"

    export COVERAGE_FILE="$(getPath "$results/coverage")"

    "$venv" -m coverage combine --quiet --keep "$(getPath "$results")"/data.*
    "$venv" -m coverage html    --quiet -d "$(getPath "$results/html")"
    "$venv" -m coverage json    --quiet -o "$(getPath "$results/report.json")"

    "$venv" test/unit/check.py "$(getPath "$results/report.json")" $2
else
    cd "$sky/turbo"

    "$venv" "$(getPath "$unit/bench.py")" "$(getPath "$results")" $2
fi
