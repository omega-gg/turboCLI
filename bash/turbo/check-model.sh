#!/bin/bash
set -e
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

#--------------------------------------------------------------------------------------------------
# Functions
#--------------------------------------------------------------------------------------------------

getSky()
{
    if [ -z "$SKY_PATH_BIN" ]; then

        echo "SKY_PATH_BIN is not set" >&2

        return
    fi

    case `uname` in
        MINGW*|MSYS*|CYGWIN*)
            cygpath -u "$SKY_PATH_BIN/gg.omega";;
        *)
            echo "$SKY_PATH_BIN/gg.omega";;
    esac
}

#--------------------------------------------------------------------------------------------------
# Syntax
#--------------------------------------------------------------------------------------------------

if [ $# -gt 1 ]; then

    echo "Usage: check-model [engine | MODES:<mode,...> | ENGINES:<mode> | SETTINGS:<engine>"
    echo "                           | INFO:<engine>]"
    echo ""
    echo "no argument (or 'list'): list the installed engine id(s)"
    echo ""
    echo "engine: an installed id, reports whether it is installed"
    echo ""
    echo "MODES: list the installed engine id(s) supporting ANY of the listed modes, an"
    echo "       upscaler's followed by 'upscaler'"
    echo "       (text-to-image, image-to-image, text-to-video, reference-to-video)"
    echo ""
    echo "ENGINES: every engine supporting the mode, with 'installed' or 'absent', and 'gated'"
    echo "         when its download needs a Hugging Face token"
    echo "         (text-to-image, image-to-image, text-to-video, reference-to-video,"
    echo "         image-to-mask, image-adjust)"
    echo ""
    echo "SETTINGS: the run settings an engine was installed with, one 'key: value' per line"
    echo "          (renderer, dtype, inference, offload, slicing), and 'comfy: <folder>'"
    echo "          for a comfy engine installed inside an existing ComfyUI"
    echo ""
    echo "INFO: what an engine is about and its url, 'description: ...' and 'url: ...',"
    echo "      installed or not"

    exit 1
fi

#--------------------------------------------------------------------------------------------------
# Configuration
#--------------------------------------------------------------------------------------------------

sky="$(getSky)"

bin="${SKY_PATH_TURBOCLI:-$sky/turbo}"

python="${SKY_PATH_PYTHON:-$sky/python}"

engine="${1:-}"

#--------------------------------------------------------------------------------------------------
# Environment
#--------------------------------------------------------------------------------------------------

case `uname` in
    MINGW*|MSYS*|CYGWIN*) export PATH="$python:$PATH";;
    *)                    export PATH="$python/bin:$PATH";;
esac

cd "$bin"

#--------------------------------------------------------------------------------------------------
# Check
#--------------------------------------------------------------------------------------------------

case "$engine" in
    ""|list)
        python -m runner.check;;
    MODES:*)
        python -m runner.check --modes "${engine#MODES:}";;
    ENGINES:*)
        python -m runner.check --engines "${engine#ENGINES:}";;
    SETTINGS:*)
        python -m runner.check --settings "${engine#SETTINGS:}";;
    INFO:*)
        python -m runner.check --info "${engine#INFO:}";;
    *)
        python -m runner.check --engine "$engine";;
esac
