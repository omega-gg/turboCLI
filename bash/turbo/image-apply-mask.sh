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

getOs()
{
    case `uname` in
    MINGW*|MSYS*|CYGWIN*) os="windows";;
    Darwin*)              os="macOS";;
    Linux*)               os="linux";;
    *)                    os="other";;
    esac

    type=`uname -m`

    if [ $type = "x86_64" ]; then

        if [ $os = "windows" ]; then

            echo win64
        else
            echo $os
        fi

    elif [ $os = "windows" ]; then

        echo win32
    else
        echo $os
    fi
}

getPath()
{
    path="$1"

    if [ "${path#/}" = "$path" ] && [ "${path#?:[\\/]}" = "$path" ]; then

        path="$PWD/$path"
    fi

    if [ "$os" = "windows" ]; then

        # NOTE: Python does not handle backslash.
        cygpath -w "$path" | sed 's|\\|/|g'
    else
        echo "$path"
    fi
}

# NOTE windows: curl breaks the accents in its arguments so we pass the fields through stdin.
getFields()
{
    awk 'BEGIN {
        for (i = 1; i < ARGC; i++)
        {
            field = ARGV[i]

            gsub(/[\\"]/, "\\\\&", field)
            gsub(/\n/,    "\\n",   field)

            print "data-urlencode = \"" field "\""
        }
    }' "$@"
}

#--------------------------------------------------------------------------------------------------
# Syntax
#--------------------------------------------------------------------------------------------------

if [ $# -lt 3 -o $# -gt 5 ] \
   || \
   [ "$1" != "composite" -a "$1" != "putalpha" -a "$1" != "trim" ]; then

    echo "Usage: image-apply-mask <mode> <input images> <output image> [options] [server]"
    echo ""
    echo "Apply a precomputed mask (from image-to-mask). Torch-free (PIL, no GPU)."
    echo ""
    echo "mode: composite  paste the input's masked region onto a reference (needs a reference)"
    echo "      putalpha   write the mask as the input's alpha channel (an RGBA cutout)"
    echo "      trim       crop the input to what shows, with a margin of transparency around it"
    echo ""
    echo "input images: separated by a comma -- input,mask for putalpha; input,mask,reference for"
    echo "              composite (the reference is shown where the mask is black); input alone"
    echo "              for trim."
    echo ""
    echo "options: key=value,... -- trim takes pad=N, the most transparency it keeps on a side"
    echo "         (pixels, 32 by default), and speck=N, the size under which a separate blob is"
    echo "         left out as a speck of the mask (pixels, 0 by default: off, all of it stays)"
    echo ""
    echo "server: host:port (or port for 127.0.0.1) of a rendering server"
    echo ""
    echo "examples:"
    echo "    image-apply-mask putalpha  photo.png,matte.png cutout.png"
    echo "    image-apply-mask composite edited.png,mask.png,original.png output.png"
    echo "    image-apply-mask trim      cutout.png trimmed.png pad=32,speck=1024"

    exit 1
fi

#--------------------------------------------------------------------------------------------------
# Configuration
#--------------------------------------------------------------------------------------------------

sky="$(getSky)"

bin="${SKY_PATH_TURBOCLI:-$sky/turbo}"

python="${SKY_PATH_PYTHON:-$sky/python}"

mode="$1"

if [ $# -ge 4 ]; then options="$4"; fi

if [ $# -ge 5 ]; then server="$5"; fi

host=$(getOs)

if [ $host = "win32" -o $host = "win64" ]; then

    os="windows"
else
    os="default"
fi

path=$(getPath "$3")

#--------------------------------------------------------------------------------------------------
# Images
#--------------------------------------------------------------------------------------------------

separator=","

temp=$IFS

IFS="$separator"

for p in $2; do

    image=$(getPath "$p")

    images="$images$image$separator"
done

IFS=$temp

images="${images%$separator}"

#--------------------------------------------------------------------------------------------------
# Server
#--------------------------------------------------------------------------------------------------

if [ -n "$server" ]; then

    case "$server" in
        *:*) host="${server%:*}"; port="${server##*:}";;
        *)   host="127.0.0.1";    port="$server";;
    esac

    base="http://$host:$port"

    echo "Using server at $base"

    stream=$(mktemp)

    getFields "engine=mask-apply" \
              "mode=image-apply-mask" \
              "images=$images" \
              "output=$path" \
              "options=mode=$mode,$options" \
              "renderer=cpu" \
              "offload=none" \
              | curl -sS -N --max-time "3600" -K - "$base/generate" | tee "$stream"

    if grep -q '^Saved: ' "$stream"; then

        rm -f "$stream"

        exit 0
    fi

    echo "Server request failed"

    rm -f "$stream"

    exit 1
fi

#--------------------------------------------------------------------------------------------------
# Environment
#--------------------------------------------------------------------------------------------------

case `uname` in
    MINGW*|MSYS*|CYGWIN*) export PATH="$python:$PATH";;
    *)                    export PATH="$python/bin:$PATH";;
esac

cd "$bin"

if [ -f ".venv/Scripts/activate" ]; then

    # Windows / Git Bash
    . ".venv/Scripts/activate"
else
    . ".venv/bin/activate"
fi

#--------------------------------------------------------------------------------------------------
# Run
#--------------------------------------------------------------------------------------------------

python -m runner.cli \
       --engine "mask-apply" \
       --mode "image-apply-mask" \
       --images "$images" \
       --output "$path" \
       --options "mode=$mode,$options" \
       --renderer "cpu" \
       --offload none
