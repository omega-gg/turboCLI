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
# Settings
#--------------------------------------------------------------------------------------------------

prompt="none"

width="512"

height="512"

seed="-1"

inference="-1"

offload="offloader"

slicing="none"

loras="none"

options=""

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

if [ $# -lt 4 -o $# -gt 14 ] \
   || \
   [ "$2" != "cpu" -a "$2" != "cuda" -a "$2" != "mps" ] \
   || \
   [ $# -ge 11 -a "${11}" != "none" -a "${11}" != "slice" ]; then

    echo "Usage: image-to-image <engine> <renderer> <input images> <output image>"
    echo "                      [prompt = $prompt] [width = $width] [height = $height]"
    echo "                      [seed = $seed] [inference = $inference]"
    echo "                      [offload = $offload] [slicing = $slicing]"
    echo "                      [loras = $loras]"
    echo "                      [options] [server]"
    echo ""
    echo "engine: flux2-4b"
    echo "        flux2-9b"
    echo "        flux3-6b"
    echo "        ideogram-4-6"
    echo "        minimax-h3-image"
    echo "        comfy-flux2-4b"
    echo "        comfy-flux2-9b"
    echo "        comfy-flux2-9b-distilled"
    echo "        comfy-flux3-6b"
    echo "        comfy-ideogram-4-6"
    echo "        comfy-krea2-turbo-edit-identity"
    echo "        comfy-krea2-turbo-edit-general"
    echo "        comfy-qwen-image-2-1"
    echo "        comfy-qwen-image-2-1-turbo"
    echo "        comfy-moss-image"
    echo "        comfy-minimax-h3-image"
    echo "        comfy-qwen-image-edit-2511"
    echo "        comfy-qwen-image-edit-2511-lightning"
    echo "        comfy-qwen-image-edit-2511-quality"
    echo "        comfy-qwen-image-edit-2511-quality-lightning"
    echo "        qwen-image-edit-2511"
    echo "        qwen-image-edit-2511-lightning"
    echo "        qwen-image-edit-2511-lightning-angles"
    echo "        esrgan-upscale                  upscalers: the first input to the output size"
    echo "        comfy-esrgan-upscale"
    echo "        comfy-seedvr2-3b-upscale"
    echo "        comfy-seedvr2-7b-upscale"
    echo ""
    echo "renderer: cpu, cuda, mps"
    echo ""
    echo "input images: separated by a comma, as many as the engine reads (minimax-h3-image: 16)"
    echo ""
    echo "prompt: what to draw, none for an empty one (an upscaler takes none)"
    echo ""
    echo "offload: none, offloader, model_cpu, sequential_cpu, custom (turboCLI/backend folder)"
    echo ""
    echo "slicing: none, slice"
    echo ""
    echo "loras: none, comma separated <path>@[weight]"
    echo ""
    echo "options: key=value,... both fixes below work against the first input image:"
    echo "         align undoes the zoom and shift an engine adds to its result, unless over"
    echo "         3% (align=<percent> for another limit)."
    echo "         color matches the result's colors to the input, the detail kept, unless they"
    echo "         moved over 16 levels (color=<levels> for another limit) or the result"
    echo "         shows another picture."
    echo "         preview=none writes no preview in the output file while the image is made."
    echo "         comfy-minimax-h3-image takes reference=match: an image under 4 MP keeps its"
    echo "         size instead of growing to it, fewer tokens and a faster sampling."
    echo ""
    echo "server: host:port (or port for 127.0.0.1) of a rendering server"
    echo ""
    echo "examples:"
    echo "    image-to-image flux2-4b cpu  shield.png,helmet.png output.png \"knight in armor\""
    echo "    image-to-image flux2-4b cuda shield.png,helmet.png output.png \"knight in armor\" 512 512 -1 -1 offloader none none \"\" 8080"
    echo "    image-to-image comfy-qwen-image-2-1-turbo cuda frame.png output.png \"make it night\" 1024 768 -1 -1 offloader none none align"
    echo "    image-to-image comfy-minimax-h3-image cuda frame.png output.png \"clean and crisp\" 4096 2304 -1 -1 offloader none none align,color"
    echo "    image-to-image esrgan-upscale cuda photo.png big.png none 2048 1536"

    exit 1
fi

#--------------------------------------------------------------------------------------------------
# Configuration
#--------------------------------------------------------------------------------------------------

sky="$(getSky)"

bin="${SKY_PATH_TURBOCLI:-$sky/turbo}"

python="${SKY_PATH_PYTHON:-$sky/python}"

engine="$1"

renderer="$2"

if [ $# -ge 5 ]; then prompt="$5"; fi

if [ $# -ge 6 ]; then width="$6"; fi

if [ $# -ge 7 ]; then height="$7"; fi

if [ $# -ge 8 ]; then seed="$8"; fi

if [ $# -ge 9 ]; then inference="$9"; fi

if [ $# -ge 10 ]; then offload="${10}"; fi

if [ $# -ge 11 ]; then slicing="${11}"; fi

if [ $# -ge 12 ]; then loras="${12}"; fi

if [ $# -ge 13 ]; then options="${13}"; fi

if [ $# -ge 14 ]; then server="${14}"; fi

if [ "$prompt" = "none" ]; then prompt=""; fi

host=$(getOs)

if [ $host = "win32" -o $host = "win64" ]; then

    os="windows"
else
    os="default"
fi

path=$(getPath "$4")

#--------------------------------------------------------------------------------------------------
# Images
#--------------------------------------------------------------------------------------------------

separator=","

temp=$IFS

IFS="$separator"

for p in $3; do

    image=$(getPath "$p")

    images="$images$image$separator"
done

IFS=$temp

images="${images%$separator}"

#--------------------------------------------------------------------------------------------------
# LoRAs
#--------------------------------------------------------------------------------------------------

if [ "$loras" = "none" ]; then

    loras=""
else
    list="$loras"

    loras=""

    temp=$IFS

    IFS="$separator"

    for entry in $list; do

        case "$entry" in
            *@*) lora=$(getPath "${entry%@*}")"@${entry##*@}";;
            *)   lora=$(getPath "$entry");;
        esac

        loras="$loras$lora$separator"
    done

    IFS=$temp

    loras="${loras%$separator}"
fi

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

    getFields "engine=$engine" \
              "mode=image-to-image" \
              "prompt=$prompt" \
              "images=$images" \
              "output=$path" \
              "width=$width" \
              "height=$height" \
              "seed=$seed" \
              "inference=$inference" \
              "renderer=$renderer" \
              "offload=$offload" \
              "slicing=$slicing" \
              "loras=$loras" \
              "options=$options" \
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

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ "$renderer" = "cuda" ]; then

    # Use CUDA's stream ordered allocator so large VAE decodes fit and avoid the WDDM RAM spill.
    export PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync"

elif [ "$renderer" = "mps" ]; then

    # NOTE macOS: Fallback on CPU if needed.
    export PYTORCH_ENABLE_MPS_FALLBACK=1

    # NOTE macOS: Disable the memory cap to avoid allocation failures on large models.
    export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
fi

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

# NOTE: The prompt is passed via argv (--prompt="$prompt"), so arbitrary text reaches Python
#       untouched; the equals form keeps a prompt that starts with '-' from being read as a flag.
python -m runner.cli \
       --engine "$engine" \
       --mode "image-to-image" \
       --prompt="$prompt" \
       --images "$images" \
       --output "$path" \
       --width "$width" \
       --height "$height" \
       --seed "$seed" \
       --inference "$inference" \
       --renderer "$renderer" \
       --offload "$offload" \
       --slicing "$slicing" \
       --loras "$loras" \
       --options "$options"
