#!/bin/bash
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
# The request a script sends to a rendering server, read by the scripts beside it. A server given
# by its URL is a distant one (server.sh start <port> share): the input files go to it, the
# previews and the result come back. POSIX sh and curl alone.
#
# NOTE windows: curl breaks the accents in its arguments, so it reads the fields and the files
#               through stdin and writes the files through stdout.

#--------------------------------------------------------------------------------------------------
# Functions
#--------------------------------------------------------------------------------------------------

# The address of a server: its port, host:port or URL.
setBase()
{
    distant=""

    case "$1" in
        *://*) base="${1%/}"; distant="1";;
        *:*)   base="http://$1";;
        *)     base="http://127.0.0.1:$1";;
    esac
}

# curl with the token a shared server asks for.
call()
{
    curl ${TURBOCLI_TOKEN:+-H "Authorization: Bearer $TURBOCLI_TOKEN"} "$@"
}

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

# putFile <path> <name>, unless the server has it.
putFile()
{
    if call -sfI "$base/file/$2" > /dev/null; then return; fi

    echo "sending $1" >&2

    call -sSf -H "Expect:" --data-binary @- "$base/file/$2" < "$1"
}

# getFile <name> <path>
getFile()
{
    call -sSf "$base/file/$1" > "$2"
}

# Sends the files of a list and prints it with their names there, each role=, @seconds and @weight
# kept. A name is the file's checksum and size: the same file goes once, and a LoRA sent again
# does not load the model again.
putFiles()
{
    IFS=","

    set -- $1

    unset IFS

    list=""

    for entry in "$@"; do

        file="$entry"
        role=""
        at=""

        if [ ! -f "$file" ]; then

            case "$file" in
                *=*) role="${file%%=*}="; file="${file#*=}";;
            esac
        fi

        if [ ! -f "$file" ]; then

            at="@${file##*@}"; file="${file%@*}"
        fi

        if [ ! -f "$file" ]; then

            echo "ERROR: no such file: $entry" >&2

            exit 1
        fi

        sum="$(cksum < "$file")"

        stem="${sum%% *}-${sum#* }"

        case "$file" in
            *.video.latent)
                type="video.latent"

                putFile "${file%.video.latent}.audio.latent" "$stem.audio.latent" || exit 1;;
            *)  type="${file##*.}";;
        esac

        putFile "$file" "$stem.$type" || exit 1

        list="$list$role$stem.$type$at,"
    done

    echo "${list%,}"
}

# The output file as it was before the previews, unless the result took its place.
restore()
{
    if [ -z "$distant" ]; then return; fi

    if [ $status != 0 -a -n "$shown" ]; then

        if [ -f "$path.$$.old" ]; then cat "$path.$$.old" > "$path"; else rm -f "$path"; fi
    fi || true

    rm -f "$path.$$.old" "$path.$$.new"
}

# Fetches what the server has of the output, a preview or the result.
getOutput()
{
    # NOTE: Written at once when it is all there: a program reads the output file meanwhile.
    getFile "$output" "$path.$$.new" || return 1

    if [ -z "$shown" -a -f "$path" ]; then cp "$path" "$path.$$.old" || return 1; fi

    shown="1"

    cat "$path.$$.new" > "$path"
}

# Prints the lines of the server, each after the file it is about.
getResult()
{
    status=1
    shown=""

    trap restore EXIT

    trap 'exit 1' INT TERM

    while IFS= read -r line || [ -n "$line" ]; do

        case "$distant$line" in
            1*", preview)") getOutput || true;;
            1"Latent: "*)
                file="${line#Latent: }"
                latent="${path%.*}${file#"${output%.*}"}"

                if getFile "$file" "$latent"; then line="Latent: $latent"; fi;;
            1"Saved: "*)
                if getOutput; then line="Saved: $path"; else line="ERROR: no result"; fi;;
        esac

        case "$line" in
            "Saved: "*) status=0;;
        esac

        printf '%s\n' "$line"
    done

    if [ $status != 0 ]; then echo "Server request failed"; fi

    exit $status
}

# request <server> <field>...: runs it there, 0 once the output is saved.
request()
{
    setBase "$1"

    shift

    echo "Using server at $base"

    for field in "$@"; do

        shift

        case "$distant$field" in
            1images=?*|1loras=?*)
                files="$(putFiles "${field#*=}")" || return 1

                field="${field%%=*}=$files";;
            1output=*)
                path="${field#*=}"
                output="$(date +%s)-$$.${path##*.}"

                field="output=$output";;
        esac

        set -- "$@" "$field"
    done

    getFields "$@" | call -sS -N --max-time "3600" -K - "$base/generate" | getResult
}
