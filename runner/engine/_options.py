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

# Parse the flat --options string ("key=value,...") into a dict. Engine-specific and torch-free;
# a helper (underscore name) so engine discovery skips it. Each engine reads the keys it needs and
# casts the string value itself (e.g. cutoff=40, mode=region). A key alone (align) asks for its
# default.


def parse_options(spec):
    """"cutoff=40,mode=region,align" -> {"cutoff": "40", "mode": "region", "align": ""}. Blank
    -> {}. A key with no "=" has an empty value. Values stay strings; the caller casts."""
    out = {}

    for item in spec.split(","):
        key, _, value = item.partition("=")

        if key.strip():
            out[key.strip()] = value.strip()

    return out


def allowed(values, value):
    """An option's value against the values its engine declares (OPTIONS): one of them, or any
    number between the two of a (low, high) pair of floats."""
    if values and isinstance(values[0], float):
        try:
            return values[0] <= float(value) <= values[1]
        except ValueError:
            return False

    return value in values


def describe(values):
    """Those values as an error lists them: a|b, or low-high for a pair of floats."""
    return "%g-%g" % values if values and isinstance(values[0], float) else "|".join(values)


# NOTE: reference-to-video's input references: the roles a path takes, "first=a.png" and so on. An
#       untagged path is a frame, the first then the last. "video=" is a reference video (H3's
#       <Video k>: a source to edit, continue or follow). "latent=" is a take's saved latents, for
#       an upscale engine (runner/video.py save_latents), "source=" a video encoded in place of
#       its video latent (the take worked on in post), or alone as a take's latents (a take
#       without them).
ROLES = ("first", "last", "image", "video", "audio", "guide", "latent", "source")


def parse_references(spec):
    """"first=a.png,audio=v.wav,guide=l.wav@3.5" -> {"frames": ["a.png", None], "references":
    [("audio", "v.wav")], "guide": ("l.wav", 3.5), "latent": None, "source": None}: the first
    and last frames (None where absent), the picture and audio references in order, the audio
    guide with its time in seconds, the take's video latent file and the video encoded in its
    place (None without them)."""
    out = {"frames": [None, None], "references": [], "guide": None, "latent": None,
           "source": None}
    untagged = 0

    for item in (i.strip() for i in spec.split(",")):
        if not item:
            continue

        role, _, path = item.partition("=")

        if role not in ROLES:  # a path, maybe C:/... : a frame
            role, path = ("first", "last")[min(untagged, 1)], item
            untagged += 1

        if role in ("first", "last"):
            if untagged > 2 or out["frames"][role == "last"] is not None:
                raise ValueError("one first and one last frame at most")
            out["frames"][role == "last"] = path
        elif role == "guide":
            path, at, seconds = path.rpartition("@")
            try:
                out["guide"] = (path, float(seconds))
            except ValueError:
                at = ""
            if not at:
                raise ValueError("a guide is <audio>@<seconds>: %s" % item)
        elif role in ("latent", "source"):
            if out[role] is not None:
                raise ValueError("one %s at most" % role)
            out[role] = path
        else:
            out["references"].append((role, path))

    return out
