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

# Model install check -- the verify-side mirror of runner.install. It reads the engine registry
# (engine/<id>/engine.json, the source of truth for "installed") and confirms every file that
# record references is present on disk:
#
#   python -m runner.check --engine <name>   # check one engine
#   python -m runner.check                   # list installed engine ids
#   python -m runner.check --modes <a,b>     # list installed engine ids supporting any listed
#                                            # mode, an upscaler's followed by `upscaler`
#   python -m runner.check --engines <mode>  # every engine of a mode, installed or absent,
#                                            # and gated when it needs a token
#   python -m runner.check --settings <name> # the run settings that install recorded, and the
#                                            # ComfyUI folder a comfy engine was installed inside
#   python -m runner.check --info <name>     # what an engine is about and its url, installed
#                                            # or not
#
# An engine is "installed" when it has a registry entry AND its referenced files exist: for a stock
# engine the model dir's index (model_index.json or modular_model_index.json) + every recorded
# LoRA (the record carries the revision); for a comfy engine the scaffold's index + every reused
# single file (see install._engine_installed). Anything else reports "not installed" and exits
# 1, so a removed file triggers a rebuild. Light by design: no torch/diffusers import, so it runs
# under the bundled python without the venv. Run from the deployed dir so `engine` imports.

import sys
import argparse

from runner.install import _discover, _engine_installed, _read_engine, _under, default_folder, \
                           settings


def _upscaler(mod):
    """An engine that enlarges its first input: one declaring UPSCALE, see engine/__init__.py."""
    return getattr(mod, "UPSCALE", False)


def main():
    parser = argparse.ArgumentParser(prog="runner.check")

    parser.add_argument("--engine", default=None)
    parser.add_argument("--modes", default=None)
    parser.add_argument("--engines", default=None)
    parser.add_argument("--settings", default=None)
    parser.add_argument("--info", default=None)

    args = parser.parse_args()

    engines = _discover()

    # --modes: print the installed engines supporting ANY of the listed modes (comma separated), so
    # a caller can ask "what can I use for text-to-image?" without hardcoding a list -- a multi-mode
    # query unions the categories rather than intersecting them. MODES is a contract symbol a
    # variant inherits, and _discover folds BASE first, so variants answer too. An upscaler adds
    # `upscaler`, so a host sends it the input at its own size rather than at the output's.
    if args.modes is not None:
        wanted = [m.strip() for m in args.modes.split(",") if m.strip()]

        for eid in sorted(engines):
            mod = engines[eid]

            if _engine_installed(mod) and any(m in mod.MODES for m in wanted):
                print("%s%s" % (eid, " upscaler" if _upscaler(mod) else ""))

        sys.exit(0)

    # --engines: every engine a mode has, installed or not, as `<id> installed|absent` - what a
    # host installs from, where --modes lists what it can already run. An engine whose download
    # needs a Hugging Face token adds `gated`, so a host asks for one before it installs.
    if args.engines is not None:
        for eid in sorted(engines):
            mod = engines[eid]

            if args.engines not in mod.MODES:
                continue

            state = "installed" if _engine_installed(mod) else "absent"

            print("%s %s%s" % (eid, state, " gated" if getattr(mod, "GATED", False) else ""))

        sys.exit(0)

    # --info: what an engine is about and the page that tells more, installed or not, so a host
    # shows them before it installs one. Every engine declares both (not inherited).
    if args.info is not None:
        mod = engines.get(args.info)

        if mod is None:
            sys.exit(1)

        print("description: %s" % mod.DESCRIPTION)
        print("url: %s" % mod.URL)

        sys.exit(0)

    # --settings: what install recorded for this engine. The renderer it was set up for and the
    # options a run would take, so a host offers them rather than guessing. An engine installed
    # before the record held them reads as the defaults (install.SETTINGS_DEFAULT).
    if args.settings is not None:
        mod = engines.get(args.settings)

        if mod is None or not _engine_installed(mod):
            sys.exit(1)

        record = _read_engine(mod.ID)

        values = settings(record)

        for key in ("renderer", "dtype", "inference", "offload", "slicing"):
            print("%s: %s" % (key, values[key]))

        # A comfy engine installed inside an existing ComfyUI names that folder, so a reinstall can
        # pass it again - without it the engine would move into our own folder and download anew.
        comfy = record.get("comfy")

        if comfy and not _under(comfy["root"], default_folder()):
            print("comfy: %s" % comfy["root"])

        sys.exit(0)

    # No engine: print the id of every installed engine (one per line), from the registry.
    if args.engine is None:
        for eid in sorted(engines):
            if _engine_installed(engines[eid]):
                print(eid)

        sys.exit(0)

    mod = engines.get(args.engine)

    if mod is None:
        print("unknown engine '%s'" % args.engine)
        sys.exit(1)

    # Installed = the engine has a registry entry (engine/<id>/engine.json) and every file it
    # references is present (stock: the model's index + LoRAs; comfy: scaffold + components).
    if _engine_installed(mod):
        print("%s is installed" % args.engine)
        sys.exit(0)

    print("%s is not installed" % args.engine)
    sys.exit(1)


if __name__ == "__main__":
    main()
