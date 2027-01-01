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


# The scripts of bash/turbo: the functions of request.sh and the ones they all have, then each
# script, alone and through a server. They run with the system's sh: dash on Ubuntu, bash as sh on
# macOS, Git Bash's on Windows.

import glob
import io
import os
import re
import shutil
import subprocess
import sys

from collections import Counter
from shlex import quote
from types import SimpleNamespace
from unittest import mock

import helper

from runner import cli, core

WINDOWS = os.name == "nt"

FOLDER = os.path.join(os.path.dirname(os.path.dirname(core.__file__)), "bash", "turbo")

IMAGE = ("prompt", "width", "height", "seed", "inference", "offload", "slicing", "loras",
         "options")

VIDEO = ("prompt", "duration", *IMAGE[1:])

# The arguments of each script, a server after them.
SCRIPTS = {
    "text-to-image":      ("engine", "renderer", "output", *IMAGE),
    "image-to-image":     ("engine", "renderer", "images", "output", *IMAGE),
    "text-to-video":      ("engine", "renderer", "output", *VIDEO),
    "reference-to-video": ("engine", "renderer", "images", "output", *VIDEO),
    "image-to-mask":      ("engine", "renderer", "images", "output", "options"),
    "image-apply-mask":   ("mask", "images", "output", "options"),
    "image-adjust":       ("base", "reference", "output", "options")
}

VALUES = {"engine": "a", "renderer": "cuda", "images": "a \u00e9.png,b.png",
          "output": "out \u00e9.png", "prompt": "-a \"\u00e9 \u732b\" \\n 'b' $c `d`\n%41&=+",
          "duration": "3", "width": "64", "height": "48", "seed": "1", "inference": "2",
          "offload": "none", "slicing": "slice", "loras": "c.safetensors@0.5,c.safetensors",
          "options": "x=1", "mask": "trim", "base": "a \u00e9.png", "reference": "b.png"}

FILES = ("a \u00e9.png", "b.png", "c.safetensors")


shell = None


def setUpModule():
    # NOTE: One shell starts all the others: a first one takes a second on some Windows machines.
    global shell

    shell = subprocess.Popen([shutil.which("sh"), "-c",
                              'while read -r job; do sh "$job"; echo $?; done'],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def tearDownModule():
    shell.communicate()


def values(name):
    """The values given to a script."""
    special = {"reference-to-video": {"images": "first=a \u00e9.png,guide=b.png@1.5"},
               "image-adjust": {"options": "align,color=24"}}

    return {key: {**VALUES, **special.get(name, {})}[key] for key in SCRIPTS[name]}


def source(name):
    with open(os.path.join(FOLDER, name + ".sh"), encoding="utf-8") as f:
        return f.read()


def function(name, script):
    """The text of a function of a script, "" without."""
    found = re.search(r"^%s\(\)\n\{\n.*?^\}\n" % name, source(script), re.M | re.S)

    return found[0] if found else ""


class Case(helper.Test):
    """A folder with the files of VALUES, where the scripts run, and an install whose python keeps
    its arguments and its environment."""

    def setUp(self):
        super().setUp()

        self.root = self.folder()

        for name in FILES:
            helper.write(os.path.join(self.root, name))

        self.bin = self.folder()

        python = os.path.join("python", "python") if WINDOWS else "python/bin/python"
        venv   = ".venv/Scripts" if WINDOWS else ".venv/bin"

        self.script(python, 'if [ "$1" = "-" ]; then echo "$VERSION"; exit; fi\n'
                            'env > "$SKY_PATH_BIN/env"\n'
                            'printf "%s\\0" "$@" > "$SKY_PATH_BIN/args"\n'
                            'exit ${CODE:-0}\n')

        self.script("turbo/%s/activate" % venv, "export VENV=1\n")

    def script(self, path, text):
        """Writes a script of the install."""
        path = os.path.join(self.bin, "gg.omega", path)

        os.makedirs(os.path.dirname(path), exist_ok=True)

        with open(path, "w", newline="\n") as f:
            f.write("#!/bin/sh\n" + text)

        os.chmod(path, 0o755)

    def sh(self, *args, **env):
        """Runs sh in the folder. Its output holds its errors."""
        job, output = (os.path.join(self.bin, name) for name in ("job", "output"))

        env = {"SKY_PATH_BIN": self.bin, "TURBOCLI_TOKEN": "", **env}

        with open(job, "w", newline="\n", encoding="utf-8") as f:
            f.write("cd %s\n%s exec sh %s > %s 2>&1 < /dev/null" % (
                quote(self.root), " ".join("%s=%s" % (key, quote(value))
                                           for key, value in env.items()),
                " ".join(map(quote, args)), quote(output)))

        shell.stdin.write(job.replace("\\", "/").encode() + b"\n")
        shell.stdin.flush()

        code = int(shell.stdout.readline())

        with open(output, encoding="utf-8") as f:
            return SimpleNamespace(stdout=f.read(), returncode=code)

    def run_code(self, code, *args, **env):
        """Runs code after request.sh is read."""
        path = os.path.join(self.bin, "code.sh")

        with open(path, "w", newline="\n", encoding="utf-8") as f:
            f.write(source("request") + code)

        return self.sh(path, *args, **env)

    def call(self, code, *args, **env):
        """The output of code that has to be a success."""
        result = self.run_code(code, *args, **env)

        self.assertEqual(result.returncode, 0, result.stdout)

        return result.stdout

    def run_script(self, name, *args, **env):
        return self.sh(os.path.join(FOLDER, name + ".sh"), *args, **env)

    def python(self):
        """The arguments and the environment python got."""
        with open(os.path.join(self.bin, "args"), encoding="utf-8") as f:
            args = f.read().split("\0")[:-1]

        with open(os.path.join(self.bin, "env"), encoding="utf-8", errors="replace") as f:
            return args, dict(line.split("=", 1) for line in f.read().splitlines() if "=" in line)

    def write(self, name, text):
        with open(os.path.join(self.root, name), "w", newline="\n", encoding="utf-8") as f:
            f.write(text)

    def read(self, name):
        with open(os.path.join(self.root, name), encoding="utf-8") as f:
            return f.read()

    def start(self, token=""):
        """Starts a server, shared with a token, that gives each request to self.generate."""
        self.params = []

        def generate(params, emit, should_stop):
            self.params.append(params)
            self.generate(params, emit)

        self.patch(core, "generate", generate)
        self.patch(core, "release_pipe", lambda reason: True)

        self.server = helper.server(self, *["--share"] * bool(token), token=token)

        self.url = "http://127.0.0.1:%d" % self.server.port

    def generate(self, params, emit):
        emit("  0%|step 0/2")

        with open(params["output"], "w") as f:
            f.write("result")

        emit("Saved: " + params["output"])


# -------------------------------------------------------------------------------------------------
# The functions every script has
# -------------------------------------------------------------------------------------------------

class Shared(Case):
    """A function that each script has its own copy of, the copies being the same."""

    name = None

    def shared(self, code, *args, **env):
        texts = {function(self.name, os.path.basename(path)[:-3])
                 for path in glob.glob(FOLDER + "/*.sh") if not path.endswith("build.sh")} - {""}

        self.assertEqual(len(texts), 1)

        return self.run_code(texts.pop() + code, *args, **env).stdout.rstrip("\n")


class GetSky(Shared):
    name = "getSky"

    def test_path(self):
        path = self.shared('cd "$(getSky)" && ls')

        self.assertEqual(path.split(), ["python", "turbo"])

        self.assertEqual(self.shared("getSky", SKY_PATH_BIN=""), "SKY_PATH_BIN is not set")


class GetOs(Shared):
    name = "getOs"

    def test_systems(self):
        for system, machine, expected in (
                ("MINGW64_NT-10", "x86_64", "win64"), ("MSYS_NT", "i686", "win32"),
                ("Darwin", "arm64", "macOS"), ("Linux", "x86_64", "linux"),
                ("Linux", "aarch64", "linux"), ("SunOS", "x86_64", "other")):
            code = 'uname() { case "$1" in -m) echo %s;; *) echo %s;; esac; }\ngetOs' % (machine,
                                                                                       system)

            self.assertEqual(self.shared(code), expected)


class GetPath(Shared):
    name = "getPath"

    def path(self, path):
        return self.shared('os=%s; getPath "$1"' % ("windows" if WINDOWS else "default"), path)

    def test_path(self):
        root = self.root.replace("\\", "/")

        self.assertEqual(self.path("a \u00e9.png"), root + "/a \u00e9.png")
        self.assertEqual(self.path(root + "/a b.png"), root + "/a b.png")

        if WINDOWS:
            self.assertEqual(self.path("C:\\a\\b.png"), "C:/a/b.png")
            self.assertEqual(self.path("/c/a/b.png"), "C:/a/b.png")


# -------------------------------------------------------------------------------------------------
# The functions of request.sh
# -------------------------------------------------------------------------------------------------

class SetBase(Case):
    def test_address(self):
        for server, expected in (("80", "http://127.0.0.1:80:"), ("a:80", "http://a:80:"),
                                 ("https://a/", "https://a:1"), ("http://a:80", "http://a:80:1")):
            self.assertEqual(self.call('setBase "$1"; echo "$base:$distant"', server).strip(),
                             expected)


class Call(Case):
    def test_token(self):
        code = "curl() { printf '%s|' \"$@\"; }; call -s \"a b\""

        self.assertEqual(self.call(code, TURBOCLI_TOKEN=""), "-s|a b|")

        self.assertEqual(self.call(code, TURBOCLI_TOKEN="a b"),
                         "-H|Authorization: Bearer a b|-s|a b|")


class GetFields(Case):
    def test_quotes(self):
        self.assertEqual(self.call('getFields "$@"', "a=\u00e9 \"b\" \\n\nc", "d=1=2"),
                         'data-urlencode = "a=\u00e9 \\"b\\" \\\\n\\nc"\n'
                         'data-urlencode = "d=1=2"\n')


class PutFile(Case):
    def test_once(self):
        self.start("a")

        code = 'setBase "$1"; putFile "a \u00e9.png" b.png'

        self.assertEqual(self.call(code, self.url, TURBOCLI_TOKEN="a"), "sending a \u00e9.png\n")
        self.assertEqual(self.call(code, self.url, TURBOCLI_TOKEN="a"), "")

        with open("b.png", encoding="utf-8") as f:
            self.assertEqual(f.read(), "a \u00e9.png")

    def test_refused(self):
        self.start("a")

        result = self.call('setBase "$1"; putFile b.png b.png || echo failed', self.url)

        self.assertTrue(result.endswith("failed\n"))


class GetFile(Case):
    def test_file(self):
        self.start("a")

        helper.write(os.path.abspath("b"))

        code = 'setBase "$1"; getFile "$2" "c \u00e9" || echo failed'

        self.assertEqual(self.call(code, self.url, "b", TURBOCLI_TOKEN="a"), "")
        self.assertEqual(self.read("c \u00e9"), "b")

        self.assertTrue(self.call(code, self.url, "d", TURBOCLI_TOKEN="a").endswith("failed\n"))


class PutFiles(Case):
    code = 'putFile() { echo "$1 to $2" >&2; }\nputFiles "$1"'

    def test_names(self):
        self.write("a@b.video.latent", "a")

        result = self.call(self.code, "b.png,first=a \u00e9.png,guide=b.png@1.5,"
                                      "latent=a@b.video.latent,c.safetensors@0.5")

        sent, names = result.splitlines()[:-1], result.splitlines()[-1]

        b, a, latent = (re.search(" to (.*)", line)[1] for line in (sent[0], sent[1], sent[4]))

        self.assertRegex(b, r"^\d+-5\.png$")
        self.assertRegex(latent, r"^\d+-1\.video\.latent$")

        self.assertEqual(names.split(",")[:4], [b, "first=" + a, "guide=%s@1.5" % b,
                                                "latent=" + latent])

        self.assertRegex(names.split(",")[4], r"^\d+-13\.safetensors@0\.5$")

        # NOTE: The sound of a take goes with it.
        self.assertEqual(sent[3], "a@b.audio.latent to " + latent.replace("video", "audio"))

    def test_missing(self):
        code = "(%s) || echo failed" % self.code

        for entry in ("d.png", "first=d.png", "d.png@1"):
            self.assertEqual(self.call(code, "b.png," + entry).splitlines()[1:],
                             ["ERROR: no such file: " + entry, "failed"])

    def test_failure(self):
        for name in ("b.png", "a.video.latent"):
            self.write("a.video.latent", "a")

            self.assertEqual(self.call("putFile() { return 1; }\n(putFiles $1) || echo failed",
                                       name), "failed\n")


class Restore(Case):
    def restore(self, **values):
        """The files left, a result having failed after a preview unless told otherwise."""
        for name in os.listdir(self.root):
            os.remove(os.path.join(self.root, name))

        names = {"out": "preview", "out.old": "before", "out.new": "b",
                 **values.pop("files", {})}

        for name, text in names.items():
            if text:
                self.write(name, text)

        state = {"distant": 1, "status": 1, "shown": 1, **values}

        self.call("%s\npath=out\nmv out.old out.$$.old 2> /dev/null; mv out.new out.$$.new\n"
                  "restore" % "\n".join("%s=%s" % item for item in state.items()))

        return {name: self.read(name) for name in os.listdir(self.root)}

    def test_failure(self):
        self.assertEqual(self.restore(), {"out": "before"})
        self.assertEqual(self.restore(files={"out.old": None}), {})

    def test_success(self):
        self.assertEqual(self.restore(status=0), {"out": "preview"})
        self.assertEqual(self.restore(shown=""), {"out": "preview"})

    def test_local(self):
        self.assertEqual(len(self.restore(distant="")), 3)


class GetOutput(Case):
    code = ('getFile() { cat "$1" > "$2"; }\noutput="b.png"; path="$1"; shown=""\n'
            'getOutput && echo "$shown"; cat "$path"*.old 2> /dev/null || true')

    def test_new(self):
        self.assertEqual(self.call(self.code, "out \u00e9.png"), "1\n")
        self.assertEqual(self.read("out \u00e9.png"), "b.png")

    def test_before(self):
        self.write("out.png", "before")

        self.assertEqual(self.call(self.code, "out.png"), "1\nbefore")

    def test_failure(self):
        # NOTE: The output stays as it was.
        self.write("out.png", "before")

        self.call(self.code.replace("cat", "false", 1), "out.png")

        self.assertEqual(self.read("out.png"), "before")


class GetResult(Case):
    def result(self, lines, distant="", fails=""):
        """The lines printed and the status."""
        result = self.run_code(
            'getFile() { if [ "$1" = "%s" ]; then return 1; fi; echo "$1" > "$2"; }\n'
            "distant=%s; output=1-2.mp4; path='out \u00e9.mp4'\n"
            "printf '%%s' \"$1\" | getResult" % (fails, distant), lines)

        return result.stdout.splitlines(), result.returncode

    def test_local(self):
        for lines, failed in (("a\nSaved: b", 0), ("a\nSaved: b\n", 0), ("a", 1), ("", 1)):
            self.assertEqual(self.result(lines), (
                lines.splitlines() + ["Server request failed"] * failed, failed))

    def test_characters(self):
        self.assertEqual(self.result("  \\n \u00e9 %s  \nSaved: b")[0][0], "  \\n \u00e9 %s  ")

    def test_distant(self):
        self.assertEqual(self.result("Latent: 1-2.video.latent\nSaved: 1-2.mp4", 1), (
            ["Latent: out \u00e9.video.latent", "Saved: out \u00e9.mp4"], 0))

        self.assertEqual(self.read("out \u00e9.video.latent"), "1-2.video.latent\n")
        self.assertEqual(self.read("out \u00e9.mp4"), "1-2.mp4\n")

        self.assertEqual(self.result("Saved: 1-2.mp4", 1, "1-2.mp4"), (
            ["ERROR: no result", "Server request failed"], 1))

    def test_preview(self):
        # NOTE: The file holds the preview, then what it was when the result fails.
        self.write("out \u00e9.mp4", "before")

        self.assertEqual(self.result(" 50%|step 1/2 (00:00, preview)\nERROR: a", 1)[1], 1)

        self.assertEqual(self.read("out \u00e9.mp4"), "before")
        self.assertEqual(len(os.listdir(self.root)), len(FILES) + 1)


class Request(Case):
    code = 'request "$@"'

    def test_local(self):
        self.start()

        output = os.path.join(self.root, "a.txt")

        text = self.call(self.code, str(self.server.port), "prompt=" + VALUES["prompt"],
                         "output=" + output, "images=a")

        self.assertEqual(text, "Using server at %s\n  0%%|step 0/2\nSaved: %s\n"
                         % (self.url, output))

        self.assertEqual(self.params, [{"prompt": VALUES["prompt"], "output": output,
                                        "images": "a"}])

    def test_distant(self):
        self.start("a")

        for sent in (1, 0):
            text = self.call(self.code, self.url, "output=a.b.txt", "images=b.png", "loras=",
                             TURBOCLI_TOKEN="a")

            self.assertEqual(text.count("sending"), sent)
            self.assertTrue(text.endswith("Saved: a.b.txt\n"))

        self.assertEqual(self.read("a.b.txt"), "result")
        self.assertRegex(self.params[0]["output"], r"^\d+-\d+\.txt$")
        self.assertRegex(self.params[0]["images"], r"^\d+-5\.png$")
        self.assertEqual(self.params[0]["loras"], "")

    def test_failure(self):
        # NOTE: A wrong token, a missing file, no server.
        self.start("a")

        for args in ((self.url, "output=a.txt"), (self.url, "images=d.png"),
                     ("1", "output=a.txt")):
            result = self.run_code(self.code, *args)

            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertFalse(os.path.exists(os.path.join(self.root, "a.txt")))


# -------------------------------------------------------------------------------------------------
# The scripts
# -------------------------------------------------------------------------------------------------

class Scripts(Case):
    def path(self, name):
        return os.path.join(self.root, name).replace("\\", "/")

    def expected(self, name, path):
        """The request a script makes of its values, its files through `path`."""
        params = values(name)

        for key in ("images", "output", "loras", "base", "reference"):
            if key in params:
                params[key] = re.sub("|".join(map(re.escape, (*FILES, VALUES["output"]))),
                                     lambda found: path(found[0]), params[key])

        params["mode"] = name

        if name == "image-adjust":
            params["images"] = params.pop("base") + "," + params.pop("reference")
            params.update(engine="adjust", renderer="cpu", offload="none")
        elif name == "image-apply-mask":
            params["options"] = "mode=%s,%s" % (params.pop("mask"), params["options"])
            params.update(engine="mask-apply", renderer="cpu", offload="none")
        elif name == "image-to-mask":
            params["offload"] = "none"

        return params

    def cli(self):
        """The request of the command that ran, as cli.py reads it."""
        args, env = self.python()

        self.assertEqual(args[:2], ["-m", "runner.cli"])

        params = []

        self.patch(core, "generate", lambda value, emit: params.append(value))
        self.patch(sys, "argv", args[1:])

        with mock.patch.object(sys, "stdout", io.TextIOWrapper(io.BytesIO())), \
                self.assertRaises(SystemExit):
            cli.main()

        return params[0], env

    def test_local(self):
        for name in SCRIPTS:
            with self.subTest(name):
                result = self.run_script(name, *values(name).values())

                self.assertEqual(result.returncode, 0, result.stdout)

                params, env = self.cli()

                expected = self.expected(name, self.path)

                self.assertEqual({key: params[key] for key in expected}, expected)

                self.assertEqual((env["VENV"], env["HF_HUB_OFFLINE"]), ("1", "1"))

                self.assertEqual(env.get("PYTORCH_CUDA_ALLOC_CONF"),
                                 "backend:cudaMallocAsync" if params["renderer"] == "cuda"
                                 else os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))

    def test_defaults(self):
        for name, keys in SCRIPTS.items():
            if "renderer" not in keys:
                continue

            with self.subTest(name):
                given = {**values(name), "renderer": "mps"}

                count = keys.index("output") + 1

                result = self.run_script(name, *list(given.values())[:count], CODE="3")

                # NOTE: The status is python's.
                self.assertEqual(result.returncode, 3, result.stdout)

                params, env = self.cli()

                expected = {"prompt": "", "loras": "", "options": "", "width": "512",
                            "height": "512", "duration": "5", "seed": "-1", "inference": "-1",
                            "slicing": "none",
                            "offload": "none" if name == "image-to-mask" else "offloader"}

                self.assertEqual({key: params[key] for key in expected}, expected)

                self.assertEqual(env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"], "0.0")

    def test_server(self):
        self.start()

        for name in SCRIPTS:
            with self.subTest(name):
                result = self.run_script(name, *values(name).values(), str(self.server.port))

                self.assertEqual(result.returncode, 0, result.stdout)

                self.assertEqual(self.params[-1], self.expected(name, self.path))

        # NOTE: python is for the local runs alone.
        self.assertFalse(os.path.exists(os.path.join(self.bin, "args")))

    def test_distant(self):
        self.start("a")

        def name_of(found):
            with open(found[0], encoding="utf-8") as f:
                return f.read()

        for name in SCRIPTS:
            with self.subTest(name):
                result = self.run_script(name, *values(name).values(), self.url,
                                         TURBOCLI_TOKEN="a")

                self.assertEqual(result.returncode, 0, result.stdout)

                params = self.params[-1]

                self.assertEqual(self.read(VALUES["output"]), "result")

                params["output"] = VALUES["output"]

                # NOTE: Each file holds the name it had here.
                for key in ("images", "loras"):
                    if key in params:
                        params[key] = re.sub(r"\d+-\d+\.\w+", name_of, params[key])

                self.assertEqual(params, self.expected(name, lambda path: path))

    def test_syntax(self):
        for name, keys in SCRIPTS.items():
            given = values(name)

            wrong = [(), (*given.values(), "80", "a")]

            for key, value in (("renderer", "gpu"), ("slicing", "a")):
                if key in given:
                    wrong.append({**given, key: value}.values())

            for args in wrong:
                with self.subTest(name, args=tuple(args)):
                    result = self.run_script(name, *args)

                    self.assertEqual(result.returncode, 1)
                    self.assertTrue(result.stdout.startswith("Usage: %s " % name))

        self.assertEqual(self.run_script("image-adjust", "a", "b", "c", "blur").returncode, 1)
        self.assertEqual(self.run_script("image-apply-mask", "a", "b", "c").returncode, 1)

    def test_processes(self):
        # NOTE: A process costs about 20 ms on Windows, before the request even leaves.
        self.start()

        log = os.path.join(self.bin, "log").replace("\\", "/")

        for name in ("awk", "cat", "cksum", "cp", "curl", "cygpath", "date", "dirname", "rm",
                     "sed", "tr", "uname"):
            tool = self.sh("-c", 'command -v "$1"', "sh", name).stdout.strip()

            if tool:
                self.script("tools/" + name, 'echo %s >> "%s"\nexec "%s" "$@"\n' % (name, log,
                                                                                    tool))

        given = values("text-to-image")

        result = self.sh("-c", 'PATH="$1:$PATH"; shift; exec sh "$@"', "sh",
                         self.sh("-c", 'cd "$1" && pwd', "sh",
                                 os.path.join(self.bin, "gg.omega", "tools")).stdout.strip(),
                         FOLDER + "/text-to-image.sh", *given.values(), str(self.server.port))

        self.assertEqual(result.returncode, 0, result.stdout)

        # NOTE: The paths to convert are the output's and the two LoRAs'.
        expected = {"uname": 3, "dirname": 1, "awk": 1, "curl": 1}

        if WINDOWS:
            expected.update(cygpath=4, sed=3)

        with open(log) as f:
            self.assertEqual(Counter(f.read().split()), expected)

    def test_brackets(self):
        # NOTE: As a pattern, the first name finds the second file. Each file holds its name.
        for name in ("a[1].png", "a1.png"):
            helper.write(os.path.join(self.root, name))

        self.start("a")

        for name, keys in SCRIPTS.items():
            for key in {"images", "loras", "base"}.intersection(keys):
                with self.subTest(name, key=key):
                    given = {**values(name), key: "a[1].png"}

                    result = self.run_script(name, *given.values(), self.url, TURBOCLI_TOKEN="a")

                    self.assertEqual(result.returncode, 0, result.stdout)

                    sent = self.params[-1]["loras" if key == "loras" else "images"]

                    with open(sent.split(",")[0], encoding="utf-8") as f:
                        self.assertEqual(f.read(), "a[1].png")


class Server(Case):
    def test_start(self):
        for args, port, option in (((), "8080", []), (("90",), "90", []),
                                   (("90", "scan"), "90", ["--scan"]),
                                   (("share",), "8080", ["--share"])):
            result = self.run_script("server", "start", *args)

            self.assertEqual(result.returncode, 0, result.stdout)

            self.assertEqual(self.python()[0], [
                "-m", "runner.server", "--host", "127.0.0.1", "--port", port, "--range", "20",
                "--timeout", "600", *option])

        self.assertEqual(self.python()[1]["VENV"], "1")

    def test_actions(self):
        self.start("a")

        for action, server, answer in (
                ("cancel", str(self.server.port), "idle, nothing to cancel"),
                ("clear", "127.0.0.1:%d" % self.server.port, "model cleared"),
                ("stop", self.url, "shutting down")):
            result = self.run_script("server", action, server, TURBOCLI_TOKEN="a")

            self.assertEqual(result.returncode, 0)
            self.assertIn(answer, result.stdout)

        # NOTE: No server is no failure, it is stopped.
        self.assertEqual(self.run_script("server", "stop", "1").returncode, 0)

    def test_syntax(self):
        for args in ((), ("a",), ("start", "80", "a"), ("start", "80", "scan", "a")):
            result = self.run_script("server", *args)

            self.assertEqual(result.returncode, 1)
            self.assertTrue(result.stdout.startswith("Usage: server "))


class Install(Case):
    def test_arguments(self):
        for args, dtype, rest in (
                ((), "default", ["-1", "offloader", "none"]),
                (("float32", "4", "none", "slice"), "bfloat16", ["4", "none", "slice"]),
                (("float16", "4", "none", "slice", "none"), "float16", ["4", "none", "slice"])):
            result = self.run_script("install", "a", "cuda", *args)

            self.assertEqual(result.returncode, 0, result.stdout)

            self.assertEqual(self.python()[0], [
                "-m", "runner.install", "--engine", "a", "--renderer", "cuda", "--dtype", dtype,
                "--inference", rest[0], "--offload", rest[1], "--slicing", rest[2]])

    def test_comfy(self):
        # NOTE: The token is never an argument, which other programs see.
        self.run_script("install", "a", "cuda", "default", "-1", "none", "none", "b c", "secret")

        args, env = self.python()

        self.assertEqual(args[-2:], ["--comfy", os.path.join(self.root, "b c").replace("\\", "/")])
        self.assertEqual(env["HF_TOKEN"], "secret")
        self.assertNotIn("secret", " ".join(args))

    def test_syntax(self):
        for args in (("a",), ("a", "gpu"), ("a", "cpu", "int8"),
                     ("a", "cpu", "default", "1", "none", "b"), ("a", "cpu", *"1234567")):
            result = self.run_script("install", *args)

            self.assertEqual(result.returncode, 1)
            self.assertTrue(result.stdout.startswith("Usage: install "))


class Remove(Case):
    def test_arguments(self):
        self.assertEqual(self.run_script("remove", "a", CODE="3").returncode, 3)

        self.assertEqual(self.python()[0], ["-m", "runner.install", "--engine", "a", "--remove"])

        self.assertEqual(self.run_script("remove").returncode, 1)


class CheckModel(Case):
    def test_arguments(self):
        for given, expected in ((None, []), ("list", []), ("a", ["--engine", "a"]),
                                ("MODES:a,b", ["--modes", "a,b"]),
                                ("ENGINES:a", ["--engines", "a"]),
                                ("SETTINGS:a", ["--settings", "a"]), ("INFO:a", ["--info", "a"])):
            result = self.run_script("check-model", *[given] * bool(given), CODE="3")

            self.assertEqual(result.returncode, 3, result.stdout)

            self.assertEqual(self.python()[0], ["-m", "runner.check", *expected])

        self.assertEqual(self.run_script("check-model", "a", "b").returncode, 1)


class Check(Case):
    def check(self, **env):
        result = self.run_script("check", **env)

        return result.stdout.strip(), result.returncode

    def test_versions(self):
        version, commit = re.findall('^(?:version|commit)="(.*)"', source("check"), re.M)

        missing = "Python %s is not installed" % version

        self.assertEqual(self.check(VERSION="3.0.0"), (missing, 1))
        self.assertEqual(self.check(VERSION=version), ("turboCLI is not installed", 1))

        path = os.path.join(self.bin, "gg.omega", "turbo", ".commit")

        for text, expected in (("a", ("turboCLI is not up to date", 1)),
                               (commit, ("turboCLI is installed", 0))):
            with open(path, "w") as f:
                f.write(text)

            self.assertEqual(self.check(VERSION=version), expected)

        self.assertEqual(self.check(SKY_PATH_PYTHON="/none"), (missing, 1))
