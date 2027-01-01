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


import http.client
import http.server
import importlib.util
import os
import socket
import sys
import threading
import time

from types import SimpleNamespace
from unittest import mock
from urllib.parse import urlencode

import helper

from runner import core

TOKEN = {"Authorization": "Bearer a"}


def run(*args):
    """Runs the server in this thread, for what stops it at its start."""
    spec = importlib.util.find_spec("runner.server")

    with mock.patch.object(sys, "argv", ["server", "--timeout", "0", *args]):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


class Case(helper.Test):
    """A server whose generations are the test's: generate(params, emit, should_stop)."""

    def setUp(self):
        super().setUp()

        self.params = []

        def generate(params, emit, should_stop):
            self.params.append(params)

            emit("Saved: " + params["output"])

        self.patch(core, "generate", generate)

        self.release = self.patch(core, "release_pipe", mock.Mock(return_value=True))

    def start(self, *args, **values):
        self.server = helper.server(self, *args, **values)

    def connect(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=60)

        self.addCleanup(connection.close)

        connection.request(method, path, body, headers or {})

        return connection.getresponse()

    def request(self, method, path, body=None, headers=None):
        """The status and the body of the response."""
        response = self.connect(method, path, body, headers)

        return response.status, response.read().decode()

    def post(self, path, body=None, **headers):
        return self.request("POST", path, body, headers)[1]

    def handler(self, **values):
        """A request's handler, without its request."""
        handler = self.server.Handler.__new__(self.server.Handler)

        vars(handler).update(values)

        return handler

    def generation(self, write):
        """The handler of a request without a socket, its lines given to `write`."""
        return self.handler(
            path="/generate", command="POST", headers={"Content-Length": "10"},
            rfile=SimpleNamespace(read=lambda length: b"prompt=a+b"), client_address=("a", 1),
            wfile=SimpleNamespace(write=write, flush=lambda: None),
            request_version="HTTP/1.0", requestline="")

    def busy(self):
        """Starts a generation that waits for a stop. Returns its response, still open."""
        started = threading.Event()

        def generate(params, emit, should_stop):
            emit("step")
            started.set()

            while not should_stop():
                time.sleep(0.001)

            emit("stopped: " + should_stop())

        self.patch(core, "generate", generate)

        response = self.connect("POST", "/generate", "prompt=a")

        self.assertTrue(started.wait(60))

        return response


class IdleWatcher(Case):
    def watch(self, idle, busy=False):
        """Two turns of the watcher, `idle` seconds after the last generation."""
        self.server.TIMEOUT = 10
        self.server.last_active = 0

        self.server.time = SimpleNamespace(time=lambda: idle,
                                           sleep=mock.Mock(side_effect=[None, None, EOFError]))

        if busy:
            self.server.gpu_lock.acquire()

        with self.assertRaises(EOFError):
            self.server.idle_watcher()

        return self.release.call_count

    def test_release(self):
        self.start()

        self.assertEqual(self.watch(9), 0)
        self.assertEqual(self.watch(10), 2)

        self.release.assert_called_with("idle for 10s")

        # NOTE: The lock is free again for the next generation.
        self.assertFalse(self.server.gpu_lock.locked())

    def test_busy(self):
        self.start()

        self.assertEqual(self.watch(10, True), 0)

    def test_none(self):
        self.start()

        self.assertIsNone(self.server.idle_watcher())

    def test_start(self):
        self.start("--timeout", "60")

        self.assertIn("Idle model gets released after 60s of inactivity.", self.server.logs)


class Setup(Case):
    def test_delay(self):
        # NOTE: Each line goes out at once, a socket that can't is used as it is.
        self.start()

        for error in (None, OSError):
            request = mock.Mock()

            request.setsockopt.side_effect = error

            self.handler(request=request).setup()

            request.setsockopt.assert_called_with(socket.IPPROTO_TCP, socket.TCP_NODELAY, True)


class Send(Case):
    def test_body(self):
        self.start()

        self.assertEqual(self.request("GET", "/health"), (200, "ok"))

        response = self.connect("HEAD", "/health")

        self.assertEqual((response.headers["Content-Length"], response.read()), ("2", b""))


class Refused(Case):
    def test_token(self):
        self.start("--share", token="a\u00e9")

        for token, refused in (("", True), ("Bearer a", True), ("a\u00e9", True),
                               ("Bearer a\u00e9", False)):
            handler = self.handler(headers={"Authorization": token}, _send=mock.Mock())

            self.assertEqual(handler._refused(), refused)
            self.assertEqual([call.args[0] for call in handler._send.mock_calls], [401] * refused)

    def test_local(self):
        self.start()

        self.assertFalse(self.handler(headers={})._refused())


class File(Case):
    def test_name(self):
        self.start("--share", token="a")

        for path, name in (("/file/a.png", "a.png"), ("/file/../../a.png", "a.png"),
                           ("/file//etc/passwd", "passwd"), ("/file/", ""), ("/a.png", "")):
            self.assertEqual(self.handler(path=path)._file(), name)

    def test_local(self):
        self.start()

        self.assertEqual(self.handler(path="/file/a.png")._file(), "")


class DoGET(Case):
    def test_local(self):
        self.start()

        for path in ("/", "/file/a.png", "/generate"):
            self.assertEqual(self.request("GET", path), (404, "not found"))

    def test_shared(self):
        self.start("--share", token="a")

        self.assertEqual(self.request("GET", "/health"), (200, "ok"))
        self.assertEqual(self.request("GET", "/file/a")[0], 401)
        self.assertEqual(self.request("GET", "/file/a", headers=TOKEN)[0], 404)

        helper.write(os.path.abspath("a"))

        self.assertEqual(self.request("GET", "/file/a", headers=TOKEN), (200, "a"))
        self.assertEqual(self.request("HEAD", "/file/a", headers=TOKEN), (200, ""))


class DoPOST(Case):
    def test_generate(self):
        self.start()

        fields = {"prompt": "\u732b & \"a\"=b\n+", "output": "a.png", "loras": ""}

        self.assertEqual(self.post("/generate", urlencode(fields)), "Saved: a.png\n")
        self.assertEqual(self.params, [fields])

        self.assertIn('generation started from 127.0.0.1: "%s"' % fields["prompt"],
                      self.server.logs[-1])

        self.assertFalse(self.server.gpu_lock.locked())
        self.assertGreater(self.server.last_active, 0)

    def test_error(self):
        self.start()

        self.patch(core, "generate", lambda *args: 1 / 0)

        text = self.post("/generate", "prompt=a")

        self.assertTrue(text.startswith("ERROR: Traceback"))
        self.assertIn("ZeroDivisionError", text)

        # NOTE: The next request goes on.
        self.assertFalse(self.server.gpu_lock.locked())

    def test_client(self):
        # NOTE: The image still saves when its client went away, an error stops nothing.
        self.start()

        lines = []

        for error in (None, ValueError("a")):
            def generate(params, emit, should_stop):
                emit("a")
                lines.append("saved")

                if error:
                    raise error

            self.patch(core, "generate", generate)

            handler = self.generation(mock.Mock(side_effect=[None] + [OSError] * 9))

            handler.do_POST()

        self.assertEqual(lines, ["saved"] * 2)

    def test_supersede(self):
        self.start()

        response = self.busy()

        self.patch(core, "generate", lambda params, emit, should_stop: emit("b"))

        self.assertEqual(self.post("/generate", "prompt=b"),
                         "another job is in progress, asking it to stop...\nb\n")

        self.assertEqual(response.read(), b"step\nstopped: supersede\n")

    def test_stale(self):
        # NOTE: Of two requests that wait, only the last one runs.
        self.start()

        self.server.gpu_lock.acquire()

        first = self.connect("POST", "/generate", "prompt=a&output=a")

        self.assertTrue(first.readline().startswith(b"another"))

        second = self.connect("POST", "/generate", "prompt=b&output=b")

        self.assertTrue(second.readline().startswith(b"another"))

        self.server.gpu_lock.release()

        self.assertTrue(first.read().startswith(b"SUPERSEDED"))
        self.assertEqual(second.read(), b"Saved: b\n")
        self.assertEqual(len(self.params), 1)

    def test_cancel(self):
        self.start()

        self.assertEqual(self.post("/cancel"), "idle, nothing to cancel\n")

        response = self.busy()

        self.assertEqual(self.post("/cancel"), "cancelling current task\n")
        self.assertEqual(response.read(), b"step\nstopped: cancel\n")

    def test_clear(self):
        self.start()

        self.assertEqual(self.post("/clear"), "model cleared\n")

        self.release.return_value = False

        self.assertEqual(self.post("/clear"), "no model loaded\n")

        response = self.busy()

        self.assertEqual(self.post("/clear"), "no model loaded\n")
        self.assertEqual(response.read(), b"step\nstopped: cancel\n")

        self.server.gpu_lock = mock.Mock(acquire=mock.Mock(return_value=False))

        self.assertIn("busy, could not clear", self.post("/clear"))

        self.server.gpu_lock.release.assert_not_called()

    def test_shutdown(self):
        self.start()

        self.assertEqual(self.post("/shutdown"), "shutting down")

    def test_path(self):
        self.start()

        for path in ("/", "/file/a.png"):
            self.assertEqual(self.request("POST", path), (404, "not found"))

    def test_file(self):
        self.start("--share", token="a")

        self.assertEqual(self.request("POST", "/file/a")[0], 401)
        self.assertFalse(os.path.exists("a"))

        self.assertEqual(self.request("POST", "/file/../a", b"\0\xff", TOKEN), (200, ""))

        with open("a", "rb") as f:
            self.assertEqual(f.read(), b"\0\xff")

        # NOTE: One whose client went away is not there.
        with socket.create_connection(("127.0.0.1", self.server.port)) as client:
            client.sendall(b"POST /file/b HTTP/1.0\r\nAuthorization: Bearer a\r\n"
                           b"Content-Length: 9\r\n\r\nabc")

            client.shutdown(socket.SHUT_WR)

            self.assertEqual(client.recv(9), b"")

        self.assertEqual(os.listdir(), ["a"])

    def bench(self):
        self.start()

        self.patch(core, "generate", lambda params, emit, should_stop: [
            emit("step") for _ in range(8) if not should_stop()])

        # NOTE: It no longer waits for requests, which would be counted too.
        self.server.httpd.shutdown()

        return self.generation(lambda data: None).do_POST


class LogMessage(Case):
    def test_silent(self):
        self.start()

        self.assertIsNone(self.handler().log_message("%s", "a"))


class Start(Case):
    def test_address(self):
        self.start("--host", "localhost")

        self.assertEqual(self.server.address[0], "localhost")

    def test_shared(self):
        # NOTE: It serves from a folder of its own, gone with it.
        folder = os.getcwd()

        self.start("--share", token="a")

        self.assertEqual(self.server.address[0], "0.0.0.0")

        shared = os.getcwd()

        self.assertNotEqual(shared, folder)

        self.doCleanups()

        self.assertEqual(os.getcwd(), folder)
        self.assertFalse(os.path.exists(shared))

    def test_token(self):
        self.enterContext(mock.patch.dict(os.environ, TURBOCLI_TOKEN=""))

        with self.assertRaises(SystemExit) as error:
            run("--share")

        self.assertIn("TURBOCLI_TOKEN", error.exception.code)

    def test_pinned(self):
        self.enterContext(mock.patch.dict(os.environ))

        self.start("--disable-pinned-memory")

        self.assertEqual(os.environ["OFFLOADER_DISABLE_PINNED_MEMORY"], "1")

    def test_scan(self):
        with socket.socket() as used:
            used.bind(("127.0.0.1", 0))
            used.listen()

            port = used.getsockname()[1]

            with self.assertRaises(SystemExit) as error:
                run("--port", str(port), "--range", "1", "--scan")

            self.assertEqual(error.exception.code,
                             "No free port available in %d-%d" % (port, port))

            self.start("--port", str(port), "--scan")

            self.assertGreater(self.server.port, port)

    def test_stop(self):
        # NOTE: Ctrl-C.
        logs = []

        self.patch(core, "log", logs.append)
        self.patch(http.server.ThreadingHTTPServer, "serve_forever",
                   mock.Mock(side_effect=KeyboardInterrupt))

        run("--port", "0")

        self.assertEqual(logs[-1], "Server stopped.")
