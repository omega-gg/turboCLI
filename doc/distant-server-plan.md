# Plan: call a turboCLI server from another machine

## Context

`server.sh start` gives a server that only this PC can use: it listens on 127.0.0.1, and a request
names files by path, so the server must share the caller's disk. We want to start it anywhere
(Modal, another PC, a rented GPU), call it from our command line with the same scripts, and get
back the image or the video, with the previews along the way.

Decided with the user: **nothing specific to Modal** in turboCLI. Modal is only where we test.

```sh
# There
TURBOCLI_TOKEN=<secret> sh server.sh start 8080 share

# Here: the same scripts, a URL instead of a port
export TURBOCLI_TOKEN=<secret>
sh text-to-image.sh z-image-turbo cuda cat.png "a cat" 1024 768 -1 -1 offloader none none "" \
   https://host
sh server.sh cancel https://host
```

A port or `host:port` works as today. A **URL** means a distant server: the files travel too.

## Design

**The protocol stays.** `/generate` takes the same fields and streams the same lines. Two things
are added for a shared server: a token, and `/file/<name>` to send and fetch files.

### 1. `runner/server.py`: `--share` (about 45 lines)

- Listens on every interface (0.0.0.0) and refuses to start without `TURBOCLI_TOKEN`.
- Each request but `/health` needs `Authorization: Bearer <token>`, else 401, compared with
  `hmac.compare_digest`.
- Works in a temporary folder, removed when the server stops. It becomes the current folder once
  `core` is imported, so the bare file names of a distant request resolve there and
  **`core.py` does not change**.
- `/file/<name>`, base name only: `HEAD` says whether it is there, `POST` writes it (once the whole
  body has arrived), `GET` returns it.

Without `--share` nothing changes: no `/file`, no token, 127.0.0.1 only.

### 2. `bash/turbo/request.sh` (new, about 130 lines), read by the seven scripts

The same `getFields` and server block sit in all seven scripts today. They move here once. Each
script keeps:

```sh
if [ -n "$server" ]; then

    . "$(dirname "$0")/request.sh"

    request "$server" "engine=$engine" "mode=text-to-image" ...

    exit
fi
```

`request` then does, in POSIX sh with curl alone (no python on the calling PC):

1. **Any server**: sends the fields through curl's stdin as now, and reads the answer line by line
   in the shell. That replaces `mktemp`, `tee`, `grep` and `rm`, four processes fewer a request.
2. **A distant one, before**: each file of `images=` and `loras=` is sent, its `role=`, `@seconds`
   and `@weight` kept. Its name there is its `cksum` (checksum and size) and its extension, so:
   - a file already there is not sent again;
   - a LoRA keeps its name between requests, so the model isn't loaded again;
   - accents never reach a URL.

   A take's `.video.latent` goes with its `.audio.latent`. `output=` becomes a unique name.
3. **A distant one, during**, each file fetched before its line is printed, so a program reading
   the lines finds the file there:

   | Line | What happens |
   |---|---|
   | `..., preview)` | the preview goes to the output file |
   | `Latent: <name>` | the latent goes beside the output, the line with its local path |
   | `Saved: <name>` | the result goes to the output file, the line with its local path |

4. **Cancelled or failed**: the output file is put back as it was before the first preview, or
   removed, as the local server does.
5. **A program reading the output file meanwhile** finds a whole picture, but for the
   moment of a local copy: each fetch goes beside it first.

Files go through the shell (`< file`, `> file`), never as curl arguments, which break accents on
Windows.

### 3. `bash/turbo/server.sh`

- `server start [port] [scan | share]`.
- `stop`, `cancel` and `clear` take a URL too, with the token. `stop` ends the distant server, and
  so what it costs when its machine only lives for it.

### 4. Starting one on Modal: `test/modal.sh serve [--gpu | --big | --b200]` (about 20 lines)

It stays in `test/`, beside `exec`, which already starts a container with the working trees and the
models. `serve` runs `server.sh start 8080 share` there and prints its URL, from `modal.forward`, a
plain TLS tunnel to the port: no Modal code in the server, and none of the time limits of Modal's
web functions. It runs in the terminal like a local server and ends with Ctrl-C, `server.sh stop
<url>`, or the 4 hours that already cap these containers. `modal.forward` is marked experimental
by Modal, which is fine for a test tool.

## Limits, written in the manual

- Previews exist for images only, as today. A video gives its step lines, then the file.
- The server speaks plain HTTP. On the Internet it needs HTTPS in front of it: the host's (as
  Modal's tunnel), a reverse proxy, or an `ssh -L` tunnel. Otherwise the token travels in clear.
- One user at a time, as today: the latest request stops the one in progress.
- The files sent live as long as the server. Rendering a take again (`latent=`) needs its
  references, so the server that made it.
- Ctrl-C here doesn't stop the task there: `server.sh cancel <url>` does.

Not included: turbopixel, which keeps its local server.

## Files

- `runner/server.py`, `bash/turbo/request.sh` (new), `bash/turbo/server.sh`, the seven scripts
  (`text-to-image.sh` and the like: the server block, `getFields` removed, the usage line of
  `server`), `test/modal.sh`, `test/modal_app.py`.
- Lists: `bash/turbo/turbo.pri`.
- Docs: `MANUAL.md` (Running a server), `bash/turbo/README.md`, `test/README.md`,
  `implementation.md` (endpoints, the wrappers' note and its line numbers), `feature.md` and
  `dummy.md` where they say "local server".
- **This plan goes to `doc/distant-server-plan.md`, the first file written.**

## Verification

One targeted check at a time.

1. **Local, free, against a stand-in server** that streams known lines: all seven scripts, in bash
   and dash, with a port and with a URL. Fields exact, inputs sent once, a preview then the result,
   an mp4 and its latents, accents in every path, and the output file put back after a cancel.
2. **Local, free, against the real server** with `share`: refuses to start without a token, 401
   with a wrong one, `/file/../x` stays in the folder, `image-adjust` and `image-apply-mask` give
   the same bytes through the URL as through the port.
3. **Time** of a local request, old scripts against new, alternated: it must not be slower.
4. **Modal, one L40S container, about 5 minutes ($0.20 to $0.30, estimated)**: a z-image-turbo
   image with its previews, a flux2-4b edit of a picture with an accent in its name, the same edit
   again (nothing sent, no model load), a cancel, then `server.sh stop <url>`. I look at the
   images, and check that no Modal app is left running.
5. **A real video** needs a B200 (about $0.50, estimated). Step 1 already covers the same code with
   a real mp4, so I run it only if you ask.

Measures go in `doc/observation.md`.

## Commits

On request only, no Claude trailer, no push without "push". `update.sh` stays yours.
