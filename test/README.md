# [turboCLI](../README.md) tests

Two suites: `unit.sh` checks the code, on any machine and on GitHub ([Unit tests](#unit-tests)),
`run.sh` the models, on a machine that has them.

`run.sh` runs each engine, stock and comfy, at a fixed seed and checks two things against this
machine's reference: its image is byte-identical, and its sampling is no slower beyond a
tolerance. Run it before and after a turboCLI or turbo-offloader update, locally or on a cloud
GPU, on CUDA, MPS or CPU. It needs bash and perl, which Git Bash, Linux and macOS have, and
`SKY_PATH_BIN` pointing at the install.

```
test/run.sh [options] [engine ...]
```

No engine runs every installed one; an engine that is not installed is skipped. Each runs the modes
it has: text to image (a fox in a snowy forest), image to image (an edit of
[old/knight.png](old/knight.png), an upscaler enlarging
[old/knight-small.png](old/knight-small.png), 368x512, to the size's height: x2 at 1024, x4 at
2048, x8 at 4096, x2 at least) and image to mask (the `mask` engine on
[old/chest.png](old/chest.png) against [old/courtyard.png](old/courtyard.png), the matte engines on
the knight). The ESRGAN upscalers have no steps: like a mask, their time is shown, not judged;
SeedVR2's one step is.

The video cases are a suite of their own, `--video`, which a plain run leaves out: MiniMax H3
wants a GPU that holds it, a B200 on Modal (`modal.sh run --video`). Text to video and reference to
video, 5 s: a camera pushing in on a snowy forest, then on the knight as its first frame, then
with the knight as a picture reference (`reference-to-video-ref`), then with the knight's video as
a reference video, its sound included (`reference-to-video-video`, `old/knight.mp4`, ComfyUI's H3
engines alone); the output an mp4, its md5 the
file's. `--size 512` keeps it to a few minutes an engine. An H3 upscaler
(`comfy-minimax-h3-upscale`, `comfy-minimax-h3-quality-upscale`) has one case, reference to video:
its base engine's knight take, made once a run by turbo with `latent=save`
(`results/<machine>/take-<engine>.*`, not timed), rendered again from its latents alone at twice
the size; ComfyUI's side refines the same latents with the experimental H3's graph (the
community MiniMax H3 latent upscaler node, which `comfyui.sh` installs), so `--comfy-only` needs
turbo too.

The `adjust` engine (`image-adjust.sh align,color`, register it with `install.sh adjust cpu`)
has two cases against [old/knight-small.png](old/knight-small.png): `image-adjust` on
[old/knight-drift.png](old/knight-drift.png),
an engine's drift, and `image-adjust-night` on [old/knight-night.png](old/knight-night.png), a
night the prompt asked for. Besides its image, each must print what each fix did: the drift
`align: ..., aligned` and `color: ..., matched`, the night `aligned` and `color: ..., left as
is`. A fix that stops working still saves an image, which `--record` would keep; the line fails
the case instead. No steps either: their time is shown, not judged.

| option | |
|---|---|
| `--renderer <cuda\|mps\|cpu>` | cuda when nvidia-smi answers, mps on macOS, else cpu |
| `--size <N\|WxH>` | output size, `N` square or `WxH` (e.g. `1024x768`); 1024 on cuda, 512 on mps and cpu |
| `--record` | write this machine's reference instead of checking it |
| `--repeat <N>` | run each case N times and keep the fastest; the image must not change |
| `--cool` | before each run, wait for the GPU to cool to 50 °C, or pause 60 s on mps and cpu |
| `--warmup` | before each case, one run of each side that is not kept, so no measured run reads the files cold |
| `--free <GiB>` | hold the GPU's memory but these, as on a smaller GPU (cuda): the image must not change, the time is shown, not judged |
| `--tolerance <P>` | percent slower still passing, 10 by default |
| `--comfy <dir>` | also run the comfy engines through the ComfyUI in `<dir>` |
| `--comfy-only <dir>` | run the comfy engines through that ComfyUI alone, no turbo |
| `--mode <case>` | only that case (`reference-to-video-ref`, ...), to rerun what a fix touched |
| `--video` | the video suite instead (a video `--mode` implies it) |

Without `--warmup` or `--repeat`, the side that runs first can print `SLOWER` from its first step
alone, which streams the weights in: a single run checks the image, not the time.

## Unit tests

`unit.sh` checks the code rather than the models: no GPU, no model, no download from Hugging Face.
It tests the `runner/` and the scripts of this checkout, with the install of `SKY_PATH_BIN`. GitHub
runs it on each push to `master` and each pull request (`.github/workflows/test.yml`), on Linux,
Windows and macOS.

```
test/unit.sh test                   # all of it, test/unit
test/unit.sh test color             # one module, test_color.py
test/unit.sh coverage [module]      # what the last run covered, against its minimums
test/unit.sh bench [module]         # Linux, valgrind: what each function costs
```

- **test** first reads all the code with pyflakes, which names an undefined variable a move or a
  revert leaves behind. Then one test class per function, named after it: `Edges` for `_edges`, in
  `test_align.py` for `align.py`. A function without its class fails the run.
- **coverage** fails when a function was never called, or a module has less than its percents of
  lines and branches in [unit/coverage.tsv](unit/coverage.tsv), 100 when it isn't there. The lines
  are in `results/unit/html`. Some lines are of one system: GitHub merges the three.
- **bench** (10 minutes on GitHub) counts instructions and memory, which a busy machine doesn't
  change. The values are those of GitHub's machine: on another, the smallest functions can be 10%
  away. It measures each `bench()` of a test class, a whole generation of 4 steps and of 8 on a
  tiny model, and the start of each command with the modules it imports. Over 5% from
  [unit/benchmark.tsv](unit/benchmark.tsv) fails, either way: `FAIL` went up, `LOWER` went down and
  its value is to keep, `NEW` has no value yet. A run that fails writes the new values to
  `results/unit/benchmark.tsv`, which GitHub attaches. They replace the old ones only when the
  change is meant. An update of the pins (PyTorch, diffusers, turbo-offloader) can move them too.
  `update.sh` pushes its own commits, so there the new values, GitHub's, go in the next one.

A new function needs its class, and a `bench()` when it computes, parses, searches or copies.
Otherwise it goes by its name on its module's line of `benchmark.tsv`, those marked `-`. A bug that
is known and left has its test marked `expectedFailure`, and is in
[../doc/observation.md](../doc/observation.md).

## Record, update, check

Images are only byte-identical on the same machine and software stack, so each machine has its
own reference in [reference/](reference/), named by its renderer, device and size, and committed:

```
test/run.sh --record                # before the update: this machine's images and timings
...                                 # update turbo-offloader or turboCLI, deploy it
test/run.sh                         # after: SAME and within the tolerance, or it fails
```

Each run prints its time from launch to image: ComfyUI's from its server's launch to the image it
returns, turbo's from its script's launch to its `Saved:` line, where a client takes the image.
Each case prints its sampling time, then the load, encode and decode around it, and its result:
`SAME` or `DIFFERS` for the image, the time against the reference (`+3%`), and `SLOWER` past the
tolerance. The mask engines have no steps and their time is mostly start-up: it is shown, not
judged. Turbo's sampling includes its step previews, about 1%, on by default as in any run.
A case the reference does not have yet is `NEW`. The run exits with 1 when any case
fails, and leaves its images, logs and summary under `results/` (not committed).

A laptop throttles as it heats up, which reads as a slowdown that is not one. `--cool` starts
every run cool, `--repeat 2` or more keeps each case's least throttled run, and prints `UNSTABLE`
if a case's image changes between its runs. Record with them too: a reference recorded hot makes
every later run look faster, and hides a real slowdown. Each repeat swaps which side goes first,
so neither always reads the files cold.

With `--repeat 1` turbo always goes first, so against ComfyUI it alone reads the model files cold
and ComfyUI finds them cached. The cold read lands in turbo's load and encode, and in its
sampling too, since a streamed model reads its weights during the first step: on Modal, where the
files are on a network Volume, comfy-minimax-h3-image at 4096² sampled in 23.27 s against
ComfyUI's 18.90 s (+23%, `SLOWER`) with one repeat, and in 19.30 s against 19.32 s with two.

Repeats alone leave a smaller bias: the first step keeps getting faster run after run as the files
warm, so the side running last gets the warmest one, and with an odd `--repeat` that is ComfyUI.
comfy-z-image-turbo at 1024² on the L40S, three repeats: turbo's first step 6.66, 3.79, 3.86 s
(first, second, first), ComfyUI's 3.86, 3.81, 3.61 s, a +2% that was the order. `--warmup` runs
each side once before measuring, every measured run then warm. Judge turbo against ComfyUI with
`--warmup --repeat 2`.

## Against ComfyUI

`--comfy <dir>` runs each comfy engine that has a ComfyUI graph in [comfy.py](comfy.py) through
the ComfyUI install in `<dir>` (the folder with `main.py`) too, alternating with turbo so heat
lands on both alike. Each side is checked against its own reference lines, and turbo's sampling
against ComfyUI's, with the PSNR between their images (reported only: the samplers differ by
design). `--comfy-only <dir>` runs ComfyUI alone, for a ComfyUI update (a re-sync of the vendored
code to a new tag). ComfyUI runs with its portable `python_embeded`, its `venv`, or `COMFY_PYTHON`,
on port 8199, a fresh server per run. ComfyUI writes its graph in the image, so a changed graph
gives `DIFFERS` on the same pixels: compare those, then record it again.

The model files come from each engine's `COMFY` declaration, so the graphs follow the engines;
an engine whose files are not in that ComfyUI is skipped.

## With little VRAM

A model that fits its GPU never streams, so an L40S alone misses what breaks on a laptop. `--free`
(`fill.py`) leaves a run only so much VRAM: a wrong transfer then gives another image, `DIFFERS`
against the reference made with all of it. Run it on a comfy engine's edit after a re-sync:

```
test/modal.sh run --free 3.6 --mode image-to-image comfy-qwen-image-2-1-turbo
```

An engine whose LoRA patches quantized weights can differ there without a fault: they requantize as
residency changes, in ComfyUI too (Qwen-Image-Edit 2511).

## On Modal

`modal.sh` runs the same suite on an L40S GPU on Modal, for a second machine's reference, with
turboCLI's own scripts in the container:

```
test/modal.sh install comfy-flux2-4b z-image-turbo mask    # on CPU: install.sh per engine
test/modal.sh run --record comfy-flux2-4b                  # on the L40S: test/run.sh, options
test/modal.sh run --comfy /opt/ComfyUI                     # every engine, against ComfyUI
test/modal.sh run --renderer cpu --size 256 comfy-flux2-4b # on a CPU container, no GPU billed
```

The image holds ComfyUI too, in `/opt/ComfyUI` (`test/comfyui.sh`: the tag turbo-offloader
vendors, on turboCLI's torch, with the Krea 2 edit and MiniMax H3 latent upscaler node packs),
its models the Volume's. A CPU run keeps the CPU path honest; it is slow, so a small size and
a few engines, now and then.
`modal.sh exec <command>` runs a command in the same setup on CPU, for a look around, and
`modal.sh exec --gpu <command>` on an L40S, `modal.sh exec --b200 <command>` on a B200 (180 GB,
MiniMax H3's bf16 files resident; turboCLI and ComfyUI there without ComfyUI's pinned copy of
the weights, `OFFLOADER_DISABLE_PINNED_MEMORY=1` and `--disable-pinned-memory`, in a 104 GiB
container). The command goes through this machine's shell first, so a `$VARIABLE` expands
here: write the container's paths literally (`/opt/sky/...`). A run's logs and images come back
into `results/modal/`, and what an `exec` writes to `out/` into `results/modal/exec/`. The engine
records are the Volume's, which the container commits: a command that changes one works on a copy
outside it.

The L40S containers have 64 GiB of RAM. A model past that, the stock MiniMax-H3-Image (135 GB),
would stream off the Volume every step, so its runs take `--big`, a container with 224 GiB
(`modal.sh run --big ...`, `modal.sh exec --big ...`), and so do comfy-minimax-h3-image's, whose
references were recorded there (it fits 64 GiB, its sampling 16% slower). MiniMax-H3-Image is
made for 4 to 20 MP, best at 16 MP, so it runs at `--size 2048` and `--size 4096` too, each size
its own reference file. The video suite runs on B200 containers (`modal.sh run --video
--size 512 --comfy /opt/ComfyUI`), its reference file the B200's.

`modal.sh serve --gpu` (or `--big`, `--b200`) starts a shared server there instead, with this
side's `TURBOCLI_TOKEN`, and prints its URL: the scripts of `bash/turbo` take it as their server.
It is billed until `server.sh stop <URL>`, Ctrl-C or 4 hours.

To make images with `exec`: `--gpu` for the image engines, comfy-minimax-h3-image too (a 16 MP
edit in a fresh container: billed $0.074), `--b200` for video only, and one container with
`server.sh` for several images. `implementation.md` (Generating images on Modal) has the figures
and the commands.

The working trees of turboCLI and turbo-offloader (`../turbo-offloader`, or `TURBO_OFFLOADER`) go
up as they are, so it tests what is about to be committed. The image is turboCLI as its
`build.sh` builds it, made again when the build scripts change; the models and engine records stay
on the `turbo-models` Volume, so a run downloads nothing. A run brings the L40S's reference and its
summary back into `test/`. It needs the Modal CLI logged in (`pip install modal`, `modal setup`),
and a Modal Secret `hf-token` holding `HF_TOKEN` for the gated engines.
[modal_app.py](modal_app.py) only carries the script into a container (`modal shell` would need no
Python, but has no Windows support). Each call is an ephemeral `modal run`: nothing stays deployed
or running. A run is parallel: one L40S per engine (`MODAL_JOBS` at a time, 8 by default, under the
account's GPU limit), and `test/modal.sh run --list` prints the engines it would test without
starting any. Ctrl-C stops the containers a run started; a run killed otherwise can leave its apps
behind on Windows: `modal app list`, then `modal app stop -y <id>` for each.
