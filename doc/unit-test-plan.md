# Plan: unit tests, coverage and performance checks for turboCLI, on the GitHub CI

## Context

turboCLI's only suite, `test/run.sh`, needs a GPU and the real models. It can't run on each push,
so a regression only shows up in use. We add a unit test suite that runs on each push, without a
GPU, a model or a download from Hugging Face. It guarantees two things:

- **The code is covered thoroughly**: each of the ~210 functions and methods of `runner/` has its
  own test, and so do the functions of the shell scripts. Coverage is measured by line and by
  branch, and can't go down.
- **Nothing gets slower or heavier**: every function that does work has its instructions and its
  memory measured, and so do the start of each command and a whole request. The run fails when one
  goes up.

Rules: efficient, minimal, clean and simple; the same approach as Sky's suite; 99 columns.
`test/run.sh` stays as it is, for the real images and the sampling times on a GPU.

## Coverage

- **One test class per function, one test file per module.** `runner/align.py` is tested by
  `test/unit/test_align.py`, and its `_edges` by `class Edges`. The cases: normal, empty, invalid,
  limits, unicode.
- **Goal: 100% of the functions, and at least 95% of the lines and branches of each module.**
  - No module or function is exempted. The engines' pipelines and the matte engines run with tiny
    stand-in models on the CPU.
  - The CUDA and Apple branches are reached by telling the code that the device is there.
  - Linux, Windows and macOS are measured, then merged, so the lines of each system count.
- **The run fails** when a function is never called, or when a module goes under its minimum in
  `coverage.tsv`. The report lists each line that isn't covered. At the end I give you that list,
  with the reason for each. No exclusion comment is added to the sources.

What the tests check:

- **Images** (`align`, `color`, `transfer`, `_mask`, `_apply`, `_segment`, `esrgan_upscale`): each
  step on a case whose answer is known. A tile shifted by 3 pixels gives 3, a blob gives its box.
  Then `run` as a whole, in each image mode.
- **Engines**: the declaration of every engine, then `load`, `extra_key`, `loras`, `check` and each
  method a pipeline defines. The models and the backend are stand-ins, diffusers and transformers
  are the real ones. So a diffusers update that renames a class or a method we override fails here.
- **Core**: each function with a stand-in pipeline. Then a tiny pipeline with random weights goes
  through `generate` for real, with `offload=none` and with turbo-offloader, on the CPU.
- **Install and check**: each function in a temporary folder, with Hugging Face replaced. Failed
  downloads, models shared by two engines, a damaged `engine.json`.
- **Server**: each endpoint and each function, with a stand-in `generate`. The latest request
  stopping the previous one, the token, the files, a path trying to leave the folder.
- **Scripts**: each function of `request.sh` alone. Then each script with each of its options,
  against the server by port and by URL, and without a server against a stand-in `python` that
  checks its arguments. `sh` is dash on Ubuntu, which checks that they stay POSIX.

## Performance

Timings vary too much on CI machines to catch a small slowdown, so we count what doesn't vary.
`benchmark.tsv` holds the reference, and `sh test/unit.sh bench` compares with it on Linux:

| Measured | How | What it catches |
|---|---|---|
| **Instructions** of each function that computes, parses, searches, converts or copies | valgrind's callgrind, once warm | a slower function, numpy and OpenCV included |
| **Peak memory** of the same functions | Python's `tracemalloc` | an extra copy of an image |
| **The start** of `cli`, `check`, `install` and `server` | instructions, and modules imported | an import that slows each command |
| **A whole `generate`** on the tiny pipeline, 4 steps then 8 | instructions | our own cost per request, and per step |

- **It fails above +5%**, stricter than Sky's 10%, as two runs should agree within 1%.
- **The reference is fixed**, so small slowdowns can't add up over several pushes. When something
  gets faster by more than 5%, the run asks to lower its value, so the gain is kept.
- **Every function is either measured or named as trivial**: a new one that is neither fails the
  run, so none is forgotten.

What costs seconds rather than instructions is checked by ordinary tests, on the three systems:

- `check`, `install` and the engines' discovery never import torch or diffusers;
- a second request loads no model, and the same prompt is not encoded twice;
- another LoRA or option reloads only when it has to;
- a script sending a request to a local server starts no more processes than today.

**The speed of a real generation needs a GPU**, which GitHub's free machines don't have.
`test/run.sh` already checks it against each machine's reference. It stays the check to run before
an update of turbo-offloader or PyTorch, on the engines it touches.

## Files

All in `test/unit/`, but the script and the workflow:

| File | What it holds |
|---|---|
| `test/unit.sh` | `sh test/unit.sh <test \| coverage \| bench> [module]`: finds the install, runs |
| `helper.py` | what the tests share: pictures, a temporary install folder, stand-in models and backend, a server on a free port |
| `test_<module>.py` | one per module of `runner/`: `align`, `check`, `cli`, `color`, `core`, `install`, `preview`, `server`, `transfer`, `video` |
| `engine/test_<module>.py` | one per engine module that has code: the six shared ones and about 30 engines |
| `engine/test_engine.py` | one loop over all the engines for their declarations |
| `test_bash.py` | the functions of `request.sh`, then each script |
| `bench.py`, `benchmark.tsv` | the measured functions; function, instructions, memory |
| `coverage.tsv` | module, minimum % of lines and branches |
| `.github/workflows/test.yml` | the CI |

About 3,000 lines in all (estimated). Tables of cases keep the tests short. Python's own
`unittest` runs them. `coverage` and `pyflakes` go to a folder of their own, never in the install.
Pictures and tensors are generated from a fixed seed, no image is added to the repository.

Also changed: `turboCLI.pro`, `test/README.md`, `implementation.md` (Tests), `doc/observation.md`
(the bugs left as they are). **This plan goes to `doc/unit-test-plan.md`, the first file written.**
`runner/` doesn't change, unless a test finds a nasty bug.

## CI

`.github/workflows/test.yml`, on each push to `master`, each pull request, or by hand. A new push
cancels the previous run. `contents: read` is its only permission, and it uses no secret.

| Job | Runs |
|---|---|
| `test`, on `ubuntu-24.04`, `windows-latest` and `macos-15` | the install, then the tests, measured |
| `bench`, on `ubuntu-24.04` | the install, pyflakes, then `unit.sh bench` |
| `coverage`, after the three `test` | merges their measures, checks the minimums, attaches the report |

- **The install is the real one**: `bash/python/build.sh default`, then `bash/turbo/build.sh cpu`
  (`mps` on macOS). The pins stay in one place and the install is tested too. The tests run the
  checkout's `runner/` with that install's Python and backend.
- The counts stay stable with a pinned Ubuntu, `PYTHONHASHSEED=0` and one thread.

Goal: the tests under two minutes per system and the benchmarks under ten, plus the install.

## Steps

One step at a time, each running only its own modules. Each step brings its tests, its benchmarks
and its minimums in `coverage.tsv`.

1. **The whole chain on `color.py`**: its four functions, their benchmarks, its coverage,
   `unit.sh`, the workflow. This proves valgrind with our Python 3.14 before we write the rest.
2. The image modules, then the engines' shared modules.
3. `install`, `check`, `cli`, `preview`, `video`, `core`.
4. The engines.
5. `server`, `request.sh` and the scripts.
6. The docs, and the list of the lines not covered.

## Bugs found on the way

A test checks what the function should do, not what it does today.

- **Only a nasty bug is fixed**: one that real use hits, and that crashes, loses a file, gives a
  wrong result or hangs. I tell you first, the fix is the smallest one, in its own commit.
- **Any other goes in `doc/observation.md`**, in one section: what happens, with which input, and
  why it was left. `runner/` doesn't change. Its test is marked `expectedFailure` and names that
  section, so the run passes and the bug stays visible.
- The same for a slow function found while measuring: noted, not optimized.

## Verification

- **The suite catches what it should**: I break a function, make one 10% slower, add a copy of an
  image, import torch in `check` and remove a test, and check that each one fails. Then I put them
  back.
- **On this PC (Windows)**: each module as it is written, then the whole suite once at the end.
- **On Linux**: this PC has no Linux, so one small CPU container on Modal (no GPU, a few cents,
  estimated) for dash, valgrind and the first `benchmark.tsv`, run twice to check the 1%.
- **On the CI**: needs your push. I can see whether each job passes, but GitHub only shows the logs
  to a signed in user, so I'd ask you for the log of a failed one.
- **macOS** is only tested by the CI.

## Risks

- **valgrind with Python 3.14 and PyTorch is untested here.** Step 1 settles it. Where it fails, we
  count the lines of Python executed instead: as stable, but blind to the work inside the library.
- **Stand-in models check our code, not the pictures.** A wrong color in a real generation is still
  for `test/run.sh`, on a GPU.
- **The counts can move** when a pin changes. `benchmark.tsv` is then updated in the same commit.

## Commits

On request only, no Claude trailer, no push without "push". `update.sh` stays yours.
