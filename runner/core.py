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

#==================================================================================================
#  LGPL shared diffusion engine. What both front-ends (cli.py one-shot, server.py HTTP) share:
#  offload-backend discovery, engine discovery, the resident-pipe cache, and one generation.
#
#  Engine-specific knowledge lives in engine/<name>.py (ID/PIPELINE/MODES/CFG + optional
#  extra_key()/loras()/load()); placement strategy lives behind the ../backend/<mode>/ seam
#  (external, may be GPL) -- reached here only by string name + the fixed seam methods, never by
#  importing a backend.
#==================================================================================================

import os
import gc
import glob
import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import re
import sys
import time
import traceback

# NOTE: diffusers and transformers each scan every installed package's metadata as they import
#       (~1.7 s on Windows), to turn an import name into its package's. Without the map they look
#       the import name up, which finds every package we install.
importlib.metadata.packages_distributions = dict


class _LazyModels(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """diffusers' models/transformers and models/autoencoders packages import every model they
    hold (over a hundred, more each release) where a run uses one or two: their `from .x import
    Name` lines become a name map instead, each module imported on first use. transformers.models
    is left empty: it reads all its models' sources for a map transformers itself just made."""

    PACKAGES = ("diffusers.models.transformers", "diffusers.models.autoencoders",
                "transformers.models")

    def find_spec(self, name, path, target=None):
        if name not in self.PACKAGES:
            return None

        spec = importlib.machinery.PathFinder.find_spec(name, path)
        spec.loader = self
        return spec

    def exec_module(self, module):
        with open(module.__spec__.origin, encoding="utf-8") as f:
            names = {name: source for source, line in
                     re.findall(r"^\s*from \.(\w+) import ([\w, ]+)$", f.read(), re.M)
                     for name in re.findall(r"\w+", line)}

        def lazy(name):
            if name not in names:
                raise AttributeError("module %r has no attribute %r" % (module.__name__, name))

            return getattr(importlib.import_module("." + names[name], module.__name__), name)

        module.__getattr__ = lazy


class _LazyStats(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """scipy.stats, which many diffusers schedulers import for their beta sigmas only: imported on
    first use."""

    def find_spec(self, name, path, target=None):
        if name != "scipy.stats":
            return None

        spec = importlib.machinery.PathFinder.find_spec(name, path)
        self.loader, spec.loader = spec.loader, self
        return spec

    def exec_module(self, module):
        def lazy(name):
            if name.startswith("__"):
                raise AttributeError("module %r has no attribute %r" % (module.__name__, name))

            del module.__getattr__
            self.loader.exec_module(module)
            return getattr(module, name)

        module.__getattr__ = lazy


sys.meta_path[:0] = [_LazyModels(), _LazyStats()]

#--------------------------------------------------------------------------------------------------
# Offload backend discovery -- MUST run before `import torch`
#--------------------------------------------------------------------------------------------------

# NOTE: torch swaps a few ops for Triton kernels (Linux) that each process sets up again, ~0.5 s
#       for the one product a text encoder's rotary table takes.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

# Optional weight-streaming plug-ins discovered as ../backend/<mode>/ subpackages (relative to
# cwd, which the wrappers cd into -- the deployed diffusion dir). Each exposes the seam
# (pre_torch_init/available/supports/load_pipe + optional prepare/reclaim/release);
# pre_torch_init() must precede torch, and a failed init is skipped. This names no specific
# backend.

OFFLOAD_MODES = set()     # every backend/<mode>/ present (whether or not it initialised)
OFFLOAD_BACKENDS = {}     # mode -> ready backend module (pre_torch_init succeeded + available())

# Built-in (non-backend) placement strategies handled by Context.apply_offload().
NATIVE_OFFLOADS = ("none", "model_cpu", "sequential_cpu")

# Engine-declared LoRAs live in this subfolder of the model dir (apart from the checkpoint).
LORA_DIR = "lora"

for _path in sorted(glob.glob(os.path.join("backend", "*", "__init__.py"))):
    _mode = os.path.basename(os.path.dirname(_path))

    OFFLOAD_MODES.add(_mode)

    try:
        _mod = importlib.import_module("backend." + _mode)

        _mod.pre_torch_init()

        if _mod.available():
            OFFLOAD_BACKENDS[_mode] = _mod
    except Exception:
        pass

import torch

#--------------------------------------------------------------------------------------------------
# Engine discovery -- cheap: engine modules import no torch/diffusers at top level
#--------------------------------------------------------------------------------------------------

ENGINES = {}   # name -> engine module

# NOTE: The modes whose result is a video (runner/video.py), the others an image.
VIDEO_MODES = ("text-to-video", "reference-to-video")

# NOTE: What a video's saved latents keep of its request (latent=save): what it was made from,
#       the seed and steps resolved, not where it went.
LATENT_SETTINGS = ("engine", "mode", "prompt", "images", "loras", "options", "width", "height",
                   "duration", "seed", "inference")

for _path in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "engine", "*.py"))):
    _file = os.path.basename(_path)

    if _file.startswith("_"):
        continue

    _emod = importlib.import_module("%s.engine.%s" % (__package__, _file[:-3]))

    ENGINES[_emod.ID] = _emod

# Resolve BASE inheritance now that every engine module is imported: a variant declaring
# `BASE = "<base id>"` inherits the contract symbols it omits (see engine/_inherit.py).
importlib.import_module("%s.engine._inherit" % __package__).resolve(ENGINES)


def log(message):
    print(message, flush=True)


#--------------------------------------------------------------------------------------------------
# Resident pipeline cache
#--------------------------------------------------------------------------------------------------

# The currently loaded pipeline and the key it was loaded with:
# (name, model, renderer, offload, slicing) + engine.extra_key(params).
pipe = None
pipe_key = None

# When _collect last ran.
last_collect = 0.0


def _resolve(spec):
    """'diffusers:Flux2KleinPipeline' -> the class (imported lazily, only when an engine loads)."""
    module_name, cls_name = spec.split(":")

    return getattr(importlib.import_module(module_name), cls_name)


def _device_dtype(renderer):
    if renderer == "cuda":
        return "cuda", torch.bfloat16

    if renderer == "mps":
        return "mps", torch.float16

    return "cpu", torch.float32


def parse_loras(spec):
    """Parse the optional `loras` param into [(path, weight), ...].

    Wire format: comma-separated entries, each "<path>@<weight>". The weight is taken after the
    LAST '@' so Windows paths (which contain ':' but never '@') parse cleanly. A missing weight --
    no '@', or a trailing '@' with nothing after it -- defaults to 1.0. Any finite float is
    accepted: diff-style patches legitimately use >1 and negative strengths (ComfyUI does not
    clamp either). Empty/blank -> []."""
    out = []

    for item in (spec or "").split(","):
        item = item.strip()

        if not item:
            continue

        path, sep, weight = item.rpartition("@")

        if sep:
            weight = weight.strip()
            # Any finite float; a missing weight (trailing '@') defaults to 1.0.
            out.append((path.strip(), float(weight) if weight else 1.0))
        else:
            # No '@' -> rpartition put the whole string in `weight`; the path is it, weight
            # defaults.
            out.append((weight.strip(), 1.0))

    return out


def default_folder():
    """The model folder: `model` inside the `turbo` install dir, side by side with runner/ (the
    runner lives in <install>/runner/, so models sit at <install>/model). Deduced from the runner's
    own path -- no caller ever names it. Holds only canonical weights, shared across engines."""
    install = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(install, "model")


def engine_folder():
    """The engine registry folder: `engine` inside the install, beside model/ and runner/. Holds
    one dir per installed engine -- its engine.json manifest, and (for a comfy engine) its loader
    scaffold. Deduced from the runner's own path (mirrors default_folder())."""
    install = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(install, "engine")


def resolve_model(mod, params):
    """The engine's on-disk dir. A comfy engine (declares COMFY) resolves to its registry entry
    engine/<id> -- its scaffold + engine.json live there, referencing the reused ComfyUI weights. A
    stock engine resolves to model/<its MODEL["model"]>, the canonical diffusers repo, falling back
    to model/<id> when it names none (the folder IS the id unless a MODEL renames it -- which stock
    engines do, since their canonical repo name is not the id). Both folders are deduced from the
    runner's path, never passed in."""
    if hasattr(mod, "COMFY"):
        return os.path.join(engine_folder(), mod.ID)

    spec = getattr(mod, "MODEL", None)
    name = (spec.get("model") if spec else None) or mod.ID

    return os.path.join(default_folder(), name)


class Ctx:
    """The firewall handed to an engine's load(): core helpers only, never backend internals.

    backend is the resolved seam module (or None). apply_offload()/from_pretrained() are the shared
    mechanics so an engine module never re-implements placement or the diffusers load. loras is the
    user-supplied LoRA list [(path, weight), ...] (empty if none); an engine merges with its own.
    """

    def __init__(self, renderer, offload, backend, model, loras=()):
        self.renderer = renderer
        self.offload = offload
        self.backend = backend
        self.model = model
        self.loras = list(loras)
        self.device, self.dtype = _device_dtype(renderer)

    def apply_loras(self, p, lora_list):
        """Load + activate a list of (path, weight) LoRAs on a NON-backend pipe (the diffusers
        path). No-op for an empty list. The backend path passes the same list to
        load_pipe(lora_files=...) instead, which applies them on-cast. Used by _default_load and by
        the LoRA-preset engines, so the load_lora_weights + set_adapters dance is written once."""
        if not lora_list:
            return p

        names, weights = [], []

        for i, (path, weight) in enumerate(lora_list):
            name = "lora%d" % i
            folder, filename = os.path.split(path)

            p.load_lora_weights(folder or ".", weight_name=filename, adapter_name=name)

            names.append(name)
            weights.append(weight)

        p.set_adapters(names, adapter_weights=weights)

        return p

    def from_pretrained(self, spec):
        cls = _resolve(spec)

        return cls.from_pretrained(
            self.model,
            torch_dtype=self.dtype,
            use_safetensors=True,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )

    def apply_offload(self, p):
        """The shared non-backend placement (none / model_cpu / sequential_cpu). No-op intent for a
        backend pipe, which the backend already placed."""
        device, offload = self.device, self.offload

        if device == "cuda":
            if offload == "model_cpu":
                p.enable_model_cpu_offload()
            elif offload == "sequential_cpu":
                p.enable_sequential_cpu_offload()
            else:
                p.to("cuda")
        elif device == "mps":
            if offload == "model_cpu":
                p.enable_model_cpu_offload(device="mps")
            elif offload == "sequential_cpu":
                p.enable_sequential_cpu_offload(device="mps")
            else:
                p.to("mps")

        return p


def engine_type(mod):
    """The engine identity the backend seam understands (it keys the pipeline class + supports()
    off this string). Defaults to the registry ID; a module variant -- e.g. a LoRA preset that
    registers under its own ID but reuses a base engine -- overrides TYPE to keep speaking the
    seam's vocabulary while staying selectable as a distinct engine."""
    return getattr(mod, "TYPE", mod.ID)


def by_mode(value, mode):
    """An engine's INFERENCE or CFG value: one for every mode, or a dict of one per mode."""
    return value[mode] if isinstance(value, dict) else value


def _default_load(ctx, mod, params):
    """Default load for engines with no load() hook: build + place via the standard diffusers path.
    A module's optional loras(params) -> [(filename, weight), ...] is resolved against the model
    folder and applied first, then any user-supplied LoRAs (ctx.loras)."""
    model = ctx.model

    preset = mod.loras(params) if hasattr(mod, "loras") else []
    lora_dir = os.path.join(model, LORA_DIR)
    lora_files = [(os.path.join(lora_dir, name), weight) for name, weight in preset] + ctx.loras

    if ctx.backend:
        # The backend keys placement off engine_type(mod) but needs the concrete diffusers classes
        # to build/meta-load; hand it the engine's declared PIPELINE/TRANSFORMER (resolved lazily,
        # same as the native path) so the class table lives here, not duplicated in the backend.
        transformer = getattr(mod, "TRANSFORMER", None)
        return ctx.backend.load_pipe(
            model, ctx.dtype,
            _resolve(mod.PIPELINE), _resolve(transformer) if transformer else None,
            device=ctx.device, lora_files=lora_files or None,
        )

    p = ctx.from_pretrained(mod.PIPELINE)
    ctx.apply_loras(p, lora_files)

    return ctx.apply_offload(p)


def _engine_key(mod, params):
    extra = ()

    if hasattr(mod, "extra_key"):
        extra = tuple(mod.extra_key(params))

    # User LoRAs are part of the pipe identity, so changing them reloads (== a different cached
    # pipe).
    loras = tuple(parse_loras(params.get("loras", "")))

    return (mod.ID, resolve_model(mod, params), params["renderer"],
            params["offload"], params["slicing"]) + extra + (loras,)


def release_pipe(reason):
    """Drop the resident pipeline (config change / idle / explicit clear). Tears down any offload
    backend first so host-pinned weights + file handles + offloader<->module cycle are freed."""
    global pipe, pipe_key

    if pipe is None:
        return False

    log("Releasing current model (%s)..." % reason)

    renderer = pipe_key[2]

    backend = getattr(pipe, "_offload_backend", None)

    if backend is not None:
        backend.release(pipe)

    del pipe

    pipe = None
    pipe_key = None

    gc.collect()

    if renderer == "cuda":
        torch.cuda.empty_cache()
    elif renderer == "mps":
        torch.mps.empty_cache()

    return True


def install_encode_cache(pipe):
    """Cache the text encoder's output by prompt: key each result on the encode call's full inputs,
    hold it on CPU, and evict under host-RAM pressure. Host RAM is read via psutil --
    psutil.virtual_memory().available below min(10GB, max(2GB, 10% of RAM)) triggers eviction,
    worst entry first by 1.3**generation_age * cached_bytes with an LRU tiebreak. The embedding
    is kept on the CPU and moved back to the compute device on a hit, which also frees the VRAM
    it would otherwise pin and lets it count as host RAM for eviction.

    diffusers encodes inside __call__ via self.encode_prompt; wrapping that one method means a
    repeated prompt skips the encoder's forward entirely -- so with an idempotent model loader
    the un-run encoder is never streamed in, leaving the diffusion model resident (a warm run
    spends ~0s on a cached encode). The key is the call's FULL (args, kwargs): an argument that
    isn't cleanly hashable -- a tensor/image, e.g. an image-conditioned edit encode -- makes the
    call uncacheable, so it never gets a false hit. No-op if the pipe has no encode_prompt or the
    cache is already installed."""
    real = getattr(pipe, "encode_prompt", None)

    if real is None or getattr(pipe, "_encode_cache_installed", False):
        return

    import time
    import bisect
    import psutil

    OLD_OOM_MULT = 1.3   # older generations weighted heavier for eviction
    BASE_USAGE = 0.05    # floor per entry -- keeps zero-size entries LRU-ordered
    cpu = torch.device("cpu")
    target = min(10 * 1024 ** 3, max(2 * 1024 ** 3, psutil.virtual_memory().total * 0.10))

    uncacheable = object()

    def norm(v):
        if v is None or isinstance(v, (str, int, float, bool)):
            return v
        if isinstance(v, (torch.device, torch.dtype)):
            return str(v)
        if isinstance(v, (list, tuple)):
            parts = tuple(norm(x) for x in v)
            return uncacheable if any(p is uncacheable for p in parts) else parts
        return uncacheable

    def key_of(args, kwargs):
        a = tuple(norm(v) for v in args)
        kw = tuple((k, norm(kwargs[k])) for k in sorted(kwargs))
        if any(x is uncacheable for x in a) or any(v is uncacheable for _, v in kw):
            return None
        return (a, kw)

    def move(obj, device):
        if isinstance(obj, torch.Tensor):
            return obj.to(device)
        if isinstance(obj, (list, tuple)):
            return type(obj)(move(o, device) for o in obj)
        return obj

    def nbytes(obj):
        if isinstance(obj, torch.Tensor):
            return obj.numel() * obj.element_size()
        if isinstance(obj, (list, tuple)):
            return sum(nbytes(o) for o in obj)
        return 0

    cache = {}   # key -> [cpu_value, bytes, timestamp, generation]
    gen = [0]

    def ram_release():
        if psutil.virtual_memory().available >= target:
            return
        scored = []
        for k, (_, sz, ts, g) in cache.items():
            if g == gen[0]:                    # never evict this generation's own entries
                continue
            bisect.insort(scored, ((OLD_OOM_MULT ** (gen[0] - g)) * (sz + BASE_USAGE), ts, k))
        while scored and psutil.virtual_memory().available < target:
            cache.pop(scored.pop()[2], None)   # highest oom_score first

    def cached_encode(*args, **kwargs):
        key = key_of(args, kwargs)

        if key is None:                        # tensor/image arg -> not safely cacheable
            return real(*args, **kwargs)

        gen[0] += 1
        hit = cache.get(key)

        if hit is not None:
            cpu_value, sz, _, _ = hit
            cache[key] = [cpu_value, sz, time.time(), gen[0]]
            device = getattr(pipe, "_execution_device", None) or pipe.device
            # embeds are read-only downstream (diffusers never mutates them), so hand back the
            # stored tensor directly -- on a same-device hit this aliases it, deliberately, to skip
            # a copy
            return move(cpu_value, device)

        out = real(*args, **kwargs)
        cache[key] = [move(out, cpu), nbytes(out), time.time(), gen[0]]
        ram_release()

        return out

    pipe.encode_prompt = cached_encode
    pipe._encode_cache_installed = True


def get_pipe(mod, params, emit):
    """Load-or-reuse the resident pipeline for this engine+config. Reuses when the key is
    unchanged, else releases and reloads (== server.sh get_pipe)."""
    global pipe, pipe_key

    key = _engine_key(mod, params)

    if pipe is not None and pipe_key == key:
        return pipe

    reload = pipe is not None

    if reload:
        release_pipe("config changed")

    emit("loading %s model (%s / %s)..." % (mod.ID, params["renderer"], params["offload"]))

    renderer = params["renderer"]

    if renderer == "cuda":
        log("GPU: " + torch.cuda.get_device_name(0))
    elif renderer == "mps":
        log("GPU: Apple MPS")

    backend = OFFLOAD_BACKENDS.get(params["offload"])

    ctx = Ctx(
        renderer, params["offload"], backend, resolve_model(mod, params),
        loras=parse_loras(params.get("loras", "")),
    )

    loader = getattr(mod, "load", None)

    if loader is None:
        p = _default_load(ctx, mod, params)
    else:
        p = loader(ctx, params)

    # Keep the backend reachable for prepare/reclaim/release; None for an unbacked pipe.
    if backend is not None:
        p._offload_backend = backend

    # NOTE: This might improve performances.
    p.safety_checker = lambda images, **kwargs: (images, [False] * len(images))

    # NOTE: These are useful for low VRAM gpu(s). ComfyUI's VAE has none, it tiles by itself.
    if params["slicing"] == "slice" and hasattr(p.vae, "enable_slicing"):
        p.enable_attention_slicing()
        p.vae.enable_slicing()
        p.vae.enable_tiling()

    # Prompt-encode cache for the modes with no backend (none / model_cpu / sequential_cpu); a
    # backend may install its own in prepare() instead.
    if backend is None:
        install_encode_cache(p)

    pipe = p
    pipe_key = key

    emit("model ready")

    return pipe


def _collect(device):
    """ComfyUI after a prompt (main.py:461-467): once the result is out, at most every 10 s,
    collect garbage and return the allocator's cached memory."""
    global last_collect

    if time.perf_counter() - last_collect <= 10.0:
        return

    gc.collect()

    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()

    last_collect = time.perf_counter()


def _save(image, params, steps, emit, reference=None):
    """Run the adjust steps against the first input, then save the image. Returns True, what
    generate() answers for a saved image. `reference` is that input when the caller has it
    decoded already; a compute engine reads its inputs itself, so it is read here then."""
    if steps:
        from .engine.adjust import step

        if reference is None:
            from PIL import Image

            reference = Image.open(params["images"].split(",")[0].strip()).convert("RGB")

    # NOTE: A step never costs the render: whatever goes wrong, the image is saved as the steps
    #       before left it.
    for name, limit in steps:
        try:
            image = step(name, image, reference, limit, emit)
        except Exception:
            log(traceback.format_exc())

            emit("%s: failed, left as is" % name)

    # NOTE: ComfyUI's SaveImage compression level. Still lossless; level 6 (PIL's default) costs
    #       ~0.4 s more at 1024² for a few percent of file size. Other formats ignore it.
    image.save(params["output"], compress_level=4)

    # NOTE: Send "Saved:" so the client gets the result as early as possible.
    emit("Saved: " + params["output"])

    return True


def _preview(p, mod, params, images, width, height):
    """The step previews of a generation (runner/preview.py), None without: options say
    preview=none, the engine declares no LATENT, no backend draws them, or the output is one of
    the inputs, which stays as it is until the image is there."""
    from .engine._options import parse_options

    render = next((b.preview for b in OFFLOAD_BACKENDS.values() if hasattr(b, "preview")), None)

    if render is None or not hasattr(mod, "LATENT") or params["output"] in images \
            or parse_options(params.get("options", "")).get("preview") == "none":
        return None

    from .preview import Preview

    return Preview(p.scheduler, lambda clean: render(mod.LATENT, clean, width, height),
                   1 if getattr(mod, "DATAWARD", False) else -1, params["output"])


def _take(params):
    """An upscale request names a take's latents alone (latent=): its prompt, inputs, LoRAs,
    duration and seed are the take's, saved with them (runner/video.py save_latents), at twice
    its size (scale=1: its own); its options too, under the request's, latent=save, scale and
    denoise the request's alone, and a prompt given replaces the take's. The take's engine and
    '-upscale' name the engine, a take the upscale engine made itself (scale=1) included, its
    own latent= and source= left out, the request's source= kept. Returns the request as the
    engine runs it."""
    from .engine._options import parse_options, parse_references
    from .video import load_settings

    references = parse_references(params.get("images", ""))

    path, source = references["latent"], references["source"]

    if path is None:
        return params

    take = load_settings(path)

    if take is None:
        raise ValueError("%s holds no settings: a take saves them with latent=save" % path)
    engine = take["engine"].removesuffix("-upscale")

    if params["engine"] != engine + "-upscale":
        raise ValueError("%s is a %s take: %s-upscale renders it again" % (path, engine, engine))

    options = {k: v for k, v in parse_options(take.get("options", "")).items()
               if k not in ("latent", "scale", "denoise")}
    options.update(parse_options(params.get("options", "")))

    images = [i for i in take.get("images", "").split(",")
              if i and not i.startswith(("latent=", "source="))]

    images.append("latent=" + path)

    if source is not None:
        images.append("source=" + source)

    scale = 1 if options.get("scale") == "1" else 2

    return dict(params, prompt=params.get("prompt") or take["prompt"],
                loras=take.get("loras", ""), duration=take["duration"], seed=take["seed"],
                width=str(scale * int(take["width"])), height=str(scale * int(take["height"])),
                images=",".join(images),
                options=",".join("%s=%s" % option for option in options.items()))


def _video_inputs(references, emit):
    """reference-to-video's input references (engine/_options.parse_references) as the pipeline
    takes them: the frames and the picture references opened, a video as {"video": path}, the audio
    as their paths, the guide as it is, a (path, seconds) pair, and a take's latents read
    (runner/video.py) when given, for an upscale engine (_take), and a video to encode as a take's
    latents (source=) as its path."""
    from PIL import Image

    def load(path, image=True):
        emit("loading input: %s" % path)

        return Image.open(path).convert("RGB") if image else path

    inputs = {"image": [path and load(path) for path in references["frames"]],
              "references": [{"video": load(path, False)} if role == "video"
                             else load(path, role == "image")
                             for role, path in references["references"]],
              "guide": references["guide"]}

    if references["latent"] is not None:
        from .video import load_latents

        inputs["take"] = load_latents(load(references["latent"], False))

    if references["source"] is not None:
        inputs["source"] = load(references["source"], False)

    return inputs


def _save_video(result, params, mod, emit):
    """Write a video engine's result (its frames, soundtrack and frame rate) to the output, at
    the engine's CRF, see runner/video.py, after the latents it carries (latent=save). Returns
    True, as _save."""
    from . import video

    if getattr(result, "latents", None) is not None:
        settings = {k: params[k] for k in LATENT_SETTINGS if k in params}

        for path in video.save_latents(params["output"], result.latents, settings):
            emit("Latent: " + path)

    audio, rate = result.audio if result.audio is not None else (None, None)

    video.save(params["output"], result.videos[0], result.fps, audio, rate,
               getattr(mod, "CRF", video.CRF))

    emit("Saved: " + params["output"])

    return True


def generate(params, emit, should_stop=None):
    """Run one generation. Returns True if an image or a video was saved, False otherwise
    (validation error, cancelled, or superseded). Unexpected errors propagate to the caller
    (cli/server wraps them).

    params: the same plain dict the HTTP API builds (engine, mode, prompt, output, images, loras,
    options, width, height, duration, seed, inference, renderer, offload, slicing). The model
    folder is not a param -- resolve_model() derives it from the runner's path (default_folder()).
    emit: a line sink (print for cli, the socket stream for server).
    should_stop: optional callable -> None | "cancel" | "supersede" (server preemption; None for
    cli).
    """
    engine = params["engine"]
    mode = params["mode"]

    mod = ENGINES.get(engine)

    if mod is None:
        emit("ERROR: unknown engine '%s'" % engine)

        return False

    if mode not in mod.MODES:
        emit("ERROR: engine '%s' does not support mode '%s'" % (engine, mode))

        return False

    # NOTE: An image-to-image result can be adjusted on its first input, the picture it edits
    #       (align, color), see engine/adjust.py. The options are checked before anything loads,
    #       a compute engine's model included (esrgan-upscale).
    steps = []

    if mode == "image-to-image":
        from .engine._options import parse_options
        from .engine.adjust import parse

        try:
            steps = parse(parse_options(params.get("options", "")))
        except ValueError as error:
            emit("ERROR: %s" % error)

            return False

    # NOTE: A video's options are the engine's (OPTIONS: each name and its values), its
    #       references parsed and the engine's own limits checked (check), before anything
    #       loads; an upscale request first made of its take's settings (_take). An image engine
    #       that declares options takes them too, beside the adjust steps.
    engine_options, references = {}, None

    declared = getattr(mod, "OPTIONS", {})

    if mode in VIDEO_MODES or declared:
        from .engine._options import allowed, describe, parse_options, parse_references
        from .engine.adjust import STEPS

        try:
            if mode == "reference-to-video":
                params = _take(params)
                references = parse_references(params.get("images", ""))

            engine_options = parse_options(params.get("options", ""))

            if mode not in VIDEO_MODES:
                engine_options = {k: v for k, v in engine_options.items()
                                  if k not in STEPS and k != "preview"}

            if any(not allowed(declared.get(k, ()), v) for k, v in engine_options.items()):
                raise ValueError("%s takes %s" % (engine, ", ".join(
                    "%s=%s" % (k, describe(v)) for k, v in declared.items()) or "no option"))

            if mode in VIDEO_MODES and hasattr(mod, "check"):
                mod.check(params)
        except ValueError as error:
            emit("ERROR: %s" % error)

            return False

    # A "compute" engine (mask / matte / apply / esrgan-upscale) owns its own generation: no
    # diffusion pipeline and no offloader. It reads inputs from `images`, a scalar from `options`,
    # and returns the finished PIL image. Short-circuit here -- before the offload ladder and
    # get_pipe -- so the resident diffusion pipe is untouched and none of the pipe machinery
    # (progress bar) runs.
    if hasattr(mod, "run"):
        ctx = Ctx(params["renderer"], "none", None, resolve_model(mod, params), [])

        return _save(mod.run(ctx, params, emit), params, steps, emit)

    image_list = [s.strip() for s in params.get("images", "").split(",") if s.strip()]

    offload = params["offload"]

    # Offload backends are validated generically so this names no specific backend.
    if offload in OFFLOAD_MODES:
        backend = OFFLOAD_BACKENDS.get(offload)

        if backend is None:
            emit("ERROR: %s offload unavailable (backend not installed)" % offload)

            return False

        if not backend.supports(engine_type(mod)):
            emit("ERROR: %s offload does not support engine '%s'" % (offload, engine))

            return False

        # Offload eligibility is a turboCLI-side decision: the (model-agnostic) backend claims
        # every engine, but the disk-stream path needs the engine's transformer class to meta-load,
        # so an engine is offload-wired iff it declares TRANSFORMER (engine/<name>.py).
        if getattr(mod, "TRANSFORMER", None) is None:
            emit("ERROR: engine '%s' is not wired for offload (declares no TRANSFORMER)" % engine)

            return False

    elif offload not in NATIVE_OFFLOADS:
        available = ", ".join(sorted(set(NATIVE_OFFLOADS) | OFFLOAD_MODES))

        emit("ERROR: unknown offload '%s' (no backend/%s/ found; available: %s)"
             % (offload, offload, available))

        return False

    p = get_pipe(mod, params, emit)

    device, _ = _device_dtype(params["renderer"])

    seed = int(params["seed"])

    if seed == -1:
        generator = None
    else:
        generator = torch.Generator(device="cpu").manual_seed(seed)

    inference = int(params["inference"])

    # -1 (the run-script default) means "use this engine's own default step count".
    if inference < 0:
        inference = by_mode(getattr(mod, "INFERENCE", 4), mode)

    prompt = params.get("prompt", "")

    kwargs = dict(
        prompt=prompt,
        num_inference_steps=inference,
        generator=generator,
    )

    cfg_name, cfg_value = mod.CFG
    kwargs[cfg_name] = by_mode(cfg_value, mode)

    width, height = int(params["width"]), int(params["height"])

    # NOTE: The models render on a 16 pixel grid, which some pipelines refuse a size off. We
    #       round down to it, as the others do; an engine that renders any size (ANY_SIZE) keeps
    #       the size it was given.
    if not getattr(mod, "ANY_SIZE", False):
        width, height = width // 16 * 16, height // 16 * 16

    kwargs.update(engine_options, width=width, height=height)

    # NOTE: The engine turns the duration into frames, on its model's grid.
    if mode in VIDEO_MODES:
        kwargs.update(duration=float(params.get("duration", "5")))

    # NOTE: The first input as the pipeline takes it, which the steps adjust the result against,
    #       and its alpha, which an upscaler's result takes back.
    reference = alpha = None

    if mode == "image-to-image":
        from PIL import Image

        # NOTE: The images go as they are, each pipeline sizes them its own way.
        prompt_images = []

        for ip in image_list:
            emit("loading input: %s" % ip)

            source = Image.open(ip)

            if not prompt_images and getattr(mod, "UPSCALE", False) \
                    and "A" in source.getbands():
                alpha = source.getchannel("A")

            prompt_images.append(source.convert("RGB"))

        kwargs["image"] = prompt_images

        reference = prompt_images[0]

    elif mode == "reference-to-video":
        kwargs.update(_video_inputs(references, emit))

    # Returns None to keep going, or why we should stop: "cancel" / "supersede".
    def stop_reason():
        return should_stop() if should_stop else None

    preview = prompt if len(prompt) <= 60 else prompt[:60] + "..."

    emit('generating "%s" (%d steps)...' % (preview, inference))

    # This callback handles interruption. If a newer request has arrived, we ask the pipeline to
    # interrupt so the GPU is freed for it.
    def step_end(pipeline, step, timestep, callback_kwargs):
        reason = stop_reason()

        if reason:
            pipeline._interrupt = True

            if reason == "cancel":
                emit("cancelling on request...")
            else:
                emit("stopping for a newer request...")

        return callback_kwargs

    try:
        p._interrupt = False
    except Exception:
        pass

    # We want one clean line per step carrying the SAME elapsed/rate as diffusers own tqdm bar. A
    # disabled bar computes no stats, so we keep the bar fully alive but route its rendering
    # to a sink, then read its format_dict and mirror the native figures.
    class _Sink:
        def write(self, *_):
            pass

        def flush(self):
            pass

    try:
        p.set_progress_bar_config(file=_Sink(), leave=False)
    except Exception:
        pass

    def emit_step(bar):
        fd      = bar.format_dict
        total   = fd.get("total") or inference
        done    = fd.get("n") or 0
        secs    = fd.get("elapsed") or 0.0
        rate    = fd.get("rate")

        percent = int(round(done * 100.0 / total)) if total else 0

        # Format elapsed as MM:SS with tqdm's own helper so it matches the native bar exactly.
        clock = bar.format_interval(secs)

        # tqdm's own convention: s/it once it passes 1s/it, it/s while faster. rate is None until
        # the first timed update.
        if rate:
            inv   = 1.0 / rate
            speed = ("%.2fs/it" % inv) if inv > 1.0 else ("%.2fit/s" % rate)
        else:
            speed = "?it/s"

        shown = ", preview" if preview is not None and preview.fresh else ""

        emit("%3d%%|step %d/%d (%s, %s%s)" % (percent, done, total, clock, speed, shown))

    original_progress_bar = type(p).progress_bar

    # Emit our line right AFTER each tqdm update so format_dict reflects the step just completed.
    # The step_end callback above fires BEFORE the update, which would lag the figures by one step.
    def hooked_progress_bar(*args, **kwargs_):
        bar = original_progress_bar(p, *args, **kwargs_)

        # Heartbeat emitted here (at bar creation = real loop start, after text-encoding) so its
        # 00:00 is truthful and not inflated by encode/warm-up time.
        emit("  0%%|step 0/%d (00:00)" % inference)

        original_update = bar.update

        def update(n=1):
            result = original_update(n)

            try:
                emit_step(bar)
            except Exception:
                pass

            return result

        bar.update = update

        return bar

    p.progress_bar = hooked_progress_bar

    # Per-generation boundaries of the offload backend (no-ops for a pipe without one).
    backend = getattr(p, "_offload_backend", None)

    preview = _preview(p, mod, params, image_list, width, height)
    saved = False

    try:
        try:
            # Load boundary (e.g. reload a managed text encoder to GPU before the pipeline reads
            # its execution device).
            if backend is not None:
                backend.prepare(p)

            with torch.inference_mode():
                result = p(callback_on_step_end=step_end, **kwargs)
        finally:
            # Restore the cached pipeline's original method.
            try:
                del p.progress_bar
            except Exception:
                pass

        # Interrupted mid-run: discard the partial result.
        reason = stop_reason()

        if getattr(p, "_interrupt", False) or reason:
            if reason == "cancel":
                emit("CANCELLED: stopped on request, server is idle")
            else:
                emit("SUPERSEDED: a newer request took over, this one was cancelled")

            return False

        if mode in VIDEO_MODES:
            # NOTE: The seed and steps the video came from, for its latents' settings.
            params = dict(params, seed=str(getattr(result, "seed", seed)),
                          inference=str(inference))

            return _save_video(result, params, mod, emit)

        image = result.images[0]

        if alpha is not None:
            image.putalpha(alpha.resize(image.size, Image.Resampling.LANCZOS))

        saved = _save(image, params, steps, emit, reference)

        return saved
    finally:
        if preview is not None:
            preview.finish(saved)

        # Housekeeping (return torch's retained allocator pool), on every path but only once the
        # result is out: it costs ~0.2 s the client need not wait for.
        if backend is not None:
            try:
                backend.reclaim(p)
            except Exception:
                log(traceback.format_exc())

        _collect(device)
