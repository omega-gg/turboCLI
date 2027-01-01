# turboCLI manual

turboCLI generates images and videos on your own machine, from the command line or behind a
small local server. It turns a prompt into a picture or a clip with its sound, edits a picture
from reference images, and cuts a subject out of its background. Once an engine is installed it
needs no internet at all: nothing is tracked, and nothing is uploaded unless you use a server
[on another machine](#on-another-machine).

You drive it with a handful of shell scripts in `bash/turbo/`. This manual goes through them task
by task, with a command or two for each; the full list of every script's arguments is in
[bash/turbo/README.md](bash/turbo/README.md). To understand how it works inside, read
[dummy.md](dummy.md).

## First run

turboCLI installs into the folder the `SKY_PATH_BIN` variable names, so set it first, in every
shell you run the scripts from. On Windows, run them from Git Bash
([Git for Windows](https://git-for-windows.github.io)).

```sh
export SKY_PATH_BIN="$PWD/bin"
```

Then build python, and turboCLI for your renderer:

```sh
cd bash/python
sh build.sh default

cd ../turbo
sh build.sh cuda
```

The renderer is what turboCLI is built for, so pick the one that matches your machine:

| Renderer | When to pick it |
| --- | --- |
| `cpu` | No dedicated graphics card. Works everywhere, and is the slowest. |
| `cuda` | An NVIDIA graphics card. |
| `mps` | An Apple Silicon Mac (M1 and later). |

`sh check.sh` says whether turboCLI is installed and up to date. Building again reinstalls turboCLI
from scratch and keeps the models you downloaded; `build.sh clean` removes it, and the next build
puts the models back. `build.sh cuda latest` takes the newest releases of everything rather than
the tested versions, which is quicker to new features and no longer reproducible.

## Choosing and installing an engine

An engine is one model, ready to run: FLUX.2 Klein, Z-Image-Turbo, Qwen-Image and the others, each
in a few variants. [engine.md](engine.md) lists them all by task, with what each one downloads, how
many steps it takes and what it needs. Install one with its id and your renderer:

```sh
sh install.sh z-image-turbo cuda
```

The arguments after the renderer are optional, in this order:

- **dtype**: `default` copies the weights as they were published. `bfloat16` suits CUDA and
  `float16` Apple MPS, and both take half the memory of `float32`. The weights are converted on a
  fresh install only, so remove an engine before installing it again in another dtype.
- **inference, offload, slicing**: recorded with the install as the engine's settings, which a
  host such as turbopixel reads back with `check-model SETTINGS:<engine>`. The scripts that
  generate take their own, see below.
- **ComfyUI folder**: for a `comfy-` engine, the folder of a ComfyUI install whose model files you
  want to reuse, so nothing is downloaded twice. A file it does not have yet is downloaded into
  ComfyUI's own `models` folder. Pass `none` to skip it and still give a token.
- **token**: a Hugging Face token, for a gated engine (marked so in [engine.md](engine.md)). Accept
  the model's license on huggingface.co first, with the account the token belongs to. An `HF_TOKEN`
  environment variable works too. The token is used for that download and never recorded.

```sh
sh install.sh comfy-z-image-turbo cuda default -1 offloader none C:/dev/ComfyUI_portable
sh install.sh comfy-flux2-9b-distilled cuda default -1 offloader none none hf_xxxxxxxx
```

To see what is installed, and to take an engine out:

```sh
sh check-model.sh                         # the installed engines
sh check-model.sh z-image-turbo           # whether this one is installed
sh check-model.sh SETTINGS:z-image-turbo  # what it was installed with
sh check-model.sh INFO:z-image-turbo      # what it is about, and its url
sh remove.sh z-image-turbo
```

`remove.sh` deletes the files that no other installed engine uses, so two variants of a model
can share theirs. It never deletes the files of a real ComfyUI install.

## Generating an image

```sh
sh text-to-image.sh z-image-turbo cuda knight.png "a knight in a misty forest" 1024 768
```

After the engine, the renderer and the output file come, in order: the prompt (`none` for an
empty one), the width and the height (512 by default), the seed, the number of steps, the
offload, the slicing, the LoRAs and a server, see [bash/turbo/README.md](bash/turbo/README.md).
A seed of `-1` picks a new one each time; the same seed, prompt and settings give the same image
again. Steps at `-1` are the engine's own count, the one [engine.md](engine.md) gives.

What turboCLI prints tells you where it is:

| Line | What it means |
| --- | --- |
| `loading <engine> model (<renderer> / <offload>)...` | The model is loading. |
| `model ready` | It is loaded. |
| `generating "<prompt>" (N steps)...` | The image is being made. |
| `40%\|step 2/5 (00:06, 3.10s/it)` | Progress, step by step. |
| `40%\|step 2/5 (00:06, 3.10s/it, preview)` | The same, and the output file holds a small preview of the image. |
| `Latent: <path>` | A video's latent file, written before it with `latent=save`. |
| `Saved: <path>` | The image is written. This is the line that means it worked. |
| `ERROR: ...` | What went wrong. No image is written. |

**Previews.** While an image is being made, the output file holds a small, blurry preview of it,
replaced about every second at most, then by the image itself at `Saved:`. The first comes after a
second, so a faster image has none. Its composition shows after a step or two, early enough to
stop a bad one. A run that is stopped or fails leaves the file as it was before. `preview=none` in
the options turns them off:

```sh
sh text-to-image.sh z-image-turbo cuda knight.png "a knight in a misty forest" 1024 768 \
                    -1 -1 offloader none none preview=none
```

An application reading the file should not keep it open: the next one has to be written.

**Image to image.** An edit takes up to four reference images, separated by a comma, before the
output file, and the prompt after it:

```sh
sh image-to-image.sh flux2-4b cuda photo.png night.png "make it night" 1024 1024
```

The output has the width and the height you give, rounded down to the 16 pixel grid the models
render on (1080 gives 1072); SeedVR2 and minimax-h3-image keep it as given. References keep their
shape and are sized by the engine: Qwen-Image Edit and FLUX.2 take them to about one megapixel,
Qwen-Image 2.1 to the output's area (an image of the output's size goes as it is, so the edit does
not shift), FLUX.3 and Ideogram 4.6 keep them at their own size up to 4096x4096, and
MiniMax-H3-Image takes them to 4 MP; with `reference=match` a smaller one keeps its size.

**Ideogram 4.6.** It takes sizes from 256 to 8192 pixels a side, up to 4096x4096 in all and a
6:1 ratio, references included. When the output has the first reference's size, the pixels the
edit left alone come back from that reference. A plain prompt works. The model was trained on JSON
captions, which place each element and its text and can be given as the prompt:

```sh
sh text-to-image.sh comfy-ideogram-4-6 cuda poster.png "$(cat caption.json)" 1024 1536
```

**Putting an edit back in place.** An edit of part of a picture has to come back where it was,
and Qwen-Image 2.1 zooms and shifts its result a little, differently for each seed. `align`,
after the LoRAs, measures that against the first input image, the picture being edited, and
undoes it:

```sh
sh image-to-image.sh comfy-qwen-image-2-1-turbo cuda frame.png night.png "make it night" \
                     1024 768 -1 -1 offloader none none align
```

A line `align: ...` says what it did: aligned, or left as is when the result was already in place,
was redrawn rather than moved, or was zoomed by more than 3%, which a prompt asks for ("zoom out")
rather than an engine drifts. `align=5` moves that limit to 5%.

**Keeping the colors.** An edit meant to keep the picture can still move its colors: cleaning up a
deep blue frame, MiniMax-H3-Image lifts the shadows and warms it, Qwen-Image 2.1 greys it.
`color` matches the result's colors to the first input image, one curve per channel, so the new
detail stays. The curve is measured on what the edit left alone, so a shirt the prompt made red
stays red. A change of more than 16 levels on average was asked for ("make it night") and is
left as is; `color=24` moves that limit to 24. A result showing another picture, a new shot
rather than an edit, is left as is too (`skipped, another picture`). It runs after `align` when
both are given (`align,color`), and its line `color: ...` gives the mean move of each channel
and what it did.

**LoRAs.** A LoRA adds a style or a subject to an engine that supports it. Give its file and a
strength after an `@`, several separated by a comma; a missing strength is 1.

```sh
sh text-to-image.sh comfy-krea2-turbo cuda out.png "a portrait" 1024 1024 -1 -1 offloader none \
                    style.safetensors@0.8
```

## Generating a video

```sh
sh text-to-video.sh comfy-minimax-h3 cuda knight.mp4 "a knight walks into the mist" 5 1344 768
sh reference-to-video.sh comfy-minimax-h3 cuda frame.png knight.mp4 "the camera pushes in" \
   5 1344 768
```

A video takes the arguments of an image, with its duration in seconds right after the prompt, 5
by default. The engine snaps it to its own frame grid: MiniMax H3 films at 24 fps, in 17k+5
frames, so 5 seconds is 124 frames. The video comes out as an mp4 (H.264) with its soundtrack
(AAC): MiniMax H3 makes the sound with the picture, from what the prompt says of it. Its width
and height are multiples of 32.

MiniMax H3 is large, and fastest on a card that holds it whole: `comfy-minimax-h3`'s files take
40 GB, `comfy-minimax-h3-quality`'s 98 GB, `minimax-h3`'s 143 GB. A smaller card works, the weights
streaming to it every step, but much slower: `comfy-minimax-h3-quality` takes 13.7 s a step on a
48 GB L40S, 4.6 on a 180 GB B200 (2.2 with `attention=cudnn`, below), at 1376x576. Its
transformers stay bf16: the int8 ones gave the same take on a B200 (only the reflections a touch
dimmer), but 2.9 s a step against 2.3, the faster load only evening it out.

`reference-to-video` takes input references, separated by commas, each tagged by its role:

| Reference | What it does |
| --- | --- |
| `first=frame.png`, `last=end.png` | The frames the video starts and ends on, one of each at most. An untagged image is a frame too, the first then the last. |
| `image=hero.png` | A picture reference: `<Picture 1>`, `<Picture 2>`... in the prompt, in order. |
| `video=take.mp4` | A reference video at 24 fps: `<Video 1>`... in the prompt, a source to edit ("The target video is an edited version of `<Video 1>`"), continue or follow; the comfy-minimax-h3 engines only, as ComfyUI's MiniMaxH3ReferenceToVideo takes it (its frames cut to the video's length on the 17k+5 grid; its own soundtrack, when it has one, goes with it whole as an `<Audio>` before it). |
| `audio=voice.wav` | A voice or sound reference: `<Audio 1>`... ("he says, in the voice of `<Audio 1>`"). |
| `guide=line.wav@3.5` | An exact recording placed in the soundtrack at 3.5 seconds, the video made to match it (lip sync). |
| `latent=take.video.latent` | A take's latents, saved with `latent=save`, alone: an upscale engine renders that take again at twice its size, or its own with `scale=1` (below). |
| `source=composite.mp4` | With `latent=`: a video at the take's size and length encoded in place of its video latent, the take's settings and soundtrack kept: work done on the take in post upscaled in one pass, at the cost of a round trip (below). Alone: a take without its latents, its own soundtrack kept, the request giving the prompt, size and length. |

With a picture or audio reference the engine switches to MiniMax H3's reference model; the frames
and the guide go with either:

```sh
sh reference-to-video.sh comfy-minimax-h3-quality cuda first=fedora.png,audio=voice.wav take.mp4 \
                     "then he says, in the voice of <Audio 1>: ..." 5 1376 576
```

The three engines are one model: `minimax-h3` is MiniMax's release (50 steps, 5 to 15 seconds),
`comfy-minimax-h3` the files of ComfyUI's template (20 steps, much lighter), and
`comfy-minimax-h3-quality` ComfyUI's highest precision files, its text encoder in bf16, the beta
scheduler with references and the video at crf 12 (finer than 18). More steps do not buy quality
there: a 5 s take at 20, 30 and 50 steps kept its shot, motion and sharpness, only small details
moving, for 1.5 and 2.5 times the sampling time (B200, 2.35 s a step at 1376x576). A frame of other
proportions than the video's is stretched to it (the first) or cropped (the last), as ComfyUI's
node does, and center-cropped with references: crop it to the video's proportions first to keep it
whole. `minimax-h3` takes references alone, as diffusers runs them: no frame and no guide beside
them, and never an audio reference on its own.

The video scripts take these options for the `comfy-minimax-h3` engines, comma separated:

| Option | What it does |
| --- | --- |
| `attention=cudnn` | cuDNN attention ahead of flash: about twice as fast on a B200 (2.3 s a step against 4.6 at 1376x576), the same quality but not the same bits. |
| `ref_image_size=max` | The reference pictures at up to a 2048 short edge in place of the output's area (`match`, the default), as ComfyUI's MiniMaxH3ReferenceToVideo offers for its best likeness: more of each face seen, slower, the pictures' tokens in every step (about a third more a step at 1376x576 with five 2048x1152 pictures). Changing it gives another take on the same seed. A take's upscale keeps it, the same as `match` for pictures smaller than the 2x. |
| `scheduler=beta` | The beta scheduler in place of the engine's: more steps where the noise is high and where it is low, fewer between. `comfy-minimax-h3-quality` already uses it with references; `scheduler=simple` gives it the templates' instead. |
| `denoise=0.25` | The upscale engines only: the refine's strength in place of 0.45, any number from 0 to 1. Lower keeps more of the take's fine detail, its rain and grain, and redraws less of it at the new size; 0 skips the refine, the take as the upscaler enlarged it (soft, cheap). H3's schedule starts 0.45 at about 90% noise and 0.25 at about 80% (72% with references), so the change shows from 0.25 down: on a rain shot 0.3 and 0.4 redrew the rain as 0.45 did. Above 0.45 little changes until a new video replaces the take (1: from pure noise). |
| `scale=1` | The upscale engines only: the take rendered again at its own size, the upscaler skipped, rather than at twice it. With a prompt, which replaces the take's on any upscale request, and a denoise, the same take reworked: its camera, scene and motion kept, its fine detail redrawn (steam, rain, lights; a new motion needs a new take). |
| `latent=save` | Also writes the latents the video was decoded from next to it, `<output>.video.latent` and `.audio.latent` (about 20 MB for 5 s at 1376x576), in ComfyUI's SaveLatent format, with the video's settings (engine, prompt, references, size, seed, steps, options) in their metadata, for a later pass on a take you like without sampling it again: the upscale engines (below), or ComfyUI's LoadLatent. |

**Upscaling a take.** Render small to choose, then render the take you like again at twice its
size, without sampling it from scratch: save its latents with `latent=save`, then give them
alone to the take's upscale engine (`comfy-minimax-h3-upscale`, or
`comfy-minimax-h3-quality-upscale` for a `-quality` take). Its prompt, inputs, duration, seed
and options are the take's, saved with the latents; options given again win:

```sh
sh reference-to-video.sh comfy-minimax-h3-quality cuda first=fedora.png,audio=voice.wav take.mp4 \
                     "..." 5 1376 576 1791222669 -1 offloader none none latent=save
sh reference-to-video.sh comfy-minimax-h3-quality-upscale cuda latent=take.video.latent take-2x.mp4
```

The video latent is enlarged by the community MiniMax H3 latent upscaler, then H3 redraws it at
the new size in 8 steps, keeping the take (denoise 0.45: the fine detail is new, the shot the
same); the soundtrack is the take's, untouched. The take's input files must still be where it
found them.

`source=` upscales a video made from the take instead, a composite of the take and its edits,
in one pass: the video goes through the video VAE in place of the take's video latent (store it
lossless, RGB at CRF 0: the encode sees what is written), then the same refine. A prompt given
describes it, the take's with the edits added. It costs the round trip: where the video keeps
the take, its decode and encode lose the near black (on a dusk take about 20% less fine detail
than from the latent, 2.3 levels darker). Edits that are takes of their own (H3's video editing,
`latent=save`) do better blended as latents: a take's latent file is its settings and its
tensors, so their video latents blended through a mask and saved with the take's settings make a
take this engine upscales, the take exact outside the mask. `source=` is for what has no latent
(work done in post, a video from elsewhere).

Alone, `source=` upscales a take that lost its latents, or was rendered without them: its
frames and soundtrack encoded as a take's latents, the request giving the rest, the prompt, the
output's size (twice the video's) and length, and the take's references when it had some (the
same engine then, its picture workflow). The same round trip for the picture (a dusk take came
out 6.1 levels from itself against 5.2 from its latents, 3.7 darker against 1.5); the video's own
soundtrack is written as it is (encoded, it came back 8 ms late and ~10 dB off). At its own
size (`scale=1`, the video's size given) with `denoise=0` and `latent=save` it only encodes and
decodes, no sampling: a video as a take's latents, e.g. an edit retimed in post, encoded silent
to blend in latent space with the take's (the blend keeps the take's sound).

```sh
reference-to-video comfy-minimax-h3-quality-upscale cuda source=take.mp4 take-2x.mp4 \
                   "<prompt>" 5 2752 1152
```

The 2x costs more than the take: on a B200, a 5 s take at 1376x576 is about $0.19 and its
2x about $0.40; at 10 s, $0.40-0.52 and $1.22-1.49 as billed, 3.3-4.3 and 10-12.5 min of B200
(twice the frames, four times the attention); at 14 s, about $0.94 (with a reference video) and
$2.85, 7 and 21 min, 131 GB of the B200's 183 for the 2x.
Upscale only the takes you keep. These are with `attention=cudnn`, which a take passes on to its
2x with its other options: without it, the 2x's steps take 2.75 times as long. The B200 is the
cheapest card per video on Modal: a B300's 2x took 226 s against 201, at 14% more a second.

## Masks and mattes

A mask is an 8-bit grayscale image: white where something is kept, black where it is not. Two
kinds of engine make one, with `image-to-mask.sh`:

| Engine | Input images | What it gives |
| --- | --- | --- |
| `mask` | `edited.png,original.png` | Where the edit changed the original. `mode=region` fills grown boxes instead, best to take something out. |
| `mask-birefnet` | `photo.png`, or `photo.png,plate.png` | The subject's matte, as BiRefNet sees it. |
| `mask-lucida` | the same | A BiRefNet fine-tuned for glass, camouflage, text and print. |
| `mask-inspyrenet` | the same | The subject's matte, as InSPyReNet sees it. |

A plate is the same scene without the subject: given one, a matte keeps the shadow the subject
casts. Options go after the output, as `key=value` separated by commas: `cutoff=N` (0 to 255, how
much a pixel has to differ to count, higher keeps less), `glow=N` (the `mask` engine reaches N
pixels further, which covers the outline a removal leaves and the lines under 3 pixels wide it
drops as specks, a cat's whiskers; about 30 took them) and `fade=<left>:<top>:<right>:<bottom>`
(softens the borders of a mask made from a crop of a bigger picture).

`image-apply-mask.sh` then uses the mask:

| Mode | Input images | What it makes |
| --- | --- | --- |
| `putalpha` | `photo.png,mask.png` | A cutout: the mask becomes the image's transparency. |
| `composite` | `edited.png,mask.png,original.png` | The edit where the mask is white, the original elsewhere. |
| `trim` | `cutout.png` | The image cropped to what shows, `pad=N` pixels of margin around it. |

Cutting a subject out of a photo, then trimming it to its size:

```sh
sh image-to-mask.sh mask-birefnet cuda photo.png matte.png
sh image-apply-mask.sh putalpha photo.png,matte.png cutout.png
sh image-apply-mask.sh trim cutout.png trimmed.png pad=32
```

Keeping only what an edit added, over the untouched original:

```sh
sh image-to-mask.sh mask cpu edited.png,original.png mask.png
sh image-apply-mask.sh composite edited.png,mask.png,original.png result.png
```

The `mask` engine and `image-apply-mask.sh` need no download and run on the CPU; install them once
with `sh install.sh mask cpu` and `sh install.sh mask-apply cpu`. The matte engines download their
model. [test/old/README.md](test/old/README.md) has longer recipes, with the images to try them on.

## Upscaling an image

An upscaler is an image-to-image engine that makes its first input as big as the width and the
height you give:

```sh
sh image-to-image.sh esrgan-upscale cuda photo.png big.png none 2048 1536
sh image-to-image.sh comfy-seedvr2-3b-upscale cuda photo.png big.png none 2048 1536
```

`esrgan-upscale` sharpens what is there and is done in seconds; `comfy-esrgan-upscale` is the same
on ComfyUI's file. `comfy-seedvr2-3b-upscale` and `comfy-seedvr2-7b-upscale` run SeedVR2, a
diffusion model that redraws the picture sharp at the output size in a single step, from ComfyUI's
files and on the offloader; the 7B gives more detail and needs more memory. They take no prompt
(`none`). Give a size of the input's shape, the input is stretched to it otherwise. The other
arguments and the `align` and `color` options are those of any image to image run. A transparent
input keeps its alpha. `check-model.sh MODES:image-to-image` marks the upscalers `upscaler`.

## Adjusting an existing image

`image-adjust.sh` gives an image made earlier the fixes of `align` and `color`, against the image
it was made from:

```sh
sh image-adjust.sh clean.png frame.png fixed.png color
sh image-adjust.sh edit.png frame.png fixed.png align,color
```

The image to fix, its reference and the output come first, then the fixes: `align`, `color`, or
both, each with its limit if you give one (`align,color=24`), and a server last if you use one.
It needs no download and no graphics card, and takes about a tenth of a second for the colors of
a 16 MP image. `align` leaves an image of another shape than
its reference as it is: it measures a drift, not a reframing.

`transfer` grades an image toward another picture, which need not show the same thing: a shot
toward the one it must cut with. Each L*a*b* channel takes the reference's mean and spread, so its
balance, saturation and contrast come along, not its content. `transfer=0.5` goes half the way:

```sh
sh image-adjust.sh shot.png other-shot.png graded.png transfer=0.5
```

## Running a server

Each script run starts python and loads the model, which can take longer than making the image. A
server keeps the model loaded between images, so only the first one pays for it:

```sh
sh server.sh start
sh text-to-image.sh z-image-turbo cuda cat.png "a cat" 1024 768 -1 -1 offloader none none "" 8080
```

Give any generating script the server's port, or `host:port`, as its last argument and it runs
there. The server listens on port 8080 unless you give another; `sh server.sh start 9000 scan`
takes the first free port from 9000 on.

- The model loads with the first request and loads again when the engine, the renderer, the
  offload or the slicing change.
- The latest request wins: a new one stops the one in progress. Images are never made in
  parallel.
- A model left idle for 600 seconds is released, which gives its memory back.
- `sh server.sh cancel` stops the image in progress, `clear` also releases the model, and `stop`
  shuts the server down. Each takes the port too when it is not 8080.

An application can talk to the server over HTTP, as turbopixel does; its requests are in
[implementation.md](implementation.md).

### On another machine

The server can run on another PC or on a rented graphics card, and your scripts call it from here.
Start it there with `share` and a secret of your choice:

```sh
export TURBOCLI_TOKEN=<secret>
sh server.sh start 8080 share
```

Here, set the same secret and give the server's URL instead of its port:

```sh
export TURBOCLI_TOKEN=<secret>
sh text-to-image.sh z-image-turbo cuda cat.png "a cat" 1024 768 -1 -1 offloader none none "" \
   https://example.com
```

Your pictures and LoRAs are sent there, each once, and the previews, the image or the video come
back to the output file you named. Only curl is needed on this side, and the engines are installed
on the other. `sh server.sh cancel <url>`, `clear` and `stop` work too.

- The server speaks plain HTTP. On the Internet put HTTPS in front of it, which most hosts of
  rented cards do for you, or use an SSH tunnel: without it anyone on the way can read the secret.
  On your own network, `http://<address>:8080` is enough.
- Previews are for images. A video shows its steps, then comes back whole.
- Ctrl-C here leaves the task running there: `cancel` stops it.
- A picture you send needs its extension in its name.
- What you send stays until the server stops. A video take rendered again (`latent=`) needs the
  references it was made from, so the server that made it.

## Memory and speed

The offload decides where the model's weights sit while an image is made:

| Offload | What it does | When to pick it |
| --- | --- | --- |
| `offloader` | turbo-offloader moves the weights between memory and the graphics card as they are needed, the way ComfyUI does. | The default. A model larger than your card fits, and some engines run only this way (see [engine.md](engine.md)). |
| `none` | The whole model on the graphics card. | A card with memory to spare. |
| `model_cpu` | diffusers moves each part of the model to the card in turn. | A card a little short of memory, with an engine that runs without the offloader. |
| `sequential_cpu` | diffusers moves the model a layer at a time. | Very little graphics memory: the least memory, and the slowest. |

`slice` instead of `none` for the slicing computes in smaller pieces, the attention and the
decoding of the image both, for less memory at some cost in speed. Time and memory grow fast with
the size of the image: at about one megapixel an image takes seconds to a few minutes, at four
megapixels many times longer. To get a large image, generate around one megapixel and enlarge it
afterwards.

On a card that holds the whole model, the weights go straight to it, without a pinned copy in RAM
on the way. `OFFLOADER_DISABLE_PINNED_MEMORY=1` (or `--disable-pinned-memory` to `runner.server`
or `runner.cli`) rules that copy out altogether, as ComfyUI's flag of that name does, for an H200
or a B200 running MiniMax H3. The same images and videos with half the RAM, and a faster
first load: on a B200, `comfy-minimax-h3-quality` peaks at 100 GiB instead of 190 and takes 94
seconds instead of 138 for its first video. Leave it off on a smaller card, where the weights
stream to it every step.

## When something goes wrong

- **`ERROR: unknown engine`, or a model that is not there.** The engine is not installed:
  `sh check-model.sh` lists what is, `sh install.sh` adds it.
- **A gated engine will not download.** It needs a token, from an account that accepted the
  model's license on huggingface.co, see the token in
  [Choosing and installing an engine](#choosing-and-installing-an-engine).
- **A download fails with a certificate error.** A VPN or a proxy that inspects secure traffic gets
  in the way: turn it off for the download.
- **Out of memory.** Keep the `offloader`, add `slice`, make a smaller image, or pick a lighter
  engine in [engine.md](engine.md).
- **`ERROR: offloader offload unavailable`.** turboCLI was built without its offloader: build it
  again with `build.sh`.
- **Something stopped working after an update.** `sh check.sh` says whether turboCLI is current;
  `build.sh` brings it back, and keeps your models.

## Where files live

Everything goes under `$SKY_PATH_BIN/gg.omega/`: python in `python/`, turboCLI in `turbo/`. Inside
`turbo/`, `model/` holds the downloaded models and `engine/` one record per installed engine. A
`comfy-` engine installed with a ComfyUI folder keeps its files in that ComfyUI's `models` folder
instead, where ComfyUI uses them too. Images are written where you tell each script to write them.

## Testing an update

`test/unit.sh test` checks the code in about two minutes, without a GPU or a model.

`test/run.sh` checks that an update leaves every installed engine's image byte-identical and its
speed intact: `test/run.sh --record` before the update, `test/run.sh` after, for all engines or the
ones you name. It can compare the comfy engines with ComfyUI too. The video engines are a suite of
their own, `test/run.sh --video`, for a card that holds MiniMax H3.
[test/README.md](test/README.md) has the details, and how to run it on cloud GPUs (Modal), every
engine at once.

## Using it from Python

turboCLI can run inside a python application rather than through the scripts:
`runner.core.generate(params, emit)` takes the same settings as the scripts and calls `emit` with
each line they print. [implementation.md](implementation.md) describes it.
