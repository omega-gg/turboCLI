# turboCLI observations

What was measured, compared, tried and seen, as recorded: parity and timings against ComfyUI,
costs, test takes, other engines and services, things tried and reverted or read and not adopted.
[implementation.md](../implementation.md) describes the code; this file holds the evidence behind
some of its rules. A time followed by another in parentheses is turbo's, then ComfyUI's.

## The runner package

### Mask engines

Benchmark (RTX A1000 laptop; BiRefNet always infers at 1024², so input size barely matters):
matte inference ~0.45s on cuda (half) / ~19s on cpu; a full `image-to-mask mask-birefnet` call is
~7s (cuda) / ~24s (cpu), dominated by per-process ~4.5s torch import + ~1–2s model load.
`mask-birefnet`/`mask-lucida` share those numbers; `mask-inspyrenet` is slower (~2s cuda
inference). The torch-free engines (`mask` / `mask-apply`) are ~1.7s wall-clock —
almost all python + PIL startup, the pixel work is milliseconds. So a cutout is the ~7s matte call
+ ~1.7s apply; a mask/region restore is two ~1.7s calls. Prefer cuda; cpu is a slow fallback.

`putalpha` and `trim` leave every fully transparent pixel blank white (`_apply._clear`): the PNG
is about 7x lighter.

## The engine system

### Two families

flux3-6b was once moved onto ComfyUI's FLUX.3 and made offloader-only, and had to be rebuilt on
diffusers: hence stock engines never run ComfyUI's models.

### `moss-image`

On the L40S with the offloader, 33.4 s of sampling at 1024² (`doc/moss-image-plan.md`).

### `minimax-h3-image`

On the L40S (224 GiB container), sampling 28.1 s at 1024² (on its 4 MP canvas), 23.3 s at
2048², 86.4 s at 4096² (cold); edits 34.3, 33.6, 119.7 s (`doc/minimax-h3-image-plan.md`).

### `comfy-z-image-turbo`

Against ComfyUI at 1024² (seed 42, euler): 49.7 dB, sampling at parity (54-58 s against
52.5-58 s).

### `comfy-flux2-4b`

Against ComfyUI at 1024² (seed 42): 48.5 dB, sampling 13 s (21 s).

### `comfy-flux2-9b-distilled`

Against ComfyUI at 1024² (seed 42): 48.3 dB, sampling at parity (25.0 s against 25.5 s).

### `comfy-flux3-6b`

BFL recommends a prompt upsampler: short edit prompts barely edit, in ComfyUI too.

### `ideogram-4-6` / `comfy-ideogram-4-6`

On the L40S at 1024², warm, best of 2: `comfy-ideogram-4-6` samples in 5.71 s against ComfyUI's
5.90, an edit in 5.85 against 5.93, and is level from launch to image (15.9 s against 16.0, an edit
15.8 against 15.8). `ideogram-4-6`, bf16 on diffusers' model, takes 9.59 s, an edit 10.13.

48.4 dB from ComfyUI's image, an edit 39.4. ComfyUI starts from `sigma0 * noise` (sigma0 =
0.9999), the pipeline from the noise alone: that 1e-4 alone left the image 35.8 dB apart.

### `comfy-qwen-image-edit-2511`

Against ComfyUI (test/comfy.py `qwen_edit`, the 2511 template, Modal L40S, `--warmup`,
2026-12-08) the four 2511 engines are identical, sampling at par: 51.4 s against 51.9,
-lightning 11.7 against 11.9, -quality 52.5 against 53.6, -quality-lightning 14.8 against 15.4.
Two fixes got there: the reference framed as sd.py frames it (offloader, see its
implementation.md), and ComfyUI's sampler, on diffusers' `QwenImagePipeline` and scheduler
37.8 dB (31.0 before the framing). Both recorded in the L40S reference with `--warmup`.

Measured on the bf16 transformer (now -quality's): without it the side that runs first reads the
transformer cold in its first step (turbo 28.0 s against ComfyUI's 14.8, +89%). Cold, each side
in a fresh container: level, 56.8 s from launch to image against 57.9 in one paired run. Both
stream the same bytes to the GPU at the Volume's rate (the text encoder's 8 GB in about 8 s, then
the transformer's 36 GB over the first step at about 1.4 GB/s), so the first step swings about
1 s either way between runs (turbo 26.0 to 26.9 s, ComfyUI 25.1 to 27.2). Turbo starts faster
(7.6 s to its first log line against ComfyUI's 14.9 s server start), then load() takes about
10 s: 8.7 s of it importing diffusers, peft and scipy (see The backend seam below), the model
setup itself 1.9 s (the transformer mapped 0.3 s, the text encoder built 0.7 s, the LoRA 0.5 s).
So the first weight read starts 17.5 s after launch against ComfyUI's 16.2. The Volume is read
only from the text encoder's first read, and the transformer only in the first step
(read_file_slice, about 25 s); a prefetch from launch lost more in the imports than it saved (see
The backend seam below).

It first gave the input back unedited with blocky artifacts (9.2 dB): the offloader's
`load_clip_sd` read the scaled-fp8 Qwen2.5-VL without its scales (no `convert_old_quants`), so
the prompt was lost.

### `comfy-qwen-image-edit-2511-lightning`

On an RTX A1000 Laptop (4 GB, sm_86: the fp8 dequant emulated, 2026-12-07), a splat LoRA recipe
(10 steps, 1376x576): about 36 s a step, 411 s cold and 399 s warm from launch to image, ComfyUI
v0.46.4 403 s (35.8 s a step); two runs 30.4 dB apart, not bit-exact as on the L40S, and 22.6 dB
from the L40S's fp8 image, the same layout. Against ComfyUI v0.46.4 there (test/comfy.py
`qwen_edit`, 512, one run a side, turbo first): 29.4 dB, 32.5 to 36.1 once the offloader frames
the reference as ComfyUI does: within ComfyUI's own spread there, two of its runs 33.8 dB apart
(with part of the model resident, which LoRA-patched weights are requantized follows the free
VRAM, see the offloader's implementation.md; two turbo runs differ for the same reason), the same
13.6 s a step from the second on; turbo 79.9 s from launch to image against 114.6, its first step
18.7 s against 26.6 (ComfyUI's "Model Initializing") and no 12 s server start.

### `comfy-qwen-image-edit-2511-quality`

On a splat LoRA recipe (two images, 10 Lightning steps, 1376x576, Modal L40S, 2026-12-07),
fp8mixed against bf16: the same layout, lighting and objects, other fine details (22.0 dB: few
steps and two LoRAs let the weights' small differences grow); each run reproducible to the bit; a
fresh process 45.8 s then 39.5 s warm, against 65.2 and 44.1.

### `comfy-qwen-image-2-1-turbo`

The base's shifted "simple" schedule left grain: fine-grain energy 11.7 against ComfyUI's 8.8;
with Turbo's own schedule, now 8.8 and 33.4 dB from ComfyUI's render.

### `comfy-moss-image`

An edit is chaotic: a 1% difference in its first step's inputs (diffusers' VAE in bf16 against
ComfyUI's in fp16) became another picture after 30 steps, ComfyUI's own included, hence the
reference is ComfyUI's encode exactly.

Against ComfyUI on the L40S at 1024² (seed 42): t2i 40.4 dB, sampling 9.17 s (9.28 s); i2i
30.8 dB, 11.17 s (11.13 s).

### `comfy-minimax-h3-image`

Against ComfyUI on the L40S (224 GiB container), images identical at every size, sampling
5.22 s (5.19 s) at 1024², 8.07 s (8.11 s) at 2048², 19.30 s (19.32 s) at 4096²; edits 8.81
(8.76), 12.29 (12.32), 25.94 (26.53).

`reference=match` (2026-12-06): six references of 0.2 to 0.75 MP at 2816x5632, two LoRAs:
sampled in 48 s against 84 (8.0 s a step against 14.0), as faithful by eye. Four seeds of a
medium close-up on them, warm: 54 s an image against 91, the armor, the face and the props alike,
but one take of four framed wider (full length), the subject a touch smaller in two; the
references' face was small (0.75 MP), so a large face reference stays untested.

### `comfy-minimax-h3`

Against ComfyUI on the L40S at 512², 5 s: identical, sampling −1% (t2v) and +0% (i2v)
(`doc/minimax-h3-video-plan.md`).

### `comfy-minimax-h3-quality`

Identical with the experimental H3's base and Ref2VA graphs in ComfyUI.

References on the fl2va transformer instead were tried and dropped:
`comfy-minimax-h3-fl2va-quality` and its `-upscale` (ab86963, reverted), its files without
`transformer_ref`, identical to ComfyUI's Ref2VA graph with its unet swapped for fl2va's (B200,
5 s at 1376x576: 44.4 dB). On a car shot its takes were crisper and no longer showed Ref2VA's
pinned first frame standing out, but glitchier: Ref2VA's take was the better by eye (fine detail
counts rain and noise too). A bf16 hybrid, fl2va with ref2va's `adaln_proj` in blocks 25 to 49
(smhfacct's merge), rendered as fl2va.

Its transformers swapped for the pruned int8 ConvRot files (the rest its own, 2026-12-04, B200, a
car shot, 5 s at 1376x576, `attention=cudnn`): the same take (30.9 dB, by eye only the wet
street's reflections a touch dimmer), but no faster, 2.89 s a step against 2.33 and 2:16 against
2:19 from a cold container: the engine keeps bf16.

### `comfy-minimax-h3-upscale`

`denoise=0` run on a B200 since, 2026-12-04: with `source=` alone, `scale=1` and `latent=save`,
an encode and a decode.

### `esrgan-upscale` / `comfy-esrgan-upscale`

fp16 `channels_last` on a GPU: 54 dB from fp32, 3.3x faster on an A1000.

### `comfy-seedvr2-3b-upscale` / `comfy-seedvr2-7b-upscale`

Against ComfyUI on the L40S: -3% (3B), -5% (7B) (`doc/seedvr2-plan.md`).

### Tried and reverted: Open-H3-Regenerate-2K IC

NVlabs/Sana `sol-engine`, in `040516d`, reverted in `ef9004d`; the plan, the port and the measures
in that commit's `doc/minimax-h3-ic-upscale-plan.md`. NVIDIA's IC LoRA on H3's Ref2VA model, with
HyperFlow 8-step and LMS Sharp, re-renders a take in 3 steps with the take itself as a clean
reference video. Ported as two upscale engines, matched to IC's own code on a tiny model at fp32
rounding. On a 5 s 1376x576 take at 2x on a B200 it was faster than the 2x upscale (160 s against
201 s) and closer to the take (37.9 dB / SSIM 0.965 against 33.9 / 0.940, scaled back to the take's
size). What was not good:
- concentric ring ("fingerprint") patterns on bright, smooth skin, with or without Sharp, and
  over-sharpened skin: by eye the 2x upscale looks better, despite IC's better measures;
- extra files: the full-form Ref2VA model (66 GB bf16, 34 GB int8) and IC's three LoRAs (12 GB);
- takes of 124 frames at most (about 5 s, IC's trained length).

Untested: a 768-row take (IC's training size), its 4-step sampler, and NVIDIA's own CLI on the
same take, which would tell a gap in the port from IC itself.

### Not adopted: the LMS / Sharpness LoRA

Alissonerdx/Minimax-H3-ComfyUI, `minimax_h3_lms_v1.0_r64`, 2026-12-08, read only. A ref2va LoRA
(rank 64, full-width AdaLN) that re-renders a take with the take as a guide over every frame
(MiniMaxH3AddGuide at frame 0), 8 steps under a 4-step turbo LoRA. It is a second pass over a take,
as the upscale engines are, and IC's Sharp already over-sharpened skin, so it was left out.
turboCLI's guides pin frames and audio only, so it would need a whole-take guide.

### Not adopted: fal's Realism People LoRA

fal/MiniMax-H3-Realism-People-LoRA, rank 32, attention only, 131 MB, trained on fl2va for text to
video. It needs no code: `loras=` takes it, and on comfy-minimax-h3-quality's bf16 ref2va all 104
patches apply. A fedora take with `in_fedora.png` as an image reference (2026-12-08, B200,
1376x576, 5 s, 20 steps, seed 1791222669, `attention=cudnn`, the trigger word `r34l1sm` in both
prompts, `h3in/realism.sh`): the same shot and performance, the sampling unchanged (2.33 s a step);
with it, the skin a little less glossy, its creases and stubble a little more defined, but the take
worse by eye: the face drifts from the reference (narrower eyes, more generic features) and the
picture is flatter and dimmer. The voice degrades too, the same words and loudness (−17.8 LUFS
against −18.4) but its harmonics smeared and the noise floor 3 dB higher: H3's video and audio
share the attention it patches. A LoRA trained on other people pulls a referenced face toward them.

### Later: the Fun ControlNet Union 2.0

alibaba-pai's, in Comfy-Org/MiniMax-H3's `model_patches/`, 2026-12-08, read only. A control video
(depth, pose, canny, a 3D blockout's render) sets the camera and the motion, the prompt and
references the look. ComfyUI 0.46.4 has it (`comfy/ldm/minimax/controlnet.py`,
`MiniMaxH3FunControlNetApply` and its patch in nodes_minimax_h3.py:427-631, the loader in
nodes_model_patch.py:306-336): 10 control blocks added to the video tokens after base blocks 0, 5
... 45. Both 2.0 files (bf16 8.4 GB, int8 4.5 GB) are `adaln_basis`, the pruned form, which the
engines' pruned transformers match (`init_stream` refuses a full-width base). The vendored model.py
honors `patches_replace`, so the offloader would vendor controlnet.py and mirror the patch;
turboCLI a `control=<video>` input (dropped 2026-12-09: the takes below trade the picture for the
camera).

### Previz takes: `video=` against the control net

Higgsfield's Blender workflow on Seedance 2.5 is the same idea without a control net (2026-12-09,
@adilinthewild's blog): a greybox viewport render, 1920x1080 at 24 fps, 30 s, given as a
reference video, "SOLE authority for camera and timing", over a video-to-video pass, with stills
for the characters and the place, and a prompt that names each proxy (a red box the hero, its red
face the way he faces) and every beat to the half second. Its use case 1 on
comfy-minimax-h3-quality with the previz as `video=` (2026-12-09, `h3in/blocking.sh`, B200, 10 s
at 1344x768, the previz cut to 512x288: a reference is never enlarged, and at its 1344x768 canvas
a 15 s previz doubled the sequence; 12.55 s a step, 6 min, about $0.80; the prompt in the six
sections of the ref guide, `[reference generation]`, the box mapped to the Hero, the camera path
in the guide's vocabulary): the shot's outline kept, a frontal approach, an arc behind him, a rear
view down the gates with the six ninjas (one on a lintel) and the first attack, one take, the
looks of the three stills held; the camera not frame-aligned, the arc a second early, the high
rear angle and its push in lost. `h3in/blocking_score.py` (camera motion by tracked corners and
RANSAC, take against previz) gives pan r −0.09, zoom −0.04, roll +0.16 against Seedance 2.5's
+0.93, +0.55, +0.32 over the same 10 s: a `video=` reference guides the shot, it does not pin the
camera; that takes the control net, at 5 to 15 s. Its control from a previz without its Blender
scene is a depth video: Depth Anything V2 frame by frame flickers (each frame its own range,
whole-frame brightness swings of 19 to 21 levels where the camera holds), a range smoothed over
a second halves that; Video Depth Anything Small (Apache-2.0, `h3in/blocking_depth.sh`, 39 s on
an L40S) cuts the frame-to-frame change three to five times, normalized once over the video.
A scene's own Z or Mist pass needs none of it. That depth through the 2.0 bf16 patch in stock
ComfyUI (2026-12-09, `h3in/blocking_control.sh`: test/comfy.py's quality Ref2VA graph, the three
stills, MiniMaxH3FunControlNetApply at 1 from 0 to 1, the prompt without `<Video 1>`; B200,
12.06 s a step, 511 s with the patch's first download, about $1.15): pan r +0.93, zoom +0.39,
roll +0.27, Seedance's adherence; the approach, the arc on its second and the rear view down the
corridor where the previz puts them, the looks held. A depth video has no void: the tunnel
stands from the first frame where the previz is empty. The case for the port above. But by eye
the rest worse than the `video=` take: about ten ninjas for six, the picture flatter, the sound
muffled (its noise floor −54 dB against −62, a half of the 200 Hz to 4 kHz energy gone; the
control adds to the video tokens alone, `control_apply_audio = false`, but the audio shares their
attention). At strength 0.8 from 0 to 0.7, the H3 + 3D blockout tutorial's: the sound's
spectrum back, the floor at −58 dB, the camera looser (pan r +0.60, zoom and roll lost), the
ninjas as many; 307 s, about $0.75; by eye much the better take, the settings to start from.
alibaba-pai's card runs it on the base `transformer/` (t2va / fl2va, no references; ComfyUI's
template on ref2va) at 40 steps and scale 1.0. The node fits the control video to the output by
a center crop (nodes_minimax_h3.py:445, `common_upscale` with "center"), never a stretch: on a
2.39 canvas a 16:9 depth gives its middle band. 15 s at 1376x576 so (`prompt_control_15s.txt`,
13.88 s a step, 394 s, about $0.87): pan r +0.35, tilt −0.26, zoom +0.49, roll +0.41 against the
previz cut to that band; the `video=` take beside it (377 s, about $0.84) pan +0.16, zoom −0.16,
the blocking lost as at 10 s. By eye both far below Seedance 2.5's first 15 s: in the fight the
bodies merge and smear from frame to frame, with no weight, where Seedance's keep their shape; 576
rows against its 1080, and a previz framed for 16:9 cropped top and bottom. Of the two, the
`video=` take looked the better overall. Likely why, untested: the depth holds the bodies to the
previz's rigid boxes, where `video=` leaves the model its own motion. Set aside there: the camera
for the picture. The card's own terms (no references, 40 steps) are no way out: without
references nothing holds the characters' looks. A slow scene suits `video=` far better: use case
2's diner (six men at a round table, a 2560x1080 previz, its colored figures one per man), shot
one alone (the previz cuts at 14.0 s, sent at 512x216), the diner and the five men on screen as
pictures (the boss off-screen, his picture left out so nothing pulls him in), the four lines as
`<d>[English] ...</d>` with (S1) to (S4); B200, 14 s at 1376x576, 15.48 s a step, 422 s, about
$0.94, `latent=save` (`blocking.sh` taking the folder and the pictures since). Each man in his
previz seat, the teal back wiping the foreground left to right as in the previz, the waitress's
pour, the frame ending on blue and green, every face held: pan r +0.59 against the tunnel's
−0.09.

### The tunnel and the diner on fal

The tunnel's 15 s on fal for scale (`h3in/blocking_fal.py`, 16:9, the previz's first 15 s at
1920x1080 as Video 1, the Seedance-style prompt): HappyWan at 720p (about $1.50 at its half-price
launch rate, output and reference seconds billed) pan r +0.91, zoom +0.63, roll +0.55, above
Seedance's +0.88, +0.55, +0.33 on the same previz, its beats where Seedance's are; Magi 2 at
1080p ($1.50, output only, 25 fps) +0.49, +0.44, +0.07, the beats kept, its opening near black.

The diner on HappyWan for the same comparison (its own prompt, our take's beats
in its Image/Video wording; the same 6 pictures, the previz's first 14 s at 1280x540; 21:9, 720p,
14 s): 1470x630, 337 frames, about 12 min from upload to result, $1.40 at the launch rate.
By eye the closest to the previz of the three: the teal back fills the foreground at 3 s and has
wiped to frame right by 5.5 s as in the previz, as in Seedance's, where H3's crosses about 2.5 s
late, at 8 s; the waitress's pour at 10.5 s and the end on blue and green in all three. The pan
score says otherwise (H3 +0.59, Seedance +0.01, HappyWan -0.30): here the big foreground back
carries the corners, so the fitted motion is the wipe's as much as the camera's; on this shot the
score is not a ranking, the sheet is (Desktop/image/h3-blocking/diner).

### Prompt adherence on the diner

Prompt adherence of the three on the diner (frames every second and the
transcripts, faster-whisper on Modal's CPU since Hugging Face is blocked here): H3 the closest to
its prompt: every line verbatim, one at a time, each beat in its place (Yellow jabbing the
tabletop, Purple's glass, steam off the cups, Green in from frame right with his toast, the
waitress topping up his cup, the boss off-screen, the end on Blue centred and Green right, the old
man's newspaper, the film look), its misses the boss's line at 8 s over the pour instead of after
it at 10.5 s and the wipe late against the previz. HappyWan the blocking's timing but not the
acting or the look: Yellow sits back smiling instead of jabbing, Green there from the start, the
lines run together from 7 s with no quiet beat, a bright clean image without the 500T grain.
Seedance (its own, longer 30 s prompt) the wipe, the red shoulder sliding out and the lines, the
boss too over the waitress, the first two lines rushed into 6.7 s. HappyWan's price is fal's
launch half: its list rate is $0.10 a second at 720p on output and reference seconds alike, $2.80
for this take (3.0x our $0.94).

### HappyWan's judder

HappyWan's take judders: its motion steps every 4 frames (in its busiest second 3.6, 1.4, 1.6,
1.4 px a frame, repeating: the 4th change about 2.5 times the others, a 6 Hz beat), the
timestamps an even 24 fps and no frame repeated; likely its latents' 4 frames each, the jump at
each hand-over. H3's motion is even (frame-to-frame unevenness 0.03 of the motion, HappyWan's
0.55).

### The diner's 2x and Topaz

The diner take's 2x without its previz (its latents with the saved
settings rewritten, the `video=` input dropped, a prompt without `<Video 1>`; no turboCLI change):
14 s at 2752x1152, 146 s a step, 1,284 s, about $2.85, 131 of 183 GB. Topaz's Iris 3 run on it
by the user (a 2x to 5504x2304, HEVC at 106 Mb/s): faces crisper (eyes, teeth, a name tag
readable), the film grain the prompt asked for cleaned away, contrast and saturation up a touch.

### The workflow explainer

A script renders the whole workflow on the diner as a 139 s explainer (the
frames composed in Python, piped to the Sky runtime's ffmpeg, the take's sound under its plays, the
take's and the 2x's turboCLI command lines on their own slides as we ran them, ComfyUI credited for
the H3 workflow and the offloader, in omega.gg/turbopixel's colors: its #161624 ground, white on
its #008cdc highlight, its wheat (#f5deb3) accent; one line a slide), with the post's Seedance 2.5
render and HappyWan's beside the H3 take, each priced, then each full frame with the previz inset.
No blocking score card (the pan score undersold a take that held its blocking), no URL on screen
(credits name the post, its author and the blog), the final 2x titled. Seedance's: no file of it in
the blog, it is cropped from the post's YouTube video (OiULPvTJ-0E at 8:27, a 1204x504 panel over
its previz, frame for frame with our previz from 507.125 s) into
a 14 s clip with yt-dlp (pip, ffmpeg from the Sky runtime), its sound
under the comparison (each track brought to one loudness: the YouTube mix is about 7 dB louder than
the take). Seedance's price beside ours, at BytePlus's list rates as third-party pages quote them
(the ModelArk table does not come through a fetch): with a video input $6.40 (720p) and $7.00
(1080p) per million tokens, width x height x 24 / 1,024 tokens a second, the output and reference
seconds billed, so a 15 s take with a 15 s reference is about $4.15 at 720p (4.4x our $0.94) and
$10.20 at 1080p (2.7x our $3.79 with the 2x); resellers quote $0.35 to $0.81 a second at 1080p,
Higgsfield 105 credits for 15 s at 720p.

### H3 2x in windows

An upscale in windows to
save on the superlinear cost (2026-12-09, the first 10 s): H3's video latent is a 2-latent head
for 5 frames, then 5 latents per 17 frames (ComfyUI nodes_minimax_h3.py:50-63), so a window is
whole blocks behind the take's own head (the take's latents cut there), two
of 158 frames (6 s to H3) overlapping 68 frames, each 2x on its own B200 (40.5 s a step, 434 and
458 s), joined in frames, or in 2x latents (the windows' 2x latents,
then one decode at `scale=1,denoise=0`, 118 s). Aligned to the frame, no jump in the frame-to-frame
change, but not invisible: at denoise 0.45 each refine redraws its own shot (every 2x, the baseline
too, about 5.5 levels from the take at 1/16 size: a head a few pixels over, a background figure
there or not), so the windows disagree in the overlap. The frame crossfade doubles the head and
dips sharpness 35%; the latent one smears it, a 5% dip, the face soft for half a second. Both
windows about 11% less sharp than the baseline on either side (the shift a fixed 12, not the
cause; unexplained).

And no saving at 10 to 15 s: 13.2 s upscaled for 10 s plus a load per run, about $2.24 against
about $2.85 for 14 s, more a second. Invisible joins would take windows inside one sampling run,
their predictions averaged in the overlaps each step (the audio split with the video): an engine
change. sfumato-ai's tela (a C++/CUDA H3 engine, BUSL-1.1, read 2026-12-09) has them
("MultiDiffusion", its plain average measured with a seam jump) but no 2x refine, no B200
(RTX 30 to 50, RTX PRO 6000, DGX Spark only) and no bf16: dense int8 is its best, 4-bit 24.7 dB
from that. Estimated from specs, the diner take on Modal's RTX PRO 6000 in dense int8 about $0.80
against $0.94 here, the gain its 21 GB load against 98 (unconfirmed: our int8 on the B200 started
no faster, 2:16 against 2:19), on the L40S about $1.15; its speed past that is sparse attention
and skipped steps, a quality trade. Not pursued: at bf16 the B200 is the floor, and the savings
are in the workflow (upscale only the takes kept, batch takes to load once).

### tela, read again

tela read again 2026-12-10: still no bf16 H3 DiT (its INT8 the oracle its quants are measured
against, attention fp8 by default), still RTX 30 to 50, RTX PRO 6000 (sm_120) and DGX Spark only,
BUSL-1.1 (free under $1M of revenue; a hosted inference offer needs a license). New: native
SeedVR2 (3B, 7B; INT8, the 7B in bf16 too) and RelayVSR upscalers, 1-step restorers rather than
H3's redraw at 2x. At dense int8 its base take should be near ours (our int8 transformers 30.9 dB
from bf16, the same take by eye), for about 15% less; its larger speedups (NVFP4 24.7 dB from its
INT8, Spark sparse attention, reference token pruning, 4-bit or small text encoders) trade
quality. Not the 2x ($2.85 of the diner's $3.79): it has no H3 redraw at 2x, and SeedVR2
upscales below ours (tested before, by the user). On an RTX PRO 6000 ($3.39/h) the base take
would run about 12 min against 7 on the B200; the 2x, compute bound at 4x the tokens, about
3 to 4x slower than the B200's bf16 for half its price an hour: no saving there either.

### Seedance 2.5 on fal

Seedance 2.5 on fal (2026-12-10, the diner like for like): $0.0128 per
1,000 tokens at 720p with a reference video, about twice BytePlus's list rate: $7.78 for 14 s at
1470x630 with the 14 s previz, 8.3x our base take.

### The diner's 2x by its log

The diner's 2x by its log (2026-12-10): 19.5 of its 21.4 min the 8 steps' sampling (91%), the
load, encode and decode about 2 min (about $0.25): several 2x in one container save that much
each after the first; a slower Modal GPU saves nothing (the B200 the cheapest compute an hour,
the 2x needing 131 GB besides). Parallel containers (a batch spread over N B200s) cut the wait,
not the price; one take over several GPUs (sequence parallel) neither, and is engine work.

### Owned cards

Owned cards (an RTX 4090, 24 GB; a rebuilt RTX 4080 Super, 32 GB), read in the code 2026-12-10.
The int8 ConvRot layers multiply in int8 on any CUDA card from sm_80: comfy-kitchen's
`int8_linear` quantizes each activation row on the fly (rotated for ConvRot), then runs a
CUTLASS int8 GEMM with the dequant fused (cuBLAS int32 as the fallback). On GeForce Ada that is
about 4x bf16's fp32-accumulate rate; attention stays bf16. NVFP4 has no compute there, so the
text encoder dequantizes (`get_disabled_quant_formats`). H3's blocks run on every token at once:
no token chunking in `MLP` (fc1 out to 2x14336, swiglu fused into fc2) nor in the qkv
projection (comfy/ldm/minimax/model.py). A 14 s 2x is 102 latent frames of 36x86 at patch 2x2,
about 316k video tokens plus the references'. In bf16 a hidden-wide tensor is then 3.6 GB, so by
calculation the feed-forward peaks around 31 to 35 GB (the residual, the block's input, fc1's
19 GB, its activation, the output) and attention around 26 GB. About 104 KB a token: unchunked,
roughly 8 s of 2x fits 24 GB and 11 to 12 s fits 32 GB, a 14 to 15 s 2x neither. The feed-forward
in token chunks (exact, it is per token) drops to about 14 GB; attention keeps K and V whole
(9.6 GB), about 18 to 22 GB with the block's input freed: 32 GB comfortable, 24 GB tight. A base
take is a quarter of the tokens (79k) and fits either card. The blocks' attention and
feed-forward weights alone are 19.3B (int8 about 19 GB, bf16 about 39 GB). The B200's 131 GB is
what the offloader kept resident with room to spare, not the 2x's need.

### Untested

Untested: the int8 2x (comfy-minimax-h3-upscale) against the bf16 2x of the same latents at
full size (only its 512 to 1024 identity with ComfyUI was run, 2026-11-23); the 2x's measured
peak, to check the calculation; the NVFP4 text encoder against bf16 (a smaller cold load, a risk
to prompt adherence). Estimated from specs, with the feed-forward chunked: an int8 15 s 2x about
1.5 to 2.5 h on a 4090 (4 to 6 a card a night), 2.5 to 4 h on a 4080 Super (2 to 4).

## The backend seam

`importlib.metadata`'s `packages_distributions`, run by diffusers and transformers each as they
import, takes ~1.7 s on Windows. With an empty map in its place, their 246 `is_*_available`
answers and package versions stay the same.

`_LazyModels` imports 5 of the 79 transformer modules for comfy-qwen-image-edit-2511. It saves
about 0.3 s today (cProfile: 0.17 s and 0.14 s, the 3.1 s once charged to the transformer models
being peft; cold on the L40S, load() 10.4 s against 10.0).

The next largest imports on that path (Modal cProfile): peft 2.6 s, 0.9 s of it transformers,
scipy.stats 1.4 s.

Background prefetch (Modal L40S, cold, 2026-12-07): reading a comfy engine's files in a thread
from launch made the run slower, 70.4 s launch to image against 61.6 s without it. The reads came
back faster (the first step 15.9 s against 29.6, encode 6.8 s against 10.7), but launch to the
first log line went from 7.1 s to 31.0 s, about the time the 44 GB take at 1.4 GB/s.

Startup (Modal L40S, warm, comfy-ideogram-4-6 at 1024², 2026-12-30), launch to image, the image
the same every time (the first two rows on one machine, the last two on another):

| | launch to image |
|---|---|
| before | 17.4-17.7 s |
| no package scan, `transformers.models` empty, scipy.stats on use | 15.5-16.2 s |
| and the weights straight to VRAM | 11.9-12.3 s |
| and torch's Triton kernels off | 11.5-12.2 s |

Launch to `model ready` is about 6 s of it, 1.5 s to the first log line. Encoding takes 1.14 s
instead of 1.65 without the Triton kernels (three pairs). Cold, the first run of a container went
from 27.4 s to 20.4 s, on two hosts. The process exits 1.3 to 1.8 s after `Saved:`.

Against ComfyUI, one machine, two runs a side after a warmup, first log line to image:
comfy-ideogram-4-6 10.3 and 10.9 s against 17.1 and 17.3 s, comfy-flux2-4b 6.2 and 6.9 s against
11.2 and 11.3 s.

Tried and dropped, the comfy engines without diffusers, each running ComfyUI's template as a loop
of its own (comfy-flux2 and comfy-qwen-image-edit-2511, turboCLI ab4cbcc and f13185a): it saves the
import, 2 to 3 s a launch and nothing on a running server, for a loop per engine to keep in step
with ComfyUI at each re-sync. On the L40S at 1024², one container, before and after in turn, launch
to image: comfy-flux2-4b 9.35 and 7.74 s against 5.98 and 6.05,
comfy-qwen-image-edit-2511-lightning 14.97 and 13.58 s against 11.59 and 11.74, the sampling
unchanged. FLUX.2's image was then ComfyUI's to the pixel, Qwen's the same as before.

Tried and dropped, on comfy-ideogram-4-6: the text encoder built first and its weights pinned in
a thread while diffusers imports (`model ready` 9.0 s instead of 6.0-6.6, 16.6 s in all against
16.6-17.2); torch's `get_source`, which reads the source of every op registered, 0.6 s under
cProfile and nothing outside it. What is left of the imports is mostly torch (1.7 s on a CPU
container) and `torch._dynamo` (1.1 s and more), which comfy-kitchen imports, so ComfyUI too.

## One generation

`reclaim(pipe)` runs after the save and `Saved:`, so the client does not wait on its ~0.2 s. The
edit used to collect garbage before sampling, which delayed its result ~0.8 s on an L4 (the
emptied cache also made the first step reallocate).

Step previews (`runner/preview.py`) cost about 13 ms each, one a second at most. Warm, on an L40S,
comfy-qwen-image-2-1-turbo at 1024x1024, 8 runs of each alternated, two previews a run: 2.016 s to
`Saved:` (median, 2.004 to 2.089) against 1.990 (1.978 to 2.068) with `preview=none`, 1.3% more.
The first preview then came at the first step; it now waits a second, which leaves one or two in
such a run and none in an image under a second. On an RTX A1000 4 GB, whose throttling moves a run
by seconds, at 1376x576: 31.3, 32.3 and 32.9 s, against 27.8, 32.5 and 32.8 s. The final image is
identical to the pixel with and without, at 1024x576, on flux2-4b, comfy-flux2-4b, comfy-flux3-6b,
comfy-krea2-turbo and comfy-qwen-image-2-1-turbo. comfy-qwen-image-edit-2511-lightning can't tell:
on the A1000 its image changes from one run to the next without previews too. The composition
shows from the first or second step. ComfyUI's full decoder instead would add about 3 s an image.
z-image, ideogram, moss and minimax-h3-image were only checked on random latents, against
ComfyUI's own previewer: the same picture.

Align takes 0.1 to 0.4 s on the CPU. Color takes about 0.1 s at 16 MP. Its 16-level limit on the
bench: "make it night" 20 at least, a drift 11.7 at most. Its `MIN_SAME` (0.7) rank correlation:
a drift or a night 0.94 to 0.97, a new shot of barnett's dark attic 0.15 to 0.41, which
otherwise fitted on its many pixels near their reference.

The experimental H3's `--from-video` (msvc/experimental/h3): about $0.55 for 5 s measured. Its
soundtrack decoded came back 8 ms late and ~10 dB off, hence the video's own soundtrack written
in place.

`attention=cudnn` on a B200 at 1376x576: 2.3 s a step against 4.6, 45.2 dB from the experiment's
B200 take against 37.3.

## Tests

### Generating images on Modal

- **Image engines**: `--gpu` is about $2.46/h ($1.95 the GPU, $0.51 the memory at
  $0.008/GiB/h, the billed rates). A 1024² FLUX.3 image in a fresh container is about
  $0.03-0.05: the edit check (turbo's image and ComfyUI's, one container) billed $0.046, 66 s of
  GPU for 2 x 3.5 s of sampling. The upload and scheduling before the container runs are not
  billed.
- **MiniMax-H3-Image** (`comfy-minimax-h3-image`): a 16 MP edit in a fresh container billed
  $0.074 on `--gpu` (2026-11-26: 105 s of GPU, the memory at its 64 GiB, 82.6 s launch to image,
  `SAME`). `--big` (224 GiB, about $3.74/h) only samples 16% faster (25.9 s against 30.3 s),
  about $0.10 the edit (estimated). `--b200` is about $7.08/h, an image estimated
  $0.17-0.23, never timed. Billed 2026-12-05 at 2816x5632, two LoRAs, a fresh container each: one
  reference $0.067 (30 s of sampling), three or four $0.077-0.096 (47-56 s), five or six
  $0.11-0.14 (75-93 s), ten $0.18 (158 s). The rest, about 65 s, is the container start, the
  load, the encode, the decode and the exit. With `reference=match` a reference under 4 MP is no
  longer enlarged: six small ones sampled in 48 s against 84, about $0.025 less. Timed 2026-12-06
  with no reference (text to image, same size and LoRAs, 64 s in the container, about $0.045):
  the boot 2 s (8 on a worker without the image), the server 3, the model ready 10.5, the prompt
  encoded 18.7, the first step 10.4 and each next one 2.5, the decode and save 6. Most of it is
  the weights coming off the Volume (the load, the 32B text encoder, the first step), not the
  15 s of sampling: a memory snapshot, which restores as many bytes, would save little. Those
  50 s or so cost the same on any card, so the L40S stays the best value (Modal's list of
  2026-12-06, the 64 GiB added): at six references, a faster card must sample at least 1.5 to
  1.8 times as fast on an A100 80 GB ($3.20/h), 3.8 on an RTX PRO 6000 ($3.90/h), 4 or more on
  an H100 ($4.80/h) to cost no more.
- **RunPod instead** (its prices of 2026-12-03, not tried): serverless bills a worker per second
  from start to stop, nothing idle, the L40S $1.89/h (about 23% under `--gpu`) but the B200
  $12.19/h (1.7 times `--b200`). Its pods (start, render, stop) are $1.09/h for an L40S with
  94 GB of RAM ($0.79 on Community Cloud, third-party hosts) and $8.99/h for a B200 ($5.98),
  their stopped disk billed $0.20/GB a month and their GPU not promised on a restart.
  Marginal for images (about 23% on serverless) and dearer for video: the containers stay on
  Modal. Keeping one warm between hop-in images bills its idle too (about $0.41 for 10 minutes
  against a $0.045 cold start).

In one container with a server, each further 16 MP H3 edit costs about 30 s with one reference
(about $0.02 on `--gpu`), 91 s with six, 54 with `reference=match`. These prices are measured
time times list price.

### A distant server (2027-01-01)

`modal.sh serve --gpu` (an L40S), called from a PC with the scripts of `bash/turbo`. 53 s in the
container for the whole session, about $0.04 (time x list price).

| Request | Launch to `Saved:` | Of it |
|---|---|---|
| comfy-z-image-turbo, 1024, 8 steps, the first | 18.7 s | the load and the encode 9.7 s, 2 previews |
| comfy-flux2-4b edit, 1024, 4 steps, the first | 11.9 s | the input sent and the load 5.5 s, 1 preview |
| the same edit again | 5.6 s | nothing sent or loaded, the same image; the server's first line at 1.8 s |

- **A preview** holds its line about 0.2 s: 32 to 74 KB, one a second at most.
- **A fetch straight into the output file** left it empty meanwhile, up to a second here: a program
  reading it for a preview got nothing. It goes beside it first, then is copied in: empty for the
  moment of that copy only.
- **On the same PC**, a request by the port takes 801 ms from launch to end against 916 before
  (14 runs each, alternated, a server that answers at once): the lines are read in the shell, with
  no `mktemp`, `tee`, `grep` and `rm`.

### The unit benchmarks (2027-01-01)

Counted by valgrind on Modal, 4 CPU cores, the same code each time.

- **Threads move the counts**: up to 88% between two runs with torch's own threads, which count
  while they wait. With one, two machines agree within 0.73%, one with AVX-512 and one without.
- **GitHub's machine counts more on the smallest functions**: `check.Main` +10.9%, `ParseLoras`
  +6.5% (458 instructions), the heavy ones within 0.2%. `benchmark.tsv` holds GitHub's values.
- **Loading torch takes valgrind two minutes**, so each process loads only the modules it measures:
  the whole pass went from 23 minutes to 5, 10 on GitHub.

### Bugs left as they are (2027-01-01)

Found while writing the unit tests, not worth a change. One that shows on each run has its test in
`test/unit`, marked as an expected failure.

- **A file name with brackets** (`test_bash.py`, `test_brackets`): the scripts take
  `a[1].png` for a pattern, so with an `a1.png` beside it they use that one, and say nothing.
  Without one the name is kept. Their loops over the images and the LoRAs leave the names to the
  shell; `set -f` around them would do.
- **A refusal that gets lost**: the server answers a wrong token (401) or a wrong path (404) before
  it reads the body of the request, then closes. The system may then cut the connection, and the
  client sees `connection reset` in place of `wrong token, see TURBOCLI_TOKEN`. The request fails
  either way. It comes and goes, so it has no test. Reading the body first would do.
