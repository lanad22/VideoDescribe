# VideoDescribe

A pipeline for generating audio descriptions (AD) for YouTube videos using
Vision Language Models (VLMs). Given a YouTube video ID, it segments the video into
scenes, transcribes the audio, generates scene-level descriptions with a VLM,
and fits those descriptions into the silence gaps in the source audio.

---

## Requirements

### System

- Python 3.10+
- [ffmpeg](https://ffmpeg.org/) (provides both `ffmpeg` and `ffprobe`, both required)
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`
- A CUDA GPU is required for the local Qwen2.5-VL-72B model (4-bit NF4
  quantization and FlashAttention-2 both require CUDA). The GPT-4o and Gemini
  API paths run on CPU.

### Environment

```bash
conda env create -f environment.yml
conda activate video_describe
```

`environment.yml` defaults to the CUDA build of PyTorch. To run on CPU (GPT-4o
and Gemini only — the Qwen path will not work), follow the commented
instructions inside the file.

For the local Qwen path, install FlashAttention-2 separately after the
environment is created. It needs CUDA and cannot be listed in the yml because
of the build flag:

```bash
pip install flash-attn --no-build-isolation
```

### API keys

Create a `.env` file in the repository root:

```
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=...        # only needed for --model gemini
```

`.env` is gitignored. Never commit it.

---

## Quick start

```bash
python run_pipeline.py --video_id dQw4w9WgXcQ
```

This runs every stage in order and writes results under `videos/dQw4w9WgXcQ/`.
The pipeline is resumable: each stage checks whether its output already exists
and skips itself if so, so re-running after a failure picks up where it left off.

Use `--model` to select the VLM used for description generation and
optimization. Defaults to `gpt`:

```bash
python run_pipeline.py --video_id dQw4w9WgXcQ --model qwen
```

| Value | Model | Requires |
|---|---|---|
| `gpt` | GPT-4o | `OPENAI_API_KEY` |
| `qwen` | Qwen2.5-VL-72B-Instruct | CUDA GPU, `flash-attn` |
| `gemini` | Gemini 2.5 Flash | `GEMINI_API_KEY` |

Outputs are written per model (`scene_info_qwen.json`,
`audio_clips_optimized_qwen.json`, and so on), so runs with different models
coexist in the same video folder.

---

## Pipeline stages

`run_pipeline.py` chains seven scripts. Each can also be run on its own.

### 1. Download

```bash
python youtube_downloader.py <video_id>
```

Writes `videos/<video_id>/<video_id>.mp4` and `videos/<video_id>/<video_id>.json`
(video metadata: title, description, category).

*TODO: document this script's own options and any auth it needs.*

### 2. Scene detection

```bash
python keyframe_scene_detector.py videos/<video_id> [options]
```

Extracts frames with ffmpeg, embeds them with CLIP ViT-B/32, and marks a scene
boundary wherever the cosine similarity between consecutive frames drops below a
threshold. Segments shorter than 5s are merged into whichever neighbour is more
similar. Writes `<video_id>_scenes/scene_info.json` plus one `.mp4` per scene.

| Option | Default | Description |
|---|---|---|
| `--sample_rate` | `15` | Extract every nth frame (~2 fps on a 30 fps source) |
| `--keyframe_threshold` | `0.95` | Cosine similarity below which a frame is a candidate keyframe |
| `--scene_boundary_threshold` | `0.85` | Cosine similarity below which a frame starts a new scene |
| `--device` | `cuda` | `cuda` or `cpu` |
| `--merge_scenes` | off | Merge scenes toward `--target_duration` |
| `--target_duration` | `10.0` | Target seconds per merged scene |

### 3. Transcription

```bash
python transcribe_scenes.py videos/<video_id> [--device cpu]
```

Adds a `transcript` field to each scene in `scene_info.json`. Timestamps come
from Whisper large-v3 via `whisper-timestamped`.

*TODO: document this script's own options.*

### 4. Description generation

```bash
python video_caption.py videos/<video_id> --model gpt
```

Sends each scene to a VLM and requests structured JSON events of two types:
`Text on Screen` (verbatim on-screen text) and `Visual` (scene description).
Writes `<video_id>_scenes/scene_info_<model>.json` with an `audio_clips` field
per scene.

`--model` is required. Options:

| Value | Model | Notes |
|---|---|---|
| `gpt` | GPT-4o (API) | Frames sampled and sent as base64 images |
| `qwen` | Qwen2.5-VL-72B-Instruct | Local, 4-bit NF4, FlashAttention-2. Video passed natively |
| `gemini` | Gemini 2.5 Flash (API) | Video file uploaded directly |

### 5. Inline optimization

```bash
python description_optimize_inline.py videos/<video_id> --output audio_clips_optimized_gpt.json
```

Estimates each description's spoken duration with gTTS + ffprobe, finds the
silence gaps in the scene (regions occupied by neither transcript nor on-screen
text), and asks the model to condense descriptions to fit. Retries up to 5 times
with the measured overshoot fed back in. Descriptions that still don't fit are
flagged `fits_in_gap: false`.

| Option | Default | Description |
|---|---|---|
| `--output` | *required* | Output filename (written into `<video_id>_scenes/`) |
| `--optimizer_model` | `gpt` | `gpt`, `qwen`, or `gemini` |
| `--min_gap` | `2.0` | Minimum gap in seconds to consider for placement |

### 6. Extended description filtering

```bash
python description_optimize_extended.py videos/<video_id> [--model gpt]
```

For descriptions that couldn't fit inline, asks the model whether an extended
(pause-the-video) description is warranted, given the scene transcript and
everything described so far. Descriptions judged unnecessary are dropped; the
rest are condensed. **Edits `audio_clips_optimized_<model>.json` in place.**

Pass `--no-analyze-necessity` to skip the filtering step.

### 7. Final assembly

```bash
python prepare_final_data.py <video_id> --model gpt
```

Writes `videos/<video_id>/final_data*.json`, formatted to match the YouDescribe
codebase. This pipeline stops here: converting the descriptions to audio and
synchronizing them with the video is handled by YouDescribe, not by this
repository.

- https://github.com/youdescribe-sfsu/YouDescribeX-app
- https://github.com/youdescribe-sfsu/YouDescribeX-api

---

## Output layout

```
videos/<video_id>/
├── <video_id>.mp4                    # source video
├── <video_id>.json                   # video metadata
├── keyframes/
│   ├── keyframe_000000.jpg
│   └── keyframe_info.json
├── scene_boundaries/                 # boundary frames, for inspection
├── <video_id>_scenes/
│   ├── scene_001.mp4 ...             # one clip per scene
│   ├── scene_info.json               # scenes + transcripts
│   ├── scene_info_gpt.json           # + generated descriptions
│   └── audio_clips_optimized_gpt.json
└── final_data*.json                  # handoff to YouDescribe
```