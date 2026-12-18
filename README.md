# Chronos Office Hub

English | [简体中文](README.zh-CN.md)

A multi-camera spatial memory hub built on [Chronos SDK 0.6.17](https://github.com/AtomGradient/chronos-kit) (`chronos-learn==0.6.17` and `chronos-infer==0.6.17`). It binds camera feeds to named locations (`lobby`, `meeting_room`, `desk_a`), preserves object locations when items move outside an individual camera's view, blocks untrusted external feeds from overwriting verified observations, and answers spatial questions locally across Qwen3.5 and Gemma-4 models (including native Apple Metal `Qwen3.5` / `Gemma-4 VLM` and `OpenVINO VLM`).

## Live Deployment & Web Console Gallery

### 1. Multi-Camera Spatial Brain Canvas & 2D RF Radar
![Multi-Camera Spatial Brain Canvas](assets/screenshots/01-spatial-brain-canvas-live.png)

### 2. Large-Screen TV Observatory & Local Web Q&A Console
| Large-Screen TV Spatial Observatory (`/tv`) | Local Web Console & Untrusted Feed Isolation |
| :---: | :---: |
| ![TV Three-Screen Spatial Observatory](assets/screenshots/02-tv-3screen-observatory.png) | ![Office Hub Web Console](assets/screenshots/03-office-hub-demo-stream-web.png) |

## Requirements

- macOS 14.0+ on Apple Silicon (`M1`–`M4`), Linux (`x86_64` / `arm64`), or Windows 11 (`x86_64`)
- Python 3.10+
- Optional: `ffmpeg` and [`go2rtc`](https://github.com/AlexxIT/go2rtc) for live webcam, `.mp4`, or RTSP/ONVIF security camera streams

## Quickstart (No Camera Required)

### 1. Install Public Packages and Run Unit Tests

```bash
git clone https://github.com/AtomGradient/chronos-office-hub.git
cd chronos-office-hub
python3 -m venv .venv 2>/dev/null || uv venv --clear --seed .venv
source .venv/bin/activate
python3 -m pip install chronos-learn==0.6.17 chronos-infer==0.6.17
python3 -m unittest discover -s tests -v
```

### 2. Run the Built-in Multi-Camera Replay (`--demo-stream`)

Replays sample frames across three camera views (`desk_a`, `lobby`, `meeting_room`), downloads `AtomGradient/Qwen3.5-Chronos-0.8B-4bit` from Hugging Face on first run (no `HF_TOKEN` needed; Mainland China users can set `export CHRONOS_MODEL_MIRROR=modelscope` to pull from [ModelScope](https://modelscope.cn/organization/AtomGradIent)), reloads encrypted state from disk, and verifies cross-view object persistence and location updates:

```bash
python3 office_hub.py --demo-stream
```

## Launch Local HTTP Hub & Web Console

```bash
python3 office_hub.py --serve --seed-demo-cameras --port 8091
```

Open `http://127.0.0.1:8091/` in a browser to inspect camera snapshots, recent spatial observations, and interactive Q&A. Pass `--vlm-model` to analyze incoming camera frames directly with native `Qwen3.5` or `Gemma-4 VLM` on Apple Metal, or `OpenVINO VLM` (`AtomGradient/Qwen3.5-Chronos-2B-VLM-OpenVINO-INT4`) on Linux and Windows `x86_64`.

## Documentation

- [Camera Streaming & Deployment Guide](docs/CAMERA-STREAMING-GUIDE.md) — three-stage setup (0: built-in `--demo-stream`, 1: laptop webcam / local `.mp4` `ffmpeg` one-liners & spare smartphone setup, 2: `go2rtc` + RTSP/ONVIF multi-camera location binding & LAN-only privacy notes), Apple Metal (`Qwen3.5` / `Gemma-4 VLM`) and `OpenVINO VLM` `--vlm-model` usage, encrypted bundle transfer, and HTTP API reference. Point your coding agent at [`docs/CAMERA-STREAMING-GUIDE.md`](docs/CAMERA-STREAMING-GUIDE.md) and [`office_hub.py`](office_hub.py) for full option details.

## License

Apache License 2.0. See [LICENSE](LICENSE).

