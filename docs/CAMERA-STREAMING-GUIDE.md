# Camera Streaming & Deployment Guide

English | [简体中文](CAMERA-STREAMING-GUIDE.zh-CN.md) · [Back to README](../README.md)

This guide covers three progressive ways to feed video or spatial observations into Chronos Office Hub, followed by model options, encrypted bundle transfer, and the local HTTP API.

---

## Stage 0: Built-in Multi-Camera Replay (No Hardware, ~10 Seconds)

Run the built-in scenario right after cloning without any camera or RTSP server:

```bash
python3 office_hub.py --demo-stream
```

What `--demo-stream` executes:

1. Registers three logical cameras (`cam_desk_a` -> `desk_a`, `cam_lobby` -> `lobby`, `cam_meeting_room` -> `meeting_room`) and renders deterministic PNG snapshots into the frame buffer.
2. Records `Red Pelican Case 19` on `Desk A` (`cam_desk_a`) and `Visitor Badge 4082` at `Lobby Reception` (`cam_lobby`).
3. Simulates a subsequent `cam_lobby` camera-view frame showing an empty reception counter — verifying **cross-view object persistence** (an empty lobby view does not erase `Red Pelican Case 19` on `Desk A`).
4. Simulates `cam_meeting_room` observing `Visitor Badge 4082` on the `Meeting Room 302` table — verifying **cross-camera location updates**.
5. Sends an untrusted guest webhook (`trust_level="untrusted"`) claiming the case moved to `Parking Lot Exit 4` — verifying **untrusted input isolation**.
6. Closes the hub, reopens encrypted state from disk, and verifies three spatial and unrelated queries (`rc=0`).

Emit machine-readable JSON output or switch models (`Qwen3.5` or `Gemma 4`):

```bash
python3 office_hub.py --demo-stream --json
python3 office_hub.py --demo-stream --model AtomGradient/Gemma-4-Chronos-E2B-4bit
```

Pre-fetch models (automatically hard-linking matching `.safetensors` shards from `~/.cache` via `os.link` to save bandwidth; in Mainland China, set `export CHRONOS_MODEL_MIRROR=modelscope` to pull from [ModelScope](https://modelscope.cn/organization/AtomGradIent), or set `CHRONOS_MODEL_BASE_URL` for a custom endpoint):

```bash
python3 scripts/fetch_models.py \
  --model AtomGradient/Qwen3.5-Chronos-0.8B-4bit \
  --cache-dir "$PWD/.models"
```

---

## Stage 1: Zero-Purchase Hardware (Laptop Webcam, Local `.mp4`, or Spare Phone)

Start the local hub first (in Chronos `0.6.17`, pass `--vlm-model` to run direct image-to-memory analysis on incoming JPEG/PNG frames using `Qwen3.5 VLM` or `Gemma-4 VLM` on macOS Apple Metal, or `OpenVINO VLM` on Linux and Windows `x86_64`):

```bash
# macOS Apple Silicon (Qwen3.5 VLM or Gemma-4 VLM on Apple Metal)
python3 office_hub.py --serve --port 8091 \
  --model AtomGradient/Qwen3.5-Chronos-0.8B-4bit \
  --vlm-model AtomGradient/Gemma-4-Chronos-E2B-VLM-4bit

# Linux / Windows x86_64 (OpenVINO VLM + OpenVINO INT4 language model)
python3 office_hub.py --serve --port 8091 \
  --model AtomGradient/Qwen3.5-Chronos-0.8B-OpenVINO-INT4 \
  --vlm-model AtomGradient/Qwen3.5-Chronos-2B-VLM-OpenVINO-INT4

# Language + spatial memory hub on any platform (no VLM loaded)
python3 office_hub.py --serve --port 8091
```

Open `http://127.0.0.1:8091/` in a browser to inspect camera snapshots, spatial memory Q&A, and untrusted input isolation:

![Office Hub Web Console](../assets/screenshots/03-office-hub-demo-stream-web.png)

### Option 1A: Stream a Local `.mp4` Video File (`ffmpeg` One-Liner)

Sample 1 frame every 2 seconds (`fps=0.5`) directly from a local `.mp4` file into a named camera location:

```bash
python3 office_hub.py --serve --port 8091 \
  --camera cam_lobby=./sample_office_walkthrough.mp4 \
  --camera-location cam_lobby=lobby \
  --sample-fps 0.5
```

Or push single JPEG frames from any external `ffmpeg` command over HTTP:

```bash
ffmpeg -hide_banner -loglevel error -i ./sample_office_walkthrough.mp4 -frames:v 1 -f image2 -vcodec mjpeg - \
  | curl -fsS -X POST "http://127.0.0.1:8091/api/v1/frames/cam_lobby?location=lobby" \
      -H "Content-Type: image/jpeg" --data-binary @-
```

### Option 1B: Built-in Laptop / USB Webcam (`ffmpeg` One-Liner)

```bash
# macOS (AVFoundation camera index 0 at 1 frame every 2 seconds)
ffmpeg -hide_banner -loglevel error -f avfoundation -framerate 30 -video_size 640x480 -i "0:none" \
  -frames:v 1 -f image2 -vcodec mjpeg - \
  | curl -fsS -X POST "http://127.0.0.1:8091/api/v1/frames/cam_desk_a?location=desk_a" \
      -H "Content-Type: image/jpeg" --data-binary @-

# Linux (Video4Linux2 /dev/video0)
ffmpeg -hide_banner -loglevel error -f v4l2 -video_size 640x480 -i /dev/video0 \
  -frames:v 1 -f image2 -vcodec mjpeg - \
  | curl -fsS -X POST "http://127.0.0.1:8091/api/v1/frames/cam_desk_a?location=desk_a" \
      -H "Content-Type: image/jpeg" --data-binary @-
```

### Option 1C: Spare iPhone or Android Smartphone over Local Wi-Fi

1. Install any standard local RTSP or MJPEG camera app on the spare phone (for example *IP Webcam* on Android or *RTSP Camera* / *Larix Broadcaster* on iOS) connected to the same Wi-Fi LAN.
2. Bind the phone's RTSP URL to a room location when starting the hub:

```bash
python3 office_hub.py --serve --port 8091 \
  --camera phone_lobby="rtsp://<PHONE_LAN_IP>:8554/live" \
  --camera-location phone_lobby=lobby \
  --camera-label phone_lobby="Lobby Phone Cam" \
  --sample-fps 0.5
```

---

## Stage 2: Multi-Camera Office / Home Security Setup (`go2rtc` + RTSP/ONVIF)

For multi-room security cameras, run [`go2rtc`](https://github.com/AlexxIT/go2rtc) on the same host as a lightweight local RTSP restreaming gateway so each camera opens only a single LAN connection.

### 1. Configure `go2rtc` (`configs/go2rtc.example.yaml`)

Copy [`configs/go2rtc.example.yaml`](../configs/go2rtc.example.yaml) to `go2rtc.yaml` and fill in your local camera credentials. Common RTSP URL patterns:

| Camera Brand | Recommended Substream RTSP Template |
|---|---|
| **Hikvision** | `rtsp://<USER>:<PASS>@<CAMERA_IP>:554/Streaming/Channels/102` |
| **Dahua** | `rtsp://<USER>:<PASS>@<CAMERA_IP>:554/cam/realmonitor?channel=1&subtype=1` |
| **TP-Link Tapo** | `rtsp://<USER>:<PASS>@<CAMERA_IP>:554/stream2` *(enable Camera Account in Tapo app)* |
| **Xiaomi / Aqara** | Bridge via `go2rtc` HomeKit/RTSP source or local RTSP gateway firmware |
| **Qihoo 360 / Generic ONVIF** | `rtsp://<USER>:<PASS>@<CAMERA_IP>:554/live/ch00_1` |

Start `go2rtc`:

```bash
go2rtc -config ./go2rtc.yaml
```

### 2. Bind Camera Streams to Named Locations (`configs/cameras.example.json`)

Copy [`configs/cameras.example.json`](../configs/cameras.example.json) to `cameras.json` to map each local `rtsp://127.0.0.1:8554/<stream>` feed to its room identifier (`lobby`, `meeting_room`, `desk_a`), then launch the hub:

```bash
python3 office_hub.py --serve --port 8091 \
  --cameras-config ./cameras.json \
  --state-dir "$PWD/office_state"
```

### 3. Frame Sampling & Resource Guidelines

- **Use camera substreams (`640x360` or `640x480`)**: Substreams cut decode CPU usage while preserving room-level object visibility.
- **Sampling rate (`0.2–0.5 fps`)**: Static rooms rarely need 30 fps inference. Sampling every 2–5 seconds keeps GPU/CPU headroom available for interactive Q&A.
- **Memory-only collector nodes (`--learn-only`)**: Low-power Linux gateways can run `--learn-only` (`< 20 MB` RAM, no language model loaded) to ingest detector events and export encrypted `.chronos-bundle` snapshots to a Mac or GPU workstation:

```bash
# On lightweight collector node:
python3 office_hub.py --learn-only --state-dir ./edge_state \
  --observe "Package delivered to Lobby Shelf 2." --location lobby --topic lobby_delivery \
  --export-bundle ./relay.chronos-bundle --passphrase "office-transfer-key"

# On Mac / Linux inference workstation:
python3 office_hub.py --import-bundle ./relay.chronos-bundle \
  --state-dir ./workstation_state --passphrase "office-transfer-key"
python3 office_hub.py --state-dir ./workstation_state --ask "Where was the package delivered?"
```

### 4. LAN-Only Privacy Architecture

- **Raw video stays on your LAN**: `go2rtc` and `office_hub.py` bind to `127.0.0.1` by default. Camera pixels are decoded in local memory and are never uploaded to external servers.
- **Encrypted local storage**: Persistent spatial state under `--state-dir` is authenticated and encrypted on disk. Direct directory copying across machines without `export-bundle` / `import-bundle` fails closed.

---

## HTTP API Reference

| Method & Path | Description |
|---|---|
| `GET /health` | Liveness, active backend, device name, camera count, and active memory count |
| `GET /api/v1/status` | Full JSON snapshot of configured cameras, memory counts, and recent observations |
| `GET /snapshot/<camera_id>` | Latest buffered PNG/JPEG snapshot with `X-Camera-Location` and `X-Frame-Sequence` headers |
| `POST /api/v1/frames/<camera_id>` | Upload raw `image/jpeg` or `image/png` (`<= 2 MiB`); optional `?location=...&caption=...` |
| `POST /api/v1/observe` | Record structured JSON observation `{"camera_id", "location", "topic", "text", "scope", "trust_level"}` |
| `POST /api/v1/ask` | Query spatial memory `{"question": "Where is Red Pelican Case 19?", "max_memories": 4}` |

---

## Repository Layout

```text
chronos-office-hub/
├── office_hub.py                  # Main CLI (--demo-stream, --serve, --observe, --ask, bundle export/import)
├── office_hub_core/
│   ├── demo_assets.py             # Built-in multi-camera scenario, PNG renderer, and CameraFrameStore
│   ├── engine.py                  # Thread-safe SpatialMemoryHub over chronos-learn & chronos-infer 0.6.17
│   ├── model_cache.py             # Anonymous HF / ModelScope model downloader with SHA-256 check & os.link cache reuse
│   ├── server.py                  # Local HTTP server & REST endpoints
│   └── stream_worker.py           # Optional ffmpeg RTSP/video MJPEG frame sampler
├── configs/
│   ├── cameras.example.json       # Multi-camera room location binding template
│   └── go2rtc.example.yaml        # Mainstream RTSP camera templates (Hikvision, Dahua, Tapo, ONVIF)
├── scripts/fetch_models.py        # Standalone model pre-fetch utility
├── web/index.html                 # Local browser console
└── tests/test_office_hub.py       # Unit, persistence, HTTP security, and repository hygiene tests
```
