# 三阶视频推流与部署指南

[English](CAMERA-STREAMING-GUIDE.md) | 简体中文 · [返回主页 README](../README.zh-CN.md)

本文档按硬件门槛从低到高介绍三种接入方式，并附模型切换、跨机加密记忆包迁移与本地 HTTP 接口说明。

---

## 第 0 阶：内置多机位免硬件回放（无需摄像头，约 10 秒体验）

克隆仓库后无需任何 RTSP 摄像头或推流服务，直接运行：

```bash
python3 office_hub.py --demo-stream
```

`--demo-stream` 自动完成以下验证流程：

1. 注册三路机位（`cam_desk_a` -> `desk_a`、`cam_lobby` -> `lobby`、`cam_meeting_room` -> `meeting_room`）并生成 PNG 示例画面写入帧缓存。
2. 记录 `Red Pelican Case 19` 放置在 `Desk A`（`cam_desk_a`），以及 `Visitor Badge 4082` 登记在 `Lobby Reception`（`cam_lobby`）。
3. 模拟 `cam_lobby` 随后拍到前台桌面为空的局部画面——验证**跨机位视野物品保持**（前台镜头内未见箱子，不会抹除 `Desk A` 上的位置记录）。
4. 模拟 `cam_meeting_room` 拍到 `Visitor Badge 4082` 出现在 `Meeting Room 302` 会议桌——验证**跨机位位置更新**。
5. 注入一条外部不可信 Webhook（`trust_level="untrusted"`）声称箱子被移至停车场——验证**不可信输入隔离**。
6. 关闭实例后从磁盘重新加载加密持久状态，执行 3 项空间问答与无关问题测试并返回退出码 `0`。

输出 JSON 结果或切换不同模型家族（`Qwen3.5` 与 `Gemma 4`）：

```bash
python3 office_hub.py --demo-stream --json
python3 office_hub.py --demo-stream --model AtomGradient/Gemma-4-Chronos-E2B-4bit
```

预先拉取模型（若本地 `~/.cache` 已有相同 SHA-256 的 `.safetensors` 权重分片，自动使用 `os.link` 硬链接复用以节省带宽；中国大陆网络环境可先设置 `export CHRONOS_MODEL_MIRROR=modelscope` 切换至[魔搭 ModelScope 组织空间](https://modelscope.cn/organization/AtomGradIent)下载，亦支持通过 `CHRONOS_MODEL_BASE_URL` 指定自定义源）：

```bash
# 中国大陆可选：export CHRONOS_MODEL_MIRROR=modelscope
python3 scripts/fetch_models.py \
  --model AtomGradient/Qwen3.5-Chronos-0.8B-4bit \
  --cache-dir "$PWD/.models"
```

---

## 第 1 阶：零采购硬件接入（电脑自带摄像头 / 本地 `.mp4` / 闲置手机）

先启动本地服务（Chronos `0.6.17` 支持通过 `--vlm-model` 对传入的 JPEG/PNG 画面直接执行本地视觉分析与空间入账：macOS Apple Silicon 原生支持 `Qwen3.5 VLM` 与 `Gemma-4 VLM`，Linux 与 Windows `x86_64` 原生支持 `OpenVINO VLM`）：

```bash
# macOS Apple Silicon（Apple Metal 原生 Qwen3.5 VLM 或 Gemma-4 VLM）
python3 office_hub.py --serve --port 8091 \
  --model AtomGradient/Qwen3.5-Chronos-0.8B-4bit \
  --vlm-model AtomGradient/Gemma-4-Chronos-E2B-VLM-4bit

# Linux / Windows x86_64（OpenVINO VLM + OpenVINO INT4 语言模型）
python3 office_hub.py --serve --port 8091 \
  --model AtomGradient/Qwen3.5-Chronos-0.8B-OpenVINO-INT4 \
  --vlm-model AtomGradient/Qwen3.5-Chronos-2B-VLM-OpenVINO-INT4

# 任意平台仅启动语言模型 + 空间记忆服务
python3 office_hub.py --serve --port 8091
```

在浏览器打开 `http://127.0.0.1:8091/` 即可查看多机位快照、空间记忆问答与不可信外部输入隔离效果：

![Office Hub 网页控制台](../assets/screenshots/03-office-hub-demo-stream-web.png)

### 方式 1A：本地 `.mp4` 视频文件一行接入

按每 2 秒 1 帧（`fps=0.5`）从任意本地视频文件抽帧并绑定到指定空间位置：

```bash
python3 office_hub.py --serve --port 8091 \
  --camera cam_lobby=./sample_office_walkthrough.mp4 \
  --camera-location cam_lobby=lobby \
  --sample-fps 0.5
```

或使用单行 `ffmpeg` 命令通过 HTTP 推送单帧 JPEG：

```bash
ffmpeg -hide_banner -loglevel error -i ./sample_office_walkthrough.mp4 -frames:v 1 -f image2 -vcodec mjpeg - \
  | curl -fsS -X POST "http://127.0.0.1:8091/api/v1/frames/cam_lobby?location=lobby" \
      -H "Content-Type: image/jpeg" --data-binary @-
```

### 方式 1B：电脑内置或 USB 摄像头一行推流

```bash
# macOS（AVFoundation 默认摄像头 0）
ffmpeg -hide_banner -loglevel error -f avfoundation -framerate 30 -video_size 640x480 -i "0:none" \
  -frames:v 1 -f image2 -vcodec mjpeg - \
  | curl -fsS -X POST "http://127.0.0.1:8091/api/v1/frames/cam_desk_a?location=desk_a" \
      -H "Content-Type: image/jpeg" --data-binary @-

# Linux（Video4Linux2 /dev/video0）
ffmpeg -hide_banner -loglevel error -f v4l2 -video_size 640x480 -i /dev/video0 \
  -frames:v 1 -f image2 -vcodec mjpeg - \
  | curl -fsS -X POST "http://127.0.0.1:8091/api/v1/frames/cam_desk_a?location=desk_a" \
      -H "Content-Type: image/jpeg" --data-binary @-
```

### 方式 1C：闲置 iPhone 或 Android 手机局域网无线接入

1. 在连入同一局域网 Wi-Fi 的闲置手机上安装任意免费本地 RTSP/MJPEG 摄像头应用（如 Android 端 *IP Webcam*，iOS 端 *RTSP Camera* 或 *Larix Broadcaster*）。
2. 启动服务时将手机 RTSP 地址绑定到房间位置：

```bash
python3 office_hub.py --serve --port 8091 \
  --camera phone_lobby="rtsp://<PHONE_LAN_IP>:8554/live" \
  --camera-location phone_lobby=lobby \
  --camera-label phone_lobby="Lobby Phone Cam" \
  --sample-fps 0.5
```

---

## 第 2 阶：真实办公室 / 家庭多路安防摄像头接入（`go2rtc` + RTSP/ONVIF）

接入多路安防摄像头时，建议在本机运行轻量网关 [`go2rtc`](https://github.com/AlexxIT/go2rtc) 统一汇聚 RTSP 流，避免多客户端重复拉流占用摄像头连接数。

### 1. 配置 `go2rtc`（`configs/go2rtc.example.yaml`）

将 [`configs/go2rtc.example.yaml`](../configs/go2rtc.example.yaml) 复制为 `go2rtc.yaml` 并填入局域网摄像头账号。主流品牌子码流（Substream）RTSP 地址模板：

| 品牌 | 推荐子码流 RTSP 地址格式 |
|---|---|
| **海康威视 (Hikvision)** | `rtsp://<USER>:<PASS>@<CAMERA_IP>:554/Streaming/Channels/102` |
| **大华 (Dahua)** | `rtsp://<USER>:<PASS>@<CAMERA_IP>:554/cam/realmonitor?channel=1&subtype=1` |
| **TP-Link Tapo** | `rtsp://<USER>:<PASS>@<CAMERA_IP>:554/stream2` *（需在 Tapo App 开启摄像头账号）* |
| **米家 / 绿米 (Xiaomi / Aqara)** | 通过 `go2rtc` HomeKit/RTSP 源或本地 RTSP 网关桥接 |
| **360 / 通用 ONVIF** | `rtsp://<USER>:<PASS>@<CAMERA_IP>:554/live/ch00_1` |

启动 `go2rtc`：

```bash
go2rtc -config ./go2rtc.yaml
```

### 2. 多机位空间位置绑定（`configs/cameras.example.json`）

将 [`configs/cameras.example.json`](../configs/cameras.example.json) 复制为 `cameras.json`，把每路本地 `rtsp://127.0.0.1:8554/<stream>` 绑定到对应区域（如 `lobby`、`meeting_room`、`desk_a`），然后启动中枢：

```bash
python3 office_hub.py --serve --port 8091 \
  --cameras-config ./cameras.json \
  --state-dir "$PWD/office_state"
```

### 3. 抽帧频率建议与无模型采集接力

- **优先使用子码流（`640x360` 或 `640x480`）**：大幅降低解码开销，同时足以识别桌面与房间级物品位置。
- **推荐抽帧频率 `0.2–0.5 fps`**：每 2–5 秒采样一次即可覆盖室内物品位置变化，为实时问答留出充裕算力。
- **轻量无模型采集节点（`--learn-only`）**：低功耗网关可开启 `--learn-only`（常驻内存 `< 20 MB`，不加载语言模型）记录空间事件，并导出加密 `.chronos-bundle` 发往 Mac 或 GPU 主机问答：

```bash
# 轻量采集端：
python3 office_hub.py --learn-only --state-dir ./edge_state \
  --observe "Package delivered to Lobby Shelf 2." --location lobby --topic lobby_delivery \
  --export-bundle ./relay.chronos-bundle --passphrase "office-transfer-key"

# Mac / Linux 推理主机端：
python3 office_hub.py --import-bundle ./relay.chronos-bundle \
  --state-dir ./workstation_state --passphrase "office-transfer-key"
python3 office_hub.py --state-dir ./workstation_state --ask "Where was the package delivered?"
```

### 4. 原始视频流 100% 局域网不出端隐私说明

- **视频流留在本机与局域网**：`go2rtc` 与 `office_hub.py` 默认仅监听 `127.0.0.1`。视频帧在本地内存解码处理，不向任何外部云服务上传原始视频、截图或提问内容。
- **磁盘加密存储**：`--state-dir` 下的持久空间记忆默认加密落盘；未经 `export-bundle` / `import-bundle` 直接跨机裸拷目录将自动拒绝加载。

---

## HTTP 接口参考

| 方法与路径 | 说明 |
|---|---|
| `GET /health` | 健康检查、当前推理后端、硬件设备名、机位数与活跃记忆条数 |
| `GET /api/v1/status` | 返回机位列表、持久记忆统计与最近空间观察记录 |
| `GET /snapshot/<camera_id>` | 获取指定机位最新 PNG/JPEG 快照（含 `X-Camera-Location` 与 `X-Frame-Sequence` 响应头） |
| `POST /api/v1/frames/<camera_id>` | 上传原始 `image/jpeg` 或 `image/png` 帧（`<= 2 MiB`），支持 `?location=...&caption=...` |
| `POST /api/v1/observe` | 写入结构化空间观察 `{"camera_id", "location", "topic", "text", "scope", "trust_level"}` |
| `POST /api/v1/ask` | 空间记忆问答 `{"question": "Where is Red Pelican Case 19?", "max_memories": 4}` |
