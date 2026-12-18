# Chronos Office Hub

[English](README.md) | 简体中文

基于 [Chronos SDK 0.6.17](https://github.com/AtomGradient/chronos-kit)（PyPI `chronos-learn==0.6.17` 与 `chronos-infer==0.6.17`）构建的多机位空间记忆中枢示例。将多个摄像头画面绑定至具体位置区域（如 `lobby`、`meeting_room`、`desk_a`），在物品移出单路镜头的当前视野时保留其历史位置记录，隔离外部不可信输入，并依托本地加密记忆与持续记忆引擎在本地回答空间位置问题（`0.6.17` 同时支持 Apple Metal 原生 `Qwen3.5` / `Gemma-4 VLM` 与 Linux/Windows `OpenVINO VLM`）。

## 实机部署与电视大屏空间观测台图集

### 1. 多机位空间记忆中枢画布与 2D 射频层析雷达
![多机位空间记忆中枢画布](assets/screenshots/01-spatial-brain-canvas-live.png)

### 2. 电视大屏三模式空间观测台（`/tv`）
| 空间全局鸟瞰与射频层析 | 神经拓扑与跨端接力 | 高级多端协同推理矩阵 |
| :---: | :---: | :---: |
| ![电视空间全局鸟瞰](assets/screenshots/02-tv-mode1-spatial-overview.png) | ![电视神经拓扑](assets/screenshots/03-tv-mode2-neural-topology.png) | ![电视高级观测台](assets/screenshots/04-tv-mode3-advanced-observatory.png) |

## 环境要求

- macOS 14.0+（Apple M 系列芯片）、Linux（`x86_64` / `arm64`）或 Windows 11（`x86_64`）
- Python 3.10+
- 可选：`ffmpeg` 与 [`go2rtc`](https://github.com/AlexxIT/go2rtc)（用于接入电脑摄像头、本地 `.mp4` 或多路 RTSP/ONVIF 安防摄像头）

## 快速开始（无需摄像头硬件）

### 1. 安装依赖并运行单元测试

```bash
git clone https://github.com/AtomGradient/chronos-office-hub.git
cd chronos-office-hub
python3 -m venv .venv 2>/dev/null || uv venv --clear --seed .venv
source .venv/bin/activate
python3 -m pip install chronos-learn==0.6.17 chronos-infer==0.6.17
python3 -m unittest discover -s tests -v
```

### 2. 运行内置多机位回放（`--demo-stream`）

自动回放三路示例机位（`desk_a`、`lobby`、`meeting_room`），首次运行匿名从 Hugging Face 拉取 `AtomGradient/Qwen3.5-Chronos-0.8B-4bit`（无需配置 `HF_TOKEN`；中国大陆网络环境可先执行 `export CHRONOS_MODEL_MIRROR=modelscope` 切换至[魔搭 ModelScope 镜像](https://modelscope.cn/organization/AtomGradIent)），重新加载本地加密记忆并验证跨机位物品位置保持与移动更新：

```bash
# 中国大陆可选：export CHRONOS_MODEL_MIRROR=modelscope
python3 office_hub.py --demo-stream
```

## 启动本地 HTTP 服务与网页控制台

```bash
python3 office_hub.py --serve --seed-demo-cameras --port 8091
```

在浏览器打开 `http://127.0.0.1:8091/` 查看各机位快照、空间观察时间线与交互问答。可通过 `--vlm-model` 启用本地视觉帧直接解析（macOS Apple Metal 支持 `Qwen3.5` 与 `Gemma-4 VLM`，Linux/Windows `x86_64` 支持 `OpenVINO VLM`）。

## 扩展文档

- [三阶视频接入与部署指南](docs/CAMERA-STREAMING-GUIDE.zh-CN.md) — 完整三阶接入方案（第 0 阶内置 `--demo-stream` 免硬件体验、第 1 阶本机摄像头/本地 `.mp4` `ffmpeg` 一行推流与闲置手机接入、第 2 阶 `go2rtc` + RTSP/ONVIF 多路安防摄像头机位绑定与局域网不出端隐私说明）、Apple Metal（`Qwen3.5` / `Gemma-4 VLM`）与 `OpenVINO VLM` `--vlm-model` 参数、加密记忆包迁移与 HTTP 接口参考。你或你的编程 Agent 可直接阅读 [`docs/CAMERA-STREAMING-GUIDE.zh-CN.md`](docs/CAMERA-STREAMING-GUIDE.zh-CN.md) 与 [`office_hub.py`](office_hub.py) 获取全部参数细节。

## 开源协议

Apache License 2.0，详见 [LICENSE](LICENSE)。
