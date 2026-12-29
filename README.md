# 视线追踪视频分析工具（多人版）

用 Python + MediaPipe Face Landmarker 检测视频中的人脸虹膜与头部姿态，为画面中的**每个人**叠加：

- 从双眼射出的彩色视线激光（每人不同颜色）
- 人物标签（人物1、人物2…）
- 底部眼睛特写（从画激光前的干净画面截取）
- 右上角多人角度读数（Yaw / Pitch / Gaze）

最多同时追踪 **5** 人（界面可调）。处理完成后保存 H.264 MP4，并尽量保留原音轨。

仓库：[Carlos-2564/tracking-video](https://github.com/Carlos-2564/tracking-video)

## 下载（Windows）

发布页：[v1.1.0 多人视线追踪](https://github.com/Carlos-2564/tracking-video/releases/tag/v1.1.0)

| 版本 | 下载 |
|------|------|
| 桌面端（Tkinter） | [GazeTracker-Desktop-win64.zip](https://github.com/Carlos-2564/tracking-video/releases/download/v1.1.0/GazeTracker-Desktop-win64.zip) |
| 网页端（Gradio） | [GazeTracker-Web-win64.zip](https://github.com/Carlos-2564/tracking-video/releases/download/v1.1.0/GazeTracker-Web-win64.zip) |

> 旧版单人包仍保留在 [v1.0.0](https://github.com/Carlos-2564/tracking-video/releases/tag/v1.0.0)，当前推荐使用 v1.1.0 多人版。

### 安装与使用

1. 下载对应 zip 并**完整解压**（不要只拷贝 exe）
2. 桌面端：双击 `视线追踪_桌面端.exe`
3. 网页端：双击 `视线追踪_网页端.exe`，浏览器会打开 `http://127.0.0.1:7860`（端口被占用时自动换端口）
4. 选择本地视频 → 调节参数（最大人数、灵敏度、激光长度、平滑、开关）→ 开始分析 → 预览 / 下载结果

每个解压目录需保留：

- `视线追踪_*.exe`
- `_internal\`
- `models\`（含 `face_landmarker.task`）
- `ffmpeg\`
- `output\`（结果输出）

## 源码运行

需要 Windows + Python 3.12（不要用 3.13 重建 venv）。

```bat
cd /d D:\GazeTracker
venv\Scripts\activate
python app.py        REM Gradio 网页端
python app_tk.py     REM Tkinter 桌面端
```

依赖见 `requirements.txt`。首次运行若缺少模型，会自动下载 MediaPipe `face_landmarker.task`。

## 参数说明

- **最大人数**：1–5，默认 5
- **视线灵敏度 / 激光长度 / 平滑**
- **激光颜色**：`auto` 为每人不同色；也可统一为 cyan / magenta / lime / orange
- 开关：激光、角度仪表盘、眼睛特写

## 说明与限制

- 侧脸、过小或严重遮挡的脸可能检测不到
- 标签与仪表盘使用系统中文字体（如微软雅黑）；若缺失则回退英文样式
- 本机若开启系统代理，启动脚本会在进程内清除代理变量，避免 Gradio 无法绑定 localhost
- 打包版移动时请移动**整个文件夹**

## 许可证

仅供学习与个人使用。MediaPipe 与各依赖遵循其各自许可证。
