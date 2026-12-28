# 视线追踪视频分析工具（GazeTracker）

基于 **Python + MediaPipe FaceLandmarker** 的视线追踪视频分析工具：自动检测视频中的虹膜位置与头部姿态，在原视频上叠加**从眼睛射出的彩色视线激光线**、**底部眼睛特写框**和**实时角度仪表盘**，处理完成后输出 H.264 MP4 视频。

提供两种界面：

- **桌面端**：Tkinter 窗口程序，不依赖浏览器，更轻量稳定。
- **网页端**：Gradio 网页界面，在浏览器中打开 <http://127.0.0.1:7860> 使用。

## 目录

- [下载与发布（Release）](#下载与发布release)
- [功能特点](#功能特点)
- [Windows 安装包使用方法](#windows-安装包使用方法)
- [源码运行方法](#源码运行方法)
- [使用步骤](#使用步骤)
- [参数说明](#参数说明)
- [输出文件](#输出文件)
- [项目结构](#项目结构)
- [常见问题](#常见问题)

## 下载与发布（Release）

**Release 页面：** <https://github.com/Carlos-2564/tracking-video/releases/latest>

Windows 预编译安装包（免安装 Python，解压即用）：

| 版本 | 文件 | 下载链接 |
| --- | --- | --- |
| 桌面端（Tkinter 窗口） | `GazeTracker-Desktop-win64.zip` | [下载桌面端 v1.0.0](https://github.com/Carlos-2564/tracking-video/releases/download/v1.0.0/GazeTracker-Desktop-win64.zip) |
| 网页端（Gradio 浏览器界面） | `GazeTracker-Web-win64.zip` | [下载网页端 v1.0.0](https://github.com/Carlos-2564/tracking-video/releases/download/v1.0.0/GazeTracker-Web-win64.zip) |


## 功能特点

- **虹膜与头部姿态检测**：使用 MediaPipe Tasks 的 FaceLandmarker 模型（478 个面部关键点，含虹膜），根据虹膜中心相对眼角的偏移估计视线方向；头部姿态优先使用面部变换矩阵计算，必要时回退到 `solvePnP`。
- **彩色视线激光线**：从双眼射出彩色激光线，方向跟随视线，并融合头部朝向；可选青色、品红、青柠、橙色。
- **底部眼睛特写框**：在画面底部放大显示双眼区域，方便观察虹膜位置。
- **实时角度仪表盘**：右上角显示头部 **Yaw / Pitch / Roll** 三个角度仪表，以及视线水平 / 垂直偏移（Gaze H / V）。
- **H.264 MP4 输出**：输出兼容性好的 H.264 MP4，并在原视频有音轨时保留原音频。
- **双界面**：Tkinter 桌面端与 Gradio 网页端，参数一致。
- **基础参数调节**：视线灵敏度、激光长度、激光颜色、平滑度，以及激光线 / 仪表盘 / 眼睛特写的显示开关。

## Windows 安装包使用方法

1. 从 [Release 页面](https://github.com/Carlos-2564/tracking-video/releases/latest) 下载 `GazeTracker-Desktop-win64.zip`（桌面端）或 `GazeTracker-Web-win64.zip`（网页端）。
2. 将压缩包**完整解压**到一个文件夹。
3. 双击文件夹中的 exe 启动：
   - 桌面端：打开 Tkinter 窗口。
   - 网页端：启动本地服务，并自动在浏览器中打开 <http://127.0.0.1:7860>。
4. 选择视频、调整参数，点击「开始分析」。

> exe 依赖同一文件夹中的 `_internal`、`models`、`ffmpeg` 等目录，请**不要只单独移动 exe**，需要移动或复制时请整个文件夹一起操作。

## 源码运行方法

### 环境要求

- Windows（推荐；`启动.bat` 为 Windows 批处理脚本）
- **Python 3.12**（`启动.bat` 支持 3.10–3.12；请勿使用 Python 3.13，例如 Anaconda base 环境）
- 首次运行需要联网：安装依赖，并在缺少模型时下载 `face_landmarker.task`（约 3.6 MB）

### 方式一：双击 `启动.bat`（Windows）

1. 下载或克隆本仓库：
   ```bash
   git clone https://github.com/Carlos-2564/tracking-video.git
   cd tracking-video
   ```
2. 双击 `启动.bat`。脚本会：
   - 清空当前进程的代理环境变量（避免 pip 出现 SOCKS 代理错误）；
   - 优先使用 `D:\conda_envs\myEnvironment\python.exe`，否则使用项目内 `venv\Scripts\python.exe` 创建虚拟环境；
   - 首次运行自动安装 `requirements.txt` 中的依赖；
   - 若缺少 `models\face_landmarker.task`，自动从 Google 官方地址下载模型。
3. 按提示选择界面：
   - 输入 `1` 或直接回车：启动 **Gradio 网页界面**（默认），自动打开浏览器 <http://127.0.0.1:7860>；若 Gradio 启动失败，会自动改用 Tkinter 界面。
   - 输入 `2`：启动 **Tkinter 桌面界面**。

> 如果电脑上没有 `D:\conda_envs\myEnvironment\python.exe`，也没有项目内的 `venv`，`启动.bat` 会提示找不到 Python。此时请先用 Python 3.12 创建虚拟环境：
> ```bat
> py -3.12 -m venv venv
> ```
> 然后再双击 `启动.bat`。

### 方式二：手动运行

```bash
# 创建并激活虚拟环境（Python 3.12）
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 安装依赖
pip install -r requirements.txt

# 启动网页端（Gradio，浏览器打开 http://127.0.0.1:7860）
python app.py

# 或启动桌面端（Tkinter 窗口）
python app_tk.py
```

### 模型与 ffmpeg

- **模型**：程序启动或开始分析时，如果 `models/face_landmarker.task` 不存在，会自动下载：
  <https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task>
  如果自动下载失败，可手动下载该文件并放到 `models/` 目录下。
- **ffmpeg**：用于把结果编码为 H.264 MP4 并合并原视频音轨。程序优先使用系统 PATH 中的 `ffmpeg`，找不到时使用 `imageio-ffmpeg` 自带的 ffmpeg。若两者都不可用，仍会导出视频，但格式可能不是 H.264，且不包含音频。

## 使用步骤

1. 启动桌面端或网页端。
2. 选择 / 上传本地视频（桌面端文件选择框支持 mp4、avi、mov、mkv、wmv、webm 等）。
3. 按需调整参数。
4. 点击「开始分析」，等待处理完成。
5. 查看结果：
   - 网页端：在「处理结果预览」中播放，或通过「下载处理后的视频」下载。
   - 桌面端：处理完成后可选择立即打开结果视频，也可以点击「打开结果视频」或「打开输出文件夹」。

## 参数说明

桌面端与网页端的参数一致：

| 参数 | 范围 / 选项 | 默认值 | 说明 |
| --- | --- | --- | --- |
| 视线灵敏度 | 0.3 – 2.5 | 1.0 | 放大虹膜偏移对激光方向的影响。数值越大，激光随眼球转动偏转越明显。 |
| 激光长度 | 0.3 – 2.5 | 1.0 | 控制从眼睛射出的激光线长度。 |
| 激光颜色 | `cyan` / `magenta` / `lime` / `orange` | `cyan` | 激光线颜色：青色 / 品红 / 青柠 / 橙色。 |
| 平滑 | 0.0 – 0.9 | 0.35 | 对视线与头部姿态做指数平滑。越大越稳定，但跟随延迟越高；0 表示不平滑。 |
| 显示视线激光 | 开 / 关 | 开 | 是否绘制从眼睛射出的激光线。 |
| 显示角度仪表盘 | 开 / 关 | 开 | 是否在右上角显示 Yaw / Pitch / Roll 仪表盘与视线读数。 |
| 显示底部眼睛特写 | 开 / 关 | 开 | 是否在画面底部显示双眼特写框。 |

## 输出文件

- 结果保存在程序所在目录的 `output/` 文件夹中。
- 文件名格式：`<原视频名>_gaze_<年月日_时分秒>.mp4`，例如 `demo_gaze_20261228_153000.mp4`。
- 输出为 H.264 MP4，原视频有音轨时会尽量保留音频。
- 画面中没有检测到人脸时，会显示 `No face detected`，视频仍会正常导出。

## 项目结构

```text
tracking-video/
├── app.py              # Gradio 网页端界面（http://127.0.0.1:7860）
├── app_tk.py           # Tkinter 桌面端界面
├── gaze_processor.py   # 核心处理：虹膜视线估计、头部姿态、激光线 / 特写 / 仪表盘绘制、H.264 编码与音轨合并
├── requirements.txt    # Python 依赖（已固定版本）
├── 启动.bat            # Windows 一键启动脚本（创建虚拟环境、安装依赖、下载模型、选择界面）
├── 使用说明.txt        # 简要中文使用说明
├── README.md           # 本说明
├── .gitignore
├── models/             # 运行时存放 face_landmarker.task（首次运行自动下载，不纳入仓库）
└── output/             # 处理结果输出目录（运行时自动创建）
```

### 主要依赖

| 依赖 | 版本 |
| --- | --- |
| mediapipe | 0.10.18 |
| opencv-python-headless | 4.10.0.84 |
| numpy | 1.26.4 |
| gradio | 4.44.1 |
| Pillow | 10.4.0 |
| imageio-ffmpeg | 0.5.1 |

完整列表见 [`requirements.txt`](requirements.txt)。

## 常见问题

- **pip 安装时报 SOCKS / 代理错误**：`启动.bat` 会在运行期间清空代理环境变量；手动安装时可先在当前终端临时取消 `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY` 后再执行 `pip install`。
- **模型下载失败**：检查网络后重试，或手动下载 `face_landmarker.task` 放到 `models/` 目录。
- **网页端打不开**：确认程序窗口仍在运行，然后在浏览器访问 <http://127.0.0.1:7860>；也可以改用桌面端 `python app_tk.py`。
- **检测效果**：人脸尽量正对镜头、光线充足、眼睛清晰。视线方向由虹膜相对眼眶的位置估计，属于近似结果。
