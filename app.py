# -*- coding: utf-8 -*-
"""视线追踪视频分析工具 — Gradio 界面（多人版）"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

# 避免系统代理导致 Gradio 无法检测 / 绑定 localhost
for _k in (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "SOCKS_PROXY",
    "socks_proxy",
):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
os.environ["no_proxy"] = "127.0.0.1,localhost,::1"

import gradio as gr

# Fix gradio_client crash: JSON Schema additionalProperties may be a bool
try:
    import gradio_client.utils as _gcu
    _orig_get_type = _gcu.get_type

    def _safe_get_type(schema):
        if isinstance(schema, bool):
            return "Any"
        return _orig_get_type(schema)

    _gcu.get_type = _safe_get_type

    _orig_j2p = _gcu._json_schema_to_python_type

    def _safe_j2p(schema, defs=None):
        if isinstance(schema, bool):
            return "Any"
        return _orig_j2p(schema, defs)

    _gcu._json_schema_to_python_type = _safe_j2p
except Exception as _e:
    print("gradio_client patch skipped:", _e, flush=True)


# 本机若开了系统代理，Gradio 的 url_ok 会误判失败；直接放行本地检测
try:
    import gradio.networking as _gw

    _gw.url_ok = lambda *args, **kwargs: True  # type: ignore
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from gaze_processor import ProcessOptions, process_video  # noqa: E402

MODEL_PATH = ROOT / "models" / "face_landmarker.task"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def ensure_model() -> str:
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 1_000_000:
        return str(MODEL_PATH)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    )
    try:
        import urllib.request

        print(f"正在下载模型: {url}")
        urllib.request.urlretrieve(url, MODEL_PATH)
    except Exception as e:
        raise RuntimeError(
            "模型下载失败，请手动把 face_landmarker.task 放到:\n"
            f"{MODEL_PATH}\n错误: {e}"
        ) from e
    if not MODEL_PATH.is_file() or MODEL_PATH.stat().st_size < 1000:
        raise RuntimeError(f"模型文件无效: {MODEL_PATH}")
    return str(MODEL_PATH)


def run_analyze(
    video,
    sensitivity,
    laser_length,
    laser_color,
    show_laser,
    show_dashboard,
    show_eye_closeup,
    smooth,
    max_faces,
):
    if video is None:
        raise gr.Error("请先上传或选择一个本地视频文件")

    input_path = video if isinstance(video, str) else getattr(video, "name", None)
    if not input_path or not os.path.isfile(input_path):
        raise gr.Error("无法读取上传的视频路径")

    try:
        model = ensure_model()
    except Exception as e:
        raise gr.Error(str(e))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    stem = Path(input_path).stem
    out_path = str(OUTPUT_DIR / f"{stem}_gaze_{stamp}.mp4")

    opt = ProcessOptions(
        sensitivity=float(sensitivity),
        laser_length=float(laser_length),
        laser_color=str(laser_color),
        show_laser=bool(show_laser),
        show_dashboard=bool(show_dashboard),
        show_eye_closeup=bool(show_eye_closeup),
        smooth=float(smooth),
        max_faces=int(max_faces),
    )

    try:
        result = process_video(input_path, out_path, model, opt, progress_cb=None)
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"处理失败: {e}")

    return result, result, f"已保存: {result}"


CSS = """
.gradio-container { max-width: 1100px !important; }
footer { display: none !important; }
"""

with gr.Blocks(title="视线追踪视频分析（多人）", css=CSS, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
# 视线追踪视频分析工具（多人版）
上传本地视频，自动检测画面中最多 5 张人脸的虹膜与头部姿态，为每人叠加彩色视线激光、眼睛特写与角度读数。
每人使用不同颜色，并标注「人物1 / 人物2 …」。
"""
    )
    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="选择本地视频")
            max_faces = gr.Slider(1, 5, value=5, step=1, label="最大人数")
            sensitivity = gr.Slider(0.3, 2.5, value=1.0, step=0.05, label="视线灵敏度")
            laser_length = gr.Slider(0.3, 2.5, value=1.0, step=0.05, label="激光长度")
            laser_color = gr.Dropdown(
                ["auto", "cyan", "magenta", "lime", "orange"],
                value="auto",
                label="激光颜色（auto=每人不同色）",
            )
            smooth = gr.Slider(
                0.0, 0.9, value=0.35, step=0.05, label="平滑（越大越稳，延迟越高）"
            )
            show_laser = gr.Checkbox(value=True, label="显示视线激光")
            show_dashboard = gr.Checkbox(value=True, label="显示角度仪表盘")
            show_eye_closeup = gr.Checkbox(value=True, label="显示底部眼睛特写")
            run_btn = gr.Button("开始分析", variant="primary")
        with gr.Column(scale=1):
            video_out = gr.Video(label="处理结果预览")
            file_out = gr.File(label="下载处理后的视频")
            status = gr.Textbox(label="状态", interactive=False)

    run_btn.click(
        fn=run_analyze,
        inputs=[
            video_in,
            sensitivity,
            laser_length,
            laser_color,
            show_laser,
            show_dashboard,
            show_eye_closeup,
            smooth,
            max_faces,
        ],
        outputs=[video_out, file_out, status],
    )

    gr.Markdown(
        """
### 使用提示
- 支持同时追踪画面中最多 5 个人（可在参数中调节）。
- 第一次启动若缺少模型，会自动下载 `face_landmarker.task`（需联网一次）。
- 人脸尽量清晰、朝向镜头；侧脸或过小的脸可能检测不到。
- 眼睛特写从画激光之前的干净画面截取，避免被激光挡住。
- 输出为 H.264 MP4；若系统有 ffmpeg，会尽量保留原视频音轨。
- 输出文件也保存在本工具目录下的 `output` 文件夹。
"""
    )


if __name__ == "__main__":
    try:
        ensure_model()
        print("模型就绪:", MODEL_PATH, flush=True)
    except Exception as e:
        print("模型暂未就绪（处理时会再试）:", e, flush=True)

    print("正在启动 Gradio: http://127.0.0.1:7860", flush=True)
    demo.queue()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
        share=False,
    )
