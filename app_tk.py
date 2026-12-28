# -*- coding: utf-8 -*-
"""视线追踪视频分析工具 — Tkinter 界面（不依赖 Gradio）"""
from __future__ import annotations

import os
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path
from tkinter import BooleanVar, DoubleVar, StringVar, Tk, filedialog, messagebox, ttk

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
    import urllib.request

    urllib.request.urlretrieve(url, MODEL_PATH)
    return str(MODEL_PATH)


class App:
    def __init__(self, root: Tk):
        self.root = root
        root.title("视线追踪视频分析工具")
        root.geometry("720x520")
        root.minsize(640, 480)

        self.video_path = StringVar(value="")
        self.status = StringVar(value="请选择一个本地视频文件")
        self.sensitivity = DoubleVar(value=1.0)
        self.laser_length = DoubleVar(value=1.0)
        self.smooth = DoubleVar(value=0.35)
        self.laser_color = StringVar(value="cyan")
        self.show_laser = BooleanVar(value=True)
        self.show_dashboard = BooleanVar(value=True)
        self.show_eye = BooleanVar(value=True)
        self.last_output = None
        self.busy = False

        pad = {"padx": 10, "pady": 6}
        frm = ttk.Frame(root, padding=12)
        frm.pack(fill="both", expand=True)

        ttk.Label(frm, text="视线追踪视频分析", font=("Microsoft YaHei UI", 16, "bold")).pack(
            anchor="w"
        )
        ttk.Label(
            frm,
            text="MediaPipe 虹膜 + 头部姿态 · 激光 / 眼睛特写 / 角度仪表盘",
            foreground="#555",
        ).pack(anchor="w", pady=(0, 8))

        row = ttk.Frame(frm)
        row.pack(fill="x", **pad)
        ttk.Entry(row, textvariable=self.video_path).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="选择视频…", command=self.pick).pack(side="left", padx=(8, 0))

        opts = ttk.LabelFrame(frm, text="参数", padding=10)
        opts.pack(fill="x", **pad)

        self._slider(opts, "视线灵敏度", self.sensitivity, 0.3, 2.5)
        self._slider(opts, "激光长度", self.laser_length, 0.3, 2.5)
        self._slider(opts, "平滑", self.smooth, 0.0, 0.9)

        color_row = ttk.Frame(opts)
        color_row.pack(fill="x", pady=4)
        ttk.Label(color_row, text="激光颜色", width=12).pack(side="left")
        ttk.Combobox(
            color_row,
            textvariable=self.laser_color,
            values=["cyan", "magenta", "lime", "orange"],
            state="readonly",
            width=12,
        ).pack(side="left")

        chk = ttk.Frame(opts)
        chk.pack(fill="x", pady=4)
        ttk.Checkbutton(chk, text="显示视线激光", variable=self.show_laser).pack(side="left")
        ttk.Checkbutton(chk, text="显示角度仪表盘", variable=self.show_dashboard).pack(
            side="left", padx=12
        )
        ttk.Checkbutton(chk, text="显示眼睛特写", variable=self.show_eye).pack(side="left")

        self.prog = ttk.Progressbar(frm, mode="determinate", maximum=100)
        self.prog.pack(fill="x", **pad)
        ttk.Label(frm, textvariable=self.status, wraplength=680).pack(fill="x", **pad)

        btns = ttk.Frame(frm)
        btns.pack(fill="x", **pad)
        self.run_btn = ttk.Button(btns, text="开始分析", command=self.start)
        self.run_btn.pack(side="left")
        ttk.Button(btns, text="打开输出文件夹", command=self.open_out).pack(side="left", padx=8)
        ttk.Button(btns, text="打开结果视频", command=self.open_result).pack(side="left")

        try:
            ensure_model()
            self.status.set("模型就绪。请选择视频后点击「开始分析」。")
        except Exception as e:
            self.status.set(f"模型未就绪（分析时会再试）: {e}")

    def _slider(self, parent, label, var, a, b):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=label, width=12).pack(side="left")
        ttk.Scale(row, from_=a, to=b, variable=var, orient="horizontal").pack(
            side="left", fill="x", expand=True
        )
        val = ttk.Label(row, width=5)
        val.pack(side="left")

        def upd(*_):
            val.config(text=f"{var.get():.2f}")

        var.trace_add("write", upd)
        upd()

    def pick(self):
        path = filedialog.askopenfilename(
            title="选择视频",
            filetypes=[
                ("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.webm"),
                ("所有文件", "*.*"),
            ],
        )
        if path:
            self.video_path.set(path)
            self.status.set(f"已选择: {path}")

    def open_out(self):
        os.startfile(str(OUTPUT_DIR))

    def open_result(self):
        if self.last_output and os.path.isfile(self.last_output):
            os.startfile(self.last_output)
        else:
            messagebox.showinfo("提示", "还没有生成结果视频")

    def start(self):
        if self.busy:
            return
        path = self.video_path.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showwarning("提示", "请先选择有效的视频文件")
            return
        self.busy = True
        self.run_btn.config(state="disabled")
        self.prog["value"] = 0
        threading.Thread(target=self._worker, args=(path,), daemon=True).start()

    def _worker(self, path: str):
        try:
            model = ensure_model()
            stamp = time.strftime("%Y%m%d_%H%M%S")
            out = str(OUTPUT_DIR / f"{Path(path).stem}_gaze_{stamp}.mp4")
            opt = ProcessOptions(
                sensitivity=float(self.sensitivity.get()),
                laser_length=float(self.laser_length.get()),
                laser_color=str(self.laser_color.get()),
                show_laser=bool(self.show_laser.get()),
                show_dashboard=bool(self.show_dashboard.get()),
                show_eye_closeup=bool(self.show_eye.get()),
                smooth=float(self.smooth.get()),
            )

            def cb(frac, text):
                def ui():
                    if frac is not None:
                        self.prog["value"] = max(0, min(100, float(frac) * 100))
                    self.status.set(text)

                self.root.after(0, ui)

            self.root.after(0, lambda: self.status.set("处理中…"))
            result = process_video(path, out, model, opt, progress_cb=cb)
            self.last_output = result

            def done():
                self.prog["value"] = 100
                self.status.set(f"完成！已保存: {result}")
                self.busy = False
                self.run_btn.config(state="normal")
                if messagebox.askyesno("完成", f"处理完成！\n{result}\n\n要现在打开视频吗？"):
                    os.startfile(result)

            self.root.after(0, done)
        except Exception as e:
            traceback.print_exc()

            def fail():
                self.busy = False
                self.run_btn.config(state="normal")
                self.status.set(f"失败: {e}")
                messagebox.showerror("处理失败", str(e))

            self.root.after(0, fail)


def main():
    root = Tk()
    try:
        root.call("tk", "scaling", 1.2)
    except Exception:
        pass
    style = ttk.Style()
    if "vista" in style.theme_names():
        style.theme_use("vista")
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
