"""Gaze tracking video processor using MediaPipe Face Landmarker."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# MediaPipe Face Mesh landmark indices (478 with iris)
# Right eye (appears on the left side of the image for a mirrored selfie)
R_EYE_OUTER, R_EYE_INNER = 33, 133
R_EYE_TOP, R_EYE_BOTTOM = 159, 145
R_IRIS = [469, 470, 471, 472]
# Left eye
L_EYE_OUTER, L_EYE_INNER = 263, 362
L_EYE_TOP, L_EYE_BOTTOM = 386, 374
L_IRIS = [474, 475, 476, 477]

# Head-pose 3D model points (approximate, in mm) for solvePnP
HEAD_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),        # nose tip
        (0.0, -63.6, -12.5),    # chin
        (-43.3, 32.7, -26.0),   # left eye outer corner
        (43.3, 32.7, -26.0),    # right eye outer corner
        (-28.9, -28.9, -24.1),  # left mouth corner
        (28.9, -28.9, -24.1),   # right mouth corner
    ],
    dtype=np.float64,
)
HEAD_LANDMARK_IDS = [1, 152, 263, 33, 291, 61]


@dataclass
class ProcessOptions:
    sensitivity: float = 1.0
    show_laser: bool = True
    show_dashboard: bool = True
    show_eye_closeup: bool = True
    laser_length: float = 1.0
    laser_color: str = "cyan"  # cyan / magenta / lime / orange
    smooth: float = 0.35  # EMA factor for gaze/pose (0=raw, closer to 1=smoother)


COLOR_MAP = {
    "cyan": (255, 255, 0),
    "magenta": (255, 0, 255),
    "lime": (0, 255, 0),
    "orange": (0, 140, 255),
}


def _lm_xy(landmarks, idx: int, w: int, h: int) -> Tuple[float, float]:
    lm = landmarks[idx]
    return lm.x * w, lm.y * h


def _iris_center(landmarks, idxs, w: int, h: int) -> Tuple[float, float]:
    pts = np.array([_lm_xy(landmarks, i, w, h) for i in idxs], dtype=np.float64)
    c = pts.mean(axis=0)
    return float(c[0]), float(c[1])


def _eye_center_and_axes(landmarks, outer, inner, top, bottom, w, h):
    o = np.array(_lm_xy(landmarks, outer, w, h))
    i = np.array(_lm_xy(landmarks, inner, w, h))
    t = np.array(_lm_xy(landmarks, top, w, h))
    b = np.array(_lm_xy(landmarks, bottom, w, h))
    center = (o + i) * 0.5
    horiz = i - o
    vert = b - t
    return center, horiz, vert, o, i, t, b


def estimate_gaze_offset(landmarks, w: int, h: int, sensitivity: float):
    """Return (left_gaze_vec, right_gaze_vec, left_iris, right_iris) in pixel space.

    Gaze vector is a 2D direction in image coordinates (dx, dy), unit-ish scaled.
    Positive dx = looking toward image-right; positive dy = looking down.
    """
    results = []
    for outer, inner, top, bottom, iris_idxs in (
        (L_EYE_OUTER, L_EYE_INNER, L_EYE_TOP, L_EYE_BOTTOM, L_IRIS),
        (R_EYE_OUTER, R_EYE_INNER, R_EYE_TOP, R_EYE_BOTTOM, R_IRIS),
    ):
        center, horiz, vert, *_ = _eye_center_and_axes(
            landmarks, outer, inner, top, bottom, w, h
        )
        iris = np.array(_iris_center(landmarks, iris_idxs, w, h))
        # Normalized offset inside the eye
        hx = np.linalg.norm(horiz) + 1e-6
        hy = np.linalg.norm(vert) + 1e-6
        # Project iris offset onto eye axes
        offset = iris - center
        nx = float(np.dot(offset, horiz / hx) / (hx * 0.5))
        ny = float(np.dot(offset, vert / hy) / (hy * 0.5))
        nx = float(np.clip(nx * sensitivity, -1.5, 1.5))
        ny = float(np.clip(ny * sensitivity, -1.5, 1.5))
        # Gaze direction in image: combine eye-relative look with a forward bias
        gaze = np.array([nx, ny], dtype=np.float64)
        results.append((gaze, iris, center, hx))
    # results[0]=left, results[1]=right
    return results[0], results[1]


def head_pose_degrees(landmarks, w: int, h: int) -> Tuple[float, float, float]:
    """Return yaw, pitch, roll in degrees using solvePnP."""
    image_points = np.array(
        [_lm_xy(landmarks, i, w, h) for i in HEAD_LANDMARK_IDS], dtype=np.float64
    )
    focal = w
    cam = np.array(
        [[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1]], dtype=np.float64
    )
    dist = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        HEAD_MODEL_POINTS, image_points, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    # Decompose to yaw/pitch/roll (camera looking at face)
    sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(-rmat[2, 0], sy))
        yaw = math.degrees(math.atan2(rmat[1, 0], rmat[0, 0]))
        roll = math.degrees(math.atan2(rmat[2, 1], rmat[2, 2]))
    else:
        pitch = math.degrees(math.atan2(-rmat[2, 0], sy))
        yaw = 0.0
        roll = math.degrees(math.atan2(-rmat[1, 2], rmat[1, 1]))
    return yaw, pitch, roll


def pose_from_matrix(matrix_4x4) -> Tuple[float, float, float]:
    """Extract yaw/pitch/roll from facial transformation matrix if available."""
    m = np.array(matrix_4x4, dtype=np.float64).reshape(4, 4)
    r = m[:3, :3]
    # MediaPipe facial transformation: convert to Euler
    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy >= 1e-6:
        pitch = math.degrees(math.atan2(-r[2, 0], sy))
        yaw = math.degrees(math.atan2(r[1, 0], r[0, 0]))
        roll = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    else:
        pitch = math.degrees(math.atan2(-r[2, 0], sy))
        yaw = 0.0
        roll = math.degrees(math.atan2(-r[1, 2], r[1, 1]))
    return yaw, pitch, roll


def draw_laser(frame, origin, direction, length_px, color_bgr, glow=True):
    ox, oy = int(origin[0]), int(origin[1])
    d = direction.astype(np.float64)
    n = np.linalg.norm(d)
    if n < 1e-6:
        d = np.array([0.0, -1.0])
        n = 1.0
    d = d / n
    ex = int(ox + d[0] * length_px)
    ey = int(oy + d[1] * length_px)
    if glow:
        for thickness, alpha in ((14, 0.15), (8, 0.3), (3, 0.9)):
            overlay = frame.copy()
            cv2.line(overlay, (ox, oy), (ex, ey), color_bgr, thickness, cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    else:
        cv2.line(frame, (ox, oy), (ex, ey), color_bgr, 2, cv2.LINE_AA)
    cv2.circle(frame, (ox, oy), 4, color_bgr, -1, cv2.LINE_AA)
    cv2.circle(frame, (ex, ey), 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (ex, ey), 3, color_bgr, -1, cv2.LINE_AA)


def _text_size(text, scale, thickness):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    return tw, th, base


def _put_centered(frame, text, cx, baseline, scale, color, thickness):
    tw = _text_size(text, scale, thickness)[0]
    cv2.putText(
        frame,
        text,
        (int(round(cx - tw / 2.0)), int(round(baseline))),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_dashboard(frame, yaw, pitch, roll, gaze_yaw, gaze_pitch):
    """Top-right head-pose panel with three separate gauges.

    Each gauge has its own label (Yaw / Pitch / Roll) and signed value on
    separate lines underneath, plus the gaze H/V readout at the bottom.
    Sizes come from measured text widths, so gauges and labels never overlap,
    from small (~512 px) frames up to 1080p and beyond.
    """
    h, w = frame.shape[:2]
    short = min(w, h)
    margin = max(4, int(round(short * 0.02)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    gauges = (
        ("Yaw", float(yaw), (0, 200, 255)),
        ("Pitch", float(pitch), (0, 255, 128)),
        ("Roll", float(roll), (255, 180, 0)),
    )
    gaze_text = f"Gaze  H:{gaze_yaw:+.1f}  V:{gaze_pitch:+.1f}"

    # Typography scales with frame size, with a floor so small frames stay readable.
    s0 = float(np.clip(short / 1000.0, 0.46, 1.1))
    s = s0
    for _ in range(16):
        thick = 1 if s < 0.75 else 2
        label_scale = s
        value_scale = s * 1.05
        title_scale = s * 1.05
        gaze_scale = s

        label_w = max(_text_size(name, label_scale, thick)[0] for name, _, _ in gauges)
        value_w = max(_text_size(f"{v:+.0f}", value_scale, thick)[0] for _, v, _ in gauges)
        value_w = max(value_w, _text_size("-180", value_scale, thick)[0])
        label_h = _text_size("Pitch", label_scale, thick)[1]
        value_h = _text_size("-180", value_scale, thick)[1]
        title_h = _text_size("Head Pose", title_scale, thick)[1]
        gaze_w, gaze_h, gaze_base = _text_size(gaze_text, gaze_scale, thick)

        radius = int(round(np.clip(short * 0.052 * (s / s0), 14, 64)))
        arc_thick = max(2, int(round(radius / 8.0)))

        col_gap = max(8, int(round(radius * 0.45)))
        col_w = max(2 * radius + arc_thick + 2, label_w, value_w) + col_gap
        pad_x = max(8, int(round(radius * 0.35)))
        pad_y = max(6, int(round(radius * 0.30)))
        gap = max(4, int(round(label_h * 0.6)))

        panel_w = max(3 * col_w + 2 * pad_x, gaze_w + 2 * pad_x)
        panel_h = (
            pad_y
            + title_h
            + gap
            + radius
            + gap
            + label_h
            + gap
            + value_h
            + gap
            + gaze_h
            + gaze_base
            + pad_y
        )
        if panel_w <= w - 2 * margin and panel_h <= h - 2 * margin:
            break
        s *= 0.9
        if s < 0.22:
            break

    panel_w = int(min(panel_w, max(1, w - 2)))
    panel_h = int(min(panel_h, max(1, h - 2)))
    x0 = max(0, w - panel_w - margin)
    y0 = margin if panel_h + margin <= h else 0

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (90, 90, 90), 1)

    cv2.putText(
        frame,
        "Head Pose",
        (x0 + pad_x, y0 + pad_y + title_h),
        font,
        title_scale,
        (255, 255, 255),
        thick,
        cv2.LINE_AA,
    )

    inner_w = panel_w - 2 * pad_x
    col_eff = inner_w / 3.0
    arc_cy = y0 + pad_y + title_h + gap + radius
    label_base = arc_cy + gap + label_h
    value_base = label_base + gap + value_h

    for i, (label, value, color) in enumerate(gauges):
        cx = int(round(x0 + pad_x + col_eff * (i + 0.5)))
        cy = int(round(arc_cy))
        # Keep each arc inside its own column, leaving a gap to its neighbours.
        r = int(min(radius, (col_eff - col_gap) / 2.0))
        r = max(5, r)
        cv2.ellipse(
            frame, (cx, cy), (r, r), 0, 180, 360, (70, 70, 70), arc_thick, cv2.LINE_AA
        )
        t = (float(np.clip(value, -45, 45)) + 45.0) / 90.0
        ang = math.radians(180.0 + t * 180.0)
        ex = int(round(cx + math.cos(ang) * max(1, r - 2)))
        ey = int(round(cy + math.sin(ang) * max(1, r - 2)))
        cv2.line(frame, (cx, cy), (ex, ey), color, max(2, arc_thick - 1), cv2.LINE_AA)
        cv2.circle(
            frame, (cx, cy), max(2, arc_thick // 2 + 1), (255, 255, 255), -1, cv2.LINE_AA
        )
        _put_centered(frame, label, cx, label_base, label_scale, (235, 235, 235), thick)
        _put_centered(
            frame, f"{value:+.0f}", cx, value_base, value_scale, color, thick
        )

    gaze_y = y0 + panel_h - pad_y - gaze_base
    cv2.putText(
        frame,
        gaze_text,
        (x0 + pad_x, int(round(gaze_y))),
        font,
        gaze_scale,
        (200, 255, 255),
        thick,
        cv2.LINE_AA,
    )


def draw_eye_closeup(frame, landmarks, w, h):
    """Bottom inset with both eyes magnified."""
    boxes = []
    for outer, inner, top, bottom in (
        (R_EYE_OUTER, R_EYE_INNER, R_EYE_TOP, R_EYE_BOTTOM),
        (L_EYE_OUTER, L_EYE_INNER, L_EYE_TOP, L_EYE_BOTTOM),
    ):
        pts = np.array(
            [
                _lm_xy(landmarks, outer, w, h),
                _lm_xy(landmarks, inner, w, h),
                _lm_xy(landmarks, top, w, h),
                _lm_xy(landmarks, bottom, w, h),
            ]
        )
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        pad_x = (x2 - x1) * 0.8
        pad_y = (y2 - y1) * 1.2
        x1 = int(max(0, x1 - pad_x))
        y1 = int(max(0, y1 - pad_y))
        x2 = int(min(w - 1, x2 + pad_x))
        y2 = int(min(h - 1, y2 + pad_y))
        if x2 > x1 and y2 > y1:
            boxes.append(frame[y1:y2, x1:x2].copy())

    if not boxes:
        return

    inset_h = max(70, h // 7)
    gap = 8
    crops = []
    for b in boxes:
        aspect = b.shape[1] / max(1, b.shape[0])
        ww = int(inset_h * aspect)
        crops.append(cv2.resize(b, (ww, inset_h), interpolation=cv2.INTER_LINEAR))

    total_w = sum(c.shape[1] for c in crops) + gap * (len(crops) - 1) + 20
    total_w = min(total_w, w - 20)
    x0 = (w - total_w) // 2
    y0 = h - inset_h - 16
    overlay = frame.copy()
    cv2.rectangle(
        overlay, (x0 - 6, y0 - 22), (x0 + total_w + 6, y0 + inset_h + 6), (15, 15, 15), -1
    )
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.putText(
        frame,
        "Eye Close-up",
        (x0, y0 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    cx = x0
    for c in crops:
        ww = min(c.shape[1], x0 + total_w - cx)
        if ww <= 0:
            break
        frame[y0 : y0 + inset_h, cx : cx + ww] = c[:, :ww]
        cv2.rectangle(frame, (cx, y0), (cx + ww - 1, y0 + inset_h - 1), (0, 200, 255), 1)
        cx += ww + gap


def find_ffmpeg() -> Optional[str]:
    # Prefer system ffmpeg, then imageio-ffmpeg
    which = shutil.which("ffmpeg")
    if which:
        return which
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def mux_audio_h264(video_no_audio: str, source_video: str, output_path: str) -> str:
    """Re-encode to H.264 mp4 and copy audio from source when possible."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        # Fallback: just copy the OpenCV output
        shutil.copy2(video_no_audio, output_path)
        return output_path

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        video_no_audio,
        "-i",
        source_video,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        "-movflags",
        "+faststart",
        output_path,
    ]
    try:
        subprocess.run(
            cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return output_path
    except subprocess.CalledProcessError:
        # Retry without audio
        cmd2 = [
            ffmpeg,
            "-y",
            "-i",
            video_no_audio,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            output_path,
        ]
        subprocess.run(
            cmd2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return output_path


class GazeTracker:
    def __init__(self, model_path: str):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=False,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self._smooth = None

    def close(self):
        self.landmarker.close()

    def process_frame(self, frame_bgr, timestamp_ms: int, opt: ProcessOptions):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        out = frame_bgr.copy()
        yaw = pitch = roll = 0.0
        gaze_yaw = gaze_pitch = 0.0

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            left, right = estimate_gaze_offset(landmarks, w, h, opt.sensitivity)
            left_gaze, left_iris, left_center, left_eye_w = left
            right_gaze, right_iris, right_center, right_eye_w = right

            # Combine iris gaze with a mild forward (up-screen) bias so lasers are visible
            def laser_dir(gaze_xy):
                # Map normalized eye offsets to screen direction; add slight upward default
                return np.array([gaze_xy[0], gaze_xy[1] - 0.35], dtype=np.float64)

            # Head pose
            if result.facial_transformation_matrixes:
                yaw, pitch, roll = pose_from_matrix(result.facial_transformation_matrixes[0])
            else:
                yaw, pitch, roll = head_pose_degrees(landmarks, w, h)

            # Blend head yaw/pitch into gaze direction a bit
            head_dx = np.clip(yaw / 45.0, -1.5, 1.5)
            head_dy = np.clip(-pitch / 45.0, -1.5, 1.5)
            lg = laser_dir(left_gaze) + np.array([head_dx, head_dy]) * 0.45
            rg = laser_dir(right_gaze) + np.array([head_dx, head_dy]) * 0.45

            # Smooth
            state = {
                "lg": lg,
                "rg": rg,
                "li": np.array(left_iris),
                "ri": np.array(right_iris),
                "yaw": yaw,
                "pitch": pitch,
                "roll": roll,
            }
            if self._smooth is None or opt.smooth <= 0:
                self._smooth = state
            else:
                a = float(np.clip(opt.smooth, 0.0, 0.95))
                sm = self._smooth
                self._smooth = {
                    "lg": sm["lg"] * a + lg * (1 - a),
                    "rg": sm["rg"] * a + rg * (1 - a),
                    "li": sm["li"] * a + state["li"] * (1 - a),
                    "ri": sm["ri"] * a + state["ri"] * (1 - a),
                    "yaw": sm["yaw"] * a + yaw * (1 - a),
                    "pitch": sm["pitch"] * a + pitch * (1 - a),
                    "roll": sm["roll"] * a + roll * (1 - a),
                }
            sm = self._smooth
            yaw, pitch, roll = sm["yaw"], sm["pitch"], sm["roll"]
            gaze_yaw = float((sm["lg"][0] + sm["rg"][0]) * 0.5 * 30)
            gaze_pitch = float((sm["lg"][1] + sm["rg"][1]) * 0.5 * 30)

            color = COLOR_MAP.get(opt.laser_color, COLOR_MAP["cyan"])
            base_len = (0.28 + 0.22 * opt.laser_length) * min(w, h)

            if opt.show_laser:
                draw_laser(out, sm["li"], sm["lg"], base_len, color)
                draw_laser(out, sm["ri"], sm["rg"], base_len, color)

            if opt.show_eye_closeup:
                draw_eye_closeup(out, landmarks, w, h)

            if opt.show_dashboard:
                draw_dashboard(out, yaw, pitch, roll, gaze_yaw, gaze_pitch)
        else:
            self._smooth = None
            cv2.putText(
                out,
                "No face detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 80, 255),
                2,
                cv2.LINE_AA,
            )

        return out, {
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "gaze_yaw": gaze_yaw,
            "gaze_pitch": gaze_pitch,
            "face": bool(result.face_landmarks),
        }


def process_video(
    input_path: str,
    output_path: str,
    model_path: str,
    options: ProcessOptions,
    progress_cb=None,
) -> str:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 1e-3:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".avi", prefix="gaze_tmp_")
    os.close(tmp_fd)

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        # Fallback MJPG
        tmp_path2 = tmp_path.replace(".avi", ".mkv")
        os.replace(tmp_path, tmp_path2) if False else None
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))

    tracker = GazeTracker(model_path)
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp_ms = int(frame_idx * 1000.0 / fps)
            annotated, _ = tracker.process_frame(frame, timestamp_ms, options)
            writer.write(annotated)
            frame_idx += 1
            if progress_cb and total > 0:
                progress_cb(min(frame_idx / total, 0.99), f"处理中 {frame_idx}/{total}")
            elif progress_cb and frame_idx % 10 == 0:
                progress_cb(None, f"处理中 第 {frame_idx} 帧")
    finally:
        tracker.close()
        cap.release()
        writer.release()

    if frame_idx == 0:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise RuntimeError("视频没有可读帧")

    if progress_cb:
        progress_cb(0.99, "正在编码 H.264 / 合并音轨…")

    final = mux_audio_h264(tmp_path, input_path, output_path)
    try:
        os.remove(tmp_path)
    except OSError:
        pass
    if progress_cb:
        progress_cb(1.0, "完成")
    return final
