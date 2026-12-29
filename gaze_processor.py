"""Gaze tracking video processor using MediaPipe Face Landmarker (multi-face)."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# MediaPipe Face Mesh landmark indices (478 with iris)
R_EYE_OUTER, R_EYE_INNER = 33, 133
R_EYE_TOP, R_EYE_BOTTOM = 159, 145
R_IRIS = [469, 470, 471, 472]
L_EYE_OUTER, L_EYE_INNER = 263, 362
L_EYE_TOP, L_EYE_BOTTOM = 386, 374
L_IRIS = [474, 475, 476, 477]

HEAD_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1),
    ],
    dtype=np.float64,
)
HEAD_LANDMARK_IDS = [1, 152, 263, 33, 291, 61]

# Distinct BGR colors for up to 8 people
PERSON_COLORS = [
    (255, 255, 0),    # cyan
    (255, 0, 255),    # magenta
    (0, 255, 0),      # lime
    (0, 140, 255),    # orange
    (255, 180, 0),    # sky
    (180, 105, 255),  # pink
    (50, 220, 220),   # yellow-green
    (200, 200, 255),  # light red
]

COLOR_MAP = {
    "cyan": (255, 255, 0),
    "magenta": (255, 0, 255),
    "lime": (0, 255, 0),
    "orange": (0, 140, 255),
    "auto": None,  # per-person palette
}

DEFAULT_MAX_FACES = 5


@dataclass
class ProcessOptions:
    sensitivity: float = 1.0
    show_laser: bool = True
    show_dashboard: bool = True
    show_eye_closeup: bool = True
    laser_length: float = 1.0
    laser_color: str = "auto"  # auto = distinct color per person
    smooth: float = 0.35
    max_faces: int = DEFAULT_MAX_FACES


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
    results = []
    for outer, inner, top, bottom, iris_idxs in (
        (L_EYE_OUTER, L_EYE_INNER, L_EYE_TOP, L_EYE_BOTTOM, L_IRIS),
        (R_EYE_OUTER, R_EYE_INNER, R_EYE_TOP, R_EYE_BOTTOM, R_IRIS),
    ):
        center, horiz, vert, *_ = _eye_center_and_axes(
            landmarks, outer, inner, top, bottom, w, h
        )
        iris = np.array(_iris_center(landmarks, iris_idxs, w, h))
        hx = np.linalg.norm(horiz) + 1e-6
        hy = np.linalg.norm(vert) + 1e-6
        offset = iris - center
        nx = float(np.dot(offset, horiz / hx) / (hx * 0.5))
        ny = float(np.dot(offset, vert / hy) / (hy * 0.5))
        nx = float(np.clip(nx * sensitivity, -1.5, 1.5))
        ny = float(np.clip(ny * sensitivity, -1.5, 1.5))
        gaze = np.array([nx, ny], dtype=np.float64)
        results.append((gaze, iris, center, hx))
    return results[0], results[1]


def head_pose_degrees(landmarks, w: int, h: int) -> Tuple[float, float, float]:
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
    m = np.array(matrix_4x4, dtype=np.float64).reshape(4, 4)
    r = m[:3, :3]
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


def face_centroid(landmarks, w: int, h: int) -> np.ndarray:
    # Nose tip + both eye outer corners for a stable center
    pts = [
        _lm_xy(landmarks, 1, w, h),
        _lm_xy(landmarks, 33, w, h),
        _lm_xy(landmarks, 263, w, h),
    ]
    return np.mean(np.array(pts, dtype=np.float64), axis=0)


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


def _get_cjk_font(size: int):
    """Load a Windows CJK font for Chinese labels."""
    try:
        from PIL import ImageFont
    except Exception:
        return None
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arialuni.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    try:
        return ImageFont.load_default()
    except Exception:
        return None


def _put_cjk(frame, text: str, org, color_bgr, font_size: int = 18):
    """Draw Chinese/Unicode text with Pillow; fallback to cv2 ASCII."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        cv2.putText(
            frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_bgr, 2, cv2.LINE_AA
        )
        return
    font = _get_cjk_font(font_size)
    if font is None:
        cv2.putText(
            frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_bgr, 2, cv2.LINE_AA
        )
        return
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    # Pillow wants RGB
    color_rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
    draw.text(org, text, font=font, fill=color_rgb)
    frame[:, :, :] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _cjk_text_size(text: str, font_size: int = 18):
    font = _get_cjk_font(font_size)
    if font is None:
        return _text_size(text, 0.55, 2)[:2]
    try:
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    except Exception:
        return len(text) * font_size, font_size


def draw_person_label(frame, centroid, label: str, color_bgr):
    """Draw 人物N above the face (CJK via Pillow)."""
    x, y = int(centroid[0]), int(centroid[1])
    font_size = max(14, int(min(frame.shape[:2]) * 0.028))
    tw, th = _cjk_text_size(label, font_size)
    px = max(4, x - tw // 2)
    py = max(th + 8, y - 30)
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (px - 4, py - th - 6),
        (px + tw + 4, py + 6),
        (20, 20, 20),
        -1,
    )
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    _put_cjk(frame, label, (px, py - th), color_bgr, font_size)


def crop_eye_pair(clean_frame, landmarks, w, h):
    """Crop both eyes from a clean (pre-laser) frame. Returns BGR image or None."""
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
            boxes.append(clean_frame[y1:y2, x1:x2].copy())
    if not boxes:
        return None
    inset_h = 48
    gap = 4
    crops = []
    for b in boxes:
        aspect = b.shape[1] / max(1, b.shape[0])
        ww = max(8, int(inset_h * aspect))
        crops.append(cv2.resize(b, (ww, inset_h), interpolation=cv2.INTER_LINEAR))
    total_w = sum(c.shape[1] for c in crops) + gap * (len(crops) - 1)
    strip = np.zeros((inset_h, total_w, 3), dtype=np.uint8)
    cx = 0
    for c in crops:
        strip[:, cx : cx + c.shape[1]] = c
        cx += c.shape[1] + gap
    return strip


def draw_multi_eye_closeup(frame, person_crops: List[Tuple[str, np.ndarray, tuple]]):
    """Bottom bar: labeled eye close-ups for each tracked person (from clean crops)."""
    if not person_crops:
        return
    h, w = frame.shape[:2]
    inset_h = max(56, h // 8)
    gap = 10
    label_h = 18
    prepared = []
    for label, strip, color in person_crops:
        if strip is None:
            continue
        aspect = strip.shape[1] / max(1, strip.shape[0])
        ww = int(inset_h * aspect)
        resized = cv2.resize(strip, (ww, inset_h), interpolation=cv2.INTER_LINEAR)
        prepared.append((label, resized, color))
    if not prepared:
        return

    total_w = sum(p[1].shape[1] for p in prepared) + gap * (len(prepared) - 1) + 24
    # If too wide, shrink
    scale = 1.0
    if total_w > w - 20:
        scale = (w - 20) / total_w
        inset_h = max(36, int(inset_h * scale))
        prepared2 = []
        for label, img, color in prepared:
            ww = max(8, int(img.shape[1] * scale))
            prepared2.append(
                (label, cv2.resize(img, (ww, inset_h), interpolation=cv2.INTER_LINEAR), color)
            )
        prepared = prepared2
        total_w = sum(p[1].shape[1] for p in prepared) + gap * (len(prepared) - 1) + 24

    total_w = min(total_w, w - 16)
    x0 = max(8, (w - total_w) // 2)
    y0 = h - inset_h - label_h - 12
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x0 - 8, y0 - 6),
        (x0 + total_w + 8, y0 + inset_h + label_h + 6),
        (15, 15, 15),
        -1,
    )
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    cx = x0
    for label, img, color in prepared:
        ww = min(img.shape[1], x0 + total_w - cx)
        if ww <= 0:
            break
        frame[y0 + label_h : y0 + label_h + inset_h, cx : cx + ww] = img[:, :ww]
        cv2.rectangle(
            frame,
            (cx, y0 + label_h),
            (cx + ww - 1, y0 + label_h + inset_h - 1),
            color,
            1,
        )
        _put_cjk(frame, label, (cx, y0 + 1), color, max(12, label_h - 2))
        cx += ww + gap


def draw_multi_dashboard(frame, people: List[dict]):
    """Compact top-right per-person readout."""
    if not people:
        return
    h, w = frame.shape[:2]
    short = min(w, h)
    margin = max(4, int(round(short * 0.015)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    n = len(people)
    s = float(np.clip(short / 1100.0, 0.42, 0.85))
    thick = 1 if s < 0.7 else 2
    title = f"人数: {n}"
    row_h = int(18 + 14 * s)
    pad = max(6, int(8 * s))
    lines = [title]
    for p in people:
        lines.append(
            f"{p['label']} Y:{p['yaw']:+.0f} P:{p['pitch']:+.0f} G:{p['gaze_yaw']:+.0f}/{p['gaze_pitch']:+.0f}"
        )
    max_tw = max(_text_size(t, s, thick)[0] for t in lines)
    panel_w = max_tw + 2 * pad
    panel_h = pad + len(lines) * row_h + pad
    panel_w = min(panel_w, w - 2 * margin)
    panel_h = min(panel_h, h - 2 * margin)
    x0 = max(0, w - panel_w - margin)
    y0 = margin

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (90, 90, 90), 1)

    font_size = max(12, int(16 * s / 0.55))
    y = y0 + pad
    _put_cjk(frame, title, (x0 + pad, y), (255, 255, 255), font_size)
    for i, p in enumerate(people):
        y += row_h
        text = f"{p['label']} Y:{p['yaw']:+.0f} P:{p['pitch']:+.0f} G:{p['gaze_yaw']:+.0f}/{p['gaze_pitch']:+.0f}"
        _put_cjk(frame, text, (x0 + pad, y), p["color"], max(11, font_size - 1))


def find_ffmpeg() -> Optional[str]:
    which = shutil.which("ffmpeg")
    if which:
        return which
    # Sibling ffmpeg folder (packaged exe layout)
    here = Path(__file__).resolve().parent
    for candidate in (
        here / "ffmpeg" / "ffmpeg.exe",
        here / "ffmpeg.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    # Packaged: next to exe
    try:
        import sys as _sys

        exe_dir = Path(_sys.executable).resolve().parent
        for c in (exe_dir / "ffmpeg" / "ffmpeg.exe", exe_dir / "ffmpeg.exe"):
            if c.is_file():
                return str(c)
    except Exception:
        pass
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def sys_executable_dir():
    import sys

    return str(Path(sys.executable).resolve().parent)


def mux_audio_h264(video_no_audio: str, source_video: str, output_path: str) -> str:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        shutil.copy2(video_no_audio, output_path)
        return output_path

    cmd = [
        ffmpeg, "-y",
        "-i", video_no_audio,
        "-i", source_video,
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-shortest",
        "-movflags", "+faststart",
        output_path,
    ]
    try:
        subprocess.run(
            cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return output_path
    except subprocess.CalledProcessError:
        cmd2 = [
            ffmpeg, "-y",
            "-i", video_no_audio,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_path,
        ]
        subprocess.run(
            cmd2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return output_path


class GazeTracker:
    """Multi-face gaze tracker with stable person labels across frames."""

    def __init__(self, model_path: str, max_faces: int = DEFAULT_MAX_FACES):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        self.max_faces = max(1, min(int(max_faces), 8))
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self.max_faces,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=False,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        # track_id -> smooth state
        self._smooth: Dict[int, dict] = {}
        # track_id -> last centroid
        self._centroids: Dict[int, np.ndarray] = {}
        self._next_id = 1
        # How many frames a track can be missing before recycle
        self._missed: Dict[int, int] = {}
        self._max_miss = 15

    def close(self):
        self.landmarker.close()

    def _match_tracks(self, detections: List[np.ndarray], frame_diag: float):
        """Greedy nearest-centroid matching. Returns list of track_ids aligned with detections."""
        thresh = max(40.0, frame_diag * 0.12)
        used_tracks = set()
        assigned = [-1] * len(detections)
        # Build distance matrix
        track_ids = list(self._centroids.keys())
        for di, det in enumerate(detections):
            best_id = -1
            best_dist = thresh
            for tid in track_ids:
                if tid in used_tracks:
                    continue
                d = float(np.linalg.norm(det - self._centroids[tid]))
                if d < best_dist:
                    best_dist = d
                    best_id = tid
            if best_id >= 0:
                assigned[di] = best_id
                used_tracks.add(best_id)

        # New tracks for unmatched detections
        for di, tid in enumerate(assigned):
            if tid < 0:
                new_id = self._next_id
                self._next_id += 1
                assigned[di] = new_id

        # Mark missed tracks
        present = set(assigned)
        for tid in list(self._centroids.keys()):
            if tid not in present:
                self._missed[tid] = self._missed.get(tid, 0) + 1
                if self._missed[tid] > self._max_miss:
                    self._centroids.pop(tid, None)
                    self._smooth.pop(tid, None)
                    self._missed.pop(tid, None)
            else:
                self._missed[tid] = 0
        return assigned

    def process_frame(self, frame_bgr, timestamp_ms: int, opt: ProcessOptions):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        clean = frame_bgr  # eyes cropped from this before overlays
        out = frame_bgr.copy()
        people_info = []
        eye_crops = []

        face_lms = result.face_landmarks or []
        matrices = result.facial_transformation_matrixes or []

        if face_lms:
            centroids = [face_centroid(lm, w, h) for lm in face_lms]
            frame_diag = math.hypot(w, h)
            track_ids = self._match_tracks(centroids, frame_diag)

            base_len = (0.28 + 0.22 * opt.laser_length) * min(w, h)
            fixed_color = COLOR_MAP.get(opt.laser_color)
            use_auto = fixed_color is None or opt.laser_color == "auto"

            # First pass: crop eyes from clean frame
            for i, landmarks in enumerate(face_lms):
                tid = track_ids[i]
                display = f"人物{tid}"
                strip = crop_eye_pair(clean, landmarks, w, h) if opt.show_eye_closeup else None
                color = (
                    PERSON_COLORS[(tid - 1) % len(PERSON_COLORS)]
                    if use_auto
                    else fixed_color
                )
                if strip is not None:
                    eye_crops.append((display, strip, color))

            # Second pass: gaze + lasers + labels
            for i, landmarks in enumerate(face_lms):
                tid = track_ids[i]
                display = f"人物{tid}"
                color = (
                    PERSON_COLORS[(tid - 1) % len(PERSON_COLORS)]
                    if use_auto
                    else fixed_color
                )
                left, right = estimate_gaze_offset(landmarks, w, h, opt.sensitivity)
                left_gaze, left_iris, left_center, left_eye_w = left
                right_gaze, right_iris, right_center, right_eye_w = right

                def laser_dir(gaze_xy):
                    return np.array([gaze_xy[0], gaze_xy[1] - 0.35], dtype=np.float64)

                if i < len(matrices) and matrices[i] is not None:
                    yaw, pitch, roll = pose_from_matrix(matrices[i])
                else:
                    yaw, pitch, roll = head_pose_degrees(landmarks, w, h)

                head_dx = np.clip(yaw / 45.0, -1.5, 1.5)
                head_dy = np.clip(-pitch / 45.0, -1.5, 1.5)
                lg = laser_dir(left_gaze) + np.array([head_dx, head_dy]) * 0.45
                rg = laser_dir(right_gaze) + np.array([head_dx, head_dy]) * 0.45

                state = {
                    "lg": lg,
                    "rg": rg,
                    "li": np.array(left_iris),
                    "ri": np.array(right_iris),
                    "yaw": yaw,
                    "pitch": pitch,
                    "roll": roll,
                }
                if tid not in self._smooth or opt.smooth <= 0:
                    self._smooth[tid] = state
                else:
                    a = float(np.clip(opt.smooth, 0.0, 0.95))
                    sm = self._smooth[tid]
                    self._smooth[tid] = {
                        "lg": sm["lg"] * a + lg * (1 - a),
                        "rg": sm["rg"] * a + rg * (1 - a),
                        "li": sm["li"] * a + state["li"] * (1 - a),
                        "ri": sm["ri"] * a + state["ri"] * (1 - a),
                        "yaw": sm["yaw"] * a + yaw * (1 - a),
                        "pitch": sm["pitch"] * a + pitch * (1 - a),
                        "roll": sm["roll"] * a + roll * (1 - a),
                    }
                sm = self._smooth[tid]
                yaw, pitch, roll = sm["yaw"], sm["pitch"], sm["roll"]
                gaze_yaw = float((sm["lg"][0] + sm["rg"][0]) * 0.5 * 30)
                gaze_pitch = float((sm["lg"][1] + sm["rg"][1]) * 0.5 * 30)

                self._centroids[tid] = centroids[i]

                if opt.show_laser:
                    draw_laser(out, sm["li"], sm["lg"], base_len, color)
                    draw_laser(out, sm["ri"], sm["rg"], base_len, color)

                draw_person_label(out, centroids[i], display, color)

                people_info.append(
                    {
                        "id": tid,
                        "label": display,
                        "yaw": yaw,
                        "pitch": pitch,
                        "roll": roll,
                        "gaze_yaw": gaze_yaw,
                        "gaze_pitch": gaze_pitch,
                        "color": color,
                    }
                )

            # Sort dashboard by id for stability
            people_info.sort(key=lambda p: p["id"])
            eye_crops.sort(key=lambda t: t[0])

            if opt.show_eye_closeup:
                draw_multi_eye_closeup(out, eye_crops)
            if opt.show_dashboard:
                draw_multi_dashboard(out, people_info)
        else:
            # No faces this frame — age out tracks gradually via miss counter in match
            for tid in list(self._centroids.keys()):
                self._missed[tid] = self._missed.get(tid, 0) + 1
                if self._missed[tid] > self._max_miss:
                    self._centroids.pop(tid, None)
                    self._smooth.pop(tid, None)
                    self._missed.pop(tid, None)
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
            "faces": len(people_info),
            "people": people_info,
            "face": len(people_info) > 0,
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
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))

    max_faces = max(1, min(int(getattr(options, "max_faces", DEFAULT_MAX_FACES)), 8))
    tracker = GazeTracker(model_path, max_faces=max_faces)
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
