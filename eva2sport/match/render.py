"""
Vidéo de contrôle : ellipses + numéros sur l'image, mini-carte du terrain

Elle sert à vérifier d'un coup d'œil que les identités et la calibration
tiennent sur toute la vidéo.
"""

import subprocess
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .export import PlayerTrack

TEAM_BGR = {1: (60, 60, 230), 2: (230, 160, 40), None: (200, 200, 200)}
OTHER_BGR = (40, 220, 240)


def _color(p: PlayerTrack):
    return OTHER_BGR if p.role != "player" else TEAM_BGR.get(p.team_id, TEAM_BGR[None])


def draw_pitch(length: float, width: float, scale: float = 4.0, pad: int = 10) -> np.ndarray:
    w, h = int(length * scale) + 2 * pad, int(width * scale) + 2 * pad
    img = np.full((h, w, 3), (60, 130, 60), np.uint8)
    to = lambda x, y: (int(pad + (x + length / 2) * scale), int(pad + (y + width / 2) * scale))
    white = (235, 235, 235)
    cv2.rectangle(img, to(-length / 2, -width / 2), to(length / 2, width / 2), white, 1)
    cv2.line(img, to(0, -width / 2), to(0, width / 2), white, 1)
    cv2.circle(img, to(0, 0), int(9.15 * scale), white, 1)
    for s in (-1, 1):
        x0 = s * length / 2
        cv2.rectangle(img, to(x0, -20.16), to(x0 - s * 16.5, 20.16), white, 1)
        cv2.rectangle(img, to(x0, -9.16), to(x0 - s * 5.5, 9.16), white, 1)
    return img


def render_tracking_video(frames_dir: Path, players: List[PlayerTrack], out_path: Path, fps: float,
                          pitch_length: float = 105.0, pitch_width: float = 68.0,
                          calibration=None, max_width: int = 1920) -> Optional[Path]:
    """``calibration`` : une calibration fixe, ou une fonction image → calibration (caméra mobile)"""
    frames = sorted(Path(frames_dir).glob("*.jpg"), key=lambda p: int(p.stem))
    if not frames:
        return None
    first = cv2.imread(str(frames[0]))
    H, W = first.shape[:2]
    scale = min(1.0, max_width / W)
    out_w, out_h = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2

    # Index image → (joueur, pos image, pos terrain, détecté)
    by_frame = {}
    for p in players:
        for f, xy, det in zip(p.frames, p.xy, p.is_detected):
            uv = p.image_xy.get(int(f)) if p.image_xy else None
            by_frame.setdefault(int(f), []).append((p, uv, xy, det))

    pitch = draw_pitch(pitch_length, pitch_width)
    mm_scale = min(0.35 * out_w / pitch.shape[1], 1.5)
    pitch = cv2.resize(pitch, None, fx=mm_scale, fy=mm_scale)
    ph, pw = pitch.shape[:2]
    to_mm = lambda x, y: (int((10 + (x + pitch_length / 2) * 4) * mm_scale),
                          int((10 + (y + pitch_width / 2) * 4) * mm_scale))

    # Lignes du terrain projetées dans l'image (contrôle de calibration)
    L, Wd = pitch_length / 2, pitch_width / 2
    segs = [((-L, -Wd), (L, -Wd)), ((L, -Wd), (L, Wd)), ((L, Wd), (-L, Wd)), ((-L, Wd), (-L, -Wd)),
            ((0, -Wd), (0, Wd))]
    for s in (-1, 1):
        x0, x1 = s * L, s * (L - 16.5)
        segs += [((x0, -20.16), (x1, -20.16)), ((x1, -20.16), (x1, 20.16)), ((x1, 20.16), (x0, 20.16))]
    seg_pts = [np.linspace(a, b, 40) for a, b in segs]
    circle = np.stack([9.15 * np.cos(np.linspace(0, 2 * np.pi, 60)),
                       9.15 * np.sin(np.linspace(0, 2 * np.pi, 60))], axis=1)
    seg_pts.append(circle)
    if calibration is not None and not callable(calibration):
        static = calibration
        calibration = lambda _f: static

    def pitch_lines(frame_idx):
        cal = calibration(frame_idx) if calibration is not None else None
        return [] if cal is None else [cal.pitch_to_image(p) for p in seg_pts]

    out_path = Path(out_path)
    try:
        from .hardware import ffmpeg_exe
        ffmpeg = ffmpeg_exe()
    except RuntimeError:
        ffmpeg = None
    if ffmpeg:
        proc = subprocess.Popen(
            [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out_path)],
            stdin=subprocess.PIPE)
        write = lambda img: proc.stdin.write(img.tobytes())
    else:
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
        write = vw.write

    for i, fp in enumerate(frames):
        img = cv2.imread(str(fp))
        for poly in pitch_lines(i):
            ok = ~np.isnan(poly).any(axis=1)
            pts = poly[ok]
            if len(pts) > 1 and np.abs(pts).max() < 1e5:
                cv2.polylines(img, [pts.astype(np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)
        img = cv2.resize(img, (out_w, out_h)) if scale != 1.0 else img[:out_h, :out_w]
        mm = pitch.copy()
        for p, uv, xy, det in by_frame.get(i, []):
            c = _color(p)
            if uv is not None:
                u, v = int(uv[0] * scale), int(uv[1] * scale)
                cv2.ellipse(img, (u, v), (14, 5), 0, 0, 360, c, 2, cv2.LINE_AA)
                cv2.putText(img, str(p.player_id), (u - 8, v + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, str(p.player_id), (u - 8, v + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            c, 1, cv2.LINE_AA)
            if not np.isnan(xy).any():
                q = to_mm(*xy)
                cv2.circle(mm, q, 4, c, -1 if det else 1, cv2.LINE_AA)
                cv2.putText(mm, str(p.player_id), (q[0] + 4, q[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                            (255, 255, 255), 1, cv2.LINE_AA)
        y0, x0 = out_h - ph - 10, (out_w - pw) // 2
        if y0 > 0:
            img[y0:y0 + ph, x0:x0 + pw] = cv2.addWeighted(img[y0:y0 + ph, x0:x0 + pw], 0.2, mm, 0.8, 0)
        cv2.putText(img, f"{i / fps:6.1f}s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        write(img)

    if ffmpeg:
        proc.stdin.close()
        proc.wait()
    else:
        vw.release()
    return out_path
