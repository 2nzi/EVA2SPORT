"""
Calibration d'une vidéo entière

- Caméra fixe (cas des clubs amateurs) : on calibre plusieurs images réparties
  dans la vidéo, on écarte les calibrations invraisemblables, puis on garde la
  « médoïde » : celle qui est la plus proche de toutes les autres (en mètres sur
  le terrain). Une seule calibration sert ensuite pour toute la vidéo.
- Caméra mobile (diffusion TV, caméra qui suit le jeu) : une calibration par
  image clé, puis interpolation de l'homographie entre deux images clés.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from .camera import PitchCalibration, image_grid, pitch_disagreement


@dataclass
class CalibrationReport:
    mode: str
    attempted: int = 0
    succeeded: int = 0
    plausible: int = 0
    chosen_frame: Optional[int] = None
    rep_err: Optional[float] = None
    spread_m: Optional[float] = None       # écart médian des autres calibrations à celle retenue
    per_frame: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def calibrate_static_camera(frame_loader: Callable[[int], np.ndarray], frame_indices: List[int],
                            calibrator, verbose: bool = True):
    """
    Calibre une caméra fixe à partir de plusieurs images

    Args:
        frame_loader: fonction index → image BGR
        frame_indices: images à essayer (réparties dans la vidéo)
        calibrator: objet avec ``calibrate(image) -> PitchCalibration | None``

    Returns:
        (calibration ou None, CalibrationReport)
    """
    report = CalibrationReport(mode="static")
    candidates = []
    for idx in frame_indices:
        image = frame_loader(idx)
        report.attempted += 1
        calib = calibrator.calibrate(image)
        entry = {"frame": idx, "ok": calib is not None}
        if calib is not None:
            report.succeeded += 1
            entry["rep_err"] = calib.rep_err
            entry["plausible"] = bool(calib.is_plausible())
            if entry["plausible"]:
                report.plausible += 1
                candidates.append((idx, calib))
        report.per_frame.append(entry)
        if verbose:
            status = ("✅" if entry.get("plausible") else "⚠️ invraisemblable") if calib else "❌"
            err = f" (erreur {calib.rep_err:.1f}px)" if calib is not None and calib.rep_err is not None else ""
            print(f"   📐 Calibration image {idx}: {status}{err}")

    if not candidates:
        return None, report

    h, w = frame_loader(candidates[0][0]).shape[:2]
    grid = image_grid(w, h)
    n = len(candidates)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dist[i, j] = dist[j, i] = pitch_disagreement(candidates[i][1], candidates[j][1], grid)
    best = int(np.argmin(np.where(np.isinf(dist), 1e6, dist).sum(axis=1)))
    idx, calib = candidates[best]
    report.chosen_frame = idx
    report.rep_err = calib.rep_err
    others = [dist[best, j] for j in range(n) if j != best and np.isfinite(dist[best, j])]
    report.spread_m = float(np.median(others)) if others else None
    return calib, report


class CalibrationTrack:
    """Calibration par image pour une caméra mobile (images clés + interpolation)"""

    def __init__(self, keyframes: Dict[int, PitchCalibration], max_gap: int = 50):
        self.keyframes = dict(sorted(keyframes.items()))
        self.indices = np.array(list(self.keyframes.keys()))
        self.max_gap = max_gap

    def __len__(self):
        return len(self.keyframes)

    def homography(self, frame_idx: int) -> Optional[np.ndarray]:
        """Homographie image → terrain pour une image (None si trop loin d'une image clé)"""
        if len(self.indices) == 0:
            return None
        pos = np.searchsorted(self.indices, frame_idx)
        prev_i = self.indices[pos - 1] if pos > 0 else None
        next_i = self.indices[pos] if pos < len(self.indices) else None
        if next_i is not None and next_i == frame_idx:
            return self._norm(self.keyframes[next_i].H_image_to_pitch)
        if prev_i is not None and next_i is not None and next_i - prev_i <= 2 * self.max_gap:
            t = (frame_idx - prev_i) / (next_i - prev_i)
            return (1 - t) * self._norm(self.keyframes[prev_i].H_image_to_pitch) + \
                t * self._norm(self.keyframes[next_i].H_image_to_pitch)
        nearest = min((i for i in (prev_i, next_i) if i is not None), key=lambda i: abs(i - frame_idx))
        if abs(nearest - frame_idx) > self.max_gap:
            return None
        return self._norm(self.keyframes[nearest].H_image_to_pitch)

    @staticmethod
    def _norm(H: np.ndarray) -> np.ndarray:
        return H / np.linalg.norm(H)

    def calibration_at(self, frame_idx: int) -> Optional[PitchCalibration]:
        H = self.homography(frame_idx)
        if H is None:
            return None
        ref = next(iter(self.keyframes.values()))
        return _FixedHomography(H, ref.image_size)


class _FixedHomography(PitchCalibration):
    def __init__(self, H_image_to_pitch: np.ndarray, image_size=None):
        self.H_image_to_pitch = H_image_to_pitch
        self.H_pitch_to_image = np.linalg.inv(H_image_to_pitch)
        # Signe : le centre bas de l'image est devant la caméra
        self.image_size = image_size
        self.source = "interpolated"

    def _front_mask(self, pitch_xy, w):
        return np.ones(len(pitch_xy), dtype=bool) & ~np.isnan(pitch_xy).any(axis=1)


def calibrate_moving_camera(frame_loader: Callable[[int], np.ndarray], frame_indices: List[int],
                            calibrator, max_gap: int = 50, verbose: bool = True):
    """Calibre des images clés pour une caméra qui bouge"""
    report = CalibrationReport(mode="moving")
    keyframes = {}
    for idx in frame_indices:
        report.attempted += 1
        calib = calibrator.calibrate(frame_loader(idx))
        ok = calib is not None and calib.is_plausible()
        report.succeeded += calib is not None
        report.plausible += ok
        report.per_frame.append({"frame": idx, "ok": calib is not None, "plausible": bool(ok),
                                 "rep_err": None if calib is None else calib.rep_err})
        if ok:
            keyframes[idx] = calib
    if verbose:
        print(f"   📐 Caméra mobile: {report.plausible}/{report.attempted} images clés calibrées")
    return (CalibrationTrack(keyframes, max_gap=max_gap) if keyframes else None), report
