"""
Post-traitement des trajectoires (tout est documenté dans docs/OUTPUT_FORMAT.md)

1. ``foot_point``      : point au sol d'un joueur = bas de son masque SAM2
2. ``stitch_tracklets``: raccorde les morceaux de trajectoire d'un même joueur
                         (joueur perdu longtemps, sorti du champ...) avec une
                         contrainte physique de vitesse sur le terrain
3. ``smooth_and_fill`` : lissage Savitzky-Golay + interpolation des trous courts
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Point au sol
# ---------------------------------------------------------------------------

def foot_point(mask: np.ndarray, bottom_fraction: float = 0.1) -> Optional[Tuple[float, float]]:
    """
    Point au sol d'un joueur dans l'image

    x = médiane des pixels du bas du masque (les 10% inférieurs, les pieds)
    y = point le plus bas du masque
    Plus robuste que le bas de la boîte englobante (bras tendu, ballon, ombre).
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    y_max, y_min = ys.max(), ys.min()
    cut = y_max - max(1.0, bottom_fraction * (y_max - y_min))
    sel = ys >= cut
    return float(np.median(xs[sel])), float(y_max)


# ---------------------------------------------------------------------------
# Trajectoires
# ---------------------------------------------------------------------------

@dataclass
class Tracklet:
    """Trajectoire d'un objet suivi (un ID SAM2)"""
    track_id: int
    frames: List[int] = field(default_factory=list)
    image_xy: List[Tuple[float, float]] = field(default_factory=list)
    pitch_xy: List[Tuple[float, float]] = field(default_factory=list)   # NaN si hors calibration
    bbox: List[Tuple[float, float, float, float]] = field(default_factory=list)
    scores: List[Optional[float]] = field(default_factory=list)
    team: Optional[int] = None
    role: Optional[str] = None

    @property
    def start(self) -> int:
        return self.frames[0]

    @property
    def end(self) -> int:
        return self.frames[-1]

    def first_pitch(self, n: int = 3) -> Optional[np.ndarray]:
        p = np.array(self.pitch_xy[:n], dtype=float)
        p = p[~np.isnan(p).any(axis=1)] if len(p) else p
        return p.mean(axis=0) if len(p) else None

    def last_pitch(self, n: int = 3) -> Optional[np.ndarray]:
        p = np.array(self.pitch_xy[-n:], dtype=float)
        p = p[~np.isnan(p).any(axis=1)] if len(p) else p
        return p.mean(axis=0) if len(p) else None

    def on_pitch_ratio(self, half_length: float, half_width: float, margin: float) -> float:
        p = np.array(self.pitch_xy, dtype=float)
        if len(p) == 0:
            return 0.0
        ok = ~np.isnan(p).any(axis=1)
        ok &= (np.abs(p[:, 0]) <= half_length + margin) & (np.abs(p[:, 1]) <= half_width + margin)
        return float(ok.mean())


def stitch_tracklets(tracklets: Dict[int, Tracklet], fps: float, max_gap_s: float = 10.0,
                     max_speed: float = 7.0, slack_m: float = 2.0) -> Dict[int, List[int]]:
    """
    Raccorde les morceaux de trajectoire d'un même joueur

    Un morceau B peut prolonger un morceau A si :
      - B commence après la fin de A, au plus ``max_gap_s`` secondes plus tard
      - même équipe (si connue)
      - la distance sur le terrain entre la fin de A et le début de B est
        franchissable : distance <= max_speed × durée du trou + slack_m
    Les raccords sont choisis du plus probable au moins probable (coût = distance
    rapportée à la distance maximale possible), chaque morceau ayant au plus un
    prédécesseur et un successeur.

    Returns:
        chaînes : id du premier morceau → liste ordonnée des ids raccordés
    """
    ids = sorted(tracklets, key=lambda i: tracklets[i].start)
    pairs = []
    for a in ids:
        ta = tracklets[a]
        end_pos = ta.last_pitch()
        if end_pos is None:
            continue
        for b in ids:
            tb = tracklets[b]
            gap = (tb.start - ta.end) / fps
            if gap <= 0 or gap > max_gap_s:
                continue
            if ta.team is not None and tb.team is not None and ta.team != tb.team:
                continue
            if (ta.role == "other") != (tb.role == "other"):
                continue
            start_pos = tb.first_pitch()
            if start_pos is None:
                continue
            reach = max_speed * gap + slack_m
            dist = float(np.linalg.norm(start_pos - end_pos))
            if dist <= reach:
                pairs.append((dist / reach + 0.05 * gap, a, b))
    pairs.sort()
    succ, pred = {}, {}
    for _, a, b in pairs:
        if a in succ or b in pred:
            continue
        succ[a], pred[b] = b, a
    chains = {}
    for i in ids:
        if i in pred:
            continue
        chain = [i]
        while chain[-1] in succ:
            chain.append(succ[chain[-1]])
        chains[i] = chain
    return chains


def merge_chain(tracklets: Dict[int, Tracklet], chain: List[int]) -> Tracklet:
    first = tracklets[chain[0]]
    merged = Tracklet(track_id=first.track_id, team=first.team, role=first.role)
    for tid in chain:
        t = tracklets[tid]
        merged.frames += t.frames
        merged.image_xy += t.image_xy
        merged.pitch_xy += t.pitch_xy
        merged.bbox += t.bbox
        merged.scores += t.scores
        merged.team = merged.team if merged.team is not None else t.team
    return merged


# ---------------------------------------------------------------------------
# Lissage
# ---------------------------------------------------------------------------

def smooth_and_fill(frames: List[int], xy: np.ndarray, fps: float, smooth_window_s: float = 0.7,
                    max_fill_s: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Lisse une trajectoire et comble les petits trous

    - Lissage Savitzky-Golay (polynôme d'ordre 2 sur une fenêtre de ``smooth_window_s``)
      appliqué à chaque segment continu d'observations
    - Les trous de moins de ``max_fill_s`` secondes sont comblés par interpolation
      linéaire (``is_detected = False``), les plus longs restent vides

    Returns:
        (frames, xy (N, 2), is_detected (N,))
    """
    from scipy.signal import savgol_filter

    frames = np.asarray(frames)
    xy = np.asarray(xy, dtype=float)
    order = np.argsort(frames)
    frames, xy = frames[order], xy[order]
    valid = ~np.isnan(xy).any(axis=1)
    frames, xy = frames[valid], xy[valid]
    if len(frames) == 0:
        return frames, xy, np.zeros(0, dtype=bool)

    window = max(3, int(round(smooth_window_s * fps)) | 1)
    max_fill = int(round(max_fill_s * fps))

    # Segments continus (trou <= 1 frame)
    breaks = np.where(np.diff(frames) > 1)[0] + 1
    segments = np.split(np.arange(len(frames)), breaks)
    smoothed = xy.copy()
    for seg in segments:
        if len(seg) >= window:
            for d in range(2):
                smoothed[seg, d] = savgol_filter(xy[seg, d], window, 2)

    out_f, out_xy, out_det = [], [], []
    for i, f in enumerate(frames):
        if i > 0:
            gap = f - frames[i - 1]
            if 1 < gap <= max_fill + 1:
                for g in range(1, gap):
                    t = g / gap
                    out_f.append(frames[i - 1] + g)
                    out_xy.append((1 - t) * smoothed[i - 1] + t * smoothed[i])
                    out_det.append(False)
        out_f.append(f)
        out_xy.append(smoothed[i])
        out_det.append(True)
    return np.array(out_f), np.array(out_xy), np.array(out_det, dtype=bool)
