"""
Métriques physiques par joueur — calculs ouverts et documentés (docs/METRICS.md)

Entrée : positions lissées sur le terrain (mètres) à fréquence fixe (fps).

- Distance : somme des déplacements entre deux images consécutives. Un pas dont
  la vitesse dépasse ``max_speed`` (12 m/s ≈ 43 km/h, au-delà du record humain)
  est considéré comme une erreur de mesure et ignoré.
- Vitesse instantanée : distance du pas / durée du pas, lissée sur
  ``speed_window_s`` (moyenne glissante centrée).
- Distance par zone de vitesse : chaque pas est attribué à la zone de sa vitesse.
- Vitesse max : maximum de la vitesse lissée ; PSV-99 : 99e centile (moins
  sensible à un pic isolé, indicateur utilisé par SkillCorner).
- Sprints : épisodes d'au moins ``min_sprint_s`` secondes au-dessus de 25 km/h.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

# Zones de vitesse (km/h) — seuils usuels, modifiables
SPEED_BANDS_KMH: List[Tuple[str, float, float]] = [
    ("marche", 0.0, 7.0),
    ("footing", 7.0, 15.0),
    ("course", 15.0, 20.0),
    ("haute_intensite", 20.0, 25.0),
    ("sprint", 25.0, float("inf")),
]


def step_speeds(frames: np.ndarray, xy: np.ndarray, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    """Distances (m) et vitesses (m/s) entre images consécutives (pas de pas sur un trou)"""
    frames = np.asarray(frames)
    xy = np.asarray(xy, dtype=float)
    if len(frames) < 2:
        return np.zeros(0), np.zeros(0)
    consecutive = np.diff(frames) == 1
    d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    d = np.where(consecutive, d, np.nan)
    return d, d * fps


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(x) == 0:
        return x
    s = np.convolve(np.nan_to_num(x), np.ones(window), mode="same")
    n = np.convolve((~np.isnan(x)).astype(float), np.ones(window), mode="same")
    out = s / np.where(n == 0, np.nan, n)
    out[np.isnan(x)] = np.nan
    return out


def player_metrics(frames: Sequence[int], xy: np.ndarray, is_detected: Sequence[bool], fps: float,
                   max_speed: float = 12.0, speed_window_s: float = 0.5,
                   min_sprint_s: float = 1.0) -> Dict[str, float]:
    frames = np.asarray(frames)
    is_detected = np.asarray(is_detected, dtype=bool)
    d, v = step_speeds(frames, xy, fps)
    valid = ~np.isnan(v) & (v <= max_speed)
    d_ok = np.where(valid, d, 0.0)
    v_ok = np.where(valid, v, np.nan)
    v_smooth = rolling_mean(v_ok, max(1, int(round(speed_window_s * fps))))
    v_kmh = v_smooth * 3.6

    out = {
        "temps_suivi_s": round(len(frames) / fps, 1),
        "part_detecte": round(float(is_detected.mean()), 3) if len(is_detected) else 0.0,
        "distance_m": round(float(d_ok.sum()), 1),
        "pas_aberrants_ignores": int((~np.isnan(v) & (v > max_speed)).sum()),
    }
    minutes = len(frames) / fps / 60
    out["distance_par_min_m"] = round(out["distance_m"] / minutes, 1) if minutes > 0 else 0.0
    for name, lo, hi in SPEED_BANDS_KMH:
        sel = valid & (v_kmh >= lo) & (v_kmh < hi)
        out[f"distance_{name}_m"] = round(float(d_ok[sel].sum()), 1)
    finite = v_kmh[~np.isnan(v_kmh)]
    out["vitesse_max_kmh"] = round(float(finite.max()), 1) if len(finite) else 0.0
    out["psv99_kmh"] = round(float(np.percentile(finite, 99)), 1) if len(finite) else 0.0

    # Sprints : épisodes continus au-dessus du seuil sprint
    sprint_lo = SPEED_BANDS_KMH[-1][1]
    above = np.nan_to_num(v_kmh) >= sprint_lo
    n_sprints, run = 0, 0
    for a in np.append(above, False):
        if a:
            run += 1
        else:
            if run / fps >= min_sprint_s:
                n_sprints += 1
            run = 0
    out["nb_sprints"] = n_sprints
    return out
