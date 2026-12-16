"""
Export des données de tracking (format décrit dans docs/OUTPUT_FORMAT.md)

- ``tracking.jsonl``   : une ligne JSON par image, compatible avec le format
                         SkillCorner Open Data (``*_tracking_extrapolated.jsonl``)
- ``match_data.json``  : métadonnées (terrain, équipes, joueurs, calibration, traitement)
- ``tracking.csv``     : le même contenu en tableau (une ligne par joueur et par image)
- ``metrics_players.csv``: métriques physiques par joueur (docs/METRICS.md)
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..metrics.physical import player_metrics

FORMAT_VERSION = "1.0"


@dataclass
class PlayerTrack:
    player_id: int
    frames: np.ndarray                 # index d'image (à ``fps``)
    xy: np.ndarray                     # (N, 2) mètres, NaN si inconnu
    is_detected: np.ndarray            # (N,) bool
    team_id: Optional[int] = None
    role: str = "player"
    jersey_color: Optional[str] = None
    source_track_ids: List[int] = field(default_factory=list)
    image_xy: Optional[Dict[int, tuple]] = None   # frame → (u, v) pixels du point au sol


def format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds - 3600 * h - 60 * m
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _r(v, nd=2):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), nd)


def export_tracking(out_dir: Path, players: List[PlayerTrack], n_frames: int, fps: float,
                    start_seconds: float = 0.0, period: int = 1,
                    corners_by_frame: Optional[Dict[int, dict]] = None,
                    match_meta: Optional[dict] = None) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    # Index frame → données joueurs
    per_frame: Dict[int, list] = {f: [] for f in range(n_frames)}
    for p in players:
        for f, (x, y), det in zip(p.frames, p.xy, p.is_detected):
            if 0 <= f < n_frames:
                per_frame[int(f)].append((p, x, y, bool(det)))

    # 1. tracking.jsonl (format SkillCorner)
    path = out_dir / "tracking.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for f in range(n_frames):
            record = {
                "frame": f,
                "timestamp": format_timestamp(start_seconds + f / fps),
                "period": period,
                "ball_data": {"x": None, "y": None, "z": None, "is_detected": None},
                "possession": {"player_id": None, "group": None},
                "image_corners_projection": (corners_by_frame or {}).get(f),
                "player_data": [
                    {"x": _r(x), "y": _r(y), "player_id": p.player_id, "is_detected": det}
                    for p, x, y, det in per_frame[f]
                ],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    paths["tracking_jsonl"] = path

    # 2. tracking.csv
    path = out_dir / "tracking.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "timestamp", "period", "player_id", "team_id", "role",
                    "x", "y", "is_detected", "image_u", "image_v"])
        for f in range(n_frames):
            for p, x, y, det in per_frame[f]:
                uv = (p.image_xy or {}).get(f, (None, None))
                w.writerow([f, format_timestamp(start_seconds + f / fps), period, p.player_id,
                            p.team_id, p.role, _r(x), _r(y), int(det), _r(uv[0], 1), _r(uv[1], 1)])
    paths["tracking_csv"] = path

    # 3. Métriques physiques
    metrics = {}
    for p in players:
        ok = ~np.isnan(p.xy).any(axis=1)
        if ok.sum() >= 2:
            metrics[p.player_id] = player_metrics(p.frames[ok], p.xy[ok], p.is_detected[ok], fps)
    if metrics:
        path = out_dir / "metrics_players.csv"
        keys = list(next(iter(metrics.values())).keys())
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["player_id", "team_id", "role"] + keys)
            for p in players:
                if p.player_id in metrics:
                    w.writerow([p.player_id, p.team_id, p.role] + [metrics[p.player_id][k] for k in keys])
        paths["metrics_csv"] = path

    # 4. match_data.json
    meta = dict(match_meta or {})
    meta.update({
        "format": "eva2sport-tracking",
        "format_version": FORMAT_VERSION,
        "compatible_with": "SkillCorner Open Data tracking_extrapolated.jsonl",
        "fps": fps,
        "n_frames": n_frames,
        "start_seconds": start_seconds,
        "period": period,
        "players": [
            {
                "player_id": p.player_id,
                "trackable_object": p.player_id,
                "team_id": p.team_id,
                "role": p.role,
                "jersey_color": p.jersey_color,
                "start_frame": int(p.frames[0]) if len(p.frames) else None,
                "end_frame": int(p.frames[-1]) if len(p.frames) else None,
                "n_frames": int(len(p.frames)),
                "n_frames_detected": int(np.sum(p.is_detected)),
                "source_track_ids": [int(t) for t in p.source_track_ids],
                "metrics": metrics.get(p.player_id),
            }
            for p in players
        ],
    })
    path = out_dir / "match_data.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False, default=_json_default)
    paths["match_data"] = path
    return paths
