"""
Pipeline match : vidéo → fichier de tracking (format SkillCorner) + métriques

    eva2sport run ma_video.mp4 --out outputs/ma_video

Étapes
------
1. Extraction des images à ``fps`` (10 par défaut, comme SkillCorner)
2. Calibration du terrain : fichier fourni, ou automatique avec PnLCalib
3. Tracking des joueurs : YOLO détecte, SAM2 suit (identité conservée), seules
   les personnes sur le terrain sont retenues grâce à la calibration
4. Projection du point au sol de chaque joueur sur le terrain (mètres)
5. Raccord des morceaux de trajectoire, lissage, petits trous comblés
6. Export : tracking.jsonl, tracking.csv, match_data.json, metrics_players.csv
   (+ vidéo de contrôle)
"""

import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from ..calibration.camera import PITCH_LENGTH, PITCH_WIDTH, PitchCalibration, load_calibration
from .export import PlayerTrack, export_tracking
from .hardware import ffmpeg_exe, gpu_profile
from .postprocess import Tracklet, foot_point, merge_chain, smooth_and_fill, stitch_tracklets


@dataclass
class MatchConfig:
    video: str
    out_dir: str
    # Temps
    fps: float = 10.0
    start: float = 0.0
    duration: Optional[float] = None
    period: int = 1
    # Calibration
    calibration: Optional[str] = None          # fichier JSON (cam_params ou points)
    camera: str = "static"                     # 'static', 'moving' ou 'none'
    calib_samples: int = 12                    # caméra fixe : images essayées
    calib_every_s: float = 0.5                 # caméra mobile : intervalle des images clés
    detect_cuts: Optional[bool] = None         # changements de plan (défaut : si caméra mobile)
    pnlcalib_weights: Sequence[str] = ("SV_kp", "SV_lines")
    pitch_length: float = PITCH_LENGTH
    pitch_width: float = PITCH_WIDTH
    pitch_margin: float = 3.0                  # tolérance autour des lignes (m)
    # Tracking
    tracker: str = "sam2"                      # 'sam2' (YOLO + SAM2 par blocs) ou 'sam3'
    sam3_version: str = "sam3.1"               # 'sam3' ou 'sam3.1' (multi-objets plus rapide)
    sam3_prompt: str = "soccer player"
    sam2_model: Optional[str] = None           # défaut : selon la mémoire du GPU (hardware.py)
    chunk_size: int = 40
    detector_weights: str = "yolo11m.pt"
    detector_confidence: float = 0.35
    detector_image_size: int = 1280
    ignore_regions: Optional[List[List[float]]] = None
    # Post-traitement
    min_track_s: float = 1.0
    min_on_pitch_ratio: float = 0.5
    stitch_max_gap_s: float = 10.0
    stitch_max_speed: float = 7.0
    smooth_window_s: float = 0.7
    max_fill_s: float = 1.0
    # Sorties
    render_video: bool = True
    save_masks: bool = False
    keep_frames: bool = False
    reuse_tracking: bool = False               # repartir de tracklets_raw.json (sans SAM2)
    device: Optional[str] = None


def video_info(path: str) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"❌ Vidéo illisible: {path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    info["duration_s"] = info["frame_count"] / info["fps"] if info["fps"] else None
    return info


def extract_frames(video: str, frames_dir: Path, fps: float, start: float = 0.0,
                   duration: Optional[float] = None) -> List[Path]:
    """Extrait les images à fréquence fixe avec ffmpeg (00000.jpg, 00001.jpg...)"""
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.jpg"):
        old.unlink()
    cmd = [ffmpeg_exe(), "-v", "error", "-y"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vf", f"fps={fps}", "-q:v", "3", "-start_number", "0", str(frames_dir / "%05d.jpg")]
    subprocess.run(cmd, check=True)
    frames = sorted(frames_dir.glob("*.jpg"), key=lambda p: int(p.stem))
    if not frames:
        raise RuntimeError("❌ Aucune image extraite (start/duration hors de la vidéo ?)")
    return frames


class MatchPipeline:
    def __init__(self, config: MatchConfig):
        self.cfg = config
        self.out_dir = Path(config.out_dir)
        self.frames_dir = self.out_dir / "frames"
        self.timings: Dict[str, float] = {}
        self.calibration: Optional[PitchCalibration] = None
        self.calibration_track = None
        self.calibration_report: Optional[dict] = None
        self.shot_cuts: List[int] = []

    # ------------------------------------------------------------------ utils

    def _tick(self, name: str, t0: float):
        self.timings[name] = round(time.time() - t0, 1)
        print(f"   ⏱️  {name}: {self.timings[name]}s")

    def _device(self) -> str:
        import torch
        return self.cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")

    def calibration_at(self, frame_idx: int) -> Optional[PitchCalibration]:
        if self.calibration_track is not None:
            return self.calibration_track.calibration_at(frame_idx)
        return self.calibration

    # -------------------------------------------------------------- étapes

    def calibrate(self, frames: List[Path]) -> None:
        cfg = self.cfg
        if cfg.calibration:
            if cfg.camera == "moving":
                print("⚠️  --calib donne une calibration fixe : elle ne suit pas une caméra qui bouge. "
                      "Retirez --calib pour la calibration automatique image par image.")
            self.calibration = load_calibration(cfg.calibration)
            self.calibration_report = {"mode": "file", "source": cfg.calibration,
                                       "rep_err": self.calibration.rep_err}
            print(f"📐 Calibration chargée: {cfg.calibration} (erreur {self.calibration.rep_err})")
            return
        if cfg.camera == "none":
            print("📐 Pas de calibration : positions en pixels uniquement")
            self.calibration_report = {"mode": "none"}
            return

        from ..calibration.pnlcalib import PnLCalibrator
        from ..calibration.video import calibrate_moving_camera, calibrate_static_camera

        calibrator = PnLCalibrator(device=self._device(), kp_weights=cfg.pnlcalib_weights[0],
                                   line_weights=cfg.pnlcalib_weights[1])
        loader = lambda i: cv2.imread(str(frames[i]))
        if cfg.camera == "moving":
            step = max(1, int(round(cfg.calib_every_s * cfg.fps)))
            idx = set(range(0, len(frames), step)) | {len(frames) - 1}
            for c in self.shot_cuts:                  # chaque plan a ses propres images clés
                idx |= {c, c - 1}
            track, report = calibrate_moving_camera(loader, sorted(i for i in idx if i >= 0), calibrator,
                                                    max_gap=2 * step, shot_cuts=self.shot_cuts)
            self.calibration_track = track
            if track is not None:
                with open(self.out_dir / "calibration_keyframes.json", "w", encoding="utf-8") as f:
                    json.dump(track.to_dict(), f)
        else:
            idx = sorted(set(np.linspace(0, len(frames) - 1, min(cfg.calib_samples, len(frames))).astype(int)))
            calib, report = calibrate_static_camera(loader, idx, calibrator)
            self.calibration = calib
        self.calibration_report = report.to_dict()
        if self.calibration is None and self.calibration_track is None:
            print("⚠️  Calibration automatique impossible sur cette vidéo.\n"
                  "    → Fournissez une calibration (--calib calib.json : fichier de l'application\n"
                  "      de calibration, ou ≥ 4 points image ↔ terrain). Elle resservira pour tous\n"
                  "      les matchs filmés depuis la même caméra.\n"
                  "    Le tracking continue en coordonnées image uniquement.")
        elif self.calibration is not None:
            self.calibration.save(self.out_dir / "calibration.json")

    def _detection_filter(self):
        """Ne garder que les détections dont les pieds sont sur le terrain"""
        cfg = self.cfg
        if self.calibration is None and self.calibration_track is None:
            return None

        def keep_on_pitch(detections, frame_idx):
            calib = self.calibration_at(frame_idx)
            if calib is None or not detections:
                return detections
            feet = np.array([[(d.x1 + d.x2) / 2, d.y2] for d in detections])
            ok = calib.is_on_pitch(calib.image_to_pitch(feet), margin=cfg.pitch_margin,
                                   length=cfg.pitch_length, width=cfg.pitch_width)
            return [d for d, k in zip(detections, ok) if k]
        return keep_on_pitch

    def track(self, frames: List[Path]):
        import torch
        from ..detection import PlayerDetector
        from ..tracking.auto_tracker import AutoPlayerTracker, mask_to_box
        from ..tracking.sam2_tracker import load_sam2_predictor
        from ..utils import gpu_optimizer

        cfg = self.cfg
        device = self._device()
        hw = gpu_profile(device)
        size = cfg.sam2_model or hw["sam2_model"]
        print(f"🖥️  {hw['name']} ({hw['vram_gb']} Go), précision "
              f"{str(hw['autocast_dtype']).replace('torch.', '') if hw['autocast_dtype'] else 'float32'}")
        self.hardware = {k: str(v) for k, v in hw.items()}
        if cfg.tracker == "sam3":
            from ..tracking.sam3_tracker import Sam3PlayerTracker, load_sam3_predictor
            print(f"🤖 SAM 3 ({cfg.sam3_version}), texte « {cfg.sam3_prompt} »")
            predictor = load_sam3_predictor(cfg.sam3_version)
            tracker = Sam3PlayerTracker(predictor, prompt=cfg.sam3_prompt)
            self.sam2_size = None
        else:
            predictor = load_sam2_predictor(size, device)
            weights = Path(cfg.detector_weights)
            if not weights.exists():
                weights = Path(__file__).resolve().parents[2] / "checkpoints" / weights.name
            detector = PlayerDetector(weights=str(weights), confidence=cfg.detector_confidence,
                                      image_size=cfg.detector_image_size, ignore_regions=cfg.ignore_regions)
            memory = gpu_optimizer.optimize_sam2_memory_settings()
            tracker = AutoPlayerTracker(
                predictor, detector, chunk_size=cfg.chunk_size,
                offload_video_to_cpu=memory.get("offload_video_to_cpu", True),
                offload_state_to_cpu=memory.get("offload_state_to_cpu", False),
                detection_filter=self._detection_filter(),
                autocast_dtype=hw["autocast_dtype"],
            )
            self.sam2_size = size

        tracklets: Dict[int, Tracklet] = {}
        mask_file = open(self.out_dir / "masks.jsonl", "w") if cfg.save_masks else None

        def on_frame(frame_idx, obj_ids, masks, scores):
            rles = {}
            for oid, m, sc in zip(obj_ids, masks, scores):
                fp = foot_point(m)
                if fp is None:
                    continue
                t = tracklets.setdefault(oid, Tracklet(track_id=oid))
                t.frames.append(frame_idx)
                t.image_xy.append(fp)
                t.bbox.append(tuple(float(v) for v in mask_to_box(m)))
                t.scores.append(sc)
                if mask_file is not None:
                    from pycocotools.mask import encode
                    rle = encode(np.asfortranarray(m.astype(np.uint8)))
                    rles[str(oid)] = {"size": rle["size"], "counts": rle["counts"].decode("ascii")}
            if mask_file is not None:
                mask_file.write(json.dumps({"frame": frame_idx, "masks": rles}) + "\n")

        tracker.track(self.frames_dir, on_frame, shot_cuts=self.shot_cuts)
        if mask_file is not None:
            mask_file.close()

        teams = tracker.assign_teams()
        for oid, t in tracklets.items():
            t.team = teams.get(oid)
            if oid in getattr(tracker, "team_outliers", []):
                t.role = "other"
        self.tracker_stats = dict(tracker.stats)
        self.team_colors = getattr(tracker, "team_colors", {})
        del predictor
        gpu_optimizer.clear_cache()
        return tracklets

    def save_tracklets(self, tracklets: Dict[int, Tracklet]) -> Path:
        """Sauve la sortie brute de SAM2 pour pouvoir refaire le post-traitement"""
        path = self.out_dir / "tracklets_raw.json"
        data = {
            "fps": self.cfg.fps,
            "sam2_model": getattr(self, "sam2_size", None),
            "tracker_stats": getattr(self, "tracker_stats", {}),
            "team_colors": {str(k): v for k, v in self.team_colors.items()},
            "tracklets": [
                {"track_id": t.track_id, "team": t.team, "role": t.role, "frames": t.frames,
                 "image_xy": [[round(u, 1), round(v, 1)] for u, v in t.image_xy],
                 "bbox": [[round(c, 1) for c in b] for b in t.bbox],
                 "scores": [round(float(s), 3) for s in t.scores]}
                for t in tracklets.values()
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    def load_tracklets(self) -> Dict[int, Tracklet]:
        with open(self.out_dir / "tracklets_raw.json", encoding="utf-8") as f:
            data = json.load(f)
        self.sam2_size = data.get("sam2_model")
        self.tracker_stats = data.get("tracker_stats", {})
        self.team_colors = {int(k): v for k, v in data.get("team_colors", {}).items()}
        out = {}
        for d in data["tracklets"]:
            t = Tracklet(track_id=d["track_id"], team=d["team"], role=d["role"])
            t.frames = d["frames"]
            t.image_xy = [tuple(p) for p in d["image_xy"]]
            t.bbox = [tuple(b) for b in d["bbox"]]
            t.scores = d["scores"]
            out[t.track_id] = t
        print(f"♻️  {len(out)} trajectoires brutes rechargées (SAM2 non relancé)")
        return out

    def project(self, tracklets: Dict[int, Tracklet]) -> None:
        for t in tracklets.values():
            t.pitch_xy = []
            for f, uv in zip(t.frames, t.image_xy):
                calib = self.calibration_at(f)
                if calib is None:
                    t.pitch_xy.append((np.nan, np.nan))
                else:
                    t.pitch_xy.append(tuple(calib.image_to_pitch(np.array([uv]))[0]))

    def postprocess(self, tracklets: Dict[int, Tracklet]) -> List[PlayerTrack]:
        cfg = self.cfg
        has_pitch = self.calibration is not None or self.calibration_track is not None
        min_frames = int(round(cfg.min_track_s * cfg.fps))
        kept = {}
        self.discarded = {"short": 0, "off_pitch": 0}
        for oid, t in tracklets.items():
            if len(t.frames) < min_frames:
                self.discarded["short"] += 1
                continue
            if has_pitch and t.on_pitch_ratio(cfg.pitch_length / 2, cfg.pitch_width / 2,
                                              cfg.pitch_margin) < cfg.min_on_pitch_ratio:
                self.discarded["off_pitch"] += 1
                continue
            kept[oid] = t

        if has_pitch:
            chains = stitch_tracklets(kept, cfg.fps, max_gap_s=cfg.stitch_max_gap_s,
                                      max_speed=cfg.stitch_max_speed)
        else:
            chains = {oid: [oid] for oid in kept}
        self.n_stitched = sum(len(c) - 1 for c in chains.values())

        players = []
        ordered = sorted(chains.values(), key=lambda c: kept[c[0]].start)
        for pid, chain in enumerate(ordered, start=1):
            t = merge_chain(kept, chain)
            image_xy = {f: uv for f, uv in zip(t.frames, t.image_xy)}
            xy = np.array(t.pitch_xy, dtype=float)
            if has_pitch:
                frames, sxy, det = smooth_and_fill(t.frames, xy, cfg.fps, cfg.smooth_window_s, cfg.max_fill_s)
            else:
                frames, sxy, det = np.array(t.frames), xy, np.ones(len(t.frames), dtype=bool)
            role = t.role or "player"
            players.append(PlayerTrack(
                player_id=pid, frames=frames, xy=sxy, is_detected=det,
                team_id=t.team, role=role,
                jersey_color=self.team_colors.get(t.team) if t.team else None,
                source_track_ids=chain, image_xy=image_xy,
            ))
        return players

    # ---------------------------------------------------------------- run

    def run(self) -> Dict[str, Path]:
        cfg = self.cfg
        self.out_dir.mkdir(parents=True, exist_ok=True)
        info = video_info(cfg.video)
        print(f"🎬 {cfg.video}: {info['width']}x{info['height']}, {info['fps']:.2f} fps, "
              f"{info['duration_s']:.0f}s")

        t0 = time.time()
        existing = sorted(self.frames_dir.glob("*.jpg"), key=lambda p: int(p.stem))
        if cfg.reuse_tracking and existing:
            frames = existing
        else:
            frames = extract_frames(cfg.video, self.frames_dir, cfg.fps, cfg.start, cfg.duration)
        self._tick("extraction", t0)
        print(f"   🖼️  {len(frames)} images à {cfg.fps} fps")

        detect_cuts = cfg.detect_cuts if cfg.detect_cuts is not None else cfg.camera == "moving"
        if detect_cuts:
            from .shots import detect_shot_cuts
            t0 = time.time()
            self.shot_cuts = detect_shot_cuts(frames)
            print(f"   ✂️  {len(self.shot_cuts)} changements de plan détectés"
                  + (f" (à {', '.join(f'{c / cfg.fps:.1f}s' for c in self.shot_cuts[:10])}"
                     f"{'...' if len(self.shot_cuts) > 10 else ''})" if self.shot_cuts else ""))
            self._tick("changements de plan", t0)

        t0 = time.time()
        self.calibrate(frames)
        self._tick("calibration", t0)

        t0 = time.time()
        if cfg.reuse_tracking and (self.out_dir / "tracklets_raw.json").exists():
            tracklets = self.load_tracklets()
        else:
            tracklets = self.track(frames)
            self.save_tracklets(tracklets)
        self._tick("tracking", t0)

        t0 = time.time()
        self.project(tracklets)
        players = self.postprocess(tracklets)
        self._tick("post-traitement", t0)

        corners = None
        if self.calibration is not None:
            c = self.calibration.image_corners_projection(info["width"], info["height"])
            corners = {f: c for f in range(len(frames))}
        elif self.calibration_track is not None:
            corners = {}
            for f in range(len(frames)):
                cal = self.calibration_at(f)
                if cal is not None:
                    corners[f] = cal.image_corners_projection(info["width"], info["height"])

        teams = [{"team_id": k, "jersey_color": v} for k, v in sorted(self.team_colors.items())]
        meta = {
            "video": {"path": str(cfg.video), **info},
            "pitch_length": cfg.pitch_length,
            "pitch_width": cfg.pitch_width,
            "coordinate_system": {
                "unit": "m", "origin": "centre du terrain",
                "x": "longueur du terrain", "y": "largeur du terrain",
                "convention": "PnLCalib / SoccerNet (identique à SkillCorner au signe des axes près)",
            },
            "teams": teams,
            "calibration": self.calibration_report,
            "shot_cuts": self.shot_cuts,
            "processing": {
                "config": {k: v for k, v in asdict(cfg).items() if k not in ("video", "out_dir")},
                "sam2_model": getattr(self, "sam2_size", None),
                "hardware": getattr(self, "hardware", None),
                "tracker_stats": getattr(self, "tracker_stats", {}),
                "tracklets_raw": len(tracklets),
                "tracklets_discarded": self.discarded,
                "tracklets_stitched": self.n_stitched,
                "timings_s": self.timings,
            },
        }
        t0 = time.time()
        paths = export_tracking(self.out_dir, players, len(frames), cfg.fps, cfg.start,
                                cfg.period, corners, meta)
        self._tick("export", t0)

        if cfg.render_video:
            from .render import render_tracking_video
            t0 = time.time()
            paths["video"] = render_tracking_video(self.frames_dir, players, self.out_dir / "controle.mp4",
                                                   cfg.fps, cfg.pitch_length, cfg.pitch_width,
                                                   self.calibration_at
                                                   if (self.calibration or self.calibration_track) else None)
            self._tick("vidéo de contrôle", t0)

        if not cfg.keep_frames:
            shutil.rmtree(self.frames_dir, ignore_errors=True)

        d = self.discarded
        if d["short"] or d["off_pitch"]:
            print(f"   🗑️  écartées: {d['short']} trop courtes (< {cfg.min_track_s}s), "
                  f"{d['off_pitch']} hors du terrain")
        n_players = sum(1 for p in players if p.role == "player")
        print(f"\n✅ {len(players)} trajectoires ({n_players} joueurs) sur {len(frames)} images")
        for k, v in paths.items():
            print(f"   📄 {k}: {v}")
        return paths
