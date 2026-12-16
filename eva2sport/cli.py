"""
Ligne de commande EVA2SPORT

    eva2sport run match.mp4 --out outputs/match            # vidéo → tracking
    eva2sport run match.mp4 --calib ma_camera.json         # calibration fournie
    eva2sport run match.mp4 --start 600 --duration 300     # un extrait
    eva2sport run match.mp4 --tracker sam3                 # suivi avec SAM 3
    eva2sport doctor                                       # vérifie l'installation
"""

import argparse
import json
import sys
from pathlib import Path


def _cmd_run(args) -> int:
    from .match import MatchConfig, MatchPipeline

    ignore = json.loads(args.ignore_regions) if args.ignore_regions else None
    cfg = MatchConfig(
        video=args.video,
        out_dir=args.out or str(Path("outputs") / Path(args.video).stem),
        fps=args.fps, start=args.start, duration=args.duration, period=args.period,
        calibration=args.calib, camera=args.camera, calib_samples=args.calib_samples,
        calib_every_s=args.calib_every, detect_cuts=args.detect_cuts,
        pitch_length=args.pitch_length, pitch_width=args.pitch_width,
        tracker=args.tracker, sam3_version=args.sam3_version, sam3_prompt=args.sam3_prompt,
        sam2_model=args.sam2_model, chunk_size=args.chunk_size,
        detector_weights=args.detector, detector_confidence=args.confidence,
        ignore_regions=ignore, render_video=not args.no_video,
        save_masks=args.save_masks, keep_frames=args.keep_frames or args.reuse_tracking,
        reuse_tracking=args.reuse_tracking, min_track_s=args.min_track_s, device=args.device,
    )
    MatchPipeline(cfg).run()
    return 0


def _cmd_doctor(args) -> int:
    ok = True

    def check(name, fn):
        nonlocal ok
        try:
            msg = fn()
            print(f"✅ {name}: {msg}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"❌ {name}: {e}")

    def torch_info():
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return f"{torch.__version__}, GPU {p.name} ({p.total_memory / 1e9:.0f} Go)"
        return f"{torch.__version__}, pas de GPU (très lent : prévoir une machine GPU)"

    def sam2_info():
        import sam2  # noqa: F401
        ck = Path(__file__).resolve().parents[1] / "checkpoints"
        found = [p.name for p in ck.glob("sam2.1_hiera_*.pt")]
        return f"installé, modèles: {', '.join(found) or 'aucun (téléchargés au 1er lancement)'}"

    def pnl_info():
        from .calibration.pnlcalib import PnLCalibrator, ensure_pnlcalib
        repo, *weights = ensure_pnlcalib()
        PnLCalibrator._import_pnlcalib(repo)  # échoue si une dépendance de PnLCalib manque
        return f"code {repo}, poids {', '.join(Path(w).name for w in weights)}"

    check("PyTorch", torch_info)
    check("SAM2", sam2_info)
    check("Ultralytics (YOLO)", lambda: __import__("ultralytics").__version__)
    check("PnLCalib", pnl_info)
    def ffmpeg_info():
        from .match.hardware import ffmpeg_exe
        return ffmpeg_exe()

    def gpu_info():
        from .match.hardware import gpu_profile
        hw = gpu_profile()
        dtype = str(hw["autocast_dtype"]).replace("torch.", "") if hw["autocast_dtype"] else "float32"
        return f"{hw['name']} → SAM2 {hw['sam2_model']} par défaut, précision {dtype}"

    check("ffmpeg", ffmpeg_info)
    check("Réglages GPU", gpu_info)
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eva2sport", description="Tracking de joueurs open source")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Vidéo → fichier de tracking + métriques")
    r.add_argument("video")
    r.add_argument("--out", help="Dossier de sortie (défaut: outputs/<nom_video>)")
    r.add_argument("--fps", type=float, default=10.0, help="Images par seconde analysées (défaut 10)")
    r.add_argument("--start", type=float, default=0.0, help="Début de l'extrait (s)")
    r.add_argument("--duration", type=float, help="Durée de l'extrait (s)")
    r.add_argument("--period", type=int, default=1, help="Mi-temps (1 ou 2)")
    r.add_argument("--calib", help="Fichier de calibration (cam_params ou points image↔terrain)")
    r.add_argument("--camera", choices=["static", "moving", "none"], default="static",
                   help="Caméra fixe (défaut), qui bouge, ou pas de calibration")
    r.add_argument("--calib-samples", type=int, default=12,
                   help="Caméra fixe : nombre d'images essayées pour la calibration")
    r.add_argument("--calib-every", type=float, default=0.5,
                   help="Caméra mobile : une calibration toutes les N secondes (défaut 0.5)")
    r.add_argument("--detect-cuts", action=argparse.BooleanOptionalAction, default=None,
                   help="Détecter les changements de plan (défaut : oui si --camera moving)")
    r.add_argument("--pitch-length", type=float, default=105.0)
    r.add_argument("--pitch-width", type=float, default=68.0)
    r.add_argument("--tracker", choices=["sam2", "sam3"], default="sam2",
                   help="Moteur de suivi : YOLO + SAM2 par blocs (défaut) ou SAM 3 (détection + suivi)")
    r.add_argument("--sam3-version", choices=["sam3", "sam3.1"], default="sam3.1")
    r.add_argument("--sam3-prompt", default="soccer player",
                   help="Texte décrivant les objets à suivre avec SAM 3")
    r.add_argument("--sam2-model", choices=["tiny", "small", "base_plus", "large"])
    r.add_argument("--chunk-size", type=int, default=40)
    r.add_argument("--detector", default="yolo11m.pt")
    r.add_argument("--confidence", type=float, default=0.35)
    r.add_argument("--ignore-regions", help='Zones à ignorer, JSON: [[x1,y1,x2,y2], ...] (px ou fractions)')
    r.add_argument("--no-video", action="store_true", help="Ne pas produire la vidéo de contrôle")
    r.add_argument("--save-masks", action="store_true", help="Sauver les masques SAM2 (RLE)")
    r.add_argument("--keep-frames", action="store_true", help="Garder les images extraites")
    r.add_argument("--min-track-s", type=float, default=1.0,
                   help="Durée minimale d'une trajectoire gardée (s)")
    r.add_argument("--reuse-tracking", action="store_true",
                   help="Refaire calibration/post-traitement/export depuis tracklets_raw.json, sans SAM2")
    r.add_argument("--device")
    r.set_defaults(func=_cmd_run)

    d = sub.add_parser("doctor", help="Vérifie l'installation")
    d.set_defaults(func=_cmd_doctor)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
