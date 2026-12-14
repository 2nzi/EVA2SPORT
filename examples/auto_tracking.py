#!/usr/bin/env python3
"""
Tracking automatique des joueurs : YOLO détecte, SAM2 garde l'identité.

Aucune annotation manuelle n'est nécessaire. Si ``<video>_objects.json`` existe,
ses objets (ballon, arbitre...) sont suivis en plus ; si ``<video>_calib.json``
existe, les positions sont projetées sur le terrain (minimap).

Exemples :
    python examples/auto_tracking.py demo_match
    python examples/auto_tracking.py match --event 959.7 --before 3 --after 3
    python examples/auto_tracking.py match --sam2-model large --frame-interval 2
    python examples/auto_tracking.py demo_match --ignore-region 0.37 0.63 0.63 1.0
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from eva2sport import EVA2SportPipeline


def main():
    parser = argparse.ArgumentParser(description="Tracking auto des joueurs (YOLO + SAM2)")
    parser.add_argument("video_name", help="Nom de la vidéo dans data/videos/ (sans .mp4)")
    parser.add_argument("--working-dir", default=None, help="Dossier contenant data/videos/")
    parser.add_argument("--event", type=float, default=None, help="Timestamp (s) d'un événement")
    parser.add_argument("--before", type=float, default=None, help="Secondes avant l'événement")
    parser.add_argument("--after", type=float, default=None, help="Secondes après l'événement")
    parser.add_argument("--frame-interval", type=int, default=1, help="1 frame sur N")
    parser.add_argument("--sam2-model", default=None, choices=["tiny", "small", "base_plus", "large"],
                        help="Taille SAM2 (défaut: large sur GPU, tiny sur CPU)")
    parser.add_argument("--detector", default="yolo11m.pt", help="Poids YOLO")
    parser.add_argument("--conf", type=float, default=0.35, help="Confiance YOLO minimum")
    parser.add_argument("--chunk-size", type=int, default=30, help="Frames par bloc SAM2")
    parser.add_argument("--ignore-region", type=float, nargs=4, action="append", default=None,
                        metavar=("X1", "Y1", "X2", "Y2"),
                        help="Zone à ignorer (pixels ou fractions 0-1), répétable")
    parser.add_argument("--manual", action="store_true",
                        help="Forcer l'ancien mode (clics de objects.json uniquement)")
    parser.add_argument("--no-video", action="store_true", help="Ne pas exporter la vidéo annotée")
    args = parser.parse_args()

    kwargs = dict(
        frame_interval=args.frame_interval,
        tracking_mode="manual" if args.manual else "auto",
        detector_weights=args.detector,
        detector_confidence=args.conf,
        chunk_size=args.chunk_size,
        ignore_regions=args.ignore_region,
    )
    if args.sam2_model:
        kwargs["sam2_model"] = args.sam2_model

    pipeline = EVA2SportPipeline(
        args.video_name,
        args.working_dir,
        event_timestamp_seconds=args.event,
        segment_offset_before_seconds=args.before,
        segment_offset_after_seconds=args.after,
        **kwargs,
    )

    t0 = time.time()
    results = pipeline.run_full_pipeline(
        force_extraction=True,
        export_video=not args.no_video,
        video_params={"cleanup_frames": True, "force_regenerate": True},
    )
    if results["status"] != "success":
        print(f"❌ {results['error']}")
        sys.exit(1)

    print(f"\n✅ Terminé en {time.time() - t0:.0f}s")
    print(f"   🎯 Objets suivis: {results['objects_tracked']}")
    print(f"   📝 Annotations: {results['total_annotations']} sur {results['frames_annotated']} frames")
    for kind, path in results["export_paths"].items():
        print(f"   📄 {kind}: {path}")


if __name__ == "__main__":
    main()
