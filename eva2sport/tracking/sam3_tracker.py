"""
Tracking des joueurs avec SAM 3 (Meta, 2025) : détection et suivi en un seul modèle

Avec YOLO + SAM2, on détecte les joueurs avec un modèle, on les suit avec un autre, et
on recolle les morceaux par blocs. SAM 3 fait les deux : on lui donne un texte
(« soccer player ») et il détecte, segmente et suit **toutes** les instances, y compris
les joueurs qui entrent dans le champ en cours de vidéo, en gardant leur identité.

- Une seule session par plan (pas de blocs) ; à chaque changement de plan on repart à zéro.
- SAM 3.1 (« Object Multiplex », mars 2026) suit plusieurs objets ensemble : bien plus
  rapide que SAM 3 quand il y a beaucoup de joueurs.

Code : https://github.com/facebookresearch/sam3 (licence SAM, propre à Meta, distincte
de la licence MIT d'EVA2SPORT) : installé à part, jamais copié dans le dépôt.
Les poids sont sur Hugging Face, en accès restreint : il faut demander l'accès sur
https://huggingface.co/facebook/sam3 puis se connecter (``hf auth login``).
"""

import gc
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from ..utils import eva_logger
from .auto_tracker import AutoPlayerTracker, FrameCallback, TrackInfo, jersey_features, mask_to_box


def _link(src: Path, dst: Path) -> None:
    """Lien vers une image (copie si les liens sont interdits, ex. Windows sans droits)"""
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copyfile(src, dst)


def load_sam3_predictor(version: str = "sam3.1", max_num_objects: int = 64,
                        compile_model: bool = False):
    """Construit le prédicteur vidéo SAM 3 (téléchargement des poids au premier appel)"""
    try:
        from sam3.model_builder import build_sam3_predictor
    except ImportError as e:
        raise ImportError(
            "❌ SAM 3 n'est pas installé : bash scripts/setup_sam3.sh "
            "(et demander l'accès aux poids sur https://huggingface.co/facebook/sam3)"
        ) from e
    kwargs = dict(version=version, compile=compile_model,
                  # Flash Attention 3 n'existe que sur les GPU Hopper (H100)
                  use_fa3=False)
    if version == "sam3.1":
        kwargs.update(max_num_objects=max_num_objects,
                      # la session ne doit pas expirer pendant une longue vidéo
                      session_expiration_sec=24 * 3600)
    return build_sam3_predictor(**kwargs)


class Sam3PlayerTracker(AutoPlayerTracker):
    """
    Même interface que :class:`AutoPlayerTracker` (``track``, ``assign_teams``, ``stats``)
    pour pouvoir comparer les deux moteurs sur la même vidéo avec le même pipeline.
    """

    def __init__(self, predictor, prompt: str = "soccer player",
                 min_mask_area: int = 30, appearance_every: int = 3,
                 output_prob_thresh: float = 0.5, offload_video_to_cpu: bool = True,
                 verbose: bool = True):
        super().__init__(predictor=None, detector=None, min_mask_area=min_mask_area,
                         appearance_every=appearance_every, verbose=verbose)
        self.sam3 = predictor
        self.prompt = prompt
        self.output_prob_thresh = output_prob_thresh
        self.offload_video_to_cpu = offload_video_to_cpu
        self.stats.update({"engine": "sam3", "prompt": prompt, "segments": 0})

    def track(self, frames_dir: Path, on_frame: FrameCallback,
              manual_prompts: Sequence = (), shot_cuts: Sequence[int] = ()) -> Dict[int, TrackInfo]:
        frames = sorted(Path(frames_dir).glob("*.jpg"), key=lambda p: int(p.stem))
        if not frames:
            raise ValueError(f"❌ Aucune frame dans {frames_dir}")
        if manual_prompts:
            eva_logger.warning("SAM 3 : les prompts manuels ne sont pas encore pris en compte")

        bounds = sorted({0, *[c for c in shot_cuts if 0 < c < len(frames)]}) + [len(frames)]
        segments = list(zip(bounds[:-1], bounds[1:]))
        eva_logger.tracking(f"Tracking SAM 3 (« {self.prompt} ») : {len(frames)} frames, "
                            f"{len(segments)} plan(s)")
        tmp_root = Path(tempfile.mkdtemp(prefix="eva2sport_sam3_"))
        try:
            for si, (start, end) in enumerate(segments):
                self._track_segment(frames, start, end, on_frame, tmp_root / f"seg_{si:04d}")
                self.stats["segments"] += 1
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

        eva_logger.success(f"Tracking SAM 3 terminé : {len(self.valid_tracks())} objets")
        return self.tracks

    def _track_segment(self, frames: List[Path], start: int, end: int,
                       on_frame: FrameCallback, seg_dir: Path) -> None:
        if start == 0 and end == len(frames):
            seg_dir = frames[0].parent                  # un seul plan : le dossier tel quel
        else:
            seg_dir.mkdir(parents=True)
            for local, src in enumerate(frames[start:end]):
                _link(src, seg_dir / f"{local:05d}.jpg")

        t0 = time.time()
        session_id = self.sam3.handle_request({
            "type": "start_session", "resource_path": str(seg_dir),
            "offload_video_to_cpu": self.offload_video_to_cpu,
        })["session_id"]
        # Les identifiants SAM 3 recommencent à chaque session : on les décale
        id_offset = self.next_id
        try:
            self.sam3.handle_request({"type": "add_prompt", "session_id": session_id,
                                      "frame_index": 0, "text": self.prompt})
            results: Dict[int, dict] = {}
            for res in self.sam3.handle_stream_request({
                    "type": "propagate_in_video", "session_id": session_id,
                    "propagation_direction": "forward", "start_frame_index": 0,
                    "output_prob_thresh": self.output_prob_thresh,
                    "evict_cached_frame_outputs": True}):
                results[int(res["frame_index"])] = res["outputs"]
                self._emit(frames, start, int(res["frame_index"]), res["outputs"], id_offset, on_frame)
            # Images sans sortie (aucun joueur) : on les émet vides pour garder la chronologie
            for local in range(end - start):
                if local not in results:
                    on_frame(start + local, [], [], [])
        finally:
            self.sam3.handle_request({"type": "close_session", "session_id": session_id})
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
        n = end - start
        dt = time.time() - t0
        self._log(f"🎬 Plan [frames {start}→{end - 1}] : {n} images en {dt:.0f}s "
                  f"({dt / max(1, n):.2f} s/image), {self.next_id - id_offset} objets")

    def _emit(self, frames: List[Path], start: int, local: int, outputs: dict,
              id_offset: int, on_frame: FrameCallback) -> None:
        global_idx = start + local
        raw_ids = np.asarray(outputs.get("out_obj_ids", []), dtype=int).reshape(-1)
        masks = np.asarray(outputs.get("out_binary_masks", np.zeros((0, 1, 1))), dtype=bool)
        probs = outputs.get("out_probs")
        probs = (np.asarray(probs, dtype=float).reshape(-1)
                 if probs is not None and len(probs) == len(raw_ids) else [None] * len(raw_ids))

        img = (cv2.imread(str(frames[global_idx]))
               if global_idx % self.appearance_every == 0 else None)
        obj_ids, keep_masks, scores = [], [], []
        for rid, m, p in zip(raw_ids, masks, probs):
            if m.ndim == 3:
                m = m[0]
            if m.sum() < self.min_mask_area:
                continue
            oid = id_offset + int(rid)
            t = self.tracks.get(oid) or self._new_track("player", global_idx, obj_id=oid)
            self.next_id = max(self.next_id, oid + 1)
            t.last_frame = global_idx
            t.last_box = mask_to_box(m)
            t.frames_visible += 1
            if img is not None:
                feats = jersey_features(img, m)
                if feats is not None:
                    hist, color = feats
                    t.hist_sum = hist if t.hist_sum is None else t.hist_sum + hist
                    t.hist_count += 1
                    t.color_samples.append(color)
            obj_ids.append(oid)
            keep_masks.append(m)
            scores.append(None if p is None else float(p))
        on_frame(global_idx, obj_ids, keep_masks, scores)
