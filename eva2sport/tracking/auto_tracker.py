"""
Tracking automatique des joueurs : YOLO (détection) + SAM2 (identité)

Principe
--------
YOLO perd souvent l'identité des joueurs (croisements, occlusions, joueurs
groupés). SAM2, lui, suit un objet grâce à sa *mémoire* de masques et garde
l'identité, mais il a besoin d'un prompt de départ. On combine donc les deux :

1. La vidéo (frames extraites) est découpée en blocs de ``chunk_size`` frames
   qui se chevauchent d'une frame.
2. Au début de chaque bloc :
   - chaque joueur déjà suivi est ré-injecté dans SAM2 avec **son dernier masque**
     (même ID → identité conservée d'un bloc à l'autre) ;
   - YOLO détecte les joueurs ; les détections déjà couvertes par un masque
     sont ignorées, les autres deviennent soit un joueur *perdu* ré-identifié
     (position + couleur du maillot), soit un **nouveau** joueur.
3. SAM2 propage tous les objets sur le bloc.
4. En fin de bloc, les masques vides (joueur sorti / caché) passent en
   « perdus » et les doublons (deux IDs sur le même joueur) sont fusionnés.

La mémoire utilisée ne dépend que de ``chunk_size`` : on peut donc traiter des
vidéos longues, y compris sur CPU (lentement) ou sur un petit GPU.
"""

import gc
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from ..detection.player_detector import Detection, PlayerDetector
from ..utils import eva_logger


# Callback appelé pour chaque frame traitée :
#   on_frame(frame_idx, obj_ids, masks, scores)
FrameCallback = Callable[[int, List[int], List[np.ndarray], List[Optional[float]]], None]


@dataclass
class ManualPrompt:
    """Prompt manuel (clics) issu du fichier ``*_objects.json``"""
    frame_idx: int                 # index dans les frames extraites
    obj_id: int
    obj_type: str
    points: np.ndarray             # (N, 2) float32
    labels: np.ndarray             # (N,) int32


@dataclass
class TrackInfo:
    """État d'un objet suivi"""
    obj_id: int
    obj_type: str = "player"
    source: str = "auto"           # 'auto' (YOLO) ou 'manual'
    first_frame: int = 0
    last_frame: int = 0
    last_mask: Optional[np.ndarray] = None
    last_box: Optional[np.ndarray] = None
    lost: bool = False
    merged_into: Optional[int] = None
    hist_sum: Optional[np.ndarray] = None
    hist_count: int = 0
    color_samples: List[np.ndarray] = field(default_factory=list)
    frames_visible: int = 0

    @property
    def appearance(self) -> Optional[np.ndarray]:
        if self.hist_sum is None or self.hist_count == 0:
            return None
        h = self.hist_sum / self.hist_count
        return h / (h.sum() + 1e-8)

    @property
    def jersey_lab(self) -> Optional[np.ndarray]:
        """Couleur Lab médiane du maillot sur toutes les observations"""
        if not self.color_samples:
            return None
        return np.median(np.array(self.color_samples), axis=0)


# ---------------------------------------------------------------------------
# Utilitaires géométriques / apparence
# ---------------------------------------------------------------------------

def mask_to_box(mask: np.ndarray) -> Optional[np.ndarray]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def jersey_features(image_bgr: np.ndarray, mask: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Descripteurs du maillot (haut du corps, pixels d'herbe exclus)

    Returns:
        (histogramme HSV normalisé, couleur Lab médiane) ou None
    """
    box = mask_to_box(mask)
    if box is None:
        return None
    x1, y1, x2, y2 = box.astype(int)
    h = y2 - y1
    if h < 6:
        return None
    # Zone du maillot : de 15% à 55% de la hauteur (évite tête et short/jambes)
    ty1, ty2 = y1 + int(0.15 * h), y1 + int(0.55 * h)
    roi = image_bgr[ty1:ty2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    grass = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] > 40)
    keep = mask[ty1:ty2, x1:x2] & ~grass
    if keep.sum() < 10:
        return None
    hist = cv2.calcHist([hsv], [0, 1, 2], keep.astype(np.uint8), [12, 4, 4],
                        [0, 180, 0, 256, 0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-8)
    lab = np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)[keep].astype(np.float32), axis=0)
    return hist.astype(np.float32), lab


def hist_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Distance de Bhattacharyya (0 = identique, 1 = différent)"""
    return float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32),
                                 cv2.HISTCMP_BHATTACHARYYA))


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

def plan_chunks(num_frames: int, chunk_size: int, shot_cuts: Sequence[int] = ()) -> List[tuple]:
    """
    Découpe la vidéo en blocs SAM2 : (début, fin, émet_dernière_frame, nouveau_plan)

    Dans un même plan, deux blocs consécutifs partagent une frame (la dernière du
    premier = la première du suivant, émise par le suivant). Un changement de plan
    termine le bloc en cours, sans recouvrement.
    """
    bounds = sorted({0, *[c for c in shot_cuts if 0 < c < num_frames]}) + [num_frames]
    chunks = []
    for si in range(len(bounds) - 1):
        seg_start, seg_end = bounds[si], bounds[si + 1] - 1
        start, first = seg_start, True
        while True:
            end = min(start + chunk_size - 1, seg_end)
            last_of_seg = end >= seg_end - 1    # pas de bloc final d'une seule frame
            if last_of_seg:
                end = seg_end
            chunks.append((start, end, last_of_seg, first and si > 0))
            if last_of_seg:
                break
            start, first = end, False
    return chunks


class AutoPlayerTracker:
    """Tracking multi-joueurs YOLO + SAM2 par blocs"""

    def __init__(self,
                 predictor,
                 detector: Optional[PlayerDetector],
                 chunk_size: int = 30,
                 match_iou: float = 0.3,
                 coverage_thresh: float = 0.25,
                 duplicate_iou: float = 0.6,
                 min_mask_area: int = 30,
                 reid_max_gap: int = 60,
                 reid_max_distance: float = 0.15,
                 reid_max_hist_distance: float = 0.45,
                 appearance_every: int = 3,
                 offload_video_to_cpu: bool = True,
                 offload_state_to_cpu: bool = False,
                 start_obj_id: int = 1,
                 detection_filter: Optional[Callable[[List[Detection], int], List[Detection]]] = None,
                 autocast_dtype: Optional[torch.dtype] = None,
                 verbose: bool = True):
        """
        Args:
            predictor: SAM2VideoPredictor déjà construit
            detector: PlayerDetector (None = pas d'ajout automatique, prompts manuels seulement)
            chunk_size: Nombre de frames par bloc SAM2 (mémoire ∝ chunk_size)
            match_iou: IoU min entre une détection YOLO et la boîte d'un masque pour les associer
            coverage_thresh: Une détection dont la boîte est couverte à plus de ce ratio par des
                masques existants est ignorée (un masque de joueur couvre ~40-60% de sa boîte)
            duplicate_iou: IoU de masques au-delà de laquelle deux IDs sont considérés comme doublons
            min_mask_area: Surface (px) en-dessous de laquelle un masque est considéré vide
            reid_max_gap: Nombre max de frames pendant lequel un joueur perdu peut être ré-identifié
            reid_max_distance: Distance max (fraction de la diagonale image) pour une ré-identification
            reid_max_hist_distance: Distance d'apparence max (Bhattacharyya) pour une ré-identification
            appearance_every: Fréquence (frames) de mise à jour des descripteurs d'apparence
            start_obj_id: Premier ID attribué aux joueurs détectés automatiquement
            detection_filter: Filtre optionnel ``(détections, frame_idx) -> détections``
                (ex: ne garder que les personnes sur le terrain grâce à la calibration)
            autocast_dtype: Précision réduite pour SAM2 sur GPU (ex: ``torch.bfloat16``)
        """
        self.predictor = predictor
        self.detector = detector
        self.chunk_size = max(2, int(chunk_size))
        self.match_iou = match_iou
        self.coverage_thresh = coverage_thresh
        self.duplicate_iou = duplicate_iou
        self.min_mask_area = min_mask_area
        self.reid_max_gap = reid_max_gap
        self.reid_max_distance = reid_max_distance
        self.reid_max_hist_distance = reid_max_hist_distance
        self.appearance_every = max(1, appearance_every)
        self.offload_video_to_cpu = offload_video_to_cpu
        self.offload_state_to_cpu = offload_state_to_cpu
        self.verbose = verbose
        self.detection_filter = detection_filter
        self.autocast_dtype = autocast_dtype

        self.tracks: Dict[int, TrackInfo] = {}
        self.next_id = start_obj_id
        self.stats = {"chunks": 0, "new_tracks": 0, "reidentified": 0,
                      "duplicates_removed": 0, "lost_events": 0}

    # ------------------------------------------------------------------ API

    def track(self,
              frames_dir: Path,
              on_frame: FrameCallback,
              manual_prompts: Sequence[ManualPrompt] = (),
              shot_cuts: Sequence[int] = ()) -> Dict[int, TrackInfo]:
        """
        Suit les joueurs sur toutes les frames de ``frames_dir``

        Args:
            frames_dir: Dossier des frames extraites (``00000.jpg``, ``00001.jpg``...)
            on_frame: Callback appelé une fois par frame, dans l'ordre
            manual_prompts: Prompts manuels optionnels (ballon, arbitre, joueurs précis...)
            shot_cuts: Frames où commence un nouveau plan (montage TV, ralenti) : le suivi
                repart de zéro (pas de masque reporté ni de ré-identification par position
                image, qui n'ont plus de sens d'un plan à l'autre)

        Returns:
            Dictionnaire des objets suivis (obj_id → TrackInfo)
        """
        frames = sorted(Path(frames_dir).glob("*.jpg"), key=lambda p: int(p.stem))
        num_frames = len(frames)
        if num_frames == 0:
            raise ValueError(f"❌ Aucune frame dans {frames_dir}")

        for p in manual_prompts:
            self.next_id = max(self.next_id, p.obj_id + 1)

        chunks = plan_chunks(num_frames, self.chunk_size, shot_cuts)
        n_chunks = len(chunks)
        eva_logger.tracking(
            f"Tracking auto YOLO+SAM2: {num_frames} frames, {n_chunks} blocs de {self.chunk_size} frames"
            + (f", {len(shot_cuts)} changements de plan" if shot_cuts else "")
        )

        tmp_root = Path(tempfile.mkdtemp(prefix="eva2sport_chunks_"))
        try:
            for ci, (start, end, emit_last, fresh) in enumerate(chunks):
                if fresh:
                    self._forget_positions()
                with self._autocast():
                    self._process_chunk(frames, start, end, emit_last, on_frame,
                                        manual_prompts, tmp_root, ci, n_chunks, allow_reid=not fresh)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

        active = sum(1 for t in self.tracks.values() if not t.lost and t.merged_into is None)
        eva_logger.success(
            f"Tracking terminé: {len(self.valid_tracks())} objets, {active} actifs en fin de vidéo, "
            f"{self.stats['reidentified']} ré-identifications, "
            f"{self.stats['duplicates_removed']} doublons supprimés"
        )
        return self.tracks

    def valid_tracks(self, min_visible_frames: int = 1) -> Dict[int, TrackInfo]:
        return {i: t for i, t in self.tracks.items()
                if t.merged_into is None and t.frames_visible >= min_visible_frames}

    def assign_teams(self, n_teams: int = 2, min_samples: int = 3,
                     merge_ratio: float = 0.5) -> Dict[int, int]:
        """
        Regroupe les joueurs en équipes par couleur de maillot

        K-means sur la chrominance (a, b de l'espace Lab, insensible à l'ombre) avec
        ``n_teams + 1`` groupes : les ``n_teams`` plus grands sont les équipes, le reste
        (arbitre, gardien...) n'est affecté à aucune équipe. Un petit groupe très proche
        d'une équipe (distance < ``merge_ratio`` × distance entre équipes) y est fusionné.

        Returns:
            obj_id → numéro d'équipe (1..n_teams). ``self.team_outliers`` liste les autres.
        """
        self.team_colors: Dict[int, str] = {}
        self.team_outliers: List[int] = []
        players = [t for t in self.valid_tracks().values()
                   if t.obj_type == "player" and len(t.color_samples) >= min_samples]
        if len(players) < n_teams * 2:
            return {}
        try:
            from sklearn.cluster import KMeans
        except ImportError:
            eva_logger.warning("scikit-learn absent : pas de détection des équipes")
            return {}

        labs = np.array([t.jersey_lab for t in players], dtype=np.float32)
        ab = labs[:, 1:]
        k = n_teams + 1 if len(players) > n_teams * 2 else n_teams
        k = max(1, min(k, len(np.unique(ab.round(1), axis=0))))
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(ab)
        sizes = np.bincount(km.labels_, minlength=k)
        order = list(np.argsort(-sizes))
        team_clusters, extra = order[:n_teams], order[n_teams:]
        centers = km.cluster_centers_

        cluster_to_team = {int(c): rank + 1 for rank, c in enumerate(team_clusters)}
        if n_teams >= 2:
            team_dist = min(np.linalg.norm(centers[a] - centers[b])
                            for i, a in enumerate(team_clusters) for b in team_clusters[i + 1:])
            for c in extra:
                dists = [np.linalg.norm(centers[c] - centers[t]) for t in team_clusters]
                nearest = int(np.argmin(dists))
                if dists[nearest] < merge_ratio * team_dist:
                    cluster_to_team[int(c)] = nearest + 1

        teams = {}
        for t, lbl in zip(players, km.labels_):
            team = cluster_to_team.get(int(lbl))
            if team is None:
                self.team_outliers.append(t.obj_id)
            else:
                teams[t.obj_id] = team

        for team in range(1, n_teams + 1):
            members = [lab for t, lab in zip(players, labs) if teams.get(t.obj_id) == team]
            if members:
                lab = np.median(members, axis=0).astype(np.uint8).reshape(1, 1, 3)
                b, g, r = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).reshape(3)
                self.team_colors[team] = "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))
        return teams

    # ------------------------------------------------------------ internals

    def _log(self, msg: str):
        if self.verbose:
            eva_logger.info(msg)

    def _autocast(self):
        import contextlib
        device = getattr(self.predictor, "device", None)
        if self.autocast_dtype is not None and device is not None and torch.device(device).type == "cuda":
            return torch.autocast("cuda", dtype=self.autocast_dtype)
        return contextlib.nullcontext()

    def _forget_positions(self) -> None:
        """Changement de plan : tous les objets sont perdus (leur position image ne vaut plus)"""
        for t in self.tracks.values():
            if not t.lost and t.merged_into is None:
                self.stats["lost_events"] += 1
            t.lost = True
            t.last_mask = None
        self.stats["shot_cuts"] = self.stats.get("shot_cuts", 0) + 1

    def _new_track(self, obj_type: str, frame_idx: int, source: str = "auto",
                   obj_id: Optional[int] = None) -> TrackInfo:
        if obj_id is None:
            obj_id = self.next_id
            self.next_id += 1
        t = TrackInfo(obj_id=obj_id, obj_type=obj_type, source=source,
                      first_frame=frame_idx, last_frame=frame_idx)
        self.tracks[obj_id] = t
        if source == "auto":
            self.stats["new_tracks"] += 1
        return t

    def _init_state(self, chunk_dir: Path):
        return self.predictor.init_state(
            video_path=str(chunk_dir),
            offload_video_to_cpu=self.offload_video_to_cpu,
            offload_state_to_cpu=self.offload_state_to_cpu,
        )

    def _object_score(self, state, frame_idx: int, obj_id: int) -> Optional[float]:
        try:
            obj_idx = self.predictor._obj_id_to_idx(state, obj_id)
            out = state["output_dict_per_obj"][obj_idx]
            fo = out["cond_frame_outputs"].get(frame_idx) or out["non_cond_frame_outputs"].get(frame_idx)
            if fo is not None and fo.get("object_score_logits") is not None:
                return float(torch.sigmoid(fo["object_score_logits"]).item())
        except Exception:
            pass
        return None

    def _process_chunk(self, frames: List[Path], start: int, end: int, is_last: bool,
                       on_frame: FrameCallback, manual_prompts: Sequence[ManualPrompt],
                       tmp_root: Path, ci: int, n_chunks: int, allow_reid: bool = True) -> None:
        n_local = end - start + 1
        chunk_dir = tmp_root / f"chunk_{ci:04d}"
        chunk_dir.mkdir()
        for local, src in enumerate(frames[start:end + 1]):
            (chunk_dir / f"{local:05d}.jpg").symlink_to(src.resolve())

        first_img = cv2.imread(str(frames[start]))
        img_h, img_w = first_img.shape[:2]
        diag = float(np.hypot(img_w, img_h))

        state = self._init_state(chunk_dir)
        added: List[int] = []

        # 1. Ré-injection des objets suivis (dernier masque du bloc précédent)
        carried = {i: t for i, t in self.tracks.items()
                   if not t.lost and t.merged_into is None and t.last_mask is not None}
        for obj_id, t in carried.items():
            self.predictor.add_new_mask(state, 0, obj_id, t.last_mask)
            added.append(obj_id)

        # 2. Prompts manuels appartenant à ce bloc
        #    (la dernière frame d'un bloc appartient au bloc suivant, sauf pour le dernier)
        chunk_prompts = [p for p in manual_prompts
                         if start <= p.frame_idx < end or (is_last and p.frame_idx == end)]
        for p in chunk_prompts:
            if p.obj_id not in self.tracks:
                self._new_track(p.obj_type, p.frame_idx, source="manual", obj_id=p.obj_id)
            t = self.tracks[p.obj_id]
            t.lost = False
            self.predictor.add_new_points_or_box(
                state, p.frame_idx - start, p.obj_id, points=p.points, labels=p.labels)
            if p.obj_id not in added:
                added.append(p.obj_id)

        # 3. Détections YOLO au début du bloc → nouveaux joueurs / ré-identification
        n_new, n_reid = 0, 0
        if self.detector is not None:
            detections = self.detector.detect(first_img)
            if self.detection_filter is not None:
                detections = self.detection_filter(detections, start)
            carried_boxes = {i: mask_to_box(t.last_mask) for i, t in carried.items()}
            union = np.zeros((img_h, img_w), dtype=bool)
            for t in carried.values():
                union |= t.last_mask
            prompt_points = [pt for p in chunk_prompts if p.frame_idx == start for pt in p.points]

            for det in self._unmatched_detections(detections, carried_boxes, union, prompt_points):
                reid = (self._reidentify(det, first_img, start, diag, exclude=set(added))
                        if allow_reid else None)
                if reid is not None:
                    t = self.tracks[reid]
                    t.lost = False
                    obj_id = reid
                    n_reid += 1
                else:
                    obj_id = self._new_track("player", start).obj_id
                    n_new += 1
                self.predictor.add_new_points_or_box(state, 0, obj_id, box=det.box)
                added.append(obj_id)
            self.stats["reidentified"] += n_reid

        self._log(f"🧩 Bloc {ci + 1}/{n_chunks} [frames {start}→{end}] : "
                  f"{len(carried)} suivis, {n_new} nouveaux, {n_reid} ré-identifiés, "
                  f"{len(chunk_prompts)} prompts manuels")

        # 4. Propagation SAM2
        last_masks: Dict[int, np.ndarray] = {}
        if added:
            for fidx, obj_ids, mask_logits in self.predictor.propagate_in_video(
                    state, start_frame_idx=0, max_frame_num_to_track=n_local, reverse=False):
                global_idx = start + fidx
                masks = [(mask_logits[i] > 0.0).squeeze(0).cpu().numpy() for i in range(len(obj_ids))]
                masks = [m.astype(bool) for m in masks]
                obj_ids = [int(o) for o in obj_ids]

                need_appearance = (fidx % self.appearance_every == 0)
                img = cv2.imread(str(frames[global_idx])) if need_appearance else None
                for oid, m in zip(obj_ids, masks):
                    if m.sum() >= self.min_mask_area:
                        t = self.tracks[oid]
                        t.last_frame = global_idx
                        t.last_box = mask_to_box(m)
                        t.frames_visible += 1 if (fidx < n_local - 1 or is_last) else 0
                        if img is not None and t.obj_type == "player":
                            feats = jersey_features(img, m)
                            if feats is not None:
                                hist, color = feats
                                t.hist_sum = hist if t.hist_sum is None else t.hist_sum + hist
                                t.hist_count += 1
                                t.color_samples.append(color)

                if fidx == n_local - 1:
                    last_masks = dict(zip(obj_ids, masks))

                # La dernière frame du bloc sera émise par le bloc suivant
                if fidx < n_local - 1 or is_last:
                    scores = [self._object_score(state, fidx, o) for o in obj_ids]
                    on_frame(global_idx, obj_ids, masks, scores)
        else:
            for fidx in range(n_local):
                if fidx < n_local - 1 or is_last:
                    on_frame(start + fidx, [], [], [])

        # 5. Fin de bloc : masques vides → perdus, doublons → fusion
        for oid, m in last_masks.items():
            t = self.tracks[oid]
            if m.sum() < self.min_mask_area:
                if not t.lost:
                    self.stats["lost_events"] += 1
                t.lost = True
                t.last_mask = None
            else:
                t.last_mask = m
        self._remove_duplicates(last_masks)

        self.stats["chunks"] += 1
        del state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _unmatched_detections(self, detections: List[Detection],
                              carried_boxes: Dict[int, Optional[np.ndarray]],
                              union_mask: np.ndarray,
                              prompt_points: List[np.ndarray]) -> List[Detection]:
        """Détections qui ne correspondent à aucun objet déjà suivi"""
        boxes = {i: b for i, b in carried_boxes.items() if b is not None}
        pairs = []
        for di, det in enumerate(detections):
            for oid, b in boxes.items():
                iou = box_iou(det.box, b)
                if iou >= self.match_iou:
                    pairs.append((iou, di, oid))
        pairs.sort(reverse=True)
        matched_dets, matched_objs = set(), set()
        for iou, di, oid in pairs:
            if di in matched_dets or oid in matched_objs:
                continue
            matched_dets.add(di)
            matched_objs.add(oid)

        out = []
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            x1, y1, x2, y2 = det.box.astype(int)
            area = max(1, (x2 - x1) * (y2 - y1))
            covered = union_mask[max(0, y1):y2, max(0, x1):x2].sum() / area
            if covered >= self.coverage_thresh:
                continue
            if any(x1 <= p[0] <= x2 and y1 <= p[1] <= y2 for p in prompt_points):
                continue
            out.append(det)
        return out

    def _reidentify(self, det: Detection, image: np.ndarray, frame_idx: int,
                    diag: float, exclude: set) -> Optional[int]:
        """Cherche un joueur perdu récemment qui correspond à la détection"""
        candidates = [t for t in self.tracks.values()
                      if t.lost and t.merged_into is None and t.obj_type == "player"
                      and t.obj_id not in exclude and t.last_box is not None
                      and frame_idx - t.last_frame <= self.reid_max_gap]
        if not candidates:
            return None

        det_mask = np.zeros(image.shape[:2], dtype=bool)
        x1, y1, x2, y2 = det.box.astype(int)
        det_mask[max(0, y1):y2, max(0, x1):x2] = True
        feats = jersey_features(image, det_mask)
        det_hist = feats[0] if feats is not None else None
        dcx, dcy = det.center

        best, best_score = None, float("inf")
        for t in candidates:
            b = t.last_box
            dist = np.hypot(dcx - (b[0] + b[2]) / 2, dcy - (b[1] + b[3]) / 2) / diag
            if dist > self.reid_max_distance:
                continue
            app = t.appearance
            hd = hist_distance(det_hist, app) if (det_hist is not None and app is not None) else 0.5
            if hd > self.reid_max_hist_distance:
                continue
            score = dist / self.reid_max_distance + hd / self.reid_max_hist_distance
            if score < best_score:
                best, best_score = t.obj_id, score
        return best

    def _remove_duplicates(self, last_masks: Dict[int, np.ndarray]) -> None:
        """Deux IDs qui suivent le même joueur : on garde le plus ancien"""
        ids = [i for i, m in last_masks.items()
               if not self.tracks[i].lost and self.tracks[i].last_mask is not None]
        for a_i in range(len(ids)):
            for b_i in range(a_i + 1, len(ids)):
                a, b = ids[a_i], ids[b_i]
                ta, tb = self.tracks[a], self.tracks[b]
                if ta.lost or tb.lost or ta.obj_type != tb.obj_type:
                    continue
                if mask_iou(ta.last_mask, tb.last_mask) >= self.duplicate_iou:
                    # Priorité : manuel > plus ancien
                    keep, drop = (ta, tb)
                    if tb.source == "manual" and ta.source != "manual":
                        keep, drop = tb, ta
                    elif ta.source == tb.source and tb.first_frame < ta.first_frame:
                        keep, drop = tb, ta
                    drop.lost = True
                    drop.last_mask = None
                    self.stats["duplicates_removed"] += 1
                    self._log(f"   🔁 Doublon: ID {drop.obj_id} fusionné dans ID {keep.obj_id}")
