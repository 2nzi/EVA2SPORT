"""
Tests de la logique d'identité du tracking automatique (YOLO + SAM2)

SAM2 et YOLO sont remplacés par des doublures « parfaites » sur une vidéo
synthétique : on vérifie uniquement la gestion des IDs entre les blocs
(conservation, nouveaux entrants, ré-identification, doublons).

    pytest tests/test_auto_tracker.py -q
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from eva2sport.detection.player_detector import Detection
from eva2sport.tracking.auto_tracker import AutoPlayerTracker, box_iou, mask_to_box

W, H = 640, 360


class SyntheticVideo:
    """Joueurs = rectangles colorés qui se déplacent"""

    def __init__(self, n_frames, players):
        # players: liste de dicts {color, x0, y, vx, visible: callable(frame)->bool}
        self.n_frames = n_frames
        self.players = players

    def box(self, pid, f):
        p = self.players[pid]
        if not p["visible"](f):
            return None
        x = p["x0"] + p["vx"] * f
        return np.array([x, p["y"], x + 20, p["y"] + 50], dtype=np.float32)

    def mask(self, pid, f):
        m = np.zeros((H, W), dtype=bool)
        b = self.box(pid, f)
        if b is not None:
            x1, y1, x2, y2 = b.astype(int)
            m[y1:y2, x1:x2] = True
        return m

    def write(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        for f in range(self.n_frames):
            img = np.full((H, W, 3), (40, 120, 40), dtype=np.uint8)
            for pid, p in enumerate(self.players):
                b = self.box(pid, f)
                if b is not None:
                    x1, y1, x2, y2 = b.astype(int)
                    img[y1:y2, x1:x2] = p["color"]
            cv2.imwrite(str(folder / f"{f:05d}.jpg"), img)
        return folder


class FakePredictor:
    """SAM2 parfait : chaque prompt est associé au joueur réel qu'il recouvre"""

    def __init__(self, video: SyntheticVideo):
        self.video = video

    def init_state(self, video_path, **_):
        frames = sorted(Path(video_path).glob("*.jpg"), key=lambda p: int(p.stem))
        start = int(Path(frames[0].resolve()).stem)
        return {"start": start, "num_frames": len(frames), "objs": {}, "obj_ids": [],
                "output_dict_per_obj": {}}

    def _obj_id_to_idx(self, state, obj_id):
        return state["obj_ids"].index(obj_id)

    def _assign(self, state, obj_id, frame_idx, region_mask):
        f = state["start"] + frame_idx
        best, best_ov = None, 0
        for pid in range(len(self.video.players)):
            ov = np.logical_and(self.video.mask(pid, f), region_mask).sum()
            if ov > best_ov:
                best, best_ov = pid, ov
        state["objs"][obj_id] = best
        if obj_id not in state["obj_ids"]:
            state["obj_ids"].append(obj_id)

    def add_new_mask(self, state, frame_idx, obj_id, mask):
        self._assign(state, obj_id, frame_idx, mask)

    def add_new_points_or_box(self, state, frame_idx, obj_id, points=None, labels=None, box=None):
        region = np.zeros((H, W), dtype=bool)
        if box is not None:
            x1, y1, x2, y2 = np.asarray(box).astype(int)
            region[y1:y2, x1:x2] = True
        else:
            for x, y in points:
                region[int(y), int(x)] = True
        self._assign(state, obj_id, frame_idx, region)

    def propagate_in_video(self, state, start_frame_idx=0, max_frame_num_to_track=None, reverse=False):
        import torch
        n = min(state["num_frames"], max_frame_num_to_track or state["num_frames"])
        for fidx in range(start_frame_idx, start_frame_idx + n):
            f = state["start"] + fidx
            masks = []
            for oid in state["obj_ids"]:
                pid = state["objs"][oid]
                m = self.video.mask(pid, f) if pid is not None else np.zeros((H, W), bool)
                masks.append(torch.from_numpy(np.where(m, 10.0, -10.0)).float()[None])
            yield fidx, list(state["obj_ids"]), torch.stack(masks) if masks else []


class FakeDetector:
    """YOLO parfait : renvoie les boîtes des joueurs visibles"""

    def __init__(self, video: SyntheticVideo, frames_dir: Path):
        self.video = video
        self.frames_dir = frames_dir
        self.current = None

    def detect(self, image_bgr, classes=(0,)):
        # Retrouver la frame à partir de l'image (comparaison exacte avec le disque)
        for f in range(self.video.n_frames):
            ref = cv2.imread(str(self.frames_dir / f"{f:05d}.jpg"))
            if np.array_equal(ref, image_bgr):
                break
        dets = []
        for pid in range(len(self.video.players)):
            b = self.video.box(pid, f)
            if b is not None:
                dets.append(Detection(*b.tolist(), confidence=0.9))
        return dets


def run_tracker(tmp_path, video, chunk_size=10, shot_cuts=(), **kwargs):
    frames_dir = video.write(tmp_path / "frames")
    tracker = AutoPlayerTracker(FakePredictor(video), FakeDetector(video, frames_dir),
                                chunk_size=chunk_size, verbose=False, appearance_every=1, **kwargs)
    per_frame = {}

    def on_frame(f, ids, masks, scores):
        per_frame[f] = {oid: m for oid, m in zip(ids, masks) if m.any()}

    tracker.track(frames_dir, on_frame, shot_cuts=shot_cuts)
    return tracker, per_frame


def gt_to_ids(video, per_frame):
    """Pour chaque joueur réel : ensemble des IDs qui l'ont suivi"""
    mapping = {pid: set() for pid in range(len(video.players))}
    for f, objs in per_frame.items():
        for oid, m in objs.items():
            pred = mask_to_box(m)
            for pid in range(len(video.players)):
                b = video.box(pid, f)
                if b is not None and box_iou(b, pred) > 0.5:
                    mapping[pid].add(oid)
    return mapping


def always(_):
    return True


def test_identity_is_kept_across_chunks(tmp_path):
    video = SyntheticVideo(40, [
        dict(color=(0, 0, 255), x0=50, y=100, vx=3, visible=always),
        dict(color=(255, 0, 0), x0=300, y=200, vx=-2, visible=always),
    ])
    tracker, per_frame = run_tracker(tmp_path, video)
    assert len(per_frame) == 40, "chaque frame doit être émise une seule fois"
    mapping = gt_to_ids(video, per_frame)
    assert all(len(ids) == 1 for ids in mapping.values()), mapping
    assert len(tracker.valid_tracks()) == 2


def test_new_player_entering_gets_new_id(tmp_path):
    video = SyntheticVideo(40, [
        dict(color=(0, 0, 255), x0=50, y=100, vx=2, visible=always),
        dict(color=(255, 0, 0), x0=400, y=200, vx=0, visible=lambda f: f >= 15),
    ])
    tracker, per_frame = run_tracker(tmp_path, video)
    mapping = gt_to_ids(video, per_frame)
    assert len(mapping[0]) == 1 and len(mapping[1]) == 1
    assert mapping[0] != mapping[1]
    # Le joueur entrant est récupéré au début du bloc suivant (frame 18 avec des blocs de 10)
    first_seen = min(f for f, objs in per_frame.items() if mapping[1] & set(objs))
    assert first_seen <= 18


def test_lost_player_is_reidentified(tmp_path):
    # Le joueur rouge disparaît (occlusion) entre les frames 8 et 13
    video = SyntheticVideo(40, [
        dict(color=(0, 0, 255), x0=50, y=100, vx=1, visible=lambda f: not 8 <= f <= 13),
        dict(color=(255, 0, 0), x0=400, y=250, vx=-1, visible=always),
    ])
    tracker, per_frame = run_tracker(tmp_path, video)
    mapping = gt_to_ids(video, per_frame)
    assert mapping[0] and len(mapping[0]) == 1, f"ID changé après l'occlusion: {mapping[0]}"
    assert tracker.stats["reidentified"] >= 1


def test_duplicate_ids_are_merged(tmp_path):
    video = SyntheticVideo(25, [
        dict(color=(0, 0, 255), x0=50, y=100, vx=2, visible=always),
    ])
    frames_dir = video.write(tmp_path / "frames")
    tracker = AutoPlayerTracker(FakePredictor(video), FakeDetector(video, frames_dir),
                                chunk_size=10, verbose=False)
    # Simule SAM2 qui a « glissé » : deux IDs sur le même joueur
    t1 = tracker._new_track("player", 0)
    t2 = tracker._new_track("player", 0)
    t1.last_mask = video.mask(0, 0)
    t2.last_mask = video.mask(0, 0)
    tracker._remove_duplicates({t1.obj_id: t1.last_mask, t2.obj_id: t2.last_mask})
    assert tracker.stats["duplicates_removed"] == 1
    assert not t1.lost and t2.lost


def test_teams_are_split_by_jersey_color(tmp_path):
    red, blue = (0, 0, 230), (230, 60, 0)
    players = [dict(color=red if i % 2 else blue, x0=40 + 70 * i, y=80 + 20 * (i % 3), vx=0,
                    visible=always) for i in range(8)]
    video = SyntheticVideo(12, players)
    tracker, _ = run_tracker(tmp_path, video, chunk_size=6)
    teams = tracker.assign_teams()
    assert len(teams) == 8
    ids_by_color = {}
    for oid, t in tracker.valid_tracks().items():
        b = t.last_box
        pid = int(round((b[0] - 40) / 70))
        ids_by_color.setdefault(pid % 2, set()).add(teams[oid])
    assert all(len(v) == 1 for v in ids_by_color.values())
    assert ids_by_color[0] != ids_by_color[1]


def test_referee_is_not_assigned_to_a_team(tmp_path):
    red, blue, yellow = (0, 0, 230), (230, 60, 0), (0, 220, 255)
    colors = [red, blue] * 4 + [yellow]
    players = [dict(color=c, x0=30 + 65 * i, y=80 + 20 * (i % 3), vx=0, visible=always)
               for i, c in enumerate(colors)]
    video = SyntheticVideo(12, players)
    tracker, _ = run_tracker(tmp_path, video, chunk_size=6)
    teams = tracker.assign_teams()
    assert len(teams) == 8
    assert len(tracker.team_outliers) == 1
    referee = tracker.tracks[tracker.team_outliers[0]]
    assert abs(referee.last_box[0] - (30 + 65 * 8)) < 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_chunk_plan_respects_shot_cuts():
    from eva2sport.tracking.auto_tracker import plan_chunks
    assert plan_chunks(15, 5) == [(0, 4, False, False), (4, 8, False, False),
                                  (8, 12, False, False), (12, 14, True, False)]
    plan = plan_chunks(15, 5, [7])
    assert (7, 11, False, True) in plan             # nouveau plan : départ à zéro
    assert all(not (s < 7 <= e) for s, e, _, _ in plan if s != 7)   # aucun bloc ne traverse la coupure


def test_every_frame_emitted_once_with_shot_cut(tmp_path):
    video = SyntheticVideo(30, [
        dict(color=(0, 0, 255), x0=50, y=100, vx=3, visible=always),
        dict(color=(255, 0, 0), x0=300, y=200, vx=-2, visible=always),
    ])
    tracker, per_frame = run_tracker(tmp_path, video, shot_cuts=[13])
    assert sorted(per_frame) == list(range(30))
    assert tracker.stats.get("shot_cuts") == 1
    # Après la coupure, nouveaux identifiants (le raccord se fait ensuite sur le terrain)
    before = set().union(*(per_frame[f].keys() for f in range(13)))
    after = set().union(*(per_frame[f].keys() for f in range(13, 30)))
    assert before and after and not (before & after)
