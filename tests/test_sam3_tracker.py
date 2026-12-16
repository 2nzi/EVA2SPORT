"""Tracker SAM 3 : raccordement au pipeline, avec un faux prédicteur (sans GPU ni poids)"""

import cv2
import numpy as np

from eva2sport.tracking.sam3_tracker import Sam3PlayerTracker


class FakeSam3:
    """Imite l'API handle_request / handle_stream_request de SAM 3"""

    def __init__(self, h=60, w=80):
        self.h, self.w = h, w
        self.sessions = []
        self.closed = []

    def handle_request(self, req):
        if req["type"] == "start_session":
            n = len(list(__import__("pathlib").Path(req["resource_path"]).glob("*.jpg")))
            self.sessions.append(n)
            return {"session_id": f"s{len(self.sessions)}"}
        if req["type"] == "close_session":
            self.closed.append(req["session_id"])
        return {}

    def handle_stream_request(self, req):
        n = self.sessions[-1]
        for f in range(n):
            if f == 2:            # image sans aucun joueur
                continue
            masks = np.zeros((2, self.h, self.w), dtype=bool)
            masks[0, 10:30, 5 + f:15 + f] = True     # joueur 0 qui se déplace
            masks[1, 20:50, 50:60] = True            # joueur 1 immobile
            yield {"frame_index": f, "outputs": {
                "out_obj_ids": np.array([0, 1]), "out_binary_masks": masks,
                "out_probs": np.array([0.9, 0.8])}}


def _frames(tmp_path, n=6):
    d = tmp_path / "frames"
    d.mkdir()
    for i in range(n):
        cv2.imwrite(str(d / f"{i:05d}.jpg"), np.full((60, 80, 3), (40, 140, 40), np.uint8))
    return d


def test_sam3_tracker_emits_every_frame_with_stable_ids(tmp_path):
    seen = {}
    tracker = Sam3PlayerTracker(FakeSam3(), min_mask_area=10)
    tracker.track(_frames(tmp_path), lambda f, ids, masks, scores: seen.setdefault(f, list(ids)))
    assert sorted(seen) == list(range(6))
    assert seen[2] == []
    assert seen[0] == seen[5] == [1, 2]       # identifiants SAM 3 décalés à partir de 1
    assert tracker.tracks[1].frames_visible == 5


def test_sam3_tracker_restarts_ids_after_shot_cut(tmp_path):
    fake = FakeSam3()
    seen = {}
    tracker = Sam3PlayerTracker(fake, min_mask_area=10)
    tracker.track(_frames(tmp_path), lambda f, ids, m, s: seen.setdefault(f, list(ids)),
                  shot_cuts=[3])
    assert fake.sessions == [3, 3] and len(fake.closed) == 2
    assert seen[0] == [1, 2] and seen[3] == [3, 4]   # nouveau plan : nouveaux joueurs
