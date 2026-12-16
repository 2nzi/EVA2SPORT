"""Tests des briques de la pipeline match (sans GPU ni modèles)"""

import json

import numpy as np
import pytest

from eva2sport.calibration.camera import CameraCalibration, HomographyCalibration, load_calibration
from eva2sport.match.export import PlayerTrack, export_tracking, format_timestamp
from eva2sport.match.postprocess import Tracklet, foot_point, smooth_and_fill, stitch_tracklets
from eva2sport.metrics.physical import player_metrics

FPS = 10.0


def make_camera(height=15.0):
    """Caméra derrière la ligne de touche, au milieu, qui regarde le terrain"""
    cam = np.array([0.0, 50.0, -height])           # z négatif = au-dessus du sol
    target = np.array([0.0, 0.0, 0.0])
    fwd = (target - cam) / np.linalg.norm(target - cam)
    right = np.cross(fwd, [0, 0, -1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    return CameraCalibration({
        "x_focal_length": 1500.0, "y_focal_length": 1500.0,
        "principal_point": [960.0, 540.0], "position_meters": cam.tolist(),
        "rotation_matrix": R.tolist(),
    }, rep_err=1.0, image_size=(1920, 1080))


def test_camera_roundtrip_and_plausibility(tmp_path):
    cal = make_camera()
    pts = np.array([[0, 0], [10, 5], [-30, -20], [40, 25]], float)
    uv = cal.pitch_to_image(pts)
    assert not np.isnan(uv).any()
    np.testing.assert_allclose(cal.image_to_pitch(uv), pts, atol=1e-6)
    assert cal.is_plausible()
    cal.save(tmp_path / "c.json")
    np.testing.assert_allclose(load_calibration(tmp_path / "c.json").image_to_pitch(uv), pts, atol=1e-4)


def test_points_above_horizon_are_nan():
    cal = make_camera()
    p = cal.image_to_pitch(np.array([[960.0, 0.0]]))   # haut de l'image : au-delà de l'horizon ?
    q = cal.image_to_pitch(np.array([[960.0, 1079.0]]))
    assert not np.isnan(q).any()
    assert np.isnan(p).any() or np.abs(p).max() > 50
    corners = cal.image_corners_projection()
    assert corners["x_bottom_left"] is not None


def test_homography_from_points(tmp_path):
    cal = make_camera()
    pitch = np.array([[-52.5, -34], [52.5, -34], [0, 0], [-36, 20.16], [36, -20.16], [0, 34]], float)
    img = cal.pitch_to_image(pitch)
    data = {"points": [{"image": i.tolist(), "pitch": p.tolist()} for i, p in zip(img, pitch)],
            "image_size": [1920, 1080]}
    (tmp_path / "pts.json").write_text(json.dumps(data))
    h = load_calibration(tmp_path / "pts.json")
    assert isinstance(h, HomographyCalibration)
    assert h.rep_err < 1e-3
    test = np.array([[20.0, 10.0]])
    np.testing.assert_allclose(h.image_to_pitch(cal.pitch_to_image(test)), test, atol=1e-3)
    assert h.is_on_pitch(np.array([[0, 0], [60, 0]])).tolist() == [True, False]


def test_foot_point():
    m = np.zeros((100, 50), bool)
    m[20:80, 10:30] = True
    u, v = foot_point(m)
    assert v == 79 and 15 <= u <= 25
    assert foot_point(np.zeros((10, 10), bool)) is None


def _tracklet(tid, frames, xy, team=1):
    t = Tracklet(track_id=tid, team=team)
    t.frames = list(frames)
    t.pitch_xy = [tuple(p) for p in xy]
    t.image_xy = [(0.0, 0.0)] * len(t.frames)
    return t


def test_stitch_joins_plausible_and_rejects_far():
    a = _tracklet(1, range(0, 20), [(0, 0)] * 20)
    b = _tracklet(2, range(30, 50), [(3, 0)] * 20)          # 3 m en 1 s : OK
    c = _tracklet(3, range(25, 45), [(40, 0)] * 20)         # 40 m en 0,5 s : impossible
    d = _tracklet(4, range(30, 50), [(1, 0)] * 20, team=2)  # autre équipe
    chains = stitch_tracklets({1: a, 2: b, 3: c, 4: d}, FPS)
    assert chains[1] == [1, 2]
    assert chains[3] == [3] and chains[4] == [4]


def test_smooth_and_fill():
    frames = list(range(0, 20)) + list(range(25, 40)) + list(range(80, 90))
    xy = np.array([[f * 0.5, 1.0] for f in frames])
    f, sxy, det = smooth_and_fill(frames, xy, FPS, max_fill_s=1.0)
    assert set(range(20, 25)) <= set(f.tolist())       # trou de 0,5 s comblé
    assert not set(range(41, 80)) & set(f.tolist())     # trou de 4 s laissé vide
    assert (~det).sum() == 5
    np.testing.assert_allclose(sxy[:, 0], f * 0.5, atol=1e-6)   # ligne droite conservée


def test_player_metrics_constant_speed():
    frames = np.arange(0, 600)                     # 60 s
    v = 5.0                                         # m/s = 18 km/h
    xy = np.stack([frames / FPS * v, np.zeros(len(frames))], axis=1)
    m = player_metrics(frames, xy, np.ones(len(frames), bool), FPS)
    assert m["distance_m"] == pytest.approx(v * 59.9, rel=1e-3)
    assert m["vitesse_max_kmh"] == pytest.approx(18.0, abs=0.1)
    assert m["distance_course_m"] == pytest.approx(m["distance_m"], rel=1e-3)
    assert m["nb_sprints"] == 0


def test_player_metrics_ignores_teleport():
    frames = np.arange(0, 100)
    xy = np.zeros((100, 2))
    xy[50:, 0] = 30.0                              # saut de 30 m en 0,1 s
    m = player_metrics(frames, xy, np.ones(100, bool), FPS)
    assert m["distance_m"] == 0.0
    assert m["pas_aberrants_ignores"] == 1


def test_export_skillcorner_format(tmp_path):
    frames = np.arange(0, 30)
    p = PlayerTrack(player_id=1, frames=frames, xy=np.stack([frames * 0.1, frames * 0.0], 1),
                    is_detected=np.ones(30, bool), team_id=1, image_xy={0: (10.0, 20.0)})
    paths = export_tracking(tmp_path, [p], 40, FPS, start_seconds=60, period=2,
                            match_meta={"pitch_length": 105, "x": np.float32(1.5)})
    lines = [json.loads(l) for l in open(paths["tracking_jsonl"])]
    assert len(lines) == 40
    first = lines[0]
    assert set(first) >= {"frame", "timestamp", "period", "ball_data", "possession",
                          "image_corners_projection", "player_data"}
    assert first["timestamp"] == "00:01:00.00" and first["period"] == 2
    assert first["player_data"][0] == {"x": 0.0, "y": 0.0, "player_id": 1, "is_detected": True}
    assert lines[35]["player_data"] == []
    meta = json.load(open(paths["match_data"]))
    assert meta["players"][0]["metrics"]["distance_m"] == pytest.approx(2.9, abs=0.01)
    assert format_timestamp(3725.5) == "01:02:05.50"


def test_shot_cut_detection(tmp_path):
    import cv2
    from eva2sport.match.shots import detect_shot_cuts
    paths = []
    rng = np.random.default_rng(0)
    for i in range(20):
        if i < 12:   # pelouse qui défile (panoramique)
            img = np.full((180, 320, 3), (40, 140 + i, 50), np.uint8)
            cv2.circle(img, (20 + 10 * i, 90), 10, (255, 255, 255), -1)
        else:        # gros plan : autres couleurs
            img = np.full((180, 320, 3), (60, 60, 200), np.uint8)
            img[40:140, 100:220] = (200, 180, 150)
        img = cv2.add(img, rng.integers(0, 6, img.shape, dtype=np.uint8))
        p = tmp_path / f"{i:05d}.jpg"
        cv2.imwrite(str(p), img)
        paths.append(p)
    assert detect_shot_cuts(paths) == [12]


def test_calibration_track_does_not_cross_cuts():
    from eva2sport.calibration.video import CalibrationTrack, drop_inconsistent_keyframes
    a, b = make_camera(15.0), make_camera(25.0)
    track = CalibrationTrack({0: a, 10: b}, max_gap=10, shot_cuts=[6])
    uv = np.array([[960.0, 800.0]])
    np.testing.assert_allclose(track.calibration_at(3).image_to_pitch(uv), a.image_to_pitch(uv), atol=1e-6)
    np.testing.assert_allclose(track.calibration_at(8).image_to_pitch(uv), b.image_to_pitch(uv), atol=1e-6)
    # Une image clé aberrante entre deux voisines cohérentes est écartée
    weird = make_camera(60.0)
    assert drop_inconsistent_keyframes({0: a, 5: weird, 10: a}) == [5]
    assert drop_inconsistent_keyframes({0: a, 5: weird, 10: a}, shot_cuts=[5]) == []
