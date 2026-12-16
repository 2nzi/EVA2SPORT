"""
Géométrie caméra ↔ terrain

Repère terrain (identique à SkillCorner et PnLCalib / SoccerNet) :
  - unité : le mètre
  - origine : le centre du terrain
  - x : le long du terrain (la longueur, de -L/2 à +L/2)
  - y : la largeur du terrain (de -l/2 à +l/2)
  - z : vertical (négatif vers le haut dans la convention PnLCalib)

Le passage image → terrain se fait en intersectant le rayon de la caméra avec
le plan du sol (z = 0). Pour un joueur, on projette le point au sol entre ses
pieds (bas de son masque).
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0


class PitchCalibration:
    """
    Base commune : une homographie image ↔ sol suffit pour projeter les joueurs

    Sous-classes : ``CameraCalibration`` (caméra complète, issue de PnLCalib ou de
    l'application de calibration) et ``HomographyCalibration`` (points cliqués).
    """
    H_image_to_pitch: np.ndarray
    H_pitch_to_image: np.ndarray
    image_size: Optional[tuple] = None
    rep_err: Optional[float] = None
    source: str = ""

    def _front_mask(self, pitch_xy: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Points du sol réellement devant la caméra (pas au-delà de l'horizon)"""
        return w > 0

    def image_to_pitch(self, points: np.ndarray) -> np.ndarray:
        """
        Projette des points image (N, 2) sur le sol → (N, 2) en mètres

        Les points au-dessus de l'horizon (rayon qui ne touche pas le sol devant
        la caméra) valent NaN.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        h = np.hstack([pts, np.ones((len(pts), 1))]) @ self.H_image_to_pitch.T
        w = h[:, 2:3]
        out = h[:, :2] / np.where(np.abs(w) < 1e-12, np.nan, w)
        # Vérification : le point du sol se reprojette avec une profondeur positive
        back = np.hstack([out, np.ones((len(out), 1))]) @ self.H_pitch_to_image.T
        out[~self._front_mask(out, back[:, 2])] = np.nan
        return out

    def pitch_to_image(self, points: np.ndarray) -> np.ndarray:
        """Projette des points du sol (N, 2) dans l'image → (N, 2) pixels"""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, np.asarray(points).shape[-1])[:, :2]
        h = np.hstack([pts, np.ones((len(pts), 1))]) @ self.H_pitch_to_image.T
        out = h[:, :2] / h[:, 2:3]
        out[~self._front_mask(pts, h[:, 2])] = np.nan
        return out

    def image_corners_projection(self, width: Optional[int] = None,
                                 height: Optional[int] = None) -> Dict[str, Optional[float]]:
        """
        Zone du terrain vue par la caméra (format SkillCorner ``image_corners_projection``)

        Les coins hauts de l'image sont souvent au-dessus de l'horizon : on les
        remplace par le point le plus haut de l'image qui touche encore le sol.
        """
        if width is None or height is None:
            width, height = self.image_size
        corners = {"top_left": (0, 0), "top_right": (width - 1, 0),
                   "bottom_right": (width - 1, height - 1), "bottom_left": (0, height - 1)}
        out = {}
        for name, (u, v) in corners.items():
            p = self.image_to_pitch(np.array([[u, v]]))[0]
            if name.startswith("top") and (np.isnan(p).any() or np.abs(p).max() > 500):
                # Descendre le long du bord jusqu'à toucher le sol à moins de 500 m
                for vv in np.linspace(0, height - 1, 60):
                    q = self.image_to_pitch(np.array([[u, vv]]))[0]
                    if not np.isnan(q).any() and np.abs(q).max() <= 500:
                        p = q
                        break
            side = name.split("_")
            out[f"x_{side[0]}_{side[1]}"] = None if np.isnan(p[0]) else round(float(p[0]), 2)
            out[f"y_{side[0]}_{side[1]}"] = None if np.isnan(p[1]) else round(float(p[1]), 2)
        return out

    def is_on_pitch(self, pitch_xy: np.ndarray, margin: float = 3.0,
                    length: float = PITCH_LENGTH, width: float = PITCH_WIDTH) -> np.ndarray:
        """Points terrain (N, 2) dans le rectangle du terrain (+ marge en mètres)"""
        p = np.asarray(pitch_xy, dtype=np.float64).reshape(-1, 2)
        ok = ~np.isnan(p).any(axis=1)
        ok &= np.abs(p[:, 0]) <= length / 2 + margin
        ok &= np.abs(p[:, 1]) <= width / 2 + margin
        return ok



class CameraCalibration(PitchCalibration):
    """Calibration d'une caméra (format PnLCalib / EVA2SPORT ``*_calib.json``)"""

    def __init__(self, cam_params: Dict[str, Any], rep_err: Optional[float] = None,
                 image_size: Optional[Sequence[int]] = None, source: str = "pnlcalib",
                 extra: Optional[Dict[str, Any]] = None):
        """
        Args:
            cam_params: dict avec ``x_focal_length``, ``y_focal_length``, ``principal_point``,
                ``position_meters``, ``rotation_matrix`` (+ pan/tilt/roll optionnels)
            rep_err: erreur de reprojection (pixels) rapportée par la calibration
            image_size: (largeur, hauteur) de l'image calibrée
        """
        self.cam_params = cam_params
        self.rep_err = rep_err
        self.image_size = tuple(image_size) if image_size is not None else None
        self.source = source
        self.extra = extra or {}

        K = np.array([[cam_params["x_focal_length"], 0, cam_params["principal_point"][0]],
                      [0, cam_params["y_focal_length"], cam_params["principal_point"][1]],
                      [0, 0, 1]], dtype=np.float64)
        R = np.array(cam_params["rotation_matrix"], dtype=np.float64)
        C = np.array(cam_params["position_meters"], dtype=np.float64)
        self.K, self.R, self.position = K, R, C
        # P = K R [I | -C]
        self.P = K @ R @ np.hstack([np.eye(3), -C.reshape(3, 1)])
        # Plan z = 0 : colonnes 0, 1, 3 de P
        self.H_pitch_to_image = self.P[:, [0, 1, 3]]
        self.H_image_to_pitch = np.linalg.inv(self.H_pitch_to_image)

    # ------------------------------------------------------------ chargement

    @classmethod
    def from_dict(cls, data: Dict[str, Any], **kwargs) -> "CameraCalibration":
        """Accepte un ``*_calib.json`` EVA2SPORT, une sortie PnLCalib ou un dict cam_params"""
        if "calibration" in data:
            data = data["calibration"]
        if "camera_parameters" in data:
            data = data["camera_parameters"]
        rep_err = data.get("rep_err") if isinstance(data, dict) else None
        if "cam_params" in data:
            cam_params = data["cam_params"]
        else:
            cam_params = data
        image_size = kwargs.pop("image_size", data.get("image_size"))
        return cls(cam_params, rep_err=kwargs.pop("rep_err", rep_err), image_size=image_size, **kwargs)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "CameraCalibration":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f), source=f"file:{Path(path).name}")

    def to_dict(self) -> Dict[str, Any]:
        """Format compatible ``*_calib.json`` EVA2SPORT"""
        def clean(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            return v
        return {
            "calibration": {
                "status": "success",
                "source": self.source,
                "camera_parameters": {
                    "rep_err": clean(self.rep_err),
                    "image_size": list(self.image_size) if self.image_size else None,
                    "cam_params": {k: clean(v) for k, v in self.cam_params.items()},
                    **{k: clean(v) for k, v in self.extra.items()},
                },
            }
        }

    def save(self, path: Union[str, Path]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    # ------------------------------------------------------------ contrôles

    def is_plausible(self, min_height: float = 2.0, max_height: float = 120.0,
                     max_rep_err: float = 15.0) -> bool:
        """Rejette les calibrations absurdes (caméra au sol, focale minuscule...)"""
        height = -float(self.position[2])          # z négatif vers le haut
        focal = float(self.cam_params["x_focal_length"])
        width = (self.image_size or (1920, 1080))[0]
        if not (min_height <= height <= max_height):
            return False
        if not (0.2 * width <= focal <= 20 * width):
            return False
        if self.rep_err is not None and self.rep_err > max_rep_err:
            return False
        return True




def pitch_disagreement(a: PitchCalibration, b: PitchCalibration, image_points: np.ndarray) -> float:
    """Écart médian (mètres) entre deux calibrations sur des points image donnés"""
    pa, pb = a.image_to_pitch(image_points), b.image_to_pitch(image_points)
    ok = ~(np.isnan(pa).any(axis=1) | np.isnan(pb).any(axis=1))
    ok &= (np.abs(pa) < 200).all(axis=1) & (np.abs(pb) < 200).all(axis=1)
    if ok.sum() < 3:
        return float("inf")
    return float(np.median(np.linalg.norm(pa[ok] - pb[ok], axis=1)))


def image_grid(width: int, height: int, nx: int = 12, ny: int = 8, top: float = 0.3) -> np.ndarray:
    """Grille de points image (partie basse, là où se trouve le terrain)"""
    xs = np.linspace(0.05 * width, 0.95 * width, nx)
    ys = np.linspace(top * height, 0.95 * height, ny)
    return np.array([[x, y] for y in ys for x in xs])


class HomographyCalibration(PitchCalibration):
    """
    Calibration à partir de points cliqués (image ↔ terrain)

    Il faut au moins 4 repères du sol dont 3 ne sont pas alignés, par exemple :
    coins de surface, point de penalty, centre du terrain, intersections de lignes.
    Ne gère pas la distorsion des objectifs grand angle (préférer des points
    proches de la zone de jeu et répartis sur l'image).
    """

    def __init__(self, image_points: np.ndarray, pitch_points: np.ndarray,
                 image_size: Optional[Sequence[int]] = None, source: str = "points"):
        import cv2
        img = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
        pit = np.asarray(pitch_points, dtype=np.float64).reshape(-1, 2)
        if len(img) < 4:
            raise ValueError("❌ Il faut au moins 4 correspondances image ↔ terrain")
        H, _ = cv2.findHomography(pit, img, method=0)
        if H is None:
            raise ValueError("❌ Homographie impossible (points alignés ?)")
        # Signe : les repères fournis sont devant la caméra (w > 0)
        w = (np.hstack([pit, np.ones((len(pit), 1))]) @ H.T)[:, 2]
        if np.median(w) < 0:
            H = -H
        self.H_pitch_to_image = H
        self.H_image_to_pitch = np.linalg.inv(H)
        self.image_points, self.pitch_points = img, pit
        self.image_size = tuple(image_size) if image_size is not None else None
        self.source = source
        proj = self.pitch_to_image(pit)
        self.rep_err = float(np.nanmean(np.linalg.norm(proj - img, axis=1)))

    def is_plausible(self, **_) -> bool:
        return self.rep_err is not None and self.rep_err < 25

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calibration": {
                "status": "success",
                "source": self.source,
                "homography": {
                    "image_size": list(self.image_size) if self.image_size else None,
                    "rep_err": self.rep_err,
                    "points": [{"image": [float(a), float(b)], "pitch": [float(c), float(d)]}
                               for (a, b), (c, d) in zip(self.image_points, self.pitch_points)],
                    "H_pitch_to_image": self.H_pitch_to_image.tolist(),
                },
            }
        }

    def save(self, path: Union[str, Path]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


def load_calibration(path: Union[str, Path]) -> PitchCalibration:
    """
    Charge une calibration depuis un JSON :
      - ``*_calib.json`` de l'application EVA2SPORT / sortie PnLCalib (``cam_params``)
      - correspondances de points : ``{"points": [{"image": [u, v], "pitch": [x, y]}, ...]}``
        (optionnellement sous ``calibration.homography``)
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    hom = data.get("calibration", {}).get("homography") if "calibration" in data else None
    hom = hom or (data if "points" in data else None)
    if hom:
        pts = hom["points"]
        return HomographyCalibration([p["image"] for p in pts], [p["pitch"] for p in pts],
                                     image_size=hom.get("image_size"), source=f"file:{Path(path).name}")
    return CameraCalibration.from_dict(data, source=f"file:{Path(path).name}")
