"""
Calibration automatique du terrain avec PnLCalib (Marc Gutiérrez-Pérez)

    "PnLCalib: Sports Field Registration via Points and Lines Optimization"
    https://github.com/mguti97/PnLCalib  (code GPL, poids CC BY 4.0)

Le code de PnLCalib n'est pas copié dans EVA2SPORT : il est cloné à côté
(``third_party/PnLCalib`` ou ``$EVA2SPORT_PNLCALIB_DIR``) et importé à l'exécution.
Les poids (HRNet keypoints + lignes) sont téléchargés depuis ses releases GitHub.
"""

import importlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .camera import CameraCalibration

PNLCALIB_REPO = "https://github.com/mguti97/PnLCalib.git"
PNLCALIB_RELEASE = "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/"
DEFAULT_WEIGHTS = {"kp": "SV_kp", "lines": "SV_lines"}

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def default_pnlcalib_dir() -> Path:
    return Path(os.environ.get("EVA2SPORT_PNLCALIB_DIR", _PROJECT_ROOT / "third_party" / "PnLCalib"))


def default_weights_dir() -> Path:
    return Path(os.environ.get("EVA2SPORT_CHECKPOINTS", _PROJECT_ROOT / "checkpoints")) / "pnlcalib"


def ensure_pnlcalib(repo_dir: Optional[Path] = None, weights_dir: Optional[Path] = None,
                    kp_weights: str = DEFAULT_WEIGHTS["kp"],
                    line_weights: str = DEFAULT_WEIGHTS["lines"]) -> tuple:
    """Clone PnLCalib et télécharge ses poids si nécessaire"""
    repo_dir = Path(repo_dir or default_pnlcalib_dir())
    weights_dir = Path(weights_dir or default_weights_dir())
    if not (repo_dir / "utils" / "utils_calib.py").exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"⬇️  Clonage de PnLCalib dans {repo_dir}")
        subprocess.run(["git", "clone", "--depth", "1", PNLCALIB_REPO, str(repo_dir)], check=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (kp_weights, line_weights):
        path = weights_dir / name
        if not path.exists():
            print(f"⬇️  Téléchargement des poids PnLCalib: {name}")
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(PNLCALIB_RELEASE + name, tmp)
            tmp.rename(path)
        paths.append(path)
    return repo_dir, paths[0], paths[1]


class PnLCalibrator:
    """Calibre une image de football : keypoints + lignes (HRNet) puis optimisation PnL"""

    def __init__(self, device: Optional[str] = None, repo_dir: Optional[Path] = None,
                 weights_dir: Optional[Path] = None, kp_threshold: float = 0.3434,
                 line_threshold: float = 0.7867, pnl_refine: bool = True,
                 kp_weights: str = DEFAULT_WEIGHTS["kp"], line_weights: str = DEFAULT_WEIGHTS["lines"]):
        import torch
        import yaml

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.kp_threshold = kp_threshold
        self.line_threshold = line_threshold
        self.pnl_refine = pnl_refine

        repo_dir, kp_path, line_path = ensure_pnlcalib(repo_dir, weights_dir, kp_weights, line_weights)
        self.repo_dir = repo_dir
        mods = self._import_pnlcalib(repo_dir)
        self._calib_cls = mods["FramebyFrameCalib"]
        self._kp_from_heatmap = mods["get_keypoints_from_heatmap_batch_maxpool"]
        self._lines_from_heatmap = mods["get_keypoints_from_heatmap_batch_maxpool_l"]
        self._coords_to_dict = mods["coords_to_dict"]
        self._complete_keypoints = mods["complete_keypoints"]

        cfg = yaml.safe_load(open(repo_dir / "config" / "hrnetv2_w48.yaml"))
        cfg_l = yaml.safe_load(open(repo_dir / "config" / "hrnetv2_w48_l.yaml"))
        self.model_kp = mods["get_cls_net"](cfg)
        self.model_kp.load_state_dict(torch.load(kp_path, map_location=self.device, weights_only=True))
        self.model_kp.to(self.device).eval()
        self.model_lines = mods["get_cls_net_l"](cfg_l)
        self.model_lines.load_state_dict(torch.load(line_path, map_location=self.device, weights_only=True))
        self.model_lines.to(self.device).eval()
        self._solvers = {}

    @staticmethod
    def _import_pnlcalib(repo_dir: Path) -> dict:
        """
        PnLCalib utilise des paquets de premier niveau ``utils`` et ``model`` : on les
        importe depuis son dossier sans les mélanger avec d'autres modules du même nom.
        """
        saved = {k: v for k, v in sys.modules.items()
                 if k in ("utils", "model") or k.startswith(("utils.", "model."))}
        for k in saved:
            del sys.modules[k]
        sys.path.insert(0, str(repo_dir))
        try:
            hr = importlib.import_module("model.cls_hrnet")
            hr_l = importlib.import_module("model.cls_hrnet_l")
            calib = importlib.import_module("utils.utils_calib")
            heat = importlib.import_module("utils.utils_heatmap")
            mods = {
                "get_cls_net": hr.get_cls_net,
                "get_cls_net_l": hr_l.get_cls_net,
                "FramebyFrameCalib": calib.FramebyFrameCalib,
                "get_keypoints_from_heatmap_batch_maxpool": heat.get_keypoints_from_heatmap_batch_maxpool,
                "get_keypoints_from_heatmap_batch_maxpool_l": heat.get_keypoints_from_heatmap_batch_maxpool_l,
                "coords_to_dict": heat.coords_to_dict,
                "complete_keypoints": heat.complete_keypoints,
            }
        finally:
            sys.path.remove(str(repo_dir))
            for k in [k for k in sys.modules if k in ("utils", "model") or k.startswith(("utils.", "model."))]:
                del sys.modules[k]
            sys.modules.update(saved)
        return mods

    def _solver(self, width: int, height: int):
        key = (width, height)
        if key not in self._solvers:
            self._solvers[key] = self._calib_cls(iwidth=width, iheight=height, denormalize=True)
        return self._solvers[key]

    def detect(self, image_bgr: np.ndarray):
        """Keypoints et extrémités de lignes du terrain (coordonnées normalisées)"""
        torch = self.torch
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != 960 or rgb.shape[0] != 540:
            rgb = cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        _, _, h, w = tensor.shape
        with torch.no_grad():
            heat_kp = self.model_kp(tensor)
            heat_l = self.model_lines(tensor)
        kp_coords = self._kp_from_heatmap(heat_kp[:, :-1, :, :])
        line_coords = self._lines_from_heatmap(heat_l[:, :-1, :, :])
        kp_dict = self._coords_to_dict(kp_coords, threshold=self.kp_threshold)
        lines_dict = self._coords_to_dict(line_coords, threshold=self.line_threshold)
        return self._complete_keypoints(kp_dict[0], lines_dict[0], w=w, h=h, normalize=True)

    def calibrate(self, image_bgr: np.ndarray) -> Optional[CameraCalibration]:
        """Calibre une image ; None si le terrain n'est pas assez visible"""
        height, width = image_bgr.shape[:2]
        kp_dict, lines_dict = self.detect(image_bgr)
        solver = self._solver(width, height)
        solver.update(kp_dict, lines_dict)
        try:
            result = solver.heuristic_voting(refine_lines=self.pnl_refine)
        except Exception:
            result = None
        if not result:
            return None
        extra = {k: result[k] for k in ("mode", "use_ransac", "calib_plane") if k in result}
        extra["n_keypoints"] = len(kp_dict)
        extra["n_lines"] = len(lines_dict)
        return CameraCalibration(result["cam_params"], rep_err=float(result["rep_err"]),
                                 image_size=(width, height), source="pnlcalib", extra=extra)
