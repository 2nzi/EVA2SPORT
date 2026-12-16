"""
Détecteur de joueurs basé sur YOLO (Ultralytics)

YOLO sert uniquement à *trouver* les joueurs (initialisation et nouveaux
entrants). L'identité des joueurs dans le temps est gérée par SAM2
(voir ``eva2sport.tracking.auto_tracker``).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Classes COCO utiles
COCO_PERSON = 0
COCO_SPORTS_BALL = 32


@dataclass
class Detection:
    """Une détection YOLO dans le repère image (pixels)"""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = COCO_PERSON

    @property
    def box(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.float32)

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def width(self) -> float:
        return self.x2 - self.x1


class PlayerDetector:
    """Wrapper YOLO avec les filtres utiles au sport (taille, zones ignorées)"""

    def __init__(self,
                 weights: str = "yolo11m.pt",
                 confidence: float = 0.35,
                 image_size: int = 1280,
                 min_box_height: int = 20,
                 ignore_regions: Optional[Sequence[Sequence[float]]] = None,
                 device: Optional[str] = None):
        """
        Args:
            weights: Poids YOLO (chemin local ou nom Ultralytics, ex: ``yolo11m.pt``)
            confidence: Seuil de confiance minimum
            image_size: Taille d'inférence YOLO (1280 conseillé : joueurs petits en plan large)
            min_box_height: Hauteur minimum d'une boîte (px) pour être retenue
            ignore_regions: Zones à ignorer ``[x1, y1, x2, y2]`` (pixels, ou fractions
                de l'image si toutes les valeurs sont <= 1). Utile pour un tableau
                des scores ou une incrustation.
            device: Device torch (None = auto)
        """
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError("❌ Ultralytics non installé : pip install ultralytics") from e

        self.weights = str(weights)
        self.model = YOLO(self.weights)
        self.confidence = confidence
        self.image_size = image_size
        self.min_box_height = min_box_height
        self.ignore_regions = [list(map(float, r)) for r in (ignore_regions or [])]
        self.device = device

    def _resolve_regions(self, width: int, height: int) -> List[List[float]]:
        regions = []
        for r in self.ignore_regions:
            if all(v <= 1.0 for v in r):
                regions.append([r[0] * width, r[1] * height, r[2] * width, r[3] * height])
            else:
                regions.append(r)
        return regions

    def _use_half(self) -> bool:
        """Demi-précision sur GPU (2× plus rapide sur T4, sans perte notable)"""
        import torch
        return torch.cuda.is_available() and (self.device is None or "cpu" not in str(self.device))

    def detect(self, image_bgr: np.ndarray, classes: Sequence[int] = (COCO_PERSON,)) -> List[Detection]:
        """Détecte les objets d'une image BGR (format OpenCV)"""
        h, w = image_bgr.shape[:2]
        kwargs = dict(classes=list(classes), imgsz=self.image_size,
                      conf=self.confidence, verbose=False)
        if self.device is not None:
            kwargs["device"] = self.device
        if self._use_half():
            kwargs["half"] = True
        result = self.model.predict(image_bgr, **kwargs)[0]

        regions = self._resolve_regions(w, h)
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            det = Detection(x1, y1, x2, y2, float(box.conf), int(box.cls))
            if det.class_id == COCO_PERSON and det.height < self.min_box_height:
                continue
            cx, cy = det.center
            if any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regions):
                continue
            detections.append(det)
        return detections

    def detect_file(self, image_path: Path, classes: Sequence[int] = (COCO_PERSON,)) -> List[Detection]:
        import cv2
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"❌ Image illisible: {image_path}")
        return self.detect(image, classes)
