"""
Détection des changements de plan (montage TV : ralentis, gros plans, autre caméra)

À 10 images/s, un panoramique garde presque le même contenu d'une image à
l'autre (beaucoup de pelouse, mêmes couleurs) ; une coupure change brutalement
la distribution des couleurs. On compare l'histogramme teinte/saturation de deux
images consécutives (corrélation) et la différence moyenne des pixels.
"""

from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np


def _signature(path: Path):
    img = cv2.imread(str(path))
    small = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return hist, gray


def detect_shot_cuts(frames: Sequence[Path], hist_threshold: float = 0.6,
                     pixel_threshold: float = 40.0, min_shot_frames: int = 5) -> List[int]:
    """
    Returns:
        index des images qui commencent un nouveau plan (jamais 0)
    """
    cuts: List[int] = []
    prev = None
    for i, f in enumerate(frames):
        cur = _signature(f)
        if prev is not None:
            corr = cv2.compareHist(prev[0], cur[0], cv2.HISTCMP_CORREL)
            diff = float(np.abs(prev[1] - cur[1]).mean())
            if corr < hist_threshold or (diff > pixel_threshold and corr < 0.85):
                if not cuts or i - cuts[-1] >= min_shot_frames:
                    cuts.append(i)
        prev = cur
    return cuts
