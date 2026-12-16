#!/usr/bin/env bash
# Installation sur une machine GPU Linux : Onyxia (vscode-python-gpu), Colab, RunPod,
# serveur du club... Aucun droit administrateur nécessaire.
#
#   git clone https://github.com/2nzi/EVA2SPORT.git && cd EVA2SPORT
#   bash scripts/setup_gpu.sh                  # taille SAM2 choisie selon le GPU
#   SAM2_SIZE=large bash scripts/setup_gpu.sh  # forcer un modèle
#
# Puis :  eva2sport run ma_video.mp4 --out outputs/ma_video
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
say() { echo -e "\033[1;36m[eva2sport]\033[0m $*"; }

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader \
    || say "⚠️  Pas de GPU NVIDIA visible : ça marchera, mais très lentement"

# 1. Environnement Python
#    - un PyTorch qui voit déjà le GPU (image Onyxia pytorch, Colab) est réutilisé
#    - sinon : l'environnement actif (venv/conda), ou un .venv créé ici
if $PY -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    say "PyTorch avec GPU déjà présent : installation dans l'environnement courant"
elif [ -n "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]; then
    say "Installation dans l'environnement actif (${VIRTUAL_ENV:-$CONDA_PREFIX})"
else
    [ -d .venv ] || { say "Création de .venv"; $PY -m venv .venv; }
    source .venv/bin/activate
    PY=python
fi
$PY -m pip install -q --upgrade pip wheel

say "Installation d'EVA2SPORT et de ses dépendances (PyTorch CUDA inclus si absent)"
$PY -m pip install -q -e .
say "Installation de SAM2"
# Sans isolation de build : sinon pip retélécharge PyTorch (~3 Go) juste pour construire SAM2
$PY -m pip install -q setuptools
SAM2_BUILD_CUDA=0 $PY -m pip install -q --no-build-isolation "sam-2 @ git+https://github.com/facebookresearch/sam2.git"

# OpenCV sans interface graphique : ultralytics tire opencv-python, qui exige libGL
# (absente des serveurs sans écran et impossible à installer sans sudo)
$PY -m pip uninstall -y -q opencv-python opencv-contrib-python opencv-contrib-python-headless 2>/dev/null || true
$PY -m pip install -q --force-reinstall --no-deps "opencv-python-headless>=4.10.0"
$PY -c "import cv2; print('OpenCV', cv2.__version__)"

# 2. Modèles : SAM2 (taille adaptée au GPU), YOLO11m, PnLCalib
mkdir -p checkpoints
say "Téléchargement des modèles"
SAM2_SIZE="${SAM2_SIZE:-}" $PY - <<'PYEOF'
import os, shutil, pathlib
from eva2sport.match.hardware import gpu_profile
from eva2sport.tracking.sam2_tracker import ensure_sam2_checkpoint
from eva2sport.config import Config
from eva2sport.calibration.pnlcalib import ensure_pnlcalib
from types import SimpleNamespace

size = os.environ.get("SAM2_SIZE") or gpu_profile()["sam2_model"]
_, ckpt = Config.SAM2_MODELS[size]
ensure_sam2_checkpoint(SimpleNamespace(checkpoint_path=pathlib.Path("checkpoints") / ckpt,
                                       sam2_checkpoint_url=Config.SAM2_DOWNLOAD_URL + ckpt))
print(f"SAM2 {size} prêt")
if not pathlib.Path("checkpoints/yolo11m.pt").exists():
    from ultralytics import YOLO
    YOLO("yolo11m.pt")
    if pathlib.Path("yolo11m.pt").exists():
        shutil.move("yolo11m.pt", "checkpoints/yolo11m.pt")
ensure_pnlcalib()
PYEOF

# 3. Vérification
$PY -m eva2sport.cli doctor
say "✅ Prêt. Exemple : eva2sport run ma_video.mp4 --out outputs/ma_video --start 600 --duration 120"
