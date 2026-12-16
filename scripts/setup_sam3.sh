#!/usr/bin/env bash
# Installation de SAM 3 (Meta) pour `eva2sport run ... --tracker sam3`
#
#   1. Demander l'accès aux poids : https://huggingface.co/facebook/sam3.1  (et facebook/sam3)
#   2. Créer un jeton « read » : https://huggingface.co/settings/tokens
#   3. export HF_TOKEN=hf_...   (ou : hf auth login)
#   4. bash scripts/setup_sam3.sh
#
# Le code SAM 3 (licence SAM, propre à Meta) est cloné dans third_party/sam3, jamais
# copié dans le dépôt. Les poids vont dans ~/work/.cache/huggingface (persistant sur Onyxia).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
say() { echo -e "\033[1;36m[sam3]\033[0m $*"; }
export HF_HOME="${HF_HOME:-$HOME/work/.cache/huggingface}"
mkdir -p "$HF_HOME"

# 1. Code SAM 3
if [ ! -d third_party/sam3/.git ]; then
    say "Clonage de SAM 3 dans third_party/sam3"
    mkdir -p third_party
    git clone --depth 1 https://github.com/facebookresearch/sam3.git third_party/sam3
else
    say "Mise à jour de SAM 3"
    git -C third_party/sam3 pull --ff-only || true
fi
# Sans les dépendances : on garde le PyTorch CUDA déjà installé
$PY -m pip install -q --no-deps -e third_party/sam3
# Dépendances de SAM 3 sauf torch/torchvision, OpenCV avec interface graphique et numpy
# (SAM 3 demande numpy<2, introuvable pour Python 3.14 : on garde le numpy 2 installé)
DEPS="$($PY - <<'PYEOF'
import tomllib
deps = tomllib.load(open("third_party/sam3/pyproject.toml", "rb"))["project"]["dependencies"]
skip = ("torch", "torchvision", "torchaudio", "opencv-python", "numpy")
print(" ".join(f'"{d}"' for d in deps if not d.replace("_", "-").lower().startswith(skip)))
PYEOF
)"
[ -n "$DEPS" ] && eval $PY -m pip install -q $DEPS

# OpenCV sans libGL (voir setup_gpu.sh)
$PY -m pip uninstall -y -q opencv-python opencv-contrib-python 2>/dev/null || true
$PY -m pip install -q --force-reinstall --no-deps "opencv-python-headless>=4.10.0"

# 2. Vérifications : PyTorch, bf16 (SAM 3 calcule en bfloat16), accès Hugging Face
$PY - <<'PYEOF'
import sys, torch
v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
print(f"PyTorch {torch.__version__}", "✅" if v >= (2, 7) else "❌ SAM 3 demande PyTorch ≥ 2.7")
if not torch.cuda.is_available():
    sys.exit("❌ Pas de GPU visible")
p = torch.cuda.get_device_properties(0)
print(f"GPU {p.name}, capacité {p.major}.{p.minor}")
try:
    a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    (a @ a).float().sum().item()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.nn.functional.scaled_dot_product_attention(a[None, None], a[None, None], a[None, None])
    msg = "✅ bfloat16 utilisable" + (" (émulé sur ce GPU : plus lent)" if p.major < 8 else "")
    print(msg)
except Exception as e:
    sys.exit(f"❌ bfloat16 indisponible sur ce GPU ({e}) : SAM 3 ne pourra pas tourner ici")
PYEOF

if [ -z "${HF_TOKEN:-}" ] && ! $PY -c "from huggingface_hub import whoami; whoami()" >/dev/null 2>&1; then
    say "❌ Pas connecté à Hugging Face : export HF_TOKEN=hf_... (après avoir obtenu l'accès"
    say "   sur https://huggingface.co/facebook/sam3.1), puis relancez ce script."
    exit 1
fi

# 3. Téléchargement des poids et chargement d'essai
say "Téléchargement des poids SAM 3.1 et chargement d'essai"
$PY - <<'PYEOF'
from eva2sport.tracking.sam3_tracker import load_sam3_predictor
load_sam3_predictor("sam3.1")
print("✅ SAM 3.1 prêt")
PYEOF
say "Terminé. Essai : TRACKER=sam3 bash scripts/onyxia_example.sh --test"
