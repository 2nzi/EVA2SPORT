#!/usr/bin/env bash
# Exemple de bout en bout sur une vidéo YouTube (caméra qui bouge)
#
#   bash scripts/onyxia_example.sh --test      # télécharge + essai sur 30 s
#   bash scripts/onyxia_example.sh --full      # télécharge + les 3 minutes
#   TRACKER=sam3 bash scripts/onyxia_example.sh --test   # même essai avec SAM 3
#
# Variables : VIDEO_URL, SECTION (défaut 10:00-13:00), NAME, TRACKER (sam2 ou sam3)
set -euo pipefail
cd "$(dirname "$0")/.."

VIDEO_URL="${VIDEO_URL:-https://www.youtube.com/watch?v=KgQquW68E-Q}"
SECTION="${SECTION:-10:00-13:00}"
NAME="${NAME:-exemple}"
MODE="${1:---test}"
VIDEO="${HOME}/work/videos/${NAME}.mp4"
PY="${PYTHON:-python}"

# Un `pip install` (ultralytics) peut remettre opencv-python, qui exige libGL (absente
# sans sudo) : on revient alors à la version sans interface graphique
if ! $PY -c "import cv2" 2>/dev/null; then
    echo "🔧 OpenCV : remplacement par opencv-python-headless (libGL absente)"
    $PY -m pip uninstall -y -q opencv-python opencv-contrib-python opencv-contrib-python-headless 2>/dev/null || true
    $PY -m pip install -q --force-reinstall --no-deps "opencv-python-headless>=4.10.0"
fi

mkdir -p "$(dirname "$VIDEO")"
if [[ ! -s "$VIDEO" ]]; then
    # yt-dlp a besoin d'un moteur JavaScript (deno) pour les liens YouTube, sinon 403
    $PY -m pip install -q -U "yt-dlp[default]" deno
    DENO="$(command -v deno || true)"
    if [[ -z "$DENO" ]]; then
        DENO="$($PY - <<'PYEOF'
import os, sysconfig, glob
for d in (sysconfig.get_path("scripts"), os.path.expanduser("~/.local/bin")):
    hits = glob.glob(os.path.join(d, "deno"))
    if hits:
        print(hits[0]); break
PYEOF
)"
    fi
    JS=()
    if [[ -n "$DENO" ]]; then
        JS=(--js-runtimes "deno:$DENO")
        echo "JavaScript : $DENO"
    else
        echo "⚠️  deno introuvable : YouTube risque de refuser le téléchargement (403)"
    fi
    FFMPEG="$($PY -c 'from eva2sport.match.hardware import ffmpeg_exe; print(ffmpeg_exe())')"
    echo "⬇️  Téléchargement de $VIDEO_URL ($SECTION)"
    # H.264 (avc1) de préférence : décodé partout, contrairement à l'AV1
    if ! $PY -m yt_dlp "${JS[@]}" \
        -f "bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]" \
        --download-sections "*${SECTION}" --force-keyframes-at-cuts \
        --ffmpeg-location "$FFMPEG" --merge-output-format mp4 \
        --retries 5 --fragment-retries 5 -o "$VIDEO" "$VIDEO_URL"; then
        rm -f "$VIDEO" "$VIDEO".part*
        cat <<MSG

❌ YouTube refuse le téléchargement depuis ce serveur.
   Solution : téléchargez l'extrait sur votre ordinateur, puis glissez-le dans VS Code
   (dossier ~/work/videos/) sous le nom ${NAME}.mp4, et relancez :
       bash scripts/onyxia_example.sh $MODE
MSG
        exit 1
    fi
fi

# TRACKER=sam3 : suivi avec SAM 3 (installer d'abord : bash scripts/setup_sam3.sh)
TRACKER="${TRACKER:-sam2}"
SUFFIX=""
[[ "$TRACKER" != "sam2" ]] && SUFFIX="_${TRACKER}"
export HF_HOME="${HF_HOME:-$HOME/work/.cache/huggingface}"

case "$MODE" in
    --test) $PY -m eva2sport run "$VIDEO" --out "outputs/${NAME}_30s${SUFFIX}" --camera moving --duration 30 --tracker "$TRACKER" ;;
    --full) $PY -m eva2sport run "$VIDEO" --out "outputs/${NAME}${SUFFIX}" --camera moving --tracker "$TRACKER" ;;
    *) echo "Usage: $0 [--test|--full]"; exit 1 ;;
esac
