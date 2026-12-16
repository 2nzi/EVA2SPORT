#!/usr/bin/env bash
# Exemple de bout en bout sur une vidéo YouTube (caméra qui bouge)
#
#   bash scripts/onyxia_example.sh --test      # télécharge + essai sur 30 s
#   bash scripts/onyxia_example.sh --full      # télécharge + les 3 minutes
#
# Variables : VIDEO_URL, SECTION (défaut 10:00-13:00), NAME
set -euo pipefail
cd "$(dirname "$0")/.."

VIDEO_URL="${VIDEO_URL:-https://www.youtube.com/watch?v=KgQquW68E-Q}"
SECTION="${SECTION:-10:00-13:00}"
NAME="${NAME:-exemple}"
MODE="${1:---test}"
VIDEO="${HOME}/work/videos/${NAME}.mp4"
PY="${PYTHON:-python}"

mkdir -p "$(dirname "$VIDEO")"
if [[ ! -s "$VIDEO" ]]; then
    $PY -m pip install -q -U yt-dlp
    FFMPEG="$($PY -c 'from eva2sport.match.hardware import ffmpeg_exe; print(ffmpeg_exe())')"
    echo "⬇️  Téléchargement de $VIDEO_URL ($SECTION)"
    $PY -m yt_dlp -f "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]" \
        --download-sections "*${SECTION}" --ffmpeg-location "$FFMPEG" \
        --merge-output-format mp4 -o "$VIDEO" "$VIDEO_URL"
fi

case "$MODE" in
    --test) $PY -m eva2sport run "$VIDEO" --out "outputs/${NAME}_30s" --camera moving --duration 30 ;;
    --full) $PY -m eva2sport run "$VIDEO" --out "outputs/${NAME}" --camera moving ;;
    *) echo "Usage: $0 [--test|--full]"; exit 1 ;;
esac
