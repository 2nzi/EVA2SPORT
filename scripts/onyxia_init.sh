#!/usr/bin/env bash
# Script d'initialisation Onyxia (SSP Cloud) pour EVA2SPORT
#
# Dans la configuration du service (vscode-pytorch-gpu) :
#   git.repositories : https://github.com/2nzi/EVA2SPORT.git (branche voulue)
#   init.personalInit : https://raw.githubusercontent.com/2nzi/EVA2SPORT/<branche>/scripts/onyxia_init.sh
#   init.personalInitArgs (optionnel) :
#       --sam2 base_plus          modèle SAM2 (tiny|small|base_plus|large, défaut : selon le GPU)
#       --example                 après l'installation, télécharge l'extrait YouTube d'exemple
#                                 et lance un essai de 30 s (scripts/onyxia_example.sh)
#
# Onyxia exécute ce script après le clone du dépôt et AVANT de démarrer VS Code, avec
# une limite d'environ 10 min : il rend donc la main tout de suite et l'installation
# (dépendances, modèles) continue en arrière-plan. Suivi : tail -f ~/work/eva2sport_setup.log
set -uo pipefail

WORK="${WORKSPACE_DIR:-$HOME/work}"
REPO="$WORK/EVA2SPORT"
LOG="$WORK/eva2sport_setup.log"
RUN_USER="${USERNAME:-onyxia}"
SAM2=""
EXAMPLE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --sam2) SAM2="$2"; shift 2 ;;
        --example) EXAMPLE=1; shift ;;
        *) echo "[eva2sport] argument ignoré: $1"; shift ;;
    esac
done

echo "[eva2sport] init Onyxia : installation en arrière-plan, journal $LOG"

# Dépôt absent (service sans git.repositories) : on le clone
if [[ ! -d "$REPO/.git" ]]; then
    git clone -b claude/sam2-auto-player-tracking https://github.com/2nzi/EVA2SPORT.git "$REPO" \
        || { echo "[eva2sport] clone impossible"; exit 0; }
fi

# Ce qui tourne en arrière-plan
JOB="cd '$REPO' && echo \"=== \$(date) ===\" && SAM2_SIZE='$SAM2' bash scripts/setup_gpu.sh \
     && touch '$WORK/.eva2sport_ready' && echo '✅ EVA2SPORT prêt'"
if [[ $EXAMPLE -eq 1 ]]; then
    JOB="$JOB && bash scripts/onyxia_example.sh --test"
fi
rm -f "$WORK/.eva2sport_ready"

# Message à l'ouverture de chaque terminal
cat >> "$HOME/.bashrc" <<BASHRC

# --- EVA2SPORT ---
if [[ -f "$WORK/.eva2sport_ready" ]]; then
    echo "⚽ EVA2SPORT prêt : cd $REPO && python -m eva2sport run <video.mp4> --out outputs/<nom>"
else
    echo "⏳ Installation d'EVA2SPORT en cours : tail -f $LOG"
fi
BASHRC

if [[ $(id -u) -eq 0 ]] && id -u "$RUN_USER" >/dev/null 2>&1; then
    chown "$RUN_USER" "$HOME/.bashrc" 2>/dev/null || true
    touch "$LOG" && chown "$RUN_USER" "$LOG"
    nohup setsid sudo -E -u "$RUN_USER" -H bash -c "$JOB" >> "$LOG" 2>&1 < /dev/null &
else
    nohup setsid bash -c "$JOB" >> "$LOG" 2>&1 < /dev/null &
fi
echo "[eva2sport] installation lancée (pid $!)"
exit 0
