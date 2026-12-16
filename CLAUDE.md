# EVA2SPORT — notes pour Claude

Objectif : outil open source pour clubs amateurs. Vidéo de match → fichier de tracking
des joueurs (format SkillCorner) → métriques dont le calcul est documenté.

## Architecture

- `eva2sport/match/` : **pipeline principale** (`eva2sport run`). `pipeline.py` enchaîne
  extraction (ffmpeg, 10 fps) → calibration → tracking → projection → raccord/lissage →
  export (`export.py`) → vidéo de contrôle (`render.py`).
- `eva2sport/tracking/auto_tracker.py` : YOLO détecte, SAM2 suit. SAM2 n'accepte pas de
  nouvel objet en cours de propagation, d'où le traitement par blocs (`chunk_size`) :
  chaque bloc repart des derniers masques (même identité) + nouvelles détections YOLO.
- `eva2sport/calibration/` : `camera.py` (géométrie, sans dépendance lourde),
  `pnlcalib.py` (wrapper PnLCalib, code GPL cloné dans `third_party/`, jamais copié dans
  le dépôt), `video.py` (caméra fixe : médoïde de plusieurs images ; caméra mobile : images clés).
- `eva2sport/metrics/physical.py` : métriques physiques, documentées dans `docs/METRICS.md`.
- L'ancien mode (`eva2sport/pipeline.py`, projets `data/videos/<nom>_config.json`) reste
  pour les annotations manuelles de l'application EVA2SPORT.

## Conventions

- Terrain en mètres, origine au centre, x = longueur, y = largeur (PnLCalib/SoccerNet).
- Messages et docs en français ; code et noms de variables en anglais sauf existant.
- Toute nouvelle métrique : formule et seuils dans `docs/METRICS.md`, test dans `tests/`.
- Le format de sortie est versionné (`FORMAT_VERSION` dans `match/export.py`) et décrit
  dans `docs/OUTPUT_FORMAT.md` : le mettre à jour à chaque changement.

## Commandes

```bash
bash scripts/setup_gpu.sh                    # installation machine GPU
eva2sport doctor                             # vérification
eva2sport run video.mp4 --out outputs/x      # traitement
python -m pytest -q tests/                   # tests (CPU, sans modèles)
```

## Pièges connus

- PnLCalib est entraîné sur des images TV : sur une caméra amateur (grand angle, derrière
  le but, en hauteur) il échoue souvent. `is_plausible()` rejette les résultats absurdes ;
  il faut alors une calibration par points (`--calib`, ≥ 4 points image ↔ terrain).
- Caméra mobile (`--camera moving`) : `match/shots.py` détecte les changements de plan,
  `plan_chunks` ne fait jamais traverser un bloc SAM2 à travers une coupure, et
  `CalibrationTrack` n'interpole pas d'un plan à l'autre. Un joueur hors champ plus de
  10 s reçoit un nouvel identifiant (pas encore de ré-identification par numéro).
- Sur CPU SAM2 est inutilisable au-delà de quelques secondes (≈ 1 min/image avec 20 joueurs).
- Ne jamais conseiller `pip install -e .` seul sur un serveur : ultralytics réinstalle
  `opencv-python`, qui exige `libGL.so.1` (absente sans sudo). Passer par
  `scripts/setup_gpu.sh`, ou réinstaller ensuite `opencv-python-headless` avec
  `--force-reinstall --no-deps` (c'est ce que fait `onyxia_example.sh` si `import cv2` échoue).
- PnLCalib a des paquets `utils`/`model` au premier niveau : l'import est isolé dans
  `pnlcalib.py`, ne pas l'ajouter au `sys.path` global.

## Machine de calcul : Onyxia (SSP Cloud)

- Service `vscode-python-gpu`, **Tesla T4 16 Go** (capacité 7.5 : pas de bf16 → fp16),
  dépôt dans `~/work/EVA2SPORT` (seul `~/work` est persistant), pas de `sudo`.
- `match/hardware.py` choisit automatiquement : fp16 + SAM2 `base_plus` sur T4,
  ffmpeg de `imageio-ffmpeg` si absent du système.
- Démarrage : `init.personalInit` = URL brute de `scripts/onyxia_init.sh`. Onyxia l'exécute
  après le clone et avant VS Code (limite ~10 min, startupProbe) : il rend la main tout de
  suite et lance `setup_gpu.sh` en arrière-plan (journal `~/work/eva2sport_setup.log`,
  marqueur `~/work/.eva2sport_ready`). L'environnement Python de l'image n'est pas
  persistant : les paquets sont réinstallés à chaque démarrage, les modèles restent dans `~/work`.
- Vidéos : les déposer dans `~/work` ou les copier depuis le stockage S3 d'Onyxia
  (`mc cp s3/<bucket>/match.mp4 ~/work/videos/`). Attention : `mc` est absent du service
  `vscode-pytorch-gpu`. En revanche, `scripts/onyxia_example.sh` télécharge bien depuis
  YouTube grâce à deno (vérifié le 16/12/2026).
- Disque : ~0,1–0,2 Mo par image extraite (10 images/s) → ~1 Go pour 10 min de vidéo
  1080p ; les images sont supprimées à la fin sauf `--keep-frames`.
- Les résultats de l'utilisateur reviennent par copier-coller ou via un commit : Claude
  (session cloud) n'a pas accès directement à la machine Onyxia.
