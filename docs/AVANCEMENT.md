# Avancement — décembre 2026

Branche : `claude/sam2-auto-player-tracking` (pas encore fusionnée dans `main`).

## Objectif
Outil open source pour clubs amateurs : vidéo de match → fichier de tracking des joueurs
(format SkillCorner) → métriques dont chaque calcul est documenté.
Étape 1 (en cours) : obtenir le fichier de tracking sur une vidéo de plusieurs minutes.

## Fait
- **Tracking sans perte d'identité** : YOLO11 détecte, SAM2 suit (masques propagés),
  traitement par blocs, ré-identification couleur + position, fusion des doublons,
  équipes par couleur de maillot (arbitre/gardiens à part). `eva2sport/tracking/auto_tracker.py`
- **Calibration du terrain** : PnLCalib (Gutiérrez-Pérez) en automatique, avec contrôle de
  vraisemblance ; caméra fixe (médoïde de plusieurs images) ou mobile (image clé toutes les
  0,5 s, interpolation, rejet des images clés incohérentes) ; repli sur un fichier de ≥ 4
  points image ↔ terrain. `eva2sport/calibration/`
- **Caméra mobile / montage TV** : détection des changements de plan, le suivi repart à
  chaque plan, raccord des morceaux par position sur le terrain. `eva2sport/match/shots.py`
- **Sortie** : `tracking.jsonl` (format SkillCorner Open Data, 10 images/s, mètres),
  `tracking.csv`, `match_data.json`, `metrics_players.csv`, `controle.mp4`,
  `tracklets_raw.json` (refaire la suite sans SAM2 : `--reuse-tracking`).
  `docs/OUTPUT_FORMAT.md`
- **Métriques physiques** : distance, distance par zone de vitesse, vitesse max, PSV-99,
  sprints. `docs/METRICS.md`
- **Commande unique** : `python -m eva2sport run video.mp4 --out outputs/x [--camera moving]`,
  `python -m eva2sport doctor`
- **Onyxia (SSP Cloud, Tesla T4)** : `scripts/onyxia_init.sh` (init du service, installation
  en arrière-plan), `scripts/setup_gpu.sh` (sans sudo, OpenCV headless, fp16 sur T4, SAM2
  base_plus), `scripts/onyxia_example.sh` (exemple YouTube 10:00–13:00).
- **Tests** : 33 tests unitaires (CPU, sans modèles) ; essai complet sur 1,5 s de la vidéo
  de démo (CPU) : 21 trajectoires, tous les fichiers produits.

## Vérifié / pas encore vérifié
- ✅ Installation sur Onyxia T4 (diagnostic `doctor` tout vert).
- ✅ Suivi sans changement d'identité sur un recadrage de 5 s (10 joueurs).
- ❌ PnLCalib sur la caméra amateur de la démo (fixe, grand angle, derrière le but) :
  échoue → calibration par points nécessaire pour ce type de caméra.
- ⏳ Premier essai GPU sur une vraie vidéo à caméra mobile : à faire (YouTube bloque les
  serveurs Onyxia : télécharger l'extrait sur son PC, le déposer dans `~/work/videos/exemple.mp4`,
  puis `bash scripts/onyxia_example.sh --test`).

## Prochaines étapes
1. Essai 30 s puis 3 min sur Onyxia : vitesse sur T4, tenue de la calibration et des identités
   (checklist dans `.claude/skills/match-inference/SKILL.md`).
2. Ré-identification sur longue absence (caméra mobile) : apparence + numéro de maillot.
3. Suivi du ballon, puis possession.
4. Calibration des caméras amateurs : outil de clic de points, puis affinage de PnLCalib
   sur des vues amateurs.
5. Très longues vidéos (match entier) : extraction par segments pour limiter le disque.
6. Interface « j'envoie ma vidéo, je reçois mes fichiers ».

## Licences
EVA2SPORT : MIT. PnLCalib : code GPL-3.0 et poids CC BY 4.0, téléchargés à l'installation
(jamais copiés dans le dépôt). SAM2 : Apache-2.0. YOLO11 (Ultralytics) : AGPL-3.0 — à
garder en tête pour une diffusion en service en ligne.
