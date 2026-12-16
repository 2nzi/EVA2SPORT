---
name: match-inference
description: Lancer EVA2SPORT sur une vidéo de match (machine GPU) et vérifier la qualité du fichier de tracking produit. À utiliser pour un test d'inférence, analyser une sortie `eva2sport run`, ou diagnostiquer pertes d'identité / mauvaise calibration.
---

# Inférence sur un match et contrôle qualité

## 1. Lancer

```bash
eva2sport doctor
# Essai court d'abord (2 min) pour valider calibration et identités
eva2sport run match.mp4 --out outputs/essai --start 600 --duration 120
# Puis le match entier (ou une mi-temps : --period 2 --start <début 2e MT>)
eva2sport run match.mp4 --out outputs/match --calib outputs/essai/calibration.json
```

**Caméra qui bouge** (diffusion TV, caméra qui suit le jeu, Veo/Pixellot en mode
panoramique) : ajouter `--camera moving` et **ne pas** passer `--calib`. La calibration
est refaite toutes les 0,5 s (`--calib-every`) et les changements de plan (ralentis,
gros plans) sont détectés : le suivi repart de zéro à chaque plan, puis les morceaux
sont raccordés par leur position sur le terrain.

Si la calibration automatique échoue (message « Calibration automatique impossible »),
créer un fichier de points : au moins 4 repères visibles et répartis (coins de surface,
intersection ligne médiane / touche, centre), coordonnées terrain avec origine au centre :

```json
{"image_size": [1920, 1080], "points": [{"image": [u, v], "pitch": [x, y]}, ...]}
```

Repères utiles (terrain 105 × 68) : coin de surface (±36, ±20,16), coin de 6 m
(±47, ±9,16), point de penalty (±41,5, 0), centre (0, 0), milieu de touche (0, ±34),
poteau de corner (±52,5, ±34).

## 2. Contrôler la sortie

Lire `match_data.json` → `processing` puis :

```python
import json, pandas as pd
m = json.load(open("outputs/match/match_data.json"))
p = pd.DataFrame(m["players"])
print(m["processing"]["tracker_stats"], m["processing"]["tracklets_discarded"])
print(p[["player_id", "team_id", "role", "n_frames", "n_frames_detected", "source_track_ids"]])
t = pd.read_csv("outputs/match/tracking.csv")
print(t.groupby("frame").player_id.count().describe())   # joueurs suivis par image
```

Signaux d'alerte :
- **Calibration** : `calibration.rep_err` > 10 px, ou lignes mal placées dans `controle.mp4`.
  Caméra mobile : part d'images clés calibrées (`calibration.plausible / attempted`) et
  `shot_cuts` (des coupures toutes les 2 s = faux positifs du détecteur de plans).
- **Identités** : nombre de `player_id` ≫ 22 + arbitres → pertes d'identité ; regarder
  combien de morceaux sont raccordés (`source_track_ids`) et `tracker_stats` (`reidentified`, `duplicates_removed`, `lost_events`).
- **Équipes** : déséquilibre fort entre `team_id` 1 et 2, ou beaucoup de `role: other`.
- **Métriques** : `vitesse_max_kmh` > 36 ou `pas_aberrants_ignores` élevés → bruit de
  projection (calibration) ou saut d'identité.

Extraire des images de `controle.mp4` aux instants suspects
(`ffmpeg -ss <t> -i controle.mp4 -frames:v 1 f.jpg`) et les regarder avant de conclure.

## 3. Réglages utiles

| Problème | Réglage |
|---|---|
| Mémoire GPU insuffisante | `--sam2-model base_plus` ou `small`, `--chunk-size 20` |
| Joueurs lointains manqués | `--confidence 0.25` |
| Spectateurs / remplaçants suivis | calibration correcte (filtre « sur le terrain ») ou `--ignore-regions` |
| Incrustations (score, logo) | `--ignore-regions '[[0,0,0.3,0.1]]'` (fractions de l'image) |
