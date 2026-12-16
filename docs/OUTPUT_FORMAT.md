# Format de sortie (`eva2sport run`)

Une exécution produit, dans le dossier `--out` :

| Fichier | Contenu |
|---|---|
| `tracking.jsonl` | Une ligne JSON par image analysée (format SkillCorner Open Data) |
| `tracking.csv` | Les mêmes positions en tableau, une ligne par joueur et par image |
| `match_data.json` | Métadonnées : terrain, équipes, joueurs, calibration, paramètres et temps de calcul |
| `metrics_players.csv` | Métriques physiques par joueur (voir [METRICS.md](METRICS.md)) |
| `calibration.json` | Caméra fixe : calibration utilisée (réutilisable avec `--calib` pour la même caméra) |
| `calibration_keyframes.json` | Caméra mobile : calibration de chaque image clé et changements de plan |
| `tracklets_raw.json` | Sortie brute de SAM2 : permet de refaire la suite avec `--reuse-tracking` sans relancer SAM2 |
| `controle.mp4` | Vidéo de contrôle : numéros sur l'image, lignes du terrain projetées, mini-carte |
| `masks.jsonl` | (option `--save-masks`) masques SAM2 en RLE COCO, une ligne par image |

## Repère du terrain

- Unité : mètre. Origine : **centre du terrain**.
- `x` le long de la longueur (−52,5 à +52,5 pour 105 m), `y` le long de la largeur (−34 à +34).
- Même convention que PnLCalib / SoccerNet. Par rapport à SkillCorner, seul le sens des
  axes peut différer selon le côté où est placée la caméra.

## `tracking.jsonl`

```json
{
  "frame": 0,
  "timestamp": "00:00:00.00",
  "period": 1,
  "ball_data": {"x": null, "y": null, "z": null, "is_detected": null},
  "possession": {"player_id": null, "group": null},
  "image_corners_projection": {"x_top_left": -40.1, "y_top_left": 39.0, "...": "..."},
  "player_data": [
    {"x": -12.31, "y": 4.02, "player_id": 3, "is_detected": true}
  ]
}
```

- Fréquence : `--fps` (10 par défaut, comme SkillCorner).
- `is_detected: false` : position interpolée sur un trou de moins de 1 s.
- `ball_data` et `possession` sont vides à cette étape (le ballon n'est pas encore suivi).
- `image_corners_projection` : zone du terrain vue par la caméra (`null` sans calibration).

## `match_data.json` → `players`

```json
{"player_id": 3, "trackable_object": 3, "team_id": 1, "role": "player",
 "jersey_color": "#c83232", "start_frame": 0, "end_frame": 5999,
 "n_frames": 5980, "n_frames_detected": 5902, "source_track_ids": [3, 27],
 "metrics": {"distance_m": 612.4, "...": "..."}}
```

- `team_id` : 1 ou 2, regroupement automatique par couleur de maillot (les numéros
  d'équipe ne disent pas qui joue à domicile).
- `role` : `player`, ou `other` pour les tenues qui ne ressemblent à aucune des deux
  équipes (arbitre, gardiens...).
- `source_track_ids` : morceaux de suivi SAM2 raccordés pour former ce joueur
  (un raccord = le joueur a été perdu puis retrouvé).
