# Métriques : comment chaque valeur est calculée

Toutes les métriques partent des positions de `tracking.jsonl` (mètres, `--fps` images/s).
Le code est dans `eva2sport/metrics/physical.py`, les seuils sont modifiables.

## Chaîne de mesure

1. **Point au sol** : médiane horizontale et bas du masque SAM2 du joueur (10 % inférieurs
   du masque), c'est-à-dire ses pieds.
2. **Projection** : ce point image est projeté sur le terrain par la calibration
   (homographie du plan du sol).
3. **Raccord** : deux morceaux de suivi sont attribués au même joueur si le second démarre
   moins de 10 s après la fin du premier, dans la même équipe, à une distance qu'un
   joueur peut parcourir (7 m/s × durée du trou + 2 m).
4. **Lissage** : filtre de Savitzky-Golay (ordre 2, fenêtre 0,7 s) ; les trous de moins de
   1 s sont comblés par interpolation linéaire (`is_detected = false`).

## Métriques par joueur (`metrics_players.csv`)

| Colonne | Calcul |
|---|---|
| `temps_suivi_s` | nombre d'images où le joueur a une position ÷ fps |
| `part_detecte` | part de ces images où il est réellement vu (non interpolé) |
| `distance_m` | somme des distances entre deux images consécutives. Un pas à plus de 12 m/s (43 km/h) est une erreur de mesure : il est ignoré |
| `pas_aberrants_ignores` | nombre de pas ignorés pour cette raison |
| `distance_par_min_m` | `distance_m` ÷ temps suivi en minutes |
| `distance_<zone>_m` | distance parcourue dans chaque zone de vitesse (ci-dessous) |
| `vitesse_max_kmh` | maximum de la vitesse lissée (moyenne glissante sur 0,5 s) |
| `psv99_kmh` | 99e centile de la vitesse lissée : une vitesse de pointe moins sensible à un pic isolé |
| `nb_sprints` | nombre d'épisodes d'au moins 1 s au-dessus de 25 km/h |

| Zone | Vitesse |
|---|---|
| `marche` | 0 – 7 km/h |
| `footing` | 7 – 15 km/h |
| `course` | 15 – 20 km/h |
| `haute_intensite` | 20 – 25 km/h |
| `sprint` | > 25 km/h |

## Limites à connaître

- La précision dépend d'abord de la calibration : une erreur de 1 m sur le terrain au
  fond de l'image devient une erreur de distance. Vérifiez `controle.mp4` (lignes du
  terrain projetées) avant d'exploiter les chiffres.
- Un joueur hors du champ de la caméra n'a pas de position : sa distance est sous-estimée.
- Le lissage enlève le bruit de mesure mais adoucit aussi les accélérations très brèves.
