# EVA2SPORT⚽

[![Install Status](https://img.shields.io/badge/install-automatic-green)](./install.ps1)
[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/pytorch-2.5+-orange)](https://pytorch.org)



## 🎬 Résultat en action

https://github.com/user-attachments/assets/49f97043-2ef4-4dae-baa9-35fb35d7be2f

*Pipeline de segmentation vidéo avec SAM2 pour l'analyse sportive*

---


<br>



## ⚡ Nouveau : du match au fichier de tracking en une commande

```bash
git clone https://github.com/2nzi/EVA2SPORT.git && cd EVA2SPORT
bash scripts/setup_gpu.sh          # machine Linux avec GPU NVIDIA
source .venv/bin/activate
eva2sport run mon_match.mp4 --out outputs/mon_match
```

| Étape | Méthode |
|---|---|
| Détection des joueurs | YOLO11 |
| Suivi sans perte d'identité | SAM2 (masques propagés image par image, ré-identification couleur + position) |
| Calibration du terrain | PnLCalib (automatique) ou 4+ points cliqués une fois par caméra (`--calib`) |
| Sortie | `tracking.jsonl` au format SkillCorner (10 images/s, mètres), CSV, métriques physiques |

- Format des fichiers : [docs/OUTPUT_FORMAT.md](docs/OUTPUT_FORMAT.md)
- Calcul de chaque métrique (distance, zones de vitesse, sprints) : [docs/METRICS.md](docs/METRICS.md)
- Pas encore inclus : suivi du ballon, numéros de maillot, possession.

Licences : EVA2SPORT est sous MIT. PnLCalib (GPL-3.0, poids CC BY 4.0) n'est pas inclus
dans le dépôt : il est téléchargé à l'installation.

<br>

## 🎬 Tutoriels

Retrouver un **[tutoriel vidéo complet](docs/README.md)** complet : isntallation et utilisation colab et locale.


<br>

## 🎯 Recommandations d'utilisation

### 🤔 **Quel mode choisir ?**

| Votre situation | Mode recommandé | Avantages |
|-----------------|-----------------|-----------|
| 🖥️ **Pas de GPU puissant** <br/> *(GPU intégré, ancien GPU, ou CPU uniquement)* | 🌐 **Google Colab** | GPU A100, installation automatique, simplicité |
| 💪 **GPU puissant disponible** <br/> *(RTX 3070+, RTX 4060+ idéalement)* | 💻 **Pipeline locale** | Performance maximale, contrôle total, pas de limite de temps |

<br>


### 🚀 **Installation selon votre choix**

#### 🌐 **Mode Google Colab (GPU faible/absent)**

**Aucune installation nécessaire !** 
- Utilisez directement : **[SAM_EVA2PERF_COLAB.ipynb](notebook/SAM_EVA2PERF_COLAB.ipynb)**
- GPU (à louer) fourni par Google : 100 crédit = 10€ | L4 ~ 2 credit/h | A100 ~ 7 credit/h
- Installation automatique de toutes les dépendances

<br>

### 💻 **Mode Pipeline locale**

#### 🚀 Installation préalable

### 📋 Étape 1 : Installer Git (si nécessaire)

**Vérifiez d'abord si Git est installé :**
```powershell
git --version
```

**Si Git n'est pas installé :**
```powershell
# Option 1 : Téléchargement direct (recommandé)
# https://git-scm.com/download/win

# Option 2 : Via winget (Windows 10/11)
winget install Git.Git
```

### 📋 Étape 2 : Récupérer le projet

```powershell
# Cloner le projet
git clone https://github.com/2nzi/EVA2SPORT.git
cd EVA2SPORT
```

---

### 📋 Étape 3 : Lancer l'installation de l'environnement

Ouvrir le projet dans votre IDE et ouvrir un terminal à l'interieur

```powershell
# Installation automatique complète et activation de l'env
.\install.ps1

# Vérification de votre GPU
# uv run python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

**L'installation se charge automatiquement de :**
- ✅ Installer uv (gestionnaire de paquets Python moderne)
- ✅ Détecter et configurer votre GPU automatiquement  
- ✅ Installer Python 3.10+ si nécessaire
- ✅ Télécharger le modèle SAM2 (~2GB)
- ✅ Configurer l'environnement complet

*⏱️ Temps d'installation : 5-15 minutes selon votre connexion*

---

<br>


## 🆕 Tracking automatique des joueurs (YOLO + SAM2)

Plus besoin de cliquer chaque joueur : **YOLO détecte les joueurs**, **SAM2 garde leur identité**.

| | YOLO seul | EVA2SPORT auto (YOLO + SAM2) |
|---|---|---|
| Trouver les joueurs | ✅ | ✅ (YOLO) |
| Garder le même ID après un croisement / une occlusion | ❌ change souvent | ✅ mémoire de masques SAM2 |
| Joueur qui entre dans le champ | ✅ | ✅ re-détection YOLO à chaque bloc |
| Joueur qui disparaît puis revient | ❌ nouvel ID | ✅ ré-identification (position + couleur du maillot) |
| Équipes | ❌ | ✅ regroupement par couleur de maillot |

```bash
# Une vidéo dans data/videos/ma_video.mp4 suffit
python examples/auto_tracking.py ma_video

# Autour d'un événement, modèle SAM2 large (GPU)
python examples/auto_tracking.py ma_video --event 959.7 --before 3 --after 3 --sam2-model large

# Ignorer une incrustation (tableau des scores...) : fractions de l'image
python examples/auto_tracking.py ma_video --ignore-region 0.37 0.63 0.63 1.0
```

```python
from eva2sport import EVA2SportPipeline

pipeline = EVA2SportPipeline("ma_video", tracking_mode="auto", sam2_model="large", chunk_size=30)
results = pipeline.run_full_pipeline(export_video=True)
```

**Comment ça marche :** la vidéo est traitée par blocs de `chunk_size` frames. Au début de chaque bloc,
chaque joueur suivi est ré-injecté dans SAM2 avec son dernier masque (même ID), et YOLO cherche les
joueurs non suivis (nouveaux ou à ré-identifier). La mémoire utilisée dépend de `chunk_size`, pas de la
longueur de la vidéo.

- `*_objects.json` devient **optionnel** : s'il existe, ses objets (ballon, arbitre...) sont suivis en plus.
  Sans `tracking_mode`, l'ancien mode manuel est utilisé quand ce fichier existe.
- `*_calib.json` est **optionnel** : sans calibration, pas de projection terrain ni de minimap.
- Modèle SAM2 : `tiny`, `small`, `base_plus` ou `large` (par défaut `large` sur GPU, `tiny` sur CPU),
  téléchargé automatiquement dans `checkpoints/`.
- ⚠️ Sur CPU, compter ~10-30 s par frame avec une vingtaine de joueurs : utilisez un GPU (ou Colab) pour
  des vidéos longues.

<br>

## 📊 Workflow Complet - 3 Étapes

### 🎯 **Étape 1 : Préparez vos données**

**Créez vos fichiers de configuration** avec nos interfaces simplifiées :
- 📊 **Calibration caméra** : <https://2nzi-footballfieldcalibaration.hf.space/>
- 🎯 **Annotation objets** : <https://2nzi-pointtrackapp.hf.space/>

**📖 Guide détaillé :** [Configuration des données](data/README.md)

**Résultat :** Vous obtenez 2 fichiers pour votre vidéo :
```
📁 data/videos/
├── 🎥 ma_video.mp4
├── 📊 ma_video_calib.json          # Configuration caméra
└── 🎯 ma_video_objects.json        # Annotations objets
```
<br>


### 🚀 **Étape 2 : Choisissez votre mode de traitement**

#### 🌐 **Mode A : Google Colab (recommandé si GPU faible)**

**3 types de traitement disponibles :**

| Mode | Description | Temps | Usage |
|------|-------------|-------|-------|
| 🎯 **Segment événement** | Traite un événement précis (ex: 10s autour d'un but) | ⚡ 2-5 min | Actions spécifiques |
| 🎬 **Vidéo complète** | Analyse toute la vidéo | ⏳ 10-30 min | Analyse globale |
| 📊 **Multi-événements CSV** | Traite plusieurs événements depuis un fichier Timeline | ⏱️ Variable | Analyse en lot |

**🚀 Démarrage :** [SAM_EVA2PERF_COLAB.ipynb](notebook/SAM_EVA2PERF_COLAB.ipynb)

<br>


#### 💻 **Mode B : Pipeline locale (recommandé si GPU puissant)**

**Plusieurs scripts selon vos besoins :**

```powershell
# Tracking automatique des joueurs (YOLO + SAM2)
python examples/auto_tracking.py ma_video

# Mode événement lecture csv events
python examples/events_processing.py

# Mode pipeline complète
python tests/test_full_pipeline.py

```
<br>


### 📊 **Étape 3 : Récupérez vos résultats**

**Fichiers générés automatiquement :**
```
📁 data/videos/outputs/ma_video/
├── 📁 frames/                          # Images extraites
├── 📄 ma_video_project.json            # Données de tracking
└── 🎥 ma_video_annotated.mp4           # Vidéo finale annotée
```


<br>
<br>
<br>

---


## 🔧 Aide et Troubleshooting

### 🚨 **Problèmes courants**

| Problème | Solution |
|----------|----------|
| `git command not found` | ✅ Installez Git : https://git-scm.com/download/win |
| `install.ps1 n'est pas possible car pas activé l'exécution de scripts` | ✅ **Ouvrir PowerShell en tant qu'administrateur** puis :<br>`Set-ExecutionPolicy Unrestricted` et répondre **O** |
| `uv not found` | ✅ Relancez `.\install.ps1` |
| `CUDA not available` | 🌐 Utilisez Google Colab |
| `Out of memory` | 🔄 Augmentez la FRAME_INTERVAL ou utilisez Colab |
| `FileNotFoundError: calib.json` | 📊 Suivez le guide de configuration des données |

### 💡 **Optimisation performances**

**Pour GPU local :**
```powershell
# Vérifier votre configuration GPU
nvidia-smi

# Surveiller l'utilisation durant le traitement
watch -n 1 nvidia-smi
```

**Pour Google Colab :**
- ✅ Utilisez Colab Pro pour GPU A100 et sessions plus longues
- 🔄 Sauvegardez régulièrement sur Google Drive

---

## 📚 Organisation de la documentation

| Guide | Objectif | Quand l'utiliser |
|-------|----------|------------------|
| **[🛠️ README Principal](README.md)** | Installation + vue d'ensemble | ✅ **Point de départ** |
| **[📁 Configuration des Données](data/README.md)** | Processus complet avec interfaces externes | ✅ Étape 1 obligatoire |
| **[📔 Guide des Notebooks](notebook/README.md)** | Notebooks Colab + locaux | ✅ Mode notebook choisi |
| **[⚙️ Guide Pipeline](examples/README.md)** | Scripts Python | ✅ Mode pipeline choisi |

### 🔄 **Navigation rapide**
- 🆕 **Nouveau sur EVA2SPORT ?** → Lisez ce README puis [Configuration des données](data/README.md)
- 🎬 **Données prêtes ?** → Choisissez [Colab](notebook/SAM_EVA2PERF_COLAB.ipynb) ou [Pipeline locale](examples/)
- 🐛 **Problème ?** → Consultez les sections troubleshooting de chaque guide

---

## 🎥 Ressources et tutoriels

### 📹 **Vidéos de démonstration**
- 🎬 **[Tutoriel complet d'utilisation](docs/)**
- 📊 **[Résultat final en action](docs/VIDEO_EXEMPLE_GITHUB.mp4)**



