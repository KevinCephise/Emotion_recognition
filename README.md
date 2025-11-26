# Emotion Recognition on CREMA-D

Projet d'IA pour la reconnaissance d'émotions à partir du dataset **CREMA-D** (Crowd-sourced Emotional Multimodal Actors Dataset).

Ce repo contient **uniquement le code** (prétraitement, chargement des données, modèles, entraînement, évaluation).
Le dataset CREMA-D lui-même n'est **pas** versionné ici et doit être cloné séparément.

## Arborescence

- `src/` : code Python (chargement dataset, features, modèles, entraînement, évaluation).
- `scripts/` : scripts utilitaires (vérification du dataset, préparation d'index).
- `data/` : fichiers dérivés (index CSV, splits, etc.) – **non versionnés**.
- `models/` : modèles entraînés – **non versionnés**.
- `notebooks/` : notebooks Jupyter d'exploration.
- `logs/` : logs d'entraînement.

## Prérequis

- Python 3.10+
- Git
- Dataset CREMA-D cloné dans un dossier frère :

```text
<dossier_travail>/
  ├── CREMA-D/
  └── Emotion_recognition/   # ce repo
```

Exemple de clone du dataset (à l'extérieur de ce repo) :

```bash
cd ..
git clone <URL_DU_REPO_CREMA-D> CREMA-D
```

⚠️ Ne jamais copier les fichiers audio/vidéo de CREMA-D dans ce repo. Ils sont soumis à leur propre licence (ODbL / licence spécifique du dataset).

## Installation

Dans `Emotion_recognition` :

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration

Copier le fichier d'exemple de configuration :

```bash
cp config.example.yaml config.yaml
```

Éditer `config.yaml` et vérifier que :

- `cremad.root_dir` pointe bien vers le dossier CREMA-D.
- `audio_dir` et `video_dir` correspondent aux sous-dossiers du dataset.

Chaque développeur doit maintenir son propre `config.yaml` local (non versionné) et adapter `root_dir` si besoin.

## Vérifier l'accès au dataset

Lancer :

```bash
python -m scripts.check_dataset
```

Ce script doit :

- charger la configuration,
- vérifier que les dossiers audio/vidéo existent,
- lister quelques fichiers et afficher un petit résumé (nombre de fichiers audio, distribution des labels, etc.).

## Structure de code

- `src/config.py` : fonctions utilitaires pour charger la configuration.
- `src/dataset.py` : classes de dataset pour CREMA-D (audio/vidéo) + parsing des labels.
- `src/features.py` : extraction de features (MFCC, spectrogrammes, landmarks Mediapipe, etc.).
- `src/models.py` : définition des modèles PyTorch de classification d'émotions.
- `src/train.py` : boucle d'entraînement.
- `src/evaluate.py` : évaluation sur le jeu de test.
- `scripts/prepare_index.py` : génération d'un fichier `data/cremad_index.csv` listant chaque exemple et son label.

## Collaboration

- Branch principale : `main`
- Branch de dev : `dev`
- Chaque nouvelle feature : créer une branch `feature/...`, ouvrir une Pull Request vers `dev`.
