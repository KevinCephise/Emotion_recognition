# Reconnaissance d'Émotions via Motion Retargeting

Ce projet implémente un système de reconnaissance d'émotions en temps réel basé sur l'analyse dynamique du mouvement. Au lieu d'analyser des images statiques, le modèle traite une représentation visuelle du **flux optique calculé à partir du déplacement des points de repère (landmarks) du visage**.

Plutôt que d'analyser directement les pixels du visage, ce système transforme la dynamique faciale en une **image de mouvement (Motion Image)**. 

### Le Pipeline de Traitement
1. **Landmarks MediaPipe** : Extraction de 468 points de repère faciaux en temps réel.
2. **Normalisation 2D Stricte** : 
   - Centrage sur le nez.
   - Alignement horizontal par rotation (basé sur l'axe des yeux).
   - Mise à l'échelle (scale) constante.
3. **Projection sur Visage de Référence** : Le mouvement extrait de votre visage est projeté sur un "visage standard" issu du dataset **CK+**. Cela rend le modèle indépendant de la forme de votre visage.
4. **Encodage HSV** : 
   - La **direction** du mouvement définit la couleur (Teinte).
   - L'**intensité** du mouvement définit la luminosité (Valeur).
   - Cette image 224x224 est ensuite envoyée au réseau de neurones.

## Architecture du Modèle

Le système s'appuie sur un réseau de neurones convolutif (CNN) :
- **Base** : ResNet-18.
- **Modification** : Couche de sortie adaptée pour 7 classes avec ajout d'un **Dropout (0.5)** pour limiter le surapprentissage.
- **Classes** : Colère, Mépris, Dégoût, Peur, Joie, Tristesse, Surprise (et état Neutre géré par logique de seuil).

## Données d'Entraînement

Le modèle a été validé et entraîné sur deux bases de données de vidéos courtes reconnues dans la recherche scientifique :
* **CK+ (Cohn-Kanade)** : Pour la précision des expressions faciales marquées.
* **CREMA-D** : Pour la diversité des expressions et la richesse des mouvements.

## Arborescence du dépôt

```
Emotion_recognition/
|-- requirements.txt           # Dépendances Python principales
|-- camera/                    # Scripts de capture/flux vidéo en direct
|   |-- emotion-recognition-live.py     #Detecteur d'émotion en temps réel
|   |-- OPENCV-CAMO.py                  #Test Webcam avec Camo Studio pour connecter un téléphone en tant que caméra
|-- data/
|   |-- motion_encoding_retargeted_dataset/  # Jeu de données Motion Retargeted (train/test) avec CK+
|   |   |-- train/
|   |   `-- test/
|   `-- processed_data_retargeted_v2/        # Fichiers des landmarks de CREMA-D .npz
|-- models/                   # Poids entraînés (checkpoints CK+ et CREMA-D)
|-- runs/                     # Logs et résultats d'expériences (ex. TensorBoard)
|-- script/                   # Scripts utilitaires (gestion dossiers, vérification, visualisation)
|   |-- folder_management/
|   |-- verify/
|   `-- visualize/
|-- src/                      # Code source principal (ex. encodage du mouvement)
|   `-- motion_encoding_retargeting.py
|-- train/                    # Scripts d'entraînement et utilitaires CUDA
|   |-- train.py
|   `-- cuda.py
`-- README.md
```

##  Modèle pré-entraîné

Le modèle nécessaire pour faire tourner la détection (`ck_plus_model_final.pth`) est hébergé sur Hugging Face.

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Modèle-yellow)](https://huggingface.co/nardeyyy/Emotional_recognition_Optical_Flow/tree/main)

**Installation :**
1. Téléchargez le fichier `ck_plus_model_final.pth` depuis le lien ci-dessus.
2. Placez-le dans le dossier `model/` du projet

## Limites et Biais Connus

Malgré la robustesse de l'approche par flux optique, plusieurs facteurs limitent actuellement la fiabilité absolue des résultats :

* **Subjectivité et Variabilité Inter-individuelle** : L'expression d'une émotion n'est pas une réaction universelle unique. Chaque individu possède sa propre dynamique faciale : une "joie" peut être expansive chez l'un et très subtile chez l'autre. Le modèle, entraîné sur des bases de données où les expressions sont parfois "théâtralisées", peut peiner à interpréter les nuances personnelles ou les manières atypiques d'exprimer un ressenti.
* **Biais d'Initialisation (États Neutres)** : Certaines séquences des bases de données (CK+, CREMA-D) ne commencent pas systématiquement par une expression parfaitement neutre. Cela fausse le calcul du delta de mouvement initial, le modèle considérant un visage déjà partiellement expressif comme point de départ (zéro relatif erroné).
* **Arbitrage Bruit vs Sensibilité** : Le bruit numérique du capteur (camera noise) impose l'utilisation de seuils de filtrage (`NOISE_THRESHOLD`). Cependant, ce filtrage indispensable élimine également les micro-mouvements faciaux subtils (ex: micro-contractions autour des yeux) qui sont pourtant des marqueurs essentiels de certaines émotions.
* **Instabilité de Résolution** : La résolution de la caméra et les conditions d'éclairage font osciller certains pixels d'une frame à l'autre. Ces micro-oscillations créent un flux optique parasite qui peut faire fluctuer les probabilités entre deux classes d'émotions proches.
* **Distorsions de Perspective (Head Pose)** : Bien que la normalisation 2D compense la rotation, des mouvements de tête importants modifient la perception de la distance entre les points (effet de parallaxe). Le système peut alors interpréter un mouvement de tête comme un mouvement musculaire facial.
* **Biais de Représentativité** : La précision du modèle reste dépendante de la diversité (âge, origine, morphologie) des sujets présents dans les datasets d'entraînement.
