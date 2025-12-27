import numpy as np
import os
import glob
import random

# --- CONFIGURATION ---
OUTPUT_PATH = "../../data/processed_data" # Le dossier créé à l'étape précédente
EXPECTED_SHAPE = (20, 1434)    # (Frames, Landmarks * 3)
EXPECTED_LABELS = range(6)     # 0 à 5 inclus

def check_dataset(folder_path):
    files = glob.glob(os.path.join(folder_path, "*.npz"))
    
    if not files:
        print(f"❌ Aucun fichier .npz trouvé dans '{folder_path}'")
        return

    print(f"🔍 Audit de {len(files)} fichiers en cours...\n")

    errors = []
    warnings = [] # Pour les fichiers "vides" (tout à zéro)
    valid_count = 0

    for file_path in files:
        filename = os.path.basename(file_path)
        
        try:
            # Chargement
            data = np.load(file_path)
            
            # 1. Vérification des clés
            if 'features' not in data or 'label' not in data:
                errors.append(f"{filename} : Clés manquantes (attendu 'features', 'label')")
                continue

            features = data['features']
            label = data['label']

            # 2. Vérification des dimensions
            if features.shape != EXPECTED_SHAPE:
                errors.append(f"{filename} : Mauvaise dimension {features.shape} (attendu {EXPECTED_SHAPE})")
                continue

            # 3. Vérification du label
            if label not in EXPECTED_LABELS:
                errors.append(f"{filename} : Label invalide '{label}'")
                continue

            # 4. Vérification des valeurs corrompues (NaN / Inf)
            if np.isnan(features).any() or np.isinf(features).any():
                errors.append(f"{filename} : Contient des NaN ou Inf")
                continue
            
            # 5. Warning: Vérification si le fichier est rempli de zéros
            # (Cela arrive si aucun visage n'a été détecté sur TOUTE la vidéo)
            if np.all(features == 0):
                warnings.append(f"{filename} : Matrice entièrement vide (zéros)")
                # On ne compte pas ça comme une erreur fatale, mais c'est une donnée inutile
            else:
                valid_count += 1

        except Exception as e:
            errors.append(f"{filename} : Impossible de lire le fichier - {str(e)}")

    # --- RAPPORT ---
    print("-" * 30)
    print("📊 RAPPORT DE VÉRIFICATION")
    print("-" * 30)
    print(f"✅ Fichiers valides et complets : {valid_count}")
    print(f"⚠️  Fichiers vides (zéros)      : {len(warnings)}")
    print(f"❌ Fichiers corrompus/erreurs  : {len(errors)}")
    
    if warnings:
        print(f"\nExemple de fichiers vides (MediaPipe n'a rien vu) :")
        for w in warnings[:5]: print(f" - {w}")
        if len(warnings) > 5: print(" ...")

    if errors:
        print(f"\nListe des erreurs critiques :")
        for e in errors: print(f" - {e}")
    else:
        print("\n🎉 Aucune erreur critique détectée !")

def inspect_random_file(folder_path):
    """Affiche le contenu d'un fichier au hasard pour inspection visuelle"""
    files = glob.glob(os.path.join(folder_path, "*.npz"))
    if not files: return

    random_file = random.choice(files)
    data = np.load(random_file)
    features = data['features']
    label = data['label']
    
    print("\n" + "="*30)
    print(f"🔎 INSPECTION DÉTAILLÉE : {os.path.basename(random_file)}")
    print("="*30)
    print(f"Label       : {label}")
    print(f"Shape       : {features.shape}")
    print(f"Type        : {features.dtype}")
    print(f"Min value   : {np.min(features):.4f}")
    print(f"Max value   : {np.max(features):.4f}")
    print(f"Mean value  : {np.mean(features):.4f}")
    
    # Affichage du premier vecteur (partiel)
    print("\nAperçu du vecteur t=0 (5 premières valeurs) :")
    print(features[0, :5])
    
    # Vérification s'il y a des zéros (trous de détection)
    zeros_rows = np.where(~features.any(axis=1))[0]
    if len(zeros_rows) > 0:
        print(f"\n⚠️ Attention : Les frames aux index {zeros_rows} sont vides (zéros).")
    else:
        print("\n✅ Aucune frame vide détectée dans ce fichier.")

# Exécution
if __name__ == "__main__":
    check_dataset(OUTPUT_PATH)
    inspect_random_file(OUTPUT_PATH)