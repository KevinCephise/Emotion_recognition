import numpy as np
import glob
import os
import sys

def calibrate_parameters(npz_folder):
    """
    Analyse le dataset pour trouver les seuils optimaux de mouvement.
    """
    # Vérification du dossier
    if not os.path.exists(npz_folder):
        print(f"ERREUR : Le dossier n'existe pas : {npz_folder}")
        return

    files = glob.glob(os.path.join(npz_folder, "*.npz"))
    if not files:
        print(f"Aucun fichier .npz trouvé dans : {npz_folder}")
        return

    all_magnitudes = []
    
    # Limite à 100 fichiers pour ne pas attendre trop longtemps
    limit = min(len(files), 100)
    print(f"Calibration en cours sur {limit} fichiers...")
    print(f"Source : {npz_folder}\n")
    
    for i, file_path in enumerate(files[:limit]): 
        try:
            data = np.load(file_path)
            if 'features' not in data:
                continue

            features = data['features']
            
            # Reshape : (Frames, Points, XYZ) -> on garde XY
            n_frames = features.shape[0]
            # Le -1 permet de s'adapter automatiquement à 468 ou 478 points
            reshaped = features.reshape(n_frames, -1, 3)[:, :, :2] 
            
            # Calcul des vecteurs de mouvement
            deltas = reshaped[1:] - reshaped[:-1]
            
            # Calcul de la magnitude (vitesse)
            mags = np.linalg.norm(deltas, axis=2).flatten()
            
            all_magnitudes.extend(mags)
            
            # Petite barre de chargement
            if i % 10 == 0:
                print(f"Traitement... {i}/{limit}")
            
        except Exception as e:
            print(f"Erreur sur {os.path.basename(file_path)}: {e}")
            continue

    if not all_magnitudes:
        print("Aucune donnée de mouvement extraite.")
        return

    all_magnitudes = np.array(all_magnitudes)
    
    # --- CALCUL DES STATISTIQUES ---
    
    # 1. Noise Threshold : Médiane * 1.5
    noise_est = np.percentile(all_magnitudes, 50) 
    recommended_noise = noise_est * 1.5 
    
    # 2. Max Magnitude : 99.5e percentile
    max_mag = np.percentile(all_magnitudes, 99.5)
    
    print("\n" + "="*40)
    print(" RÉSULTATS DE LA CALIBRATION ".center(40))
    print("="*40)
    print(f"Nombre de vecteurs analysés : {len(all_magnitudes)}")
    print(f"Moyenne brute             : {np.mean(all_magnitudes):.6f}")
    print("-" * 40)
    print(f"VALEURS À COPIER DANS VOTRE CODE :")
    print(f"NOISE_THRESHOLD = {recommended_noise:.6f}")
    print(f"GLOBAL_MAX_MAG  = {max_mag:.6f}")
    print("="*40)
    
    return recommended_noise, max_mag

# --- BLOC D'EXÉCUTION PRINCIPAL ---
if __name__ == "__main__":
    # 1. Récupère le chemin du dossier où est le script (c'est .../scripts)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 2. Remonte d'un cran pour obtenir la racine du projet (.../Emotion_recognition)
    project_root = os.path.dirname(script_dir)
    
    # 3. Construit le chemin vers runs/processed_data depuis la racine
    processed_data_path = os.path.join(project_root, "runs", "processed_data")
    
    print(f"Dossier du script : {script_dir}")
    print(f"Racine du projet  : {project_root}")
    print(f"Chemin cible      : {processed_data_path}")
    
    # Vérification de sécurité
    if os.path.exists(processed_data_path):
        calibrate_parameters(processed_data_path)
    else:
        print("\nERREUR : Le chemin est toujours incorrect.")
        print("Vérifiez que le dossier 'runs' est bien au même niveau que le dossier 'scripts'.")