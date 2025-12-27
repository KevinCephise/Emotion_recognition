import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import glob
import sys
# Nouvel import nécessaire pour le filtre Gaussien
from scipy.ndimage import gaussian_filter

def visualize_landmarks(file_path):
    """
    Charge un fichier .npz et visualise une Heatmap Gaussienne des déplacements.
    """
    if not os.path.exists(file_path):
        print(f"Erreur: Le fichier {file_path} n'existe pas.")
        return

    # Charger le fichier .npz
    try:
        data = np.load(file_path)
    except Exception as e:
        print(f"Erreur lors du chargement du fichier: {e}")
        return
    
    # Extraire les features et le label
    if 'features' not in data:
        print("Erreur: Pas de clé 'features' dans le fichier.")
        return

    features = data['features']
    label = data['label'] if 'label' in data else 'Inconnu'
    
    # Reshape
    n_frames = features.shape[0]
    n_landmarks = features.shape[1] // 3
    reshaped_features = features.reshape(n_frames, n_landmarks, 3)
    
    print(f"Fichier: {os.path.basename(file_path)} | Label: {label}")
    print(f"Frames: {n_frames} | Landmarks: {n_landmarks}")

    # --- PRÉPARATION DES DONNÉES POUR LA GAUSSIENNE ---
    
    # On aplatit toutes les frames : on veut voir l'accumulation de TOUS les points
    # sur la durée totale de la séquence.
    all_xs = reshaped_features[:, :, 0].flatten()
    all_ys = reshaped_features[:, :, 1].flatten()
    
    # Inversion de Y pour l'affichage correct (si nécessaire selon vos données)
    all_ys = -all_ys

    # --- CRÉATION DE LA HEATMAP (Histogramme 2D + Filtre Gaussien) ---
    
    # 1. Définition de la grille (résolution de l'image finale)
    bins = 300  # Augmentez ce chiffre pour plus de finesse, diminuez pour plus de "blocs"
    
    # Calcul des limites pour centrer l'image
    x_min, x_max = all_xs.min(), all_xs.max()
    y_min, y_max = all_ys.min(), all_ys.max()
    padding = 0.1
    range_map = [[x_min - padding, x_max + padding], [y_min - padding, y_max + padding]]

    # 2. Création de l'histogramme 2D (compte combien de points tombent dans chaque pixel)
    heatmap, xedges, yedges = np.histogram2d(all_xs, all_ys, bins=bins, range=range_map)
    
    # 3. Application du filtre GAUSSIEN (C'est ici que la magie opère)
    # Sigma contrôle le flou. 
    # sigma=0 : données brutes (pixelisé). sigma=2 ou 3 : lissage agréable.
    sigma_value = 2
    heatmap_smooth = gaussian_filter(heatmap.T, sigma=sigma_value)

    # --- VISUALISATION ---
    
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle(f"Analyse de Densité (Gaussienne) - Emotion: {label}", fontsize=16)
    
    # Affichage de la heatmaps
    # 'origin=lower' est important pour que l'axe Y soit dans le bon sens par rapport aux bins
    # 'cmap=inferno' ou 'hot', 'plasma' sont excellents pour voir l'intensité
    im = ax.imshow(heatmap_smooth, origin='lower', cmap='inferno', 
                   extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]])
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y (inversé)')
    ax.set_aspect('equal')
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Densité de présence (Stabilité vs Mouvement)')
    
    # Ajout d'un texte explicatif
    plt.figtext(0.5, 0.01, 
                f"Sigma: {sigma_value} | Bins: {bins}\n"
                "Zones claires/vives = Points stables (peu de mouvement)\n"
                "Zones floues/sombres = Points en déplacement rapide", 
                ha="center", fontsize=9, bbox={"facecolor":"orange", "alpha":0.2, "pad":5})

    plt.tight_layout()
    plt.show()

# --- BLOC MAIN INCHANGÉ (ou presque) ---
if __name__ == "__main__":
    # 1. Définition du dossier de données
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Note : J'ai mis "processed_data" car c'est là que vos scripts précédents sauvegardent.
    # Si vos fichiers sont dans "processed_data_retargeted_v2", changez le nom ci-dessous.
    processed_data_path = os.path.join(base_dir, "runs", "processed_data_retargeted_v2")

    # 2. Si un argument est donné (ex: python script.py 1001_IEO_ANG_HI.npz)
    if len(sys.argv) > 1:
        arg_path = sys.argv[1]
        
        # Cas A : Chemin complet ou relatif existant
        if os.path.exists(arg_path):
            visualize_landmarks(arg_path)
            
        # Cas B : Juste le nom du fichier
        else:
            if not arg_path.endswith(".npz"):
                arg_path += ".npz"
                
            full_path = os.path.join(processed_data_path, arg_path)
            
            if os.path.exists(full_path):
                print(f"Fichier trouvé : {arg_path}")
                visualize_landmarks(full_path)
            else:
                print(f"ERREUR : Le fichier '{arg_path}' est introuvable.")
                print(f"Cherché dans : {processed_data_path}")

    # 3. Mode interactif (aucun argument)
    else:
        print(f"Recherche de fichiers .npz dans: {processed_data_path}")
        npz_files = glob.glob(os.path.join(processed_data_path, "*.npz"))
        
        if npz_files:
            print(f"\n{len(npz_files)} fichiers trouvés.")
            limit = min(len(npz_files), 20)
            for i in range(limit):
                print(f"[{i}] {os.path.basename(npz_files[i])}")
            
            try:
                user_input = input("\nChoix (défaut=0) : ")
                idx = 0 if user_input.strip() == "" else int(user_input)
                
                if 0 <= idx < len(npz_files):
                    visualize_landmarks(npz_files[idx])
                else:
                    print("Index invalide.")
            except ValueError:
                print("Erreur: Entrez un nombre.")
        else:
            print("Aucun fichier trouvé.")