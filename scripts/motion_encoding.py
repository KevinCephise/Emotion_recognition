import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.ndimage import gaussian_filter
import os
import glob
import sys

# --- CONFIGURATION GLOBALE DU DATASET ---
# Ces valeurs doivent être fixes pour tout le dataset pour que l'IA puisse comparer les images.
IMG_SIZE = 224       # Taille standard pour les CNN (ResNet, EfficientNet...)
GLOBAL_MAX_MAG = 0.046254 # À ajuster : Valeur max de mouvement attendue (en coord normalisées)
NOISE_THRESHOLD = 0.004 # Tout mouvement inférieur à ça est ignoré (bruit du capteur)

# --- 1. CONFIGURATION ---
#IMG_SIZE = 224
# Vos valeurs calibrées (gardez-les, elles sont bonnes)
#GLOBAL_MAX_MAG = 0.046254 
#NOISE_THRESHOLD = 0.0012 # J'ai mis une valeur plus basse pour ne pas effacer les micro-expressions

# Paramètre clé pour stabiliser l'apprentissage
STRIDE = 5  # Regarde le mouvement sur 5 frames (0.15s) pour gommer le bruit

def get_mediapipe_weights(n_landmarks):
    """
    Poids Sémantiques "Agressifs" pour faire ressortir les micro-expressions.
    """
    weights = np.ones(n_landmarks)
    
    # INDICES (MediaPipe Canonical)
    lips_indices = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 57, 287, 61, 291]
    left_eyebrow = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
    right_eyebrow = [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
    glabella = [9, 8, 168, 6, 197, 195, 5, 4, 1, 2] 
    nose_sides = [198, 209, 49, 48, 219, 218, 420, 431, 279, 278, 438, 439]
    chin = [175, 152, 377, 400, 378, 379, 365, 397, 288, 435, 367]
    cheeks = [116, 111, 117, 118, 100, 101, 345, 340, 346, 347, 329, 330]

    # POIDS AGRESSIFS (x4 à x6 pour les petits muscles)
    weights[glabella] = 6.0   # Colère
    weights[nose_sides] = 5.0 # Dégoût
    weights[chin] = 4.0       # Tristesse
    weights[left_eyebrow] = 3.0
    weights[right_eyebrow] = 3.0
    weights[lips_indices] = 1.5 
    weights[cheeks] = 2.0

    return weights

def encode_motion_to_image(file_path, save_output=False, output_dir="dataset_img"):
    if not os.path.exists(file_path):
        return

    try:
        data = np.load(file_path)
    except Exception as e:
        print(f"Erreur chargement: {e}")
        return
    
    features = data['features']
    
    # A. Reshape
    n_frames = features.shape[0]
    reshaped = features.reshape(n_frames, -1, 3)[:, :, :2]
    
    # B. Centrage sur le Nez
    nose_pos = reshaped[:, 1:2, :] 
    reshaped = reshaped - nose_pos

    # C. Calcul des Deltas avec STRIDE
    if n_frames > STRIDE:
        deltas = reshaped[STRIDE:] - reshaped[:-STRIDE]
        positions = reshaped[:-STRIDE]
    else:
        deltas = reshaped[1:] - reshaped[:-1]
        positions = reshaped[:-1]

    # Inversion Y pour correspondre à l'image
    deltas[:, :, 1] = deltas[:, :, 1] 
    positions[:, :, 1] = positions[:, :, 1]

    # D. Filtrage du bruit
    magnitudes_raw = np.linalg.norm(deltas, axis=2)
    mask_noise = magnitudes_raw < NOISE_THRESHOLD
    deltas[mask_noise] = 0
    
    # E. Poids Sémantiques (Vos poids agressifs sont TRES BIENS, on les garde)
    n_landmarks = reshaped.shape[1]
    w = get_mediapipe_weights(n_landmarks) # Assurez-vous que cette fonction est dans le script
    deltas = deltas * w[np.newaxis, :, np.newaxis]

    # F. Création de l'image
    range_map = [[-0.65, 0.65], [-0.65, 0.65]]
    
    flat_x = positions[:, :, 0].flatten()
    flat_y = positions[:, :, 1].flatten()
    flat_dx = deltas[:, :, 0].flatten()
    flat_dy = deltas[:, :, 1].flatten()

    if flat_x.shape[0] != flat_dx.shape[0]:
        return

    # Histogramme
    grid_dx, _, _ = np.histogram2d(flat_x, flat_y, bins=IMG_SIZE, range=range_map, weights=flat_dx)
    grid_dy, _, _ = np.histogram2d(flat_x, flat_y, bins=IMG_SIZE, range=range_map, weights=flat_dy)

    # --- MODIFICATION 1 : SIGMA PLUS FORT ---
    # Sigma à 4.0 va fusionner les points voisins. 
    # On aura des "taches" au lieu d'une grille. C'est CRUCIAL pour le CNN.
    sigma = 3.5 
    smooth_dx = gaussian_filter(grid_dx.T, sigma=sigma)
    smooth_dy = gaussian_filter(grid_dy.T, sigma=sigma)

    magnitude = np.sqrt(smooth_dx**2 + smooth_dy**2)
    angle = np.arctan2(smooth_dy, smooth_dx)

    hue = (angle + np.pi) / (2 * np.pi)
    
    # --- OPTIMISATION : NETTOYAGE AGRESSIF DU NEUTRE ---
    
    # 1. Normalisation linéaire
    norm_mag = np.clip(magnitude / GLOBAL_MAX_MAG, 0, 1)
    
    # 2. SEUIL DE COUPURE (SQUELCH) - C'est ici que la magie opère
    # Tout ce qui est en dessous de 5% de l'intensité max est forcé à 0.
    # Cela va "éteindre" les images neutres qui ne sont que du bruit de fond.
    SQUELCH_LEVEL = 0.05
    norm_mag = np.where(norm_mag < SQUELCH_LEVEL, 0, norm_mag)
    
    # 3. Application du Gamma (Un peu moins agressif pour éviter de ré-amplifier le bord du bruit)
    # On passe de 0.7 à 0.8 (plus proche de 1 = moins d'amplification des faibles valeurs)
    value = np.power(norm_mag, 0.8) 

    # 4. Saturation binaire (On garde ça, c'est bien)
    saturation = np.where(value > 0.01, 1.0, 0.0)
    
    hsv_img = np.dstack((hue, saturation, value))
    rgb_img = mcolors.hsv_to_rgb(hsv_img)

    # H. Sauvegarde
    if save_output:
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        output_filename = os.path.join(output_dir, f"{base_name}.png")
        plt.imsave(output_filename, rgb_img)
    else:
        plt.imshow(rgb_img, origin='lower')
        plt.show()
# --- MAIN ---
if __name__ == "__main__":
    print("Démarrage du script motion_encoding.py CORRIGÉ...")
    
    # Mode Test sur un fichier
    if len(sys.argv) > 1:
        encode_motion_to_image(sys.argv[1], save_output=False)
    
    # Mode Dataset complet
    else:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        processed_data_path = os.path.join(base_dir, "runs", "processed_data")
        output_path = os.path.join(base_dir, "runs", "dataset_images")
        
        npz_files = glob.glob(os.path.join(processed_data_path, "*.npz"))
        
        if npz_files:
            npz_files.sort()
            total = len(npz_files)
            print(f"Génération du dataset complet : {total} fichiers...")
            print(f"Sortie : {output_path}")

            for i, f in enumerate(npz_files):
                if i % 100 == 0:
                    print(f"Progression : {i}/{total} ({i/total*100:.1f}%)")
                
                encode_motion_to_image(f, save_output=True, output_dir=output_path)
                
            print("Terminé. Toutes les images ont été générées.")
        else:
            print("Aucun fichier trouvé.")