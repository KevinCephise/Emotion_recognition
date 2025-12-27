import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.ndimage import gaussian_filter
import os
import sys

# --- CONFIGURATION CIBLE ---
# Remplacez ceci par le chemin de la vidéo que vous voulez tester
TARGET_VIDEO = "../../../CREMA-D/VideoFlash/1009_TAI_SAD_XX.flv" 

# --- PARAMÈTRES (DOIVENT ETRE IDENTIQUES A L'ENTRAINEMENT) ---
IMG_SIZE = 224
STRIDE = 1  # Utilisation de toutes les frames consécutives pour une fluidité maximale
GLOBAL_MAX_MAG = 0.02
NOISE_THRESHOLD = 0.0015 # Seuil très bas pour capter la tristesse
SQUELCH_LEVEL = 0.02     # On garde même les signaux faibles

# Indices
NOSE_TIP_IDX = 1
LEFT_EYE_IDX = 33
RIGHT_EYE_IDX = 263
# RIGID_IDXS est utilisé pour la stabilisation, mais on ne veut PAS empêcher la rotation/hochement
# On garde RIGID_IDXS pour une normalisation de base si besoin, mais on ne soustrait pas le mouvement global de tête
RIGID_IDXS = [1, 33, 263, 168] 

# Init MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

def get_stable_normalized_landmarks(image):
    """Normalisation Géométrique Stable"""
    h, w, _ = image.shape
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)
    
    if not res.multi_face_landmarks: return None
    
    lms = res.multi_face_landmarks[0].landmark
    coords = np.array([[p.x * w, p.y * h] for p in lms]) 

    # 1. Centrage
    nose = coords[NOSE_TIP_IDX]
    centered = coords - nose

    # 2. Rotation Roll (On garde le hochement de tête naturel, donc on ne corrige QUE le Roll pour aligner les yeux horizontalement si nécessaire, ou on ne corrige pas du tout si on veut garder le hochement complet. 
    # Pour "ne pas empêcher la rotation du visage", on évite la correction excessive.)
    # Ici, on garde une correction minimale pour l'alignement mais on laisse le pitch/yaw naturels dans les données 2D projetées.
    
    # Pour respecter "ne pas empêcher la rotation du visage", on peut sauter l'étape de rotation forcée ou la garder légère.
    # Conservons la logique de base pour la cohérence, mais sans annuler les mouvements de tête significatifs dans le calcul des deltas plus tard.
    
    le = centered[LEFT_EYE_IDX]
    re = centered[RIGHT_EYE_IDX]
    angle = np.arctan2(re[1] - le[1], re[0] - le[0])
    c, s = np.cos(-angle), np.sin(-angle)
    R = np.array([[c, -s], [s, c]])
    rotated = centered @ R.T

    # 3. Scale Yeux
    le_rot = rotated[LEFT_EYE_IDX]
    re_rot = rotated[RIGHT_EYE_IDX]
    dist = np.linalg.norm(re_rot - le_rot)
    scale = dist * 2.5
    if scale == 0: scale = 1.0
    
    final = rotated / scale
    final[:, 1] = -final[:, 1] # Inversion Y pour affichage correct
    return final

def get_semantic_weights(n_points):
    """
    Définit les poids d'importance pour chaque point du visage.
    Met l'accent sur les zones émotionnelles clés.
    """
    weights = np.ones(n_points)
    
    # --- DÉFINITION DES INDICES CLÉS (MediaPipe Canonical) ---
    # Lèvres (Nettoyé, sans doublons)
    lips_indices = list(set([61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415, 57, 287]))
    
    # Sourcils
    left_eyebrow = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
    right_eyebrow = [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
    
    # Glabelle (Entre les sourcils - Colère/Peur)
    glabella = [9, 8, 168, 6, 197, 195, 5, 4, 1, 2] 
    
    # Ailes du nez (Dégoût)
    nose_sides = [198, 209, 49, 48, 219, 218, 420, 431, 279, 278, 438, 439]
    
    # Menton (Tristesse)
    chin = [175, 152, 377, 400, 378, 379, 365, 397, 288, 435, 367]
    
    # Joues
    cheeks = [116, 111, 117, 118, 100, 101, 345, 340, 346, 347, 329, 330]
    
    # Pattes d'oie (Coins externes des yeux - Joie sincère)
    crow_feet = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173, 263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]

    # --- APPLICATION DES POIDS ---
    # Zones Critiques (x4 à x6)
    weights[glabella] = 6.0   # Indispensable pour la Colère
    weights[nose_sides] = 5.0 # Indispensable pour le Dégoût
    weights[chin] = 4.0       # Indispensable pour la Tristesse
    
    # Zones Importantes (x2 à x3)
    weights[left_eyebrow] = 3.0
    weights[right_eyebrow] = 3.0
    weights[crow_feet] = 2.5  # Distingue le vrai sourire
    weights[cheeks] = 2.0
    
    # Zone Standard (x1.5)
    # On garde la bouche faible pour ne pas masquer les autres signaux
    weights[lips_indices] = 1.5 

    return weights

def process_single_video(video_path):
    if not os.path.exists(video_path):
        print(f"ERREUR: Le fichier n'existe pas : {video_path}")
        return

    print(f"Traitement de : {os.path.basename(video_path)}")
    cap = cv2.VideoCapture(video_path)
    buffer = []
    
    # --- CHANGEMENT 1 : Récupérer TOUTES les frames ---
    while True:
        ret, frame = cap.read()
        if not ret: break
        lms = get_stable_normalized_landmarks(frame)
        if lms is not None:
            buffer.append(lms)
    cap.release()

    if len(buffer) < STRIDE + 1:
        print("Vidéo trop courte.")
        return

    features = np.array(buffer)
    
    # Calcul Deltas (Flux optique basique)
    deltas = features[STRIDE:] - features[:-STRIDE]
    positions = features[:-STRIDE]

    # --- CHANGEMENT 2 : NE PAS SOUSTRAIRE LE MOUVEMENT TETE ---
    # On commente la soustraction pour garder les hochements de tête
    # head_motion = np.mean(deltas[:, RIGID_IDXS, :], axis=1)
    # deltas = deltas - head_motion[:, np.newaxis, :]
    
    # Filtrage
    mag = np.linalg.norm(deltas, axis=2)
    deltas[mag < NOISE_THRESHOLD] = 0
    
    weights = get_semantic_weights(478)
    deltas = deltas * weights[np.newaxis, :, np.newaxis]

    # Histogramme
    range_map = [[-0.6, 0.6], [-0.6, 0.6]]
    flat_x = positions[:, :, 0].flatten()
    flat_y = positions[:, :, 1].flatten()
    flat_dx = deltas[:, :, 0].flatten()
    flat_dy = deltas[:, :, 1].flatten()

    grid_dx, _, _ = np.histogram2d(flat_x, flat_y, bins=IMG_SIZE, range=range_map, weights=flat_dx)
    grid_dy, _, _ = np.histogram2d(flat_x, flat_y, bins=IMG_SIZE, range=range_map, weights=flat_dy)

    sigma = 3.5
    smooth_dx = gaussian_filter(grid_dx.T, sigma=sigma)
    smooth_dy = gaussian_filter(grid_dy.T, sigma=sigma)

    magnitude = np.sqrt(smooth_dx**2 + smooth_dy**2)
    angle = np.arctan2(smooth_dy, smooth_dx)
    
    hue = (angle + np.pi) / (2 * np.pi)
    
    # --- CHANGEMENT 3 : INTENSITÉ DU MOUVEMENT EN COULEUR VIVE (Jeu sur niveaux de gris) ---
    norm_mag = np.clip(magnitude / GLOBAL_MAX_MAG, 0, 1)
    
    # Squelch
    norm_mag = np.where(norm_mag < SQUELCH_LEVEL, 0, norm_mag)
    
    # Pour avoir une couleur vive représentant l'intensité, on utilise la Value (Luminosité) du HSV.
    # Plus le mouvement est fort, plus la couleur est brillante (proche de 1.0).
    # On n'accentue pas les traits (pas de gamma trop agressif qui ferait ressortir le bruit).
    value = norm_mag # Mapping direct linéaire ou légère puissance pour contraste
    
    # Saturation au max pour des couleurs vives
    saturation = np.where(value > 0.05, 1.0, 0.0)

    hsv = np.dstack((hue, saturation, value))
    rgb = mcolors.hsv_to_rgb(hsv)

    # --- AFFICHAGE ---
    plt.figure(figsize=(10, 8))
    plt.title(f"Motion Encoding (Updated Weights) - {os.path.basename(video_path)}")
    plt.imshow(rgb, origin='lower')
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        filename = sys.argv[1]
        if not filename.endswith(".flv"):
            filename += ".flv"
        # Adaptez le chemin de base selon votre structure
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        video_path = os.path.join(base_dir, "CREMA-D", "VideoFlash", filename)
        
        if os.path.exists(video_path):
            process_single_video(video_path)
        else:
            print(f"ERREUR : Vidéo introuvable : {video_path}")
            # Fallback pour test local direct si le chemin relatif échoue
            if os.path.exists(filename):
                 process_single_video(filename)
            else:
                 print("Vérifiez le chemin.")
    else:
        process_single_video(TARGET_VIDEO)