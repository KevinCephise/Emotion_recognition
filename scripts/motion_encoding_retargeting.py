import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.ndimage import gaussian_filter
import os
import glob
from tqdm import tqdm

# --- CONFIGURATION ---
DATASET_PATH = "../../CREMA-D/VideoFlash"
OUTPUT_PATH = "../data/dataset_images_retargeted" # Nouveau dossier de sortie pour les images standardisées

# --- PARAMÈTRES ---
IMG_SIZE = 224
STRIDE = 1
GLOBAL_MAX_MAG = 0.02
NOISE_THRESHOLD = 0.0015
SQUELCH_LEVEL = 0.02

# Mapping Émotions
EMOTION_MAP = {
    'NEU': 'Neutral', 'HAP': 'Happy', 'SAD': 'Sad',
    'ANG': 'Angry', 'FEA': 'Fear', 'DIS': 'Disgust'
}

# Indices
NOSE_TIP_IDX = 1
LEFT_EYE_IDX = 33
RIGHT_EYE_IDX = 263

# Init MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

# --- VARIABLES GLOBALES POUR LE RETARGETING ---
GLOBAL_STD_FACE = None       # Le visage standard unique sur lequel on projette
ACTOR_NEUTRAL_CACHE = {}     # Cache des visages neutres par acteur (ID -> landmarks)

def get_stable_normalized_landmarks(image):
    # ... (Votre fonction de normalisation existante reste identique) ...
    h, w, _ = image.shape
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)
    
    if not res.multi_face_landmarks: return None
    
    lms = res.multi_face_landmarks[0].landmark
    coords = np.array([[p.x * w, p.y * h] for p in lms]) 

    # 1. Centrage
    nose = coords[NOSE_TIP_IDX]
    centered = coords - nose

    # 2. Rotation Roll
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
    final[:, 1] = -final[:, 1] 
    return final

def get_semantic_weights(n_points):
    # ... (Votre fonction de poids reste identique) ...
    weights = np.ones(n_points)
    lips_indices = list(set([61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415, 57, 287]))
    left_eyebrow = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
    right_eyebrow = [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
    glabella = [9, 8, 168, 6, 197, 195, 5, 4, 1, 2] 
    nose_sides = [198, 209, 49, 48, 219, 218, 420, 431, 279, 278, 438, 439]
    chin = [175, 152, 377, 400, 378, 379, 365, 397, 288, 435, 367]
    cheeks = [116, 111, 117, 118, 100, 101, 345, 340, 346, 347, 329, 330]
    crow_feet = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173, 263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]

    weights[glabella] = 6.0   
    weights[nose_sides] = 5.0 
    weights[chin] = 4.0       
    weights[left_eyebrow] = 3.0
    weights[right_eyebrow] = 3.0
    weights[crow_feet] = 2.5  
    weights[cheeks] = 2.0
    weights[lips_indices] = 1.5 
    return weights

def build_caches(files):
    """Construit le cache des visages neutres et définit le visage standard."""
    global GLOBAL_STD_FACE
    print("\n--- Construction des Références Neutres ---")
    
    # On cherche les vidéos neutres (_NEU_) pour chaque acteur
    neu_files = [f for f in files if '_NEU_' in f]
    
    for video_path in tqdm(neu_files):
        filename = os.path.basename(video_path)
        parts = filename.split('_')
        actor_id = parts[0] # L'ID de l'acteur est le premier élément (ex: 1001)
        
        if actor_id in ACTOR_NEUTRAL_CACHE:
            continue
            
        cap = cv2.VideoCapture(video_path)
        # On prend la première frame valide comme référence neutre
        while True:
            ret, frame = cap.read()
            if not ret: break
            lms = get_stable_normalized_landmarks(frame)
            if lms is not None:
                ACTOR_NEUTRAL_CACHE[actor_id] = lms
                
                # Le premier visage neutre trouvé devient notre standard global
                if GLOBAL_STD_FACE is None:
                    GLOBAL_STD_FACE = lms.copy()
                    print(f"[INFO] Visage Standard défini basé sur l'acteur {actor_id}")
                break
        cap.release()

    print(f"[INFO] Cache terminé. {len(ACTOR_NEUTRAL_CACHE)} acteurs enregistrés.\n")

def process_and_save_video(video_path, output_root):
    # 1. Init
    filename = os.path.basename(video_path)
    parts = filename.split('_')
    if len(parts) < 3: return
    actor_id = parts[0]
    
    # Vérification si on a la référence neutre pour cet acteur
    if actor_id not in ACTOR_NEUTRAL_CACHE or GLOBAL_STD_FACE is None:
        return # On ne peut pas retargeter sans référence

    actor_base = ACTOR_NEUTRAL_CACHE[actor_id]

    save_path = os.path.join(output_root, filename.replace('.flv', '.png'))
    if os.path.exists(save_path): return 

    # 2. Lecture Vidéo
    cap = cv2.VideoCapture(video_path)
    buffer = []
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        lms = get_stable_normalized_landmarks(frame)
        if lms is not None:
            # --- CŒUR DU RETARGETING ---
            # 1. Calculer le mouvement pur de l'acteur (Expression)
            expression = lms - actor_base
            
            # 2. Appliquer ce mouvement sur le visage standard
            retargeted_lms = GLOBAL_STD_FACE + expression
            
            buffer.append(retargeted_lms)
    cap.release()

    if len(buffer) < STRIDE + 1: return

    features = np.array(buffer)
    
    # 3. Suite du traitement standard (Flux Optique sur visages retargetés)
    deltas = features[STRIDE:] - features[:-STRIDE]
    positions = features[:-STRIDE] # Positions sur le visage standard !

    # ... (Le reste du code de génération d'image est identique) ...
    mag = np.linalg.norm(deltas, axis=2)
    deltas[mag < NOISE_THRESHOLD] = 0
    
    weights = get_semantic_weights(478)
    deltas = deltas * weights[np.newaxis, :, np.newaxis]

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
    
    norm_mag = np.clip(magnitude / GLOBAL_MAX_MAG, 0, 1)
    norm_mag = np.where(norm_mag < SQUELCH_LEVEL, 0, norm_mag)
    
    value = norm_mag 
    saturation = np.where(value > 0.05, 1.0, 0.0)

    hsv = np.dstack((hue, saturation, value))
    rgb = mcolors.hsv_to_rgb(hsv)

    plt.imsave(save_path, rgb, origin='lower')

# --- MAIN ---
if __name__ == "__main__":
    if not os.path.exists(DATASET_PATH):
        print(f"ERREUR : Dossier {DATASET_PATH} introuvable.")
        exit()

    os.makedirs(OUTPUT_PATH, exist_ok=True)
    video_files = glob.glob(os.path.join(DATASET_PATH, "*.flv"))
    video_files.sort()
    
    # Étape critique : Construire le cache des visages neutres
    build_caches(video_files)
    
    print(f"Traitement de {len(video_files)} vidéos...")
    print(f"Destination UNIQUE : {OUTPUT_PATH}")

    for video in tqdm(video_files):
        try:
            process_and_save_video(video, OUTPUT_PATH)
        except Exception as e:
            # print(f"Erreur sur {video}: {e}") # Décommenter pour debug
            pass

    print("Génération terminée.")