# Ce code permet la création d'images de flux optique encodées en couleur à partir de séquences vidéo

import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.ndimage import gaussian_filter
import os
from tqdm import tqdm

# --- CONFIGURATION ---
DATASET_PATH = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\CK_Plus_All_Frames_Only"
OUTPUT_PATH = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\CK_Plus_Motion_Encoded_Retargeted"

# --- PARAMÈTRES ---
IMG_SIZE = 224
STRIDE = 1 
# Note : Comme on a retiré les multiplicateurs (x3, x5...), les valeurs brutes seront plus faibles.
# J'ai légèrement baissé le MAX_MAG pour compenser et éviter des images trop noires.
GLOBAL_MAX_MAG = 0.030 
NOISE_THRESHOLD = 0.003168
SQUELCH_LEVEL = 0.02

# --- RETARGETING ---
GLOBAL_STD_FACE = None 

# Indices MediaPipe
NOSE_TIP_IDX = 1
LEFT_EYE_IDX = 33
RIGHT_EYE_IDX = 263

# Init MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

def get_stable_normalized_landmarks(image):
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
    final[:, 1] = -final[:, 1] # Inversion Y
    return final

def get_semantic_weights(n_points):
    """
    VERSION UNIFORME : 
    Aucun boost artificiel. Tous les points du visage ont un poids de 1.0.
    L'intensité dépendra uniquement de la vitesse réelle du mouvement.
    """
    return np.ones(n_points)

def process_sequence(seq_id, image_list, emotion_name, output_root):
    global GLOBAL_STD_FACE 
    
    final_output_dir = os.path.join(output_root, emotion_name)
    os.makedirs(final_output_dir, exist_ok=True)
    
    save_path = os.path.join(final_output_dir, f"{seq_id}.png")
    if os.path.exists(save_path): return

    buffer = []
    
    for img_path in image_list:
        frame = cv2.imread(img_path)
        if frame is None: continue
        
        lms = get_stable_normalized_landmarks(frame)
        if lms is not None:
            buffer.append(lms)

    if len(buffer) < STRIDE + 1: return

    features = np.array(buffer) 
    
    if GLOBAL_STD_FACE is None:
        GLOBAL_STD_FACE = features[0].copy() 
        print("\n[INFO] GLOBAL_STD_FACE défini.")

    deltas = features[STRIDE:] - features[:-STRIDE]
    num_motion_frames = deltas.shape[0]
    positions = np.tile(GLOBAL_STD_FACE, (num_motion_frames, 1, 1))
    
    mag = np.linalg.norm(deltas, axis=2)
    deltas[mag < NOISE_THRESHOLD] = 0
    
    # On récupère les poids uniformes (tous à 1.0)
    weights = get_semantic_weights(478)
    deltas = deltas * weights[np.newaxis, :, np.newaxis]

    range_map = [[-0.6, 0.6], [-0.6, 0.6]]
    
    flat_x = positions[:, :, 0].flatten()
    flat_y = positions[:, :, 1].flatten()
    flat_dx = deltas[:, :, 0].flatten()
    flat_dy = deltas[:, :, 1].flatten()

    grid_dx, _, _ = np.histogram2d(flat_x, flat_y, bins=IMG_SIZE, range=range_map, weights=flat_dx)
    grid_dy, _, _ = np.histogram2d(flat_x, flat_y, bins=IMG_SIZE, range=range_map, weights=flat_dy)

    # Sigma standard
    sigma = 2.8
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

    print(f"Lecture : {DATASET_PATH}")
    print(f"Sortie (Retargeting) : {OUTPUT_PATH}")

    emotions = [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))]
    
    for emotion in emotions:
        emotion_path = os.path.join(DATASET_PATH, emotion)
        print(f"\nTraitement : {emotion}")
        
        sequences = {}
        all_files = [f for f in os.listdir(emotion_path) if f.endswith(('.png', '.jpg'))]
        
        for filename in all_files:
            parts = filename.split('_')
            seq_id = f"{parts[0]}_{parts[1]}"
            if seq_id not in sequences: sequences[seq_id] = []
            sequences[seq_id].append(os.path.join(emotion_path, filename))
            
        for seq_id, img_list in tqdm(sequences.items()):
            img_list.sort() 
            try:
                process_sequence(seq_id, img_list, emotion, OUTPUT_PATH)
            except Exception as e:
                print(f"Erreur sur {seq_id}: {e}")

    print("\n--- Génération terminée. ---")