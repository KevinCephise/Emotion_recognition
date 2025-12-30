import cv2
import mediapipe as mp
import numpy as np
import os
import glob
from tqdm import tqdm
import sys

# --- CONFIGURATION ---
DATASET_PATH = "../../../CREMA-D/VideoFlash" 
OUTPUT_PATH = "../../runs/processed_data_retargeted_v2" # v2 : Retargeting universel avec audit
FRAMES_PER_VIDEO = 20
FACE_MESH_STATIC = False

EMOTION_MAP = {
    'NEU': 0, 'HAP': 1, 'SAD': 2, 'ANG': 3, 'FEA': 4, 'DIS': 5
}

# Initialisation MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

# --- VARIABLES GLOBALES ---
GLOBAL_STD_FACE = None       
ACTOR_NEUTRAL_CACHE = {}     

if not os.path.exists(OUTPUT_PATH):
    os.makedirs(OUTPUT_PATH)

# --- FONCTION D'AUDIT EN TEMPS RÉEL ---
def live_audit(filename, features_matrix):
    """
    Vérifie mathématiquement le fichier juste après sa création.
    Renvoie True si tout est OK, False sinon.
    """
    if GLOBAL_STD_FACE is None:
        return True # Pas encore de ref, on ne peut pas tester

    # TEST 1 : L'INJECTION FRAME 0
    # La première frame DOIT être identique au pixel près au Global Standard
    frame0 = features_matrix[0]
    dist_injection = np.linalg.norm(frame0 - GLOBAL_STD_FACE)
    
    if dist_injection > 0.00001:
        print(f"\n[ALERTE ROUGE] ❌ Échec Injection sur {filename} !")
        print(f"   La Frame 0 n'est pas le visage standard. Dist: {dist_injection}")
        return False

    # TEST 2 : LE SAUT TEMPOREL (RE-ANCRAGE)
    # Vérifie si la transition Frame 0 -> Frame 1 est fluide.
    # Un saut > 0.8 indique souvent un bug de calcul (téléportation du visage)
    frame1 = features_matrix[1]
    jump = np.linalg.norm(frame1 - frame0)
    
    if jump > 1.5: # Seuil de tolérance (un mouvement rapide peut faire 0.5 - 0.8)
        print(f"\n[ALERTE JAUNE] ⚠️ Saut brutal détecté sur {filename} !")
        print(f"   Jump 0->1 : {jump:.4f}. Vérifier si c'est normal (mouvement très rapide ?).")
        # On ne retourne pas False ici car ça peut être une vraie expression forte, 
        # mais on prévient.
    
    return True

def get_normalized_landmarks(image, face_mesh_detector):
    h_img, w_img, _ = image.shape
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = face_mesh_detector.process(rgb_image)
    
    if not result.multi_face_landmarks:
        return None

    facial_landmarks = result.multi_face_landmarks[0]
    coords = []
    for landmark in facial_landmarks.landmark:
        x = landmark.x * w_img
        y = landmark.y * h_img
        z = landmark.z * w_img 
        coords.append([x, y, z])
    
    coords = np.array(coords)

    # --- 1. CENTRAGE (Correction de position) ---
    centroid = np.mean(coords, axis=0)
    centered_coords = coords - centroid

    # --- 2. ALIGNEMENT / ROTATION (Correction d'inclinaison) ---
    # Indices MediaPipe des coins extérieurs des yeux
    LEFT_EYE_IDX = 33
    RIGHT_EYE_IDX = 263
    
    left_eye = centered_coords[LEFT_EYE_IDX]
    right_eye = centered_coords[RIGHT_EYE_IDX]
    
    # Calcul de l'angle d'inclinaison (Delta Y / Delta X)
    dY = right_eye[1] - left_eye[1]
    dX = right_eye[0] - left_eye[0]
    angle = np.arctan2(dY, dX) # Angle en radians
    
    # Matrice de rotation 2D (pour annuler l'angle)
    # On tourne dans le sens inverse (-angle)
    c, s = np.cos(-angle), np.sin(-angle)
    rotation_matrix = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
    
    # Application de la rotation sur tous les points (Produit matriciel)
    # Transposition nécessaire pour multiplier (3, N)
    rotated_coords = np.dot(centered_coords, rotation_matrix.T)

    # --- 3. NORMALISATION (Mise à l'échelle) ---
    # On recalcule la boite englobante APRES avoir redressé le visage
    min_coords = np.min(rotated_coords, axis=0)
    max_coords = np.max(rotated_coords, axis=0)
    bbox_dims = max_coords - min_coords
    
    scale = max(bbox_dims[0], bbox_dims[1])
    scale = max(scale, 1.0)
    
    final_coords = rotated_coords / scale
    
    return final_coords.flatten()

def build_caches(files):
    global GLOBAL_STD_FACE
    print("\n--- PASSE 1 : Construction des Références ---")
    neu_files = [f for f in files if '_NEU_' in f]
    
    for video_path in tqdm(neu_files):
        filename = os.path.basename(video_path)
        parts = filename.split('_')
        actor_id = parts[0]
        
        if actor_id in ACTOR_NEUTRAL_CACHE:
            continue
            
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            landmarks = get_normalized_landmarks(frame, face_mesh)
            if landmarks is not None:
                ACTOR_NEUTRAL_CACHE[actor_id] = landmarks
                if GLOBAL_STD_FACE is None:
                    GLOBAL_STD_FACE = landmarks.copy()
                    print(f"[INFO] Visage Standard défini (Acteur {actor_id})")

    print(f"[INFO] Cache terminé. {len(ACTOR_NEUTRAL_CACHE)} acteurs.")

def process_video_v5(video_path, actor_id, num_frames_target):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        cap.release()
        return None

    if actor_id in ACTOR_NEUTRAL_CACHE:
        actor_base_face = ACTOR_NEUTRAL_CACHE[actor_id]
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, f0 = cap.read()
        actor_base_face = get_normalized_landmarks(f0, face_mesh) if ret else None

    if actor_base_face is None or GLOBAL_STD_FACE is None:
        cap.release()
        return None

    features_list = []
    VECTOR_SIZE = 478 * 3 

    # --- INJECTION FRAME 0 ---
    features_list.append(GLOBAL_STD_FACE.copy())

    # --- TRAITEMENT ---
    frames_to_extract = num_frames_target - 1
    
    if frames_to_extract > 0:
        indices = np.linspace(0, total_frames - 1, frames_to_extract, dtype=int)

        for frame_idx in range(total_frames):
            if frame_idx not in indices:
                cap.grab()
                continue

            ret, frame = cap.read()
            if not ret: break
                
            current_vector = get_normalized_landmarks(frame, face_mesh)
            
            final_vector = np.zeros(VECTOR_SIZE)

            if current_vector is not None:
                # Retargeting Universel
                expression = current_vector - actor_base_face
                final_vector = GLOBAL_STD_FACE + expression
            
            features_list.append(final_vector)
            
            if len(features_list) >= num_frames_target:
                break
                
    cap.release()
    while len(features_list) < num_frames_target:
        features_list.append(np.zeros(VECTOR_SIZE))
        
    return np.array(features_list)

# --- MAIN ---

video_files = glob.glob(os.path.join(DATASET_PATH, "*.flv"))
print(f"Total fichiers : {len(video_files)}")

build_caches(video_files)

print(f"--- PASSE 2 : Génération avec Live Audit (Sortie: {OUTPUT_PATH}) ---")
count = 0
errors = 0

for video_path in tqdm(video_files):
    filename = os.path.basename(video_path)
    parts = filename.split('_')
    
    if len(parts) < 3: continue
    
    actor_id = parts[0]
    emotion_code = parts[2]
    
    if emotion_code in EMOTION_MAP:
        label = EMOTION_MAP[emotion_code]
        
        features_matrix = process_video_v5(video_path, actor_id, FRAMES_PER_VIDEO)
        
        if features_matrix is not None:
            # === LIVE AUDIT ===
            # On vérifie AVANT de sauvegarder ou juste après
            is_valid = live_audit(filename, features_matrix)
            
            if not is_valid:
                errors += 1
                print("⛔ Arrêt d'urgence : Incohérence détectée.")
                # Décommente la ligne suivante si tu veux que ça s'arrête net
                # sys.exit(1) 
            
            save_name = filename.replace('.flv', '')
            save_path = os.path.join(OUTPUT_PATH, save_name)
            np.savez(save_path, features=features_matrix, label=label)
            count += 1

print(f"Terminé. {count} fichiers générés. {errors} erreurs détectées.")
face_mesh.close()