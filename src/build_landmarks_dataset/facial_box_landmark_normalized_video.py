import cv2
import mediapipe as mp
import numpy as np
import os
import glob
from tqdm import tqdm # Barre de progression (pip install tqdm)

# --- CONFIGURATION ---
DATASET_PATH = "../../../CREMA-D/VideoFlash" # Modifie ceci vers tes vidéos CREMA-D ../../CREMA-D/VideoFlash
OUTPUT_PATH = "../../runs/processed_data"  # Dossier de sortie pour les fichiers traités
FRAMES_PER_VIDEO = 20 # Nombre de frames à prendre par vidéo (X frames)
FACE_MESH_STATIC = False # False car on traite de la vidéo maintenant

# Dictionnaire des émotions CREMA-D vers un label numérique
EMOTION_MAP = {
    'NEU': 0, # Neutre
    'HAP': 1, # Joie
    'SAD': 2, # Tristesse
    'ANG': 3, # Colère
    'FEA': 4, # Peur
    'DIS': 5  # Degout
}

# Initialisation MediaPipe
mp_face_mesh = mp.solutions.face_mesh
# On met max_num_faces=1 car CREMA-D ne contient qu'une personne par vidéo
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

if not os.path.exists(OUTPUT_PATH):
    os.makedirs(OUTPUT_PATH)

def get_normalized_landmarks(image, face_mesh_detector):
    """
    Extrait et normalise les landmarks pour une frame donnée.
    Retourne un vecteur (1404,) ou None si aucun visage n'est détecté.
    """
    h_img, w_img, _ = image.shape
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    result = face_mesh_detector.process(rgb_image)
    
    if not result.multi_face_landmarks:
        return None

    # On prend le premier visage
    facial_landmarks = result.multi_face_landmarks[0]
    
    coords = []
    for landmark in facial_landmarks.landmark:
        x = landmark.x * w_img
        y = landmark.y * h_img
        z = landmark.z * w_img # Profondeur relative
        coords.append([x, y, z])
    
    coords = np.array(coords) # (468, 3)
    
    # Normalisation centrée sans déformation (conservation aspect ratio)
    min_coords = np.min(coords, axis=0)
    max_coords = np.max(coords, axis=0)
    bbox_dims = max_coords - min_coords
    center = min_coords + bbox_dims / 2
    
    # Échelle basée sur la plus grande dimension pour ne pas écraser le visage
    scale = max(bbox_dims[0], bbox_dims[1])
    scale = max(scale, 1.0) # Sécurité
    
    normalized_coords = (coords - center) / scale
    
    # Aplatissement en vecteur (468 * 3 = 1404)
    return normalized_coords.flatten()

def process_video(video_path, num_frames_target):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        cap.release()
        return None

    indices = np.linspace(0, total_frames - 1, num_frames_target, dtype=int)
    features_list = []
    
    # --- CORRECTION 1 : Définir la bonne taille attendue ---
    # Si refine_landmarks=True -> 478 points. Sinon 468.
    # 478 * 3 = 1434
    VECTOR_SIZE = 478 * 3 
    
    for frame_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx in indices:
            vector = get_normalized_landmarks(frame, face_mesh)
            
            if vector is None:
                # --- CORRECTION 2 : Utiliser la bonne taille pour les zéros ---
                vector = np.zeros(VECTOR_SIZE) 
                
            features_list.append(vector)
            
            if len(features_list) >= num_frames_target:
                break
                
    cap.release()
    
    # --- CORRECTION 3 : Padding final avec la bonne taille ---
    while len(features_list) < num_frames_target:
        features_list.append(np.zeros(VECTOR_SIZE))
        
    return np.array(features_list)

# --- BOUCLE PRINCIPALE ---

# Liste tous les fichiers .flv
video_files = glob.glob(os.path.join(DATASET_PATH, "*.flv"))
print(f"Trouvé {len(video_files)} vidéos.")

for video_path in tqdm(video_files):
    # 1. Extraction du label depuis le nom de fichier
    # Format: 1001_DFA_ANG_XX.flv -> On veut 'ANG'
    filename = os.path.basename(video_path)
    parts = filename.split('_')
    
    # Vérification de sécurité format fichier
    if len(parts) < 3:
        continue
        
    emotion_code = parts[2] # C'est généralement le 3ème élément
    
    if emotion_code in EMOTION_MAP:
        label = EMOTION_MAP[emotion_code]
        
        # 2. Traitement de la vidéo
        features_matrix = process_video(video_path, FRAMES_PER_VIDEO)
        
        if features_matrix is not None:
            # 3. Sauvegarde
            # Nom de sortie : 1001_DFA_ANG_XX.npy
            save_name = filename.replace('.flv', '')
            save_path = os.path.join(OUTPUT_PATH, save_name)
            
            # On sauvegarde un dictionnaire contenant les features ET le label
            # C'est plus propre que deux fichiers séparés
            np.savez(save_path, features=features_matrix, label=label)

print("Traitement terminé.")
face_mesh.close()