import cv2
import mediapipe as mp
import numpy as np
import os
from tqdm import tqdm

# --- CONFIGURATION ---
# Votre chemin spécifique
DATASET_PATH = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\CK_Plus_All_Frames_Only"

# Indices MediaPipe (Mêmes que le script principal pour cohérence)
NOSE_TIP_IDX = 1
LEFT_EYE_IDX = 33
RIGHT_EYE_IDX = 263

# Init MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

def get_stable_normalized_landmarks(image):
    """
    Même fonction de normalisation que votre script principal.
    C'est CRUCIAL d'utiliser la même logique pour que la calibration soit valide.
    """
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

def calibrate_ck_plus():
    if not os.path.exists(DATASET_PATH):
        print(f"ERREUR : Le dossier n'existe pas : {DATASET_PATH}")
        return

    print("--- DÉBUT DE LA CALIBRATION SUR CK+ ---")
    print("Lecture des séquences et calcul des mouvements...")
    
    all_magnitudes = []
    
    # Récupérer la liste des émotions
    emotions = [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))]
    
    # Pour la calibration, on ne va pas tout traiter si c'est trop long.
    # On va prendre un échantillon de 50 séquences au total pour aller vite.
    sequences_to_process = []
    
    for emotion in emotions:
        emo_path = os.path.join(DATASET_PATH, emotion)
        all_files = sorted([f for f in os.listdir(emo_path) if f.endswith(('.png', '.jpg'))])
        
        # Regroupement rapide par séquence
        local_seqs = {}
        for f in all_files:
            parts = f.split('_')
            seq_id = f"{parts[0]}_{parts[1]}"
            if seq_id not in local_seqs: local_seqs[seq_id] = []
            local_seqs[seq_id].append(os.path.join(emo_path, f))
            
        # On ajoute les séquences trouvées à notre liste globale
        for seq_id, files in local_seqs.items():
            sequences_to_process.append(files)

    # On mélange et on limite à 50 séquences pour la rapidité (suffisant pour calibrer)
    import random
    random.shuffle(sequences_to_process)
    limit = min(len(sequences_to_process), 50)
    
    print(f"Analyse de {limit} séquences aléatoires...")

    for img_list in tqdm(sequences_to_process[:limit]):
        # Trier par ordre chronologique
        img_list.sort()
        
        buffer = []
        for img_path in img_list:
            frame = cv2.imread(img_path)
            if frame is None: continue
            
            lms = get_stable_normalized_landmarks(frame)
            if lms is not None:
                buffer.append(lms)
        
        # Calcul du mouvement si on a assez de frames
        if len(buffer) > 1:
            features = np.array(buffer) # (Frames, 478, 2)
            
            # Calcul des vecteurs de mouvement (Deltas)
            deltas = features[1:] - features[:-1]
            
            # Magnitude (vitesse) du mouvement
            mags = np.linalg.norm(deltas, axis=2).flatten()
            
            # On ignore les valeurs nulles parfaites (erreurs)
            mags = mags[mags > 0]
            
            all_magnitudes.extend(mags)

    if not all_magnitudes:
        print("Erreur : Aucune donnée de mouvement extraite.")
        return

    all_magnitudes = np.array(all_magnitudes)

    # --- CALCUL STATISTIQUES ---
    
    # Le bruit est souvent la médiane des petits mouvements * un facteur
    noise_est = np.percentile(all_magnitudes, 50) 
    recommended_noise = noise_est * 1.5 
    
    # Le max global pour la normalisation des couleurs (99.5% pour exclure les bugs)
    max_mag = np.percentile(all_magnitudes, 99.5)

    print("\n" + "="*40)
    print(" RÉSULTATS DE LA CALIBRATION (CK+) ".center(40))
    print("="*40)
    print(f"Vecteurs analysés : {len(all_magnitudes)}")
    print(f"Moyenne brute     : {np.mean(all_magnitudes):.6f}")
    print("-" * 40)
    print(f"VALEURS RECOMMANDÉES :")
    print(f"NOISE_THRESHOLD = {recommended_noise:.6f}")
    print(f"GLOBAL_MAX_MAG  = {max_mag:.6f}")
    print("="*40)

if __name__ == "__main__":
    calibrate_ck_plus()

#VALEURS RECOMMANDÉES :
#NOISE_THRESHOLD = 0.003168
#GLOBAL_MAX_MAG  = 0.040007