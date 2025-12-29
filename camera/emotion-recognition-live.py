import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from collections import deque
from scipy.ndimage import gaussian_filter
import matplotlib.colors as mcolors
from PIL import Image
import time
import os

# ----------------------------
# 1. CONFIGURATION
# ----------------------------
MODEL_PATH = "C:\\Users\\33783\\Documents\\EISE\\S7\\IA\\PROJET\\Emotion_recognition\\train\\ck_plus_model_final.pth"

# CHEMIN DU DATASET (Pour récupérer le visage de référence)
DATASET_PATH = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\CK_Plus_All_Frames_Only"

CLASSES = ['anger', 'contempt', 'disgust', 'fear', 'happy', 'sadness', 'surprise']

CAM_INDEX = 0
CAP_BACKEND = cv2.CAP_MSMF
W, H = 1280, 720

# Paramètres (Alignés strictement sur motion_retargeting.py)
IMG_SIZE = 224
GLOBAL_MAX_MAG = 0.030   
NOISE_THRESHOLD = 0.003168 
SIGMA = 2.8              
STRIDE = 1 
BUFFER_SIZE = 10 
SQUELCH_LEVEL = 0.02

# Logique de Décision Live
MOTION_PIXEL_THRESHOLD = 200 
NEUTRAL_CONF_THRESHOLD = 0.50 
LOCK_THRESHOLD = 0.50 
EMOTION_HOLD_DURATION = 1.5 

# Indices MediaPipe
NOSE_TIP_IDX = 1
LEFT_EYE_IDX = 33
RIGHT_EYE_IDX = 263

# ----------------------------
# 2. CHARGEMENT MODÈLE
# ----------------------------
def load_trained_model():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Chargement du modèle sur {device}...")
    
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, len(CLASSES))
    )
    
    if not os.path.exists(MODEL_PATH):
        print(f"ERREUR : {MODEL_PATH} introuvable.")
        exit()

    try:
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"Erreur chargement modèle : {e}")
        exit()
        
    model.to(device)
    model.eval()
    return model, device

# ----------------------------
# 3. NORMALISATION (Version 2D stricte motion_retargeting)
# ----------------------------
def get_stable_normalized_landmarks(coords_3d):
    """
    Adapte la logique de motion_retargeting.py pour fonctionner
    avec les coordonnées brutes (x,y) sans prendre en compte Z.
    """
    coords = coords_3d[:, :2]

    # 1. Centrage
    nose = coords[NOSE_TIP_IDX]
    centered = coords - nose

    # 2. Rotation Roll (2D pure)
    le = centered[LEFT_EYE_IDX]
    re = centered[RIGHT_EYE_IDX]
    
    angle = np.arctan2(re[1] - le[1], re[0] - le[0])
    c, s = np.cos(-angle), np.sin(-angle)
    
    R = np.array([[c, -s], [s, c]])
    
    # Application de la rotation
    rotated = centered @ R.T

    # 3. Scale Yeux
    le_rot = rotated[LEFT_EYE_IDX]
    re_rot = rotated[RIGHT_EYE_IDX]
    dist = np.linalg.norm(re_rot - le_rot)
    
    scale = dist * 2.5 
    if scale == 0: scale = 1.0
    
    final = rotated / scale
    
    # Inversion Y (Spécifique pour l'image finale)
    final[:, 1] = -final[:, 1] 
    
    return final

# ----------------------------
# 4. RÉCUPÉRATION DU VISAGE DE RÉFÉRENCE (DATASET)
# ----------------------------
def load_reference_from_dataset(face_mesh_instance):
    """
    Parcourt le dataset CK+, trouve la première image valide et extrait
    ses landmarks pour définir GLOBAL_STD_FACE.
    """
    print(f"\n[INIT] Recherche du visage de référence dans : {DATASET_PATH}")
    
    if not os.path.exists(DATASET_PATH):
        print(f"ERREUR : Le dossier dataset n'existe pas : {DATASET_PATH}")
        return None

    # On trie pour être sûr de tomber sur le même dossier que le script d'entraînement
    emotions = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
    
    for emotion in emotions:
        emotion_path = os.path.join(DATASET_PATH, emotion)
        images = sorted([f for f in os.listdir(emotion_path) if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        if len(images) > 0:
            first_img_path = os.path.join(emotion_path, images[0])
            print(f"[INIT] Image de référence trouvée : {first_img_path}")
            
            frame = cv2.imread(first_img_path)
            if frame is None: continue
            
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh_instance.process(rgb)
            
            if results.multi_face_landmarks:
                lms = results.multi_face_landmarks[0].landmark
                # Simulation format 3D numpy pour la fonction de normalisation
                coords_3d = np.array([[p.x * w, p.y * h, 0] for p in lms])
                std_face = get_stable_normalized_landmarks(coords_3d)
                print("[INIT] GLOBAL_STD_FACE calculé avec succès depuis le dataset.")
                return std_face
    
    print("ERREUR : Impossible de trouver une image valide avec un visage dans le dataset.")
    return None

# ----------------------------
# 5. GÉNÉRATION IMAGE (RETARGETING)
# ----------------------------
def get_mediapipe_weights(n_landmarks):
    return np.ones(n_landmarks)

def generate_motion_image(buffer, std_face):
    features = np.array(buffer)
    n_frames = features.shape[0]

    if n_frames <= STRIDE: return None

    # Calcul Deltas (Mouvement pur de l'utilisateur)
    deltas = features[STRIDE:] - features[:-STRIDE]
    
    # --- RETARGETING ---
    # On projette le mouvement sur la référence CK+ (std_face)
    num_motion_frames = deltas.shape[0]
    positions = np.tile(std_face, (num_motion_frames, 1, 1))

    # Filtrage du bruit
    magnitudes_raw = np.linalg.norm(deltas, axis=2)
    deltas[magnitudes_raw < NOISE_THRESHOLD] = 0
    
    # Poids Uniformes
    w = get_mediapipe_weights(features.shape[1])
    deltas = deltas * w[np.newaxis, :, np.newaxis]

    # Histogramme (Range strict [-0.6, 0.6])
    range_map = [[-0.6, 0.6], [-0.6, 0.6]]
    
    flat_x = positions[:, :, 0].flatten()
    flat_y = positions[:, :, 1].flatten()
    flat_dx = deltas[:, :, 0].flatten()
    flat_dy = deltas[:, :, 1].flatten()

    grid_dx, _, _ = np.histogram2d(flat_x, flat_y, bins=IMG_SIZE, range=range_map, weights=flat_dx)
    grid_dy, _, _ = np.histogram2d(flat_x, flat_y, bins=IMG_SIZE, range=range_map, weights=flat_dy)

    # Lissage (Sigma = 2.8)
    smooth_dx = gaussian_filter(grid_dx.T, sigma=SIGMA)
    smooth_dy = gaussian_filter(grid_dy.T, sigma=SIGMA)
    
    magnitude = np.sqrt(smooth_dx**2 + smooth_dy**2)
    angle = np.arctan2(smooth_dy, smooth_dx)
    
    # Encodage HSV
    hue = (angle + np.pi) / (2 * np.pi)
    
    norm_mag = np.clip(magnitude / GLOBAL_MAX_MAG, 0, 1)
    norm_mag = np.where(norm_mag < SQUELCH_LEVEL, 0, norm_mag)
    
    value = norm_mag 
    saturation = np.where(value > 0.05, 1.0, 0.0)
    
    hsv_img = np.dstack((hue, saturation, value))
    rgb_img = mcolors.hsv_to_rgb(hsv_img)
    
    final_img = (rgb_img * 255).astype(np.uint8)

    # Flip Vertical pour le CNN
    final_img = cv2.flip(final_img, 0)
    
    return final_img

# ----------------------------
# 6. MAIN
# ----------------------------
def main():
    model, device = load_trained_model()
    
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    mp_face_mesh = mp.solutions.face_mesh
    # Note: On utilise le même objet face_mesh pour l'init et le live pour économiser les ressources
    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    # --- CHARGEMENT DU VISAGE DE RÉFÉRENCE ---
    GLOBAL_STD_FACE = load_reference_from_dataset(face_mesh)
    
    if GLOBAL_STD_FACE is None:
        print("CRITIQUE : Impossible de charger le visage de référence. Arrêt.")
        return

    cap = cv2.VideoCapture(CAM_INDEX, CAP_BACKEND)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, 30) 

    landmark_buffer = deque(maxlen=BUFFER_SIZE)
    prediction_buffer = deque(maxlen=3) 

    locked_emotion = "Neutral"
    locked_prob = 1.0
    is_processing_motion = False 
    last_emotion_time = 0 

    print("--- LIVE : DÉMARRAGE ---")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # VUE UTILISATEUR
        frame_display = cv2.flip(frame, 1)
        
        # VUE IA
        frame_ai = frame 

        h, w_img = frame_ai.shape[:2]
        rgb = cv2.cvtColor(frame_ai, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        
        viz_probs = np.zeros((300, 300, 3), dtype=np.uint8)
        motion_img_display = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

        if results.multi_face_landmarks:
            lms = results.multi_face_landmarks[0].landmark
            coords_3d = np.array([[p.x * w_img, p.y * h, p.z * w_img] for p in lms])
            
            # Normalisation des landmarks de l'utilisateur
            stable_lms_2d = get_stable_normalized_landmarks(coords_3d)

            # --- INFERENCE ---
            landmark_buffer.append(stable_lms_2d)

            if len(landmark_buffer) == BUFFER_SIZE:
                # Retargeting : Mouvement de l'User + Visage du Dataset
                motion_img = generate_motion_image(landmark_buffer, GLOBAL_STD_FACE)
                
                if motion_img is not None:
                    motion_img_display = motion_img
                    
                    active_pixels = np.count_nonzero(np.sum(motion_img, axis=2) > 20)
                    is_moving = active_pixels > MOTION_PIXEL_THRESHOLD
                    is_processing_motion = is_moving

                    if is_moving:
                        pil_img = Image.fromarray(motion_img)
                        input_tensor = preprocess(pil_img).unsqueeze(0).to(device)
                        
                        with torch.no_grad():
                            outputs = model(input_tensor)
                            probs = torch.nn.functional.softmax(outputs, dim=1)
                        
                        prediction_buffer.append(probs.cpu().numpy()[0])
                        avg_probs = np.mean(prediction_buffer, axis=0)
                        
                        best_idx = np.argmax(avg_probs)
                        best_prob = avg_probs[best_idx]
                        best_class = CLASSES[best_idx]

                        current_time = time.time()
                        current_threshold = 0.55 if best_class == 'sadness' else LOCK_THRESHOLD

                        if locked_emotion == "Neutral" or (current_time - last_emotion_time > EMOTION_HOLD_DURATION):
                            if best_prob < NEUTRAL_CONF_THRESHOLD:
                                detected_emotion = "Neutral"
                                locked_emotion = "Neutral"
                                locked_prob = 1.0 - best_prob
                            else:
                                detected_emotion = best_class
                                if best_prob > current_threshold:
                                    if locked_emotion != detected_emotion:
                                        last_emotion_time = current_time
                                    locked_emotion = detected_emotion
                                    locked_prob = best_prob
                                else:
                                    if best_class == 'sadness': 
                                        locked_emotion = "Neutral"

                        # Barres
                        for i, (lbl, scr) in enumerate(zip(CLASSES, avg_probs)):
                            is_winner = (i == best_idx)
                            col = (0, 255, 0) if (is_winner and scr > NEUTRAL_CONF_THRESHOLD) else (50, 50, 50)
                            if is_winner and scr <= NEUTRAL_CONF_THRESHOLD: col = (0, 255, 255)
                            cv2.rectangle(viz_probs, (100, 20+i*35), (100+int(scr*180), 45+i*35), col, -1)
                            cv2.putText(viz_probs, lbl, (5, 40+i*35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

                    else:
                        cv2.putText(viz_probs, "NO MOTION", (80, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 1)

        # AFFICHAGE
        status_color = (0, 255, 0) if is_processing_motion else (0, 165, 255)
        cv2.putText(frame_display, f"{locked_emotion}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, status_color, 3)
        
        sub_txt = "Waiting..." if locked_emotion == "Neutral" else f"Conf: {locked_prob:.2f}"
        cv2.putText(frame_display, sub_txt, (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        view_ai_bgr = cv2.cvtColor(motion_img_display, cv2.COLOR_RGB2BGR)

        cv2.imshow("Webcam CK+", frame_display)
        cv2.imshow("Motion Retargeting (Ref Face: CK+)", view_ai_bgr) 
        cv2.imshow("Probabilities", viz_probs)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()

if __name__ == "__main__":
    main()