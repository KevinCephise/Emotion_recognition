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

# ----------------------------
# 1. CONFIGURATION
# ----------------------------
MODEL_PATH = "../train/emotion_model_final.pth"   
# IMPORTANT : L'ordre exact de vos dossiers d'entrainement
CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad'] 

CAM_INDEX = 0
CAP_BACKEND = cv2.CAP_MSMF 
W, H = 1280, 720

# Paramètres Motion Encoding
IMG_SIZE = 224
GLOBAL_MAX_MAG = 0.046254
NOISE_THRESHOLD = 0.003
STRIDE = 5
BUFFER_SIZE = 30 

# Paramètres de Stabilisation et Logique
MOTION_PIXEL_THRESHOLD = 400  # Seuil de "Quantité de mouvement" pour activer l'IA
NEUTRAL_CONF_THRESHOLD = 0.50 # <--- NOUVEAU : En dessous de 50%, c'est "Neutral"
LOCK_THRESHOLD = 0.60        # Pour valider une émotion FORTE, il faut > 60%
EMOTION_HOLD_DURATION = 2.0  # Durée minimale d'affichage d'une émotion (secondes)

# Indices MediaPipe
NOSE_TIP_IDX = 1
LEFT_EYE_IDX = 33
RIGHT_EYE_IDX = 263

# ----------------------------
# 2. CHARGEMENT DU MODÈLE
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
    
    try:
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"ERREUR : Impossible de charger {MODEL_PATH}")
        exit()
        
    model.to(device)
    model.eval()
    return model, device

# ----------------------------
# 3. NORMALISATION STABLE
# ----------------------------
def get_stable_normalized_landmarks(coords_xyz):
    nose = coords_xyz[NOSE_TIP_IDX]
    centered = coords_xyz - nose

    le = centered[LEFT_EYE_IDX]
    re = centered[RIGHT_EYE_IDX]
    dY = re[1] - le[1]
    dX = re[0] - le[0]
    angle = np.arctan2(dY, dX)
    c, s = np.cos(-angle), np.sin(-angle)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    rotated = centered @ R.T

    le_rot = rotated[LEFT_EYE_IDX]
    re_rot = rotated[RIGHT_EYE_IDX]
    eye_dist = np.linalg.norm(re_rot[:2] - le_rot[:2])
    
    scale = eye_dist * 2.5 
    if scale == 0: scale = 1.0
    
    final = rotated / scale
    return final

# ----------------------------
# 4. MOTION ENCODING
# ----------------------------
def get_mediapipe_weights(n_landmarks):
    weights = np.ones(n_landmarks)
    chin = [175, 152, 377, 400, 378, 379, 365, 397, 288, 435, 367]
    brows = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
    nose_sides = [198, 209, 49, 48, 219, 218, 420, 431, 279, 278, 438, 439]
    
    weights[chin] = 5.0      
    weights[brows] = 3.0     
    weights[nose_sides] = 4.0 
    return weights

def generate_motion_image(buffer):
    features = np.array(buffer)
    n_frames = features.shape[0]
    reshaped = features[:, :, :2]

    if n_frames <= STRIDE: return None

    deltas = reshaped[STRIDE:] - reshaped[:-STRIDE]
    positions = reshaped[:-STRIDE]

    rigid_indices = [1, 33, 263, 168] 
    global_motion = np.mean(deltas[:, rigid_indices, :], axis=1)
    deltas = deltas - global_motion[:, np.newaxis, :]

    magnitudes_raw = np.linalg.norm(deltas, axis=2)
    deltas[magnitudes_raw < NOISE_THRESHOLD] = 0
    
    w = get_mediapipe_weights(reshaped.shape[1])
    deltas = deltas * w[np.newaxis, :, np.newaxis]

    range_map = [[-0.65, 0.65], [-0.65, 0.65]]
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
    SQUELCH_LEVEL = 0.03 
    norm_mag = np.where(norm_mag < SQUELCH_LEVEL, 0, norm_mag)
    
    value = np.power(norm_mag, 0.7)
    saturation = np.where(value > 0.01, 1.0, 0.0)
    
    hsv_img = np.dstack((hue, saturation, value))
    rgb_img = mcolors.hsv_to_rgb(hsv_img)
    
    return (rgb_img * 255).astype(np.uint8)

# ----------------------------
# 5. BOUCLE PRINCIPALE
# ----------------------------
def main():
    model, device = load_trained_model()
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(CAM_INDEX, CAP_BACKEND)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

    landmark_buffer = deque(maxlen=BUFFER_SIZE)
    prediction_buffer = deque(maxlen=5)

    # --- ÉTATS DU SYSTÈME ---
    locked_emotion = "Neutral"
    locked_prob = 1.0
    is_processing_motion = False 
    last_emotion_time = 0 
    
    # On repère l'index de "Neutral" pour l'ignorer dans les calculs de force
    try:
        NEUTRAL_INDEX = CLASSES.index('Neutral')
    except ValueError:
        NEUTRAL_INDEX = -1

    print("--- DÉMARRAGE : GESTION INTELLIGENTE DE NEUTRAL ---")

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = face_mesh.process(rgb)
        
        viz_probs = np.zeros((250, 300, 3), dtype=np.uint8)
        motion_img_display = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

        if results.multi_face_landmarks:
            lms = results.multi_face_landmarks[0].landmark
            coords_3d = np.array([[p.x * w, p.y * h, p.z * w] for p in lms])
            stable_lms = get_stable_normalized_landmarks(coords_3d)
            landmark_buffer.append(stable_lms)

            if len(landmark_buffer) == BUFFER_SIZE:
                motion_img = generate_motion_image(landmark_buffer)
                
                if motion_img is not None:
                    motion_img_display = motion_img
                    
                    # Activité
                    active_pixels = np.count_nonzero(np.sum(motion_img, axis=2) > 20)
                    is_moving = active_pixels > MOTION_PIXEL_THRESHOLD
                    is_processing_motion = is_moving

                    if is_moving:
                        # 1. Inference
                        pil_img = Image.fromarray(motion_img)
                        input_tensor = preprocess(pil_img).unsqueeze(0).to(device)
                        
                        with torch.no_grad():
                            outputs = model(input_tensor)
                            probs = torch.nn.functional.softmax(outputs, dim=1)
                        
                        prediction_buffer.append(probs.cpu().numpy()[0])
                        avg_probs = np.mean(prediction_buffer, axis=0)
                        
                        # 2. LOGIQUE NEUTRAL vs EMOTION FORTE
                        # On crée une copie des probs où on met "Neutral" à 0 pour trouver la 2ème meilleure
                        decision_probs = avg_probs.copy()
                        if NEUTRAL_INDEX != -1:
                            decision_probs[NEUTRAL_INDEX] = 0.0

                        best_strong_idx = np.argmax(decision_probs)
                        best_strong_prob = decision_probs[best_strong_idx]
                        best_strong_class = CLASSES[best_strong_idx]

                        current_time = time.time()
                        # On ne change l'émotion que si :
                        # 1. On est sur "Neutral" (pas de verrouillage)
                        # 2. OU le temps de maintien (2s) est écoulé
                        if locked_emotion == "Neutral" or (current_time - last_emotion_time > EMOTION_HOLD_DURATION):

                            if best_strong_prob < NEUTRAL_CONF_THRESHOLD:
                                # C'est faible => C'est donc "Neutral"
                                detected_emotion = "Neutral"
                                detected_conf = best_strong_prob # On affiche le score faible pour debug
                                
                                # Si on détecte "rien de spécial" alors que ça bouge,
                                # on peut forcer le retour à Neutral (déverrouillage)
                                locked_emotion = "Neutral"
                                locked_prob = 1.0
                                
                            else:
                                # C'est une émotion forte potentielle
                                detected_emotion = best_strong_class
                                detected_conf = best_strong_prob
                                
                                # On ne VERROUILLE cette émotion que si elle est TRÈS forte (> 60%)
                                if detected_conf > LOCK_THRESHOLD:
                                    if locked_emotion != detected_emotion:
                                        last_emotion_time = current_time
                                        
                                    locked_emotion = detected_emotion
                                    locked_emotion = detected_emotion
                                locked_prob = detected_conf

                        # Affichage Barres
                        for i, (lbl, scr) in enumerate(zip(CLASSES, avg_probs)):
                            # On grise la barre Neutral car elle n'est plus "active" dans la décision
                            is_neutral_bar = (i == NEUTRAL_INDEX)
                            
                            if is_neutral_bar:
                                col = (100, 100, 100) # Gris
                                txt = f"{lbl} (Ignored)"
                            elif i == best_strong_idx:
                                # Couleur change selon si ça dépasse le seuil ou pas
                                col = (0, 255, 0) if scr > NEUTRAL_CONF_THRESHOLD else (0, 255, 255) # Jaune si faible
                                txt = lbl
                            else:
                                col = (50, 50, 50)
                                txt = lbl
                                
                            cv2.rectangle(viz_probs, (120, 20+i*30), (120+int(scr*150), 40+i*30), col, -1)
                            cv2.putText(viz_probs, txt, (5, 35+i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
                            
                        # Ligne seuil visuelle sur les barres
                        cv2.line(viz_probs, (120+int(NEUTRAL_CONF_THRESHOLD*150), 0), (120+int(NEUTRAL_CONF_THRESHOLD*150), 200), (0,0,255), 1)

                    else:
                        cv2.putText(viz_probs, "NO MOTION", (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)

        # --- AFFICHAGE ---
        status_color = (0, 255, 0) if is_processing_motion else (0, 165, 255)
        
        cv2.putText(frame, f"{locked_emotion}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, status_color, 3)
        
        # Petit sous-texte explicatif
        if locked_emotion == "Neutral":
             sub_txt = "Waiting for strong expression..."
        else:
             sub_txt = f"Locked Conf: {locked_prob:.2f}"
             
        cv2.putText(frame, sub_txt, (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        if not is_processing_motion and locked_emotion != "Neutral":
             cv2.putText(frame, "[HOLDING]", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)

        cv2.imshow("Webcam Analysis", frame)
        cv2.imshow("AI Vision", cv2.cvtColor(motion_img_display, cv2.COLOR_RGB2BGR)) 
        cv2.imshow("Stats", viz_probs)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()

if __name__ == "__main__":
    main()