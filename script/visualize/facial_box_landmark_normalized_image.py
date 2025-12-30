import cv2
import mediapipe as mp
import numpy as np # Très utile pour vectoriser les calculs

# Configuration MediaPipe
mp_face_mesh = mp.solutions.face_mesh
# static_image_mode=True pour tes tests sur photo, mais False pour la vidéo plus tard
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)

# Chargement image
image = cv2.imread('../../data/image_example_landmark/elon_musk.jpg')
if image is None:
    raise ValueError("Image introuvable")

h_img, w_img, _ = image.shape
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Inference
result = face_mesh.process(rgb_image)

if result.multi_face_landmarks:
    for facial_landmarks in result.multi_face_landmarks:
        # 1. Récupération des coordonnées brutes (x, y, z)
        # On utilise une liste numpy pour faciliter les calculs matriciels
        coords = []
        for landmark in facial_landmarks.landmark:
            # x et y sont normalisés par l'image (0-1), on remet en pixels
            # z est une valeur relative à la largeur de l'image chez MediaPipe
            x = landmark.x * w_img
            y = landmark.y * h_img
            z = landmark.z * w_img 
            coords.append([x, y, z])
        
        coords = np.array(coords) # Shape: (468, 3)

        # 2. Calcul du centre de la Bounding Box
        min_coords = np.min(coords, axis=0) # [min_x, min_y, min_z]
        max_coords = np.max(coords, axis=0) # [max_x, max_y, max_z]
        
        bbox_dims = max_coords - min_coords # [width, height, depth]
        center = min_coords + bbox_dims / 2
        
        # 3. Facteur d'échelle (Scale)
        # On prend le max entre width et height pour ne pas déformer le visage
        scale = max(bbox_dims[0], bbox_dims[1])
        # Évite la division par 0
        scale = max(scale, 1.0) 

        # 4. Normalisation
        # Formule : (valeur - centre) / echelle
        # Le visage sera centré autour de 0, et compris grosso modo entre -0.5 et 0.5
        normalized_coords = (coords - center) / scale

        # 5. Aplatissement (Flatten) pour obtenir v_t
        # Transforme la matrice (468, 3) en vecteur (1404,)
        feature_vector = normalized_coords.flatten()

        print(f"Shape originale : {coords.shape}")       # (468, 3)
        print(f"Shape vecteur v_t : {feature_vector.shape}") # (1404,)
        print("Premiers points normalisés (x, y, z) :\n", normalized_coords[:3])

        # --- Visualisation Debug (Optionnel) ---
        # Pour vérifier, on redessine sur une image noire
        debug_img = np.zeros((500, 500, 3), dtype=np.uint8)
        scale_visu = 200 # Zoom pour voir à l'écran
        offset_visu = 250 # Centre de l'image de debug
        
        for p in normalized_coords:
            px = int(p[0] * scale_visu + offset_visu)
            py = int(p[1] * scale_visu + offset_visu)
            cv2.circle(debug_img, (px, py), 1, (0, 255, 0), -1)
            
        cv2.imshow('Face Normalisee', debug_img)

cv2.imshow('Original', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
face_mesh.close()