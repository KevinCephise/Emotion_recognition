import os
import shutil

# --- CONFIGURATION DES CHEMINS ---
PATH_IMAGES = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\CK+\data\extended-cohn-kanade-images\cohn-kanade-images"
PATH_LABELS = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\CK+\data\Emotion_labels\Emotion"
PATH_OUTPUT = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\CK_Plus_All_Frames_Only"

# Correspondance officielle
EMOTIONS = {
    1: "anger",
    2: "contempt",
    3: "disgust",
    4: "fear",
    5: "happy",
    6: "sadness",
    7: "surprise"
}

# 1. Création des dossiers de sortie (Uniquement les 7 émotions)
if not os.path.exists(PATH_OUTPUT):
    os.makedirs(PATH_OUTPUT)

for emo_name in EMOTIONS.values():
    os.makedirs(os.path.join(PATH_OUTPUT, emo_name), exist_ok=True)

print("Début de la copie de TOUTES les frames...")

# Compteurs pour le résumé
stats = {emo: 0 for emo in EMOTIONS.values()}

# 2. Parcours des labels
for subject in os.listdir(PATH_LABELS):
    sub_label_path = os.path.join(PATH_LABELS, subject)
    if not os.path.isdir(sub_label_path): continue

    for sequence in os.listdir(sub_label_path):
        seq_label_path = os.path.join(sub_label_path, sequence)
        if not os.path.isdir(seq_label_path): continue

        label_files = [f for f in os.listdir(seq_label_path) if f.endswith('.txt')]
        
        if label_files:
            # Lecture du label dans le fichier .txt
            with open(os.path.join(seq_label_path, label_files[0]), 'r') as f:
                emotion_idx = int(float(f.read().strip()))
                emotion_name = EMOTIONS[emotion_idx]

            # Accès au dossier d'images correspondant
            img_folder_path = os.path.join(PATH_IMAGES, subject, sequence)
            if os.path.exists(img_folder_path):
                images = [i for i in os.listdir(img_folder_path) if i.endswith(('.png', '.jpg'))]
                
                for img_name in images:
                    src_path = os.path.join(img_folder_path, img_name)
                    # On crée un nom unique pour éviter d'écraser des fichiers ayant le même numéro
                    unique_name = f"{subject}_{sequence}_{img_name}"
                    dst_path = os.path.join(PATH_OUTPUT, emotion_name, unique_name)
                    
                    shutil.copy(src_path, dst_path)
                    stats[emotion_name] += 1

print("\n--- Organisation terminée ! ---")
print("Récapitulatif du nombre d'images par émotion :")
for folder, count in stats.items():
    print(f"- {folder}: {count} images")