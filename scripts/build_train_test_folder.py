import os
import shutil
import random
import numpy as np

# --- CONFIGURATION ---
# Dossier où sont vos images générées (Source)
SOURCE_DIR = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\CK_Plus_Motion_Encoded_Retargeted"

# Dossier final pour l'entraînement (Destination)
DEST_DIR = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\Emotion_recognition\data\motion_encoding_retargeted_dataset"

# Ratio de séparation (0.8 = 80% Train, 20% Test)
TRAIN_RATIO = 0.8
SEED = 4  # Pour que la séparation soit toujours la même si vous relancez

def split_dataset():
    # 1. Vérifications
    if not os.path.exists(SOURCE_DIR):
        print(f"ERREUR : Le dossier source n'existe pas : {SOURCE_DIR}")
        return

    # Création des dossiers train/test
    for split in ['train', 'test']:
        split_path = os.path.join(DEST_DIR, split)
        if os.path.exists(split_path):
            shutil.rmtree(split_path) # On nettoie si ça existe déjà pour repartir à zéro
        os.makedirs(split_path)

    # 2. Récupérer tous les sujets (Sxxx) disponibles
    # On scanne tout le dataset pour lister les acteurs uniques
    all_subjects = set()
    emotions = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]
    
    print("Analyse des sujets...")
    for emo in emotions:
        emo_path = os.path.join(SOURCE_DIR, emo)
        files = os.listdir(emo_path)
        for f in files:
            # Le nom est Sxxx_yyy.png, on veut juste Sxxx
            subject_id = f.split('_')[0]
            all_subjects.add(subject_id)
            
    subjects_list = sorted(list(all_subjects))
    total_subjects = len(subjects_list)
    
    # 3. Mélanger et Séparer les Sujets
    random.seed(SEED)
    random.shuffle(subjects_list)
    
    split_idx = int(total_subjects * TRAIN_RATIO)
    train_subjects = set(subjects_list[:split_idx])
    test_subjects = set(subjects_list[split_idx:])
    
    print(f"Total sujets : {total_subjects}")
    print(f"Sujets Train : {len(train_subjects)} (ex: {list(train_subjects)[:3]}...)")
    print(f"Sujets Test  : {len(test_subjects)} (ex: {list(test_subjects)[:3]}...)")
    print("-" * 30)

    # 4. Copie des fichiers
    stats = {'train': {}, 'test': {}}
    
    for emo in emotions:
        # Créer les sous-dossiers d'émotion dans train et test
        os.makedirs(os.path.join(DEST_DIR, 'train', emo), exist_ok=True)
        os.makedirs(os.path.join(DEST_DIR, 'test', emo), exist_ok=True)
        
        stats['train'][emo] = 0
        stats['test'][emo] = 0
        
        src_emo_path = os.path.join(SOURCE_DIR, emo)
        files = [f for f in os.listdir(src_emo_path) if f.endswith('.png')]
        
        for f in files:
            subject_id = f.split('_')[0]
            src_file = os.path.join(src_emo_path, f)
            
            if subject_id in train_subjects:
                dst_file = os.path.join(DEST_DIR, 'train', emo, f)
                shutil.copy(src_file, dst_file)
                stats['train'][emo] += 1
            else:
                dst_file = os.path.join(DEST_DIR, 'test', emo, f)
                shutil.copy(src_file, dst_file)
                stats['test'][emo] += 1

    # 5. Résumé
    print("\n--- RÉSUMÉ DE LA SÉPARATION ---")
    print(f"{'Emotion':<15} | {'Train':<10} | {'Test':<10} | {'Total':<10}")
    print("-" * 55)
    
    total_train = 0
    total_test = 0
    
    for emo in emotions:
        n_train = stats['train'][emo]
        n_test = stats['test'][emo]
        print(f"{emo:<15} | {n_train:<10} | {n_test:<10} | {n_train + n_test:<10}")
        total_train += n_train
        total_test += n_test
        
    print("-" * 55)
    print(f"{'TOTAL':<15} | {total_train:<10} | {total_test:<10} | {total_train + total_test:<10}")
    print(f"\nDonnées prêtes dans : {DEST_DIR}")

if __name__ == "__main__":
    split_dataset()