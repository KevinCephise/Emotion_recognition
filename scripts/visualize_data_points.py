import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import glob
import sys

def visualize_landmarks(file_path):
    """
    Charge un fichier .npz et visualise les landmarks 3D pour les premières frames.
    """
    if not os.path.exists(file_path):
        print(f"Erreur: Le fichier {file_path} n'existe pas.")
        return

    # Charger le fichier .npz
    try:
        data = np.load(file_path)
    except Exception as e:
        print(f"Erreur lors du chargement du fichier: {e}")
        return
    
    # Extraire les features et le label
    if 'features' not in data:
        print("Erreur: Pas de clé 'features' dans le fichier.")
        print("Clés disponibles:", data.files)
        return

    features = data['features']
    label = data['label'] if 'label' in data else 'Inconnu'
    
    print(f"Fichier: {os.path.basename(file_path)}")
    print(f"Label émotion: {label}")
    print(f"Shape originale des features: {features.shape}")
    
    # features est de forme (n_frames, n_landmarks * 3)
    n_frames = features.shape[0]
    
    # On déduit le nombre de landmarks (x, y, z pour chaque point)
    n_landmarks = features.shape[1] // 3
    
    # Reshape pour avoir (n_frames, n_landmarks, 3)
    reshaped_features = features.reshape(n_frames, n_landmarks, 3)
    
    print(f"Nombre de frames: {n_frames}")
    print(f"Nombre de landmarks par frame: {n_landmarks}")

    # Visualisation 2D (X, Y) de toutes les frames avec gradient de couleur
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle(f"Visualisation 2D des landmarks (X, Y) - Emotion: {label}", fontsize=16)
    
    # Utilisation d'une colormap pour le gradient (du bleu au rouge par exemple, ou viridis)
    cmap = plt.get_cmap('viridis')
    
    for i in range(n_frames):
        landmarks = reshaped_features[i]
        
        # Extraction des coordonnées X et Y
        xs = landmarks[:, 0]
        ys = landmarks[:, 1]
        
        # Couleur correspondant à l'index de la frame (0 à 1)
        color = cmap(i / max(n_frames - 1, 1))
        
        # Affichage des points (X, -Y) pour remettre à l'endroit
        # s=2 pour la taille des points, alpha=0.6 pour la transparence
        ax.scatter(xs, -ys, s=2, color=color, alpha=0.6)

    ax.set_xlabel('X')
    ax.set_ylabel('Y (inversé)')
    ax.set_aspect('equal') # Important pour ne pas déformer le visage
    
    # Ajout d'une colorbar pour indiquer l'évolution temporelle
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=n_frames-1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label('Numéro de Frame (Temps)')
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 1. Définition du dossier de données (pour éviter de le répéter)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # ATTENTION : Vérifiez si vos données sont dans "processed_data" ou "processed_data_retargeted_v2"
    processed_data_path = os.path.join(base_dir, "runs", "processed_data_retargeted_v2")

    # 2. Si un argument est donné (ex: python script.py mon_fichier.npz)
    if len(sys.argv) > 1:
        arg_path = sys.argv[1]
        
        # Cas A : L'utilisateur a donné un chemin complet ou relatif existant
        if os.path.exists(arg_path):
            visualize_landmarks(arg_path)
            
        # Cas B : L'utilisateur a juste donné le nom du fichier
        else:
            # On ajoute l'extension .npz si elle manque
            if not arg_path.endswith(".npz"):
                arg_path += ".npz"
                
            # On construit le chemin complet vers le dossier de données
            full_path = os.path.join(processed_data_path, arg_path)
            
            if os.path.exists(full_path):
                print(f"Fichier trouvé dans le dossier de données : {arg_path}")
                visualize_landmarks(full_path)
            else:
                print(f"ERREUR : Le fichier '{arg_path}' est introuvable.")
                print(f"  - Pas trouvé ici : {sys.argv[1]}")
                print(f"  - Pas trouvé ici : {full_path}")

    # 3. Mode interactif (aucun argument)
    else:
        print(f"Recherche de fichiers .npz dans: {processed_data_path}")
        
        npz_files = glob.glob(os.path.join(processed_data_path, "*.npz"))
        
        if npz_files:
            print(f"\n{len(npz_files)} fichiers trouvés.")
            
            # Affiche les 10 premiers fichiers pour choisir
            limit = min(len(npz_files), 20)
            for i in range(limit):
                print(f"[{i}] {os.path.basename(npz_files[i])}")
                
            if len(npz_files) > limit:
                print(f"... et {len(npz_files) - limit} autres fichiers.")

            try:
                user_input = input("\nEntrez le numéro du fichier à visualiser (défaut=0) : ")
                if user_input.strip() == "":
                    idx = 0
                else:
                    idx = int(user_input)
                    
                if 0 <= idx < len(npz_files):
                    test_file = npz_files[idx]
                    visualize_landmarks(test_file)
                else:
                    print(f"Index invalide. Doit être entre 0 et {len(npz_files)-1}")
            except ValueError:
                print("Entrée invalide. Veuillez entrer un nombre.")
        else:
            print("Aucun fichier .npz trouvé. Veuillez vérifier le chemin ou générer les données d'abord.")