import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
import torchvision # Ajouté pour make_grid
from torch.utils.data import DataLoader, WeightedRandomSampler
import os
import time
import copy
import numpy as np
import matplotlib.pyplot as plt # Ajouté pour la visualisation
from torch.utils.tensorboard import SummaryWriter 

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = r"C:\Users\33783\Documents\EISE\S7\IA\PROJET\Emotion_recognition\data\motion_encoding_retargeted_dataset"

# PARAMÈTRES
BATCH_SIZE = 16   
NUM_EPOCHS = 40   
LEARNING_RATE = 0.001
WARMUP_EPOCHS = 10 

def imshow_tensor(inp, title=None):
    """Fonction utilitaire pour afficher un tenseur PyTorch sous forme d'image"""
    inp = inp.numpy().transpose((1, 2, 0)) # Convertir (C, H, W) -> (H, W, C)
    # Dénormalisation (inverse de ce qui est fait dans data_transforms)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1) # S'assurer que les pixels sont entre 0 et 1
    plt.imshow(inp)
    if title is not None:
        plt.title(title)
    plt.pause(0.001)  

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"--- DÉMARRAGE DE L'ENTRAÎNEMENT SUR {device} ---")
    
    writer = SummaryWriter('../runs/ck_plus_final_experiment')

    if not os.path.exists(DATA_DIR):
        print(f"ERREUR CRITIQUE : Dossier introuvable : {DATA_DIR}")
        return

    # --- 2. PRÉPARATION DES DONNÉES (DATA AUGMENTATION) ---
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(), 
            transforms.RandomRotation(10), 
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x]) for x in ['train', 'test']}
    
    # --- 3. ÉQUILIBRAGE DU DATASET (SAMPLER) ---
    print("\nCalcul des poids pour équilibrer les classes...")
    train_dataset = image_datasets['train']
    
    class_counts = [0] * len(train_dataset.classes)
    for _, label in train_dataset.samples:
        class_counts[label] += 1
    
    print(f"Distribution originale : {dict(zip(train_dataset.classes, class_counts))}")

    class_weights = 1. / torch.tensor(class_counts, dtype=torch.float)
    
    sample_weights = [0] * len(train_dataset)
    for idx, (_, label) in enumerate(train_dataset.samples):
        sample_weights[idx] = class_weights[label]
        
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_dataset),
        replacement=True
    )
    
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=BATCH_SIZE, sampler=sampler, shuffle=False, num_workers=2),
        'test': DataLoader(image_datasets['test'], batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    }
    
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'test']}
    class_names = image_datasets['train'].classes
    NUM_CLASSES = len(class_names)
    
    print(f"Classes détectées ({NUM_CLASSES}) : {class_names}")

    # =========================================================================
    # --- AJOUT : VISUALISATION DEBUG DE CE QUE L'IA REÇOIT ---
    # =========================================================================
    print("\n[DEBUG] Génération d'un aperçu du batch d'entraînement...")
    # On récupère un seul batch
    inputs_debug, classes_debug = next(iter(dataloaders['train']))
    
    # On crée une grille d'images
    out = torchvision.utils.make_grid(inputs_debug)
    
    plt.figure(figsize=(12, 12))
    imshow_tensor(out, title=[class_names[x] for x in classes_debug])
    
    # Sauvegarde de l'image pour vérification sans bloquer le script
    save_debug_path = 'debug_training_preview.png'
    plt.savefig(save_debug_path)
    print(f"[DEBUG] Image de prévisualisation sauvegardée sous : {save_debug_path}")
    print("[DEBUG] Vérifiez cette image pour voir la Data Augmentation.")
    plt.close() # Ferme la figure pour libérer la mémoire
    # =========================================================================
    
    # --- 4. CONFIGURATION DU MODÈLE (RESNET18) ---
    print("\nChargement de ResNet18 pré-entraîné...")
    model = models.resnet18(weights='IMAGENET1K_V1')
    
    for param in model.parameters():
        param.requires_grad = False

    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5), 
        nn.Linear(num_ftrs, NUM_CLASSES)
    )
    
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.SGD(model.fc.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=1e-4)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)

    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_loss = float('inf') 
    
    early_stopping_patience = 10
    no_improve_epochs = 0
    is_frozen = True

    print("\n--- DÉBUT DE LA BOUCLE D'APPRENTISSAGE ---")

    for epoch in range(NUM_EPOCHS):
        
        if epoch == WARMUP_EPOCHS and is_frozen:
            print("\n" + "="*50)
            print(f" EPOCH {epoch} : FIN DU WARMUP -> DÉBLOCAGE DU RÉSEAU (FINE-TUNING)")
            print("="*50 + "\n")
            
            for param in model.parameters():
                param.requires_grad = True
            
            optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE / 10, momentum=0.9, weight_decay=1e-4)
            is_frozen = False

        print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}')
        print('-' * 10)

        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            writer.add_scalar(f'{phase} Loss', epoch_loss, epoch)
            writer.add_scalar(f'{phase} Accuracy', epoch_acc, epoch)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'test':
                scheduler.step(epoch_loss)

                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    torch.save(model.state_dict(), 'ck_plus_best_acc.pth')
                    print(" -> Nouveau record Accuracy !")
                
                if not is_frozen:
                    if epoch_loss < best_loss:
                        best_loss = epoch_loss
                        no_improve_epochs = 0
                    else:
                        no_improve_epochs += 1
                        print(f" -> Pas d'amélioration Loss depuis {no_improve_epochs} époques.")

        if not is_frozen and no_improve_epochs >= early_stopping_patience:
            print(f"\nARRÊT ANTICIPÉ : Le modèle ne progresse plus depuis {early_stopping_patience} époques.")
            break

    time_elapsed = time.time() - since
    print(f'\nEntraînement terminé en {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Meilleure Accuracy Test: {best_acc:.4f}')

    writer.close()
    
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), 'ck_plus_model_final.pth')
    print("Modèle final sauvegardé sous 'ck_plus_model_final.pth'")

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()