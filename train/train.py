import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os
import time
import copy
import numpy as np
from torch.utils.tensorboard import SummaryWriter 

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data", "motion_encoding_dataset") # Vérifie que c'est le bon dossier (v5 live audit ?)
BATCH_SIZE = 32
NUM_EPOCHS = 35 # 5 époques de Warmup + 30 de Fine-Tuning
LEARNING_RATE = 0.001
NUM_CLASSES = 6 

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Entraînement sur : {device}")
    
    writer = SummaryWriter('../runs/emotion_retargeted_finetune')

    if not os.path.exists(DATA_DIR):
        print(f"ERREUR : Dossier introuvable : {DATA_DIR}")
        return

    # --- 1. DATA AUGMENTATION ---
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x]) for x in ['train', 'val']}
    dataloaders = {x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=True, num_workers=2) for x in ['train', 'val']}
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    
    # --- 2. CONFIGURATION DU MODÈLE ET FREEZING (PHASE A) ---
    model = models.resnet18(weights='IMAGENET1K_V1')
    
    # ON GÈLE TOUT LE RÉSEAU (Backbone)
    for param in model.parameters():
        param.requires_grad = False

    # On remplace la tête (elle est dégelée par défaut)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, NUM_CLASSES)
    )
    
    model = model.to(device)

    # Si tu as un déséquilibre de classes, ajoute le paramètre 'weight' ici
    criterion = nn.CrossEntropyLoss()
    
    # Optimiseur pour la phase de Warmup (Seulement la couche fc est optimisée car le reste a requires_grad=False)
    optimizer = optim.SGD(model.fc.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=1e-4)
    
    # Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3, verbose=True)

    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_loss = float('inf') # Pour l'Early Stopping
    
    # Variables pour l'Early Stopping
    early_stopping_patience = 7
    no_improve_epochs = 0
    
    # Variable pour gérer la transition Warmup -> Fine-Tuning
    is_frozen = True
    WARMUP_EPOCHS = 5

    print("Début de l'apprentissage...")

    for epoch in range(NUM_EPOCHS):
        
        # --- LOGIQUE DE DÉBLOCAGE (UNFREEZING) ---
        if epoch == WARMUP_EPOCHS and is_frozen:
            print("\n" + "="*40)
            print(" FIN DU WARMUP -> DÉBLOCAGE DU RÉSEAU (FINE-TUNING)")
            print("="*40 + "\n")
            
            # 1. On débloque tout
            for param in model.parameters():
                param.requires_grad = True
            
            # 2. On recrée l'optimiseur pour inclure TOUS les paramètres
            # IMPORTANT : On baisse le Learning Rate (divisé par 10) pour ne pas casser le backbone
            optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE / 10, momentum=0.9, weight_decay=1e-4)
            is_frozen = False

        print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}')
        print('-' * 10)

        for phase in ['train', 'val']:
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

            # --- GESTION DU SCHEDULER & BEST MODEL ---
            if phase == 'val':
                # On utilise le scheduler ReduceLROnPlateau
                scheduler.step(epoch_loss)

                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    torch.save(model.state_dict(), 'emotion_model_best_acc.pth')
                
                # --- EARLY STOPPING (Basé sur la Loss) ---
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    no_improve_epochs = 0
                    torch.save(model.state_dict(), 'emotion_model_best_loss.pth') # On sauvegarde aussi la meilleure Loss
                else:
                    no_improve_epochs += 1
                    print(f" -> Pas d'amélioration Loss depuis {no_improve_epochs} époques.")

        # Vérification Early Stopping (seulement après le Warmup)
        if not is_frozen and no_improve_epochs >= early_stopping_patience:
            print(f"\nARRÊT ANTICIPÉ (Early Stopping) : Pas d'amélioration depuis {early_stopping_patience} époques.")
            break

    time_elapsed = time.time() - since
    print(f'Entraînement terminé en {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Meilleure Accuracy Validation: {best_acc:.4f}')

    writer.close()
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), 'emotion_model_final.pth')

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()