import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
import time
import copy
import numpy as np
from torch.utils.tensorboard import SummaryWriter 

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data", "motion_encoding_dataset")
BATCH_SIZE = 32
NUM_EPOCHS = 30 # J'ai augmenté un peu car avec le Dropout, l'apprentissage est plus lent
LEARNING_RATE = 0.001
NUM_CLASSES = 6 

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Entraînement sur : {device}")
    
    # On change le nom du run pour ne pas mélanger les courbes dans TensorBoard
    writer = SummaryWriter('runs/emotion_experiment_2_dropout')

    if not os.path.exists(DATA_DIR):
        print(f"ERREUR : Dossier introuvable : {DATA_DIR}")
        return

    # --- 1. DATA AUGMENTATION RENFORCÉE (Anti-Overfitting) ---
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            
            # Rotation un peu plus forte (15°)
            transforms.RandomRotation(15),
            
            # Zoom et Décalage (Translation)
            # translate=(0.1, 0.1) : déplace l'image horizontalement/verticalement de 10%
            # scale=(0.9, 1.1) : zoom avant ou arrière de 10%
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
    
    model = models.resnet18(weights='IMAGENET1K_V1')
    num_ftrs = model.fc.in_features
    
    # --- 2. AJOUT DU DROPOUT (Anti-Overfitting) ---
    # On désactive 50% des neurones de la dernière couche aléatoirement
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, NUM_CLASSES)
    )
    
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    
    # --- 3. AJOUT DU WEIGHT DECAY (Anti-Overfitting) ---
    # weight_decay=1e-4 empêche les poids de devenir trop grands
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=1e-4)
    
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1) # Step size augmenté à 10

    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    global_step = 0

    print("Début de l'apprentissage (Mode Robuste)...")

    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            total_batches = len(dataloaders[phase])
            
            for i, (inputs, labels) in enumerate(dataloaders[phase]):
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
                        
                        if i % 10 == 0:
                            writer.add_scalar('Training Loss (Batch)', loss.item(), global_step)
                            print(f"\rBatch {i}/{total_batches} - Loss: {loss.item():.4f}", end="")
                        
                        global_step += 1

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            writer.add_scalar(f'{phase} Loss', epoch_loss, epoch)
            writer.add_scalar(f'{phase} Accuracy', epoch_acc, epoch)

            print(f'\n{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), 'emotion_model_best.pth')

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