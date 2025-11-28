import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import glob
import os

# --- 1. CLASSE DATASET ---
class CremaDDataset(Dataset):
    def __init__(self, data_dir):
        """
        Args:
            data_dir (string): Chemin vers le dossier 'processed_data'
        """
        self.files = glob.glob(os.path.join(data_dir, "*.npz"))
        
        if len(self.files) == 0:
            raise RuntimeError(f"Aucun fichier trouvé dans {data_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        # Chargement du fichier
        file_path = self.files[idx]
        data = np.load(file_path)
        
        # Récupération features et label
        # Features shape: (20, 1434)
        features = data['features']
        label = data['label']
        
        # Conversion en Tenseurs PyTorch
        # Important : Les réseaux de neurones attendent du float32, pas du float64
        features_tensor = torch.from_numpy(features).float()
        label_tensor = torch.tensor(label).long() # Le label doit être un entier (Long)
        
        return features_tensor, label_tensor
    
    # --- 2. LE MODÈLE LSTM ---
class EmotionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(EmotionLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Couche LSTM
        # batch_first=True signifie que l'entrée est (Batch, Frames, Features)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        
        # Couche entièrement connectée (Fully Connected) pour la classification finale
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        # x shape: (batch_size, 20, 1434)
        
        # Initialisation des états cachés (h0, c0) automatiquement à 0 si non fournis
        # out shape: (batch_size, 20, hidden_size)
        # _ (hidden states) : on n'en a pas besoin ici
        out, _ = self.lstm(x)
        
        # On s'intéresse à l'état du visage à la DERNIÈRE frame (t=20)
        # pour décider de l'émotion de toute la séquence.
        last_time_step = out[:, -1, :] 
        
        # Classification
        prediction = self.fc(last_time_step)
        return prediction
    
    # --- 3. CONFIGURATION ---
DATA_PATH = "processed_data"
INPUT_SIZE = 1434  # 478 landmarks * 3
HIDDEN_SIZE = 128  # Taille "mémoire" du LSTM (à ajuster)
NUM_LAYERS = 2     # Nombre d'étages du LSTM
NUM_CLASSES = 6    # 6 émotions
BATCH_SIZE = 32    # Nombre de vidéos traitées en parallèle
LEARNING_RATE = 0.001
NUM_EPOCHS = 20    # Nombre de fois qu'on voit tout le dataset

# Vérification GPU (Cuda) ou MPS (Mac M1/M2) ou CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Entraînement sur : {device}")

# --- 4. PRÉPARATION DES DONNÉES ---
full_dataset = CremaDDataset(DATA_PATH)

# Split Train (80%) / Test (20%)
train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

print(f"Train size: {len(train_dataset)}, Test size: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 5. INITIALISATION ---
model = EmotionLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss() # Fonction de perte pour classification
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 6. BOUCLE D'ENTRAÎNEMENT ---
for epoch in range(NUM_EPOCHS):
    model.train() # Mode entraînement
    total_loss = 0
    correct = 0
    total = 0
    
    for features, labels in train_loader:
        features, labels = features.to(device), labels.to(device)
        
        # Forward pass
        outputs = model(features)
        loss = criterion(outputs, labels)
        
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Calcul précision rapide
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    accuracy = 100 * correct / total
    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {total_loss/len(train_loader):.4f}, Accuracy: {accuracy:.2f}%")

# --- 7. SAUVEGARDE DU MODÈLE ---
torch.save(model.state_dict(), "emotion_model.pth")
print("Modèle sauvegardé sous 'emotion_model.pth'")