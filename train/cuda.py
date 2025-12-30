#Fonction de test pour vérifier la disponibilité de CUDA avec PyTorch

import torch

print("torch version:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("torch cuda version:", torch.version.cuda)
print("nb gpus:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("gpu name:", torch.cuda.get_device_name(0))
    x = torch.randn(1000, 1000, device="cuda")
    print("tensor device:", x.device)
else:
    print("CUDA pas dispo -> PyTorch utilisera CPU")
