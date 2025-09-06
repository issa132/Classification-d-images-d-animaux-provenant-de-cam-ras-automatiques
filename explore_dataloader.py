import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import os
from PIL import Image
from torch.utils.data import Dataset
import torch.nn.functional as F


class SingleFolderDataset(Dataset):
    def __init__(self, folder_path, transform=None):
        self.folder_path = folder_path
        self.image_files = os.listdir(folder_path)
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = os.path.join(self.folder_path, self.image_files[idx])
        image = Image.open(image_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, self.image_files[idx]  # return the image and its filename

# Example usage

transform = transforms.Compose([
    transforms.Resize((400, 800)),  # You may need to change this to match your model's input size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_folder_path = '/home/hadrien/data/Conser-vision/test_features'
dataset = SingleFolderDataset(test_folder_path, transform=transform)

# DataLoader
test_loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False)


model.eval()  # Set the model to evaluation mode

for images, filenames in test_loader:
    images = images.cuda()  # Move images to GPU, if using one
    with torch.no_grad():
        outputs = model(images)
        probabilities = F.softmax(outputs, dim=1)

    # Process probabilities
    for filename, probs in zip(filenames, probabilities):
        print(f"{filename}: {probs.cpu().numpy()}")
