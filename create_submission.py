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
import timm


best_model_path = '/home/lauh/projects/def-gambsseb/lauh/Conser-vision/models/'
model_name= 'best_resnet101_pre_vfquick.pth'
input_size = (400,800)
#input_size = (256,256)
num_classes=8
batch_size=64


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

valid_transforms = transforms.Compose([
    transforms.Resize(input_size),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Grayscale to RGB
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


test_folder_path = '/scratch/lauh/Conser-vision_test_features'
dataset = SingleFolderDataset(test_folder_path, transform=valid_transforms)

# DataLoader
test_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)

#load model

model = models.resnet101(pretrained=False, num_classes=8)
#model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=num_classes, img_size=input_size)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_gpus = torch.cuda.device_count()
print(f"Number of available GPUs: {num_gpus}")
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)


model.load_state_dict(torch.load(best_model_path+ model_name))
model.to(device)


col_names = ['id','antelope_duiker', 'bird', 'blank', 'civet_genet', 'hog', 'leopard', 'monkey_prosimian', 'rodent']


def predict_proba_data_loader(model, data_loader, col_names= col_names):
    model.eval()  # Set the model to evaluation mode

    results = []

    for images, filenames in data_loader:
        images = images.cuda()  # Move images to GPU, if using one
        with torch.no_grad():
            outputs = model(images)
            probabilities = F.softmax(outputs, dim=1)

        # Process probabilities
        for filename, probs in zip(filenames, probabilities):
            results.append([filename] + list(probs.cpu().numpy()))

    df = pd.DataFrame(results, columns=col_names)
    return df

df= predict_proba_data_loader(model, test_loader)

def format_ids(row):
    row['id']= row['id'].split('.')[0]
    return row

df= df.apply(format_ids, axis=1)
df= df.sort_values('id')
df.to_csv('submission_resnet101_pre_quick.csv', index=False)