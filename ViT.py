import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from torch.optim.lr_scheduler import StepLR, MultiStepLR
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import tqdm
import pandas as pd
import sys
import time

# Data paths
tmp_dir= sys.argv[1]

# Model parameters
input_size = (400,800)
num_classes = 8
batch_size = 16
num_epochs = 100
learning_rate = 1e-6
best_model_path = '/home/lauh/projects/def-gambsseb/lauh/Conser-vision/models/'
model_name= 'best_ViT_pre.pth'
train_dir = tmp_dir+'/keras_structure/train'
valid_dir = tmp_dir+'/keras_structure/valid'


# Image transformations
train_transforms = transforms.Compose([
    transforms.Resize(input_size),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.4),
    transforms.RandomGrayscale(p=0.5),
    #transforms.Grayscale(3),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.7, contrast=0.7, saturation=0.9, hue=0.3)], p=0.7),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Grayscale to RGB
    #transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

valid_transforms = transforms.Compose([
    transforms.Resize(input_size),
    #transforms.Grayscale(3),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Grayscale to RGB
    #transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])




# Data loaders
train_dataset = datasets.ImageFolder(root= train_dir, transform=train_transforms)
valid_dataset = datasets.ImageFolder(root= valid_dir, transform=valid_transforms)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

# Define the small visual transformer model
model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=num_classes, img_size=input_size)
model.load_state_dict(torch.load(best_model_path+"vit_tiny_patch16_224.pth"))

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
scheduler = MultiStepLR(optimizer, milestones=[5,30,60], gamma=0.1)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_gpus = torch.cuda.device_count()
print(f"Number of available GPUs: {num_gpus}")
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
model.to(device)



# Added variables for tracking best accuracy and losses
best_val_loss = 100
train_losses = []
val_losses = []
def train(model, train_loader, valid_loader, num_epochs, best_model_pth=best_model_path, optimizer= optimizer,criterion= criterion, scheduler=scheduler, train_losses=train_losses, valid_losses=val_losses, best_val_loss= best_val_loss, model_name=model_name):
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        # Evaluate the model
        model.eval()
        correct = 0
        total = 0
        val_loss = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in valid_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss /= len(valid_loader)
        val_losses.append(val_loss)
        val_accuracy = correct / total

        print(f"Epoch [{epoch+1}/{num_epochs}], Val Accuracy: {val_accuracy:.2%}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path+model_name)

    return train_losses, valid_losses, best_val_loss

t= time.time()
train_losses, val_losses, best_valid_loss=train(model,  train_loader, valid_loader, num_epochs=100)
print('1 epoch took', time.time()-t)


model.load_state_dict(torch.load(best_model_path+ model_name))
model.eval()
correct = 0
total = 0
predictions = []
ground_truth = []

with torch.no_grad():
    for inputs, labels in valid_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        ground_truth.extend(labels.cpu().numpy())
        predictions.extend(predicted.cpu().numpy())

accuracy = 100 * correct / total
print(f'Accuracy: {accuracy}%')


plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Losses")
plt.legend()
plt.savefig('/home/lauh/projects/def-gambsseb/lauh/Conser-vision/models/training_history_ViT_pre.png')
#plt.show()

#compute the confusion matrix
conf_matrix = confusion_matrix(ground_truth, predictions)

# Replace class_names with your actual class names
class_names = ['antelope_duiker', 'bird', 'blank', 'civet_genet', 'hog', 'leopard', 'monkey_prosimian', 'rodent']

# Create a DataFrame with the confusion matrix and class labels
conf_matrix_df = pd.DataFrame(conf_matrix, index=class_names, columns=class_names)

# Plot the heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix_df, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
#plt.show()
plt.savefig('/home/lauh/projects/def-gambsseb/lauh/Conser-vision/models/confusion_matrix_ViT_pre.png')

