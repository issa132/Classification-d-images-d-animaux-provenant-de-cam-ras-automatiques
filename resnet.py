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
from torch.optim.lr_scheduler import StepLR, MultiStepLR
import time
import sys


# Data paths
tmp_dir= sys.argv[1]

#train_dir = '/home/hadrien/data/Conser-vision/keras_structure/train'
train_dir = tmp_dir+'/keras_structure/train'
#valid_dir = '/home/hadrien/data/Conser-vision/keras_structure/valid'
valid_dir = tmp_dir+'/keras_structure/valid'
model_save_path = '/home/lauh/projects/def-gambsseb/lauh/Conser-vision/models'
model_name= 'best_resnet50_pretrain'


# Image transformation with data augmentation
train_transforms_128 = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.9, contrast=0.9, saturation=0.9, hue=0.4)], p=0.7),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Grayscale to RGB
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

valid_transforms_128 = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Grayscale to RGB
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_transforms_256 = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.9, contrast=0.9, saturation=0.9, hue=0.3)], p=0.9),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Grayscale to RGB
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

valid_transforms_256 = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Grayscale to RGB
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create datasets and dataloaders
train_data_128 = datasets.ImageFolder(train_dir, transform=train_transforms_128)
valid_data_128 = datasets.ImageFolder(valid_dir, transform=valid_transforms_128)

train_loader_128 = DataLoader(train_data_128, batch_size=64, shuffle=True, num_workers=4)
valid_loader_128 = DataLoader(valid_data_128, batch_size=128, shuffle=False, num_workers=4)

train_data_256 = datasets.ImageFolder(train_dir, transform=train_transforms_256)
valid_data_256 = datasets.ImageFolder(valid_dir, transform=valid_transforms_256)

train_loader_256 = DataLoader(train_data_256, batch_size=64, shuffle=True, num_workers=4)
valid_loader_256 = DataLoader(valid_data_256, batch_size=64, shuffle=False, num_workers=4)

# Initialize ResNet50 model
#model = models.resnet50(pretrained=True, num_classes=8)
model = models.resnet50(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 8)


# Set device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model.to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.0001, momentum=0.9)
scheduler = MultiStepLR(optimizer, milestones=[30,80], gamma=0.1)

# Training and validation loop
best_valid_loss = 100.
train_losses = []
valid_losses = []
def train(model, train_loader, valid_loader, num_epochs, best_model_pth=model_save_path, optimizer= optimizer,criterion= criterion, scheduler=scheduler, train_losses=train_losses, valid_losses=valid_losses, best_valid_loss= best_valid_loss, model_name=model_name):
    for epoch in range(num_epochs):
        # Training
        model.train()
        running_train_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item()
        train_loss = running_train_loss / len(train_loader)
        train_losses.append(train_loss)

        # Validation
        model.eval()
        running_valid_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in valid_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                running_valid_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        valid_loss = running_valid_loss / len(valid_loader)
        valid_losses.append(valid_loss)
        val_accuracy = correct / total

        print(f'Epoch {epoch + 1}, Train Loss: {train_loss}, Valid Loss: {valid_loss}, Valid Accuracy: {val_accuracy}')
        scheduler.step()

        # Save the best model
        if valid_loss < best_valid_loss:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), os.path.join(model_save_path, '{}.pth'.format(model_name)))
    return train_losses, valid_losses, best_valid_loss



num_epochs = 100
t=time.time()
train_losses, valid_losses, best_valid_loss=train(model,  train_loader_128, valid_loader_128, num_epochs=100)
print('training took on 128x128 imgs', time.time()-t)
t=time.time()
scheduler = MultiStepLR(optimizer, milestones=[30,80], gamma=0.1)
model.load_state_dict(torch.load(os.path.join(model_save_path, '{}.pth'.format(model_name))))
train_losses, valid_losses, best_valid_loss=train(model,  train_loader_256, valid_loader_256, num_epochs=100)
print('training took on 256x256 imgs', time.time()-t)



# Plot training and validation loss
plt.plot(train_losses, label='Training Loss')
plt.plot(valid_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.savefig('/home/lauh/projects/def-gambsseb/lauh/Conser-vision/models/training_history_pre.png')


# Load the best model and evaluate on the validation set
model.load_state_dict(torch.load(os.path.join(model_save_path, 'best_resnet50.pth')))
model.eval()
correct = 0
total = 0
predictions = []
ground_truth = []

with torch.no_grad():
    for inputs, labels in valid_loader_256:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        ground_truth.extend(labels.cpu().numpy())
        predictions.extend(predicted.cpu().numpy())

accuracy = 100 * correct / total
print(f'Accuracy: {accuracy}%')

# Confusion matrix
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
plt.savefig('/home/lauh/projects/def-gambsseb/lauh/Conser-vision/models/confusion_matrix_pre.png')