import os
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image


input_size=512
# Image transformations without the normalization step
visualize_transforms = transforms.Compose([
    transforms.Resize((400, 800)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.1),
    #transforms.RandomGrayscale(p=0.5),
    transforms.Grayscale(3),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.7, contrast=0.7, saturation=0.9, hue=0.3)], p=0.5),
    transforms.Lambda(lambda x: x.convert("RGB") if x.mode != "RGB" else x),  # Grayscale to RGB
])

# Load the image (replace with the actual path to your image)
image_path = "/home/hadrien/data/Conser-vision/keras_structure/train/leopard/ZJ000004.jpg"
image = Image.open(image_path)

# Apply transformations and visualize the results
num_transforms = 10
rows = 5
cols = 2
plt.figure(figsize=(6, 15))

for i in range(num_transforms):
    transformed_image = visualize_transforms(image)
    plt.subplot(rows, cols, i + 1)
    plt.imshow(transformed_image)
    plt.axis("off")

plt.show()


