import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from PIL import Image
from torchvision import datasets, transforms, models


def load_image(image_path):
    img = Image.open(image_path).convert('RGB')
    transform = T.Compose([
        T.ToTensor()
    ])
    img = transform(img)
    return img

def get_animal_bounding_boxes(model, image):
    model.eval()
    with torch.no_grad():
        predictions = model([image])
        
    # Filter predictions based on a score threshold and animal categories in COCO dataset
    animal_categories = list(range(16, 25)) + [30, 33, 34, 37, 39, 40, 46, 48, 59, 64, 67, 72, 73, 74, 75, 86, 87, 88, 90]
    score_threshold = 0.25
    boxes = predictions[0]['boxes'][predictions[0]['scores'] > score_threshold].tolist()
    labels = predictions[0]['labels'][predictions[0]['scores'] > score_threshold].tolist()
    
    animal_boxes = [box for box, label in zip(boxes, labels) if label in animal_categories]
    return animal_boxes



# Load the pre-trained Faster R-CNN model
#model = fasterrcnn_resnet50_fpn(pretrained=True)
#model = model.cuda() if torch.cuda.is_available() else model

from torchvision.models.detection import maskrcnn_resnet50_fpn

# Load the pre-trained Mask R-CNN model
model = maskrcnn_resnet50_fpn(pretrained=True)
model = model.cuda() if torch.cuda.is_available() else model


# Load the image
valid_dir = '/home/hadrien/data/Conser-vision/keras_structure/valid'
valid_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),  # Grayscale to RGB
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
valid_dataset = datasets.ImageFolder(valid_dir, transform=valid_transforms)

# Get animal bounding boxes
#animal_boxes = get_animal_bounding_boxes(model, image)


import random
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

import matplotlib.patches as patches

def display_images(original_image, animal_boxes, class_name):


    # Check if any animals were detected
    if len(animal_boxes) == 0:
        print(f"No animals detected in the image ({class_name})")
        return
    
        plt.figure(figsize=(8, 8))

    # Display the original image
    plt.imshow(np.transpose(original_image.cpu().numpy(), (1, 2, 0)))
    plt.title(f'Image with Bounding Boxes ({class_name})')
    plt.axis('off')

    # Create a rectangle patch for each bounding box and add it to the image
    ax = plt.gca()
    for box in animal_boxes:
        x1, y1, x2, y2 = map(int, box)
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1, edgecolor='r', facecolor='none')
        ax.add_patch(rect)

    plt.show()




num_examples_per_class = 10
examples_per_class = {class_name: [] for class_name in valid_dataset.classes}

# Randomly select 10 images per class
for image, label in valid_dataset:
    class_name = valid_dataset.classes[label]
    if len(examples_per_class[class_name]) < num_examples_per_class:
        examples_per_class[class_name].append(image)

        # Check if all classes have 10 examples
        if all(len(images) == num_examples_per_class for images in examples_per_class.values()):
            break

# Display the original and cropped images for each example
for class_name, images in examples_per_class.items():
    for image in images:
        animal_boxes = get_animal_bounding_boxes(model, image.cuda())
        display_images(image, animal_boxes, class_name)
