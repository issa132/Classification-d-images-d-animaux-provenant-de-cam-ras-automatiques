import os
from PIL import Image

def find_image_sizes(root_folder):
    min_width, min_height = float('inf'), float('inf')
    max_width, max_height = 0, 0
    total_width, total_height, image_count = 0, 0, 0
    smallest_image_path = None

    for subdir, dirs, files in os.walk(root_folder):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.gif')):
                file_path = os.path.join(subdir, file)
                try:
                    with Image.open(file_path) as img:
                        width, height = img.size

                        if width * height < min_width * min_height:
                            min_width, min_height = width, height
                            smallest_image_path = file_path

                        max_width, max_height = max(max_width, width), max(max_height, height)
                        total_width += width
                        total_height += height
                        image_count += 1
                except Exception as e:
                    print(f"Error reading file: {file_path}, error: {e}")

    avg_width, avg_height = total_width / image_count, total_height / image_count
    return (min_width, min_height), (max_width, max_height), (avg_width, avg_height), smallest_image_path

root_folder = '/home/hadrien/data/Conser-vision/test_features'
min_size, max_size, avg_size, smallest_image_path = find_image_sizes(root_folder)
print(f"Minimum image size: {min_size}")
print(f"Maximum image size: {max_size}")
print(f"Average image size: {avg_size}")
print(f"Path to the smallest image: {smallest_image_path}")


