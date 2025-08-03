# src/dataset.py
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
import json

COLOR_MAP = {
    "red": [1.0, 0.0, 0.0],
    "green": [0.0, 1.0, 0.0],
    "blue": [0.0, 0.0, 1.0],
    "yellow": [1.0, 1.0, 0.0],
    "cyan": [0.0, 1.0, 1.0],
    "magenta": [1.0, 0.0, 1.0],
    "orange": [1.0, 0.647, 0.0],
    "purple": [0.5, 0.0, 0.5],
}


class PolygonDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.data_map = json.load(open(os.path.join(root_dir, "data.json")))
        self.input_dir = os.path.join(root_dir, "inputs")
        self.output_dir = os.path.join(root_dir, "outputs")

    def __len__(self):
        return len(self.data_map)

    def __getitem__(self, idx):
        item = self.data_map[idx]

        input_img_name = item["input_polygon"]
        output_img_name = item["output_image"]
        color_name = item["colour"]

        # Load images
        input_img = Image.open(os.path.join(self.input_dir, input_img_name)).convert(
            "L")  # Input is grayscale
        output_img = Image.open(os.path.join(
            self.output_dir, output_img_name)).convert("RGB")  # Output is RGB

        if self.transform:
            input_img = self.transform(input_img)
            output_img = self.transform(output_img)

        # Get color condition vector
        color_vector = torch.tensor(COLOR_MAP[color_name], dtype=torch.float32)

        return input_img, color_vector, output_img


# Example transform
IMG_SIZE = 128
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),  # Scales images to [0.0, 1.0]
])
