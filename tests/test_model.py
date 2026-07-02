import torch

from datasets.pengwin_dataset import PengwinDataset

from models.unet3d import PengwinUNet


dataset = PengwinDataset(
    "data/raw"
)

image, label = dataset[0]

image = image.unsqueeze(0)

model = PengwinUNet()

output = model(image)

print()

print("Input Shape")

print(image.shape)

print()

print("Output Shape")

print(output.shape)