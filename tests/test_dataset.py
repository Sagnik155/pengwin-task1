from datasets.pengwin_dataset import PengwinDataset

dataset = PengwinDataset(
    "data/raw",
    patch_size=96
)

print("Dataset Size")

print(len(dataset))

image, label = dataset[0]

print()

print(image.shape)

print(label.shape)

print()

print(image.dtype)

print(label.dtype)

print()

print(label.unique())