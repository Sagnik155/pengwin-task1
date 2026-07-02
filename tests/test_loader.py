from preprocessing.loader import PengwinLoader

dataset = PengwinLoader("data/raw")

print("Total Cases :", len(dataset))

image, label, metadata = dataset.load_case(0)

print("\nImage Shape")
print(image.shape)

print("\nLabel Shape")
print(label.shape)

print("\nMetadata")

for key, value in metadata.items():
    print(key, value)

print("\nUnique Labels")

print(sorted(set(label.flatten())))

from utils.visualize import show_slice

show_slice(image, label)

image, label, metadata = dataset.load_case(0)

from preprocessing.preprocess import preprocess

image, label, metadata = dataset.load_case(0)

image, label = preprocess(image, label)

print("Image Range:")
print(image.min(), image.max())

print("Image Shape:")
print(image.shape)