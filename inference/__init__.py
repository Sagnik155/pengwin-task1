import torch
import matplotlib.pyplot as plt
import numpy as np

from models.unet3d import PengwinUNet
from preprocessing.loader import PengwinLoader
from preprocessing.preprocess import preprocess


# -----------------------------
# Device
# -----------------------------
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


# -----------------------------
# Load Model
# -----------------------------
model = PengwinUNet()

model.load_state_dict(
    torch.load(
        "outputs/checkpoints/model_epoch_2.pth",
        map_location=device
    )
)

model.to(device)

model.eval()


# -----------------------------
# Load One Case
# -----------------------------
loader = PengwinLoader("data/raw")

image, label, metadata = loader.load_case(0)

image, label = preprocess(image, label)


# -----------------------------
# Take Center Patch
# -----------------------------
PATCH = 96

D, H, W = image.shape

z = D//2 - PATCH//2
y = H//2 - PATCH//2
x = W//2 - PATCH//2

image_patch = image[
    z:z+PATCH,
    y:y+PATCH,
    x:x+PATCH
]

label_patch = label[
    z:z+PATCH,
    y:y+PATCH,
    x:x+PATCH
]


# -----------------------------
# Tensor
# -----------------------------
image_tensor = torch.tensor(
    image_patch,
    dtype=torch.float32
).unsqueeze(0).unsqueeze(0)

image_tensor = image_tensor.to(device)


# -----------------------------
# Prediction
# -----------------------------
with torch.no_grad():

    prediction = model(image_tensor)

prediction = torch.argmax(
    prediction,
    dim=1
)

prediction = prediction.squeeze().cpu().numpy()


# -----------------------------
# Visualization
# -----------------------------
slice_id = PATCH//2

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(
    image_patch[slice_id],
    cmap="gray"
)
plt.title("CT")


plt.subplot(1,3,2)
plt.imshow(
    label_patch[slice_id],
    cmap="jet"
)
plt.title("Ground Truth")


plt.subplot(1,3,3)
plt.imshow(
    prediction[slice_id],
    cmap="jet"
)
plt.title("Prediction")


plt.tight_layout()
plt.show()