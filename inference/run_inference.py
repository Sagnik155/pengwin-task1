import torch
import numpy as np

from models.unet3d import PengwinUNet
from preprocessing.loader import PengwinLoader
from preprocessing.preprocess import preprocess

from inference.predictor import Predictor
from utils.visualize_prediction import visualize_prediction

import time

from evaluation.metrics import (
    dice_score,
    iou_score,
    pixel_accuracy,
)

# ---------------------------------
# Device
# ---------------------------------
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Loading model...")

model = PengwinUNet()

model.load_state_dict(
    torch.load(
        "outputs/checkpoints/model_epoch_2.pth",
        map_location=device
    )
)

model.to(device)

predictor = Predictor(model)

print("✓ Model Loaded")


print("\nLoading CT...")

loader = PengwinLoader("data/raw")

image, label, _ = loader.load_case(0)

image, label = preprocess(image, label)

print("✓ CT Loaded")


PATCH = 96

D, H, W = image.shape

z = D // 2 - PATCH // 2
y = H // 2 - PATCH // 2
x = W // 2 - PATCH // 2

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

start_time = time.time()
image_tensor = torch.tensor(
    image_patch,
    dtype=torch.float32
).unsqueeze(0).unsqueeze(0).to(device)

print("\nRunning Prediction...")

prediction = predictor.predict(image_tensor)

prediction = torch.argmax(
    prediction,
    dim=1
)

prediction = prediction.squeeze().cpu().numpy()
end_time = time.time()

print(f"Inference Time : {end_time - start_time:.3f} seconds")

print("✓ Prediction Complete")

dice = dice_score(prediction, label_patch)
iou = iou_score(prediction, label_patch)
accuracy = pixel_accuracy(prediction, label_patch)

print("\nEvaluation Metrics")
print("-" * 30)
print(f"Dice Score     : {dice:.4f}")
print(f"IoU Score      : {iou:.4f}")
print(f"Pixel Accuracy : {accuracy:.4f}")


slice_sums = label_patch.sum(axis=(1,2))
slice_id = int(np.argmax(slice_sums))

visualize_prediction(
    image_patch,
    label_patch,
    prediction,
    slice_id,
    save_path="outputs/predictions/case001_prediction.png"
)

print("\n✓ Visualization Saved")