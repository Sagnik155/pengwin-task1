import os
import torch
from torch.utils.data import DataLoader
from monai.losses import DiceCELoss
from torch.optim import AdamW
from tqdm import tqdm

from datasets.pengwin_dataset import PengwinDataset
from models.unet3d import PengwinUNet


# -----------------------------
# Device
# -----------------------------
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"\nUsing Device : {device}\n")


# -----------------------------
# Dataset
# -----------------------------
dataset = PengwinDataset(
    data_dir="data/raw",
    patch_size=96,
    max_cases=10
)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=True,
    num_workers=0
)


# -----------------------------
# Model
# -----------------------------
model = PengwinUNet().to(device)


# -----------------------------
# Loss
# -----------------------------
criterion = DiceCELoss(
    to_onehot_y=True,
    softmax=True
)


# -----------------------------
# Optimizer
# -----------------------------
optimizer = AdamW(
    model.parameters(),
    lr=1e-4
)


# -----------------------------
# Checkpoint Folder
# -----------------------------
os.makedirs(
    "outputs/checkpoints",
    exist_ok=True
)


# -----------------------------
# Training
# -----------------------------
epochs = 2

for epoch in range(epochs):

    model.train()

    running_loss = 0

    progress = tqdm(loader)

    for image, label in progress:

        image = image.to(device)

        label = label.to(device)

        optimizer.zero_grad()

        prediction = model(image)

        loss = criterion(
            prediction,
            label.unsqueeze(1)
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        progress.set_description(
            f"Epoch {epoch+1}"
        )

        progress.set_postfix(
            loss=loss.item()
        )

    epoch_loss = running_loss / len(loader)

    print(f"\nEpoch {epoch+1} Average Loss : {epoch_loss:.4f}")

    torch.save(
        model.state_dict(),
        f"outputs/checkpoints/model_epoch_{epoch+1}.pth"
    )

print("\nTraining Finished Successfully.")