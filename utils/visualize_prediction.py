import os
import matplotlib.pyplot as plt
import numpy as np


def visualize_prediction(
    image,
    ground_truth,
    prediction,
    slice_id,
    save_path=None
):

    plt.figure(figsize=(18, 6))

    # -------------------------
    # Original CT
    # -------------------------
    plt.subplot(1, 3, 1)

    plt.imshow(image[slice_id], cmap="gray")

    plt.title("Original CT", fontsize=14)

    plt.axis("off")

    # -------------------------
    # Ground Truth Overlay
    # -------------------------
    plt.subplot(1, 3, 2)

    plt.imshow(image[slice_id], cmap="gray")

    plt.imshow(
        ground_truth[slice_id],
        cmap="jet",
        alpha=0.45
    )

    plt.title("Ground Truth Overlay", fontsize=14)

    plt.axis("off")

    # -------------------------
    # Prediction Overlay
    # -------------------------
    plt.subplot(1, 3, 3)

    plt.imshow(image[slice_id], cmap="gray")

    plt.imshow(
        prediction[slice_id],
        cmap="jet",
        alpha=0.45
    )

    plt.title("Prediction Overlay", fontsize=14)

    plt.axis("off")

    plt.suptitle(
        "PENGWIN 2026 - Automatic Pelvic Fracture Segmentation",
        fontsize=18,
        weight="bold"
    )

    plt.tight_layout()

    if save_path is not None:

        os.makedirs(
            os.path.dirname(save_path),
            exist_ok=True
        )

        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()