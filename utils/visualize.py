import matplotlib.pyplot as plt


def show_slice(image, label=None, slice_idx=None):
    """
    Display a CT slice with optional segmentation overlay.
    """

    if slice_idx is None:
        slice_idx = image.shape[0] // 2

    plt.figure(figsize=(12, 6))

    # Original CT
    plt.subplot(1, 2, 1)
    plt.imshow(image[slice_idx], cmap="gray")
    plt.title(f"CT Slice {slice_idx}")
    plt.axis("off")

    # CT + Label Overlay
    plt.subplot(1, 2, 2)
    plt.imshow(image[slice_idx], cmap="gray")

    if label is not None:
        plt.imshow(label[slice_idx], alpha=0.4, cmap="jet")

    plt.title("Ground Truth Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()