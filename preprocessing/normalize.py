import numpy as np

def normalize_ct(image):

    # Clip CT values
    image = np.clip(image, -1000, 2000)

    # Normalize to [0,1]
    image = (image + 1000) / 3000

    return image.astype(np.float32)