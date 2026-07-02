import numpy as np


def map_labels(label):

    mapped = np.zeros_like(label)

    # Sacrum
    mapped[(label >= 1) & (label <= 50)] = 1

    # Left Hip
    mapped[(label >= 51) & (label <= 100)] = 2

    # Right Hip + Femur
    mapped[label >= 101] = 3

    return mapped