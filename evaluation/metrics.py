import numpy as np


def dice_score(prediction, target):

    prediction = prediction > 0
    target = target > 0

    intersection = np.logical_and(prediction, target).sum()

    union = prediction.sum() + target.sum()

    if union == 0:
        return 1.0

    return (2.0 * intersection) / union


def iou_score(prediction, target):

    prediction = prediction > 0
    target = target > 0

    intersection = np.logical_and(prediction, target).sum()

    union = np.logical_or(prediction, target).sum()

    if union == 0:
        return 1.0

    return intersection / union


def pixel_accuracy(prediction, target):

    return (prediction == target).sum() / target.size