from .normalize import normalize_ct
from .crop import crop_body
from .label_mapping import map_labels


def preprocess(image, label):

    image, label = crop_body(image, label)

    image = normalize_ct(image)

    label = map_labels(label)

    return image, label