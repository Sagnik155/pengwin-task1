import numpy as np

def crop_body(image, label=None):

    mask = image > -500

    coords = np.where(mask)

    zmin, ymin, xmin = np.min(coords, axis=1)
    zmax, ymax, xmax = np.max(coords, axis=1)

    image = image[zmin:zmax,
                  ymin:ymax,
                  xmin:xmax]

    if label is not None:

        label = label[zmin:zmax,
                      ymin:ymax,
                      xmin:xmax]

        return image, label

    return image