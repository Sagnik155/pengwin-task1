import random
import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing.loader import PengwinLoader
from preprocessing.preprocess import preprocess


class PengwinDataset(Dataset):

    def __init__(self,
             data_dir,
             patch_size=96,
             max_cases=None):

        self.loader = PengwinLoader(data_dir)

        self.patch_size = patch_size

        self.max_cases = max_cases

    def __len__(self):

        if self.max_cases is None:
            return len(self.loader)

        return min(self.max_cases, len(self.loader))

    def random_crop(self, image, label):

        D, H, W = image.shape
        p = self.patch_size

        # Find foreground voxels
        foreground = np.argwhere(label > 0)

        if len(foreground) > 0:

            z, y, x = foreground[random.randint(0, len(foreground) - 1)]

            z = int(max(0, min(z - p // 2, D - p)))
            y = int(max(0, min(y - p // 2, H - p)))
            x = int(max(0, min(x - p // 2, W - p)))

        else:

            z = random.randint(0, D - p)
            y = random.randint(0, H - p)
            x = random.randint(0, W - p)

        image_patch = image[z:z+p, y:y+p, x:x+p]
        label_patch = label[z:z+p, y:y+p, x:x+p]

        return image_patch, label_patch

    def __getitem__(self, idx):

        image, label, _ = self.loader.load_case(idx)

        image, label = preprocess(image, label)

        image, label = self.random_crop(image, label)

        image = torch.tensor(image, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)

        image = image.unsqueeze(0)

        return image, label