import os
from pathlib import Path

import torch
from torch.utils.data import Dataset

import numpy as np
from PIL import Image

from inr.utils import construct_mesh, mm_norm

class SingleImageDataset(Dataset):
    def __init__(self,
                 img_path: str | Path
    ) -> None:
        self.img = mm_norm(torch.from_numpy(np.array(Image.open(img_path))))
        self.H = self.img.shape[0]
        self.W = self.img.shape[1]
        self.mesh = construct_mesh(self.H, self.W, torch.device("cpu")).reshape(-1,2)
        self.img = self.img.reshape(-1,3)

    def __getitem__(self, idx):
        return self.mesh[idx], self.img[idx]


    def get_full(self):
        return self.mesh, self.img


    def __len__(self):
        return self.img.shape[0]
