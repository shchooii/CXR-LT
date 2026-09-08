import os
import numpy as np
from torch.utils.data import Dataset

from dataset.image_cache import _read_resized_image


class ChexpertDataset(Dataset):
    def __init__(self, cfg, df, transform=None):
        self.cfg = cfg
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        label = self.df.iloc[index][self.cfg['classes']].to_numpy().astype(np.float32)    
        path = os.path.join(self.cfg['data_dir'], 'chexpert/chexpertchestxrays-u20210408', self.df.iloc[index]["Path"])
        img = _read_resized_image(self.cfg, path)

        if self.transform:
            transformed = self.transform(image=img)
            img = transformed['image']   
            img = np.moveaxis(img, -1, 0)

        return img, label
