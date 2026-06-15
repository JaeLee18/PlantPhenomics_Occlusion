"""LightningDataModule wrapping :class:`PairedImageDataset`."""

import pytorch_lightning as pl
from torch.utils.data import DataLoader

from aoccplant.data.dataset import PairedImageDataset


class PlantDataModule(pl.LightningDataModule):
    def __init__(self, batch_size=32, image_size=256, num_workers=4, data_root=None):
        super().__init__()
        self.batch_size = batch_size
        self.image_size = image_size
        self.num_workers = num_workers
        self.data_root = data_root

    def setup(self, stage=None):
        self.train_dataset = PairedImageDataset(
            image_size=(self.image_size, self.image_size),
            stage="train", augment=True, data_root=self.data_root,
        )
        self.val_dataset = PairedImageDataset(
            image_size=(self.image_size, self.image_size),
            stage="val", augment=False, data_root=self.data_root,
        )
        print(f"train_dataset: {len(self.train_dataset)}")
        print(f"val_dataset: {len(self.val_dataset)}")

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, pin_memory=True,
        )
