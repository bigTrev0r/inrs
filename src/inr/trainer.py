import os
import logging
import json
import math

from collections import defaultdict
from functools import partial
from pathlib import Path
from dataclasses import dataclass, fields, Field
from datetime import datetime
from enum import Enum

import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel

import kornia.augmentation as K

import numpy as np
from hydra.utils import instantiate
from omegaconf import ListConfig, DictConfig
from tqdm import tqdm
from einops import rearrange,reduce
from skimage.metrics import peak_signal_noise_ratio
from PIL import Image

from inr.utils import construct_mesh,count_params
from inr.data import SingleImageDataset

class TrainingMode(Enum):
    """
    Modes of operation for trainer.run method
    TEST: 
        generate trained image at config resolution
    TRAIN: 
        training mode, standard full run configuration. 
    """
    TEST = 0
    TRAIN = 1
    
    @staticmethod
    def get_mode(value):
        return TrainingMode[value]

@dataclass
class TrainingConf:
    """
    Training config class;
    Manages all non-statefull information about current trainer run
    """
    train_ann_path: str | Path
    train_img_path: str | Path
    val_ann_path: str | Path
    val_img_path: str | Path
    output_dir: str | Path
    resolution: int = 512
    rng_seed: int = 37
    epochs: int = 30

    def __post_init__(self):
        for field in fields(self):
            if isinstance(getattr(self, field.name), str):
                setattr(self, field.name, Path(getattr(self, field.name)))

        torch.manual_seed(self.rng_seed)
        torch.cuda.manual_seed_all(self.rng_seed)
        os.makedirs(self.output_dir / "logging", exist_ok=True)
        os.makedirs(self.output_dir / "weights", exist_ok=True)

@dataclass
class Trainer:
    training_conf: TrainingConf
    model: torch.nn.Module
    criterion: FocalTverskyLoss
    dataset: Dataset
    sampler: DistributedSampler
    loader: DataLoader
    transforms: K.AugmentationSequential
    optim: torch.optim.Optimizer
    device_type: str
    rank: int
    scheduler: torch.optim.lr_scheduler.LRScheduler
    scaler: torch.amp.grad_scaler.GradScaler
    logger: logging.Logger = None
    no_log: bool = False
    is_distributed: bool = True
    mode: TrainingMode = TrainingMode.TRAIN
    best_loss: float = float("inf")
    best_snr: float = 0.0
    pbar: tqdm = None
    
    def get_device_str(self):
        """
        Construct device string for use with AMP
        """
        return f"cuda:{self.rank}"

    def maybe_instantiate_conf(self, obj):
        if isinstance(obj, (DictConfig, ListConfig)):
            return instantiate(obj)
        return obj

    def maybe_instantiate_conf_(self, field: Field):
        """
        In-place version of maybe instantiate
        """
        if isinstance(getattr(self, field.name), (DictConfig, ListConfig)):
            setattr(self, field.name, instantiate(getattr(self, field.name)))

    def patch_aug_onto_device(self, transforms):
        """
        Kornia's obj.to(device) misses tensors in some versions, 
        so we need to explicitly set them to all be on the correct CUDA device
        """
        transforms = transforms.to(self.device)
        for m in transforms.modules():
            if hasattr(m, "device"):
                m.device = self.device
        return transforms

    def __post_init__(self):
        self.mode = self.maybe_instantiate_conf(self.mode)
        
        if not self.no_log:
            self.init_logger(output_dir=self.training_conf.output_dir)
        else:
            self.logger = None

        self.model = instantiate(self.model, _recursive_=False)
        #self.model = torch.compile(self.model)
        self.maybe_log_message((count_params(self.model)))

        self.device = torch.device(self.get_device_str())
        self.model = self.model.to(self.device)
        if self.is_distributed:
            self.model = DistributedDataParallel(self.model, device_ids=[self.rank])

        self.optim = instantiate(self.optim, params=self.model.parameters())
        self.scheduler = instantiate(self.scheduler, optimizer=self.optim)
        self.transforms = instantiate(self.transforms, _convert_="all")

        for field in fields(self):
            self.maybe_instantiate_conf_(field)

        #self.transforms = self.patch_aug_onto_device(self.transforms)

    def init_logger(self, output_dir):
        output_dir = Path(output_dir)
        logger = logging.getLogger(__name__)
        leaf = f"{datetime.now().strftime("%d_%m_%y")}"
        suffix = {TrainingMode.TEST: "_test.log",}.get(self.mode, ".log")
        leaf = leaf + suffix
        path = output_dir / "logging" / leaf
        logging.basicConfig(filename=path,
                            filemode='w',
                            level=logging.INFO,
                            format='- %(levelname)s -\n%(asctime)s\n%(message)s',
                            force=True,
                            datefmt = '%Y-%m-%d %H:%M:%S')
        self.logger = logger
    
    def maybe_unwrap_ddp(self):
        if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
            return self.model.module
        return self.model

    def maybe_update_pbar(self, amount=1):
        if self.pbar is not None:
            self.pbar.update(amount)
    
    def maybe_set_pbar_desc(self, desc_string):
        if self.pbar is not None:
            self.pbar.set_description(desc_string)

    def maybe_save_model(self, output_path):
        """
        Helper for distributed setting; we only want to save model weights from one subprocess
        """
        if self.rank == 0:
            torch.save(self.maybe_unwrap_ddp().state_dict(), output_path)
        torch.distributed.barrier()

    def maybe_log_message(self, message):
        """
        Helper for distributed setting; we only want to log from one subprocess to avoid race conditions
        """
        if self.rank == 0 and self.logger is not None:
            self.logger.info(message)
        if self.is_distributed:
            torch.distributed.barrier()

    def training_update(self, x, y):
        self.optim.zero_grad()

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = self.model(x)
            loss = self.criterion(y, logits)

        self.scaler.scale(loss).backward()
        self.scaler.step(self.optim)
        self.scaler.update()
        return loss
 
    def train_epoch(self):
        total_loss = torch.tensor(0.0, device=self.device, dtype=torch.float64)
        total_count = torch.tensor(0, device=self.device)
        self.model.train()
        for batch in self.loader:
            x, y = map(lambda t: t.to(self.device), batch)
            #x, y = self.transforms(x, y)
            loss = self.training_update(x, y)
            total_loss += loss
            total_count += 1

        torch.distributed.all_reduce(total_loss, op=torch.distributed.ReduceOp.SUM)
        torch.distributed.all_reduce(total_count, op=torch.distributed.ReduceOp.SUM)
        return total_loss, total_count
 
    def train(self, training_conf: TrainingConf):
        self.maybe_log_message("----------- BEGIN TRAINING -----------\n")
        
        for epoch in range(training_conf.epochs):
            
            self.sampler.set_epoch(epoch)
            total_train_loss, total_train_counts = self.train_epoch()
            avg_train_loss = (total_train_loss / total_train_counts).item()
            if avg_train_loss < self.best_loss:
                self.maybe_save_model(training_conf.output_dir / "weights" / "best.pt")
                self.best_loss = avg_train_loss


            message = f"###### EPOCH {epoch+1} ######\nTrain loss: {avg_train_loss}\n" 
            self.maybe_log_message(message)

            self.maybe_update_pbar()
            self.maybe_set_pbar_desc(f"train loss: {avg_train_loss}")

            self.scheduler.step()
        
        self.maybe_save_model(training_conf.output_dir / "weights" / "final.pt")
        self.maybe_log_message("----------- SEE YOU, SPACE COWBOY -----------\n")
    
    def test_img(self, training_conf: TrainingConf):
        mesh, img = self.dataset.get_full()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                x_hat = self.model(mesh)
        x_hat = x_hat.float() 
        self.maybe_log_message(f"SNR for test: {peak_signal_noise_ratio(img.cpu().numpy(), x_hat.cpu().numpy())}")
        x_hat = x_hat.reshape(self.dataset.H, self.dataset.W, -1)
        os.makedirs(training_conf.output_dir / "imgs", exist_ok=True)
        import matplotlib.pyplot as plt
        plt.imshow(x_hat.cpu())
        plt.show()
        Image.fromarray((x_hat * 255).cpu().numpy().astype(np.uint8)).save(training_conf.output_dir / "imgs" / "test.png")
 
    def run(self):
        if self.mode == TrainingMode.TEST:
            assert self.rank == 0, "Test currently not implemented for distributed mode"
            self.test_img(self.training_conf)
            return
        self.train(self.training_conf)
