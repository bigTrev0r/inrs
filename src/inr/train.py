import os
import gc
import argparse

from dataclasses import dataclass, asdict
from pathlib import Path

import torch

import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf, DictConfig

@dataclass
class ProcCfgArgs:
    config_root: str | Path
    config_name: str | Path
    n_gpus: int
    test: bool

def distributed_setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = '12355'
    acc = torch.accelerator.current_accelerator()
    backend = torch.distributed.get_default_backend_for_device(acc)
    torch.distributed.init_process_group(backend=backend, rank=rank, world_size=world_size, device_id=torch.cuda.current_device())

def main(rank: int, cfg: DictConfig) -> None:
    tconf = instantiate(cfg.training_conf)
    trainer = instantiate(cfg.trainer, _recursive_=False, training_conf=tconf, rank=rank)
    trainer.run()

def proc_runner(rank: int, cfg_args: ProcCfgArgs):
    """
    Dispatch handler; if no config name is provided, will just run every config in the provided directory
    Used for running multiple folds
    """
    distributed_setup(rank, cfg_args.n_gpus)
    conf_root = os.path.abspath(cfg_args.config_root)
    if cfg_args.config_name is not None:
        with hydra.initialize_config_dir(config_dir=conf_root, version_base=None):    
            cfg = hydra.compose(cfg_args.config_name)
            try:
                main(rank, cfg)
            finally:
                torch.distributed.destroy_process_group()
    else:
        with hydra.initialize_config_dir(config_dir=conf_root, version_base=None):
            try:
                for n in sorted(os.listdir(conf_root)):
                    if not n.endswith('yaml'):
                        continue
                    cfg = hydra.compose(n)
                    main(rank, cfg)
                    gc.collect()
            finally:
                torch.distributed.destroy_process_group()
                    

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Train INR")
    parser.add_argument("config_root", help="path to directory containing config")
    parser.add_argument("--config_name", 
                        help="Name of config file within provided root path. If not provided, run all configs within conf root",
                        default=None)
    parser.add_argument("--n_gpus", type=int, help="Number of gpus; model with train with ddp if this is >1", default=1)
    parser.add_argument("--test", action="store_true")

    cmd_args = parser.parse_args()

    proc_args = ProcCfgArgs(**vars(cmd_args))
    torch.multiprocessing.spawn(proc_runner, args=(proc_args,), nprocs=proc_args.n_gpus, join=True)
