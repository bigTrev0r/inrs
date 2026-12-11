import os
import gc
import argparse

from dataclasses import dataclass, asdict
from pathlib import Path

import torch

import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf, DictConfig

from inr.trainer import TrainingMode

@dataclass
class ProcCfgArgs:
    config_root: str | Path
    config_name: str | Path
    n_gpus: int
    test: bool = False
    img_path: str = None
    output_dir: str = None

def distributed_setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = '12355'
    acc = torch.accelerator.current_accelerator()
    backend = torch.distributed.get_default_backend_for_device(acc)
    torch.distributed.init_process_group(backend=backend, rank=rank, world_size=world_size, device_id=torch.cuda.current_device())

def main(rank: int, cfg: DictConfig, args: ProcCfgArgs) -> None:
    overrides = {}
    if (path:=os.path.abspath(args.img_path)) is not None:
        assert os.path.isfile(path)
        overrides["train_img_path"] = path
        cfg.trainer.dataset.img_path = path
    if (path:=os.path.abspath(args.output_dir)) is not None:
        assert os.path.isdir(path)
        overrides["output_dir"] = path
    tconf = instantiate(cfg.training_conf, **overrides)
    if args.test:
        cfg.trainer.mode = TrainingMode.get_mode("TEST")
        cfg.trainer.model.weights_path = os.path.join(tconf.output_dir, "weights", "final.pt")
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
                main(rank, cfg, cfg_args)
            finally:
                torch.distributed.destroy_process_group()
    else:
        with hydra.initialize_config_dir(config_dir=conf_root, version_base=None):
            try:
                for n in sorted(os.listdir(conf_root)):
                    if not n.endswith('yaml'):
                        continue
                    cfg = hydra.compose(n)
                    main(rank, cfg, cfg_args)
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
    parser.add_argument("--test", action="store_true", help="Mode override. Set for image generation with trained conf")
    parser.add_argument("--img_path", type=str, help="Image path override, can be relative", default=None)
    parser.add_argument("--output_dir", type=str, help="Output directory override, can be relative", default=None)

    cmd_args = parser.parse_args()

    proc_args = ProcCfgArgs(**vars(cmd_args))
    torch.multiprocessing.spawn(proc_runner, args=(proc_args,), nprocs=proc_args.n_gpus, join=True)
