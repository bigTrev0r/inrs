import os
import logging
import functools
from enum import Enum
from pathlib import Path
from datetime import datetime
from collections.abc import Mapping, Callable

import torch

import torchvision.transforms.v2 as v2
import torchvision.tv_tensors as tv_tensors

import numpy as np
from einops import rearrange, reduce
from hydra.utils import get_object, get_class, instantiate
from omegaconf import ListConfig, DictConfig
from einops import rearrange, reduce

def dict_map_(d: dict, f: Callable[[any], any], recursive: bool = False):
    for key, val in d.items():
        if isinstance(val, dict) and recursive:
            dict_map_(val, f, True)
        else:
            d[key] = f(val)

def dict_reduce_(output_dict, *dicts, f: Callable[[any, any], any]):
    for k in output_dict.keys():
        for d in dicts:
            output_dict[k] = f(output_dict[k], d[k])

def dict_filter(d: dict, predicate: Callable[[any], bool]):
    return {key: val for key,val in d.items() if predicate(val)}

def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return f"\nTrainable: {trainable}. Total: {total}\n"

def to_dtype_wrapper(dtype: Mapping[str, str | None], scale: bool = False):
    resolved = {}

    for key, val in dtype.items():
        if key == "others":
            resolved_key = "others"
        else:
            resolved_key = get_object(key)
        resolved_val = None if val is None else get_object(val)

        resolved[resolved_key] = resolved_val
    return v2.ToDtype(resolved, scale=scale)

def construct_mesh(H, W, device=torch.device('cpu')):
    x = torch.linspace(-1, 1, steps=H)
    y = torch.linspace(-1, 1, steps=W)
    return torch.stack(torch.meshgrid(x,y,indexing="ij"),dim=-1).flatten(-1, 2).float().to(device)

def mm_norm(x: torch.Tensor, a: int = 0, b: int = 1):
    reduction_str = "... f -> f" 
    min_x = reduce(x, reduction_str, reduction="min")
    max_x = reduce(x, reduction_str, reduction="max")
    return a + ( ((x-min_x) * (b - a)) 
                / (max_x - min_x) )

def build_helper(model, weights_path: str = None):
    model = instantiate(model)
    if weights_path is not None:
        assert os.path.exists(weights_path)
        model.load_state_dict(torch.load(weights_path, weights_only=False, map_location='cpu'))
    return model
