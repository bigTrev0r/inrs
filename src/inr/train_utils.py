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
from einops import rearrange
from hydra.utils import get_object, get_class, instantiate
from omegaconf import ListConfig, DictConfig
from einops import rearrange, reduce

from inrformer.model.model import TinySemSeg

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

def kronia_instantiate_api_wrapper(kronia_target: str, **kwargs):
    """
    Some kronia transforms expect tuples specifically for configurable parameters
    We have to write a helper to cast lists to tuples in this case
    """
    cls = get_class(kronia_target)
    kwargs = {
        k: tuple(v) if isinstance(v, (list, tuple, ListConfig)) else v
        for k, v in kwargs.items()
    }
    return cls(**kwargs)

# following two functions adapted from https://github.com/niaid/tb_lesion_cxr_segmentation

def compute_stats(probability_map):
    return probability_map.min(), probability_map.mean(), probability_map.max()

def get_prob_of_tb(probability_map, threshold=0.5):
    filtered_tb_probabilities = probability_map[probability_map > threshold]

    if len(filtered_tb_probabilities) == 0:
        return compute_stats(probability_map)

    else:
        return compute_stats(filtered_tb_probabilities)
    
def get_max_score_field(logits: torch.Tensor, topk: float = 0.1):
    logits = logits.view(-1).contiguous()
    k = max(1, int(topk * logits.shape[0]))
    topk_vals, _ = logits.topk(k)
    #return topk_vals.clamp(min=0).mean()
    return topk_vals.sigmoid().mean()

def area_based_class(logits, area_threshold: 0.1):
    logits = logits.view(-1)
    m = logits[logits.sigmoid() > 0.5]
    return m.mean() * (m.shape[0] / logits.shape[0])

def get_probability_weighted_score(logits: torch.Tensor, eps: float = 1e-6):
    probs = logits.sigmoid()
    numerator = (probs * logits).sum()
    denom = probs.sum().clamp(min=eps)
    return numerator / denom