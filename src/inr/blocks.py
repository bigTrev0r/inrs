import math
from functools import partial
from collections.abc import Callable

import torch
import torch.nn as nn

from torch import Tensor
from torch.nn import Module

from inr.utils import construct_mesh

def modulate(x, shift, scale):
    return x * (1 + scale) + shift

class PositionEncodingBase(Module):
    def __init__(self):
        super().__init__()

    def get_out_feats(self, in_feats: int):
        raise NotImplementedError

    def forward(self, x: Tensor):
        raise NotImplementedError

class PositionEncoding(PositionEncodingBase):
    def __init__(self,
                 L: int = 10
    ) -> None:
        super().__init__()
        self.L = L

    def get_out_feats(self, in_feats: int):
        return self.L * in_feats * 2

    def forward(self, x: Tensor):
        mods = (2**torch.linspace(0, self.L, self.L, dtype=torch.long).to(x.device) * torch.pi * x.unsqueeze(-1)).reshape(x.shape[0], -1)
        return torch.stack([mods.sin(), mods.cos()], dim=-1).reshape(x.shape[0], -1)

class SinActivation(Module):
    def __init__(self,
                 d_model: int,
                 w: float = 1.0):
        super().__init__()
        #self.w = nn.Parameter(torch.full((d_model,), w))
        self.w = w
    
    def forward(self, x: Tensor):
        return torch.sin(self.w * x)

class MLPLayerBase(Module):
    def __init__(self,
                 in_feats: int,
                 out_feats: int,
                 activation: Callable[[None,], Module] = nn.SiLU,
                 mlp_ratio: float = 1.0,
                 norm_layer_constructor: Callable[[int,], Module] = None):
        super().__init__()
        self.in_feats = in_feats
        self.out_feats = out_feats
        self.a1 = activation()
        self.a2 = activation()
        self.mlp_ratio = mlp_ratio
        self.norm_layer_constructor = norm_layer_constructor
        self.norm_layer = None
        self.__post_init__()

    def __post_init__(self):
        raise NotImplementedError

    def forward(self, *args):
        raise NotImplementedError

class MLPLayer(MLPLayerBase):
    def __post_init__(self):
        hidden_feats = int(self.in_feats * self.mlp_ratio)
        self.l1 = nn.Linear(in_features=self.in_feats, out_features=hidden_feats)
        self.l2 = nn.Linear(in_features=hidden_feats, out_features=self.out_feats)
        if self.norm_layer_constructor is not None:
            self.norm_layer = self.norm_layer_constructor(hidden_feats) 

    def forward(self, x):
        x = self.l1(x)
        if self.norm_layer is not None:
            x = self.norm_layer(x)
        x = self.a1(x)
        return self.a2(self.l2(x))

class MLP(Module):
    def __init__(self,
                 in_feats: int,
                 hidden_feats: int,
                 out_feats: int = None,
                 depth: int = 0,
                 layer_constructor = MLPLayer
    ) -> None:
        super().__init__()
        if out_feats is None:
            out_feats = in_feats

        self.in_proj = layer_constructor(in_feats=in_feats, out_feats=hidden_feats, mlp_ratio=(hidden_feats / in_feats))
        self.out_proj = nn.Linear(hidden_feats, out_feats)

        layers = []
        for i in range(depth):
            layers.append(layer_constructor(in_feats=hidden_feats,
                                            out_feats=hidden_feats))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: Tensor):
        x = self.in_proj(x)
        for layer in self.layers:
            x = layer(x)
        x = self.out_proj(x)
        return x

class INR(MLP):
    def __init__(self,
                 in_feats: int,
                 hidden_feats: int,
                 position_encoding: PositionEncodingBase = PositionEncoding(),
                 out_feats: int = None,
                 depth: int = 0,
                 layer_constructor = MLPLayer
    ) -> None:
        in_feats = position_encoding.get_out_feats(in_feats)
        super().__init__(in_feats=in_feats,
                         hidden_feats=hidden_feats,
                         out_feats=out_feats,
                         depth=depth,
                         layer_constructor=layer_constructor)
        self.position_encoding = position_encoding

    def forward(self, x):
        x = self.position_encoding(x)
        return super().forward(x)

class Siren(MLP):
    def __init__(self,
                 in_feats: int,
                 hidden_feats: int,
                 out_feats: int = None,
                 depth: int = 0,
                 w0: float = 30.0
    ) -> None:
        self.w0 = w0
        self.cf = in_feats
        def _sine_init():
            activ = SinActivation(d_model=self.cf ,w=self.w0)
            self.w0 = 1.0
            self.cf = hidden_feats
            return activ

        super().__init__(in_feats=in_feats,
                         hidden_feats=hidden_feats,
                         out_feats=out_feats,
                         depth=depth,
                         layer_constructor=partial(MLPLayer, activation=_sine_init)
                         )

        def _init(m):
            if isinstance(m, nn.Linear):
                n = m.in_features
                torch.nn.init.uniform_(m.weight, -math.sqrt(6/n), math.sqrt(6/n))
                torch.nn.init.uniform_(m.bias, -math.sqrt(6/n), math.sqrt(6/n))
        
        self.apply(_init)
        torch.nn.init.uniform_(self.in_proj.l1.weight, (-1/in_feats), 1/in_feats)
        torch.nn.init.uniform_(self.in_proj.l1.bias, (-1/in_feats), 1/in_feats)
        print(self.in_proj.a1.w, self.in_proj.a2.w)

    def forward(self, x: Tensor):
        x = super().forward(x)
        return x
