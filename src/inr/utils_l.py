from collections.abc import Callable

import numpy as np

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

def mm_norm(x: np.ndarray, a=0, b=1):
    return a + (((x - x.min(axis=(0,1))) * (b - a)) / (x.max(axis=(0,1)) - x.min(axis=(0,1))))