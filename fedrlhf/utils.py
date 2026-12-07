import math
import random

import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"   # fp16 autocast on GPU only


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ci95(acc, n):
    """95% margin of error of an accuracy measured on n pairs (normal approximation)."""
    return 1.96 * math.sqrt(acc * (1 - acc) / n) if n else 0.0


def device_name():
    return torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
