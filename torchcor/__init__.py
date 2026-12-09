import os
from importlib import metadata as _metadata


try:
    __version__ = _metadata.version("torchcor")   # set in pyproject.toml, read from the installed package
except _metadata.PackageNotFoundError:           # a source tree that was never pip-installed
    __version__ = "unknown"

import torch
from torchcor.device import set_device, get_device
float32 = torch.float32
float64 = torch.float64


# Pin Triton's multiply-add fusion
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")