import warnings
import torch

_device = None          # the device chosen by set_device(); None until it is called


def _current():
    """The current GPU, or the CPU, with a warning, when CUDA is not available."""
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    warnings.warn("CUDA is not available, so TorchCor runs on the CPU, which is much slower. "
                  "Call torchcor.set_device('cpu') to choose the CPU and silence this warning.")
    return torch.device("cpu")


def set_device(name=None, verbose=True):
    """Make ``name`` ("cuda:0", "cuda", "cpu", ...) the device TorchCor uses when an object
    is not given one.  ``None`` takes the current GPU, or the CPU (with a warning) when CUDA
    is not available.  Asking for a GPU when CUDA is not available raises."""
    global _device
    device = _current() if name is None else torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"set_device({name!r}): CUDA is not available (check the driver and "
                               f"CUDA_VISIBLE_DEVICES), or call set_device('cpu') to run on the CPU.")
        if device.index is not None:                 # a bare "cuda" keeps the current GPU
            torch.cuda.set_device(device)
        device = torch.device("cuda", torch.cuda.current_device())
    _device = device

    if verbose:
        if device.type == "cuda":
            properties = torch.cuda.get_device_properties(device)
            print(f"GPU: {properties.name}", flush=True)
            print(f"Total Memory: {properties.total_memory / 1024 ** 3:.2f} GB", flush=True)
        else:
            print("Using the CPU.", flush=True)


def get_device():
    """The device chosen by set_device(); before it is called, the current GPU, or the CPU
    (with a warning) when CUDA is not available."""
    return _current() if _device is None else _device
