"""The reference run's outputs, read only to compare our results with them.

Nothing here feeds a simulation: unload.py and run_parameter_file.py read their inputs from
study.py, and use these only for the comparisons they print and plot.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def cavity_trace(run, chamber):
    """The reference pressure and volume of one cavity by time (ms), from t = 0."""
    f = pd.read_csv(run / f"cav.{chamber.upper()}.csv", skiprows=[1], skipinitialspace=True)
    f.columns = [c.strip() for c in f.columns]
    f = f.groupby("Time").last()
    return f[f.index >= 0]


def unloading_volumes(log):
    """Target (scanned) cavity volumes and the last iteration's unloaded ones, mL."""
    text = Path(log).read_text()
    target = [float(x) for x in re.search(r"Target end-diastolic volume:\s*(.*) mL", text)
              .group(1).split(",")]
    rows = re.findall(r"^\s*\d+\s+\S+\s+\S+\s+(\S+)\s+(\S+)\s+(\S+)\s*$", text, re.M)
    unloaded = [float(x) for x in rows[-1][1].split("/")]
    return target, unloaded


def unloaded_nodes(run, device):
    """The reference unloaded nodes, mm (reference.bpts: 1024-byte header, float32 um)."""
    return torch.from_numpy(np.fromfile(run / "reference.bpts", dtype="<f4", offset=1024)
                            .reshape(-1, 3).astype(np.float64) / 1000.0).to(device)
