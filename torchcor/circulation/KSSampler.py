"""Latin-hypercube sampler for the Korakianitis & Shi model.

Reads the parameter file (KSParam.toml), draws virtual patients, and writes
the case table the solver reads: one row per patient, one column per
parameter ("lv.E_pas", "sas.r", ...).

    sampler = KSSampler("KSParam.toml")
    sampler.parameters(use=["lv.E_act", "sat.r"])    # None: sample every parameter with a range
    sampler.run(n_cases=1024, seed=0)
    sampler.to_csv("KS_param_1024.csv")
"""

from pathlib import Path

import pandas as pd
from scipy.stats.qmc import LatinHypercube

try:
    import tomllib
except ModuleNotFoundError:          # Python < 3.11
    import tomli as tomllib

# The components of the circulation, grouped as in the parameter file.
VESSELS = ["sas", "sat", "svn", "pas", "pat", "pvn"]
VALVES = ["ao", "mi", "po", "ti"]
CHAMBERS = ["lv", "la", "rv", "ra"]

# The parameters each kind of component has.
VESSEL_PARAMETERS = ["r", "c", "l", "v_ref", "v"]
VALVE_PARAMETERS = ["CQ", "RRA"]
CHAMBER_PARAMETERS = ["E_pas", "E_act", "v_ref", "k_pas", "v", "tpwb"]
TIMING_PARAMETERS = ["T", "delay", "tr", "td0", "tpww"]
OPTIONAL = ["tpwb"]                  # only the atria have tpwb


class KSSampler:
    """Draw virtual patients from the parameter ranges in a parameter file."""

    def __init__(self, path):
        self.path = Path(path)
        self.table = read_parameter_file(self.path)   # value, min, max of every parameter
        self.cases = None                             # the case table, made by run()
        self.samples = None                           # the raw draw, made by run()
        self.parameters(use=None)                     # by default, sample everything with a range

    def parameters(self, use=None):
        """Choose which parameters to sample; all others stay at their nominal value.

        use: a list of names, e.g. ["lv.E_act", "T"], or None to sample every
        parameter that has a range in the file.  Returns the parameter table.
        """
        has_range = self.table["min"] < self.table["max"]
        if use is None:
            use = list(self.table.index[has_range])
        if isinstance(use, str):
            use = [use]

        if not use:
            raise ValueError("choose at least one parameter to sample")
        for name in use:
            if name not in self.table.index:
                raise ValueError(f"unknown parameter {name!r}")
            if not has_range[name]:
                raise ValueError(f"{name!r} has no range in {self.path.name}, so it cannot be sampled")

        self.table["sampled"] = self.table.index.isin(use)
        return self.table.copy()

    def run(self, n_cases, seed=None):
        """Draw n_cases virtual patients and return the case table."""
        sampled = self.table[self.table["sampled"]]
        low = sampled["min"].to_numpy()
        high = sampled["max"].to_numpy()

        # 1. Latin hypercube draw in [0, 1], stretched to each parameter's range.
        unit = LatinHypercube(d=len(sampled), seed=seed).random(n_cases)
        self.samples = pd.DataFrame(unit * (high - low) + low, columns=sampled.index)
        self.samples.index.name = "Index"

        # 2. One column per parameter: the drawn values, or the nominal value if not sampled.
        cases = pd.DataFrame(index=self.samples.index)
        for name in self.table.index:
            if self.table.loc[name, "sampled"]:
                cases[name] = self.samples[name]
            else:
                cases[name] = self.table.loc[name, "value"]

        # 3. Convert to what the solver expects.
        cases = convert_timings_to_seconds(cases)
        cases = share_out_blood_volume(cases)

        self.cases = cases
        return cases

    def to_csv(self, path, overwrite=False):
        """Save the case table from the last run()."""
        if self.cases is None:
            raise RuntimeError("call run() before to_csv()")
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} already exists; delete it or pass overwrite=True")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.cases.to_csv(path)
        return path


def read_parameter_file(path):
    """Return a table with one row per parameter and columns value, min, max.

    In the file, a plain number is fixed (min = max = value), and
    { value = ..., range = [min, max] } is sampled between min and max.
    """
    with open(path, "rb") as f:
        file = tomllib.load(f)

    rows = {}
    for section, components, names in [("vessels", VESSELS, VESSEL_PARAMETERS),
                                       ("valves", VALVES, VALVE_PARAMETERS),
                                       ("chambers", CHAMBERS, CHAMBER_PARAMETERS)]:
        for component in components:
            entries = file[section][component]
            check_names(entries, names, where=f"[{section}.{component}]")
            for name in names:
                if name in entries:
                    rows[f"{component}.{name}"] = read_entry(entries[name], where=f"{component}.{name}")

    check_names(file["timing"], TIMING_PARAMETERS, where="[timing]")
    for name in TIMING_PARAMETERS:
        rows[name] = read_entry(file["timing"][name], where=name)

    table = pd.DataFrame.from_dict(rows, orient="index", columns=["value", "min", "max"])
    table.index.name = "parameter"
    return table


def check_names(entries, expected, where):
    """Catch typos: every name in the file must be expected, and none may be missing."""
    unknown = [name for name in entries if name not in expected]
    missing = [name for name in expected if name not in entries and name not in OPTIONAL]
    if unknown or missing:
        raise ValueError(f"{where}: unknown {unknown}, missing {missing}")


def read_entry(entry, where):
    """Return (value, min, max) for one parameter."""
    if not isinstance(entry, dict):                  # a plain number: fixed
        return float(entry), float(entry), float(entry)
    low, high = entry["range"]                       # { value = ..., range = [min, max] }: sampled
    if low > high:
        raise ValueError(f"{where}: range [{low}, {high}] has min > max")
    return float(entry["value"]), float(low), float(high)


def convert_timings_to_seconds(cases):
    """Turn the shared timings, given as fractions of the cycle T, into seconds per chamber.

    The atria contract for tpww, starting delay before the ventricles.
    The ventricles contract for tr and are fully relaxed at tr + td0.
    """
    T = cases["T"]
    out = cases.copy()
    for atrium in ["la", "ra"]:
        out[f"{atrium}.delay"] = cases["delay"] * T
        out[f"{atrium}.tpww"] = cases["tpww"] * T
    for ventricle in ["lv", "rv"]:
        out[f"{ventricle}.tr"] = cases["tr"] * T
        out[f"{ventricle}.td"] = (cases["tr"] + cases["td0"]) * T
    return out.drop(columns=["delay", "tpww", "tr", "td0"])


def share_out_blood_volume(cases):
    """Split the total blood volume, sas.v, across the six vessels in proportion to compliance."""
    out = cases.copy()
    total_compliance = cases[[f"{vessel}.c" for vessel in VESSELS]].sum(axis=1)
    volume_per_compliance = cases["sas.v"] / total_compliance
    for vessel in VESSELS:
        out[f"{vessel}.v"] = volume_per_compliance * cases[f"{vessel}.c"]
    return out



if __name__ == "__main__":
    """Example: sample six parameters, hold every other one at its value in KSParam.toml, save 1,024 cases."""
    sampler = KSSampler("KSParam.toml")

    table = sampler.parameters(use=["lv.E_act", "lv.E_pas", "sas.v", "sat.r", "sat.c", "T"])   # None: every parameter with a range
    print("Sampled parameters:")
    print(table[table["sampled"]])

    cases = sampler.run(n_cases=1024, seed=0)
    path = sampler.to_csv("KS_param_1024.csv")
    print(f"{len(cases)} cases x {len(cases.columns)} columns -> {path}")

