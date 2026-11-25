"""GPU-batched Korakianitis & Shi closed-loop circulation model.

Ten compartments form one closed ring: four heart chambers and six vessels.
Each holds a volume, develops a pressure, and drives one outflow into the next
compartment -- through a valve if it is a chamber, through a resistive or
inertial vessel otherwise.

    lv -ao-> sas -> sat -> svn -> ra -ti-> rv -po-> pas -> pat -> pvn -> la -mi-> lv

Because that is a ring, compartment i always drains into compartment i+1, and
the volume balance is a single shift.  Every quantity below is a ``(cases, 10)``
tensor -- one row per patient, one column per compartment -- so a whole cohort
advances in the same kernels:

    state      y = [ V (10) | q (10) ]                volumes, then outflows
    pressure   p = a E_act dV + E_lin dV + E_pas (e^(k dV) - 1)
    flow       q = CQ sqrt(|dp|)            valve
               q = dp / R                   resistive vessel
               q' = (dp - q R) / L          inertial vessel
    volume     V' = q_previous - q

Chambers and vessels differ only in which elastance terms are zero, and valves
from vessels only in which flow law applies, so each equation is written once
for all ten compartments and selected with a mask.

Numerics.  ``q = CQ sqrt(|dp|)`` has an unbounded derivative where a valve
opens, so the integration step is decoupled from the output grid: ``substeps``
Runge-Kutta steps run per recorded sample.  Flow integrals use the
integrator's own stage weights, never a sum over samples, so cardiac output
matches the blood actually transported.  ``tol`` measures cycle repetition,
not accuracy -- only ``substeps`` controls accuracy.

    ks = KSModel(param_path="KS_param_1024.csv", output=["CO", "EF", "MAP", "v_lv"])
    results = ks.run(device="cuda")
    results.to_csv("KS_output_1024.csv")
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from .outputs import CPU_WAVEFORM_NAMES
except ImportError:
    from outputs import CPU_WAVEFORM_NAMES

#: The ring, in flow order, and the outflow each compartment drives.
COMPARTMENTS = ("lv", "sas", "sat", "svn", "ra", "rv", "pas", "pat", "pvn", "la")
OUTFLOWS = ("ao", "sas", "sat", "svn", "ti", "po", "pas", "pat", "pvn", "mi")
VENTRICLES, ATRIA = ("lv", "rv"), ("la", "ra")

SIGNALS = (tuple(f"v_{c}" for c in COMPARTMENTS)
           + tuple(f"p_{c}" for c in COMPARTMENTS)
           + tuple(f"q_{f}" for f in OUTFLOWS))

#: Inertance at or below this is treated as zero.
INERTANCE_FLOOR = 1e-11

#: Runge-Kutta steps per recorded interval. Compiled kernels use blocks of eight.
#: 16 matches the CPU reference outputs as closely as 32 at half the cost; use 32 when
#: interval-mean valve flows are needed to 0.1 % of peak in the hardest cases.
SUBSTEPS = 16

#: Waveforms written to the csv when no output list is given: all 10 volumes,
#: 10 pressures and 10 flows; each flow q_* also brings its mean, q_*_mean.
WAVEFORMS = SIGNALS

_PI = math.pi
_COMPILED_INTERVAL = None


def pack(frame, device="cuda", dtype=torch.float64):
    """Compile a case table into one ``(cases, 10)`` tensor per coefficient.

    Every compartment carries a full set; terms that do not apply are zeroed
    (no gain) or set to one (a harmless divisor), so the equations can run
    everywhere and be masked.  Chamber activation differs only in when it
    starts and how long it rises and falls, so ventricles (rise over ``tr``,
    relax over ``td - tr``) and atria (a P wave of width ``tpww`` from
    ``tpwb``) share one expression.
    """
    n = len(frame)

    def column(name, default=0.0):
        if name not in frame.columns:
            return np.full(n, default)
        return np.nan_to_num(frame[name].to_numpy(dtype=float), nan=default)

    names = ("v0", "v_ref", "e_lin", "e_act", "e_pas", "k_pas",
             "onset", "rise", "fall", "delay", "cq", "rra", "r", "l")
    field = {name: np.zeros((n, 10)) for name in names}
    for name in ("rise", "fall", "r", "l"):
        field[name][:] = 1.0
    valve = np.zeros((n, 10), bool)

    for i, part in enumerate(COMPARTMENTS):
        field["v0"][:, i] = column(f"{part}.v")
        field["v_ref"][:, i] = column(f"{part}.v_ref")
        if part in VENTRICLES or part in ATRIA:
            valve[:, i] = True                       # a chamber drains through a valve
            field["e_act"][:, i] = column(f"{part}.E_act")
            field["e_pas"][:, i] = column(f"{part}.E_pas")
            field["k_pas"][:, i] = column(f"{part}.k_pas")
            field["delay"][:, i] = column(f"{part}.delay")
            if part in VENTRICLES:
                field["rise"][:, i] = column(f"{part}.tr", 1.0)
                field["fall"][:, i] = column(f"{part}.td", 2.0) - field["rise"][:, i]
            else:
                field["onset"][:, i] = column(f"{part}.tpwb")
                field["rise"][:, i] = field["fall"][:, i] = column(f"{part}.tpww", 2.0) / 2
            field["cq"][:, i] = column(f"{OUTFLOWS[i]}.CQ")
            field["rra"][:, i] = column(f"{OUTFLOWS[i]}.RRA")
        else:
            field["e_lin"][:, i] = 1.0 / column(f"{part}.c", 1.0)
            field["r"][:, i] = column(f"{part}.r", 1.0)
            field["l"][:, i] = column(f"{part}.l")

    inertial = ~valve & (np.abs(field["l"]) > INERTANCE_FLOOR)
    field["l"] = np.where(inertial, field["l"], 1.0)      # keep the divisor finite

    par = {k: torch.as_tensor(v, device=device, dtype=dtype) for k, v in field.items()}
    par["valve"] = torch.as_tensor(valve, device=device)
    par["inertial"] = torch.as_tensor(inertial, device=device)
    par["T"] = torch.as_tensor(column("T", 1.0), device=device, dtype=dtype)[:, None]
    return par


def initial_state(par):
    """Volumes from the case table; inertial flows start at rest."""
    return torch.cat((par["v0"], torch.zeros_like(par["v0"])), dim=1)


def activation(t, par):
    """Chamber contraction in [0, 1]: a raised cosine up, then down.

    ``phase`` runs 0 to 1 while contracting and 1 to 2 while relaxing, so both
    halves come from a single cosine.
    """
    shifted = t + par["delay"]
    shifted = torch.where(shifted >= par["T"], shifted - par["T"], shifted)
    s = shifted - par["onset"]
    phase = torch.where(s < par["rise"], s / par["rise"],
                        1.0 + (s - par["rise"]) / par["fall"])
    return torch.where((s >= 0.0) & (phase < 2.0),
                       0.5 * (1.0 - torch.cos(_PI * phase)), 0.0)


def equations(t, y, par):
    """Return the state derivative, the ten pressures and the ten flows."""
    excess = y[:, :10] - par["v_ref"]
    pressure = (activation(t, par) * par["e_act"] * excess
                + par["e_lin"] * excess
                + par["e_pas"] * torch.expm1(par["k_pas"] * excess))

    drop = pressure - pressure.roll(-1, 1)                 # towards the next compartment
    flow = torch.where(
        par["valve"],
        par["cq"] * drop.abs().sqrt() * torch.where(drop >= 0.0, 1.0, -par["rra"]),
        torch.where(par["inertial"], y[:, 10:], drop / par["r"]),
    )
    d_volume = flow.roll(1, 1) - flow                      # closed ring: mass conserved
    d_flow = torch.where(par["inertial"], (drop - flow * par["r"]) / par["l"], 0.0)
    return torch.cat((d_volume, d_flow), dim=1), pressure, flow


def interval(t, y, h, substeps, par):
    """Record the state, then advance it one output interval.

    Runge-Kutta 4, with the flow integral accumulated on the same stage
    weights, so it is the flux the integrator actually transported.
    """
    step = h / substeps
    total = None
    for i in range(substeps):
        u = t + i * step
        k1, pressure, q1 = equations(u, y, par)
        if i == 0:
            recorded = torch.cat((y[:, :10], pressure, q1), dim=1)
        k2, _, q2 = equations(u + step / 2, y + step * k1 / 2, par)
        k3, _, q3 = equations(u + step / 2, y + step * k2 / 2, par)
        k4, _, q4 = equations(u + step, y + step * k3, par)
        y = y + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        flux = step * (q1 + 2.0 * q2 + 2.0 * q3 + q4) / 6.0
        total = flux if total is None else total + flux
    return recorded, y, total


def make_advance(substeps, compile=True):
    """``advance(t, y, h, par)``: one output interval of ``substeps`` RK4 steps, compiled in blocks of at most eight."""
    if not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    if not compile:
        return lambda t, y, h, par: interval(t, y, h, substeps, par)
    global _COMPILED_INTERVAL
    if _COMPILED_INTERVAL is None:
        _COMPILED_INTERVAL = torch.compile(interval, dynamic=False)
    kernel = _COMPILED_INTERVAL
    blocks = [8] * (substeps // 8) + ([substeps % 8] if substeps % 8 else [])

    def advance(t, y, h, par):
        total, recorded, offset = None, None, 0
        for count in blocks:
            start, y, flux = kernel(t + h * (offset / substeps), y,
                                    h * (count / substeps), count, par)
            if recorded is None:
                recorded = start
            total = flux if total is None else total + flux
            offset += count
        return recorded, y, total

    return advance


def make_step(advance, par, h, y, k, trace, mean_flow, flux, graph=True):
    """One output interval, done in place: write sample k of ``trace`` and
    ``mean_flow``, add to the cycle's ``flux``, advance ``y``, then ``k += 1``.

    On the GPU the interval is recorded once as a CUDA graph and replayed, so
    each interval costs one launch instead of dozens; the arithmetic is unchanged.
    """
    def step():
        recorded, y_next, step_flux = advance(k.to(h.dtype) * h, y, h, par)
        trace.index_copy_(1, k, recorded[:, None])
        mean_flow.index_copy_(1, k, (step_flux / h)[:, None])
        flux.add_(step_flux)
        y.copy_(y_next)
        k.add_(1)

    if not graph:
        return step
    start = y.clone()
    with torch.cuda.device(y.device):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):                         # compile and warm up outside the graph
                step()
        torch.cuda.current_stream().wait_stream(side)
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph):
            step()
    y.copy_(start)                                     # undo the warm-up
    k.zero_()
    flux.zero_()
    return cuda_graph.replay


def repetition_residual(current, previous):
    """Maximum signal change relative to the previous cycle's peak.

    Signals whose previous peak is below 1e-10 use the absolute change.
    """
    change = (current - previous).abs().amax(dim=1)
    scale = previous.abs().amax(dim=1)
    return torch.where(scale > 1e-10, change / scale.clamp_min(1e-10), change).amax(dim=1)


@torch.no_grad()
def simulate(par, cycles=60, steps=1000, substeps=SUBSTEPS, tol=1e-4, compile=True,
             convergence="all", stop_cycles=None):
    """Run every case until its cycle repeats, and return that cycle.

    The trace holds ``steps + 1`` samples spanning the full cycle, endpoints
    included, so sample i is exactly phase i / steps.  A case is accepted when
    all ten volumes and all ten pressures repeat the previous cycle to within
    ``tol``; its output is frozen there. ``convergence='cpu'`` checks only the
    CPU reference's four signals (p_pat, q_pat, p_rv, v_rv), excludes the
    endpoint and waits at least three cycles.
    ``stop_cycles`` captures specified one-based cycles without labelling
    unconverged cases as settled. Interval-average flows use transported flux.
    """
    if cycles < 2 or steps < 1 or tol <= 0:
        raise ValueError("cycles >= 2, steps >= 1 and tol > 0 are required")
    if convergence not in ("all", "cpu"):
        raise ValueError("convergence must be 'all' or 'cpu'")
    advance = make_advance(substeps, compile)
    y = initial_state(par)
    h = par["T"] / steps
    batch, samples = y.shape[0], steps + 1

    trace = torch.empty(batch, samples, 30, dtype=y.dtype, device=y.device)
    output = torch.zeros_like(trace)
    previous = torch.zeros(batch, samples, 20, dtype=y.dtype, device=y.device)
    cpu_columns = [SIGNALS.index(s) for s in ("p_pat", "q_pat", "p_rv", "v_rv")]
    previous_cpu = torch.zeros(batch, steps, 4, dtype=y.dtype, device=y.device)
    mean_flow = torch.empty(batch, steps, 10, dtype=y.dtype, device=y.device)
    settled_mean = torch.zeros_like(mean_flow)
    settled_flux = torch.zeros(batch, 10, dtype=y.dtype, device=y.device)
    done = torch.zeros(batch, dtype=torch.bool, device=y.device)
    accepted = torch.zeros_like(done)
    accepted_all = torch.zeros_like(done)
    accepted_cpu = torch.zeros_like(done)
    stop = None if stop_cycles is None else torch.as_tensor(stop_cycles, device=y.device)
    if stop is not None:
        if stop.shape != (batch,) or not bool(((stop >= 2) & (stop <= cycles) & (stop == stop.round())).all()):
            raise ValueError("stop_cycles must contain one integer in [2, cycles] per case")
    residual = torch.full((batch,), float("inf"), dtype=y.dtype, device=y.device)
    residual_all = residual.clone()
    residual_cpu = residual.clone()
    used_cycles = torch.full((batch,), cycles, dtype=torch.int64, device=y.device)
    worst = residual
    flux = torch.zeros(batch, 10, dtype=y.dtype, device=y.device)
    k = torch.zeros(1, dtype=torch.int64, device=y.device)
    step = make_step(advance, par, h, y, k, trace, mean_flow, flux, graph=compile and y.is_cuda)

    for cycle in range(cycles):
        flux.zero_()
        k.zero_()
        for _ in range(steps):
            step()
        trace[:, steps] = torch.cat((y[:, :10],) + equations(steps * h, y, par)[1:], dim=1)

        state = trace[:, :, :20]                           # volumes and pressures
        if cycle:
            all_worst = repetition_residual(state, previous)
            cpu_worst = repetition_residual(trace[:, :-1, cpu_columns], previous_cpu)
            finite = torch.isfinite(trace).all(dim=(1, 2)) & torch.isfinite(mean_flow).all(dim=(1, 2))
            all_ok = (all_worst <= tol) & finite
            cpu_ok = (cpu_worst <= tol) & finite & (cycle >= 2)
            worst = all_worst if convergence == "all" else cpu_worst
            policy_ok = all_ok if convergence == "all" else cpu_ok
            fresh = ((stop == cycle + 1) if stop is not None else policy_ok) & ~done
            # Export the final attempted cycle of every nonconverged case too.
            if cycle == cycles - 1:
                fresh = fresh | ~done
            output = torch.where(fresh[:, None, None], trace, output)
            settled_mean = torch.where(fresh[:, None, None], mean_flow, settled_mean)
            settled_flux = torch.where(fresh[:, None], flux, settled_flux)
            residual = torch.where(fresh, worst, residual)
            residual_all = torch.where(fresh, all_worst, residual_all)
            residual_cpu = torch.where(fresh, cpu_worst, residual_cpu)
            accepted = torch.where(fresh, policy_ok, accepted)
            accepted_all = torch.where(fresh, all_ok, accepted_all)
            accepted_cpu = torch.where(fresh, cpu_ok, accepted_cpu)
            used_cycles = torch.where(fresh, cycle + 1, used_cycles)
            done = done | fresh
            if bool(done.all()):
                break
        previous.copy_(state)
        previous_cpu.copy_(trace[:, :-1, cpu_columns])

    return {"signals": output,
            "mean_flows": settled_mean,
            "flow_integral": settled_flux,
            "converged": accepted,
            "converged_all": accepted_all, "converged_cpu": accepted_cpu,
            "residual": residual, "residual_all": residual_all, "residual_cpu": residual_cpu,
            "cycles": used_cycles,
            "valid": torch.isfinite(output).all(dim=(1, 2)) & torch.isfinite(settled_mean).all(dim=(1, 2)),
            "T": par["T"][:, 0], "steps": steps}


def summarise(result, waveforms=WAVEFORMS, points=100, profile="standard"):
    """Shared CPU/GPU output processing; instantaneous and mean flows are distinct."""
    try:
        from .outputs import summarise as shared_summary
    except ImportError:
        from outputs import summarise as shared_summary
    return shared_summary(result, waveforms=waveforms, points=points, profile=profile)


def physiological(results, ranges):
    """True for each case whose waveforms stay within ``ranges``.

    ``ranges`` maps (waveform column prefix, "min" or "max") to (low, high),
    e.g. {("lv_v", "max"): (18.0, 485.0)}; a case is kept only if that
    statistic of every listed waveform lies within [low, high].
    """
    keep = pd.Series(True, index=results.index)
    for (prefix, statistic), (low, high) in ranges.items():
        wave = results.filter(regex=rf"^{prefix}_\d+$")
        if wave.columns.empty:
            raise ValueError(f"the filter needs the {prefix} waveform: add it to output")
        value = wave.max(axis=1) if statistic == "max" else wave.min(axis=1)
        keep &= value.between(low, high)
    return keep


def waveform_signal(name):
    """The signal behind an output name ("q_mi_mean" -> "q_mi"), or None for a measure."""
    signal = name.removesuffix("_mean")
    return signal if signal in SIGNALS else None


class KSModel:
    """Simulate a table of cases and keep the outputs you ask for.

        ks = KSModel(param_path="KS_param_1024.csv", output=["CO", "EF", "MAP", "v_lv"])
        results = ks.run(device="cuda")
        results.to_csv("KS_output_1024.csv")

    Results follow the CPU reference: its time grid (dt = 0.001 T), output
    definitions (CO from the mitral samples, PCWP as the peak, T = n_c dt) and
    column names (v_lv is written as lv_v_0 ... lv_v_100, p_sat as sat_p_0 ...).

    ``output`` can hold two kinds of name:

    * a measure, one column each: "CO", "EF", "SBP", "PCWP_peak", "converged", ...
    * a signal, giving its waveform over one cycle in ``points + 1`` columns:
      any of SIGNALS ("v_lv", "p_sat", "q_mi", ...), or "q_mi_mean" etc. for
      the interval-mean flow.

    None keeps every measure and the default waveforms.  "converged" is always
    included.  ``available_outputs()`` lists every name.
    """

    def __init__(self, param_path, output=None):
        self.param_path = Path(param_path)
        self.cases = pd.read_csv(self.param_path, index_col="Index")
        if self.cases.empty:
            raise ValueError(f"{self.param_path} has no cases")
        self.output = None if output is None else list(output)

    def available_outputs(self):
        """Every name ``output`` accepts, found from a tiny trial run of the first case."""
        trial = simulate(pack(self.cases.iloc[:1], "cpu"), cycles=2, steps=2, substeps=1, compile=False)
        measures = list(summarise(trial, waveforms=(), points=1, profile="cpu").columns)
        flows = [f"{name}_mean" for name in SIGNALS if name.startswith("q_")]
        return measures + list(SIGNALS) + flows

    def run(self, device="cuda", dtype=torch.float64, cycles=30, substeps=SUBSTEPS,
            tol=1e-4, chunk=16384, points=100):
        """Simulate every case and return one row per case with the requested outputs.

        A case has converged when the CPU reference's four signals (p_pat, q_pat,
        p_rv, v_rv) repeat the previous cycle within ``tol``, after at least 3 cycles.
        """
        if chunk < 1:
            raise ValueError("chunk must be positive")

        # Which outputs, and which waveforms summarise() must resample for them.
        if self.output is None:
            names, waveforms = None, WAVEFORMS
        else:
            available = self.available_outputs()
            unknown = [name for name in self.output if name not in available]
            if unknown:
                raise ValueError(f"unknown output(s) {unknown}; choose from {available}")
            names = self.output + ([] if "converged" in self.output else ["converged"])
            waveforms = list(dict.fromkeys(waveform_signal(n) for n in names if waveform_signal(n)))

        # Intervals per cycle: int(T / dt) with dt = 0.001 T, so 1000 or, when the division rounds down, 999.
        T = self.cases["T"].to_numpy()
        grid = (T / (0.001 * T)).astype(int)

        # Simulate cases that share a grid together, at most ``chunk`` at a time.
        blocks = []
        for intervals in sorted(set(grid)):
            group = self.cases[grid == intervals]
            for start in range(0, len(group), chunk):
                block = group.iloc[start:start + chunk]
                result = simulate(pack(block, device, dtype), cycles, int(intervals), substeps, tol,
                                  convergence="cpu")
                summary = summarise(result, waveforms=waveforms, points=points, profile="cpu")
                blocks.append(summary.set_index(block.index))
        results = pd.concat(blocks).reindex(self.cases.index)
        results.index.name = "Index"

        if names is None:
            return results
        return results[self._columns(names, points)]

    @staticmethod
    def _columns(names, points):
        """The table columns behind each requested name, in the order requested."""
        columns = []
        for name in names:
            if waveform_signal(name) is None:                  # a measure: one column
                columns.append(name)
            else:                                              # a waveform: points + 1 columns
                prefix = CPU_WAVEFORM_NAMES.get(name, name)
                columns += [f"{prefix}_{i}" for i in range(points + 1)]
        return columns
