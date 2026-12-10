"""Output definitions shared by GPU simulations and CPU reference traces.

Instantaneous flows and interval-average flows are exported separately. CPU
reference valve integrals are recovered from mass balance and smooth vessel
flows, avoiding quadrature of sharply opening/closing valve samples.
"""
import numpy as np
import pandas as pd

#: Waveform column prefixes of the CPU reference output (profile="cpu").
CPU_WAVEFORM_NAMES = {"v_lv": "lv_v", "v_rv": "rv_v", "v_la": "la_v", "v_ra": "ra_v",
                      "p_sat": "sat_p", "q_sat": "sat_q", "q_mi": "lv_qi"}


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def mean_flows_from_trace(trace, period):
    """Recover interval means using vessel quadrature and valve mass balance.

    This is a second-order reference quadrature, not an exact LSODA flux
    integral. In particular it avoids differentiating rounded pressure data.
    """
    trace = _numpy(trace)
    h = _numpy(period).reshape(-1, 1) / (trace.shape[1] - 1)
    flows = (trace[:, :-1, 20:] + trace[:, 1:, 20:]) / 2
    dv = np.diff(trace[:, :, :10], axis=1) / h[:, :, None]
    flows[:, :, 0] = dv[:, :, 1] + flows[:, :, 1]    # aortic valve / aortic sinus
    flows[:, :, 4] = flows[:, :, 3] - dv[:, :, 4]    # tricuspid valve / right atrium
    flows[:, :, 5] = dv[:, :, 6] + flows[:, :, 6]    # pulmonary valve / pulmonary sinus
    flows[:, :, 9] = flows[:, :, 8] - dv[:, :, 9]    # mitral valve / left atrium
    return flows


def result_from_trace(trace, period, mean_flows=None, flow_integral=None, **metadata):
    """Adapt a CPU last-cycle trace to the same summary used by the GPU."""
    trace, period = _numpy(trace), _numpy(period)
    steps = trace.shape[1] - 1
    means = mean_flows_from_trace(trace, period) if mean_flows is None else _numpy(mean_flows)
    integral = means.sum(axis=1) * (period / steps)[:, None] if flow_integral is None else _numpy(flow_integral)
    return {"signals": trace, "T": period, "steps": steps, "mean_flows": means,
            "flow_integral": integral, **metadata}


def _interpolate(signal, positions):
    positions = np.clip(positions, 0, signal.shape[1] - 1)
    low = np.floor(positions).astype(int)
    high = np.minimum(low + 1, signal.shape[1] - 1)
    fraction = positions - low
    return signal[:, low] * (1 - fraction) + signal[:, high] * fraction


def summarise(result, waveforms=("v_lv", "p_sat", "q_sat", "q_mi"), points=100,
              profile="standard"):
    """Standard physical outputs, or outputs compatible with the CPU reference (profile="cpu").

    Both profiles export q_*_mean waveforms on evenly spaced interval
    midpoints, spanning phase 0.5/steps to 1-0.5/steps. q_* columns are
    instantaneous flows. PCWP_mean and PCWP_peak are explicit.
    """
    try:
        from .KSModel import SIGNALS, OUTFLOWS
    except ImportError:
        from KSModel import SIGNALS, OUTFLOWS
    if profile not in ("standard", "cpu") or points < 1:
        raise ValueError("profile must be 'standard' or 'cpu', and points > 0")
    trace = _numpy(result["signals"])
    period = _numpy(result["T"])
    steps = int(result["steps"])
    if trace.shape[1:] != (steps + 1, 30) or period.shape != (len(trace),):
        raise ValueError("Trace shape and period do not match the output grid")
    at = lambda name: trace[:, :, SIGNALS.index(name)]
    mean = lambda values: (values[:, :-1] + values[:, 1:]).sum(axis=1) / (2 * steps)
    means = _numpy(result["mean_flows"]) if "mean_flows" in result else mean_flows_from_trace(trace, period)
    flux = _numpy(result["flow_integral"])
    if means.shape != (len(trace), steps, 10) or flux.shape != (len(trace), 10):
        raise ValueError("Flow means and integrals must match the trace grid")
    v_lv, v_rv, p_sat = at("v_lv"), at("v_rv"), at("p_sat")
    window = slice(1, None) if profile == "cpu" else slice(None)
    edv, esv = v_lv[:, window].max(axis=1), v_lv[:, window].min(axis=1)
    pcwp_mean, pcwp_peak = mean(at("p_pvn")), at("p_pvn")[:, window].max(axis=1)
    ao_co = flux[:, OUTFLOWS.index("ao")] / period * 0.06
    mi_co = flux[:, OUTFLOWS.index("mi")] / period * 0.06
    # The CPU reference's CO is the mitral inflow summed over the cycle's samples
    # with dt = 0.001 T, i.e. CO_mitral scaled by steps * 0.001 (0.999 on
    # 999-interval grids).  It is taken here from the transported mitral volume
    # rather than the samples: near closure, valve samples can catch the valve
    # shut and run up to 1.5 % low against a tight LSODA solve, while this form
    # stays within 0.1 %.
    legacy_co = mi_co * steps * 0.001
    table = {
        "CO": legacy_co if profile == "cpu" else ao_co,
        "CO_aortic": ao_co, "CO_mitral": mi_co,
        "EF": (edv - esv) / edv, "EDV": edv, "ESV": esv, "SV": edv - esv,
        "SBP": p_sat.max(axis=1), "DBP": p_sat.min(axis=1), "MAP": mean(p_sat),
        "mPAP": mean(at("p_pat")),
        "PCWP": pcwp_peak if profile == "cpu" else pcwp_mean,
        "PCWP_mean": pcwp_mean, "PCWP_peak": pcwp_peak,
        "RVEF": 1 - v_rv.min(axis=1) / v_rv.max(axis=1),
        "T": period * (steps + 1) * 0.001 if profile == "cpu" else period,
        "T_physical": period, "HR": 60 / period,
        "flow_mean_dt": period / steps,
        "flow_mean_phase_start": np.full(len(trace), 0.5 / steps),
        "flow_mean_phase_end": np.full(len(trace), 1 - 0.5 / steps),
    }
    if profile == "cpu":
        table["dt"] = table["T"] / points
    for name in ("converged", "converged_all", "converged_cpu", "valid", "residual",
                 "residual_all", "residual_cpu", "cycles"):
        if name in result:
            table[name] = _numpy(result[name])
    grid = np.linspace(0, steps + 1 if profile == "cpu" else steps, points + 1)
    for name in waveforms:
        prefix = CPU_WAVEFORM_NAMES.get(name, name) if profile == "cpu" else name
        wave = _interpolate(at(name), grid)
        table.update({f"{prefix}_{i}": wave[:, i] for i in range(points + 1)})
    midpoint_grid = np.linspace(0, steps - 1, points + 1)
    for name in waveforms:
        if name.startswith("q_"):
            wave = _interpolate(means[:, :, OUTFLOWS.index(name[2:])], midpoint_grid)
            table.update({f"{name}_mean_{i}": wave[:, i] for i in range(points + 1)})
    return pd.DataFrame(table)
