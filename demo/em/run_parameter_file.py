"""Reproduce one HCM3 electromechanics run: five beats of the four-chamber heart.

    python run_parameter_file.py --case N [--device cuda:0] [--ms 4165]

Every case-specific input is read from the combination's parameter file
data/HCM3/HCM3_cycle/cycle_<N>/parameters.par, its pre-paced cell states and
its circulation options cvs_options.json (study.py).  The run, in order:

1. unloading (unload.py), unless RESULTS/unload/<N> already holds it;
2. the heart on the unloaded geometry, inflated to the start pressures
   cavities[*].p0_cav, and the pericardium put at rest there (heart_model.py);
3. CircAdapt 2015 coupled through the four cavity volumes;
4. reaction-eikonal activation, ToR-ORd-dynCl ventricles and Courtemanche
   atria, Land contraction (cells.py);
5. the beats, mechanics every 1 ms (mechDT), recorded by recorder.py and
   compared with the reference run's cavity traces (reference.py).

Conventions the parameter file sets: the active stress is Ta/lambda along the
fibre (active_stress_mode 5) and Guccione sees the full Green strain
(mech_vol_split_aniso 0).  Land is given the stretch rate only once the
Newton schedule takes two iterations per step (mech_lambda_upd 2): with one,
the rate passed is exactly zero, and the schedule takes one until circulation
beat newton_num_init_beats[0] begins, at SA_t0 + newton_num_init_beats[0] x SA_CL.

The circulation runs on the heart's clock.  The reference run advanced it at
twice the heart's time (its cavity files show volume change = 1.999 x recorded
flow x dt), which equals a circulation on the heart's clock with a quarter of
the blood density and twice the peripheral reference flow; its cavity traces
are therefore not reproduced exactly.

Writes, under study.RESULTS, em/<N>/: pv.csv every mechanics step,
configuration.json, pressure-volume loops against the reference for every beat
it completed, and the heart surface every 10 ms (vtk/heart.vtk.series).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

from torchcor.hemodynamics import CircAdapt
from torchcor.electromechanics.coupling import ActiveTensionDriver, HeldStretch
from torchcor.electromechanics.heart import (CavityPressures, CoupledCavityPressures,
                                             ElectromechanicsRunner)

from cells import contraction, electrophysiology, saved_stretch
from heart_model import build_heart, cavity_mechanics, load_to_start, update_pericardium
from recorder import Recorder
from reference import cavity_trace
from study import CHAMBERS, EM_OUT, UNLOAD_OUT, case_inputs, circadapt_parameters
from unload import unload_case

INTERVAL = 1.0                                    # ms between mechanics solves (mechDT)


def schedule(cycle, duration):
    """``next_solve(t)``: mechanics every INTERVAL, never across a beat boundary or the end."""
    def next_solve(t):
        next_beat = (np.floor((t + 1e-9) / cycle) + 1) * cycle
        return min(t + INTERVAL, next_beat, duration)
    return next_solve


def options():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", type=int, default=1267)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ms", type=float, default=None, help="duration; default: tend")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--chunk-size", type=int, default=32768)
    parser.add_argument("--volume-tolerance", type=float, default=0.001,
                        help="coupling tolerance in mL")
    parser.add_argument("--coupling", choices=("schur", "staggered"), default="schur",
                        help="schur: displacement and cavity pressures in one Newton solve "
                             "(Augustin et al. 2021); staggered: an outer pressure "
                             "iteration around whole mechanics solves")
    return parser.parse_args()


def write_configuration(output, args, inputs, duration, device, start, theirs, ep):
    (output / "configuration.json").write_text(json.dumps({
        "case": args.case, "unloaded_geometry": str(UNLOAD_OUT / str(args.case)),
        "duration_ms": duration, "device": str(device),
        "volume_tolerance_ml": args.volume_tolerance, "coupling": args.coupling,
        "command": [sys.executable, *sys.argv],
        "clock_ms": vars(inputs.clock), "start_pressure_mmHg": inputs.start,
        "start_volume_ml": start.tolist(), "reference_start_volume_ml": theirs,
        "velocities_mm_per_ms": inputs.velocities, "passive_tags": inputs.passive,
        "stimuli": inputs.stimuli, "springs_kPa_per_um": inputs.springs,
        "ionic_node_counts": [im.node_indices.numel() for im in ep.ionic_models],
        "conventions": ["active stress Ta/lambda (active_stress_mode 5)",
                        "Guccione on the full Green strain (mech_vol_split_aniso 0)",
                        f"Land without stretch rate until {inputs.clock.land_rate_on:g} ms, "
                        "with it afterwards (the Newton schedule)",
                        "circulation on the heart's clock",
                        "pericardium at rest at the loaded shape, then a follower pressure "
                        "k s (u.n) a/A (nspring_update 1)"],
    }, indent=2) + "\n")


def main():
    args = options()
    inputs = case_inputs(args.case)
    duration = inputs.clock.tend if args.ms is None else args.ms
    device = torch.device(args.device)
    output = args.out or EM_OUT / str(args.case)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")

    # 1. Unloading, once per case.
    if not (UNLOAD_OUT / str(args.case) / "unloaded.pts").exists():
        unload_case(args.case, device)
    t0 = time.time()

    # 2. The heart on its unloaded geometry, inflated to the start pressures,
    #    the pericardium put at rest there, and its mechanics in time.
    heart = build_heart(inputs, device, args.chunk_size)
    load_to_start(heart, inputs.start)
    update_pericardium(heart)
    cavity = cavity_mechanics(heart, inputs.par)
    start = cavity.volumes()
    theirs = [float(cavity_trace(inputs.run, c)["Volume"].iloc[0]) for c in CHAMBERS]
    print(f"combination {args.case}: {heart.mesh.n_points} nodes, {heart.mesh.n_cells} tets on "
          f"{device}; loaded in {time.time() - t0:.0f} s to "
          + ", ".join(f"{c.upper()} {v:.1f}" for c, v in zip(CHAMBERS, start))
          + " mL  (reference at t = 0: " + ", ".join(f"{c.upper()} {v:.1f}"
                                                     for c, v in zip(CHAMBERS, theirs)) + ")",
          flush=True)

    # 3. The circulation, from the case's own CircAdapt input.
    circulation = CircAdapt(circadapt_parameters(inputs.run / "cvs_options.json"), volumes=start)
    coupling = CoupledCavityPressures if args.coupling == "schur" else CavityPressures
    pressures = coupling(circulation, np.array([inputs.start[c] for c in CHAMBERS]),
                         start, np.eye(4), tol=args.volume_tolerance)

    # 4. Activation, cells and contraction from the saved states.
    ep, has_cells = electrophysiology(heart, inputs, duration, output / "mesh", device)
    land = contraction(inputs.regions, ep, device, heart.mesh.dtype, velocity=False)
    driver = ActiveTensionDriver(land, stretch=HeldStretch(ep.n_nodes, device=device,
                                                           dtype=heart.mesh.dtype))

    # 5. The beats.
    recorder = Recorder(output, inputs, heart, cavity, pressures, circulation, driver, t0)
    runner = ElectromechanicsRunner(
        driver, cavity, pressures, schedule(inputs.clock.cycle, duration),
        circulation_time=1e-3, active_nodes=has_cells,       # ms -> s, the heart's clock
        preconditioner=heart.preconditioner, after_mechanics=recorder.after_mechanics,
        after_step=recorder.after_step, log=lambda message: print(message, flush=True))
    runner.start(saved_stretch(inputs.regions, ep, device, heart.mesh.dtype), INTERVAL)
    write_configuration(output, args, inputs, duration, device, start, theirs, ep)
    recorder.row(0.0, 0, True)
    try:
        ep.solve(on_step=runner, record=False, verbose=False)
    finally:
        recorder.finish()
    print(f"done in {(time.time() - t0) / 3600:.1f} h; results in {output}")





if __name__ == "__main__":
    main()
