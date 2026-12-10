"""Pre-pacing an ionic model before a monodomain simulation of the atrium.

A cell model's published initial state is not steady at a given heart rate: its
calcium stores and ion concentrations take tens of beats to settle, and the
first beats of a simulation started from it are not the ones the model would
show at that rate.  Pre-pacing paces one cell of the model at the simulation's
rate until it settles; the tissue then starts every cell from that state.

    1. pace one cell of the Courtemanche model at the simulation's cycle length;
    2. run the monodomain atrium with that model, at the same cycle length: every
       cell starts from the paced state.
"""
from pathlib import Path

import torchcor as tc
from torchcor.electrophysiology import Monodomain, PrePace
from torchcor.ionic import CourtemancheRamirezNattel

tc.set_device("cuda:0")
dtype = tc.float32
dt = 0.01                       # ms
cycle_length = 600.0            # ms, 100 beats per minute
beats = 3                       # simulated beats
simulation_time = beats * cycle_length

# 1. Pace one cell of the model to steady state.
im = CourtemancheRamirezNattel(dt, dtype=dtype)
pacer = PrePace(cycle_length=cycle_length,   # ms between stimuli: the simulation's rate
                beats=50,                    # beats paced
                stimulus=60.0,               # stimulus strength, mV/ms (uA/uF)
                duration=1.0,                # stimulus length, ms, at the start of each cycle
                contraction_beats=3,         # final beats with a contraction model, if one is given
                calcium=None)                # calcium reader, for a model without calcium()
pacer(im)                                       # im.state_values now hold the paced state
for beat, peak, diastolic in pacer.history[:: 10] + pacer.history[-1:]:
    print(f"pacing beat {beat:3d}: calcium {diastolic:.3f} - {peak:.3f} uM")
pacer.save_state("courtemanche_600ms.pt", im)    # reusable: PrePace.load_state(path, model)

# 2. The atrium, paced at the same cycle length, starting from the paced state.
case_name = "Case_18"
mesh_dir = Path.home() / "torchcor_data" / "input" / "ep" / "atrium"
simulator = Monodomain(ionic_models=[im], T=simulation_time, dt=dt, dtype=dtype)
simulator.load_mesh(path=mesh_dir, unit_conversion=1000)
simulator.add_conductivity(region_ids=[1, 2, 3, 4, 5, 6], il=0.3, it=0.06, el=None, et=None)
simulator.add_stimulus(f"{mesh_dir}/{case_name}.vtx", start=0.0, duration=2.0, intensity=50,
                       period=cycle_length, count=beats)

snapshot_interval = 1
Vm = simulator.solve(a_tol=1e-5, r_tol=1e-5, max_iter=100, snapshot_interval=snapshot_interval,
                     verbose=False, result_path="./prepace_atrium")

# Activation and repolarisation of the first beat.
first = Vm[: int(cycle_length / snapshot_interval)]
ATs = simulator.compute_activation_map(Vm=first, snapshot_interval=snapshot_interval, threshold=-10)
RTs = simulator.compute_repolarization_map(Vm=first, search_after=ATs,
                                           snapshot_interval=snapshot_interval, threshold=-70)
print(f"activation {ATs.min().item():.1f}-{ATs.max().item():.1f} ms, "
      f"repolarisation {RTs.min().item():.1f}-{RTs.max().item():.1f} ms")
