import torch
import torchcor as tc
from torchcor.electrophysiology import PseudoBidomain
from torchcor.ionic import TenTusscherPanfilov
from pathlib import Path

# The pseudo-bidomain model: Vm from the monodomain equation with the harmonic mean of the
# intra- and extracellular conductivities, and phi_e from the bidomain's elliptic equation,
# solved only at the saved frames. It is much cheaper than the bidomain model, but phi_e does
# not act back on Vm: no bath loading, and no extracellular stimulation of the tissue.

# Specify the GPU device for running the simulation
tc.set_device("cuda:0")
dtype = tc.float32
# The total simulation duration (ms)
simulation_time = 500
dt = 0.01

mesh_dir = Path.home() / "torchcor_data" / "input" / "ep" / "ventricle"
# The ionic model: TenTusscherPanfilov (endocardial cells) on the biventricle
im = TenTusscherPanfilov(cell_type="ENDO", dt=dt, dtype=dtype)
# 1. Initialise the PseudoBidomain model (the arguments of the Monodomain model)
simulator = PseudoBidomain(ionic_models=[im], T=simulation_time, dt=dt, dtype=dtype)
# 2. Load in the mesh files (.pts .elem .lon)
simulator.load_mesh(path=mesh_dir)
# 3. Specify the intracellular (il, it) and extracellular (el, et) conductivities
#    along and across the fibres for each region (S/m); the pseudo-bidomain model needs all four
simulator.add_conductivity([34, 35], il=0.5272, it=0.2076, el=1.0732, et=0.4227)
simulator.add_conductivity([44, 45, 46], il=0.9074, it=0.3332, el=0.9074, et=0.3332)
# 4. Specify the locations where transmembrane stimulation is applied (uA/cm^2)
simulator.add_stimulus(mesh_dir / "LV_sf.vtx", start=0.0, duration=1.0, intensity=100)
simulator.add_stimulus(mesh_dir / "LV_pf.vtx", start=0.0, duration=1.0, intensity=100)
simulator.add_stimulus(mesh_dir / "LV_af.vtx", start=0.0, duration=1.0, intensity=100)
simulator.add_stimulus(mesh_dir / "RV_sf.vtx", start=5.0, duration=1.0, intensity=100)
simulator.add_stimulus(mesh_dir / "RV_mod.vtx", start=5.0, duration=1.0, intensity=100)
# The extracellular space can also be given electrodes as .vtx files; they act on phi_e only:
#   simulator.add_ground("ground.vtx")                                    # phi_e = 0 mV
#   simulator.add_extracellular_stimulus("electrode.vtx", start=..., duration=..., intensity=...)  # uA/cm^3
#   simulator.add_extracellular_potential("electrode.vtx", start=..., duration=..., strength=...)  # mV
# Without a ground, phi_e has zero mean over the mesh.
# A mesh whose elements of some tags are a bath (blood, saline, a torso: no cells) takes
#   simulator.add_bath([tag, ...], conductivity=1.0)                      # S/m
# Vm is then solved for on the tissue only (NaN in the bath) and phi_e everywhere.

# 5. Start the simulation
snapshot_interval = 1
Vm = simulator.solve(a_tol=1e-5,              # absolute tolerance
                     r_tol=1e-5,              # relative tolerance
                     max_iter=100,            # maximum number of iterations for each CG calculation
                     ellip_a_tol=1e-4,        # the same for the extracellular potential's solve,
                     ellip_r_tol=1e-5,        # done once per saved frame
                     ellip_max_iter=500,
                     snapshot_interval=snapshot_interval,     # save the solution every 1 ms
                     verbose=True,
                     result_path="./pseudo_bidomain_biventricle")  # the folder in which the results are saved
# The extracellular potential (mV) at the times of Vm
Phi_e = simulator.Phi_e

# POSTPROCESSING:
ATs = simulator.compute_activation_map(Vm=Vm,
                                       snapshot_interval=snapshot_interval,
                                       threshold=0)
print("ATs: ", ATs.min().item(), ATs.cpu().max().item(), flush=True)
RTs = simulator.compute_repolarization_map(Vm=Vm,
                                           search_after=ATs,
                                           snapshot_interval=snapshot_interval,
                                           threshold=-70)
print("RTs: ", RTs.min().item(), RTs.cpu().max().item(), flush=True)
print("phi_e: ", Phi_e.min().item(), Phi_e.max().item(), flush=True)

# phi_e at a node is its unipolar electrogram: at the last node to activate, its
# steepest downstroke marks the arrival of the wavefront
node = int(torch.nan_to_num(ATs, nan=-1.0).argmax())
electrogram = Phi_e[:, node]
downstroke = int((electrogram[1:] - electrogram[:-1]).argmin()) * snapshot_interval
print(f"node {node}: activation at {ATs[node].item():.0f} ms, electrogram downstroke "
      f"between {downstroke} and {downstroke + snapshot_interval} ms", flush=True)
