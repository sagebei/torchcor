import torchcor as tc
from torchcor.electrophysiology import Monodomain
from torchcor.ionic import CourtemancheRamirezNattel
from pathlib import Path

# Specify the GPU device to run the simulation on 
tc.set_device("cuda:1")
dtype = tc.float32
# The total simulation duration (ms)
simulation_time = 500
# time interval
dt = 0.01

# The ionic model, e.g. ModifiedMS2v (Mitchell-Schaeffer), CourtemancheRamirezNattel or TenTusscherPanfilov
im = CourtemancheRamirezNattel(dt, dtype=dtype)

case_name = "Case_18"
mesh_dir = Path.home() / "torchcor_data" / "input" / "ep" / "atrium"

# 1. Initialise the Monodomain model
simulator = Monodomain(ionic_models=[im], T=simulation_time, dt=dt, dtype=dtype)
# 2. Load in the mesh files (.pts .elem .lon)
simulator.load_mesh(path=mesh_dir, unit_conversion=1000)
# 3. Specify the conductivity for each region
simulator.add_conductivity(region_ids=[1, 2, 3, 4, 5, 6], il=0.3, it=0.06, el=None, et=None)
# 4. Specify the locations where stimulation is applied
simulator.add_stimulus(f"{mesh_dir}/{case_name}.vtx", 
                       start=0.0, 
                       duration=2.0, 
                       intensity=50)


# 5. Start the simulation
snapshot_interval = 1
Vm = simulator.solve(a_tol=1e-5,              # absolute tolerance
                     r_tol=1e-5,              # relative tolerance
                     max_iter=100,            # maximum number of iterations for each CG calculation
                     snapshot_interval=snapshot_interval,     # save the solution every 1 ms
                     verbose=True,
                     result_path="./monodomain_atrium")  # the folder in which the results are saved

# POSTPROCESSING: 
ATs = simulator.compute_activation_map(Vm=Vm, 
                                       snapshot_interval=snapshot_interval, 
                                       threshold=-10)
print("ATs: ", ATs.min().item(), ATs.cpu().max().item(), flush=True)
RTs = simulator.compute_repolarization_map(Vm=Vm, 
                                           search_after=ATs,
                                           snapshot_interval=snapshot_interval, 
                                           threshold=-70)
print("RTs: ", RTs.min().item(), RTs.cpu().max().item(), flush=True)

# Optional VTK output of every 10th snapshot: simulator.vm_to_vtk(Vm=Vm, step=10)


