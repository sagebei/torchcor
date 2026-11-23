"""
12-lead ECG from a publicly available CT-based heart-torso model
=================================================================

The data are the KCL whole-torso model 3 (Zenodo 10.5281/zenodo.7253863,
CC-BY-4.0), prepared in ~/torchcor_data/input/ecg (heart mesh, pacing sites,
electrodes, apico-basal / transmural fields); demo_download.py makes them.

  1. Monodomain EP (ten Tusscher-Panfilov 2006) on the ventricles, with
     transmural and apico-basal heterogeneity of the repolarising currents.
  2. Lead-field (reciprocity) ECG on the full heart-torso volume conductor.
  3. 12-lead ECG plot -> results/demo_ecg.png

The ventricles are the only electrically active tissue, so the ECG has a
QRS complex and a T wave but no P wave.  One beat is simulated.

Run from anywhere:  python demo/ecg/demo_ecg.py
"""
from pathlib import Path

import numpy as np
import torch
import torchcor as tc
from torchcor.electrophysiology import Monodomain
from torchcor.ionic import TenTusscherPanfilov
from torchcor.electrocardiogram import LeadField

# Specify the GPU device for running the simulation
tc.set_device("cuda:0")
device = torch.device("cuda:0")
dtype = tc.float64
simulation_time = 600                    # ms, one full beat incl. T wave
dt = 0.01                                # ms

# Data in ~/torchcor_data/input/ecg, as demo_download.py prepares them
data_dir       = Path.home() / "torchcor_data" / "input" / "ecg"
torso_mesh_dir = data_dir / "KCL_torso3"           # full heart-torso mesh
heart_mesh_dir = data_dir / "heart"                # ventricles, torso node order
pacing_dir     = data_dir / "pacing"
electrode_file = data_dir / "electrodes" / "lf_src.vtx"
result_dir     = Path(__file__).resolve().parent / "results"
if not (data_dir / "fields.npz").exists():
    raise SystemExit(f"Data not found in {data_dir} - run demo/ecg/demo_download.py.")
result_dir.mkdir(exist_ok=True)

# =====================================================================
# STEP 1: EP simulation on the heart mesh -> transmembrane potential Vm
#   tags: 34 RV wall, 35 LV wall, 36 fast sub-endocardial layer
# =====================================================================
fields = np.load(data_dir / "fields.npz")
ab = torch.from_numpy(fields["ab"])      # apico-basal, 0 apex -> 1 base
tm = torch.from_numpy(fields["tm"])      # transmural,  0 endo -> 1 epi

# IKs larger towards the epicardium and apex -> shorter APD there.  These
# repolarisation gradients make the T wave concordant with the QRS.
gks = 0.392 * (0.8 * (1.5 / 0.8) ** tm) * (1.25 * (0.8 / 1.25) ** ab)
s = torch.clamp((tm - 0.15) / 0.30, 0, 1)
gto = 0.073 + (0.294 - 0.073) * s * s * (3 - 2 * s)  # ENDO -> EPI Ito (smoothstep)

im = TenTusscherPanfilov(cell_type="EPI", dt=dt, dtype=dtype)
default_init = im.initialize

def heterogeneous_init(n_nodes):
    V = default_init(n_nodes)
    idx = im.node_indices.cpu()
    im.GKs = gks[idx].to(device, dtype)
    im.Gto = gto[idx].to(device, dtype)
    return V
im.initialize = heterogeneous_init

simulator = Monodomain(ionic_models=[im], T=simulation_time, dt=dt,
                       dtype=dtype, mass_lumping=True)
simulator.load_mesh(path=heart_mesh_dir)
# Monodomain conductivities (S/m) tuned for the ~0.9 mm mesh (~80-100 ms total
# activation); the physiological values conduct far too slowly on it.
simulator.add_conductivity([34, 35], il=0.408, it=0.141)
simulator.add_conductivity([36], il=1.5, it=1.5)          # Purkinje-like layer
for name, start in [("LV_septal", 0.0), ("LV_anterior", 0.0),
                    ("RV_septal", 10.0), ("RV_moderator", 10.0)]:
    simulator.add_stimulus(pacing_dir / f"{name}.vtx",
                           start=start, duration=1.0, intensity=100)
Vm = simulator.solve(a_tol=1e-5, r_tol=1e-5, max_iter=100,
                     snapshot_interval=1, verbose=True,
                     result_path=result_dir).cpu()   # Vm: (T, N_heart)

# Free the EP solver's GPU memory before assembling the lead-field matrices.
del simulator, im
torch.cuda.empty_cache()

# =====================================================================
# STEP 2: Build the lead-field solver on the coupled heart-torso mesh
# =====================================================================
lf = LeadField(torso_mesh_dir, heart_mesh_dir, device=device, dtype=dtype)
# Passive torso / organ conductivities (S/m, isotropic), KCL table
lf.add_torso_conductivity([1, 26, 30, 31, 32, 33], g=0.24725)  # bath (+ ICD hardware)
lf.add_torso_conductivity([2], g=0.117)                         # skin
lf.add_torso_conductivity([3], g=0.05)                          # bone
lf.add_torso_conductivity([4, 5], g=0.1667)                     # kidneys, liver
lf.add_torso_conductivity([6, 7], g=0.1)                        # stomach, spleen
lf.add_torso_conductivity([8], g=0.0714)                        # lungs
lf.add_torso_conductivity([20, 23], g=0.25)                     # atrial walls
lf.add_torso_conductivity([9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
                           21, 22, 24, 25, 27, 28, 29], g=0.6667)  # blood, vessels
# Anisotropic bidomain heart conductivities (intra/extra, S/m)
lf.add_heart_conductivity([34, 35], il=0.174, it=0.019, el=0.625, et=0.236)
lf.build()

# =====================================================================
# STEP 3: Precompute one lead field per electrode, then the 12-lead ECG
# =====================================================================
lf.load_electrodes(electrode_file)   # V1-V6, RA, LA, RL, LL  (RL = reference)
lf.precompute_all()

ecg = lf.compute_12lead(Vm)          # dict: I, II, III, aVR, aVL, aVF, V1..V6
lf.plot_ecg(ecg, filename=result_dir / "demo_ecg.png", dt=1.0)
np.savez(result_dir / "ecg.npz", **{k: v.cpu().numpy() for k, v in ecg.items()})
print(f"Saved 12-lead ECG to {result_dir / 'demo_ecg.png'}")
