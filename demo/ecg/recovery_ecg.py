import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchcor as tc
from torchcor.electrophysiology import Monodomain
from torchcor.ionic import TenTusscherPanfilov
from torchcor.electrocardiogram import twelve_lead
from pathlib import Path

# 12-lead ECG without a torso mesh: phi_e is recovered at the 10 electrodes as if the heart sat in an
# infinite, uniform conductor (phie_recovery), and twelve_lead turns the 10 traces into the 12 leads.
# Same heart, pacing and electrodes as demo_ecg.py, which uses a lead field on the torso mesh instead.
# Run demo_download.py first: it prepares the data in ~/torchcor_data/input/ecg.

# Specify the GPU device for running the simulation
tc.set_device("cuda:0")
device = torch.device("cuda:0")
dtype = tc.float64
simulation_time = 600                    # ms, one full beat incl. T wave
dt = 0.01                                # ms
snapshot_interval = 1                    # ms between Vm frames = the ECG's sampling interval

data_dir       = Path.home() / "torchcor_data" / "input" / "ecg"
heart_mesh_dir = data_dir / "heart"
pacing_dir     = data_dir / "pacing"
result_dir     = Path(__file__).resolve().parent / "results"
if not (data_dir / "fields.npz").exists():
    raise SystemExit(f"Data not found in {data_dir} - run demo/ecg/demo_download.py.")
result_dir.mkdir(exist_ok=True)

# =====================================================================
# STEP 1: EP simulation on the heart mesh -> transmembrane potential Vm, as in demo_ecg.py
#   tags: 34 RV wall, 35 LV wall, 36 fast sub-endocardial layer
# =====================================================================
fields = np.load(data_dir / "fields.npz")
ab = torch.from_numpy(fields["ab"])      # apico-basal, 0 apex -> 1 base
tm = torch.from_numpy(fields["tm"])      # transmural,  0 endo -> 1 epi

# IKs larger towards the epicardium and apex, Ito larger towards the epicardium: these
# repolarisation gradients make the T wave concordant with the QRS
gks = 0.392 * (0.8 * (1.5 / 0.8) ** tm) * (1.25 * (0.8 / 1.25) ** ab)
s = torch.clamp((tm - 0.15) / 0.30, 0, 1)
gto = 0.073 + (0.294 - 0.073) * s * s * (3 - 2 * s)

im = TenTusscherPanfilov(cell_type="EPI", dt=dt, dtype=dtype)
default_init = im.initialize

def heterogeneous_init(n_nodes):
    V = default_init(n_nodes)
    idx = im.node_indices.cpu()
    im.GKs = gks[idx].to(device, dtype)
    im.Gto = gto[idx].to(device, dtype)
    return V
im.initialize = heterogeneous_init

simulator = Monodomain(ionic_models=[im], T=simulation_time, dt=dt, dtype=dtype, mass_lumping=True)
simulator.load_mesh(path=heart_mesh_dir)
simulator.add_conductivity([34, 35], il=0.408, it=0.141)
simulator.add_conductivity([36], il=1.5, it=1.5)          # Purkinje-like layer
for name, start in [("LV_septal", 0.0), ("LV_anterior", 0.0), ("RV_septal", 10.0), ("RV_moderator", 10.0)]:
    simulator.add_stimulus(pacing_dir / f"{name}.vtx", start=start, duration=1.0, intensity=100)
Vm = simulator.solve(a_tol=1e-5, r_tol=1e-5, max_iter=100, snapshot_interval=snapshot_interval,
                     verbose=True, result_path=result_dir)          # Vm: (frames, nodes)

# =====================================================================
# STEP 2: the electrode file: a .pts file in um (as openCARP's phie_rec_ptf), in the heart mesh's
#   coordinates, one line per electrode in the order V1-V6, RA, LA, RL, LL. Here the electrodes are
#   the skin nodes demo_download.py chose on the torso (lf_src.vtx); with your own file, skip this.
# =====================================================================
ids = [int(i) for i in (data_dir / "electrodes" / "lf_src.vtx").read_text().split()[2:]]
torso_pts = pd.read_csv(data_dir / "KCL_torso3" / "KCL_torso3.pts", sep=r"\s+", skiprows=1, header=None)
electrode_file = result_dir / "electrodes.pts"
np.savetxt(electrode_file, torso_pts.to_numpy()[ids], fmt="%.3f", header=str(len(ids)), comments="")

# =====================================================================
# STEP 3: phi_e at the electrodes, then the 12 leads
# =====================================================================
# sigma_b: conductivity of the medium around the heart (S/m); every lead scales with 1/sigma_b
phi = simulator.phie_recovery(electrode_file, Vm=Vm, sigma_b=1.0)     # (frames, 10), mV
# dt: time between frames (ms); 0.01-100 Hz filters by default, lowpass/highpass=None to skip
ecg = twelve_lead(phi, dt=snapshot_interval)                          # dict: I, II, ..., V6
np.savez(result_dir / "recovery_ecg.npz", **{k: v.cpu().numpy() for k, v in ecg.items()})

# =====================================================================
# STEP 4: plot in the clinical 3 x 4 layout
# =====================================================================
order = ["I", "aVR", "V1", "V4", "II", "aVL", "V2", "V5", "III", "aVF", "V3", "V6"]
t = np.arange(phi.shape[0]) * snapshot_interval
lim = 1.15 * max(ecg[k].abs().max().item() for k in order)
fig, axes = plt.subplots(3, 4, figsize=(14, 7), sharex=True, sharey=True)
for ax, k in zip(axes.flat, order):
    ax.axhline(0, color="0.6", lw=0.5)
    ax.plot(t, ecg[k].cpu().numpy(), "k", lw=0.9)
    ax.set_title(k, fontweight="bold")
    ax.set_ylim(-lim, lim)
for ax in axes[-1]:
    ax.set_xlabel("time (ms)")
axes[1, 0].set_ylabel("Potential (mV)")
fig.tight_layout()
fig.savefig(result_dir / "recovery_ecg.png", dpi=200)
print(f"Saved 12-lead ECG to {result_dir / 'recovery_ecg.png'}")
