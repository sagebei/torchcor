<p align="center">
  <img src="docs/logo.png" alt="TorchCor logo" width="130" />
</p>

<p align="center">
  <strong>GPU-accelerated cardiac multiphysics simulations with TorchCor 2.0</strong><br />
  Electrophysiology · Twelve-lead ECG · Nonlinear mechanics · Electromechanics
</p>

<p align="center">
  <a href="https://torchcor.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/docs-Read_the_Docs-2980B9?logo=readthedocs&logoColor=white" alt="Documentation" /></a>
  <a href="https://pypi.org/project/torchcor/"><img src="https://img.shields.io/badge/PyPI-torchcor-3775A9?logo=pypi&logoColor=white" alt="Install TorchCor from PyPI" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11 or later" />
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-GPU_computing-EE4C2C?logo=pytorch&logoColor=white" alt="Built on PyTorch" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748B" alt="MIT license" /></a>
</p>

<p align="center">
  <a href="#installation">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#electromechanics">Electromechanics</a> ·
  <a href="#examples-and-verification">Examples</a> ·
  <a href="#citation">Cite</a> ·
  <a href="https://github.com/sagebei/torchcor/issues">Get help</a>
</p>

**TorchCor 2.0 is a PyTorch finite element framework for cardiac simulation on GPUs.** Simulate electrical propagation, compute twelve-lead ECGs, study passive and active tissue deformation, and couple excitation to pumping through a closed circulation.

The first release focused on monodomain electrophysiology. **TorchCor 2.0 adds nonlinear mechanics and electromechanical coupling, alongside ECG computation and reaction–eikonal excitation.** Use the electrical and mechanical models independently or combine them, with pacing, tissue properties and loading specified in Python.

## What you can simulate

| Explore | What you can compute |
| :--- | :--- |
| **[Electrophysiology](#electrophysiology)** | Voltage propagation, activation and repolarization maps using monodomain or reaction–eikonal models. |
| **[Twelve-lead ECG](#twelve-lead-ecg)** | Standard limb and precordial leads from myocardial voltages and a heart–torso conductor model. |
| **[Mechanics](#mechanics)** | Passive and active tissue deformation under prescribed loads, with quasistatic or dynamic equations. |
| **[Electromechanics](#electromechanics)** | Calcium-driven contraction and coupled chamber pressure–volume responses under circulatory loading. |

## Installation

Use **Python 3.11 or later** for the full set of modules. We recommend installing in a virtual environment. For NVIDIA GPU execution, first install a CUDA-enabled build using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

### Install from PyPI

TorchCor is available on [PyPI](https://pypi.org/project/torchcor/):

```bash
pip install torchcor
```

<details>
<summary><strong>Install from source and run repository examples</strong></summary>

Use a source checkout to work on the library or run the repository examples.

**1. Clone the repository and create an environment.**

```bash
git clone https://github.com/sagebei/torchcor.git
cd torchcor
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**2. Install PyTorch, then TorchCor.**

Install a PyTorch build compatible with your GPU and driver in the new environment using the selector above. Then install the checkout and its remaining dependencies:

```bash
python -m pip install -e .
```

</details>

### Check GPU access

```python
import torch
import torchcor as tc

assert torch.cuda.is_available(), "CUDA is not available to PyTorch; check your installation."
tc.set_device("cuda:0")
print(torch.cuda.get_device_name(0))
```

Package dependencies are listed in [`pyproject.toml`](pyproject.toml).

## Quickstart

Choose a starting point: [electrophysiology](#electrophysiology) on an anatomical mesh, [ECG](#twelve-lead-ecg) on a matched heart–torso geometry, or [mechanics](#mechanics) with a generated mesh and **no dataset download**.

### Electrophysiology

Simulate **500 ms of ventricular excitation** and save the voltage history and activation map. The example combines a ten Tusscher–Panfilov ionic model with regional conductivities and five pacing sites.

**Inputs:** Download the [example ventricular mesh](https://drive.google.com/drive/folders/1_lWTNaTni4GElSSS8tdc8YmbwOZ4PcaK?usp=drive_link). Set `mesh_dir` to the folder containing its `.pts`, `.elem`, `.lon` and pacing `.vtx` files. The region labels and pacing filenames below belong to this mesh; adapt them for other geometries.

```python
from pathlib import Path

import torchcor as tc
from torchcor.electrophysiology import Monodomain
from torchcor.ionic import TenTusscherPanfilov

tc.set_device("cuda:0")
mesh_dir = Path("data/ventricle/Case_1")  # Set this to your downloaded mesh.
dt = 0.01  # ms

cell = TenTusscherPanfilov(cell_type="ENDO", dt=dt, dtype=tc.float32)
simulation = Monodomain(ionic_models=[cell], T=500, dt=dt, dtype=tc.float32)
simulation.load_mesh(mesh_dir)
simulation.add_conductivity([34, 35], il=0.5272, it=0.2076, el=1.0732, et=0.4227)
simulation.add_conductivity([44, 45, 46], il=0.9074, it=0.3332, el=0.9074, et=0.3332)

for site, start in [("LV_sf", 0), ("LV_pf", 0), ("LV_af", 0),
                    ("RV_sf", 5), ("RV_mod", 5)]:
    simulation.add_stimulus(
        mesh_dir / f"{site}.vtx", start=start, duration=1, intensity=100,
    )

Vm = simulation.solve(
    a_tol=1e-5, r_tol=1e-5, max_iter=100,
    snapshot_interval=1, result_path="results/ventricle",
)
simulation.save_vm(Vm)
activation = simulation.compute_activation_map(
    Vm=Vm, snapshot_interval=1, threshold=0, interpolate=True, save=True,
)
```

**Output:** `results/ventricle/Vm.pt` stores the transmembrane voltage history with shape `(saved times, mesh nodes)`. `ATs.pt` stores the threshold-based activation map. Continue with the [monodomain tutorial](docs/tutorials/monodomain.rst) or explore [reaction–eikonal excitation](docs/tutorials/reaction_eikonal.rst).

### Twelve-lead ECG

Compute the standard twelve leads from voltage histories on a **matched heart–torso model**. Reciprocal lead fields are precomputed for a fixed geometry and electrode arrangement, then reused to evaluate ECG samples without solving the torso problem at every time point.

**Inputs:** The [complete ECG example](demo/ecg/demo_ecg.py) uses the public KCL whole-torso model 3 ([Zenodo](https://doi.org/10.5281/zenodo.7253863), CC-BY-4.0). Download and prepare it once with [`demo_download.py`](demo/ecg/demo_download.py), then run the example, which defines the conductivities and pacing protocol, on a GPU. Voltage samples must use the heart geometry and node ordering associated with the conductor model.

```bash
python demo/ecg/demo_download.py
python demo/ecg/demo_ecg.py
```

**Output:** `demo/ecg/results/demo_ecg.png` shows all twelve leads, and `ecg.npz` in the same folder holds their time series. Inside the example, the `ecg` dictionary holds them. See the [ECG tutorial](docs/tutorials/electrocardiogram.rst) for the lead-field interface.

### Mechanics

This self-contained mechanics example generates a beam, fixes one end and applies pressure to its lower face. It needs **no external mesh or dataset**. Geometry is in **mm** and stress is in **kPa**.

```python
import torch

from torchcor.mechanics import Mechanics
from torchcor.mechanics.boundary import DirichletBC, FollowerPressure
from torchcor.mechanics.material import GuccioneMaterial, IsochoricMaterial, MaterialAxes
from torchcor.mechanics.mesh import StructuredBoxMesh

mesh = StructuredBoxMesh(
    origin=(0, 0, 0), lengths=(10, 1, 1), divisions=(20, 2, 2),
    order=2, device="cuda:0", dtype=torch.float64,
)

material = IsochoricMaterial(GuccioneMaterial(C=2, bf=8, bt=2, bfs=4))
simulation = Mechanics(
    mesh,
    material,
    axes=MaterialAxes(f=(1, 0, 0)),
    boundary=[
        DirichletBC.on_surface(mesh, "x-"),
        FollowerPressure.on_surface(mesh, "z-", pressure=0.004),
    ],
)

displacement = simulation.solve()
simulation.to_vtk("beam.vtu")
print(simulation.report)
```

**Output:** `beam.vtu` contains the mesh and displacement field. Open it in ParaView and apply **Warp By Vector** using `displacement`. The [mechanics guide](torchcor/mechanics/README.md) introduces other materials, boundary conditions and dynamic calculations.

## Electromechanics

TorchCor couples calcium-dependent contraction to finite-strain mechanics and closed-loop circulation. Fibre stretch and stretch rate feed back into active force generation, while chamber pressures and volumes connect tissue deformation to blood transport.

Fast electrical and contraction dynamics advance between mechanical updates. A Schur-complement formulation determines chamber pressures together with displacement, enforcing agreement between geometric cavity volumes and circulatory volume transport.

### Components for coupled simulations

| Component | Available models and interfaces |
| :--- | :--- |
| **Active contraction** | [Land](torchcor/electromechanics/land.py), [HMT](torchcor/electromechanics/hmt.py) and [HNS](torchcor/electromechanics/hns.py) models driven by calcium and fibre stretch. |
| **Tissue coupling** | [Active stress and field transfer](torchcor/electromechanics/coupling.py) between excitation, contraction and mechanics. |
| **Heart–circulation coupling** | [Cavity mechanics, pressure solvers and time integration](torchcor/electromechanics/heart.py). |
| **Circulation** | [CircAdapt vascular model](torchcor/hemodynamics/circadapt.py) and a [Korakianitis–Shi-based circulation](torchcor/hemodynamics/korashi.py), driven by four chamber pressures. |
| **Reference geometry** | [Geometry unloading](torchcor/mechanics/unloading.py) for estimating an unloaded configuration from a pressure-loaded anatomy. |

An anatomical coupled problem requires myocardial geometry, fibre directions, cavity surfaces, mechanical supports, activation settings and circulation parameters.

<details>
<summary><strong>Built-in tissue models and numerical methods</strong></summary>

- **Ionic models:** Courtemanche–Ramirez–Nattel, ten Tusscher–Panfilov, O’Hara–Rudy, ToR–ORd and its dynamic-chloride extension, alongside reduced models including Aliev–Panfilov, Bueno–Orovio and Mitchell–Schaeffer. See [`torchcor/ionic`](torchcor/ionic).
- **Mechanical materials:** Neo-Hookean, Guccione and Holzapfel–Ogden laws, prescribed or calcium-driven active stress, and spatially varying fibre orientations.
- **Mechanical discretization:** tetrahedral and hexahedral finite elements, follower pressure loads, prescribed displacements, elastic or viscous supports, and generalized-α time integration.
- **Solvers:** sparse finite element assembly, Newton–Krylov iterations, Jacobi and block-Jacobi preconditioning, and algebraic multigrid for large mechanical systems.

</details>

## Examples and verification

Run these scripts from the root of a **source checkout**. Anatomical EP and ECG examples require external meshes and configured paths; the Land mechanics examples generate their geometries.

| Task | Starting point |
| :--- | :--- |
| Atrial electrophysiology | [`demo/ep/monodomain_atrium.py`](demo/ep/monodomain_atrium.py) |
| Ventricular electrophysiology | [`demo/ep/monodomain_ventricle.py`](demo/ep/monodomain_ventricle.py) |
| Reaction–eikonal excitation | [`demo/ep/eikonal_atrium.py`](demo/ep/eikonal_atrium.py), [`demo/ep/eikonal_ventricle.py`](demo/ep/eikonal_ventricle.py) |
| Heart–torso ECG | [`demo/ecg/demo_ecg.py`](demo/ecg/demo_ecg.py) |
| Passive and active mechanics | [Land benchmark runners](demo/mechanics/land) |
| Dynamic ventricular mechanics | [Aróstica benchmark runners](demo/mechanics/arostica) |
| Monodomain verification | [Manufactured-solution and propagation checks](verification) |

For example, run the Land pressure-loaded beam benchmark on one mesh:

```bash
python -m demo.mechanics.land.p1 \
  --device cuda:0 --mesh 20 2 2 --out results/land-p1
```

The runner saves numerical results and comparison figures. The [mechanics guide](torchcor/mechanics/README.md) covers the remaining Land and Aróstica cases, including their input requirements. Benchmark comparisons provide specific verification problems; mesh resolution, timestep and convergence tolerances should also be assessed for each new application.

## Citation

If TorchCor contributes to your research, please cite the paper describing the first release and the original publications for the physical models you use:

```bibtex
@article{zhou2026torchcor,
  title   = {TorchCor: High-performance cardiac electrophysiology simulations
             with the finite element method on GPUs},
  author  = {Zhou, Bei and Balmus, Maximilian and Corrado, Cesare and
             Cicci, Ludovica and Qian, Shuang and Niederer, Steven A.},
  journal = {SoftwareX},
  volume  = {33},
  pages   = {102521},
  year    = {2026}
}
```

For reproducibility, also record the TorchCor release or commit, model parameters, mesh, numerical settings and computing hardware used for your results.

## Community and license

TorchCor is developed within the [Cardiac Electro-Mechanics Research Group (CEMRG)](https://www.cemrg.co.uk/) at Imperial College London. For research enquiries, contact [Bei Zhou](mailto:bei.zhou@imperial.ac.uk).

Contributions to physical models, verification cases, tutorials and numerical methods are welcome. [Open an issue](https://github.com/sagebei/torchcor/issues) to discuss an idea, ask a question or report a problem. Submit a pull request with an example that demonstrates the change.

For numerical issues, include a minimal example, relevant solver output, and your Python, PyTorch and GPU configuration. If you use TorchCor in a research project, we would also like to hear about it.

Released under the [MIT License](LICENSE).
