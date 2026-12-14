<p align="center">
  <img src="docs/logo_name.png" alt="TorchCor logo" width="166" />
</p>

<p align="center">
  <strong>GPU-Accelerated Finite Element Cardiac Simulations in PyTorch</strong><br />
  Electrophysiology · Twelve-Lead ECG · ElectroMechanics · Hemodynamics
</p>

<p align="center">
  <a href="https://torchcor.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/Docs-Read_the_Docs-2563EB?style=flat&logo=readthedocs&logoColor=white" alt="Documentation" /></a>
  <a href="https://pypi.org/project/torchcor/"><img src="https://img.shields.io/badge/PyPI-torchcor-3775A9?style=flat&logo=pypi&logoColor=white" alt="Install TorchCor from PyPI" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.11 or later" />
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-GPU-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="Built on PyTorch" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat" alt="MIT license" /></a>
</p>

---

**TorchCor 2.0 is a finite element simulation enviroment for cardiac multiphysics on GPU, built on PyTorch.** Simulate electrical propagation, compute twelve-lead ECGs, study passive and active tissue deformation, and couple excitation to pumping through a closed circulation.
 
TorchCor 1.0 focused on monodomain electrophysiology. **TorchCor 2.0 adds nonlinear mechanics and electromechanical coupling, alongside ECG computation and reaction–eikonal excitation.** Use the electrical and mechanical models independently or combine them in Python.
> **⚡ New — [TorchCor Lightning](https://torchcor.org/) Desktop App (Windows · Ubuntu / Linux · macOS)**
>
> Set up, launch, monitor, and interactively explore GPU-accelerated cardiac simulations without command-line boilerplate — locally or over SSH to remote GPU servers. Download it free at **[torchcor.org](https://torchcor.org/)**.

<a id="why-torchcor"></a>

## ✨ Why TorchCor

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>🫀 Full Cardiac Multiphysics</strong><br />
      Couple 10 built-in ionic models,  bidomain & monodomain &amp; reaction–eikonal propagation, lead-field 12-lead ECGs, nonlinear hyperelastic mechanics, active contraction, and closed-loop circulation (<code>CircAdapt</code> &amp; Korakianitis–Shi).
    </td>
    <td width="50%" valign="top">
      <strong>🚀 GPU-Native PyTorch Engine</strong><br />
      Built directly on PyTorch tensor &amp; sparse operations with compiled (torch.compile) ionic solvers — delivering high GPU throughput while staying readable, hackable, and ready for scientific ML pipelines.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>🖥️ Desktop App + Python API</strong><br />
      Work interactively in <a href="https://torchcor.org/"><strong>TorchCor Lightning</strong></a> on Windows, Ubuntu / Linux, or macOS, or script large reproducible parameter studies directly in Python.
    </td>
    <td width="50%" valign="top">
      <strong>✅ Verified Against Benchmarks</strong><br />
      Validated against manufactured solutions, the Land passive &amp; active mechanics benchmarks, and the Aróstica dynamic ventricular benchmarks.
    </td>
  </tr>
</table>

<a id="what-you-can-simulate"></a>

## 🫀 What you can simulate

| Module | What you can compute |
| :--- | :--- |
| **[Electrophysiology](#electrophysiology)** | Voltage propagation, activation and repolarization maps using monodomain or reaction–eikonal models. |
| **[Twelve-lead ECG](#twelve-lead-ecg)** | Standard limb and precordial leads from myocardial voltages and a heart–torso conductor model. |
| **[Mechanics](#mechanics)** | Passive and active tissue deformation under prescribed loads, with quasistatic or dynamic equations. |
| **[Electromechanics](#electromechanics)** | Calcium-driven contraction and coupled chamber pressure–volume responses under circulatory loading. |

<a id="installation"></a>

## 📦 Installation

Use **Python 3.11 or later** in a virtual environment to run TorchCor as a Python library. For NVIDIA GPU execution, first install a CUDA-enabled build using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

### Install from PyPI

TorchCor is available on [PyPI](https://pypi.org/project/torchcor/):

```bash
pip install torchcor
```

<details>
<summary><strong>🔧 Install from source and run repository examples</strong></summary>

Use a source checkout to contribute to the library or run the repository examples.

**1. Clone the repository and create an environment.**

```bash
git clone https://github.com/sagebei/torchcor.git
cd torchcor
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**2. Install PyTorch, then TorchCor.**

Install a PyTorch build compatible with your GPU and driver in the new environment using the selector above, then install TorchCor in editable mode:

```bash
python -m pip install -e .
```

</details>

### Verify GPU access

```python
import torch
import torchcor as tc

assert torch.cuda.is_available(), "CUDA is not available to PyTorch; check your installation."
tc.set_device("cuda:0")
print(torch.cuda.get_device_name(0))
```

Package dependencies are listed in [`pyproject.toml`](pyproject.toml).

<a id="quickstart"></a>

## 🚀 Quickstart

Choose a starting point in the repository or follow the step-by-step tutorials in the [documentation](https://torchcor.readthedocs.io/en/latest/).

<a id="demo-data"></a>

### 📂 Demo data

All input files the demos read (meshes, fibre directions, pacing sites, the heart–torso model and the mechanics benchmark geometries) come in a single archive, [**torchcor_data.zip**](https://github.com/sagebei/torchcor_lightning/releases/download/data-v1.0/torchcor_data.zip) (about 430 MB, 1.4 GB unpacked). Unzip it in your home directory, where the demos look for it:

```bash
cd ~
curl -LO https://github.com/sagebei/torchcor_lightning/releases/download/data-v1.0/torchcor_data.zip
unzip torchcor_data.zip      # creates ~/torchcor_data/input/{ep,ecg,em,mechanics}
```

<a id="electrophysiology"></a>

### ⚡ Electrophysiology

Simulate **500 ms of ventricular excitation** combining a ten Tusscher–Panfilov ionic model with regional conductivities and five pacing sites to compute transmembrane voltage histories (`Vm.pt`) and activation maps (`ATs.pt`).

- **Inputs:** The biventricular mesh (`.pts`, `.elem`, `.lon`) and its five pacing sites (`.vtx`), in `~/torchcor_data/input/ep/ventricle` from the [demo data](#demo-data).
- **Run & learn:** See [`demo/ep/monodomain_ventricle.py`](demo/ep/monodomain_ventricle.py), the [monodomain tutorial](docs/tutorials/monodomain.rst), or [reaction–eikonal excitation](docs/tutorials/reaction_eikonal.rst).

<a id="twelve-lead-ecg"></a>

### 📈 Twelve-lead ECG

Compute the standard twelve leads from voltage histories on a **matched heart–torso model**. Reciprocal lead fields are precomputed once for a fixed geometry and electrode arrangement, then reused across time points.

- **Inputs:** The public KCL whole-torso model 3 ([Zenodo](https://doi.org/10.5281/zenodo.7253863), CC-BY-4.0), prepared for the demo in `~/torchcor_data/input/ecg` from the [demo data](#demo-data).
- **Run & learn:** Run [`demo/ecg/demo_ecg.py`](demo/ecg/demo_ecg.py) to export all twelve leads (`demo_ecg.png` and `ecg.npz`), or see the [ECG tutorial](docs/tutorials/electrocardiogram.rst).

<a id="mechanics"></a>

### 🧱 Mechanics

Simulate passive and active finite-strain deformation (geometry in **mm**, stress in **kPa**) on structured or anatomical meshes. The Land examples build their own meshes, so they run **without any download**; the Aróstica benchmarks read their ellipsoid and biventricle geometries from the [demo data](#demo-data).

- **Run & learn:** Follow the self-contained examples in the [mechanics guide](torchcor/mechanics/README.md) or run the [Land](demo/mechanics/land) and [Aróstica](demo/mechanics/arostica) benchmarks, exporting meshes and displacement fields to `.vtu` for ParaView.

<a id="electromechanics"></a>

### 💓 Electromechanics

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


<a id="examples-and-verification"></a>

## 🧪 Examples & Verification

Run these scripts from the root of a **source checkout**. The anatomical EP, ECG, electromechanics and Aróstica examples read their inputs from the [demo data](#demo-data) in `~/torchcor_data`; the Land mechanics examples generate their geometries.

| Task | Starting point |
| :--- | :--- |
| Atrial electrophysiology | [`demo/ep/monodomain_atrium.py`](demo/ep/monodomain_atrium.py) |
| Ventricular electrophysiology | [`demo/ep/monodomain_ventricle.py`](demo/ep/monodomain_ventricle.py) |
| Reaction–eikonal excitation | [`demo/ep/eikonal_atrium.py`](demo/ep/eikonal_atrium.py), [`demo/ep/eikonal_ventricle.py`](demo/ep/eikonal_ventricle.py) |
| Heart–torso ECG | [`demo/ecg/demo_ecg.py`](demo/ecg/demo_ecg.py) |
| Passive and active mechanics | [Land benchmark runners](demo/mechanics/land) |
| Dynamic ventricular mechanics | [Aróstica benchmark runners](demo/mechanics/arostica) |
| Four-chamber electromechanics | [`demo/em/main.py`](demo/em/main.py) |
| Monodomain verification | [Manufactured-solution and propagation checks](verification) |

For example, run the Land pressure-loaded beam benchmark on one mesh:

```bash
python -m demo.mechanics.land.p1 \
  --device cuda:0 --mesh 20 2 2 --out results/land-p1
```

The runner saves numerical results and comparison figures. The [mechanics guide](torchcor/mechanics/README.md) covers the remaining Land and Aróstica cases, including their input requirements. Benchmark comparisons provide specific verification problems; mesh resolution, timestep and convergence tolerances should also be assessed for each new application.

<a id="citation"></a>

## 📚 Citation

If TorchCor contributes to your research, please consider citing the TorchCor paper(s)

```bibtex
@article{zhou2027torchcor,
  title   = {TorchCor 2.0: GPU-accelerated finite element simulation environment
             for coupled multiscale electrophysiology, biomechanics and haemodynamics},
  author  = {Zhou, Bei and Ashton, Edward and Rodero, Cristobal and Kulkarni, Aditi and
             Cicci, Ludovica and Qian, Shuang and Zhong, Wei and Corrado, Cesare and
             Balmus, Maximilian and Lefebvre, Arthur and Niederer, Steven},
  journal = {arXiv preprint arXiv:2612.17709},
  year    = {2026}
}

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

<a id="community-and-license"></a>

## 🤝 Community & License

TorchCor and [TorchCor Lightning](https://torchcor.org/) are developed within the [Cardiac Electro-Mechanics Research Group (CEMRG)](https://www.cemrg.co.uk/) at Imperial College London. For research enquiries, contact [Bei Zhou](mailto:bei.zhou@imperial.ac.uk).

- 🌐 **Desktop App & Website:** [https://torchcor.org/](https://torchcor.org/)
- 📖 **Documentation:** [https://torchcor.readthedocs.io/en/latest/](https://torchcor.readthedocs.io/en/latest/)
- 💬 **Issues & Discussions:** [GitHub Issues](https://github.com/sagebei/torchcor/issues)

Contributions to physical models, verification cases, tutorials and numerical methods are welcome. [Open an issue](https://github.com/sagebei/torchcor/issues) to discuss an idea, ask a question or report a problem, or submit a pull request with an example that demonstrates the change.
