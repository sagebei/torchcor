"""Four-chamber cardiac electromechanics with TorchCor: five beats of one heart.

    python main.py [--beats 5] [--device cuda:0] [--out results]
                   [--pericardium {continuous,reanchor,beats-only}] [--fix-veins]
                   [--land-rate-from MS]

A self-contained example. Every parameter is set below, and only the heart's
mesh is read from disk: nodes, tetrahedra with region tags, fibres and sheets,
the cavity and support surfaces, the pacing sites and a pericardial stiffness
map, all in ~/torchcor_data/input/em. The values are those of one virtual
patient (combination 1267 of the HCM3 cohort). The run has four stages:

1. Unloading: find the stress-free geometry that the start pressures inflate
   back onto the imaged heart (torchcor.mechanics.Unloading).
2. Loading: inflate the unloaded heart to the start pressures.  The
   pericardial springs then carry on into the beats as --pericardium says:
   - continuous (default): unchanged, acting on the displacement from the
     unloaded heart throughout, so loading runs straight into the beats;
   - reanchor: at rest at the loaded shape, with a pressure taking over the
     force they carried;
   - beats-only: left out of unloading and loading, then joining the beats at
     rest at the loaded shape.
   With --fix-veins, the right pulmonary vein and
   superior vena cava surfaces (RPVs, SVC) are held fixed instead of on
   springs, in unloading, loading and the beats.
3. The circulation: CircAdapt, coupled to the four cavity volumes.
4. The beats:
   - reaction-eikonal activation from the sinus node and the fascicles;
   - ToR-ORd-dynCl in the ventricles and Courtemanche in the atria;
   - Land contraction, using the fibre stretch rate throughout, or only from
     --land-rate-from MS on;
   - mechanics every millisecond.

Before the beats, each cell model is paced alone at the heart's rate until
its calcium transient is steady, with Land beside it at fixed length over the
last beats; every node of a region starts from that state.

Writes, in --out: pv.csv (pressures, volumes and flows at every mechanics
step), pv_loops_beat<N>.png, vtk/heart_*.vtk (the surface every 10 ms),
timing.json (run time by stage, Newton iterations and peak GPU memory), and
unloaded*.pt (one per choice of supports) and <cell model>.pt (the unloaded
nodes and each cell model's paced state), which a later run reuses.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch

from torchcor.hemodynamics import CircAdapt, CircAdaptParameters
from torchcor.electromechanics.coupling import (ActiveStressCoupling, ActiveTensionDriver,
                                                HeldStretch)
from torchcor.electromechanics.heart import (CavityMechanics, CoupledCavityPressures,
                                             ElectromechanicsRunner)
from torchcor.electromechanics.land import LandModel, LandParameters
from torchcor.electromechanics.material import StabilizedActiveStressMaterial
from torchcor.electromechanics.regions import nodal_regions
from torchcor.electrophysiology import PrePace, ReactionEikonal
from torchcor.ionic import CourtemancheRamirezNattel, ToRORdDynCl
from torchcor.mechanics import Mechanics
from torchcor.mechanics.boundary import (DirichletBC, FollowerPressure, RobinBC,
                                         normal_spring_pressure)
from torchcor.mechanics.dynamics import FirstOrderDynamicSolver
from torchcor.mechanics.material import (CompositeMaterial, GuccioneMaterial, IsochoricMaterial,
                                         MaterialAxes, NeoHookeanMaterial, VolumetricPenalty)
from torchcor.mechanics.mesh import (add_surface, boundary_faces, read_carp, read_element_data,
                                     read_surface, write_carp)
from torchcor.mechanics.preconditioner import SmoothedAggregationAMG
from torchcor.mechanics.unloading import Unloading
from torchcor.mechanics.visualisation import VtkSeries

# ===================================================================== the heart
MESH = Path.home() / "torchcor_data" / "input" / "em"
NAME = "myocardium_AV_FEC_BB_lvrv"            # NAME.pts/.elem/.lon, coordinates in um
CHAMBERS = ("lv", "rv", "la", "ra")
CAVITY = {"lv": "LV_endo", "rv": "RV_endo", "la": "LA_endo", "ra": "RA_endo"}   # .surf files
MMHG = 0.133322387415                         # kPa per mmHg

# ===================================================================== parameters
# Units: ms, mm, kPa (mmHg where named), mm/ms for velocities.

# --- Heart rhythm.  Time 0 is the start of ventricular activation.
CYCLE = 833.0                                 # ms, 72 beats per minute
STIMULI = {"SAN": CYCLE - 120.0,              # sinus node, 120 ms before the ventricles
           "fascicles_lv": 0.0,
           "fascicles_rv": 10.0}              # .vtx files; first firing time (ms)
STIMULUS = dict(intensity=60.0, duration=2.0)
EP_DT = 0.02                                  # ms, activation, cells and contraction
MECHANICS_DT = 1.0                            # ms between mechanics solves

# --- Conduction velocity: tags, then along fibre, across in-sheet, sheet normal.
CONDUCTION = {"ventricles": ([1, 2], 0.646649, 0.258660, 0.258660),
              "fast endocardium": ([25, 28, 29], 3.233245, 1.293298, 1.293298),
              "atria": ([3, 4], 0.711895, 0.284758, 0.284758),
              "Bachmann's bundle": ([26], 2.491633, 0.996653, 0.996653)}
PASSIVE = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 27]

# --- Cells.  The published models, with these values changed
#     (Nae, clo: extracellular sodium and chloride, mM).
VENTRICULAR_CELL = dict(PCa_b=1.21492e-4, Gncx_b=1.50438e-3, trpnmax=0.0996883, Nae=140.0,
                        clo=150.0)
ATRIAL_CELL = dict(GCaL=0.160342, maxIup=0.006237, maxTrpn=0.0639378)
PREPACE_BEATS = 200                           # each cell alone, before the heart beats
LAND_BEATS = 3                                # the last of them with Land beside it
PACING = dict(stimulus=60.0, duration=1.0)    # the single cell's stimulus, mV/ms for ms

# --- Land contraction.  LandParameters defaults, with these values changed.
LAND_VENTRICLES = dict(TRPN_50=0.343453, n_Tm=2.32157, n_TRPN=2.83059, r_s=0.183866,
                       r_w=0.639168, A_eff=27.4896, k_u=0.0176373, beta_1=-1.537282,
                       ca50=0.51563, k_ws=0.0119524)
LAND_ATRIA = dict(T_ref=66.5134, TRPN_50=0.391704, n_Tm=6.6936, n_TRPN=1.54176, r_s=0.202019,
                  r_w=0.654954, A_eff=13.5921, beta_1=-2.216336, phi=1.59582, ca50=0.794187,
                  k_ws=0.0273741)

# --- Contracting regions: tags, cell model, cell type, Land parameters (T_ref in kPa).
REGIONS = [([1, 25, 29], ToRORdDynCl, "ENDO", {**LAND_VENTRICLES, "T_ref": 175.668}),   # LV
           ([2, 28], ToRORdDynCl, "ENDO", {**LAND_VENTRICLES, "T_ref": 118.028}),       # RV
           ([3, 4, 26], CourtemancheRamirezNattel, None, LAND_ATRIA)]                    # atria

# --- Passive tissue, kPa.  Guccione myocardium and neo-Hookean valves and
#     vessels, all with the volumetric penalty KAPPA/2 ln(J)^2.
GUCCIONE = {(1, 25, 29, 27): dict(a=2.46687, b_f=8.0, b_t=3.0, b_fs=4.0),       # LV
            (2, 28): dict(a=3.700305, b_f=8.0, b_t=3.0, b_fs=4.0),             # RV
            (3, 4, 26): dict(a=1.80867, b_f=16.0, b_t=6.0, b_fs=8.0)}         # atria
NEO_HOOKEAN = {tuple(range(7, 18)): 1000.0,                                   # valve planes
               (5,): 26.66,                                                    # aorta
               (6,): 3.7,                                                      # pulmonary artery
               tuple(range(18, 25)): 7.45}                                     # vein rings
KAPPA = 1000.0

# --- Supports: springs on surfaces, kPa/mm.  The pericardium acts normal to
#     the epicardium only, scaled element by element by pericardium_scale.dat.
PERICARDIUM = "epicardium_for_sim"
SPRINGS = {PERICARDIUM: dict(stiffness=12.667, normal_only=True, scaled=True),
           "RPVs": dict(stiffness=1.0, normal_only=False, scaled=False),
           "SVC": dict(stiffness=1.0, normal_only=False, scaled=False)}
VEINS = ("RPVs", "SVC")                       # held fixed instead with --fix-veins

# --- Mechanics in time: first-order dynamics with Rayleigh damping.
DYNAMICS = dict(density=1.06, rho_infinity=0.0, mass_damping=0.1, stiffness_damping=0.1)

# --- Start pressures (mmHg): the heart is imaged at these, and the beats start from them.
START = {"lv": 9.53762, "rv": 5.93714, "la": 9.53762, "ra": 5.93714}

# --- Circulation (CircAdapt 2015).  Tubes: aorta, pulmonary artery, venae cavae,
#     pulmonary veins.  Valves: aortic, systemic venous orifice, tricuspid,
#     pulmonary, pulmonary venous orifice, mitral.  Chambers: LV, RV, LA, RA.
CIRCULATION = CircAdaptParameters(
    blood_density_kg_m3=1050.0,
    tube_length_mm=(400.1115, 200.05575, 400.1115, 200.05575),
    tube_wall_area_mm2=(157.376262, 171.099463, 100.650528, 76.285933),
    tube_reference_area_mm2=(417.183, 500.0, 756.622, 425.747),
    tube_reference_pressure_mmhg=(131.136, 9.37164, 9.40684, 3.75),
    tube_stiffness_exponent=(7.88972, 8.0, 10.0, 10.0),
    valve_open_area_mm2=(417.183, 756.622, 1380.1, 500.0, 425.747, 1329.83),
    valve_leak_area_mm2=(0.0, 756.622, 0.0, 0.0, 425.747, 0.0),   # the orifices have no valve
    reference_flow_ml_s=85.0,
    peripheral_reference_drop_mmhg=(90.007389, 11.250924),        # systemic, pulmonary
    peripheral_resistance_factor=(1.28866, 0.846025),
    chamber_wall_volume_ml=(100.0, 50.0, 12.0, 7.0),
    initial_chamber_volume_ml=(108.375, 78.03, 54.1875, 44.43375))

# --- Solver tolerances.
VOLUME_TOLERANCE = 0.001                      # mL, heart and circulation volumes agree
UNLOADING_TOLERANCE = 0.01                    # re-inflated cavity volumes within 1%
FRAME = 10.0                                  # ms between surface frames for ParaView
CHUNK = 32768                                 # tetrahedra assembled together


# ===================================================================== the model
def read_heart(device, points=None):
    """``(mesh, tags, fibres, sheets, owners)``, in mm, optionally on other ``points``.

    Surfaces are registered after ``points`` is set, since they are oriented on it.
    ``owners`` maps each surface to the tetrahedron of each of its triangles.
    """
    mesh, tags, fibres, sheets = read_carp(MESH / NAME, device=device, dtype=torch.float64)
    if points is not None:
        mesh.points = points
    owners = {s: add_surface(mesh, s, read_surface(MESH / f"{s}.surf"))
              for s in (*CAVITY.values(), *SPRINGS)}
    return mesh, tags, fibres / fibres.norm(dim=-1, keepdim=True), sheets, owners


def per_element(tags, values):
    """One value per tetrahedron from {tags: value}, zero elsewhere."""
    field = torch.zeros(len(tags), dtype=torch.float64, device=tags.device)
    for ids, value in values.items():
        field[torch.isin(tags, torch.tensor(ids, device=tags.device))] = value
    return field


def passive_tissue(tags, unloading):
    """Guccione and neo-Hookean tissue with one volumetric penalty.

    Unloading splits both laws into isochoric and volumetric parts; in the
    beats Guccione sees the full Green strain and only the neo-Hookean part is
    split.
    """
    guccione = GuccioneMaterial(*(per_element(tags, {t: p[k] for t, p in GUCCIONE.items()})
                                  for k in ("a", "b_f", "b_t", "b_fs")))
    neo_hookean = NeoHookeanMaterial(per_element(tags, NEO_HOOKEAN))
    if unloading:
        return VolumetricPenalty(IsochoricMaterial(CompositeMaterial(guccione, neo_hookean)),
                                 KAPPA)
    return VolumetricPenalty(CompositeMaterial(guccione, IsochoricMaterial(neo_hookean)), KAPPA)


def loads_and_supports(mesh, owners, pressure, omit=(), fixed=()):
    """Pressure ``pressure[c]`` (kPa, a number or a function of time) on each cavity
    lining, and the springs, except those on the surfaces in ``omit``; the
    surfaces in ``fixed`` are held in place instead (zero displacement)."""
    scale = read_element_data(MESH / "pericardium_scale.dat", device=mesh.device)
    bcs = [FollowerPressure.on_surface(mesh, CAVITY[c], pressure[c]) for c in CHAMBERS]
    for surface, s in SPRINGS.items():
        if surface in omit:
            continue
        if surface in fixed:
            bcs.append(DirichletBC.on_surface(mesh, surface))
            continue
        k = s["stiffness"] * scale[owners[surface]][:, None, None] if s["scaled"] else s["stiffness"]
        bcs.append(RobinBC(mesh.face_set(surface), stiffness=k, normal_only=s["normal_only"],
                           name=surface))
    return bcs


def centroid(mesh):
    """One quadrature point per tetrahedron, at its centre."""
    return (torch.tensor([[0.25, 0.25, 0.25]], device=mesh.device, dtype=mesh.dtype),
            torch.tensor([1.0 / 6.0], device=mesh.device, dtype=mesh.dtype))


def unload(device, out, with_pericardium=True, fix_veins=False):
    """The stress-free nodes that the start pressures inflate onto the imaged heart,
    with or without the pericardial springs, and with the veins on springs or
    fixed (the loading must match)."""
    path = out / ("unloaded" + ("" if with_pericardium else "_without_pericardium")
                  + ("_fixed_veins" if fix_veins else "") + ".pt")
    if path.exists():
        return torch.load(path, map_location=device)
    mesh, tags, fibres, sheets, owners = read_heart(device)
    pressure = {c: START[c] * MMHG for c in CHAMBERS}
    omit = () if with_pericardium else (PERICARDIUM,)
    simulation = Mechanics(mesh, passive_tissue(tags, unloading=True),
                           axes=MaterialAxes(f=fibres, s=sheets),
                           boundary=loads_and_supports(mesh, owners, pressure, omit,
                                                       VEINS if fix_veins else ()),
                           bulk_modulus=None, quadrature_order=2, quadrature_rule=centroid(mesh),
                           chunk_size=CHUNK)
    cavities = {c: mesh.face_set(CAVITY[c]).connectivity for c in CHAMBERS}
    points = Unloading(simulation, cavities=cavities, volume_tol=UNLOADING_TOLERANCE,
                       newton_rtol=1e-6, max_newton=15, max_load_step=0.1, max_krylov=5000,
                       reference_continuation=False).run()
    torch.save(points, path)
    return points


def build_heart(device, points, mode="reanchor", fix_veins=False):
    """The unloaded heart with its tissue, active stress, loads and supports, loaded
    with the pericardium in ``mode`` (reanchor, continuous or beats-only) and the
    veins on springs or fixed (as it was unloaded)."""
    mesh, tags, fibres, sheets, owners = read_heart(device, points)
    load = {c: START[c] * MMHG for c in CHAMBERS}      # kPa; the circulation updates it
    boundary = loads_and_supports(mesh, owners, {c: (lambda t, c=c: load[c]) for c in CHAMBERS},
                                  fixed=VEINS if fix_veins else ())
    # With reanchor, the pericardial springs come to rest at the loaded shape
    # after loading and this pressure takes over the force they carried (it
    # stays zero in the other modes).
    pericardium = boundary[len(CHAMBERS)]
    prestress = torch.zeros(len(pericardium.face_set.connectivity), device=device,
                            dtype=mesh.dtype)
    boundary.append(FollowerPressure(pericardium.face_set, prestress, name="prestress"))
    tension, stiffness, reference = (torch.zeros(mesh.n_cells, 1, device=device, dtype=mesh.dtype),
                                     torch.zeros(mesh.n_cells, 1, device=device, dtype=mesh.dtype),
                                     torch.ones(mesh.n_cells, 1, device=device, dtype=mesh.dtype))
    material = StabilizedActiveStressMaterial(passive_tissue(tags, unloading=False), tension,
                                              stiffness, reference, stress_measure="pk1")
    simulation = Mechanics(mesh, material, axes=MaterialAxes(f=fibres, s=sheets),
                           boundary=boundary, bulk_modulus=None, quadrature_order=2,
                           quadrature_rule=centroid(mesh), chunk_size=CHUNK,
                           tangent_dtype=torch.float32, compile=True)
    contracts = torch.isin(tags, torch.tensor([t for r in REGIONS for t in r[0]], device=device))
    amg = SmoothedAggregationAMG(mesh.points, refresh_interval=3)
    coupling = ActiveStressCoupling(simulation._build(), mesh, fibres, tension,
                                    stiffness=stiffness, reference_stretch=reference,
                                    active=contracts, load_steps=(1,), newton_atol=1e-5,
                                    newton_rtol=1e-4, max_newton=15, max_krylov=1000,
                                    preconditioner=amg, max_attempts=1)

    # 2. Loading, then the pericardium for the beats (continuous: left as it is).
    def load_at(fraction):
        for c in CHAMBERS:
            load[c] = fraction * START[c] * MMHG
    if mode == "beats-only":
        coupling.problem.suspend_supports([pericardium.name])
    coupling.inflate(load_at, steps=10, log=print)
    if mode == "beats-only":
        coupling.problem.suspend_supports([pericardium.name], suspended=False)
    if mode == "reanchor":
        prestress.copy_(normal_spring_pressure(pericardium, mesh.points, coupling.displacement))
    if mode != "continuous":
        coupling.problem.anchor_supports(coupling.displacement, names=[pericardium.name])

    dynamics = FirstOrderDynamicSolver(coupling.problem, **DYNAMICS,
                                       displacement=coupling.displacement, preconditioner=amg,
                                       newton_atol=1e-6, newton_rtol=1e-5, max_newton=15,
                                       forcing_initial=1e-3, max_krylov=1000)
    amg.force_refresh()
    surfaces = {c: mesh.face_set(CAVITY[c]).connectivity for c in CHAMBERS}
    cavity = CavityMechanics(coupling, load, surfaces, dynamic=dynamics, pressure_scale=MMHG,
                             volume_unit=1e3)
    return mesh, tags, fibres, sheets, coupling, cavity, amg


def cell_model(model, cell_type, device, ids=None):
    """A cell model with this heart's parameters."""
    cell = (model(EP_DT, region_ids=ids, cell_type=cell_type, device=device) if cell_type
            else model(EP_DT, region_ids=ids, device=device))
    for name, value in (VENTRICULAR_CELL if model is ToRORdDynCl else ATRIAL_CELL).items():
        setattr(cell, name, value)
    return cell


def prepace(out, device):
    """Pace each cell model alone to steady state, with Land beside it at fixed length
    over the last beats, and save it as <model>.pt in ``out``; a saved one is kept.

    Regions with the same cell model share its paced state: here LV and RV,
    whose Land parameters differ only in T_ref, which scales tension but no state.
    """
    pacer = PrePace(CYCLE, beats=PREPACE_BEATS, contraction_beats=LAND_BEATS, **PACING)
    for _, model, cell_type, land_parameters in REGIONS:
        path = out / f"{model.__name__}.pt"
        if path.exists():
            continue
        cell = cell_model(model, cell_type, device)
        land = LandModel(1, device=device, parameters=LandParameters(**land_parameters),
                         integrator="rush_larsen")
        pacer(cell, contraction=land)
        pacer.save_state(path, cell, contraction=land)
        beat, peak, diastolic = pacer.history[-1]
        print(f"paced {model.__name__} for {beat} beats: calcium {diastolic:.3f}-{peak:.3f} uM",
              flush=True)


def electrophysiology(mesh, tags, fibres, sheets, duration, out, device):
    """Reaction-eikonal activation with each region's cell model, starting from its
    paced state; also each region's paced Land state and the nodes with cells."""
    (out / "mesh").mkdir(exist_ok=True)              # the eikonal solver reads its mesh from disk
    write_carp(out / "mesh" / "heart", mesh.points, mesh.cells, tags, fibres, sheets)
    cells, land_states = [], []
    for ids, model, cell_type, _ in REGIONS:
        cell = cell_model(model, cell_type, device, ids)
        land_states.append(PrePace.load_state(out / f"{model.__name__}.pt", cell))
        cells.append(cell)
    ep = ReactionEikonal(cells, T=duration, dt=EP_DT, device=device, dtype=mesh.dtype)
    ep.load_mesh(out / "mesh")
    owner = nodal_regions(mesh.cells, tags, [r[0] for r in REGIONS] + [PASSIVE], mesh.n_points)
    for i, cell in enumerate(cells):
        cell.node_indices = torch.nonzero(owner == i).flatten()
    for ids, along, across, normal in CONDUCTION.values():
        ep.add_velocity(ids, vel_l=along, vel_t=across, vel_n=normal)
    ep.add_velocity(PASSIVE, vel_l=1e-5, vel_t=1e-5, vel_n=1e-5)       # does not conduct
    for site, first in STIMULI.items():
        ep.add_stimulus(MESH / f"{site}.vtx", start=first, period=CYCLE,
                        count=int(np.ceil(duration / CYCLE)), **STIMULUS)
    has_cells = torch.zeros(ep.n_nodes, dtype=torch.bool, device=device)
    for cell in cells:
        has_cells[cell.node_indices] = True
    return ep, cells, land_states, has_cells


def contraction(cells, land_states, n_nodes, device, dtype):
    """One Land model over every node, each region with its own parameters and its
    paced state; nodes without cells rest fully blocked, at zero calcium."""
    defaults = LandParameters()
    names = {name for *_, land in REGIONS for name in land}
    values = {name: torch.full((n_nodes,), float(getattr(defaults, name)), device=device,
                               dtype=dtype) for name in names}
    for (*_, land), cell in zip(REGIONS, cells):
        for name, value in land.items():
            values[name][cell.node_indices] = value
    model = LandModel(n_nodes, device=device, dtype=dtype, parameters=LandParameters(**values),
                      integrator="rush_larsen", velocity=True)
    model.steady_state(torch.zeros(n_nodes, device=device, dtype=dtype))
    for cell, land_state in zip(cells, land_states):
        model.state[:, cell.node_indices] = land_state.to(device, dtype)[:, None]
    return model


# ===================================================================== output
class Recorder:
    """A pv.csv row per mechanics step, a printed line every 10 ms, PV loops per beat
    and the surface every FRAME ms; also switches Land's stretch rate on at
    ``rate_from`` ms, if given."""

    def __init__(self, out, mesh, coupling, pressures, circulation, driver, t0, rate_from=None):
        self.out, self.mesh, self.coupling, self.t0 = out, mesh, coupling, t0
        self.pressures, self.circulation, self.driver = pressures, circulation, driver
        self.rate_from = rate_from
        self.rows, self.next = [], {"print": 0.0, "beat": CYCLE, "frame": 0.0}
        self.nodes, self.triangles = torch.unique(boundary_faces(mesh), return_inverse=True)
        self.frames = VtkSeries(out / "vtk", "heart")

    def after_mechanics(self, t, iterations, converged):
        p, v = self.pressures.p, self.pressures.volume
        last = self.pressures.history[-1] if self.pressures.history else {}
        vessels = self.circulation.pressures(p)
        flows = last.get("flows", {})
        self.rows.append({"t": t, **{f"p_{c}": x for c, x in zip(CHAMBERS, p)},
                          **{f"V_{c}": x for c, x in zip(CHAMBERS, v)},
                          **{f"p_{k}": vessels[k] for k in ("sat", "pat", "svn", "pvn")},
                          **{f"q_{k}": flows.get(k, 0.0) for k in ("ao", "mi", "po", "ti")},
                          "iterations": iterations, "converged": converged,
                          # largest heart - circulation chamber volume mismatch, mL
                          "volume_residual_ml": last.get("residual", 0.0),
                          "blood_ml": self.circulation.blood_volume(),
                          "wall_s": time.time() - self.t0})
        if t >= self.next["print"] - 1e-9:
            print(f"t {t:7.1f} ms | p (mmHg) " + " ".join(f"{c.upper()} {x:5.1f}"
                                                         for c, x in zip(CHAMBERS, p))
                  + " | V (mL) " + " ".join(f"{c.upper()} {x:5.1f}" for c, x in zip(CHAMBERS, v))
                  + f" | aorta {vessels['sat']:5.1f} | {iterations} it | "
                  f"{time.time() - self.t0:6.0f} s", flush=True)
            self.save()
            self.next["print"] += 10.0
        if t >= self.next["beat"] - 1e-9:
            self.plot_beat(int(round(self.next["beat"] / CYCLE)))
            self.next["beat"] += CYCLE

    def after_step(self, t, vm, calcium):
        land = self.driver.model
        if self.rate_from is not None and not land.velocity and t >= self.rate_from - 1e-9:
            land.velocity = True                  # from the next contraction step on
            print(f"t {t:.2f} ms: Land now uses the stretch rate", flush=True)
        if FRAME and t >= self.next["frame"] - 1e-9:
            u = self.coupling.displacement.reshape(-1, 3)
            self.frames.write(round(t, 6), 1000.0 * (self.mesh.points + u)[self.nodes],
                              self.triangles,
                              point_data=dict(vm=vm[self.nodes],
                                              tension=self.driver.tension[self.nodes],
                                              displacement=1000.0 * u[self.nodes]))
            self.next["frame"] += FRAME

    def save(self):
        pd.DataFrame(self.rows).to_csv(self.out / "pv.csv", index=False)

    def plot_beat(self, beat):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = pd.DataFrame(self.rows)
        rows = rows[(rows.t >= (beat - 1) * CYCLE) & (rows.t <= beat * CYCLE)]
        print(f"\nbeat {beat}: EDV / ESV (mL), peak pressure (mmHg)")
        fig, axes = plt.subplots(2, 2, figsize=(8, 7), constrained_layout=True)
        for ax, c in zip(axes.flat, CHAMBERS):
            v, p = rows[f"V_{c}"], rows[f"p_{c}"]
            print(f"  {c.upper()}  {v.max():6.1f} / {v.min():6.1f}   {p.max():6.1f}")
            ax.plot(v, p, color="#1F5FA8", lw=1.8)
            ax.set(title=c.upper(), xlabel="volume (mL)", ylabel="pressure (mmHg)")
            ax.grid(alpha=0.3)
        fig.suptitle(f"Pressure-volume loops, beat {beat}")
        fig.savefig(self.out / f"pv_loops_beat{beat}.png", dpi=150)
        plt.close(fig)


# ===================================================================== the run
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--beats", type=int, default=5)
    parser.add_argument("--ms", type=float, default=None, help="duration; default: the beats")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--pericardium", choices=("continuous", "reanchor", "beats-only"),
                        default="continuous",
                        help="the pericardial springs from loading into the beats: unchanged "
                             "throughout (default), re-anchored at the loaded shape, or left "
                             "out of unloading and loading")
    parser.add_argument("--fix-veins", action="store_true",
                        help="hold the right pulmonary veins and the superior vena cava fixed "
                             "instead of on springs, in unloading, loading and the beats")
    parser.add_argument("--land-rate-from", type=float, default=None, metavar="MS",
                        help="Land ignores the fibre stretch rate before this time (ms); "
                             "default: it uses it throughout")
    args = parser.parse_args()
    mode, fix_veins = args.pericardium, args.fix_veins
    device, out = torch.device(args.device), args.out
    duration = args.ms if args.ms is not None else args.beats * CYCLE
    out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    t0 = time.time()
    seconds = {}                                   # wall time of each stage, for timing.json

    # 1-2. The unloaded heart, inflated to the start pressures.
    points = unload(device, out, mode != "beats-only", fix_veins)
    seconds["unloading"] = time.time() - t0      # ~0 when a saved unloaded*.pt is reused
    mesh, tags, fibres, sheets, coupling, cavity, amg = build_heart(device, points, mode, fix_veins)
    seconds["setup_and_loading"] = time.time() - t0 - seconds["unloading"]
    start = cavity.volumes()
    print(f"{mesh.n_points} nodes, {mesh.n_cells} tetrahedra; loaded in {time.time() - t0:.0f} s "
          "to " + ", ".join(f"{c.upper()} {v:.1f}" for c, v in zip(CHAMBERS, start)) + " mL",
          flush=True)

    # 3. The circulation, coupled through the four cavity volumes.
    circulation = CircAdapt(CIRCULATION, volumes=start)
    pressures = CoupledCavityPressures(circulation, np.array([START[c] for c in CHAMBERS]),
                                       start, np.eye(4), tol=VOLUME_TOLERANCE)

    # 4. Activation, cells, contraction and the beats.
    mark = time.time()
    prepace(out, device)
    seconds["prepacing"] = time.time() - mark     # ~0 when saved <cell model>.pt are reused
    ep, cells, land_states, has_cells = electrophysiology(mesh, tags, fibres, sheets, duration,
                                                          out, device)
    land = contraction(cells, land_states, ep.n_nodes, device, mesh.dtype)
    land.velocity = args.land_rate_from is None
    driver = ActiveTensionDriver(land, stretch=HeldStretch(ep.n_nodes, device=device,
                                                           dtype=mesh.dtype))
    recorder = Recorder(out, mesh, coupling, pressures, circulation, driver, t0,
                        rate_from=args.land_rate_from)

    def next_solve(t):        # every MECHANICS_DT, never across a beat boundary or the end
        next_beat = (np.floor((t + 1e-9) / CYCLE) + 1) * CYCLE
        return min(t + MECHANICS_DT, next_beat, duration)

    runner = ElectromechanicsRunner(
        driver, cavity, pressures, next_solve, circulation_time=1e-3,   # ms -> s, same clock
        active_nodes=has_cells, preconditioner=amg, after_mechanics=recorder.after_mechanics,
        after_step=recorder.after_step, log=lambda message: print(message, flush=True))
    runner.start(torch.ones(ep.n_nodes, device=device, dtype=mesh.dtype), MECHANICS_DT)
    recorder.after_mechanics(0.0, 0, True)
    mark = time.time()
    try:
        ep.solve(on_step=runner, record=False, verbose=False)
    finally:
        recorder.save()
        seconds["beats"] = time.time() - mark
        seconds["total"] = time.time() - t0
        steps = pd.DataFrame(recorder.rows).iloc[1:]       # row 0 is the start state
        gpu = device.type == "cuda"
        (out / "timing.json").write_text(json.dumps({
            "command": sys.argv, "device": torch.cuda.get_device_name(device) if gpu else "cpu",
            "wall_seconds": seconds,
            "mechanics": {"seconds": cavity.wall_seconds, "solves": cavity.calls,
                          "steps": len(steps),
                          "newton_iterations_mean": float(steps.iterations.mean()),
                          "newton_iterations_max": int(steps.iterations.max())},
            "peak_gpu_memory_gib": {
                "allocated": torch.cuda.max_memory_allocated(device) / 2**30 if gpu else None,
                "reserved": torch.cuda.max_memory_reserved(device) / 2**30 if gpu else None},
            "simulated_ms": float(recorder.rows[-1]["t"])}, indent=2) + "\n")
    print(f"done in {(time.time() - t0) / 3600:.1f} h; results in {out}")


if __name__ == "__main__":
    main()
