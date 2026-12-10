"""The beating heart's mechanics: built on our unloaded geometry, loaded, and set in time.

The tissue, cavity pressures and springs are tissue.py's, with Guccione on the
full Green strain (mech_vol_split_aniso 0) and an active stress Ta/lambda
along the fibre (active_stress_mode 5).  After loading, the pericardium is put
at rest at the loaded shape (nspring_update 1).  In time, first-order dynamics
with Rayleigh damping (mech_mass_damping, mech_stiffness_damping, mech_rho_inf).
"""

from types import SimpleNamespace

import torch

from torchcor.electromechanics.coupling import ActiveStressCoupling
from torchcor.electromechanics.heart import CavityMechanics
from torchcor.electromechanics.material import StabilizedActiveStressMaterial
from torchcor.mechanics import Mechanics
from torchcor.mechanics.boundary import FollowerPressure, normal_spring_pressure
from torchcor.mechanics.dynamics import FirstOrderDynamicSolver
from torchcor.mechanics.material import MaterialAxes
from torchcor.mechanics.mesh import read_points
from torchcor.mechanics.preconditioner import SmoothedAggregationAMG

from study import CAVITIES, CHAMBERS, MMHG, UNLOAD_OUT
from tissue import centroid, loads_and_supports, passive_material, read_heart


def unloaded_points(case, device):
    """Our unloaded nodes (unload.py), mm."""
    path = UNLOAD_OUT / str(case) / "unloaded.pts"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run unload.py {case} first")
    return read_points(path, device=device, dtype=torch.float64)


def build_heart(inputs, device, chunk_size):
    """The unloaded mesh with its tissue, supports, cavity pressure loads and active stress."""
    dtype = torch.float64
    mesh, tags, fibres, sheets, owners = read_heart(device, unloaded_points(inputs.case, device))
    # Unit fibres, so the stretch fed back to contraction is the one the
    # material frame (which normalises them too) sees.
    fibres = fibres / fibres.norm(dim=-1, keepdim=True)
    cavities = dict(zip(CHAMBERS, CAVITIES))                 # lv -> lv_endo, ...
    loads = {c: inputs.start[c] * MMHG for c in CHAMBERS}   # kPa, written in place
    boundary = loads_and_supports(
        mesh, owners, {cavities[c]: (lambda t, c=c: loads[c]) for c in CHAMBERS}, inputs.springs)
    # The pericardial pre-stress of update_pericardium, zero while loading.
    pericardium = next(bc for bc in boundary if getattr(bc, "name", "") == "pericardium")
    prestress = torch.zeros(pericardium.face_set.connectivity.shape[0], device=device, dtype=dtype)
    boundary.append(FollowerPressure(pericardium.face_set, prestress, name="pericardial_prestress"))
    tension, stiffness = (torch.zeros(mesh.n_cells, 1, device=device, dtype=dtype)
                          for _ in range(2))
    reference = torch.ones(mesh.n_cells, 1, device=device, dtype=dtype)
    material = StabilizedActiveStressMaterial(passive_material(tags, inputs.mregions, "full"),
                                              tension, stiffness, reference, stress_measure="pk1")
    simulation = Mechanics(mesh, material, axes=MaterialAxes(f=fibres, s=sheets),
                           boundary=boundary, bulk_modulus=None, quadrature_order=2,
                           quadrature_rule=centroid(mesh), chunk_size=chunk_size,
                           tangent_dtype=torch.float32, compile=True)
    contracts = torch.isin(tags, torch.tensor([t for r in inputs.regions for t in r["tags"]],
                                              device=device))
    pc = SmoothedAggregationAMG(mesh.points, refresh_interval=3)
    coupling = ActiveStressCoupling(simulation._build(), mesh, fibres, tension,
                                    stiffness=stiffness, reference_stretch=reference,
                                    active=contracts, load_steps=(1,), newton_atol=1e-5,
                                    preconditioner=pc, newton_rtol=1e-4, max_newton=15,
                                    max_krylov=int(inputs.par["krylov_maxit_mech"]),
                                    # The cavity pressures are schedules, which the
                                    # solver's load factor does not scale: its own
                                    # cutbacks would only repeat a failed solve.
                                    # load_to_start halves the pressure step instead.
                                    max_attempts=1)
    surfaces = {c: mesh.face_set(CAVITIES[c + "_endo"]).connectivity for c in CHAMBERS}
    return SimpleNamespace(mesh=mesh, tags=tags, fibres=fibres, sheets=sheets, coupling=coupling,
                           loads=loads, surfaces=surfaces, preconditioner=pc,
                           pericardium=pericardium, prestress=prestress)


def load_to_start(heart, start, steps=10):
    """Inflate the passive unloaded heart to the start pressures (mmHg) in equal
    steps, halving any that fails."""
    def load_at(fraction):
        for c in CHAMBERS:
            heart.loads[c] = fraction * start[c] * MMHG
    heart.coupling.inflate(load_at, steps=steps, log=print)


def update_pericardium(heart):
    """The normal-spring update after loading, as the parameter file asks (nspring_update 1).

    The pericardium springs come to rest at the loaded shape, and the
    library's normal_spring_pressure, applied as the pericardial pre-stress
    on the epicardium, takes over from them.
    """
    heart.prestress.copy_(normal_spring_pressure(heart.pericardium, heart.mesh.points,
                                                 heart.coupling.displacement))
    heart.coupling.problem.anchor_supports(heart.coupling.displacement, names=["pericardium"])


def cavity_mechanics(heart, par):
    """The loaded heart in time, seen by the circulation through its four cavities.

    Each pressure trial is converged to a relative force residual of 1e-5: the
    coupling asks the cavity volumes to agree to 0.001 mL, and at 1e-4 they are
    only accurate to about half of that, so the pressure iteration would end
    up chasing solver noise.  Each linear solve stops after krylov_maxit_mech
    iterations, as in the parameter file, so a solve that cannot converge
    fails fast and the step is retried smaller.
    """
    dynamic = FirstOrderDynamicSolver(
        heart.coupling.problem, density=1.06, rho_infinity=float(par["mech_rho_inf"]),
        mass_damping=float(par["mech_mass_damping"]),
        stiffness_damping=float(par["mech_stiffness_damping"]),
        displacement=heart.coupling.displacement, preconditioner=heart.preconditioner,
        newton_atol=1e-6, newton_rtol=1e-5, max_newton=15, forcing_initial=1e-3,
        max_krylov=int(par["krylov_maxit_mech"]))
    heart.preconditioner.force_refresh()
    return CavityMechanics(heart.coupling, heart.loads, heart.surfaces, dynamic=dynamic,
                           pressure_scale=MMHG, volume_unit=1e3)
