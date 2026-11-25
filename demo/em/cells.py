"""Activation, cell models and contraction for the beats.

Reaction-eikonal activation on the parameter file's clock, ToR-ORd-dynCl
ventricles and Courtemanche atria from their pre-paced states, and one Land
model over every node with each region's parameters and saved state.
"""

from pathlib import Path

import torch

from torchcor.electromechanics.land import (TMBLOCKED, TRPN, XS, XW, ZETAS, ZETAW,
                                            LandModel, LandParameters)
from torchcor.electromechanics.regions import nodal_regions
from torchcor.electrophysiology import ReactionEikonal
from torchcor.ionic import CourtemancheRamirezNattel, ToRORdDynCl
from torchcor.mechanics.mesh import write_carp

from study import MESH

DT = 0.02                 # ms, electrophysiology and contraction
BLOCKED = 1e-5            # mm/ms: passive tissue does not conduct

#: State-file and parameter-string names -> the model attribute names.
TOMEK = {"Ca_i": "Cai", "cai": "Cai_mM", "ki": "Ki", "nai": "Nai", "a": "aa",
         "beta_1": "beta_1_", "cao": "Cae", "ko": "Ke", "nao": "Nae"}
COURTEMANCHE = {"g_Na": "GNa", "g_to": "Gto", "g_CaL": "GCaL", "g_Kr": "GKr", "g_Ks": "GKs",
                "g_K1": "GK1", "g_bNa": "GbNa", "g_bCa": "GbCa", "blf_i_Kur": "factorGKur",
                "maxI_NaCa": "maxINaCa", "maxI_NaK": "maxINaK", "maxI_pCa": "maxIpCa",
                "maxI_up": "maxIup", "Ca_i": "Cai", "K_i": "Ki", "Na_i": "Nai"}
LAND = {"Tref": "T_ref", "perm50": "TRPN_50", "nperm": "n_Tm", "TRPN_n": "n_TRPN",
        "koff": "k_TRPN", "dr": "r_s", "wfrac": "r_w", "TOT_A": "A_eff", "ktm_unblock": "k_u",
        "beta_0": "beta_0", "beta_1": "beta_1", "gamma": "gamma_s", "gamma_wu": "gamma_w",
        "phi": "phi", "ca50": "ca50"}


def assign(model, values, rename=None, skip=()):
    """Set ``model.<name> = value`` for each entry, with ``rename`` mapping names.

    Raises on a name the model does not have, so a misspelt or unsupported
    parameter is noticed; ``skip`` lists names to leave out deliberately.
    """
    rename = rename or {}
    unknown = [name for name in values if name not in skip
               and not hasattr(model, rename.get(name, name))]
    if unknown:
        raise ValueError(f"{type(model).__name__} has no {', '.join(unknown)}")
    for name, value in values.items():
        if name not in skip:
            setattr(model, rename.get(name, name), value)


def ionic_model(region, device):
    """One region's cell model, with its parameters and pre-paced state."""
    if region["model"] == "ToRORd_dynCl":
        cell = ToRORdDynCl(DT, region_ids=region["tags"], cell_type=region["cell"]["flags"],
                           device=device)
        rename, section = TOMEK, region["states"]["ToRORd_dynCl"]
        # Saved files include constants as well as ODE states.  In particular,
        # clo=150 differs from this model's standalone default (154.6 mM).
        constants = {rename.get(n, n): v for n, v in section.items()
                     if not hasattr(cell, f"{rename.get(n, n)}_init")
                     and hasattr(cell, rename.get(n, n))}
        assign(cell, constants)
        assign(cell, region["cell"], skip={"flags"})
    else:
        cell = CourtemancheRamirezNattel(DT, region_ids=region["tags"], device=device)
        assign(cell, region["cell"], rename=COURTEMANCHE)
        rename, section = COURTEMANCHE, region["states"]["JB_COURTEMANCHE"]
        cell.Nai = section["Na_i"]  # existing constant, before lookup tables
    values = dict(cell.state_values)                  # the pre-paced state, where it has one
    values.update({rename.get(n, n): v for n, v in section.items()
                   if rename.get(n, n) in cell.state_variables})
    values["V"] = region["states"][""]["Vm"]
    cell.state_values = values
    return cell


def electrophysiology(heart, inputs, duration, mesh_directory, device):
    """Reaction-eikonal activation on the parameter file's clock and its cell regions.

    The SAN fires every SA_CL from SA_t0, the LV fascicles AV_delay after it
    and the RV fascicles a further -VV_delay.  Returns the solver and the
    mask of nodes that carry a cell model.
    """
    mesh, clock = heart.mesh, inputs.clock
    ep_mesh = Path(mesh_directory) / "unloaded"
    ep_mesh.parent.mkdir(parents=True, exist_ok=True)
    write_carp(ep_mesh, mesh.points, mesh.cells, heart.tags, heart.fibres, heart.sheets)
    ep = ReactionEikonal([ionic_model(r, device) for r in inputs.regions], T=duration, dt=DT,
                         device=device, dtype=mesh.dtype)
    ep.load_mesh(ep_mesh.parent)
    owner = nodal_regions(mesh.cells, heart.tags,
                          [r["tags"] for r in inputs.regions] + [inputs.passive], mesh.n_points)
    for i, im in enumerate(ep.ionic_models):
        im.node_indices = torch.nonzero(owner == i, as_tuple=False).flatten()
    for ids, vel_f, vel_s, vel_n in inputs.velocities.values():
        ep.add_velocity(ids, vel_l=vel_f, vel_t=vel_s, vel_n=vel_n)
    ep.add_velocity(inputs.passive, vel_l=BLOCKED, vel_t=BLOCKED, vel_n=BLOCKED)
    first = {"SAN": clock.sa_t0 % clock.cycle,
             "fascicles_lv": (clock.sa_t0 + clock.av_delay) % clock.cycle,
             "fascicles_rv": (clock.sa_t0 + clock.av_delay - clock.vv_delay) % clock.cycle}
    for name, s in inputs.stimuli.items():
        ep.add_stimulus(MESH / f"{name}.vtx", start=first[name], duration=s["duration"],
                        intensity=s["strength"], period=clock.cycle, count=s["pulses"])
    has_cells = torch.zeros(ep.n_nodes, dtype=torch.bool, device=device)
    for im in ep.ionic_models:
        has_cells[im.node_indices] = True
    return ep, has_cells


def contraction(regions, ep, device, dtype, velocity=True):
    """One Land model over every node, with each region's parameters and starting state."""
    defaults = LandParameters()
    values = {name: torch.full((ep.n_nodes,), float(getattr(defaults, name)),
                               device=device, dtype=dtype)
              for name in (*LAND.values(), "k_uw", "k_ws")}
    state = torch.zeros(6, ep.n_nodes, device=device, dtype=dtype)
    # Nodes without a cell model contract nowhere: at zero calcium their
    # blocked equilibrium prevents a spurious crossbridge transient; active
    # regions below overwrite it with their saved states.
    state[TMBLOCKED].fill_(1.0)
    for region, im in zip(regions, ep.ionic_models):
        nodes = im.node_indices
        for name, value in region["land"].items():
            if name in LAND:
                values[LAND[name]][nodes] = value
        values["k_uw"][nodes] = 0.026 * region["land"]["nu"]
        values["k_ws"][nodes] = 0.004 * region["land"]["mu"]
        start = region["states"]["LandHumanStress"]
        for row, name in ((XS, "XS"), (XW, "XW"), (TRPN, "TRPN"), (TMBLOCKED, "TmBlocked"),
                          (ZETAS, "ZETAS"), (ZETAW, "ZETAW")):
            state[row, nodes] = start[name]
    land = LandModel(ep.n_nodes, device=device, dtype=dtype, parameters=LandParameters(**values),
                     integrator="rush_larsen", velocity=velocity)
    land.state = state
    return land


def saved_stretch(regions, ep, device, dtype):
    """The stretch each region's saved contraction state belongs to (its ``Lambda``)."""
    stretch = torch.ones(ep.n_nodes, device=device, dtype=dtype)
    for region, im in zip(regions, ep.ionic_models):
        stretch[im.node_indices] = region["states"][""].get("Lambda", 1.0)
    return stretch
