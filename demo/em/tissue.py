"""The passive heart that unloading and the beats share: mesh, tissue, loads, supports.

* Guccione myocardium (material type 9) in the LV, RV and atria, and
  neo-Hookean (type 2) valve planes, aorta, pulmonary artery and vein rings,
  with one volumetric penalty ``kappa/2 ln(J)^2``.
* The pressures on the four cavity linings (mechanic_nbc).
* The pericardium as springs normal to the epicardium, stiffness
  ``mechanic_bs[0]`` scaled element by element by pericardium_scale.dat, and
  springs ``mechanic_bs[1]``, ``[2]`` holding the right pulmonary veins and the
  superior vena cava.
* One quadrature point per tetrahedron, the fibre field kept per element.
"""

import torch

from torchcor.mechanics.boundary import FollowerPressure, RobinBC
from torchcor.mechanics.material import (CompositeMaterial, GuccioneMaterial,
                                         IsochoricMaterial, NeoHookeanMaterial,
                                         VolumetricPenalty)
from torchcor.mechanics.mesh import add_surface, read_carp, read_element_data, read_surface

from study import CAVITIES, MESH, NAME, SPRINGS


def read_heart(device, points=None):
    """``(mesh, tags, fibres, sheets, owners)`` of the study's mesh, in mm.

    ``points`` replaces the scanned nodes (an unloaded geometry) before the
    load and spring surfaces are registered, since they are oriented on it.
    ``owners`` maps each surface to the tetrahedron of each of its triangles.
    """
    mesh, tags, fibres, sheets = read_carp(MESH / NAME, device=device, dtype=torch.float64)
    if points is not None:
        mesh.points = points
    owners = {s: add_surface(mesh, s, read_surface(MESH / f"{s}.surf"))
              for s in (*CAVITIES.values(), *SPRINGS.values())}
    return mesh, tags, fibres, sheets, owners


def per_cell(tags, values):
    """One value per element from {tuple of tags: value}; 0 elsewhere."""
    field = torch.zeros(len(tags), dtype=torch.float64, device=tags.device)
    for ids, value in values.items():
        field[torch.isin(tags, torch.tensor(ids, device=tags.device))] = value
    return field


def passive_material(tags, mregions, guccione_strain):
    """Guccione (type 9) and neo-Hookean (type 2) regions with one volumetric penalty.

    ``guccione_strain="isochoric"`` (unloading): both laws see the isochoric
    strain.  ``"full"`` (the beats, mech_vol_split_aniso 0): Guccione sees the
    full Green strain and only the neo-Hookean tissue is split.
    """
    guccione = {k: {} for k in ("a", "b_f", "b_t", "b_fs")}
    neo, kappas = {}, set()
    for kind, ids, p in mregions.values():
        kappas.add(p["kappa"])
        if kind == 9:
            for k in guccione:
                guccione[k][tuple(ids)] = p[k]
        elif kind == 2:
            neo[tuple(ids)] = p["c"]
        else:
            raise ValueError(f"material type {kind} is not supported")
    if len(kappas) != 1:
        raise ValueError(f"regions use different kappa {sorted(kappas)}")
    covered = torch.isin(tags, torch.tensor([t for _, ids, _ in mregions.values() for t in ids],
                                            device=tags.device))
    if not bool(covered.all()):
        raise ValueError("an element tag has no material region")
    myocardium = GuccioneMaterial(*(per_cell(tags, guccione[k]) for k in ("a", "b_f", "b_t", "b_fs")))
    valves_and_vessels = NeoHookeanMaterial(per_cell(tags, neo))
    if guccione_strain == "isochoric":
        return VolumetricPenalty(IsochoricMaterial(CompositeMaterial(myocardium, valves_and_vessels)),
                                 kappas.pop())
    if guccione_strain == "full":
        return VolumetricPenalty(CompositeMaterial(myocardium, IsochoricMaterial(valves_and_vessels)),
                                 kappas.pop())
    raise ValueError(f"guccione_strain must be 'isochoric' or 'full', not {guccione_strain!r}")


def loads_and_supports(mesh, owners, pressures, springs):
    """Cavity pressures and springs, stiffness converted from kPa/um to kPa/mm."""
    scale = read_element_data(MESH / "pericardium_scale.dat", device=mesh.device,
                              dtype=mesh.dtype)
    bcs = [FollowerPressure.on_surface(mesh, CAVITIES[c], pressures[c]) for c in CAVITIES]
    for name, s in springs.items():
        surface = SPRINGS[name]
        k = 1000.0 * s["stiffness"]
        if s["scaled"]:
            k = (k * scale[owners[surface]])[:, None, None]
        bcs.append(RobinBC(mesh.face_set(surface), stiffness=k, normal_only=s["normal_only"],
                           name=name))
    return bcs


def centroid(mesh):
    """One quadrature point at the centre of each tetrahedron."""
    return (torch.tensor([[0.25, 0.25, 0.25]], device=mesh.device, dtype=mesh.dtype),
            torch.tensor([1.0 / 6.0], device=mesh.device, dtype=mesh.dtype))
