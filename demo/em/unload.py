"""Unload the HCM3 heart for one parameter combination and compare with the reference.

The heart is imaged under its end-diastolic pressures; unloading finds the
geometry those pressures inflate back onto the scan (torchcor.mechanics.Unloading).
The tissue, pressures and springs are read from the combination's parameter
file (study.unloading_inputs) and built as in tissue.py, both laws on the
isochoric strain.  It stops when every cavity re-inflates to within 1% of its
scanned volume, the reference's stopping rule.

    python unload.py [N] [device]          (default 800, cuda:0)

run_parameter_file.py runs this itself when a case has no unloaded geometry
yet.  Writes, under study.RESULTS, unload/<N>/: loaded.vtk, unloaded.vtk (with the
displacement, the re-inflation error and the distance to the reference
unloaded geometry), the unloaded mesh as .pts/.elem/.lon, and comparison.json.
"""

import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from torchcor.mechanics import Mechanics
from torchcor.mechanics.material import MaterialAxes
from torchcor.mechanics.mesh import enclosed_volume, write_carp
from torchcor.mechanics.unloading import Unloading
from torchcor.mechanics.visualisation import write_vtk

from reference import unloaded_nodes, unloading_volumes
from study import CAVITIES, MMHG, UNLOAD_OUT, unloading_inputs, unloading_run
from tissue import centroid, loads_and_supports, passive_material, read_heart

VOLUME_TOL = 0.01               # every cavity re-inflates to within 1% of its scanned volume
LOCAL_VOLUME_TOL = 0.1          # flag elements whose volume changes by more than 10%


def unload_case(case, device):
    """Unload combination ``case`` on ``device``; returns its output folder."""
    mregions, pressures, springs, max_krylov = unloading_inputs(case)
    out = UNLOAD_OUT / str(case)
    t0 = time.time()
    print(f"combination {case}: pressures (mmHg) "
          + ", ".join(f"{c} {p / MMHG:.2f}" for c, p in pressures.items()))
    for name, (kind, ids, p) in mregions.items():
        print(f"  {name:17s} type {kind}  tags {ids}  {p}")
    print("  springs (kPa/um):", {k: s["stiffness"] for k, s in springs.items()},
          f"| Krylov limit {max_krylov} (krylov_maxit_mech)", flush=True)

    # 1. The scanned heart and the surfaces of the loads and springs.
    mesh, tags, fibres, sheets, owners = read_heart(device)
    print(f"{mesh.n_points} nodes, {mesh.n_cells} tets on {device}, read in "
          f"{time.time() - t0:.0f} s", flush=True)

    # 2. Tissue, loads and supports.
    simulation = Mechanics(mesh, passive_material(tags, mregions, "isochoric"),
                           axes=MaterialAxes(f=fibres, s=sheets),
                           boundary=loads_and_supports(mesh, owners, pressures, springs),
                           bulk_modulus=None, quadrature_order=2,
                           quadrature_rule=centroid(mesh), chunk_size=32768)

    # 3. Unloading: the geometry the pressures inflate back onto the scan.
    cavities = {c: mesh.face_set(s).connectivity for c, s in CAVITIES.items()}
    unloading = Unloading(simulation, cavities=cavities, volume_tol=VOLUME_TOL,
                          newton_rtol=1e-6, max_newton=15, max_load_step=0.1,
                          max_krylov=max_krylov, reference_continuation=False)
    unloaded = unloading.run()
    loaded, inflated = unloading.loaded, simulation.deformed()
    fields = simulation.cell_fields()
    minutes = (time.time() - t0) / 60

    # 4. Against the reference: cavity volumes and the unloaded nodes.
    run = unloading_run(case)
    target, ref_unloaded = unloading_volumes(run / "unloading.log")
    ref = unloaded_nodes(run, device)
    distance = (unloaded - ref).norm(dim=1)
    moved = (ref - loaded).norm(dim=1)
    print(f"\n{'converged' if unloading.converged else 'NOT converged'} in "
          f"{unloading.iterations} iterations, {minutes:.0f} min")
    print("cavity volume (mL)   scanned  (ref)   unloaded   reference  diff   re-inflated")
    volumes = {}
    for i, (c, s) in enumerate(CAVITIES.items()):
        tri = mesh.face_set(s).connectivity
        v = [enclosed_volume(x, tri) / 1e3 for x in (loaded, unloaded, inflated)]     # mL
        volumes[c] = dict(scanned=v[0], scanned_reference=target[i], unloaded=v[1],
                          unloaded_reference=ref_unloaded[i], reinflated=v[2])
        print(f"  {c[:2].upper():4s} {v[0]:10.2f} ({target[i]:6.2f}) {v[1]:9.2f} "
              f"{ref_unloaded[i]:10.2f} {v[1] - ref_unloaded[i]:+6.2f} {v[2]:11.2f}")
    q = torch.quantile(distance.float(), torch.tensor([0.5, 0.95], device=device)).tolist()
    print(f"distance to the reference unloaded nodes: median {q[0]:.3f} mm, 95% {q[1]:.3f} mm, "
          f"max {float(distance.max()):.3f} mm (the reference moved them by up to "
          f"{float(moved.max()):.2f} mm)")
    error = fields["volume_error"]
    print(f"elements changing volume by more than {LOCAL_VOLUME_TOL:.0%}: "
          f"{int((error > LOCAL_VOLUME_TOL).sum())} of {mesh.n_cells}")

    # 5. Meshes for ParaView and as .pts/.elem/.lon (um), and the numbers.
    out.mkdir(parents=True, exist_ok=True)
    elements = dict(elemTag=tags, fiber=fibres, sheet=sheets)
    write_vtk(out / "loaded.vtk", 1000.0 * loaded, mesh.cells, cell_data=elements)
    write_vtk(out / "unloaded.vtk", 1000.0 * unloaded, mesh.cells,
              cell_data={**elements, "jacobian": fields["jacobian"],
                         "volume_error": fields["volume_error"]},
              point_data=dict(displacement=1000.0 * simulation.displacement,
                              reinflation_error=1000.0 * (inflated - loaded),
                              distance_to_reference_um=1000.0 * distance))
    write_carp(out / "unloaded", unloaded, mesh.cells, tags, fibres, sheets)
    (out / "comparison.json").write_text(json.dumps(dict(
        combination=case, converged=bool(unloading.converged), iterations=unloading.iterations,
        minutes=round(minutes, 1), volume_tol=VOLUME_TOL, max_krylov=max_krylov,
        volumes_ml=volumes,
        distance_to_reference_mm=dict(median=q[0], p95=q[1], max=float(distance.max())),
        reference_displacement_max_mm=float(moved.max()),
        pressures_kPa=pressures, springs_kPa_per_um=springs,
        regions={k: dict(type=t, tags=i, params=p) for k, (t, i, p) in mregions.items()}),
        indent=2) + "\n")
    print(f"wrote {out}", flush=True)
    return out


def main():
    case = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    device = torch.device(sys.argv[2] if len(sys.argv) > 2 else
                          ("cuda:0" if torch.cuda.is_available() else "cpu"))
    unload_case(case, device)


if __name__ == "__main__":
    main()
