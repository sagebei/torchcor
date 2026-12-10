"""The HCM3 study: where its files are, and how its input files are read.

ROOT holds the study's data as delivered (data/HCM3): /data/Cristobal unless
CRISTOBAL_ROOT names another folder.  Our results go to RESULTS (unload/<N>,
em/<N>): ROOT/torchcor unless CRISTOBAL_RESULTS names another folder.  Only
input and configuration files are read here -- the
parameter files, cell states and circulation options; the reference run's
outputs, used only to check ours, are read in reference.py.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

from torchcor.hemodynamics import CHAMBERS as CIRCULATION_CHAMBERS, CircAdaptParameters

ROOT = Path(os.environ.get("CRISTOBAL_ROOT", "/data/Cristobal"))
DATA = ROOT / "data/HCM3"
MESH = DATA / "sims_folder"                       # mesh, surfaces, pericardium scaling
NAME = "myocardium_AV_FEC_BB_lvrv"                # the mesh files' base name
STATES = DATA / "HCM3_cycle_states"               # pre-paced cell states
RESULTS = Path(os.environ.get("CRISTOBAL_RESULTS", ROOT / "torchcor"))
UNLOAD_OUT = RESULTS / "unload"
EM_OUT = RESULTS / "em"

MMHG = 0.133322387415                             # kPa per mmHg
CHAMBERS = ("lv", "rv", "la", "ra")               # the parameter file's cavities[0..3]
CAVITIES = {"lv_endo": "LV_endo", "rv_endo": "RV_endo",   # parameter-file name -> surface file
            "la_endo": "LA_endo", "ra_endo": "RA_endo"}
SPRINGS = {"pericardium": "epicardium_for_sim", "RPVs": "RPVs", "SVC": "SVC"}


def unloading_run(case):
    return DATA / f"HCM3_unloading/unloading_{case}"


def cycle_run(case):
    return DATA / f"HCM3_cycle/cycle_{case}"


# ------------------------------------------------------------- file formats
def read_par(path):
    """``key = value`` lines of a .par parameter file, comments dropped."""
    par = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            key, value = (s.strip() for s in line.split("=", 1))
            par[key] = value.strip('"')
    return par


def parameters(text):
    """``"a=1,b=2,flags=ENDO"`` as ``{"a": 1.0, "b": 2.0, "flags": "ENDO"}``."""
    values = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, _, value = item.partition("=")
        try:
            values[name.strip()] = float(value)
        except ValueError:
            values[name.strip()] = value.strip()
    return values


def read_states(path):
    """The sections of a ``.sv`` state file, each ``{name: value}``.

    The file lists the nodal externals (``Vm``, ``Lambda``, ...) under the
    section ``""``, then one section per model -- the ionic model, then each
    plug-in -- headed by the model's name.  Every value line is ``value # name``;
    a ``-`` value, for an external the model does not use, is left out.
    """
    sections, current = {"": {}}, ""
    for line in Path(path).read_text().splitlines():
        value, _, name = line.partition("#")
        value, name = value.strip(), name.strip()
        if not value and not name:
            continue
        if not name:                                  # a section heading
            current = value
            sections[current] = {}
        elif value != "-":
            sections[current][name] = float(value)
    return sections


# ------------------------------------------------------------ the mechanics
def material_regions(par):
    """Material regions: name -> (material type, tags, {parameter: value})."""
    out = {}
    for i in range(int(par["num_mregions"])):
        p = f"mregion[{i}]"
        tags = [int(par[f"{p}.ID[{j}]"]) for j in range(int(par[f"{p}.num_IDs"]))]
        values = dict((k.strip(), float(v)) for k, v in
                      (kv.split("=") for kv in par[f"{p}.params"].split(",")))
        out[par[f"{p}.name"]] = (int(par[f"{p}.type"]), tags, values)
    return out


def boundary_conditions(par):
    """Cavity pressures (kPa) and spring stiffnesses (kPa/um), from mechanic_nbc/_bs."""
    pressures, springs = {}, {}
    for i in range(int(par["num_mechanic_nbc"])):
        p = f"mechanic_nbc[{i}]"
        name = par[f"{p}.name"]
        if f"{p}.pressure" in par:
            pressures[name] = float(par[f"{p}.pressure"])
        k = int(par.get(f"{p}.spring_idx", -1)), int(par.get(f"{p}.nspring_idx", -1))
        if max(k) >= 0:                                 # spring (idx) or normal spring (nidx)
            idx, normal = (k[1], True) if k[1] >= 0 else (k[0], False)
            springs[name] = dict(stiffness=float(par[f"mechanic_bs[{idx}].value"]),
                                 normal_only=normal,
                                 scaled=f"mechanic_bs[{idx}].edidx" in par)
    return pressures, springs


def unloading_inputs(case):
    """The combination's tissue, cavity pressures (kPa), springs and Krylov limit, for unloading.

    From unloading_<N>/final_data/parameters.par.  292 unloading runs were
    archived without final_data/; for those the cycle file is read instead,
    with the pressures from its start pressures cavities[*].p0_cav -- for all
    1071 combinations that have both files, the two give identical tissue,
    springs and pressures.
    """
    unloading = unloading_run(case) / "final_data/parameters.par"
    if unloading.exists():
        par = read_par(unloading)
        pressures, springs = boundary_conditions(par)
        return material_regions(par), pressures, springs, int(par["krylov_maxit_mech"])
    par = read_par(cycle_run(case) / "parameters.par")
    start = {par[f"cavities[{i}].cav_type"]: float(par[f"cavities[{i}].p0_cav"])
             for i in range(int(par["num_cavities"]))}             # mmHg, cav_type 0-3: lv rv la ra
    pressures = {c: MMHG * start[str(i)] for i, c in enumerate(CAVITIES)}
    return (material_regions(par), pressures, boundary_conditions(par)[1],
            int(par["krylov_maxit_mech"]))


# --------------------------------------------------------------- the beats
def case_inputs(case):
    """Everything the beats read from cycle_<N>/parameters.par."""
    run = cycle_run(case)
    par = read_par(run / "parameters.par")
    num = lambda key: float(par[key])
    clock = SimpleNamespace(cycle=num("fcclock.SA_CL"), sa_t0=num("fcclock.SA_t0"),
                            av_delay=num("fcclock.AV_delay"), vv_delay=num("fcclock.VV_delay"),
                            tend=num("tend"))
    # The stretch rate reaches Land once the Newton schedule takes two
    # iterations per step (mech_lambda_upd 2), from circulation beat
    # newton_num_init_beats[0] on: see run_parameter_file.py.
    clock.land_rate_on = clock.sa_t0 + int(par["newton_num_init_beats[0]"]) * clock.cycle
    stimuli = {}
    for i in range(int(par["num_stim"])):
        p = f"stimulus[{i}]"
        if f"{p}.vtx_file" in par:
            stimuli[par[f"{p}.name"]] = dict(strength=num(f"{p}.strength"),
                                             duration=num(f"{p}.duration"),
                                             pulses=int(par[f"{p}.npls"]))
    velocities, passive = {}, []
    for i in range(int(par["num_ekregions"])):
        g = f"gregion[{int(par[f'ekregion[{i}].ID'])}]"
        ids = [int(par[f"{g}.ID[{j}]"]) for j in range(int(par[f"{g}.num_IDs"]))]
        if int(par.get(f"ekregion[{i}].ignore", 0)):
            passive += ids
        else:
            velocities[par[f"{g}.name"]] = (ids, num(f"ekregion[{i}].vel_f"),
                                            num(f"ekregion[{i}].vel_s"),
                                            num(f"ekregion[{i}].vel_n"))
    regions = []
    for i in range(int(par["num_imp_regions"])):
        p = f"imp_region[{i}]"
        if par[f"{p}.im"] == "PASSIVE":
            continue
        state = STATES / par[f"{p}.im_sv_init"].split("/states/", 1)[1]
        if not state.exists():
            raise FileNotFoundError(f"{state}: the pre-paced state of region "
                                    f"{par[f'{p}.name']} (im_sv_init {par[f'{p}.im_sv_init']})")
        regions.append(dict(
            name=par[f"{p}.name"], model=par[f"{p}.im"],
            tags=[int(par[f"{p}.ID[{j}]"]) for j in range(int(par[f"{p}.num_IDs"]))],
            cell=parameters(par[f"{p}.im_param"]), land=parameters(par[f"{p}.plug_param"]),
            states=read_states(state)))
    start = {CHAMBERS[int(par[f"cavities[{i}].cav_type"])]: num(f"cavities[{i}].p0_cav")
             for i in range(int(par["num_cavities"]))}
    return SimpleNamespace(case=case, run=run, par=par, clock=clock, stimuli=stimuli,
                           velocities=velocities, passive=passive, regions=regions,
                           start=start, mregions=material_regions(par),
                           springs=boundary_conditions(par)[1])


def circadapt_parameters(options):
    """:class:`CircAdaptParameters` from a ``cvs_options.json`` file or dictionary.

    Tubes are AO, AP, VC, VP; their reference areas are the aortic and
    pulmonary valve areas and the systemic and pulmonary venous orifice areas.
    Valves are AO, systemic venous orifice, TV, PV, pulmonary venous orifice,
    MV; a valve's open area allows for its stenosis, and the venous orifices,
    having no valve, leak as freely as they open.  The file's valve leak
    fields are in m^2 although labelled mm^2.
    """
    if isinstance(options, (str, Path)):
        options = json.loads(Path(options).read_text())
    for field, expected in (("Tube model [resistance,wk2,wk3,wk4,circadapt]", "circadapt"),
                            ("Valve model [diode,tanh,liang,mynard,circadapt]", "circadapt"),
                            ("CircAdapt version [2012,2015]", "2015")):
        if str(options.get(field, expected)) != expected:
            raise ValueError(f"{field} must be {expected}")
    if any(options.get(f"{name} area [mm2]", 0) for name in
           ("Atrial septal defect", "Ventricular septal defect", "Ductus arteriosus")):
        raise ValueError("shunts are not part of this closed circulation")
    tubes = ("AO", "AP", "VC", "VP")
    open_area, leak_area = [], []
    for name in ("Aortic", "Systemic orifices", "Tricuspid", "Pulmonary",
                 "Pulmonary orifices", "Mitral"):
        if "orifices" in name:
            area = options[f"{name} area [mm2]"]
            open_area.append(area)
            leak_area.append(area)
        else:
            area = options[f"{name} valve area [mm2]"]
            open_area.append(area * (1 - options.get(f"{name} valve stenosis [pct.]", 0.0) / 100))
            leak_area.append(options.get(f"{name} valve leak [mm2]", 0.0) * 1e6)
    return CircAdaptParameters(
        blood_density_kg_m3=options["Blood density [kg/m3]"],
        tube_length_mm=tuple(options[f"{t} length [mm]"] for t in tubes),
        tube_wall_area_mm2=tuple(options[f"{t} wall area [mm2]"] for t in tubes),
        tube_reference_area_mm2=tuple(options[f"{n} [mm2]"] for n in (
            "Aortic valve area", "Pulmonary valve area",
            "Systemic orifices area", "Pulmonary orifices area")),
        tube_reference_pressure_mmhg=tuple(options[f"{t} reference pressure [mmHg]"] for t in tubes),
        tube_stiffness_exponent=tuple(options[f"{n} stiffness exponent [-]"] for n in (
            "Arterial", "Pulmonary artery", "Venous", "Pulmonary vein")),
        valve_open_area_mm2=tuple(open_area),
        valve_leak_area_mm2=tuple(leak_area),
        reference_flow_ml_s=options["Mean systemic flow at rest [m3/s]"] * 1e6,
        peripheral_reference_drop_mmhg=tuple(options[f"{n} pressure drop [mmHg]"]
                                             for n in ("Systemic", "Pulmonary")),
        peripheral_resistance_factor=tuple(options[f"{n} resistance factor [-]"]
                                           for n in ("Systemic", "Pulmonary")),
        chamber_wall_volume_ml=tuple(options[f"{c.upper()} wall volume [ml]"]
                                     for c in CIRCULATION_CHAMBERS),
        initial_chamber_volume_ml=tuple(options[f"{c.upper()} volume [ml]"]
                                        for c in CIRCULATION_CHAMBERS))
