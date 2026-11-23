"""Korakianitis & Shi (2006) closed-loop circulation driven by four chamber pressures.

    T. Korakianitis and Y. Shi, "A concentrated parameter model for the human
    cardiovascular system including heart valve dynamics and atrioventricular
    interaction", Med. Eng. Phys. 28 (2006) 613-628.

The circulation is one ring of ten compartments, four heart chambers and six
vessels, each draining into the next, as in ModularCirc's
``KorakianitisMixedModel`` and :mod:`torchcor.hemodynamics.KSModel`:

    lv -ao-> sas -> sat -> svn -> ra -ti-> rv -po-> pas -> pat -> pvn -> la -mi-> lv

Here the chamber pressures are inputs, supplied by a 3D heart, and only the
vessels and valves are modelled (paper Eqs. 13, 18-23):

    vessel pressure   p = (V - V_ref) / C
    vessel outflow    L dq/dt = p - p_next - R q          (sas, sat, pas, pat)
                      q = (p - p_next) / R                 (svn, pvn: L = 0)
    valve flow        q = CQ sqrt(dp)          dp >= 0
                      q = -CQ RRA sqrt(-dp)    dp < 0      (RRA = 0: closed)
    volume            dV/dt = q_in - q_out

Two options give the variant of Ashton's mechanics benchmarks (v5, eqs. 1-8):

* ``valve_law="diode"``: the resistive diode of Regazzoni et al., J. Comput.
  Phys. 457 (2022) 111083, ``q = dp / R``, ``R = R_open`` for ``dp >= 0`` and
  ``R_closed`` otherwise;
* ``chamber_model``: chambers modelled here, 0D, rather than supplied, each a
  time-varying elastance with activation ``A(t)`` in [0, 1],

      p = A E_act (V - V_ref) + w E_pas (exp(k_pas (V - V_ref)) - 1),

  ``w = 1`` (``passive_weighting="constant"``, Korakianitis-Shi) or ``1 - A``
  (``"complementary"``, Regazzoni et al.).  The other chambers stay inputs.

The systemic and pulmonary artery resistances lump artery, arteriole and
capillary (paper Eq. 21, whose driving pressure is the artery's own, p_sat).
Like ``KorakianitisMixedModel``, this omits the paper's leaflet-angle valve
dynamics (Eqs. 15-17) and annulus (KG diaphragm) motion (Eqs. 7-12); the latter
is a motion of the heart itself, which a 3D heart resolves.

Units are the paper's: mmHg, mL, s; R in mmHg s/mL, C in mL/mmHg, L in
mmHg s^2/mL, CQ in mL/(s mmHg^0.5).  The interface matches
:class:`~torchcor.hemodynamics.CircAdapt`, so either drives
:class:`~torchcor.electromechanics.heart.CavityPressures`.
"""

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

CHAMBERS = ("lv", "rv", "la", "ra")
COMPARTMENTS = ("lv", "sas", "sat", "svn", "ra", "rv", "pas", "pat", "pvn", "la")
OUTFLOWS = ("ao", "sas", "sat", "svn", "ti", "po", "pas", "pat", "pvn", "mi")
VESSELS = ("sas", "sat", "svn", "pas", "pat", "pvn")
VALVES = ("ao", "ti", "po", "mi")          # outflows of lv, ra, rv, la

#: Inertance at or below this is a purely resistive vessel, as in ModularCirc.
INERTANCE_FLOOR = 1e-11

__all__ = ["KorakianitisShi", "KorakianitisShiParameters", "ChamberElastance", "CHAMBERS",
           "COMPARTMENTS", "OUTFLOWS", "VESSELS", "VALVES"]

_CHAMBER = [COMPARTMENTS.index(c) for c in CHAMBERS]
_VESSEL = [COMPARTMENTS.index(v) for v in VESSELS]
_VALVE = [OUTFLOWS.index(v) for v in VALVES]


@dataclass(frozen=True)
class ChamberElastance:
    """A 0D chamber: elastances, reference volume and activation timing.

    ``A`` is a raised cosine rising over ``rise`` and falling over ``fall``,
    starting ``onset`` after the beat begins, in a beat shifted ``delay`` early:
    with ``s = (t + delay) mod period - onset``, ``A = (1 - cos(pi phase))/2``
    for ``phase = s/rise`` (``s < rise``) or ``1 + (s - rise)/fall`` while
    ``0 <= s < rise + fall``, and zero otherwise.
    """

    e_act: float                 # mmHg/mL
    e_pas: float                 # mmHg
    k_pas: float                 # 1/mL
    v_ref: float                 # mL
    onset: float = 0.0           # s
    rise: float = 0.3            # s
    fall: float = 0.15           # s
    delay: float = 0.0           # s

    @classmethod
    def ventricle(cls, e_act, e_pas, k_pas, v_ref, t_peak, t_end):
        """Contraction to ``t_peak``, relaxed by ``t_end`` (Korakianitis-Shi T_vcp, T_vrp)."""
        return cls(e_act, e_pas, k_pas, v_ref, 0.0, t_peak, t_end - t_peak, 0.0)

    @classmethod
    def atrium(cls, e_act, e_pas, k_pas, v_ref, delay, start, width):
        """A ``1 - cos(2 pi (s - start)/width)`` pulse of ``width`` in a beat shifted ``delay`` early."""
        return cls(e_act, e_pas, k_pas, v_ref, start, 0.5 * width, 0.5 * width, delay)


@dataclass(frozen=True)
class KorakianitisShiParameters:
    """Vessel and valve coefficients and initial volumes.

    Vessel entries follow :data:`VESSELS`, valve entries :data:`VALVES`,
    chamber entries :data:`CHAMBERS`.  ``valve_regurgitant_area_ratio`` is the
    backward flow coefficient relative to the forward one (0: no backflow).
    The orifice law needs the flow coefficients and ratios, the diode law the
    open and closed resistances.  ``initial_vessel_flow`` starts the inertial
    vessels.  ``chamber_model`` maps chamber names to :class:`ChamberElastance`.
    """

    vessel_resistance: tuple[float, ...]        # mmHg s/mL
    vessel_compliance: tuple[float, ...]        # mL/mmHg
    vessel_inertance: tuple[float, ...]         # mmHg s^2/mL
    vessel_reference_volume: tuple[float, ...]  # mL
    initial_vessel_volume: tuple[float, ...]    # mL
    initial_chamber_volume: tuple[float, ...]   # mL
    valve_flow_coefficient: tuple[float, ...] = None   # mL/(s mmHg^0.5)
    valve_regurgitant_area_ratio: tuple[float, ...] = None
    valve_law: str = "orifice"                  # or "diode"
    valve_open_resistance: tuple[float, ...] = None    # mmHg s/mL
    valve_closed_resistance: tuple[float, ...] = None  # mmHg s/mL
    initial_vessel_flow: tuple[float, ...] = (0.0,) * 6  # mL/s
    chamber_model: dict = field(default_factory=dict)
    passive_weighting: str = "constant"         # or "complementary"
    period: float = 1.0                         # s

    @classmethod
    def paper(cls):
        """Korakianitis & Shi (2006) Tables 1-2, initial volumes as ModularCirc.

        Artery resistances lump artery, arteriole and capillary:
        0.05 + 0.5 + 0.52 (systemic) and 0.01 + 0.05 + 0.25 (pulmonary).
        """
        return cls(vessel_resistance=(0.003, 0.05 + 0.5 + 0.52, 0.075, 0.002, 0.01 + 0.05 + 0.25, 0.006),
                   vessel_compliance=(0.08, 1.6, 20.5, 0.18, 3.8, 20.5),
                   vessel_inertance=(6.2e-5, 0.0017, 0.0, 5.2e-5, 0.0017, 0.0),
                   vessel_reference_volume=(0.0,) * 6,
                   initial_vessel_volume=(450.0, 0.0, 0.0, 200.0, 0.0, 0.0),
                   valve_flow_coefficient=(350.0, 400.0, 350.0, 400.0),
                   valve_regurgitant_area_ratio=(0.0,) * 4,
                   initial_chamber_volume=(50.0, 100.0, 0.0, 0.0))

    @classmethod
    def from_toml(cls, path):
        """Read the ``[vessels.*]``, ``[valves.*]`` and ``chambers.*.v`` entries of a KSParam.toml.

        An entry is a number or a table whose ``value`` is used.  Chamber
        elastances and timing are ignored: the chamber pressures are inputs.
        """
        data = tomllib.loads(Path(path).read_text())
        value = lambda x: float(x["value"] if isinstance(x, dict) else x)
        vessel = lambda key: tuple(value(data["vessels"][v][key]) for v in VESSELS)
        return cls(vessel_resistance=vessel("r"), vessel_compliance=vessel("c"),
                   vessel_inertance=vessel("l"), vessel_reference_volume=vessel("v_ref"),
                   initial_vessel_volume=vessel("v"),
                   valve_flow_coefficient=tuple(value(data["valves"][v]["CQ"]) for v in VALVES),
                   valve_regurgitant_area_ratio=tuple(value(data["valves"][v]["RRA"]) for v in VALVES),
                   initial_chamber_volume=tuple(value(data["chambers"][c]["v"]) for c in CHAMBERS))

    def with_vessel_pressures(self, pressures):
        """The same circulation with vessels starting at ``pressures`` (mmHg, :data:`VESSELS` order)."""
        p = np.asarray(pressures, dtype=float)
        if p.shape != (6,) or not np.isfinite(p).all():
            raise ValueError("vessel pressures must contain six finite values")
        volume = np.asarray(self.vessel_reference_volume) + np.asarray(self.vessel_compliance) * p
        return replace(self, initial_vessel_volume=tuple(volume.tolist()))


class KorakianitisShi:
    """The Korakianitis-Shi vascular ring around externally pressured chambers.

    ``state`` has shape ``(1, 21)``: ten volumes in :data:`COMPARTMENTS` order,
    then ten outflows in :data:`OUTFLOWS` order, of which only the inertial
    vessel flows are state variables (the others are kept at zero and
    recomputed from pressures), then the time.  ``run`` makes a pure RK4 trial
    with the external chamber pressures linear in time across the step;
    ``accept`` commits it.  The external chambers, :attr:`external`, are those
    of :data:`CHAMBERS` not in ``chamber_model``; pressures and volumes passed
    in or out are theirs, in that order.  Optional ``volumes`` replace their
    initial volumes.  The default 20 us substep keeps the valve-closure chatter
    of the square-root orifice law below 0.01 mmHg.
    """

    flow_names = OUTFLOWS

    def __init__(self, parameters, volumes=None, *, substep=2e-5):
        if not isinstance(parameters, KorakianitisShiParameters):
            raise TypeError("parameters must be a KorakianitisShiParameters object")
        self.parameters = p = parameters
        self.substep = float(substep)
        if not np.isfinite(self.substep) or self.substep <= 0:
            raise ValueError("substep must be finite and positive")
        r = self._vector(p.vessel_resistance, 6, "vessel resistances", positive=True)
        c = self._vector(p.vessel_compliance, 6, "vessel compliances", positive=True)
        l = self._vector(p.vessel_inertance, 6, "vessel inertances")
        if (l < 0).any():
            raise ValueError("vessel inertances must be non-negative")
        if p.valve_law not in ("orifice", "diode"):
            raise ValueError("valve_law must be 'orifice' or 'diode'")
        if p.passive_weighting not in ("constant", "complementary"):
            raise ValueError("passive_weighting must be 'constant' or 'complementary'")
        unknown = set(p.chamber_model) - set(CHAMBERS)
        if unknown:
            raise ValueError(f"chamber_model names unknown chambers {sorted(unknown)}")
        self.diode = p.valve_law == "diode"
        if self.diode:
            r_open = self._vector(p.valve_open_resistance, 4, "valve open resistances", positive=True)
            r_closed = self._vector(p.valve_closed_resistance, 4, "valve closed resistances", positive=True)
            cq, rra = np.zeros(4), np.zeros(4)
        else:
            cq = self._vector(p.valve_flow_coefficient, 4, "valve flow coefficients", positive=True)
            rra = self._vector(p.valve_regurgitant_area_ratio, 4, "valve regurgitant area ratios")
            if (rra < 0).any() or (rra > 1).any():
                raise ValueError("valve regurgitant area ratios must lie in [0, 1]")
            r_open = r_closed = np.ones(4)
        self.period = float(p.period)
        if not np.isfinite(self.period) or self.period <= 0:
            raise ValueError("period must be finite and positive")
        self.complementary = p.passive_weighting == "complementary"
        self.external = tuple(c for c in CHAMBERS if c not in p.chamber_model)
        self._external = [_CHAMBER[CHAMBERS.index(c)] for c in self.external]
        self.chambers = [(_CHAMBER[CHAMBERS.index(c)], m) for c, m in p.chamber_model.items()]
        # Ring-wide coefficient arrays; entries that do not apply are inert.
        self.elastance = np.zeros(10)
        self.reference = np.zeros(10)
        self.resistance = np.ones(10)
        self.inertance = np.ones(10)
        self.cq = np.zeros(10)
        self.rra = np.zeros(10)
        self.elastance[_VESSEL] = 1.0 / c
        self.reference[_VESSEL] = self._vector(p.vessel_reference_volume, 6, "vessel reference volumes")
        self.resistance[_VESSEL] = r
        inertial = l > INERTANCE_FLOOR
        self.inertial = np.zeros(10, bool)
        self.inertial[np.asarray(_VESSEL)[inertial]] = True
        self.inertance[np.asarray(_VESSEL)[inertial]] = l[inertial]
        self.valve = np.zeros(10, bool)
        self.valve[_VALVE] = True
        self.cq[_VALVE], self.rra[_VALVE] = cq, rra
        self.r_open, self.r_closed = np.ones(10), np.ones(10)
        self.r_open[_VALVE], self.r_closed[_VALVE] = r_open, r_closed
        self.state = np.zeros((1, 21))
        self.state[0, _VESSEL] = self._vector(p.initial_vessel_volume, 6, "initial vessel volumes")
        self.state[0, _CHAMBER] = self._vector(p.initial_chamber_volume, 4, "initial chamber volumes")
        if volumes is not None:
            self.state[0, self._external] = self._four(volumes, "chamber volumes")
        flow = self._vector(p.initial_vessel_flow, 6, "initial vessel flows")
        vessel_flow = 10 + np.asarray([OUTFLOWS.index(v) for v in VESSELS])
        self.state[0, vessel_flow[inertial]] = flow[inertial]

    @staticmethod
    def _vector(value, size, name, *, positive=False):
        value = np.asarray(value, dtype=float)
        if value.shape != (size,) or not np.isfinite(value).all() or (positive and (value <= 0).any()):
            raise ValueError(f"{name} must contain {size} finite values of the required sign")
        return value.copy()

    def _four(self, value, name):
        """One value per external chamber (four by default)."""
        return self._vector(value, len(self.external), name)

    @staticmethod
    def _state(value):
        value = np.asarray(value, dtype=float)
        if value.shape != (1, 21) or not np.isfinite(value).all():
            raise ValueError("state must have shape (1, 21) and finite entries")
        return value.copy()

    def chamber_volumes(self, state=None):
        """Volumes of the external chambers."""
        return (self.state if state is None else self._state(state))[0, self._external].copy()

    def activation(self, model, t):
        """``A(t)`` of a :class:`ChamberElastance`."""
        s = (t + model.delay) % self.period - model.onset
        phase = s / model.rise if s < model.rise else 1.0 + (s - model.rise) / model.fall
        return 0.5 * (1.0 - np.cos(np.pi * phase)) if 0.0 <= s and phase < 2.0 else 0.0

    def blood_volume(self):
        """Total blood in all ten compartments, in mL."""
        return float(self.state[0, :10].sum())

    def _pressures(self, y, chambers):
        p = self.elastance * (y[:10] - self.reference)
        p[self._external] = chambers
        for i, m in self.chambers:
            a = self.activation(m, y[20])
            excess = y[i] - m.v_ref
            p[i] = (a * m.e_act * excess
                    + ((1.0 - a) if self.complementary else 1.0) * m.e_pas * np.expm1(m.k_pas * excess))
        return p

    def _derivatives(self, state, chambers):
        y = np.asarray(state, dtype=float).reshape(21)
        p = self._pressures(y, chambers)
        drop = p - np.roll(p, -1)                          # towards the next compartment
        if self.diode:
            valve = drop / np.where(drop >= 0.0, self.r_open, self.r_closed)
        else:
            valve = self.cq * np.sqrt(np.abs(drop)) * np.where(drop >= 0.0, 1.0, -self.rra)
        flow = np.where(self.valve, valve, np.where(self.inertial, y[10:20], drop / self.resistance))
        d_volume = np.roll(flow, 1) - flow                 # closed ring: blood conserved
        d_flow = np.where(self.inertial, (drop - self.resistance * flow) / self.inertance, 0.0)
        return np.concatenate((d_volume, d_flow, [1.0])).reshape(1, 21), flow

    def derivatives(self, state, chambers):
        """State derivative and outflows (mL/s, :data:`OUTFLOWS` order), without mutation."""
        return self._derivatives(self._state(state), self._four(chambers, "pressures"))

    def flows(self, chambers, state=None):
        """Instantaneous outflows in ``flow_names`` order, in mL/s."""
        return self.derivatives(self.state if state is None else state, chambers)[1].copy()

    def run(self, dt, start, end, state=None):
        """Pure RK4 advance over ``dt`` seconds, external pressures linear from ``start`` to ``end``.

        Returns the new state, the change of the external chamber volumes and
        the volume each outflow carried, integrated on the RK4 stage weights.
        """
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        p0, p1 = self._four(start, "start pressures"), self._four(end, "end pressures")
        y = self._state(self.state if state is None else state)
        before = self.chamber_volumes(y)
        steps = max(1, int(np.ceil(dt / self.substep - 1e-9)))
        h = dt / steps
        carried = np.zeros(10)
        for i in range(steps):
            k1, q1 = self._derivatives(y, p0 + (i / steps) * (p1 - p0))
            middle = p0 + ((i + 0.5) / steps) * (p1 - p0)
            k2, q2 = self._derivatives(y + h * k1 / 2, middle)
            k3, q3 = self._derivatives(y + h * k2 / 2, middle)
            k4, q4 = self._derivatives(y + h * k3, p0 + ((i + 1) / steps) * (p1 - p0))
            y += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            carried += h * (q1 + 2 * q2 + 2 * q3 + q4) / 6
        if not np.isfinite(y).all():
            raise RuntimeError("circulation integration produced a nonfinite state")
        return y, self.chamber_volumes(y) - before, carried

    def accept(self, state, volumes=None):
        """Commit an integrated state; override chamber volumes only at initialization."""
        candidate = self._state(state)
        if volumes is not None:
            candidate[0, self._external] = self._four(volumes, "volumes")
        self.state = candidate

    def pressures(self, chambers, state=None):
        """Compartment pressures (mmHg) by name: the four chambers and six vessels.

        ``chambers`` are the external chambers' pressures; 0D chambers are computed.
        """
        y = (self.state if state is None else self._state(state))[0]
        return dict(zip(COMPARTMENTS, self._pressures(y, self._four(chambers, "pressures")).tolist()))
