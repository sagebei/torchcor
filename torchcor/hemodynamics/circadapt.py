"""CircAdapt 2015 vascular ring driven by four chamber pressures.

Nonlinear tubes and peripheral beds follow Augustin et al. (2021), Appendix A,
https://arxiv.org/abs/2009.08802. The inertial valve law follows the published
CircAdapt 2015 model (Walmsley et al., PLoS Comput Biol 11, e1004284, S6).
The equations are independently expressed here as a small NumPy ODE system.

External pressures use mmHg, volumes mL, flows mL/s and time seconds. Geometry
parameters use explicitly named mm and mm² fields and are converted to SI
internally. Input-file parsing and unit or clock conversion are left to the
caller.
"""

from dataclasses import dataclass

import numpy as np


CHAMBERS = ("lv", "rv", "la", "ra")
COMPARTMENTS = ("lv", "ao", "vc", "ra", "rv", "ap", "vp", "la")
OUTFLOWS = ("ao", "sas", "sat", "svn", "ti", "po", "pas", "pat", "pvn", "mi")
MMHG_PA = 133.32236842105263

__all__ = ["CircAdapt", "CircAdaptParameters", "CHAMBERS", "COMPARTMENTS", "OUTFLOWS"]


@dataclass(frozen=True)
class CircAdaptParameters:
    """Physical coefficients and initial volumes of one vascular ring.

    Four tube entries follow AO/AP/VC/VP; six valve entries follow
    AO/systemic venous orifice/TV/PV/pulmonary venous orifice/MV. Chamber
    entries follow :data:`CHAMBERS`, peripheral entries systemic/pulmonary.
    ``valve_open_area_mm2`` includes any specified stenosis; leak areas use
    the same mm² units. Tube reference areas precede valve stenosis.

    As in the CircAdapt 2015 initialization, omitted valve lengths all equal
    the square root of the aortic tube reference area. Omitted initial
    tube volumes equal reference area times length. All physical coefficients
    are explicit; a parameter object requires no external files.
    """

    blood_density_kg_m3: float
    tube_length_mm: tuple[float, ...]
    tube_wall_area_mm2: tuple[float, ...]
    tube_reference_area_mm2: tuple[float, ...]
    tube_reference_pressure_mmhg: tuple[float, ...]
    tube_stiffness_exponent: tuple[float, ...]
    valve_open_area_mm2: tuple[float, ...]
    valve_leak_area_mm2: tuple[float, ...]
    reference_flow_ml_s: float
    peripheral_reference_drop_mmhg: tuple[float, ...]
    peripheral_resistance_factor: tuple[float, ...]
    chamber_wall_volume_ml: tuple[float, ...]
    initial_chamber_volume_ml: tuple[float, ...]
    peripheral_exponent: tuple[float, ...] = (1., 2.)
    valve_length_mm: tuple[float, ...] | None = None
    initial_tube_volume_ml: tuple[float, ...] | None = None


class CircAdapt:
    """Four externally pressured chambers and a closed vascular circulation.

    ``state`` has shape ``(1, 14)``: eight volumes in :data:`COMPARTMENTS`
    order, then six inertial valve flows. ``run`` makes a pure RK4 trial with
    linearly interpolated chamber pressures; ``accept`` commits it explicitly.
    Optional ``volumes`` replace only the initial chamber volumes in
    :data:`CHAMBERS` order. The small ODE system runs on CPU.
    """

    flow_names = OUTFLOWS
    batched = True                   # ``run`` takes several end pressures, (B, 4), at once

    def __init__(self, parameters, volumes=None, *, substep=5e-5):
        if not isinstance(parameters, CircAdaptParameters):
            raise TypeError("parameters must be a CircAdaptParameters object")
        self.parameters = parameters
        self.substep = float(substep)
        if not np.isfinite(self.substep) or self.substep <= 0:
            raise ValueError("substep must be finite and positive")
        p = parameters
        self.rho = self._scalar(p.blood_density_kg_m3, "blood density")
        self.q_ref = self._scalar(p.reference_flow_ml_s, "reference flow")
        self.columns = [COMPARTMENTS.index(c) for c in CHAMBERS]
        self.tube_columns = np.array([1, 5, 2, 6])
        self.length = self._vector(p.tube_length_mm, 4, "tube lengths", positive=True) * 1e-3
        self.wall_area = self._vector(p.tube_wall_area_mm2, 4, "tube wall areas", positive=True) * 1e-6
        self.reference_area = self._vector(p.tube_reference_area_mm2, 4, "tube reference areas", positive=True) * 1e-6
        self.reference_pressure = self._vector(p.tube_reference_pressure_mmhg, 4, "tube reference pressures", positive=True)
        self.exponent = self._vector(p.tube_stiffness_exponent, 4, "tube stiffness exponents", positive=True)
        if (self.exponent <= 3).any():
            raise ValueError("tube stiffness exponents must exceed three")
        self.open_area = self._vector(p.valve_open_area_mm2, 6, "valve open areas", positive=True) * 1e-6
        self.leak_area = self._vector(p.valve_leak_area_mm2, 6, "valve leak areas") * 1e-6
        if (self.leak_area < 0).any() or (self.leak_area > self.open_area).any():
            raise ValueError("valve leak areas must lie between zero and open area")
        self.valve_length = (np.full(6, np.sqrt(self.reference_area[0]))
                             if p.valve_length_mm is None else
                             self._vector(p.valve_length_mm, 6, "valve lengths", positive=True) * 1e-3)
        self.proximal = np.array([0, 2, 3, 4, 6, 7])
        self.distal = np.array([1, 3, 4, 5, 7, 0])
        self.peripheral_reference_drop = self._vector(p.peripheral_reference_drop_mmhg, 2, "peripheral pressure drops", positive=True)
        self.resistance_factor = self._vector(p.peripheral_resistance_factor, 2, "peripheral resistance factors", positive=True)
        self.peripheral_exponent = self._vector(p.peripheral_exponent, 2, "peripheral exponents", positive=True)
        self.wall_volume = self._vector(p.chamber_wall_volume_ml, 4, "chamber wall volumes", positive=True) * 1e-6
        initial = self._four(p.initial_chamber_volume_ml, "initial chamber volumes", positive=True)
        self.state = np.zeros((1, 14))
        self.state[0, self.columns] = initial if volumes is None else self._four(volumes, "volumes", positive=True)
        self.state[0, self.tube_columns] = (self.length * self.reference_area * 1e6
                                           if p.initial_tube_volume_ml is None else
                                           self._vector(p.initial_tube_volume_ml, 4, "initial tube volumes", positive=True))

    @staticmethod
    def _scalar(value, name):
        value = float(value)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
        return value

    @staticmethod
    def _vector(value, size, name, *, positive=False):
        value = np.asarray(value, dtype=float)
        if value.shape != (size,) or not np.isfinite(value).all() or (positive and (value <= 0).any()):
            raise ValueError(f"{name} must contain {size} finite values of the required sign")
        return value.copy()

    @staticmethod
    def _state(value):
        value = np.asarray(value, dtype=float)
        if value.shape != (1, 14) or not np.isfinite(value).all() or (value[0, :8] <= 0).any():
            raise ValueError("state must have shape (1, 14), finite entries and positive volumes")
        return value.copy()

    @staticmethod
    def _four(value, name, *, positive=False):
        value = np.asarray(value, dtype=float)
        if value.shape != (4,) or not np.isfinite(value).all() or (positive and (value <= 0).any()):
            raise ValueError(f"{name} must contain four finite values of the required sign")
        return value

    def chamber_volumes(self, state=None):
        return (self.state if state is None else self._state(state))[0, self.columns].copy()

    def blood_volume(self):
        """Total blood in all eight compartments, in mL."""
        return float(self.state[0, :8].sum())

    def flows(self, chambers, state=None):
        """Instantaneous outflows in ``flow_names`` order, in mL/s."""
        return self.derivatives(self.state if state is None else state, chambers)[1].copy()

    def tube_properties(self, volumes):
        """Tube pressure, area (m2), and characteristic impedance (mmHg s/mL), for
        volumes ``(..., 4)``."""
        volumes = np.asarray(volumes, dtype=float)
        if volumes.shape[-1:] != (4,) or not np.isfinite(volumes).all() or (volumes <= 0).any():
            raise ValueError("tube volumes must contain 4 finite values of the required sign")
        area = volumes * 1e-6 / self.length
        if (area <= 0).any():
            raise RuntimeError("a circulation tube collapsed to nonpositive volume")
        ratio = (self.wall_area + 2 * area) / (self.wall_area + 2 * self.reference_area)
        pressure = self.reference_pressure * ratio ** ((self.exponent - 3) / 3)
        impedance = np.sqrt(2 * self.rho * pressure * MMHG_PA * (self.exponent - 3)
                            / (3 * area * (self.wall_area + 2 * area))) * 1e-6 / MMHG_PA
        return pressure, area, impedance

    def peripheral_flows(self, pressure):
        """Systemic and pulmonary peripheral flows, in mL/s, for tube pressures ``(..., 4)``."""
        drop = np.stack([pressure[..., 0] - pressure[..., 2], pressure[..., 1] - pressure[..., 3]],
                        axis=-1)
        normalized = drop / (self.peripheral_reference_drop * self.resistance_factor)
        return self.q_ref * np.sign(normalized) * abs(normalized) ** self.peripheral_exponent

    def derivatives(self, state, chambers):
        """Return state derivatives and outflow rates without mutation."""
        derivative, carried = self._derivatives(self._state(state), self._four(chambers, "pressures"))
        return derivative, carried[0]

    def _derivatives(self, y, chambers):
        """Derivatives ``(B, 14)`` and outflows ``(B, 10)`` of states ``y`` ``(B, 14)`` at
        chamber pressures ``(4,)`` or ``(B, 4)``; each row is independent."""
        p, area, z = np.empty((len(y), 8)), np.empty((len(y), 8)), np.zeros((len(y), 8))
        p[:, self.columns] = chambers
        if (y[:, self.tube_columns] <= 0).any():
            raise RuntimeError("a circulation tube collapsed to nonpositive volume")
        tube_p, tube_area, tube_z = self.tube_properties(y[:, self.tube_columns])
        p[:, self.tube_columns], area[:, self.tube_columns], z[:, self.tube_columns] = tube_p, tube_area, tube_z
        cavity_v = y[:, self.columns] * 1e-6
        if (cavity_v <= 0).any():
            raise RuntimeError("a cardiac cavity collapsed to nonpositive volume")
        # Eq. 38: cavity long axis and flow cross-section. Chamber pressures
        # are imposed externally and have no wave impedance (Z = 0).
        long_axis = 2 * (cavity_v + self.wall_volume / 2) ** (1 / 3)
        area[:, self.columns] = (cavity_v + self.wall_volume / 10) / long_axis
        peripheral = self.peripheral_flows(tube_p)
        q = y[:, 8:].copy()
        q[:, self.leak_area == 0] = np.maximum(q[:, self.leak_area == 0], 0)
        # Ring edge outflows: AO, systemic bed, SO, TV, PV, pulmonary bed, PO, MV.
        flow = np.stack([q[:, 0], peripheral[:, 0], q[:, 1], q[:, 2], q[:, 3], peripheral[:, 1],
                         q[:, 4], q[:, 5]], axis=1)
        balance = np.roll(flow, 1, axis=1) - flow
        # Tube port pressure adds the characteristic wave impedance times raw
        # net inflow. Peripheral beds themselves see the compliance pressure.
        ports = p + z * balance
        drop = ports[:, self.proximal] - ports[:, self.distal]
        external = np.minimum(area[:, self.proximal], area[:, self.distal])
        forward_area = np.minimum(self.open_area, external)
        backward_area = np.minimum(self.leak_area, external)
        x = 40 * self.rho * q * abs(q) * 1e-12 / forward_area**2
        # As in the released CircAdapt 2015 source: sqrt(x / sqrt(x²+dp²+20Pa²))
        # for forward flow against backward pressure. 20Pa avoids zero division.
        radius = np.sqrt(x * x + (drop * MMHG_PA) ** 2 + 20.0**2)
        closing_fraction = np.sqrt(np.maximum(x / radius, 0.0))
        valve_area = np.where(drop >= 0, forward_area,
                              np.where(q > 0, backward_area + closing_fraction *
                                       (forward_area - backward_area), backward_area))
        # A zero-leak valve tends smoothly to zero area while q->0. Avoid
        # squaring subnormal areas; 1e-16m2 is far below any resolved flow.
        active = valve_area > 1e-16
        safe_area = np.where(active, valve_area, self.open_area)
        upstream = np.where(q >= 0, area[:, self.proximal], area[:, self.distal])
        beta = self.rho / 2 * np.maximum(1 / safe_area**2 - 1 / upstream**2, 0) * 1e-12 / MMHG_PA
        alpha = 1.5 * self.rho * (self.valve_length / safe_area + 0.5 *
                                 (1 / np.sqrt(area[:, self.proximal]) +
                                  1 / np.sqrt(area[:, self.distal]))) * 1e-6 / MMHG_PA
        acceleration = np.where(active, (drop - beta * q * abs(q)) / alpha, 0.0)
        derivative = np.concatenate((balance, acceleration), axis=1)
        carried = np.stack([q[:, 0], peripheral[:, 0], peripheral[:, 0], q[:, 1], q[:, 2],
                            q[:, 3], peripheral[:, 1], peripheral[:, 1], q[:, 4], q[:, 5]], axis=1)
        return derivative, carried

    def run(self, dt, start, end, state=None):
        """Pure RK4 advance with chamber pressures linear in time across the step.

        ``end`` is one set of chamber pressures ``(4,)``, giving the state ``(1, 14)``,
        the chamber volume change ``(4,)`` and the carried volumes ``(10,)``, or several
        ``(B, 4)``, each integrated from the same state, giving one row of each per set.
        """
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        p0 = self._four(start, "start pressures")
        single = np.ndim(end) == 1
        p1 = np.stack([self._four(e, "end pressures") for e in np.atleast_2d(end)])
        y = np.repeat(self._state(self.state if state is None else state), len(p1), axis=0)
        before = y[:, self.columns].copy()
        steps = max(1, int(np.ceil(dt / self.substep - 1e-9)))
        h = dt / steps
        carried = np.zeros((len(y), 10))
        no_leak = 8 + np.flatnonzero(self.leak_area == 0)
        for i in range(steps):
            phase = i / steps
            k1, q1 = self._derivatives(y, p0 + phase * (p1 - p0))
            phalf = p0 + (phase + 0.5 / steps) * (p1 - p0)
            k2, q2 = self._derivatives(y + h * k1 / 2, phalf)
            k3, q3 = self._derivatives(y + h * k2 / 2, phalf)
            k4, q4 = self._derivatives(y + h * k3, p0 + ((i + 1) / steps) * (p1 - p0))
            y += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            y[:, no_leak] = np.maximum(y[:, no_leak], 0.0)
            carried += h * (q1 + 2 * q2 + 2 * q3 + q4) / 6
        if not np.isfinite(y).all() or (y[:, :8] <= 0).any():
            raise RuntimeError("circulation integration produced a nonfinite or collapsed state")
        change = y[:, self.columns] - before
        return (y, change[0], carried[0]) if single else (y, change, carried)

    def accept(self, state, volumes=None):
        """Commit an integrated state; override cavity volumes only at initialization."""
        candidate = self._state(state)
        if volumes is not None:
            candidate[0, self.columns] = self._four(volumes, "volumes", positive=True)
        self.state = candidate

    def pressures(self, chambers, state=None):
        """Compartment pressures (mmHg), including named arterial/venous ports."""
        y = self.state if state is None else self._state(state)
        values = dict(zip(CHAMBERS, self._four(chambers, "pressures")))
        tube_p = self.tube_properties(y[0, self.tube_columns])[0]
        values.update(dict(zip(("ao", "ap", "vc", "vp"), tube_p)))
        values.update(sas=tube_p[0], sat=tube_p[0], pas=tube_p[1], pat=tube_p[1],
                      svn=tube_p[2], pvn=tube_p[3])
        return values
