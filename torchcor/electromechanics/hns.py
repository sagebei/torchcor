"""Hunter, Nash and Sands (1997) active tension, batched on the GPU.

    Hunter, Nash and Sands, "Computational electromechanics of the heart", in
    Computational Biology of the Heart, eds. Panfilov and Holden, Wiley (1997)
    346-407.

The steady-state law: a Hill curve in cytosolic calcium, scaled linearly with
fibre stretch, with no state of its own,

    Ta = T_ref x/(1 + x) [1 + eta l (lambda - 1)],   x = (c/c50)^n,   c > c_thr,
    Ta = 0,                                                            c <= c_thr.

It is discontinuous at ``c_thr``.  ``lambda`` is the stretch the caller passes;
the form of Ashton's mechanics benchmarks (v5, eq. 16) uses the isochoric fibre
stretch ``J^(-1/3) |F f0|``, the active stress there being
``S_a = Ta / I4f f0 f0^T`` (``StabilizedActiveStressMaterial(stress_measure=
"kirchhoff")``).

It has the contract of :class:`~torchcor.electromechanics.land.LandModel` --
``step``, ``trial``, ``tension``, ``active_stiffness``, ``checkpoint`` and
``restore`` -- and its units: calcium micromolar, stretch dimensionless, time
milliseconds, tension kilopascal.  Having no dynamics, its ``state`` is the
calcium it last read, one value per node, so ``tension(stretch)`` and a
retried mechanics step behave as they do for the other models.
"""

import torch


class HNSParameters:
    """Model constants, defaulting to Ashton's benchmarks (v5, Table 7)."""

    def __init__(self, **overrides):
        self.T_ref = 125.0       # maximal tension         [kPa]
        self.c50 = 1.0           # half-activation calcium [uM]
        self.c_thr = 0.2         # no tension at or below  [uM]
        self.n = 2.0             # Hill coefficient        [-]
        self.eta = 1.45          # length dependence       [-]
        self.l = 1.9             # length-dependence slope [-]
        for name, value in overrides.items():
            if not hasattr(self, name):
                raise Exception(f"unknown HNS parameter {name!r}")
            setattr(self, name, value if isinstance(value, torch.Tensor) else float(value))


class HNSModel:
    """Active tension over ``n`` nodes, interchangeable with ``LandModel``."""

    def __init__(self, n, device=None, dtype=torch.float64, parameters=None):
        self.n = int(n)
        self.dtype = dtype
        self.p = parameters if parameters is not None else HNSParameters()
        self.state = torch.zeros((1, self.n), device=device, dtype=dtype)
        self.device = self.state.device        # resolved: "cuda" -> cuda:0

    @property
    def calcium(self):
        """The calcium the law last read, micromolar."""
        return self.state[0]

    def reset(self):
        """Zero calcium: no tension."""
        self.state.zero_()
        return self

    def steady_state(self, calcium, stretch=1.0):
        """Read ``calcium``; the law is its own steady state."""
        self.state = self._broadcast(calcium).reshape(1, self.n).clone()
        return self

    def _broadcast(self, value):
        """``value`` as one entry per node, on the model's device and dtype."""
        value = torch.as_tensor(value, device=self.device, dtype=self.dtype)
        if value.numel() == 1:
            return value.reshape(()).expand(self.n).clone()
        if value.shape != (self.n,):
            raise Exception(f"expected a scalar or {self.n} values, got shape "
                            f"{tuple(value.shape)}")
        return value

    def _activation(self, calcium):
        """``T_ref x/(1 + x)`` above the threshold, zero at or below it."""
        p = self.p
        x = (calcium.clamp_min(0.0) / p.c50) ** p.n
        return torch.where(calcium > p.c_thr, p.T_ref * x / (1.0 + x), torch.zeros_like(x))

    def tension(self, stretch=1.0, state=None):
        """Active tension in kPa at the calcium last read, without changing it."""
        calcium = (self.state if state is None else state)[0]
        p = self.p
        return self._activation(calcium) * (1.0 + p.eta * p.l * (self._broadcast(stretch) - 1.0))

    def active_stiffness(self, stretch=1.0, state=None):
        """``Ka = dTa/dlambda`` in kPa, the only stretch dependence of a stateless law.

        Regazzoni and Quarteroni, CMAME 373 (2021) 113506, eq. (44), as in
        ``LandModel``: with no states the distortion term is absent and the
        explicit length dependence ``T_ref x/(1 + x) eta l`` is all of it.
        """
        calcium = (self.state if state is None else state)[0]
        return self._activation(calcium) * (self.p.eta * self.p.l)

    def trial(self, calcium, stretch, dlam_dt, dt):
        """Tension at ``calcium`` and ``stretch``, leaving the state untouched."""
        return self.tension(stretch, self._broadcast(calcium).reshape(1, self.n))

    def step(self, calcium, stretch, dlam_dt, dt):
        """Read ``calcium`` and return the tension; ``dlam_dt`` and ``dt`` are unused."""
        self.state = self._broadcast(calcium).reshape(1, self.n).clone()
        return self.tension(stretch)

    # ----- checkpointing, for a mechanics step that has to be retried ----- #
    def checkpoint(self):
        return self.state.clone()

    def restore(self, state):
        self.state.copy_(state)
        return self
