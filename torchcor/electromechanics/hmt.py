"""Hunter, McCulloch and ter Keurs (1998) active contraction, batched on the GPU.

    Hunter, McCulloch and ter Keurs, "Modelling the mechanical properties of
    cardiac muscle", Prog. Biophys. Mol. Biol. 69 (1998) 289-331,
    doi:10.1016/S0079-6107(98)00013-3.

The "HMT" model: calcium binding to troponin C (paper eq. 2), tropomyosin
kinetics (eq. 4), length-dependent isometric tension (eqs. 9-12) and the
fading-memory crossbridge model (eq. 19), with the lengthening branch of
Niederer, Hunter and Smith (2006) so that it can be used in electromechanics
(see below).  Calcium and fibre stretch go in, active tension comes out.
Everything is a tensor of shape ``(n,)`` over nodes.

    Niederer, Hunter and Smith, "A quantitative analysis of cardiac myocyte
    relaxation: a simulation study", Biophys. J. 90 (2006) 1697-1722,
    doi:10.1529/biophysj.105.069534, eq. 21.

It is a drop-in replacement for :class:`~torchcor.electromechanics.land.LandModel`:
the same constructor, the same methods and the same units -- calcium
micromolar, stretch dimensionless, stretch rate and rate constants per
millisecond, time milliseconds, tension kilopascal.  The paper works in
seconds, so every rate constant here is its value divided by 1000.

The hereditary integral of eq. 19 has a sum-of-exponentials kernel (eq. 14),
so it is carried as three ordinary differential equations,

    Q = Q_1 + Q_2 + Q_3,    dQ_i/dt = A_i dlambda/dt - alpha_i Q_i,

which is the same integral, differentiated.

The parameters are the paper's fit for rat ventricular muscle at 22 C
(section 2.5).  Its tropomyosin rate alpha_0 = 2/s makes relaxation slow --
about a fifth of peak tension remains 1 s into an isometric twitch (Fig. 18)
-- so at physiological pacing rates successive twitches overlap.

The one change to the 1998 model is lengthening.  Its tension law,
``T/To = (1 + aQ)/(1 - Q)``, is Hill's force-velocity relation, fitted to
shortening (Q < 0).  Applied to lengthening it has a pole at Q = 1 and, before
that, passes ``T = gamma To``, the most tension eq. 2 allows, where the
unbinding rate of bound calcium turns negative.  Lengthening at only 1/s, as
in diastolic filling, gets there in 9 ms.  Niederer et al. (2006) keep the law
for Q < 0 and replace it for Q >= 0 by ``(1 + (2 + a)Q)/(1 + Q)``.  Together
the two branches are

    T/To = 1 + (1 + a) Q / (1 + |Q|),

which has the same value and slope at Q = 0, leaves shortening and isometric
contraction unchanged, and stays between -a and 2 + a.  With 2 + a < gamma,
which the model checks, calcium unbinding stays positive however fast the
fibre lengthens.

Against the paper: Fig. 5(b), bound calcium under the eq. 1 transient, is
reproduced, as is the tension left 1 s into the isometric twitch (Fig. 18).
The rise of that twitch is not: the paper peaks at 92 kPa at 210 ms, this model
at 98 kPa at 93 ms.  The figure cannot come from the equations as published.
Inverting eq. 2 on its bound calcium gives T/To from 0.13 to 1.97 through the
twitch, where eq. 19 at fixed length gives exactly 1, so the paper's
simulation contained something it does not describe.  The CellML encoding of
the model uses the same equations and is itself marked as not runnable.

Limits of the model, not of this implementation:

* Fast shortening drives the tension at most ``a To`` negative, as it does
  briefly in the paper's own length steps (Fig. 18).
* Stretch is not clamped.  n, C50 and To are linear in lambda (eqs. 9-12),
  fitted over about 0.8 to 1.3 (Fig. 10).
"""

import torch

#: State order, stacked into one tensor as in ``LandModel``.
CAB, Z, Q1, Q2, Q3 = range(5)
N_STATES = 5


class HMTParameters:
    """Model constants, defaulting to the paper's model summary (section 2.5)."""

    def __init__(self, **overrides):
        # Calcium binding to troponin C (eq. 2).
        self.rho_0 = 0.1         # 100 /s/uM, binding                [1/(ms uM)]
        self.rho_1 = 0.163       # 163 /s, unbinding at zero tension [1/ms]
        self.gamma = 2.6         # unbinding stops at T = gamma To   [-]
        self.Cab_max = 2.26      # bound calcium at saturation       [uM]
        # Thin filament (eqs. 4, 9, 11, 12).
        self.alpha_0 = 0.002     # 2 /s, tropomyosin movement        [1/ms]
        self.T_ref = 100.0       # isometric tension, lambda = 1     [kPa]
        self.n_ref = 6.9         # Hill coefficient, lambda = 1      [-]
        self.pC50_ref = 6.2      # -log10 of C50 in M, lambda = 1    [-]
        self.beta_0 = 1.45       # length dependence of To           [-]
        self.beta_1 = 1.95       # length dependence of n            [-]
        self.beta_2 = 0.31       # length dependence of pC50         [-]
        # Crossbridges, the fading memory model (eq. 19).  NHS (2006) refit
        # these for their own model; these are the 1998 values.
        self.a = 0.5             # force-velocity curvature          [-]
        self.A_1 = 50.0          # slow recovery weight              [-]
        self.A_2 = 175.0         # fast recovery weights             [-]
        self.A_3 = 175.0
        self.alpha_1 = 0.033     # 33 /s, slow recovery rate         [1/ms]
        self.alpha_2 = 2.85      # 2850 /s, fast recovery rates      [1/ms]
        self.alpha_3 = 2.85
        for name, value in overrides.items():
            if not hasattr(self, name):
                raise Exception(f"unknown HMT parameter {name!r}")
            setattr(self, name, float(value))

    @property
    def A(self):
        return (self.A_1, self.A_2, self.A_3)

    @property
    def alpha(self):
        return (self.alpha_1, self.alpha_2, self.alpha_3)


def _phi(x):
    """``(1 - exp(-x)) / x``, continued to its limit 1 at ``x = 0``."""
    small = x.abs() < 1e-6
    safe = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 1.0 - 0.5 * x, -torch.expm1(-safe) / safe)


class HMTModel:
    """Active tension over ``n`` nodes, interchangeable with ``LandModel``."""

    def __init__(self, n, device=None, dtype=torch.float64, parameters=None):
        self.n = int(n)
        self.dtype = dtype
        self.p = parameters if parameters is not None else HMTParameters()
        if not 2.0 + self.p.a < self.p.gamma:
            raise Exception(f"need 2 + a < gamma so that lengthening cannot stop "
                            f"calcium unbinding, got a = {self.p.a:g}, "
                            f"gamma = {self.p.gamma:g}")
        self.state = torch.zeros((N_STATES, self.n), device=device, dtype=dtype)
        self.device = self.state.device        # resolved: "cuda" -> cuda:0

    # ----- readable views on the stacked state ----- #
    @property
    def Cab(self):
        """Calcium bound to troponin C, micromolar."""
        return self.state[CAB]

    @property
    def z(self):
        """Fraction of actin sites available for crossbridge binding."""
        return self.state[Z]

    @property
    def Q(self):
        """The fading-memory integral of eq. 19, summed over its three terms."""
        return self.state[Q1:].sum(dim=0)

    # ----- initial conditions ----- #
    def reset(self):
        """All states zero: the equilibrium at zero calcium and held length."""
        self.state.zero_()
        return self

    def steady_state(self, calcium, stretch=1.0):
        """Set the state to its exact equilibrium at constant calcium and length.

        With the stretch held every Q_i decays to zero, so T = To and the
        unbinding rate is ``rho_1 (1 - 1/gamma)``.  Bound calcium then follows
        from eq. 3 and site availability from eq. 5.
        """
        p = self.p
        ca = self._broadcast(calcium).clamp_min(0.0)
        lam = self._broadcast(stretch)
        bind = p.rho_0 * ca
        cab = bind * p.Cab_max / (bind + p.rho_1 * (1.0 - 1.0 / p.gamma))  # eq. 3
        r = self._hill(cab, lam)
        zero = torch.zeros_like(cab)
        self.state = torch.stack([cab, r / (1.0 + r), zero, zero, zero])  # eq. 5
        return self

    def settle(self, calcium, stretch=1.0, dt=0.1, tol=1e-12, max_steps=2_000_000):
        """Integrate to equilibrium.  Prefer :meth:`steady_state`, which is exact."""
        ca = self._broadcast(calcium)
        lam = self._broadcast(stretch)
        zero = torch.zeros_like(lam)
        check = max(1, int(round(1.0 / dt)))          # check ~ once per ms
        for taken in range(1, max_steps + 1):
            previous = self.state.clone()
            self.state = self._advance(self.state, ca, lam, zero, dt)
            if taken % check == 0:
                if (self.state - previous).abs().max().item() < tol * dt:
                    return taken
        raise Exception(f"HMT state did not settle in {max_steps} steps at "
                        f"calcium {float(ca.max()):g} uM")

    # ----- the model ----- #
    def _broadcast(self, value):
        """``value`` as one entry per node, on the model's device and dtype.

        A scalar or a single value is repeated over the nodes; anything else
        must already have exactly ``n`` entries.
        """
        value = torch.as_tensor(value, device=self.device, dtype=self.dtype)
        if value.numel() == 1:
            return value.reshape(()).expand(self.n).clone()  # autodiff rejects expanded views
        if value.shape != (self.n,):
            raise Exception(f"expected a scalar or {self.n} values, got shape "
                            f"{tuple(value.shape)}")
        return value

    def _hill(self, cab, lam):
        """``(Cab / C50) ** n`` with the length-dependent n and C50 of eqs. 11-12."""
        p = self.p
        n = p.n_ref * (1.0 + p.beta_1 * (lam - 1.0))
        c50 = 10.0 ** (6.0 - p.pC50_ref * (1.0 + p.beta_2 * (lam - 1.0)))  # uM
        return (cab.clamp_min(0.0) / c50) ** n

    def _ratio(self, q):
        """``T / To`` from the fading-memory integral, NHS (2006) eq. 21.

        ``(1 + aQ)/(1 - Q)`` for shortening, as in eq. 19, and
        ``(1 + (2 + a)Q)/(1 + Q)`` for lengthening, written as one expression.
        """
        return 1.0 + (1.0 + self.p.a) * q / (1.0 + q.abs())

    def _coefficients(self, state, ca, lam, dlam_dt):
        """Every equation is linear in its own state: ``dx/dt = source - decay x``.

        Troponin (eq. 2) unbinds more slowly the closer the tension is to
        ``gamma To``, which is how shortening releases calcium.  Tropomyosin
        (eq. 4) follows bound calcium.  Each Q_i is driven by the stretch rate.
        """
        p = self.p
        bind = p.rho_0 * ca.clamp_min(0.0)
        unbind = p.rho_1 * (1.0 - self._ratio(state[Q1:].sum(dim=0)) / p.gamma)
        r = self._hill(state[CAB], lam)
        source = torch.stack([bind * p.Cab_max, p.alpha_0 * r,
                              *(A_i * dlam_dt for A_i in p.A)])
        decay = torch.stack([bind + unbind, p.alpha_0 * (1.0 + r),
                             *(torch.full_like(r, a_i) for a_i in p.alpha)])
        return source, decay

    def _rates(self, state, ca, lam, dlam_dt):
        """Time derivatives of the five states (eqs. 2, 4 and 19)."""
        source, decay = self._coefficients(state, ca, lam, dlam_dt)
        return source - decay * state

    def _advance(self, state, ca, lam, dlam_dt, dt):
        """One exponential (Rush-Larsen) step.

        Each equation is solved exactly with its source and decay frozen at the
        start of the step.  Every decay is positive (for bound calcium because
        ``T/To < 2 + a < gamma``), so no state can overshoot its own equilibrium
        at any dt; forward Euler would need dt < 0.7 ms for the fast crossbridge
        rate alpha_2 = 2.85/ms.  That is all it guarantees.  The equations are
        coupled through those frozen coefficients (Cab drives z, Q sets the
        unbinding of Cab), so the step is first order, dt still sets its
        accuracy, and the stability of the coupled update is not proven.
        """
        source, decay = self._coefficients(state, ca, lam, dlam_dt)
        return state + dt * _phi(decay * dt) * (source - decay * state)

    def isometric_tension(self, stretch=1.0, state=None):
        """``To``, the tension at the current activation and length (eq. 9)."""
        state = self.state if state is None else state
        lam = self._broadcast(stretch)
        return self.p.T_ref * (1.0 + self.p.beta_0 * (lam - 1.0)) * state[Z]

    def tension(self, stretch=1.0, state=None):
        """Active tension in kPa (eq. 19; NHS eq. 21), without advancing anything."""
        state = self.state if state is None else state
        return (self.isometric_tension(stretch, state)
                * self._ratio(state[Q1:].sum(dim=0)))

    def active_stiffness(self, stretch=1.0, state=None):
        """Active stiffness ``Ka = d(dTa/dt)/d(dlambda/dt)``, in kPa.

        Regazzoni and Quarteroni, CMAME 373 (2021) 113506, eq. (44), as in
        ``LandModel``.  With ``Ta = To (1 + (1 + a) Q/(1 + |Q|))`` and the
        stretch rate entering only the Q_i equations, with coefficient A_i each,

            Ka = To (1 + a)/(1 + |Q|)^2 sum_i A_i
                 + T_ref beta_0 z (1 + (1 + a) Q/(1 + |Q|)),

        the crossbridge response and the explicit length dependence of To.
        """
        state = self.state if state is None else state
        q = state[Q1:].sum(dim=0)
        p = self.p
        crossbridge = (self.isometric_tension(stretch, state) * (1.0 + p.a)
                       / (1.0 + q.abs()) ** 2 * sum(p.A))
        explicit = p.T_ref * p.beta_0 * state[Z] * self._ratio(q)
        return crossbridge + explicit

    def tension_rate(self, calcium, stretch, dlam_dt, state=None):
        """``dTa/dt`` along the model's own dynamics, for checking ``Ka``.

        Forward-mode autodiff of :meth:`tension` gives both parts exactly and
        in any dtype, and stays independent of the hand-derived form in
        :meth:`active_stiffness`.
        """
        state = self.state if state is None else state
        lam = self._broadcast(stretch)
        rate = self._broadcast(dlam_dt)
        r_dot = self._rates(state, self._broadcast(calcium), lam, rate)
        # Directional derivative of tension along (r_dot, lambda_dot).
        _, ta_dot = torch.func.jvp(lambda r, l: self.tension(l, r),
                                   (state, lam), (r_dot, rate))
        return ta_dot

    # ----- stepping ----- #
    def trial(self, calcium, stretch, dlam_dt, dt):
        """Tension after one step, leaving the committed state untouched."""
        state = self._advance(self.state, self._broadcast(calcium),
                              self._broadcast(stretch),
                              self._broadcast(dlam_dt), dt)
        return self.tension(stretch, state=state)

    def step(self, calcium, stretch, dlam_dt, dt):
        """Advance one step and return the tension of the new state."""
        self.state = self._advance(self.state, self._broadcast(calcium),
                                   self._broadcast(stretch),
                                   self._broadcast(dlam_dt), dt)
        return self.tension(stretch)

    # ----- checkpointing, for a mechanics step that has to be retried ----- #
    def checkpoint(self):
        return self.state.clone()

    def restore(self, state):
        self.state.copy_(state)
        return self
