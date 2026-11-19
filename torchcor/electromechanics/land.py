"""Land et al. (2017) active contraction, batched on the GPU.

    Land, Park-Holohan, Smith, dos Remedios, Kentish and Niederer,
    "A model of cardiac contraction based on novel measurements of tension
    development in human cardiomyocytes", J. Mol. Cell. Cardiol. 106 (2017)
    68-83, doi:10.1016/j.yjmcc.2017.03.008.

Six ordinary differential equations (paper eqs. 47-52) driven by cytosolic
calcium and, when the tissue deforms, by fibre stretch and stretch rate.  The
output is active tension (eq. 53).  Everything is a tensor of shape ``(n,)``
over nodes, so one instance covers a whole mesh and never leaves the device.

Units, which are the reference implementation's: calcium micromolar, stretch
dimensionless, stretch rate and rate constants per millisecond, time
milliseconds, tension kilopascal.

The rate equations and length dependence follow the published model and
the parameter sets in Appendix B.
"""

import torch

#: State order.  A single stacked tensor keeps checkpointing and restoring to
#: one slice, which is what mechanics iteration needs.
XS, XW, TRPN, TMBLOCKED, ZETAS, ZETAW = range(6)
N_STATES = 6


class LandParameters:
    """Model constants, defaulting to the paper's whole-organ column.

    ``LandParameters.skinned()`` gives the skinned-myocyte column instead; the
    two differ only in the five values Appendix B lists twice.

    A constant is a number, or a tensor of one value per node for tissue whose
    regions differ -- the reference tension of the left and right ventricles,
    say.  Every equation is elementwise, so the two mix freely.
    """

    def __init__(self, **overrides):
        # Shared between both columns (Appendix B).
        self.k_TRPN = 0.1        # koff        [1/ms]
        self.n_TRPN = 2.0        # TRPN_n      [-]
        self.TRPN_50 = 0.35      # perm50      [-]
        self.r_s = 0.25          # dr, duty ratio                     [-]
        self.r_w = 0.5           # wfrac                              [-]
        self.gamma_s = 0.0085    # gamma,   distortion decay, S state [-]
        self.gamma_w = 0.615     # gamma_wu, distortion decay, W state[-]
        self.phi = 2.23          # phi                                [-]
        self.A_eff = 25.0        # TOT_A                              [-]
        self.beta_0 = 2.3        # length dependence of tension       [-]
        self.beta_1 = -2.4       # length dependence of calcium sensitivity
        # Whole-organ column.
        self.ca50 = 0.805        # [Ca]T50_ref [uM]
        self.n_Tm = 5.0          # nperm       [-]
        self.k_u = 1.0           # ktm_unblock [1/ms]
        self.k_uw = 0.182        # 0.026 * nu, nu = 7                 [1/ms]
        self.k_ws = 0.012        # 0.004 * mu, mu = 3                 [1/ms]
        self.T_ref = 120.0       # Tref        [kPa]
        for name, value in overrides.items():
            if not hasattr(self, name):
                raise Exception(f"unknown Land parameter {name!r}")
            setattr(self, name, value if isinstance(value, torch.Tensor) else float(value))

    @classmethod
    def skinned(cls, **overrides):
        """The skinned-myocyte column of Appendix B."""
        return cls(**{"ca50": 2.5, "n_Tm": 2.2, "T_ref": 40.5,
                      "k_uw": 0.026, "k_ws": 0.004, **overrides})

    # ----- quantities derived once, paper eqs. 58-63 ----- #
    @property
    def k_wu(self):
        return self.k_uw * (1.0 / self.r_w - 1.0) - self.k_ws          # eq. 59

    @property
    def k_su(self):
        return self.k_ws * (1.0 / self.r_s - 1.0) * self.r_w           # eq. 60

    @property
    def A(self):
        """Instantaneous distortion per unit stretch, A_s = A_w (eq. 58)."""
        return self.A_eff * self.r_s / ((1.0 - self.r_s) * self.r_w + self.r_s)

    @property
    def c_w(self):
        return (self.phi * self.k_uw * (1.0 - self.r_s) * (1.0 - self.r_w)
                / ((1.0 - self.r_s) * self.r_w))                       # eq. 62

    @property
    def c_s(self):
        return (self.phi * self.k_ws * (1.0 - self.r_s) * self.r_w
                / self.r_s)                                            # eq. 63

    @property
    def k_b(self):
        """Tropomyosin blocking rate, eq. 61."""
        return (self.k_u * self.TRPN_50 ** self.n_Tm
                / (1.0 - self.r_s - (1.0 - self.r_s) * self.r_w))


class LandModel:
    """Active tension over ``n`` nodes.

    The tension scaling h(lambda) follows the paper:
    ``h = max(0, 1 + beta_0 (lam_m + min(lam_m, 0.87) - 1.87))`` with
    ``lam_m = min(lambda, 1.2)`` (eqs. 30-31), which gives h(1) = 1 exactly so
    that tension equals T_ref at maximal calcium, as the paper requires.

    ``integrator="forward_euler"`` preserves the default discretization.
    ``"rush_larsen"`` integrates each affine state equation with the other
    states held at their old values. Both schemes update all states together.

    ``velocity=False`` drops the stretch-rate input of the distortion
    equations (51-52), so tension depends on length but not on shortening
    velocity, the model's isometric response at every instant.  The active
    stiffness then loses its distortion term with it.
    """

    def __init__(self, n, device=None, dtype=torch.float64, parameters=None,
                 integrator="forward_euler", velocity=True):
        if integrator not in ("forward_euler", "rush_larsen"):
            raise ValueError("integrator must be 'forward_euler' or 'rush_larsen'")
        self.n = int(n)
        self.dtype = dtype
        self.p = parameters if parameters is not None else LandParameters()
        self.integrator = integrator
        self.velocity = bool(velocity)
        self.state = torch.zeros((N_STATES, self.n), device=device, dtype=dtype)
        self.device = self.state.device        # resolved: "cuda" -> cuda:0

    # ----- readable views on the stacked state ----- #
    @property
    def XS(self):
        """Post-powerstroke, force-generating crossbridges."""
        return self.state[XS]

    @property
    def XW(self):
        """Pre-powerstroke, weakly bound crossbridges."""
        return self.state[XW]

    @property
    def TRPN(self):
        """Fraction of troponin C with calcium bound."""
        return self.state[TRPN]

    @property
    def blocked(self):
        """Fraction of myosin binding sites blocked by tropomyosin."""
        return self.state[TMBLOCKED]

    @property
    def ZETAS(self):
        """Mean distortion of post-powerstroke crossbridges."""
        return self.state[ZETAS]

    @property
    def ZETAW(self):
        """Mean distortion of pre-powerstroke crossbridges."""
        return self.state[ZETAW]

    # ----- initial conditions ----- #
    def reset(self):
        """All states zero, which is what the reference implementation uses.

        This is not an equilibrium: with no calcium bound and no tropomyosin
        blocking, every binding site is available and crossbridges cycle
        immediately, so tension rises and falls again over the first few
        hundred milliseconds before settling.  ``settle`` avoids that.
        """
        self.state.zero_()
        return self

    def steady_state(self, calcium, stretch=1.0):
        """Set the state to its exact equilibrium at constant calcium and length.

        Solved in closed form rather than integrated.  With the stretch held,
        both distortions vanish and troponin settles at

            TRPN = r / (1 + r),   r = ([Ca]/ca50(lambda)) ** n_TRPN,

        after which the blocked, pre- and post-powerstroke fractions satisfy a
        linear system whose solution is a single expression in the blocked
        fraction B.  It is written per B, not per unblocked fraction U, because
        at zero calcium B/U overflows float32 and the result became inf * 0.

        This replaces integrating to equilibrium, which was not merely slower:
        the blocked-state rate is ``k_b * min(100, TRPN ** (-n_Tm/2)) * U`` and
        starts at 100 times ``k_b``, so for the skinned parameters an 0.1 ms
        step diverged -- 2.648, then -1.723, reaching -149 by the tenth step.
        A closed form has no step to choose and no stability condition.
        """
        p = self.p
        ca = self._broadcast(calcium)
        lam = self._broadcast(stretch)

        ca50 = p.ca50 + p.beta_1 * (torch.clamp(lam, max=1.2) - 1.0)
        r = (ca / ca50).clamp_min(0.0) ** p.n_TRPN
        trpn = r / (1.0 + r)

        # Eq. 48 at rest, with the same rate cap as _rates:
        #     k_b min(100, TRPN^(-n_Tm/2)) U = k_u TRPN^(n_Tm/2) B.
        half = p.n_Tm / 2.0
        trpn_safe = trpn.clamp_min(1e-30)
        block = p.k_b * torch.clamp(trpn_safe ** (-half), max=100.0)
        unblock = p.k_u * trpn_safe ** half
        g = unblock / block                                       # U = g * B
        a = p.k_uw / (p.k_wu + p.k_ws)                            # W = a * U
        b = p.k_ws * a / p.k_su                                   # S = b * U
        blocked = 1.0 / (1.0 + (1.0 + a + b) * g)                 # B + U + W + S = 1
        u = g * blocked

        zero = torch.zeros_like(u)
        self.state = torch.stack([b * u, a * u, trpn, blocked, zero, zero])
        return self

    def settle(self, calcium, stretch=1.0, dt=0.01, tol=1e-12, max_steps=2_000_000):
        """Integrate to equilibrium.  Prefer :meth:`steady_state`, which is exact.

        Retained to check that closed form against the integrator.  The default
        step is small because the blocked-state rate is stiff from an
        unequilibrated start; ``steady_state`` avoids the question entirely.
        """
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
        raise Exception(f"Land state did not settle in {max_steps} steps at "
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

    def _rates(self, state, ca, lam, dlam_dt):
        """Time derivatives of the six states (paper eqs. 47-52)."""
        p = self.p
        s, w, trpn, blocked = state[XS], state[XW], state[TRPN], state[TMBLOCKED]
        zs, zw = state[ZETAS], state[ZETAW]
        if not self.velocity:
            dlam_dt = torch.zeros_like(dlam_dt)

        lam_m = torch.clamp(lam, max=1.2)
        # Calcium sensitivity shifts with length (eq. 29).
        ca50 = p.ca50 + p.beta_1 * (lam_m - 1.0)
        d_trpn = p.k_TRPN * ((ca / ca50).clamp_min(0.0) ** p.n_TRPN
                             * (1.0 - trpn) - trpn)                    # eq. 47

        # Tropomyosin (eq. 48).  The reference caps TRPN^(-n_Tm/2) at 100 for
        # numerical stability, which matters because TRPN starts at zero.
        half = p.n_Tm / 2.0
        trpn_safe = trpn.clamp_min(1e-30)
        unblock = torch.clamp(trpn_safe ** (-half), max=100.0)
        u = (1.0 - blocked) - w - s                                    # eq. 55
        d_blocked = p.k_b * unblock * u - p.k_u * trpn_safe ** half * blocked

        # Distortion-dependent unbinding (eqs. 56-57).
        gamma_su = p.gamma_s * torch.maximum(zs.clamp_min(0.0),
                                             (-zs - 1.0).clamp_min(0.0))
        gamma_wu = p.gamma_w * zw.abs()

        d_w = p.k_uw * u - p.k_wu * w - p.k_ws * w - gamma_wu * w      # eq. 49
        d_s = p.k_ws * w - p.k_su * s - gamma_su * s                   # eq. 50
        d_zw = p.A * dlam_dt - p.c_w * zw                              # eq. 51
        d_zs = p.A * dlam_dt - p.c_s * zs                              # eq. 52

        return torch.stack([d_s, d_w, d_trpn, d_blocked, d_zs, d_zw])

    def _advance(self, state, ca, lam, dlam_dt, dt):
        """Advance with forward Euler or a scalar affine Rush-Larsen step.

        Each state equation is affine
        in its own state when the other five states and inputs are frozen.
        Rush-Larsen integrates that scalar affine equation exactly, preserving
        the simultaneous update of all six old states.
        """
        rates = self._rates(state, ca, lam, dlam_dt)
        if self.integrator == "forward_euler":
            return state + dt * rates
        x = dt * self._state_slopes(state, ca, lam)
        small = x.abs() < 1e-7
        denominator = torch.where(small, torch.ones_like(x), x)
        factor = torch.where(small, 1.0 + x / 2.0 + x * x / 6.0,
                             torch.expm1(x) / denominator)
        return state + dt * rates * factor

    def _state_slopes(self, state, ca, lam):
        """Partial derivative of each rate with respect to its own old state."""
        p = self.p
        trpn = state[TRPN].clamp_min(1e-30)
        zs, zw = state[ZETAS], state[ZETAW]
        gamma_su = p.gamma_s * torch.maximum(zs.clamp_min(0.0),
                                             (-zs - 1.0).clamp_min(0.0))
        gamma_wu = p.gamma_w * zw.abs()
        ca50 = p.ca50 + p.beta_1 * (lam.clamp_max(1.2) - 1.0)
        binding = (ca / ca50).clamp_min(0.0) ** p.n_TRPN
        half = p.n_Tm / 2.0
        blocked = (p.k_b * torch.clamp(trpn ** (-half), max=100.0)
                   + p.k_u * trpn ** half)
        return torch.stack([-p.k_su - gamma_su,
                            -p.k_uw - p.k_wu - p.k_ws - gamma_wu,
                            -p.k_TRPN * (1.0 + binding), -blocked,
                            -p.c_s * torch.ones_like(zs),
                            -p.c_w * torch.ones_like(zw)])

    def _overlap(self, lam):
        """h(lambda), the length dependence of maximal tension (eq. 32)."""
        lam_m = torch.clamp(lam, max=1.2)
        h = 1.0 + self.p.beta_0 * (lam_m + torch.clamp(lam_m, max=0.87) - 1.87)
        return h.clamp_min(0.0)                                    # eqs. 30-31

    def _overlap_derivative(self, lam):
        """dh/dlambda of :meth:`_overlap`, exactly.

        ``h = 1 + beta_0 (lam_m + min(lam_m, 0.87) - 1.87)`` with
        ``lam_m = min(lam, 1.2)``, so the slope is ``2 beta_0`` below 0.87,
        ``beta_0`` between 0.87 and 1.2, and zero outside -- above 1.2 because
        ``lam_m`` stops moving, below the clamp because ``h`` is held at zero.
        """
        lam_m = torch.clamp(lam, max=1.2)
        beta_0 = torch.zeros_like(lam) + self.p.beta_0          # a number or one per node
        slope = torch.where(lam_m < 0.87, 2.0 * beta_0, beta_0)
        slope = torch.where(lam < 1.2, slope, torch.zeros_like(lam))
        return torch.where(self._overlap(lam) > 0.0, slope, torch.zeros_like(lam))

    def active_stiffness(self, stretch=1.0, state=None):
        """Active stiffness ``Ka = d(dTa/dt)/d(dlambda/dt)``, in kPa.

        Regazzoni and Quarteroni, CMAME 373 (2021) 113506, eq. (44):

            Ka = grad_r g . dh/dlambda_dot  +  dg/dlambda,

        for a tension written as ``Ta = g(r, lambda)`` with states ``r`` obeying
        ``r_dot = h(r, lambda, lambda_dot)``.  For this model the stretch rate
        enters only the two distortion equations, with coefficient ``A`` each,
        and ``g`` depends on the stretch only through the overlap ``h(lambda)``:

            Ka = h(lambda) T_ref/r_s (A_s XS + A_w XW)          (their eq. 50)
                 + h'(lambda) T_ref/r_s ((1 + zeta_s) XS + zeta_w XW).

        The first term is the distortion response; the second is the explicit
        length dependence, which eq. (44) keeps and eq. (42) drops.  Each
        derivative appears exactly once.  Verified against a difference
        quotient of the tension rate in ``benchmark.verification``.
        """
        state = self.state if state is None else state
        lam = self._broadcast(stretch)
        scale = self.p.T_ref / self.p.r_s
        distortion = self._overlap(lam) * scale * self.p.A * (state[XS] + state[XW])
        if not self.velocity:
            distortion = torch.zeros_like(distortion)
        explicit = self._overlap_derivative(lam) * scale * (
            state[XS] * (state[ZETAS] + 1.0) + state[XW] * state[ZETAW])
        return distortion + explicit

    def tension_rate(self, calcium, stretch, dlam_dt, state=None):
        """``dTa/dt`` along the model's own dynamics, for checking ``Ka``.

        The tension is ``Ta = g(r(t), lambda(t))``, so its rate has *two*
        parts, and both are needed or differentiating this with respect to the
        stretch rate returns eq. (50) rather than eq. (44):

            dTa/dt = grad_r g . r_dot  +  dg/dlambda . lambda_dot.

        Forward-mode autodiff of :meth:`tension` gives both parts exactly and
        in any dtype -- difference quotients lost most of their digits in
        float32 -- and stays independent of the hand-derived ``h'`` that
        :meth:`active_stiffness` uses.
        """
        state = self.state if state is None else state
        lam = self._broadcast(stretch)
        rate = self._broadcast(dlam_dt)
        r_dot = self._rates(state, self._broadcast(calcium), lam, rate)
        # Directional derivative of tension along (r_dot, lambda_dot).
        _, ta_dot = torch.func.jvp(lambda r, l: self.tension(l, r),
                                   (state, lam), (r_dot, rate))
        return ta_dot

    def tension(self, stretch=1.0, state=None):
        """Active tension in kPa (eq. 53), without advancing anything."""
        state = self.state if state is None else state
        lam = self._broadcast(stretch)
        return (self._overlap(lam) * (self.p.T_ref / self.p.r_s)
                * (state[XS] * (state[ZETAS] + 1.0) + state[XW] * state[ZETAW]))

    # ----- stepping ----- #
    def trial(self, calcium, stretch, dlam_dt, dt):
        """Tension after one step, leaving the committed state untouched.

        Mechanics iterates within a time step, so tension has to be evaluable
        repeatedly at trial stretches without the model advancing each time.
        """
        advanced = self._advance(self.state, self._broadcast(calcium),
                                 self._broadcast(stretch), self._broadcast(dlam_dt), dt)
        return self.tension(stretch, advanced)

    def step(self, calcium, stretch, dlam_dt, dt):
        """Advance one step and return the tension of the new state."""
        self.state = self._advance(self.state, self._broadcast(calcium),
                                   self._broadcast(stretch), self._broadcast(dlam_dt), dt)
        return self.tension(stretch)

    # ----- checkpointing, for a mechanics step that has to be retried ----- #
    def checkpoint(self):
        return self.state.clone()

    def restore(self, state):
        self.state.copy_(state)
        return self
