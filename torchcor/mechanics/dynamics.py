"""First-order generalized-alpha integration of finite-strain mechanics.

Augustin et al. (2021), CMAME 386:114092, Appendix C, eqs. 93--103.  Separate
histories hold displacement, its rate, velocity and acceleration, unlike the
second-order :class:`~torchcor.mechanics.solver.DynamicSolver`.  Trials leave
the accepted histories untouched: ``begin_step``, trial solves, ``accept_trial``.

Units are the problem's: with kPa, mm and ms, 1060 kg/m^3 is 1.06 kPa ms^2/mm^2.
"""

from dataclasses import replace
import time as clock

import numpy as np
import torch

from torchcor.mechanics.mesh import TetMesh
from torchcor.mechanics.solver import QuasiStaticSolver, SolveReport


__all__ = ["FirstOrderDynamicSolver"]


class FirstOrderDynamicSolver(QuasiStaticSolver):
    """Lumped P1 tetrahedral dynamics with transactional load trials.

    Rayleigh damping ``C = mass_damping M + stiffness_damping K_internal(u_n)``
    (units 1/time and time), with ``K_internal`` frozen at the accepted step
    start and excluding follower-pressure stiffness.  Every trial advances from
    the same accepted state; :meth:`solve_trial` returns ``(u, report)``
    without committing, and only a converged trial can be accepted.
    """

    def __init__(self, problem, *, density, rho_infinity=0.0, mass_damping=0.0,
                 stiffness_damping=0.0, displacement=None, velocity=None,
                 displacement_rate=None, acceleration=None, time=0.0, **options):
        if not isinstance(problem.mesh, TetMesh) or problem.mesh.order != 1:
            raise ValueError("first-order lumped dynamics requires P1 tetrahedra")
        for name, value in (("density", density), ("mass_damping", mass_damping),
                            ("stiffness_damping", stiffness_damping)):
            if not np.isfinite(value) or (value <= 0 if name == "density" else value < 0):
                raise ValueError(f"{name} must be finite and "
                                 f"{'positive' if name == 'density' else 'non-negative'}")
        if not np.isfinite(rho_infinity) or not 0.0 <= rho_infinity <= 1.0:
            raise ValueError("rho_infinity must lie in [0, 1]")
        if not np.isfinite(time):
            raise ValueError("initial time must be finite")
        options.setdefault("load_steps", 1)
        options.setdefault("verbose", False)
        super().__init__(problem, **options)
        self.alpha_f = 1.0 / (1.0 + rho_infinity)
        self.alpha_m = (3.0 - rho_infinity) / (2.0 * (1.0 + rho_infinity))
        self.gamma = 0.5 + self.alpha_m - self.alpha_f
        self.mass_damping = float(mass_damping)
        self.stiffness_damping = float(stiffness_damping)
        self.time = float(time)
        self.mass = self._lumped_mass(float(density))
        asm = problem.assembler
        self._diagonal = asm._diag_pos
        self._mass_diagonal = self.mass[asm.rows[self._diagonal]]
        zero = torch.zeros(problem.n_dofs, dtype=problem.dtype, device=problem.device)

        def field(value, name, default):
            out = default.clone() if value is None else value.to(
                device=problem.device, dtype=problem.dtype).clone()
            if out.shape != zero.shape or not bool(torch.isfinite(out).all()):
                raise ValueError(f"initial {name} must be a finite vector of {problem.n_dofs} DOFs")
            return out

        self.displacement = field(displacement, "displacement", problem.apply_dirichlet(zero.clone(), 1.0))
        self.velocity = field(velocity, "velocity", zero)
        self.displacement_rate = field(displacement_rate, "displacement_rate", self.velocity)
        fixed = problem.constraints.mask
        prescribed = problem.apply_dirichlet(self.displacement.clone(), 1.0)
        if bool(((self.displacement - prescribed)[fixed].abs() > problem.bc_atol).any()):
            raise ValueError("initial displacement disagrees with Dirichlet values")
        for name in ("velocity", "displacement_rate"):
            if bool((getattr(self, name)[fixed].abs() > problem.bc_atol).any()):
                raise ValueError(f"initial {name} is nonzero on fixed DOFs")
        self._frozen_stiffness = None
        if acceleration is None:
            residual = problem.evaluate(self.displacement, tangent=False,
                                        velocity=self.velocity, time=self.time)[0]
            residual = residual + self.mass_damping * self.mass * self.velocity
            if self.stiffness_damping and bool(self.velocity.any()):
                K = self._internal_stiffness()
                residual = residual + self.stiffness_damping * (K @ self.velocity)
            self.acceleration = problem.constraints.zero_constrained(-residual / self.mass)
        else:
            self.acceleration = field(acceleration, "acceleration", zero)
            if bool((self.acceleration[fixed].abs() > problem.bc_atol).any()):
                raise ValueError("initial acceleration is nonzero on fixed DOFs")
        self._pending = False
        self.trial_displacement = None
        self.report = None

    def _lumped_mass(self, density):
        p = self.problem
        nodal = torch.zeros(p.mesh.n_points, dtype=p.dtype, device=p.device)
        # Exact for affine P1, whatever the stress quadrature: int N_a = volume/4.
        share = density * p.w_full.sum(dim=1) / 4.0
        nodal.index_add_(0, p.cells.reshape(-1), share[:, None].expand(-1, 4).reshape(-1))
        if not bool((torch.isfinite(nodal) & (nodal > 0)).all()):
            raise ValueError("lumped nodal masses must be finite and positive")
        return nodal.repeat_interleave(3)

    def _internal_stiffness(self):
        p = self.problem
        values = p.evaluate(self.displacement, tangent=True, time=self.time)[1]
        x = p.X + self.displacement.reshape(-1, 3)
        for block, load in enumerate(p.pressures, start=1):
            _, stiffness = load.contribution(x, p.face_elem, 1.0, True, self.time)
            values.index_add_(0, p.assembler.scatter(block), stiffness.reshape(-1))
        return p.assembler.to_csr(values)

    def begin_step(self, dt, time):
        """Begin trials ending at ``time``; the accepted histories stay fixed."""
        if self._pending:
            raise RuntimeError("accept or reject the pending dynamics step first")
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(time):
            raise ValueError("dt must be positive and the end time finite")
        if not np.isclose(time - self.time, dt, rtol=1e-9, atol=1e-10):
            raise ValueError("end time must be the accepted time plus dt")
        if getattr(self, "_dt", None) is not None and not np.isclose(dt, self._dt, rtol=1e-9):
            self.border_response = None           # the mass term of the tangent has changed
        self._dt, self._end_time = float(dt), float(time)
        self._stage_time = self.time + self.alpha_f * dt
        p_bar = self.problem.p_bar
        self._p_bar_start = None if p_bar is None else p_bar.clone()
        self._frozen_stiffness = (self._internal_stiffness()
                                  if self.stiffness_damping else None)
        self._pending = True
        self.trial_displacement = None
        self.report = None

    def _states(self, u):
        dt, af, am, g = self._dt, self.alpha_f, self.alpha_m, self.gamma
        du = u - self.displacement
        rate = du / (g * dt) + ((g - 1.0) / g) * self.displacement_rate
        v = (am / (af * g * dt)) * du \
            + ((g - am) / (g * af)) * self.displacement_rate \
            + ((af - 1.0) / af) * self.velocity
        a = (v - self.velocity) / (g * dt) + ((g - 1.0) / g) * self.acceleration
        return rate, v, a

    def _stage(self, u):
        return self.alpha_f * u + (1.0 - self.alpha_f) * self.displacement

    def _system(self, u, load_factor, tangent):
        _, v, a = self._states(u)
        af, am, dt, g = self.alpha_f, self.alpha_m, self._dt, self.gamma
        v_stage = af * v + (1.0 - af) * self.velocity
        velocity_scale = am / (af * g * dt)
        R, values, info = self.problem.evaluate(
            self._stage(u), 1.0, tangent, velocity=v_stage,
            velocity_scale=velocity_scale, time=self._stage_time)
        inertia = self.mass * (am * a + (1.0 - am) * self.acceleration)
        damping = self.mass_damping * self.mass * v_stage
        if self._frozen_stiffness is not None:
            damping = damping + self.stiffness_damping * (self._frozen_stiffness @ v_stage)
        R = R + inertia + damping
        if tangent:
            values.mul_(af)
            if self._frozen_stiffness is not None:
                values.add_(self._frozen_stiffness.values(),
                            alpha=self.stiffness_damping * am / (g * dt))
            mass_scale = am * am / (af * g * g * dt * dt) \
                + self.mass_damping * am / (g * dt)
            values[self._diagonal] += mass_scale * self._mass_diagonal
        info = replace(info, residual_norm=self.problem.constraints.free_norm(R),
                       internal_norm=torch.maximum(info.internal_norm,
                                                   torch.linalg.vector_norm(inertia + damping)))
        return R, values, info

    def _solve_step(self, u, load_factor):
        p = self.problem
        saved = None if p.p_bar is None else p.p_bar.clone()
        u_start = u.clone()
        u = p.apply_dirichlet(u, 1.0)
        first = None
        for _ in range(self.max_al):
            before = self._newton_count
            ok, u, info = self._newton(u, 1.0)
            if first is None:
                first = self._newton_count - before
            info["step_newton"] = first
            if not ok:
                break
            info["volume_error"] = p.volume_error(self._stage(u))
            if info["volume_error"] <= self.al_tol:
                return True, u, info
            p.update_multipliers(self._stage(u))
        else:
            info["reason"] = "mixed volume constraint iteration limit"
        if saved is not None:
            p.p_bar.copy_(saved)
        self._discard_preconditioner()
        return False, u_start, info

    def solve_trial(self, u=None):
        """Solve a load trial; check both its stage and end configuration."""
        if not self._pending:
            raise RuntimeError("begin_step must precede a dynamics trial")
        t0 = clock.perf_counter()
        self._newton_count = self._krylov_count = 0
        self._eta = self.forcing_initial
        self._previous_norm = None
        saved = None if self.problem.p_bar is None else self.problem.p_bar.clone()
        guess = self.displacement if u is None else u
        ok, out, info = self._solve_step(guess.clone(), 1.0)
        if self.border is not None and (not ok or self._newton_count > self.border_refresh):
            self.border_response = None           # rebuilt at the next trial
        rate, v, a = self._states(out)
        end_j = self.problem.jacobians(out).amin()
        finite, min_j = torch.stack([
            (torch.isfinite(out).all() & torch.isfinite(rate).all()
             & torch.isfinite(v).all() & torch.isfinite(a).all()).to(out.dtype), end_j]).tolist()
        if ok and not (finite and min_j > 0):
            ok = False
            info["reason"] = "non-finite end state" if not finite else "inverted end state"
        if not ok and saved is not None:
            self.problem.p_bar.copy_(saved)
        volume = self.problem.volume_diagnostics(self._stage(out))
        self.report = SolveReport(
            converged=ok, load_factor=1.0 if ok else 0.0, load_steps=int(ok),
            newton_iterations=self._newton_count, linear_iterations=self._krylov_count,
            volume_error=volume["constraint_error"], min_jacobian=min_j,
            residual=info["residual_norm"], wall_time=clock.perf_counter() - t0,
            volume=volume, cutbacks={} if ok else {info.get("reason", "failed trial"): 1})
        self.trial_displacement = out.clone() if ok else None
        return out, self.report

    def accept_trial(self):
        """Commit the last converged pressure trial exactly once."""
        if not self._pending or self.trial_displacement is None:
            raise RuntimeError("there is no converged dynamics trial to accept")
        rate, v, a = self._states(self.trial_displacement)
        self.displacement = self.trial_displacement.clone()
        self.displacement_rate, self.velocity, self.acceleration = rate, v, a
        self.time = self._end_time
        self._pending = False
        self.trial_displacement = None
        self._frozen_stiffness = None

    def reject_step(self):
        """Discard trials and restore the accepted incompressibility multipliers."""
        if self._pending and self._p_bar_start is not None:
            self.problem.p_bar.copy_(self._p_bar_start)
        self._pending = False
        self.trial_displacement = None
        self._frozen_stiffness = None

    def checkpoint(self):
        """Copy accepted histories for a coupled time-step retry."""
        if self._pending:
            raise RuntimeError("checkpoint the accepted state before begin_step")
        names = ("displacement", "displacement_rate", "velocity", "acceleration")
        state = {name: getattr(self, name).clone() for name in names}
        state["time"] = self.time
        state["p_bar"] = None if self.problem.p_bar is None else self.problem.p_bar.clone()
        return state

    def restore(self, state):
        """Restore a checkpoint, discarding any pending pressure trial."""
        self.reject_step()
        for name in ("displacement", "displacement_rate", "velocity", "acceleration"):
            setattr(self, name, state[name].clone())
        self.time = state["time"]
        if state["p_bar"] is not None:
            self.problem.p_bar.copy_(state["p_bar"])
