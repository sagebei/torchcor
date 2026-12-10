"""Nonlinear driver for :mod:`torchcor.mechanics`.

Load continuation, augmented Lagrangian updates and Newton-Raphson, with their
convergence tests and recovery paths.  Residual and tangent come from
:mod:`torchcor.mechanics.assembly`; linear solves from
:mod:`torchcor.mechanics.linear` and :mod:`torchcor.mechanics.preconditioner`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from torchcor.mechanics.assembly import FiniteStrainProblem
from torchcor.mechanics.linear import BiCGStab, ConjugateGradient, GMRES, KrylovSolver
from torchcor.mechanics.preconditioner import (
    BlockJacobiPreconditioner, Preconditioner, SmoothedAggregationAMG)


__all__ = ["SolveReport", "QuasiStaticSolver", "DynamicSolver"]


@dataclass
class SolveReport:
    """Outcome of a :class:`QuasiStaticSolver` (or subclass) run."""

    converged: bool
    load_factor: float
    load_steps: int
    newton_iterations: int
    linear_iterations: int
    volume_error: float            #: max projected volume-constraint error
    #: Smallest J of the end state; see :attr:`worst_jacobian` for the loaded state.
    min_jacobian: float
    residual: float
    wall_time: float
    #: Full-quadrature volume diagnostics (:meth:`FiniteStrainProblem.volume_diagnostics`).
    volume: Dict[str, float] = field(default_factory=dict)
    #: Peak CUDA memory allocated during the solve, in MiB (0 on CPU).
    peak_memory_mib: float = 0.0
    #: Smallest J over the whole interval, initial state included, and its time.
    worst_jacobian: float = float("nan")
    worst_jacobian_time: float = float("nan")
    #: Rejected load steps by reason: domain error, linear-solve failure,
    #: line-search failure or iteration limit.
    cutbacks: Dict[str, int] = field(default_factory=dict)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        state = "converged" if self.converged else "FAILED"
        extra = ""
        if self.volume:
            extra += (f", full-quad max|J-1|={self.volume['max_error']:.2e}"
                      f", rms={self.volume['rms_error']:.2e}"
                      f", dV/V={self.volume['volume_change']:+.2e}")
        if self.peak_memory_mib:
            extra += f", peak {self.peak_memory_mib:.0f} MiB"
        if self.cutbacks:
            extra += ", cutbacks: " + "; ".join(
                f"{n}x {why}" for why, n in sorted(self.cutbacks.items(),
                                                   key=lambda kv: -kv[1]))
        return (f"{state}: lambda={self.load_factor:.6f}, steps={self.load_steps}, "
                f"newton={self.newton_iterations}, krylov={self.linear_iterations}, "
                f"mixed constraint={self.volume_error:.2e}, "
                f"min J={self.min_jacobian:.6f}, "
                f"|R|={self.residual:.3e}{extra}, {self.wall_time:.2f} s")


class QuasiStaticSolver:
    """Load continuation, mixed volume constraints, and Newton's method.

    Newton uses the consistent tangent and Crisfield's line search
    (``line_search="critical-point"``): a secant search for the root of the
    energy slope ``G(alpha) = du . R(u + alpha du)``.
    The residual norm is deliberately not the merit: a correct step from an
    unloaded state raises ``|R|``, so norm backtracking stalls.
    Inadmissible trials (inverted element, non-finite residual) are cut back.
    ``line_search="none"`` takes full steps and is not recommended.  A solve
    fails when the residual exceeds ``divergence_tol`` times its smallest value
    or after ``max_newton`` corrections (default 50).

    Load increments adapt to the Newton count ``n`` of the last one, with
    ``s = sqrt(optimal_newton / n)``: for ``n <= optimal_newton`` they grow
    towards ``max_load_step`` by ``min(0.2, s - 1)`` of the gap, otherwise they
    shrink towards ``min_load_step`` by ``1 - s`` of the gap.  Cutbacks: a
    quarter for divergence or a domain failure, a half otherwise, at most
    ``max_attempts`` tries per load level.
    With ``extrapolate`` each increment starts from a linear extrapolation of
    the last one.  A failed step restores displacement and all pressure
    multipliers before retrying.

    Krylov tolerances follow Eisenstat-Walker choice 2 (``gamma = 1``,
    ``alpha = (1 + sqrt 5)/2``, ``eta_max = 0.9``, safeguard threshold 0.1),
    starting from ``forcing_initial`` and non-increasing within a solve; a
    smaller start (e.g. 1e-3) trades linear iterations for fewer assemblies.
    An unconverged linear solve is still used if its true relative residual is
    below ``linear_forcing``.  ``max_krylov`` caps each linear solve (``None``:
    10000, or 20000 for the nonsymmetric re-solve after CG meets negative
    curvature); with multigrid a low cap makes a hopeless solve fail fast.

    ``newton_rtol`` scales the larger of the internal and external force norms;
    ``newton_atol`` is an absolute floor in force units.  ``al_tol`` bounds the
    projected mixed volume constraint; local volume errors need an independent
    check.

    Unless ``linear_solver`` is given, the Krylov method follows the assembled
    tangent: CG when it is symmetric, as a follower pressure on a closed or
    edge-constrained surface still gives (Bonet & Wood, section 6.5).
    Otherwise GMRES under multigrid and BiCGStab under (block) Jacobi, given or
    default: restarted GMRES stagnates under block Jacobi on the nearly
    incompressible beam of Land et al. (2015), problem 1, while BiCGStab,
    keeping no basis to restart, only needs more iterations.
    """

    def __init__(
        self,
        problem: FiniteStrainProblem,
        linear_solver: Optional[KrylovSolver] = None,
        preconditioner: Optional[Preconditioner] = None,
        newton_rtol: float = 1e-9,
        newton_atol: float = 1e-10,
        linear_forcing: float = 0.5,
        max_newton: int = 50,
        line_search: str = "critical-point",
        divergence_tol: float = 1e4,
        optimal_newton: int = 8,
        max_load_step: float = 1.0,
        max_attempts: int = 5,
        extrapolate: bool = True,
        load_steps: int = 10,
        min_load_step: float = 1e-4,
        al_tol: float = 1e-5,
        max_al: int = 10,
        verbose: bool = True,
        forcing_initial: float = 0.1,
        max_krylov: Optional[int] = None,
    ) -> None:
        self.problem = problem
        # Chosen from each tangent (see _ensure_solver) unless supplied.
        self.linear_solver = linear_solver
        self._user_solver = linear_solver is not None
        # Block Jacobi if None; e.g. SmoothedAggregationAMG(mesh.points) on a large mesh.
        self.preconditioner = preconditioner
        self._symmetric = None
        self.newton_rtol = float(newton_rtol)
        self.newton_atol = float(newton_atol)
        self.linear_forcing = float(linear_forcing)
        self.max_newton = int(max_newton)
        self.line_search = line_search
        self.divergence_tol = float(divergence_tol)
        self.optimal_newton = int(optimal_newton)
        self.max_load_step = float(max_load_step)
        self.max_attempts = int(max_attempts)
        self.extrapolate = bool(extrapolate)
        #: Starting relative linear tolerance for Eisenstat-Walker choice 2.
        self.forcing_initial = float(forcing_initial)
        self.max_krylov = None if max_krylov is None else int(max_krylov)
        if self.max_krylov is not None and self.max_krylov < 1:
            raise ValueError(f"max_krylov must be at least 1, got {self.max_krylov}")
        self.forcing_max = 0.9
        self.forcing_gamma = 1.0
        self.forcing_alpha = 0.5*(1.0 + 5.0**0.5)
        self.forcing_threshold = 0.1
        self._eta = self.forcing_initial
        self._previous_norm = None
        self._indefinite = None
        #: Accept once ``|G(alpha)|`` falls to this fraction of ``|G(0)|``.
        self.line_search_beta = 0.9
        self.min_alpha = 1e-10
        self.max_alpha = 1.0             # largest line-search step
        self.max_backtrack = 8
        self.load_steps = int(load_steps)
        self.min_load_step = float(min_load_step)
        self.al_tol = float(al_tol)
        self.max_al = int(max_al)
        self.verbose = bool(verbose)
        #: Optional bordering constraint (see :meth:`_bordered`); ``None`` is plain Newton.
        self.border = None
        #: Cached ``-K^-1 B`` of the border; ``None`` rebuilds it.
        self.border_response = None
        #: Rebuild ``border_response`` after a solve needing more corrections than this.
        self.border_refresh = 4

        self._validate()
        self._newton_count = 0
        self._krylov_count = 0

    def _validate(self) -> None:
        """Reject settings a run could not terminate under (e.g. ``min_load_step = 0``)."""
        if self.line_search not in ("critical-point", "none"):
            raise ValueError("line_search must be 'critical-point' or 'none'")
        positive = dict(min_load_step=self.min_load_step, al_tol=self.al_tol,
                        linear_forcing=self.linear_forcing)
        for name, value in positive.items():
            if not (np.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive, got {value}")
        for name, value in dict(newton_rtol=self.newton_rtol,
                                newton_atol=self.newton_atol).items():
            if not (np.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and non-negative, "
                                 f"got {value}")
        if self.newton_rtol == 0.0 and self.newton_atol == 0.0:
            raise ValueError("newton_rtol and newton_atol cannot both be zero")
        for name, value in dict(load_steps=self.load_steps, max_newton=self.max_newton,
                                max_al=self.max_al).items():
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        if not 0.0 < self.linear_forcing < 1.0:
            raise ValueError("linear_forcing must lie strictly between 0 and 1")
        if not np.isfinite(self.forcing_initial) or not 0.0 < self.forcing_initial < 1.0:
            raise ValueError("forcing_initial must lie strictly between 0 and 1")
        if not (np.isfinite(self.divergence_tol) and self.divergence_tol > 1.0):
            raise ValueError("divergence_tol must exceed 1, got "
                             f"{self.divergence_tol}")
        if not self.min_load_step < self.max_load_step <= 1.0:
            raise ValueError("need min_load_step < max_load_step <= 1, got "
                             f"{self.min_load_step} and {self.max_load_step}")
        for name, value in dict(optimal_newton=self.optimal_newton,
                                max_attempts=self.max_attempts).items():
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")

    # ------------------------------------------------------------------ utils
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _tangent(self, values: torch.Tensor) -> torch.Tensor:
        """Apply Dirichlet elimination to the consistent tangent."""
        asm = self.problem.assembler
        asm.apply_constraints(values)
        return values

    def _residual_norm(self, R: torch.Tensor) -> torch.Tensor:
        """``|R|`` over the free DOFs, on device."""
        return self.problem.constraints.free_norm(R)

    # ----------------------------------------------------------------- newton
    def _system(self, u, load_factor, tangent):
        """Residual and tangent of the system Newton solves; time integrators override it."""
        return self.problem.evaluate(u, load_factor, tangent)

    def _probe(self, u, load_factor):
        """Evaluate an admissible trial, transferring scalar diagnostics once."""
        try:
            R, _, raw = self._system(u, load_factor, tangent=False)
        except torch.linalg.LinAlgError:
            return None
        info = raw.resolve()
        if not (np.isfinite(info["min_J"]) and info["min_J"] > 0.0
                and np.isfinite(info["residual_norm"])):
            return None
        return R, info

    def _threshold(self, info: dict) -> float:
        """The residual this solve has to reach, in force units.

        Progress is measured against this, not the starting residual, which on
        an unloaded body is only the applied load.
        """
        scales = (info["fint_norm"], info["fext_norm"])
        if not all(np.isfinite(s) and s >= 0.0 for s in scales):
            return float("nan")
        return max(self.newton_atol, self.newton_rtol * max(*scales, 0.0))

    def _converged(self, norm: float, info: dict) -> bool:
        """Force-residual test: absolute *or* relative to ``max(|f_int|, |f_ext|)``.

        The relative scale vanishes on an unloaded body, so ``newton_atol`` is
        what lets the trivial case terminate.
        """
        threshold = self._threshold(info)
        return bool(np.isfinite(norm) and np.isfinite(threshold)
                    and norm <= threshold)

    def _forcing(self, norm: float, history, threshold: float) -> float:
        """Eisenstat-Walker choice 2 forcing term."""
        if len(history) < 2 or not np.isfinite(norm):
            self._eta = self.forcing_initial
            return self._eta
        previous = self._previous_norm
        if not (previous and np.isfinite(previous) and previous > 0.0):
            return self.forcing_initial
        eta = self.forcing_gamma * (norm/previous) ** self.forcing_alpha
        safeguard = self.forcing_gamma * self._eta ** self.forcing_alpha
        if safeguard > self.forcing_threshold:
            eta = max(eta, safeguard)
        eta = min(eta, self.forcing_max)
        # Non-increasing within a solve: the residual rises over the first
        # corrections, and the raw ratio would loosen to a non-descent direction.
        eta = min(eta, self._eta)
        # Eisenstat & Walker's oversolving safeguard: no tighter than the
        # nonlinear tolerance can use.
        if np.isfinite(threshold) and threshold > 0.0 and norm > 0.0:
            eta = max(eta, 0.5 * threshold / norm)
        return float(min(max(eta, 1e-12), self.forcing_max))

    def _ensure_solver(self, values: torch.Tensor) -> None:
        """Match the Krylov method to the symmetry of the current tangent.

        Rechecked for every matrix: a follower load or rate-dependent term can
        make the tangent nonsymmetric part-way through a run.
        """
        if self._user_solver:
            return
        perm = self.problem.assembler.transpose_perm
        scale = float(values.abs().max())
        asymmetry = float((values - values[perm]).abs().max())
        symmetric = scale == 0.0 or asymmetry <= 1e-10*scale
        if symmetric is self._symmetric and self.linear_solver is not None:
            return
        self._symmetric = symmetric
        method = ConjugateGradient if symmetric else self._general_method()
        self._log(f"    tangent is {'symmetric' if symmetric else 'nonsymmetric'} "
                  f"(relative asymmetry {asymmetry/max(scale, 1e-300):.2e}); using "
                  f"{method.__name__}")
        self.linear_solver = method(
            self.preconditioner or BlockJacobiPreconditioner(),
            rtol=self.forcing_initial, max_iter=self.max_krylov or 10000)

    def _general_method(self):
        """GMRES under multigrid, else BiCGStab (see the class docstring)."""
        return GMRES if isinstance(self.preconditioner, SmoothedAggregationAMG) else BiCGStab

    def _newton(self, u: torch.Tensor, load_factor: float) -> Tuple[bool, torch.Tensor, dict]:
        problem = self.problem
        R, values, raw = self._system(u, load_factor, tangent=True)
        info = raw.resolve()
        # How far from converged, not how far from where we started.
        def distance(state):
            threshold = self._threshold(state)
            if not (np.isfinite(threshold) and threshold > 0.0):
                return float("inf")
            return state["residual_norm"] / threshold

        history = [distance(info)]
        response = self.border_response if self.border is not None else None

        for _ in range(self.max_newton):
            norm = info["residual_norm"]
            if not np.isfinite(norm) or not info["min_J"] > 0.0:
                info["reason"] = ("non-finite residual" if not np.isfinite(norm)
                                  else "inverted element")
                return False, u, info
            balanced = self._converged(norm, info)
            if balanced and (self.border is None or self.border.satisfied(u)):
                return True, u, info
            # No stagnation test: the residual legitimately rises over the first
            # corrections of an increment; max_newton bounds the waste.
            if history[-1] > self.divergence_tol * history[0]:
                info["reason"] = "residual diverged"
                return False, u, info

            values = self._tangent(values)
            self._ensure_solver(values)
            A = problem.assembler.to_csr(values)
            rhs = problem.constraints.zero_constrained(R.clone())

            eta = self._forcing(norm, history, self._threshold(info))
            self._eta, self._previous_norm = eta, norm
            self.linear_solver.preconditioner.update(problem.assembler, values)
            res = self._linear_solve(A, -rhs, eta)
            self._newton_count += 1

            # An inexact correction must beat the zero vector by linear_forcing;
            # anything worse is a breakdown.
            relative = res.residual / norm if norm > 0.0 else float("inf")
            if not res.converged and not (np.isfinite(relative)
                                          and relative < self.linear_forcing):
                info["reason"] = "linear solve gave no useful correction"
                return False, u, info

            du = problem.constraints.zero_constrained(res.x)
            move = dlam = None
            if self.border is not None:
                bordered = self._bordered(u, A, du, eta, response)
                if bordered is None:
                    info["reason"] = "linear solve gave no useful bordered correction"
                    return False, u, info
                du, dlam, response = bordered
                # A line-search trial at alpha is (u, lam) + alpha (du, dlam).
                move = lambda alpha: self.border.move(alpha * dlam)
            searching = self.line_search == "critical-point"
            # G(0) = du . R may have either sign on an indefinite tangent; the
            # search only seeks G = 0.  G(0) = 0 means there is nothing to search.
            slope = float(torch.dot(du, rhs)) if searching else 0.0
            if not np.isfinite(slope):
                info["reason"] = "non-finite residual"
                return False, u, info

            alpha, trial = self._line_search(u, du, load_factor, norm, slope,
                                             searching, move)
            if trial is None:
                info["reason"] = ("line search could not reduce the residual"
                                  if searching else "invalid Newton trial")
                return False, u, info
            u = u + alpha*du
            if dlam is not None:
                self.border.commit(alpha * dlam)
            # The accepted probe already measured the force balance here; if it
            # converged, skip assembling a tangent that would never be solved.
            if (self._converged(trial[1]["residual_norm"], trial[1])
                    and (self.border is None or self.border.satisfied(u))):
                return True, u, trial[1]
            # Free this matrix before the next assembly, to lower peak memory.
            A = values = None
            R, values, raw = self._system(u, load_factor, tangent=True)
            info = raw.resolve()
            history.append(distance(info))

        done = (self._converged(info["residual_norm"], info)
                and (self.border is None or self.border.satisfied(u)))
        if not done:
            info["reason"] = f"no convergence in {self.max_newton} Newton steps"
        return done, u, info

    def _linear_solve(self, A, b, eta):
        """Solve ``A x = b`` to relative tolerance ``eta`` with the current Krylov method.

        If CG stops on an indefinite tangent (``res.truncated``), the system is
        re-solved by :meth:`_general_method` with the same preconditioner; CG
        stays the default for the next solve.
        """
        self.linear_solver.rtol = eta
        res = self.linear_solver.solve(A, b)
        self._krylov_count += res.iterations
        if res.truncated:
            if self._indefinite is None:
                self._indefinite = self._general_method()(
                    self.linear_solver.preconditioner, rtol=eta,
                    max_iter=self.max_krylov or 20000)
            self._indefinite.preconditioner = self.linear_solver.preconditioner
            self._indefinite.rtol = eta
            res = self._indefinite.solve(A, b)
            self._krylov_count += res.iterations
        return res

    def _bordered(self, u, A, du, eta, response=None):
        """The Newton correction of the system bordered by :attr:`border`.

        The border adds ``k`` unknowns ``lam`` (e.g. cavity pressures) with
        equations ``g(u, lam) = 0`` (e.g. cavity volumes)::

            K du + B dlam = -R          B = dR/dlam
            G du + D dlam = -g          G = dg/du,  D = dg/dlam

        With ``du = K^-1 (-R)`` given, the ``k x k`` Schur complement
        ``(D - G K^-1 B) dlam = -g - G du`` needs one solve per border unknown;
        then ``du += -K^-1 B dlam``.  ``K^-1 B`` is cached in
        :attr:`border_response` and reused across solves: only the coupling of
        the correction depends on it, so a stale one costs a few corrections,
        not accuracy.  Nothing is committed here.  Returns
        ``(du, dlam, response)``, or ``None`` if a solve gave no useful correction.
        """
        border, problem = self.border, self.problem
        B = border.load(u)                                   # (k, n)
        G = border.gradient(u)                               # (k, n)
        g = border.residual(u)                               # (k,)
        if response is None:
            columns = []
            for j in range(B.shape[0]):
                load = problem.constraints.zero_constrained(B[j].clone())
                scale = float(torch.linalg.vector_norm(load))
                res = self._linear_solve(A, -load, eta)
                if not res.converged and not (scale > 0.0
                                              and res.residual / scale < self.linear_forcing):
                    return None
                columns.append(problem.constraints.zero_constrained(res.x))
            response = torch.stack(columns)                  # (k, n): -K^-1 B
            self.border_response = response
        W = response
        schur = (G @ W.T).cpu().numpy() + border.slope()
        dlam = border.limit(np.linalg.solve(schur, -g - (G @ du).cpu().numpy()))
        step = torch.as_tensor(dlam, dtype=du.dtype, device=du.device)
        return du + W.T @ step, dlam, response

    def _line_search(self, u, du, load_factor, norm, slope, searching, move=None):
        """Crisfield's line search on the energy slope; returns ``(alpha, trial)``.

        ``slope`` is ``G(0) = du . R(u)``.  Secant iteration on ``G(alpha) = 0``,
        accepting once ``|G|`` falls to ``line_search_beta`` of ``|G(0)|`` --
        usually at the full step, which keeps Newton quadratic.
        """
        if not searching or slope == 0.0:
            if move is not None:
                move(1.0)
            return 1.0, self._probe(u + du, load_factor)

        alpha, best = 1.0, None
        for _ in range(self.max_backtrack):
            if move is not None:            # the bordered unknowns share the step
                move(alpha)
            trial = self._probe(u + alpha*du, load_factor)
            if trial is None:                       # outside the domain
                alpha *= 0.5
                if alpha < self.min_alpha:
                    break
                continue
            g = float(torch.dot(du, trial[0]))
            if not np.isfinite(g):
                alpha *= 0.5
                if alpha < self.min_alpha:
                    break
                continue
            if best is None or abs(g) < best[0]:
                best = (abs(g), alpha, trial)
            if abs(g) <= self.line_search_beta * abs(slope):
                return alpha, trial
            # Secant through (0, G(0)) and (alpha, G(alpha)), safeguarded.
            denom = slope - g
            nxt = alpha*slope/denom if denom != 0.0 else 0.5*alpha
            alpha = min(max(nxt, 0.1*alpha), self.max_alpha)
            if alpha < self.min_alpha:
                break
        # No root within budget: take the best admissible trial (Crisfield).
        if best is not None:
            return best[1], best[2]
        return None, None

    # ---------------------------------------------------------- load stepping
    def _solve_step(self, u: torch.Tensor, load_factor: float
                    ) -> Tuple[bool, torch.Tensor, dict]:
        """One load level: Uzawa updates around Newton, with full rollback.

        Succeeds only if Newton converged and the volume constraint holds at
        the converged state; otherwise displacement and multipliers are
        restored and the preconditioner is marked for rebuild.
        """
        problem = self.problem
        u_backup = u.clone()
        p_bar = problem.p_bar
        p_bar_backup = None if p_bar is None else p_bar.clone()

        u = problem.apply_dirichlet(u, load_factor)
        info: dict = {"min_J": float("nan")}
        first_round = None

        for _ in range(self.max_al):
            before = self._newton_count
            ok, u, info = self._newton(u, load_factor)
            if first_round is None:
                # Only the first round measures how nonlinear the increment is.
                first_round = self._newton_count - before
                info["step_newton"] = first_round
            if not ok:
                break
            err = problem.volume_error(u)
            info["volume_error"] = err
            info["step_newton"] = first_round
            if err <= self.al_tol:
                return True, u, info
            problem.update_multipliers(u)
        else:
            info["reason"] = ("mixed volume constraint iteration limit")

        if p_bar_backup is not None:
            problem.p_bar.copy_(p_bar_backup)
        self._discard_preconditioner()
        return False, u_backup, info

    def _discard_preconditioner(self) -> None:
        """Have the preconditioner rebuilt before the next linear solve.

        A kept preconditioner (``refresh_interval > 1``) would otherwise
        describe the tangent of a rejected iterate.
        """
        preconditioner = (self.linear_solver.preconditioner if self.linear_solver is not None
                          else self.preconditioner)
        refresh = getattr(preconditioner, "force_refresh", None)
        if refresh is not None:
            refresh()

    def _predict(self, u, increment, dlam, dlam_done, load_factor):
        """Start the increment from a linear extrapolation of the last.

        Scaled by the ratio of load increments; discarded if inadmissible.
        """
        if not (self.extrapolate and increment is not None and dlam_done):
            return u.clone()
        if dlam < 0.1 * dlam_done:       # under a tenth of the last increment
            return u.clone()
        guess = u + (dlam / dlam_done) * increment
        if self._probe(guess, load_factor) is None:
            return u.clone()
        return guess

    def solve(self, u: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, SolveReport]:
        """Ramp the load from zero to full and return ``(u, report)``."""
        problem = self.problem
        # Peak memory is reported per solve.
        cuda = problem.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(problem.device)
            torch.cuda.synchronize(problem.device)
        t0 = time.time()
        self._newton_count = 0
        self._krylov_count = 0
        cutbacks: Dict[str, int] = {}

        u = torch.zeros(problem.n_dofs, dtype=problem.dtype,
                        device=problem.device) if u is None else u.clone()

        lam = 0.0
        dlam = min(1.0 / max(self.load_steps, 1), self.max_load_step)
        n_steps = 0
        dlam_prev = dlam
        attempts = 0
        increment = None                 # last accepted du, for extrapolation
        dlam_done = None
        info: dict = {"min_J": float("nan")}

        while lam < 1.0 - 1e-12:
            target = min(1.0, lam + dlam)
            if target <= lam:            # lam + dlam rounds to lam
                self._log(f"  cannot advance past lambda = {lam:.6f}")
                break
            start = self._predict(u, increment, target - lam, dlam_done, target)
            ok, u_try, info = self._solve_step(start, target)
            if ok:
                increment = u_try - u
                dlam_done = target - lam
                u = u_try
                lam = target
                n_steps += 1
                used = info.get("step_newton", self.max_newton)
                self._log(f"  load step {n_steps:2d}: lambda = {lam:.6f}  "
                          f"newton = {used:3d}  "
                          f"mixed constraint = {info.get('volume_error', float('nan')):.2e}  "
                          f"min J = {info['min_J']:.6f}")
                # Adapt the increment to the Newton count (see the class docstring).
                scale = (self.optimal_newton / max(used, 1)) ** 0.5
                if scale >= 1.0:
                    dlam = dlam + (self.max_load_step - dlam) * min(0.20, scale - 1.0)
                    dlam = min(dlam, 5.0 * dlam_prev, self.max_load_step)
                else:
                    dlam = dlam - (dlam - self.min_load_step) * (1.0 - scale)
                dlam = max(dlam, self.min_load_step)
                dlam_prev = dlam
                attempts = 0
            else:
                why = info.get("reason", "unknown")
                cutbacks[why] = cutbacks.get(why, 0) + 1
                attempts += 1
                # A quarter on a domain failure or divergence, else a half.
                domain = why in ("residual diverged", "non-finite residual",
                                 "inverted element", "invalid Newton trial")
                dlam *= 0.25 if domain else 0.5
                self._log(f"  cutback ({why}): dlambda -> {dlam:.3e}")
                if attempts >= self.max_attempts or dlam < self.min_load_step:
                    break

        _, _, raw = self._system(u, lam, tangent=False)
        final = raw.resolve()
        volume = problem.volume_diagnostics(u)
        if cuda:
            torch.cuda.synchronize(problem.device)
        peak = (torch.cuda.max_memory_allocated(problem.device) / 2 ** 20
                if cuda else 0.0)
        report = SolveReport(
            converged=(lam >= 1.0 - 1e-12
                       and np.isfinite(final["residual_norm"])
                       and final["min_J"] > 0.0
                       and self._converged(final["residual_norm"], final)
                       and volume["constraint_error"] <= self.al_tol),
            load_factor=lam,
            load_steps=n_steps,
            newton_iterations=self._newton_count,
            linear_iterations=self._krylov_count,
            volume_error=volume["constraint_error"],
            min_jacobian=final["min_J"],
            residual=final["residual_norm"],
            wall_time=time.time() - t0,
            volume=volume,
            peak_memory_mib=peak,
            cutbacks=cutbacks,
        )
        return u, report


class DynamicSolver(QuasiStaticSolver):
    r"""Elastodynamics by the generalized-alpha method (Chung & Hulbert 1993).

    The unknown is the end-of-step displacement; velocity and acceleration
    follow from the Newmark relations, and the balance is imposed at
    :math:`t_{n+1-\alpha_f}` to damp unresolved high frequencies.  Line search,
    forcing and Krylov choice come from :class:`QuasiStaticSolver`; a failed
    step is retried with ``dt`` halved, down to ``min_load_step * dt``, and the
    next step returns to ``dt``.  Varying loads are schedules
    evaluated at the intermediate time; nothing ramps with the clock, and
    prescribed displacements are applied at full value.

    Parameters
    ----------
    dt:
        Time step.
    rho_infinity:
        Spectral radius at infinite frequency, in ``[0, 1]``: 1 is undamped
        (trapezoidal), 0.5 the default, 0 maximal damping.
    predictor:
        Start each step's Newton iteration from the constant-acceleration
        prediction :math:`u_n + \Delta t\,v_n + \tfrac12\Delta t^2 a_n` (kept only if
        admissible) instead of :math:`u_n`, whose implied acceleration
        :math:`-v_n/(\beta\Delta t)` is far from the solution while the body
        moves.  It changes only the starting point, not the converged step.
    """

    def __init__(self, problem, dt: float, rho_infinity: float = 0.5,
                 predictor: bool = False, **options) -> None:
        if problem.mass is None:
            raise ValueError("dynamics needs the mass matrix: build the problem "
                             "with a nonzero density")
        super().__init__(problem, **options)
        if not (np.isfinite(dt) and dt > 0.0):
            raise ValueError(f"dt must be finite and positive, got {dt}")
        if not 0.0 <= rho_infinity <= 1.0:
            raise ValueError(f"rho_infinity must lie in [0, 1], got {rho_infinity}")
        self.dt = float(dt)
        self.predictor = bool(predictor)
        rho = float(rho_infinity)
        self.alpha_m = (2.0*rho - 1.0)/(rho + 1.0)
        self.alpha_f = rho/(rho + 1.0)
        self.gamma = 0.5 - self.alpha_m + self.alpha_f
        self.beta = 0.25*(1.0 - self.alpha_m + self.alpha_f)**2
        self.mass = problem.assembler.to_csr(problem.mass)

    def _states(self, u: torch.Tensor):
        """Newmark acceleration and velocity implied by an end-of-step ``u``."""
        dt, beta, gamma = self._dt, self.beta, self.gamma
        a = (u - self._u - dt*self._v - dt*dt*(0.5 - beta)*self._a)/(beta*dt*dt)
        v = self._v + dt*((1.0 - gamma)*self._a + gamma*a)
        return v, a

    def _system(self, u, load_factor, tangent):
        v, a = self._states(u)
        af, am = self.alpha_f, self.alpha_m
        R, values, info = self.problem.evaluate(
            (1.0 - af)*u + af*self._u, 1.0, tangent,
            velocity=(1.0 - af)*v + af*self._v,
            velocity_scale=self.gamma/(self.beta*self._dt), time=self._time)

        inertia = self.mass @ ((1.0 - am)*a + am*self._a)
        R = R + inertia
        if tangent:
            values = ((1.0 - af)*values
                      + ((1.0 - am)/(self.beta*self._dt**2))*self.problem.mass)
        # Both the residual and its scale must count the inertia.
        info = replace(
            info, residual_norm=self.problem.constraints.free_norm(R),
            internal_norm=torch.maximum(info.internal_norm,
                                        torch.linalg.vector_norm(inertia)))
        return R, values, info

    def solve(self, t_end: float, u: Optional[torch.Tensor] = None,
              velocity: Optional[torch.Tensor] = None,
              observer=None) -> Tuple[torch.Tensor, SolveReport]:
        """March from ``t = 0`` to ``t_end``.

        ``u`` and ``velocity`` are the initial conditions; the initial
        acceleration is solved from ``M a = -R(u, v)``.
        ``observer(t, u, v, a)`` is called after each accepted step.
        """
        problem = self.problem
        cuda = problem.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(problem.device)
            torch.cuda.synchronize(problem.device)
        start = time.time()
        self._newton_count = self._krylov_count = 0
        cutbacks: Dict[str, int] = {}

        self._u, self._v = self._initial_state(u, velocity)
        self._a = self._initial_acceleration()
        if observer is not None:
            observer(0.0, self._u, self._v, self._a)

        t, steps, info = 0.0, 0, {"min_J": float("nan")}
        # The initial state counts: a body released compressed is worst at t = 0.
        worst, worst_at = float(problem.jacobians(self._u).amin()), 0.0
        while t < t_end - 1e-12:
            dt = min(self.dt, t_end - t)
            ok, info = self._advance(t, dt)
            while not ok and dt > self.dt*self.min_load_step:
                why = info.get("reason", "unknown")
                cutbacks[why] = cutbacks.get(why, 0) + 1
                dt *= 0.5
                self._log(f"  cutback ({why}): dt -> {dt:.3e}")
                ok, info = self._advance(t, dt)
            if not ok:
                break
            t += dt
            steps += 1
            step_min = info.get("end_min_J", float("nan"))
            if step_min == step_min and step_min < worst:      # skips NaN
                worst, worst_at = step_min, t
            self._log(f"  t = {t:.6f}  newton = {info.get('step_newton', 0):3d}  "
                      f"min J = {step_min:.6f}")
            if observer is not None:
                observer(t, self._u, self._v, self._a)

        # Report the last accepted step's residual: re-evaluating at the
        # advanced state would see a spurious acceleration.
        volume = problem.volume_diagnostics(self._u)
        if cuda:
            torch.cuda.synchronize(problem.device)
        return self._u, SolveReport(
            converged=t >= t_end - 1e-12, load_factor=t, load_steps=steps,
            newton_iterations=self._newton_count,
            linear_iterations=self._krylov_count,
            volume_error=volume["constraint_error"],
            min_jacobian=info.get("end_min_J", volume["min_jacobian"]),
            residual=info.get("residual_norm", float("nan")),
            wall_time=time.time() - start,
            volume=volume, cutbacks=cutbacks,
            peak_memory_mib=(torch.cuda.max_memory_allocated(problem.device)/2**20
                             if cuda else 0.0),
            worst_jacobian=worst if worst < float("inf") else float("nan"),
            worst_jacobian_time=worst_at)

    def _initial_state(self, u, velocity):
        """Initial displacement and velocity, checked against the boundary.

        Data contradicting the Dirichlet conditions is rejected, not
        overwritten; omitted data satisfies the boundary.
        """
        problem = self.problem
        zero = torch.zeros(problem.n_dofs, dtype=problem.dtype,
                           device=problem.device)
        fixed = problem.constraints.mask
        atol = problem.constraints.atol
        u = problem.apply_dirichlet(zero.clone(), 1.0) if u is None else u.clone()
        v = zero.clone() if velocity is None else velocity.clone()
        for name, field in (("displacement", u), ("velocity", v)):
            if field.shape != zero.shape:
                raise ValueError(f"initial {name} must have {zero.numel()} "
                                 f"entries, got {tuple(field.shape)}")
            if not bool(torch.isfinite(field).all()):
                raise ValueError(f"initial {name} must be finite")
        if float((fixed*(u - problem.apply_dirichlet(u.clone(), 1.0))).abs().max()) > atol:
            raise ValueError("initial displacement disagrees with the prescribed "
                             "Dirichlet values on constrained degrees of freedom")
        if float((fixed*v).abs().max()) > atol:
            raise ValueError("initial velocity is nonzero on degrees of freedom "
                             "held fixed for all time")
        return u, v

    def _initial_acceleration(self) -> torch.Tensor:
        """Solve ``M a = -R(u, v)`` at ``t = 0`` on the free degrees of freedom.

        Constraints are eliminated before the solve: zeroing constrained
        accelerations afterwards leaves their columns coupled into the free rows.
        """
        problem = self.problem
        R = problem.evaluate(self._u, 1.0, tangent=False, velocity=self._v,
                             time=0.0)[0]
        rhs = problem.constraints.zero_constrained(-R)
        if not bool(rhs.any()):
            return torch.zeros_like(rhs)

        # A copy: the inertia term needs the unconstrained mass.
        mass = problem.mass.clone()
        problem.assembler.apply_constraints(mass)
        solver = ConjugateGradient(BlockJacobiPreconditioner(), rtol=1e-10,
                                   max_iter=2000)
        solver.preconditioner.update(problem.assembler, mass)
        result = solver.solve(problem.assembler.to_csr(mass), rhs)
        if not result.converged:
            raise RuntimeError("could not solve for the initial acceleration "
                               f"(relative residual {result.residual:.2e})")
        return problem.constraints.zero_constrained(result.x)

    def _advance(self, t: float, dt: float) -> Tuple[bool, dict]:
        """One step of size ``dt``; on success the state is advanced.

        The balance holds at an intermediate state, so the end state is
        checked for inversion separately before it is committed.
        """
        problem = self.problem
        self._dt = dt
        self._time = t + (1.0 - self.alpha_f)*dt
        p_bar = problem.p_bar
        p_bar_backup = None if p_bar is None else p_bar.clone()

        start = self._u.clone()
        if self.predictor:
            guess = problem.apply_dirichlet(self._u + dt*self._v + (0.5*dt*dt)*self._a, 1.0)
            if self._probe(guess, 1.0) is not None:
                start = guess
        ok, u, info = self._solve_step(start, 1.0)
        if not ok:
            return False, info

        v, a = self._states(u)
        end_min_J = float(problem.jacobians(u).amin())
        finite = all(bool(torch.isfinite(x).all()) for x in (u, v, a))
        info = dict(info, end_min_J=end_min_J)
        if not (finite and end_min_J > 0.0):
            info["reason"] = ("non-finite end state" if not finite
                              else f"inverted end state (min J = {end_min_J:.4f})")
            if p_bar_backup is not None:
                p_bar.copy_(p_bar_backup)
            return False, info

        self._u, self._v, self._a = u, v, a
        return True, info
