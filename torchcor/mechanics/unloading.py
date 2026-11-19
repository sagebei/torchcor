"""The stress-free reference geometry of a heart imaged under load.

Marx et al. (2022), J. Comput. Phys. 463:111266, Algorithm 1: find the
reference ``X`` with ``phi(X) = x``, where ``x`` is the imaged geometry and
``phi`` a forward solve under the imaged loads, by Sellier's (2011) fixed point
``X <- X - beta (phi(X) - x)`` with Aitken's ``beta`` (Rausch et al. 2017).
Material, loads, supports and the per-element fibre field are kept; springs
move with the reference.
"""

import math
import time

import torch

from torchcor.mechanics.mesh import enclosed_volume, is_closed_surface
from torchcor.mechanics.preconditioner import SmoothedAggregationAMG
from torchcor.mechanics.solver import QuasiStaticSolver


class Unloading:
    """Unload a :class:`~torchcor.mechanics.Mechanics` built on the loaded geometry.

    Parameters
    ----------
    simulation:
        Built on the loaded (imaged) geometry under its imaging loads.  Its
        mesh points are overwritten with the unloaded geometry, and
        ``simulation.deformed()`` is that geometry reinflated.
    tol:
        Largest allowed distance of an inflated node from its loaded position,
        in mesh length units.  Ignored when ``volume_tol`` is given.
    cavities, volume_tol:
        Closed, consistently oriented ``(k, 3)`` triangle surfaces by name;
        converged when each is within fraction ``volume_tol`` of its loaded volume.
    max_iterations:
        Fixed-point iterations, each one or more forward solves.
    max_halvings:
        Halvings of a non-improving step before the best trial is taken anyway.
    validate:
        Reinflate the result from zero pressure and report that mismatch.
    multigrid:
        Smoothed-aggregation multigrid, aggregated once on the initial reference.
    reference_continuation:
        Try one full-pressure solve from the last equilibrium before ramping;
        false inflates every candidate from zero.
    raise_on_failure:
        Raise if the final mismatch exceeds the tolerance; ``converged`` records
        the outcome either way.
    load_steps, verbose, **options:
        For the forward solves; ``options`` go to
        :class:`~torchcor.mechanics.solver.QuasiStaticSolver`.
    """

    def __init__(self, simulation, tol=0.1, max_iterations=20, max_halvings=3,
                 validate=True, multigrid=True, load_steps=10, verbose=True,
                 raise_on_failure=True, reference_continuation=True, cavities=None,
                 volume_tol=None, **options):
        self.simulation = simulation
        self.tol = float(tol)
        self.max_iterations = int(max_iterations)
        self.max_halvings = int(max_halvings)
        self.validate = bool(validate)
        self.multigrid = bool(multigrid)
        self.load_steps = int(load_steps)
        self.verbose = verbose
        self.options = options
        if not math.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be finite and positive")
        if (cavities is None) != (volume_tol is None):
            raise ValueError("cavities and volume_tol go together")
        self.cavities = {} if cavities is None else dict(cavities)
        self.volume_tol = None if volume_tol is None else float(volume_tol)
        if self.volume_tol is not None and not 0.0 < self.volume_tol < 1.0:
            raise ValueError("volume_tol must be a fraction between 0 and 1")
        for name, triangles in self.cavities.items():
            if not is_closed_surface(triangles):
                raise ValueError(f"cavity {name!r} is not a closed, consistently oriented surface")
        if self.max_iterations < 0 or self.max_halvings < 0 or self.load_steps < 1:
            raise ValueError("iteration limits must be nonnegative and load_steps positive")
        self.raise_on_failure = bool(raise_on_failure)
        self.reference_continuation = bool(reference_continuation)
        self._problem = None
        self._preconditioner = None
        self.loaded = None
        self.history = []
        self.forward_history = []
        self.iterations = 0
        self.converged = False

    def run(self):
        """Unload and return the reference points.

        A warm-started result within tolerance counts only once a ramp from
        zero reproduces it; otherwise unloading continues with cold ramps.
        """
        self.loaded = self.simulation.mesh.points.clone()
        self._target = {name: enclosed_volume(self.loaded, tri, check_closed=False)
                        for name, tri in self.cavities.items()}
        self._problem = None
        self._preconditioner = None
        self.history, self.iterations = [], 0
        self.forward_history = []
        self.converged = False
        reference = self.loaded.clone()
        solved = self._inflate(reference)
        if solved is None:
            self.simulation.mesh.points = self.loaded.clone()
            raise RuntimeError("the loaded geometry itself cannot be inflated")
        displacement, report = solved
        multipliers = self._multipliers()
        mismatch = reference + displacement - self.loaded
        self._record(0, mismatch, 0.0, report)
        beta, previous = 1.0, None
        continuation, cold = self.reference_continuation, True

        try:
            while True:
                if self._done(mismatch):
                    if self.validate and not cold:
                        solved = self._inflate(reference)
                        if solved is None:
                            raise RuntimeError("the unloaded geometry cannot be inflated from zero")
                        displacement, report = solved
                        multipliers = self._multipliers()
                        mismatch = reference + displacement - self.loaded
                        self._record("validation", mismatch, 0.0, report)
                        cold = True
                        if not self._done(mismatch):
                            # Failed branch check: restart relaxation from the cold equilibrium.
                            continuation, beta, previous = False, 1.0, None
                    if self._done(mismatch):
                        break
                if self.iterations >= self.max_iterations:
                    break
                iteration = self.iterations + 1
                if previous is not None:
                    beta = _aitken(beta, previous, mismatch)
                start = ((reference, displacement)
                         if continuation and iteration > 1 else None)
                step, trial, trial_mismatch, (trial_displacement, trial_report) = \
                    self._line_search(reference, mismatch, beta, start)
                reference, displacement, report = trial, trial_displacement, trial_report
                multipliers = self._multipliers()
                previous, mismatch = mismatch, trial_mismatch
                cold = getattr(self, "_last_cold", start is None)
                self.iterations = iteration
                self._record(iteration, mismatch, step, report)

            if self.validate and not cold:
                solved = self._inflate(reference)
                if solved is None:
                    raise RuntimeError("the unloaded geometry cannot be inflated from zero")
                displacement, report = solved
                multipliers = self._multipliers()
                mismatch = reference + displacement - self.loaded
                self._record("validation", mismatch, 0.0, report)
            self.converged = self._done(mismatch)
        finally:
            # Failed or rejected trials must not leak into the public simulation.
            self._settle(reference, displacement, report, multipliers)
        if not self.converged and self.raise_on_failure:
            raise RuntimeError(
                "unloading did not converge: " + (
                    f"cavity volume error {max(self._volume_errors(mismatch).values()):.4g} "
                    f"exceeds tolerance {self.volume_tol:.4g}" if self.volume_tol is not None
                    else f"reinflation mismatch {_largest(mismatch):.6g} exceeds "
                         f"tolerance {self.tol:.6g}"))
        return reference.clone()

    def _line_search(self, reference, mismatch, beta, start):
        """``(step, reference, mismatch, solved)`` of the accepted trial.

        Tries ``beta`` and halves it until the largest mismatch falls, else
        takes the trial with the smallest overall mismatch (Marx et al.,
        Algorithm 1).  Halving scales this step only; feeding it back into
        Aitken's ``beta`` makes the factor collapse.
        """
        best, best_multipliers, best_cold = None, None, True
        for halving in range(self.max_halvings + 1):
            step = beta / 2 ** halving
            trial = reference - step * mismatch
            solved = self._inflate(trial, start)
            if solved is None:
                continue
            trial_mismatch = trial + solved[0] - self.loaded
            if _largest(trial_mismatch) < _largest(mismatch):
                return step, trial, trial_mismatch, solved
            if best is None or trial_mismatch.norm() < best[2].norm():
                best = (step, trial, trial_mismatch, solved)
                best_multipliers = self._multipliers()
                best_cold = getattr(self, "_last_cold", start is None)
        if best is None:
            raise RuntimeError("no forward solve converged for any step")
        self._settle(best[1], best[3][0], best[3][1], best_multipliers)
        self._last_cold = best_cold
        return best

    # ----- forward solves ----- #
    def _inflate(self, reference, start=None):
        """``(displacement, report)`` of the loads on ``reference``, or None.

        Given a known equilibrium ``start = (reference, displacement)``, first
        try one full-load Newton solve from its inflated geometry, which is
        cheap when the reference moves little; ramp the pressure from zero if
        that fails or there is no start.
        """
        if start is not None:
            old_reference, old_displacement = start
            solved = self._solve(reference, "from the last equilibrium",
                                 guess=old_reference + old_displacement - reference,
                                 load_steps=1, max_load_step=1.0, max_attempts=1,
                                 verbose=False)
            if solved is not None:
                self._last_cold = False
                return solved
        self._last_cold = True
        return self._solve(reference, "pressure ramped from zero",
                           load_steps=self.load_steps, verbose=self.verbose)

    def _solve(self, reference, label, guess=None, **settings):
        """One quasi-static solve on ``reference``: ``(displacement, report)`` or None."""
        sim = self.simulation
        t0 = time.time()
        try:
            if self._problem is None:
                sim.problem = None
                sim.mesh.points = reference.contiguous()
                self._problem = sim._build()
            else:
                self._problem.set_reference(reference)
            problem = self._problem
            sim.problem = problem
        except ValueError:                  # a reference with inverted cells
            return None
        settings = {**self.options, **settings}
        if self.multigrid:
            if self._preconditioner is None:
                self._preconditioner = SmoothedAggregationAMG(reference)
            settings.setdefault("preconditioner", self._preconditioner)
        setup_time = time.time() - t0
        solver = QuasiStaticSolver(problem, **settings)
        u, report = solver.solve(u=None if guess is None else guess.reshape(-1))
        elapsed = time.time() - t0
        self.forward_history.append(dict(
            label=label, converged=report.converged, setup_seconds=setup_time,
            total_seconds=elapsed, newton=report.newton_iterations,
            linear=report.linear_iterations, cutbacks=report.cutbacks))
        if self.verbose:
            print(f"    forward solve, {label}: "
                  f"{'converged' if report.converged else 'failed'}, "
                  f"{report.newton_iterations} Newton, {report.linear_iterations} Krylov, "
                  f"{elapsed:.0f} s (setup {setup_time:.1f} s)", flush=True)
        return (u.reshape(-1, 3), report) if report.converged else None

    def _multipliers(self):
        pressure = None if self._problem is None else self._problem.p_bar
        return None if pressure is None else pressure.clone()

    def _settle(self, reference, displacement, report, multipliers=None):
        """Leave the simulation at the accepted reference and its inflation."""
        sim = self.simulation
        # The last evaluated candidate may have been rejected by line search.
        if self._problem.X.data_ptr() != reference.data_ptr():
            self._problem.set_reference(reference)
        sim.problem = self._problem
        if multipliers is not None:
            self._problem.p_bar.copy_(multipliers)
        sim.u, sim.report = displacement.reshape(-1), report

    def _done(self, mismatch):
        if self.volume_tol is not None:
            return max(self._volume_errors(mismatch).values()) < self.volume_tol
        return _largest(mismatch) < self.tol

    def _volume_errors(self, mismatch):
        """Each cavity's ``|V(inflated) - V(loaded)| / V(loaded)``."""
        inflated = self.loaded + mismatch
        return {name: abs(enclosed_volume(inflated, tri, check_closed=False) - target) / target
                for (name, tri), target in zip(self.cavities.items(), self._target.values())}

    def _record(self, iteration, mismatch, step, report):
        distance = mismatch.norm(dim=1)
        volumes = self._volume_errors(mismatch)
        self.history.append(dict(iteration=iteration, largest=float(distance.max()),
                                 mean=float(distance.mean()), volume_errors=volumes,
                                 step=step, newton=report.newton_iterations))
        if self.verbose:
            print(f"{'iteration ' if isinstance(iteration, int) else ''}{iteration}: "
                  f"largest mismatch {float(distance.max()):.4g}, "
                  f"mean {float(distance.mean()):.4g}"
                  + ("".join(f", {name} {100 * e:.2f}%" for name, e in volumes.items())
                     if volumes else "")
                  + (f", step {step:.3g}" if step else ""), flush=True)


def _largest(mismatch):
    """The largest nodal distance, ``max_i |x_i - x_i^loaded|``."""
    return float(mismatch.norm(dim=1).max())


def _aitken(beta, previous, current):
    """Aitken's relaxation factor from two successive mismatches.

    ``beta_k = -beta_(k-1) R_(k-1).(R_k - R_(k-1)) / |R_k - R_(k-1)|^2``,
    falling back to Sellier's plain step 1 if not positive and finite.
    """
    change = current - previous
    denominator = float((change * change).sum())
    if denominator == 0.0 or not math.isfinite(denominator):
        return 1.0
    beta = -beta * float((previous * change).sum()) / denominator
    return beta if math.isfinite(beta) and beta > 0.0 else 1.0
