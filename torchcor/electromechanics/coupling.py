"""Electrophysiology to contraction to mechanics, and stretch back.

Three pieces, each doing one thing:

:class:`ActiveTensionDriver`
    Advances a contraction model from electrophysiology samples.  It is the
    callback ``ReactionEikonal.solve(on_step=...)`` expects, and knows nothing
    about meshes.
:class:`HeldStretch`
    The stretch a contraction model sees between two mechanics solves, as a
    consistent ``(lambda, dlambda/dt)`` pair.
:class:`ActiveStressCoupling`
    One mechanics solve: nodal tension in, nodal fibre stretch out, owning the
    transfers, the warm start and the load continuation.

The coupling is one-way from the electrophysiology: calcium drives contraction,
contraction drives deformation, deformation returns a stretch.  Nothing here
feeds mechanics back into the electrophysiology.  A heart whose cavities are
coupled to a circulation is :mod:`torchcor.electromechanics.heart`.

A contraction model is anything with ``step(calcium, stretch, dlam_dt, dt)
-> tension``, ``tension(stretch)``, ``checkpoint()`` and ``restore(state)``;
:class:`~torchcor.electromechanics.land.LandModel` is one, and nothing in this
module is specific to it.

Contraction and mechanics advance in a staggered sequence. Prescribed tension
alone can make this sequence unstable when contraction responds strongly to
stretch. :class:`~torchcor.electromechanics.material.StabilizedActiveStressMaterial`
and :meth:`ActiveStressCoupling.set_active_fields` also pass the active
stiffness and reference stretch to mechanics, implementing the published
stabilized scheme. Time-step accuracy and stability still need checking for
the chosen model, geometry and parameters.
"""

import torch


class HeldStretch:
    """The fibre stretch a contraction model sees between mechanics solves.

    Mechanics is solved every ``interval`` milliseconds while contraction steps
    at the much smaller electrophysiology ``dt``.  The stretch has to arrive as
    a consistent history over that interval, not as a jump on one step:
    differencing successive samples over ``dt`` turns a 0.1 change spread over
    5 ms into a rate of -10/ms instead of -0.02/ms, five hundred times too
    large, which drives the distortion states to their limit and the tension
    negative.

    So the interval is interpolated.  :meth:`advance` records where the stretch
    is going and how long it has to get there; :meth:`at` returns the stretch on
    that straight line together with the constant rate that generates it, so
    ``lambda`` and ``dlambda/dt`` always agree with one another.
    """

    def __init__(self, n, device=None, dtype=torch.float64):
        self.value = torch.ones(n, device=device, dtype=dtype)
        self.rate = torch.zeros(n, device=device, dtype=dtype)
        self._from = self.value.clone()
        self._t0 = 0.0
        self._t1 = 0.0

    def hold(self, value):
        """Hold ``value``, unchanging, until the next :meth:`advance`.

        For a start that is already stretched -- a heart inflated to its
        end-diastolic pressure, say -- rather than at ``lambda = 1``.
        """
        self.value = value.clone()
        self._from = self.value.clone()
        self.rate = torch.zeros_like(self.value)
        self._t0 = self._t1 = 0.0

    def advance(self, target, now, interval):
        """Head for ``target`` over ``interval`` milliseconds, starting at ``now``."""
        self._from = self.value.clone()
        self.rate = (target - self._from) / interval
        self._t0, self._t1 = now, now + interval

    def at(self, t):
        """``(lambda, dlambda/dt)`` at time ``t``."""
        if t >= self._t1:
            self.value = self._from + self.rate * (self._t1 - self._t0)
            return self.value, torch.zeros_like(self.rate)
        self.value = self._from + self.rate * max(t - self._t0, 0.0)
        return self.value, self.rate


class ActiveTensionDriver:
    """Advance a contraction model from electrophysiology samples.

    Pass an instance as ``ReactionEikonal.solve(on_step=...)``.  The solver
    hands over ``(t, vm, calcium)`` and the time step comes from consecutive
    timestamps, so it cannot disagree with the solver about dt.

    ``stretch`` supplies the fibre stretch:

    * ``None`` -- isometric, ``lambda = 1``;
    * a number -- that fixed stretch;
    * anything with ``at(t)`` returning ``(lambda, dlambda/dt)``, which is what
      :class:`HeldStretch` provides for a mechanics coupling.

    The stretch rate of each step is the change in stretch over the step
    divided by its length.  That is exact for the straight lines HeldStretch
    draws, including the step that ends a mechanics interval, where the rate
    ``at(t)`` reports is already zero and was lost.

    A bare callable is deliberately refused: a stretch that jumps at each
    mechanics solve, rather than ramping as HeldStretch does, would give a
    rate hundreds of times too large on the step where it jumps.

    ``record_every`` in milliseconds keeps tension and calcium on the device;
    ``None`` records nothing, which is the point of a callback.  The solver
    reuses its buffers, so anything kept here is cloned.
    """

    def __init__(self, model, stretch=None, record_every=None):
        self.model = model
        self.stretch = stretch
        self.record_every = record_every
        self.tension = None
        self.times, self.tension_history, self.calcium_history = [], [], []
        self._t = None
        self._next_record = 0.0

    @property
    def _shape_like(self):
        return self.model.state[0]

    def _stretch_at(self, t):
        if self.stretch is None:
            return torch.ones_like(self._shape_like)
        if hasattr(self.stretch, "at"):
            return self.stretch.at(t)[0]
        return torch.as_tensor(self.stretch, device=self.model.device,
                               dtype=self.model.dtype).expand_as(self._shape_like)

    def __call__(self, t, vm, calcium):
        lam = self._stretch_at(t).clone()
        if self._t is None:                       # the initial sample: no step yet
            self._t, self._lam = t, lam
            self.tension = self.model.tension(lam)
            self._next_record = t
            self._record(t, calcium)
            return
        dt = t - self._t
        rate = (lam - self._lam) / dt             # over this step, end to end
        self.tension = self.model.step(calcium, lam, rate, dt)
        self._t, self._lam = t, lam
        self._record(t, calcium)

    def _record(self, t, calcium):
        if self.record_every is None or t + 1e-12 < self._next_record:
            return
        self._next_record = t + self.record_every
        self.times.append(t)
        self.tension_history.append(self.tension.clone())
        self.calcium_history.append(calcium.clone())

    def history(self):
        """``(times, tension, calcium)`` as stacked tensors, or empty."""
        if not self.times:
            return (torch.empty(0), torch.empty(0), torch.empty(0))
        return (torch.tensor(self.times, device=self.model.device, dtype=self.model.dtype),
                torch.stack(self.tension_history), torch.stack(self.calcium_history))


class ActiveStressCoupling:
    """One mechanics solve: nodal active tension in, nodal fibre stretch out.

    Owns the transfers, the warm start and the load continuation, so a coupled
    run is a loop over :meth:`solve` rather than a re-assembled problem each
    time.

    Parameters
    ----------
    problem:
        A built mechanics problem, e.g. ``Mechanics(...)._build()``.
    mesh, fibre:
        The mechanics mesh and its per-cell fibre direction, ``(n_cells, 3)``.
    tension:
        The ``(n_cells, 1)`` buffer the material was constructed with.  It is
        written in place, which is how the tension reaches the material without
        rebuilding it.
    connectivity:
        Which nodes the contraction model occupies, as a slice of
        ``mesh.cells``.  ``None`` means all of them -- correct when contraction
        runs on the mechanics mesh.  When it runs on the cell vertices, e.g. an
        electrophysiology mesh, pass ``mesh.cells[:, :4]``.
    stress_scale:
        Multiplies the tension on its way into the material, for the common
        case of a contraction model in kilopascal and a material in pascal.
        The material selects the stress convention: active laws default to
        the second-Piola fibre component, while a stabilized material can
        explicitly select the first-Piola traction magnitude with ``pk1``.
    load_steps:
        Continuation attempts, tried in order until one converges.  From a
        warm start, ``1`` -- the full load at once -- is usually enough.
    active:
        Which cells contract, a boolean ``(n_cells,)`` mask.  The rest -- valves
        and vessels in a heart -- get no active tension or stiffness, even where
        they share nodes with muscle.  ``None`` means every cell.
    solver_options:
        For :class:`~torchcor.mechanics.solver.QuasiStaticSolver`, e.g. a
        ``preconditioner``, which a large mesh needs, or ``newton_rtol``.
    """

    def __init__(self, problem, mesh, fibre, tension, *, connectivity=None,
                 n_nodes=None, stress_scale=1.0, load_steps=(4, 16, 64),
                 newton_atol=1e-9, stiffness=None, reference_stretch=None,
                 active=None, **solver_options):
        from torchcor.electromechanics.transfer import (
            CellDeformation, CellToNode, NodeToCell, fibre_stretch)
        self._fibre_stretch = fibre_stretch
        connectivity = mesh.cells if connectivity is None else connectivity
        self.problem = problem
        self.mesh = mesh
        self.fibre = fibre
        self.tension = tension
        self.stress_scale = float(stress_scale)
        self.load_steps = tuple(load_steps)
        self.newton_atol = float(newton_atol)
        self.deformation = CellDeformation(mesh)
        self.to_cells = NodeToCell(connectivity)
        self.to_nodes = CellToNode(connectivity,
                                   mesh.points.shape[0] if n_nodes is None else n_nodes)
        # Optional buffers of a stabilized active stress: the active stiffness
        # and the stretch the contraction model was evaluated at.  Present only
        # when the material is a StabilizedActiveStressMaterial.
        self.stiffness = stiffness
        self.reference_stretch = reference_stretch
        self.active = None if active is None else active.reshape(-1, 1)
        self.solver_options = solver_options
        # A circulation pressure iteration revisits this same problem many
        # times.  Keep the Krylov work buffers and its optional CUDA graph,
        # rather than constructing them again for each trial pressure.
        self._solvers = {}
        self.displacement = None
        self.report = None

    def solve(self, tension_nodal, clamp_negative=False, stiffness_nodal=None,
              reference_stretch_nodal=None, return_stretch=True,
              reference_stretch_cell=None):
        """Solve for the deformation and return the nodal fibre stretch.

        Raises when no continuation converges: a coupled trajectory that
        carries on from a failed mechanics step is not a solution of anything.
        ``return_stretch=False`` skips the field transfer and returns ``None``;
        a circulation pressure iteration only needs the committed displacement
        to measure cavity volumes.  Call :meth:`stretch` after its final trial.
        ``reference_stretch_cell`` supplies the exact accepted cell stretch
        for stabilization, avoiding a cell/node/cell projection of that field.
        """
        from torchcor.mechanics.solver import QuasiStaticSolver
        self.set_active_fields(tension_nodal, clamp_negative=clamp_negative,
                               stiffness_nodal=stiffness_nodal,
                               reference_stretch_nodal=reference_stretch_nodal,
                               reference_stretch_cell=reference_stretch_cell)
        for steps in self.load_steps:
            solver = self._solvers.get(steps)
            if solver is None or solver.problem is not self.problem:
                solver = QuasiStaticSolver(
                    self.problem, load_steps=steps, verbose=False,
                    newton_atol=self.newton_atol, **self.solver_options)
                self._solvers[steps] = solver
            # Eisenstat--Walker history belongs to one nonlinear solve;
            # retaining the solver should retain buffers, not its last norm.
            solver._eta = solver.forcing_initial
            solver._previous_norm = None
            u, report = solver.solve(u=self.displacement)
            if report.converged:
                break
        self.report = report
        if not report.converged:
            raise RuntimeError(
                f"mechanics did not converge with load steps {self.load_steps}: "
                f"{report}")
        self.displacement = u.clone()
        return self.stretch() if return_stretch else None

    def inflate(self, load_at, steps=10, max_halvings=6, log=None):
        """Bring the passive problem from no load to full load, quasi-statically.

        ``load_at(fraction)`` sets every load to that fraction of its target
        (cavity pressures given as schedules, say, which the solver's own load
        factor does not scale).  The load rises in ``steps`` equal increments;
        an increment that fails is retried as two halves from the last
        converged load, and an increment that succeeds lets the next one grow
        back, at most to ``1/steps``.  ``max_halvings`` bounds the halving;
        beyond it the failure is raised.  Starts from zero displacement.
        ``log``, if given, is called with a line for each halving.
        """
        self.displacement = torch.zeros(self.problem.n_dofs, device=self.mesh.points.device,
                                        dtype=self.mesh.points.dtype)
        zero = torch.zeros(self.mesh.points.shape[0], device=self.mesh.points.device,
                           dtype=self.mesh.points.dtype)
        done, increment, halvings = 0.0, 1.0 / steps, 0
        while done < 1.0 - 1e-12:
            target = min(1.0, done + increment)
            load_at(target)
            try:
                self.solve(zero, return_stretch=False)
            except RuntimeError:
                if halvings >= max_halvings:
                    raise
                increment, halvings = 0.5 * increment, halvings + 1
                if log is not None:
                    log(f"  loading to {target:.4g} of the start load failed; "
                        f"retrying from {done:.4g} in increments of {increment:.4g}")
                continue
            done, increment = target, min(2.0 * increment, 1.0 / steps)
        load_at(1.0)

    def set_active_fields(self, tension_nodal, *, clamp_negative=False,
                          stiffness_nodal=None, reference_stretch_nodal=None,
                          reference_stretch_cell=None):
        """Transfer active fields once without advancing mechanics.

        A dynamic circulation coupling sets these once per physical step and
        then uses the same fields for every pressure trial.  This also keeps
        the active-cell mask and stress-unit conversion in one place.

        For stabilization, pass the exact cell stretch returned by
        :meth:`stretch` at the accepted geometry as ``reference_stretch_cell``.
        Averaging it to nodes and back changes nonuniform stretches and makes
        the correction nonzero even when the geometry has not moved. The
        nodal reference remains available for existing callers; the two
        reference arguments are mutually exclusive.
        """
        reference_cell = None
        if reference_stretch_cell is not None:
            if reference_stretch_nodal is not None:
                raise ValueError("pass either cell or nodal reference stretch, not both")
            if self.reference_stretch is None:
                raise ValueError("cell reference stretch requires a reference-stretch buffer")
            reference_cell = torch.as_tensor(
                reference_stretch_cell, device=self.reference_stretch.device,
                dtype=self.reference_stretch.dtype)
            n_cells = self.mesh.cells.shape[0]
            if reference_cell.shape not in ((n_cells,), (n_cells, 1)):
                raise ValueError("cell reference stretch must have shape (n_cells,) "
                                 "or (n_cells, 1)")
            if not bool(torch.isfinite(reference_cell).all()):
                raise ValueError("cell reference stretch must be finite")
            reference_cell = reference_cell.reshape(n_cells, 1)
        cell = self.to_cells(tension_nodal)
        self.tension.copy_(self._in_active((cell.clamp_min(0.0) if clamp_negative else cell)
                                           * self.stress_scale))
        if stiffness_nodal is not None:
            self.stiffness.copy_(self._in_active(self.to_cells(stiffness_nodal)
                                                 * self.stress_scale))
        if reference_cell is not None:
            self.reference_stretch.copy_(reference_cell)
        elif reference_stretch_nodal is not None:
            self.reference_stretch.copy_(self.to_cells(reference_stretch_nodal))

    def stretch(self, displacement=None):
        """``(nodal, cell)`` fibre stretch of ``displacement``, the last solution by default."""
        u = self.displacement if displacement is None else displacement
        gradient = self.deformation(u.reshape(-1, 3))
        cell_stretch = self._fibre_stretch(gradient, self.fibre.unsqueeze(1)).mean(dim=1)
        return self.to_nodes(cell_stretch), cell_stretch

    def _in_active(self, cell):
        """``cell`` where cells contract, zero elsewhere."""
        return cell if self.active is None else torch.where(self.active, cell, 0.0)
