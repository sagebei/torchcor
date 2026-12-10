"""A beating heart: cavities, circulation, and everything stepped together.

Built on :mod:`torchcor.electromechanics.coupling`:

:class:`CavityMechanics`
    The heart as a function from cavity pressures to cavity volumes, from a
    quasi-static or dynamic mechanics solve, with the checkpoint and restore a
    failed pressure step needs.
:class:`CavityPressures`
    The cavity pressures at which that heart and a closed-loop circulation
    (e.g. :class:`~torchcor.hemodynamics.CircAdapt`) agree, each mechanics step.
:class:`CoupledCavityPressures`
    The same agreement with the pressures as unknowns of the heart's Newton solve.
:class:`ElectromechanicsRunner`
    The ``on_step`` callback that runs everything together: contraction every
    electrophysiology step and, on the caller's mechanics schedule, the
    pressure/volume agreement and the stretch handed back to contraction.
"""

import time

import numpy as np
import torch

from torchcor.mechanics.elements import LagrangeTri, gauss_legendre_1d, lagrange_basis_1d
from torchcor.mechanics.mesh import enclosed_volume, is_closed_surface


class _CurvedLining:
    """Volume, volume gradient and unit-pressure load of one cavity lining.

    ``faces`` are three- or six-node triangles, ``(n, 3)`` or ``(n, 6)``, in
    :class:`~torchcor.mechanics.elements.LagrangeTri` order (vertices, then the
    midpoints of edges 01, 02, 12), all oriented alike; six-node faces are
    measured on their curved deformed shape.  With a ``ring`` the lining is open,
    bounded by the ring's vertices, and closed by a cap: the cone from each
    boundary edge (straight, or a quadratic curve through its midside node) to
    the mean ``c`` of the current ring vertices.  Midside nodes in ``ring`` are
    ignored.  ``points`` are the reference points, which fix device, dtype and
    the orientation.

    One pass of the face quadrature (the rule
    :class:`~torchcor.mechanics.boundary.FollowerPressure` uses) gives the load
    ``L_a = int N_a n da``; then, exactly (Gauss rules exact for the integrands),

    * ``3 V_s = sum_a x_a . L_a - 1/2 c . A``, ``A = sum_edges int x x x' ds``,
    * ``3 dV_s/dx_a = 3 L_a + sum_edges int N_a x' x (x - c) ds - A / (2 m)``
      (the last term on each of the ``m`` ring vertices),

    the edges taken along the lining's boundary.  For a closed lining the
    gradient is the load.  ``volume = orientation * V_s``.
    """

    def __init__(self, faces, ring, points):
        device, dtype, n_points = points.device, points.dtype, points.shape[0]
        faces = torch.as_tensor(faces, dtype=torch.long, device=device)
        if faces.ndim != 2 or faces.shape[1] not in (3, 6):
            raise ValueError(f"a lining must be (n, 3) or (n, 6) triangles, got {tuple(faces.shape)}")
        order = 1 if faces.shape[1] == 3 else 2
        quad = LagrangeTri(order, LagrangeTri.surface_quadrature(order), dtype, device)
        # With y_b = x_b - x_0 (sum_b dN_b = 0), n da = sum_{0<b<c} (dN_b/dxi1 dN_c/dxi2
        # - dN_c/dxi1 dN_b/dxi2) y_b x y_c: int N_a n da = sum_p T_ap (y_b x y_c)_p,
        # T integrated once by the rule; differences keep the cross products small.
        pairs = torch.combinations(torch.arange(1, faces.shape[1], device=device), 2)
        d1, d2 = quad.dN[..., 0], quad.dN[..., 1]
        jacobian = d1[:, pairs[:, 0]] * d2[:, pairs[:, 1]] - d1[:, pairs[:, 1]] * d2[:, pairs[:, 0]]
        self.T = torch.einsum("q,qa,qp->ap", quad.weights, quad.N, jacobian)   # (a, p)
        self.faces, self.pairs = faces, pairs - 1                 # (f, a), (p, 2)
        # Directed vertex edges (0,1), (1,2), (2,0); unmatched ones bound the lining.
        edges = faces[:, [[0, 1], [1, 2], [2, 0]]].transpose(0, 1).reshape(-1, 2)
        code = edges[:, 0] * n_points + edges[:, 1]
        boundary = ~torch.isin(code, edges[:, 1] * n_points + edges[:, 0])
        apex = n_points                                           # the cap's apex, for the check
        if ring is None or len(ring) == 0:
            self.ring = None
            if not is_closed_surface(faces[:, :3]):
                raise ValueError("the surface is not closed and consistently oriented")
        else:
            ring = torch.as_tensor(ring, dtype=torch.long, device=device).unique()
            ring = ring[torch.isin(ring, faces[:, :3])]           # drop midside nodes
            if not torch.equal(edges[boundary].unique(), ring):
                raise ValueError("a capped lining must be bounded by exactly its ring nodes")
            fan = torch.cat([edges[boundary].flip(1),
                             torch.full_like(edges[boundary][:, :1], apex)], dim=1)
            if not is_closed_surface(torch.cat([faces[:, :3], fan])):
                raise ValueError("the surface is not closed and consistently oriented")
            self.ring = ring
            # Boundary edges as curves: start, (midside,) end, along the lining.
            middle = faces[:, [3, 5, 4]].transpose(0, 1).reshape(-1) if order == 2 else None
            columns = [edges[boundary, 0], edges[boundary, 1]]
            if order == 2:
                columns.insert(1, middle[boundary])
            self.edges = torch.stack(columns, dim=1)              # (e, order + 1)
            # Along an edge x' x (x - c) N_a has degree 3 order - 1: order + 1 points.
            s, w = gauss_legendre_1d(order + 1, dtype, device)
            phi, dphi = lagrange_basis_1d(order, s)               # (s, k): start, (mid,) end
            self.basis, self.w = torch.stack([phi, dphi]), w      # x and x' at s
            self.wphi = w[:, None] * phi
        signed = self.measure(points, gradient=False)[0]
        if not float(signed) != 0.0:
            raise ValueError("the lining encloses no volume in the reference configuration")
        self.orientation = 1.0 if float(signed) > 0.0 else -1.0

    def _faces(self, x):
        """Face nodes ``(f, a, 3)`` and their loads ``int N_a n da``, ``(f, a, 3)``."""
        xf = x[self.faces]                                        # (f, a, 3)
        y = (xf[:, 1:] - xf[:, :1])[:, self.pairs]                # (f, p, 2, 3)
        cross = torch.linalg.cross(y[:, :, 0], y[:, :, 1], dim=-1)
        return xf, torch.einsum("ap,fpi->fai", self.T.to(x), cross)

    def load(self, x):
        """``int N_a n da`` over the lining, ``(n_points, 3)``: the force of a unit follower pressure."""
        per_node = self._faces(x)[1]
        return torch.zeros_like(x).index_add_(0, self.faces.reshape(-1), per_node.reshape(-1, 3))

    def measure(self, x, gradient=True):
        """``(V_s, dV_s/dx)`` at points ``x``: a 0-d tensor (no host sync) and ``(n_points, 3)``, or ``None`` unless ``gradient``."""
        xf, per_node = self._faces(x)
        signed = (xf * per_node).sum()
        load = (torch.zeros_like(x).index_add_(0, self.faces.reshape(-1), per_node.reshape(-1, 3))
                if gradient else None)
        if self.ring is None:
            return signed / 3.0, load
        xs, dxs = torch.einsum("dsk,eki->desi", self.basis.to(x), x[self.edges])
        c = x[self.ring].mean(dim=0)
        area = torch.einsum("s,esi->i", self.w.to(x), torch.linalg.cross(xs, dxs, dim=-1))
        signed = (signed - 0.5 * torch.dot(c, area)) / 3.0
        if not gradient:
            return signed, None
        along = torch.einsum("sk,esi->eki", self.wphi.to(x), torch.linalg.cross(dxs, xs - c, dim=-1))
        load.index_add_(0, self.edges.reshape(-1), along.reshape(-1, 3) / 3.0)
        load[self.ring] -= area / (6.0 * self.ring.numel())       # through c, the ring mean
        return signed, load


class CavityPressures:
    """The cavity pressures at which a heart and its circulation agree, step by step.

    ``mechanics(p)`` solves the heart with cavity pressures ``p`` and returns
    their volumes. Both use the circulation model's cavity order and units.
    Each :meth:`step`
    finds ``p`` such that

        mechanics(p) = volume a step ago + circulation inflow - outflow,

    by Newton's method on the pressures.  The Jacobian is the heart's
    compliance -- volume per unit pressure, a matrix kept up to date with
    Broyden's method from the solves themselves -- less the circulation's,
    which is cheap and taken by finite differences.  ``compliance`` is the
    starting matrix, e.g. from :meth:`measure_compliance`.

    The circulation supplies pure ``run(dt, p_start, p_end)`` trials returning
    ``(state, cavity_volume_change, transported_flow_volumes)``,
    ``chamber_volumes()`` and ``accept(state)``. Optional ``flow_names`` label
    the recorded mean flow rates; otherwise the model's ``flow_names`` are
    used, or no named flows are recorded.

    A step has converged when no cavity's volumes disagree by more than
    ``tol``. A pressure change is limited to ``max_change`` per iteration,
    and backtracked until the squared volume residual decreases. Symmetric
    circulation differences account for valves switching at tied pressures.
    """

    def __init__(self, circulation, pressures, volumes, compliance, *, tol=0.05,
                 max_iterations=12, max_change=20.0, fd_step=0.01, flow_names=None):
        self.circulation = circulation
        self.flow_names = tuple(getattr(circulation, "flow_names", ())
                                if flow_names is None else flow_names)
        self.p = np.asarray(pressures, dtype=float)
        self.volume = np.asarray(volumes, dtype=float)
        self.compliance = np.asarray(compliance, dtype=float).copy()
        self.tol, self.max_iterations = float(tol), int(max_iterations)
        self.max_change, self.fd_step = float(max_change), float(fd_step)
        self._previous = None                     # (p, dt) of the step before, to extrapolate
        self.history = []

    #: The outer iteration's Jacobian is the heart's compliance, measured by
    #: :meth:`measure_compliance` and kept up to date by Broyden updates.
    needs_compliance = True

    @staticmethod
    def measure_compliance(mechanics, pressures, step=1.0):
        """The heart's compliance, from one pressure bump per cavity.

        Column j is the volume change per pressure unit when cavity j rises by
        ``step``. The last solve is back at ``pressures``. A failed measurement
        restores a mechanics callback that supplies checkpoint/restore.
        """
        p = np.asarray(pressures, dtype=float)
        checkpoint = mechanics.checkpoint() if hasattr(mechanics, "checkpoint") else None
        try:
            base = np.asarray(mechanics(p)).copy()
            columns = []
            for j in range(len(p)):
                bumped = p.copy()
                bumped[j] += step
                columns.append((np.asarray(mechanics(bumped)) - base) / step)
            mechanics(p)
            return np.stack(columns, axis=1)
        except Exception:
            if hasattr(mechanics, "restore"):
                mechanics.restore(checkpoint)
            raise

    def step(self, dt, mechanics):
        """Advance ``dt`` in the circulation's time unit after convergence.

        Returns ``(pressures, mechanical_volumes, iterations, True)``.  Failure
        raises without committing circulation or pressure state.  A mechanics
        callback with ``checkpoint()`` and ``restore(checkpoint)`` also has its
        trial state restored on failure.
        """
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("circulation time step must be finite and positive")
        compliance = self.compliance.copy()
        checkpoint = mechanics.checkpoint() if hasattr(mechanics, "checkpoint") else None
        try:
            return self._step(dt, mechanics)
        except Exception:
            self.compliance = compliance
            if hasattr(mechanics, "restore"):
                mechanics.restore(checkpoint)
            raise

    def _step(self, dt, mechanics):
        p_n, v_n = self.p, self.volume
        # Use the conservative ODE state as the next mass-balance reference.
        # The geometric volumes agree with it only to the coupling tolerance.
        circuit_volume = self.circulation.chamber_volumes()
        p = p_n.copy()
        if self._previous is not None:            # extrapolate the last change
            p_before, dt_before = self._previous
            p = p_n + (p_n - p_before) * (dt / dt_before)
        try:
            v = np.asarray(mechanics(p), dtype=float)
        except RuntimeError:                      # the extrapolation went too far
            p = p_n.copy()
            v = np.asarray(mechanics(p), dtype=float)

        def residual_at(trial_p, trial_v):
            change = self.circulation.run(dt, p_n, trial_p)[1]
            return trial_v - (circuit_volume + change)

        for iteration in range(1, self.max_iterations + 1):
            state, change, carried = self.circulation.run(dt, p_n, p)
            residual = v - (circuit_volume + change)
            if not (np.isfinite(v).all() and np.isfinite(residual).all()):
                raise RuntimeError("non-finite cavity volume or circulation residual")
            if np.abs(residual).max() <= self.tol:
                break
            # Do not perform an unevaluated final update and then commit an
            # ODE state computed at the preceding pressure iterate.
            if iteration == self.max_iterations:
                raise RuntimeError(
                    f"cavity pressure solve did not converge after {iteration} iterations "
                    f"(volume residual {np.abs(residual).max():.6g}, tolerance {self.tol:g})")
            jacobian = self.compliance - self._circulation_slope(dt, p_n, p, change)
            dp = np.linalg.solve(jacobian, -residual)
            dp *= min(1.0, self.max_change / max(np.abs(dp).max(), 1e-12))
            p, v = self._update(mechanics, p, v, dp, residual, residual_at)
        self.circulation.accept(state)
        self._previous = (p_n, dt)
        self.p, self.volume = p, v
        self.history.append(dict(pressure=p.copy(), volume=v.copy(),
                                 flows=dict(zip(self.flow_names, (carried / dt).tolist())),
                                 iterations=iteration, residual=float(np.abs(residual).max()),
                                 volume_residual=residual.copy()))
        return p, v, iteration, True

    def _circulation_slope(self, dt, start, end, change):
        """d(chamber volume change)/d(end pressure), by symmetric differences.

        At tied valve pressures, a forward bump sees opening at one chamber
        but misses opening when its neighbor's pressure falls. Symmetric
        differences preserve the response to both pressure directions.  A
        ``batched`` circulation integrates all 2n trajectories in one call.
        """
        n, bump = len(end), self.fd_step * np.eye(len(end))
        ends = np.concatenate([end + bump, end - bump])
        if getattr(self.circulation, "batched", False):
            changes = self.circulation.run(dt, start, ends)[1]
        else:
            changes = np.stack([self.circulation.run(dt, start, e)[1] for e in ends])
        return ((changes[:n] - changes[n:]) / (2 * self.fd_step)).T

    def _update(self, mechanics, p, v, dp, residual, residual_at):
        """Backtrack on the coupling residual, then learn an accepted secant."""
        merit = float(residual @ residual)
        alpha = 1.0
        for _ in range(12):
            try:
                p_new = p + alpha * dp
                v_new = np.asarray(mechanics(p_new), dtype=float)
                r_new = residual_at(p_new, v_new)
                next_merit = float(r_new @ r_new)
                if np.isfinite(next_merit) and next_merit <= (1 - 1e-4 * alpha) * merit:
                    break
            except RuntimeError:
                pass
            alpha *= 0.5
        else:
            raise RuntimeError("cavity pressure solve did not converge: line search could not reduce the volume residual")
        # Broyden: make the compliance reproduce the change just seen.
        dp = alpha * dp
        change = v_new - v
        norm_squared = dp @ dp
        if np.isfinite(norm_squared) and norm_squared > np.finfo(float).eps:
            self.compliance += np.outer(change - self.compliance @ dp, dp) / norm_squared
        return p_new, v_new


class CoupledCavityPressures(CavityPressures):
    """The cavity pressures as unknowns of the heart's own Newton solve.

    :class:`CavityPressures` solves the heart at fixed pressures and corrects
    the pressures in an outer loop.  Here, as in Augustin et al. (CMAME 386,
    2021), displacement and pressures are one Newton system: the
    four cavity equations ``volume(u) = volume a step ago + circulation inflow
    - outflow`` border the mechanics, and each correction solves both by the
    Schur complement (:meth:`~torchcor.mechanics.solver.QuasiStaticSolver._bordered`).
    The heart's compliance is not estimated but exact at every iterate, and a
    step ends when the force balance and the volumes are both converged.

    ``mechanics`` must offer ``solve_bordered``, ``volumes``,
    ``volume_gradient``, ``pressure_load`` and ``set_pressures``
    (:class:`CavityMechanics` with a dynamic solver).  ``compliance`` is
    accepted for the interface and unused.
    """

    needs_compliance = False                     # it is exact at every iterate

    def _step(self, dt, mechanics):
        p_n = self.p
        circuit_volume = self.circulation.chamber_volumes()
        p = p_n.copy()
        if self._previous is not None:            # extrapolate the last change
            p_before, dt_before = self._previous
            p = p_n + (p_n - p_before) * (dt / dt_before)
        border = _CavityBorder(self, mechanics, dt, p_n, circuit_volume, p)
        v = mechanics.solve_bordered(p, border)
        state, carried, residual = border.last
        self.circulation.accept(state)
        self._previous = (p_n, dt)
        self.p, self.volume = border.p.copy(), v
        self.history.append(dict(pressure=self.p.copy(), volume=v.copy(),
                                 flows=dict(zip(self.flow_names, (carried / dt).tolist())),
                                 iterations=border.updates + 1,
                                 residual=float(np.abs(residual).max()),
                                 volume_residual=residual.copy()))
        return self.p, v, border.updates + 1, True


class _CavityBorder:
    """The cavity pressures and volume equations bordering a mechanics Newton solve."""

    def __init__(self, coupled, mechanics, dt, p_n, circuit_volume, p):
        self.coupled, self.mechanics = coupled, mechanics
        self.dt, self.p_n, self.circuit_volume = dt, p_n, circuit_volume
        self.p, self.updates, self.last = np.asarray(p, dtype=float).copy(), 0, None

    def residual(self, u):
        """Volume mismatch at displacement ``u`` and the current pressures."""
        v = self.mechanics.volumes(u)
        state, change, carried = self.coupled.circulation.run(self.dt, self.p_n, self.p)
        residual = v - (self.circuit_volume + change)
        if not (np.isfinite(v).all() and np.isfinite(residual).all()):
            raise RuntimeError("non-finite cavity volume or circulation residual")
        self.last, self._change = (state, carried, residual), change
        return residual

    def satisfied(self, u):
        return bool(np.abs(self.residual(u)).max() <= self.coupled.tol)

    def gradient(self, u):
        return self.mechanics.volume_gradient(u)

    def load(self, u):
        return self.mechanics.pressure_load(u)

    def slope(self):
        """``d(residual)/d(pressures)`` from the circulation side: minus its volume slope."""
        return -self.coupled._circulation_slope(self.dt, self.p_n, self.p, self._change)

    def limit(self, dp):
        """A pressure correction capped at ``max_change`` per iteration, like the outer loop's."""
        return dp * min(1.0, self.coupled.max_change / max(np.abs(dp).max(), 1e-12))

    def move(self, dp):
        """Load a trial at the accepted pressures plus ``dp``, without accepting it."""
        self.mechanics.set_pressures(self.p + dp)

    def commit(self, dp):
        self.p = self.p + dp
        self.updates += 1
        self.mechanics.set_pressures(self.p)


class CavityMechanics:
    """The heart as :class:`CavityPressures` expects it: pressures in, volumes out.

    ``surfaces`` maps each cavity's name, in the circulation's order, to its
    closed lining triangles.  ``loads`` is the dictionary the mechanics
    boundary reads its cavity pressures from; it is written in place.
    ``pressure_scale`` is mechanics stress per circulation pressure unit and
    ``volume_unit`` mechanics volume per circulation volume unit (kPa per mmHg
    and mm^3 per mL, say).

    A cavity in ``caps``, mapped to its valve-ring nodes, has an open lining
    instead, bounded by that ring: its volume is that of the lining closed by
    the triangles from each ring edge to the mean of the current ring nodes, a
    cap that moves with the ring, as for a ventricle truncated at the base.
    The cap carries no pressure.

    A lining of six-node triangles (``(n, 6)``, e.g. the face set of a promoted,
    quadratic mesh) is measured on its curved deformed faces, exactly: volume,
    :meth:`volume_gradient` and :meth:`pressure_load` with the face rule of
    :class:`~torchcor.mechanics.boundary.FollowerPressure`, and the cap from each
    curved ring edge (midside nodes in the ring are ignored; the apex is the
    mean of the ring vertices).  Its volume is signed by the lining's orientation
    in the reference configuration, so it stays positive unless the cavity turns
    inside out.  Three-node linings are measured through their vertices.

    Mechanics is ``coupling`` alone (quasi-static) or ``dynamic``, a
    :class:`~torchcor.mechanics.dynamics.FirstOrderDynamicSolver` on the same
    problem.  Each step: :meth:`set_active` and :meth:`begin_step`, then any
    number of pressure trials, then :meth:`accept`.
    """

    def __init__(self, coupling, loads, surfaces, *, dynamic=None, pressure_scale=1.0,
                 volume_unit=1.0, caps=None):
        self._volume = enclosed_volume
        self.coupling, self.loads, self.dynamic = coupling, loads, dynamic
        self.cavities = list(surfaces)
        self.surfaces = [surfaces[c] for c in self.cavities]
        self.pressure_scale, self.volume_unit = float(pressure_scale), float(volume_unit)
        caps = {} if caps is None else caps
        unknown = set(caps) - set(self.cavities)
        if unknown:
            raise ValueError(f"caps name cavities without a lining: {sorted(unknown)}")
        n_points = coupling.mesh.points.shape[0]
        # Six-node linings are measured on their curved faces (checked in
        # _CurvedLining); three-node ones through their vertices: per cavity, the
        # closed triangles whose volume is measured and the ring whose mean is
        # the extra point n_points (None: no cap).
        self._quadratic = [_CurvedLining(triangles, caps.get(c), coupling.mesh.points)
                           if triangles.shape[1] == 6 else None
                           for c, triangles in zip(self.cavities, self.surfaces)]
        self._closed = [(None, None) if quadratic is not None else
                        self._close(triangles, caps.get(c), n_points)
                        for c, triangles, quadratic in zip(self.cavities, self.surfaces, self._quadratic)]
        # Connectivity is fixed for the run: check the linings are closed once;
        # each trial then only needs their divergence-theorem volume.
        for triangles, ring in self._closed:
            if triangles is not None:
                enclosed_volume(self._points(coupling.mesh.points, ring), triangles)
        self.active = dict(tension=None, stiffness=None, stretch=None)
        self._start_fields = None                 # the material's active fields at step start
        self.calls, self.wall_seconds = 0, 0.0

    def set_active(self, tension, stiffness):
        """Nodal tension and active stiffness for this step; ``active["stretch"]`` is the accepted cell stretch."""
        self.active.update(tension=tension, stiffness=stiffness)

    def begin_step(self, dt, time):
        """Start a dynamic step ending at ``time``; quasi-statics passes the fields per solve."""
        if self.dynamic is not None:
            # Snapshot the material's active fields for restore(): a failed
            # trial leaves its own fields in the material.
            c = self.coupling
            self._start_fields = tuple(None if f is None else f.clone()
                                       for f in (c.tension, c.stiffness, c.reference_stretch))
            self.dynamic.begin_step(dt, time=time)
            self.coupling.set_active_fields(self.active["tension"],
                                            stiffness_nodal=self.active["stiffness"],
                                            reference_stretch_cell=self.active["stretch"])

    def accept(self):
        if self.dynamic is not None:
            self.dynamic.accept_trial()

    @staticmethod
    def _close(triangles, ring, n_points):
        """``(triangles, ring)``: the lining, with its cap fan to point ``n_points`` if ``ring``."""
        if ring is None:
            return triangles, None
        ring = torch.as_tensor(ring, dtype=torch.long, device=triangles.device).unique()
        edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        code = edges[:, 0] * n_points + edges[:, 1]
        boundary = edges[~torch.isin(code, edges[:, 1] * n_points + edges[:, 0])]
        if not torch.equal(boundary.unique(), ring):
            raise ValueError("a capped lining must be bounded by exactly its ring nodes")
        # Each boundary edge, reversed, with the ring mean: matched edges, so closed.
        apex = torch.full((boundary.shape[0], 1), n_points, dtype=torch.long,
                          device=triangles.device)
        return torch.cat([triangles, torch.cat([boundary.flip(1), apex], dim=1)]), ring

    @staticmethod
    def _points(x, ring):
        """``x``, and the mean of the ring nodes as one more point if there is a cap."""
        return x if ring is None else torch.cat([x, x[ring].mean(dim=0, keepdim=True)])

    def volumes(self, displacement=None):
        u = self.coupling.displacement if displacement is None else displacement
        x = self.coupling.mesh.points + u.reshape(-1, 3)
        return np.array([(float(quadratic.orientation * quadratic.measure(x, gradient=False)[0])
                          if quadratic is not None else
                          self._volume(self._points(x, ring), triangles, check_closed=False))
                         / self.volume_unit
                         for (triangles, ring), quadratic in zip(self._closed, self._quadratic)])

    def set_pressures(self, pressures):
        """Write cavity pressures, in circulation units, to the loads the boundary reads."""
        for cavity, value in zip(self.cavities, pressures):
            self.loads[cavity] = float(value) * self.pressure_scale

    def volume_gradient(self, displacement):
        """``d(volume)/d(displacement)`` of each cavity, ``(n_cavities, n_dofs)``.

        The derivative of :func:`enclosed_volume`, ``|sum a . (b x c)| / 6``,
        vertex by vertex, in circulation volume units per mechanics length.  A
        cap's apex is the ring mean, so its share goes equally to the ring nodes.
        """
        x = self.coupling.mesh.points + displacement.reshape(-1, 3)
        rows = []
        for (triangles, ring), quadratic in zip(self._closed, self._quadratic):
            if quadratic is not None:
                rows.append(quadratic.measure(x)[1].reshape(-1)
                            * (quadratic.orientation / self.volume_unit))
                continue
            points = self._points(x, ring)
            a, b, c = (points[triangles[:, i]] for i in range(3))
            sign = torch.sign((a * torch.linalg.cross(b, c)).sum())
            grad = torch.zeros_like(points)
            for vertex, (p, q) in enumerate(((b, c), (c, a), (a, b))):
                grad.index_add_(0, triangles[:, vertex], torch.linalg.cross(p, q))
            if ring is not None:
                grad, apex = grad[:-1], grad[-1]
                grad[ring] += apex / ring.numel()
            rows.append(grad.reshape(-1) * (sign / (6.0 * self.volume_unit)))
        return torch.stack(rows)

    def pressure_load(self, displacement):
        """``dR/dp``: the force residual of a unit cavity pressure, ``(n_cavities, n_dofs)``.

        A follower pressure ``p`` adds ``p * integral(N n da)`` to the residual; on a
        linear triangle that is a third of the deformed area vector at each
        vertex.  In mechanics force units per circulation pressure unit.
        """
        x = self.coupling.mesh.points + displacement.reshape(-1, 3)
        rows = []
        for triangles, quadratic in zip(self.surfaces, self._quadratic):
            if quadratic is not None:
                rows.append(quadratic.load(x).reshape(-1) * self.pressure_scale)
                continue
            a, b, c = (x[triangles[:, i]] for i in range(3))
            share = torch.linalg.cross(b - a, c - a) / 6.0
            load = torch.zeros_like(x)
            for vertex in range(3):
                load.index_add_(0, triangles[:, vertex], share)
            rows.append(load.reshape(-1) * self.pressure_scale)
        return torch.stack(rows)

    def solve_bordered(self, pressures, border):
        """One dynamic solve with the cavity pressures as extra Newton unknowns.

        ``border`` is the :attr:`~torchcor.mechanics.solver.QuasiStaticSolver.border`
        of the solve; it moves the pressures with :meth:`set_pressures`.
        Returns the volumes of the converged trial.
        """
        if self.dynamic is None:
            raise RuntimeError("a bordered solve needs the dynamic mechanics solver")
        start = time.perf_counter()
        self.set_pressures(pressures)
        self.dynamic.border = border
        try:
            displacement, report = self.dynamic.solve_trial(u=self.coupling.displacement)
        finally:
            self.dynamic.border = None
        self.calls += 1
        self.wall_seconds += time.perf_counter() - start
        if not report.converged:
            raise RuntimeError(f"coupled dynamic mechanics failed: {report.cutbacks}")
        self.coupling.displacement = displacement
        return self.volumes()

    def __call__(self, pressures):
        start = time.perf_counter()
        self.set_pressures(pressures)
        if self.dynamic is None:
            self.coupling.solve(self.active["tension"], stiffness_nodal=self.active["stiffness"],
                                reference_stretch_cell=self.active["stretch"],
                                return_stretch=False)
        else:
            displacement, report = self.dynamic.solve_trial(u=self.coupling.displacement)
            if not report.converged:
                raise RuntimeError(f"dynamic mechanics failed: {report.cutbacks}")
            self.coupling.displacement = displacement
        result = self.volumes()
        self.calls += 1
        self.wall_seconds += time.perf_counter() - start
        return result

    def checkpoint(self):
        accepted = self.coupling.displacement if self.dynamic is None else self.dynamic.displacement
        return accepted.clone(), dict(self.loads)

    def restore(self, saved):
        """Back to the accepted state -- displacement, loads and active material fields.

        A failed trial leaves its own active fields in the material; the next
        :meth:`begin_step` builds its damping stiffness from whatever is there,
        so the fields the step started from are copied back first.
        """
        self.coupling.displacement, loads = saved
        self.loads.update(loads)
        if self.dynamic is not None:
            self.dynamic.reject_step()
            if self._start_fields is not None:
                c = self.coupling
                for buffer, start in zip((c.tension, c.stiffness, c.reference_stretch),
                                         self._start_fields):
                    if start is not None:
                        buffer.copy_(start)


class ElectromechanicsRunner:
    """Electrophysiology, contraction, mechanics and circulation, advanced together.

    Pass as ``ReactionEikonal.solve(on_step=runner)``.  Every electrophysiology
    step the contraction model advances (``driver``, an
    :class:`ActiveTensionDriver` whose stretch is a :class:`HeldStretch`).  At
    the times ``next_solve(t)`` returns, the heart (:class:`CavityMechanics`)
    and circulation agree on the cavity pressures (:class:`CavityPressures`),
    and the new fibre stretch is handed back to contraction over the next
    interval.  A coupling that uses a compliance estimate has it measured at
    the first such step, and again whenever a dynamic step changes length,
    since it depends on it.
    A step that fails is redone from the accepted state as two half steps, at
    most ``max_halvings`` times over (see :meth:`_advance`).

    ``circulation_time`` multiplies each mechanics interval to give the
    circulation's time step in its own unit (e.g. 1e-3 for ms to s); the
    circulation runs on the heart's clock.
    ``active_nodes`` masks calcium to nodes that have a cell model.
    ``after_mechanics(t, iterations, converged)`` and ``after_step(t, vm,
    calcium)`` are the caller's output hooks; ``log`` receives messages.
    """

    def __init__(self, driver, heart, pressures, next_solve, *, circulation_time=1.0,
                 active_nodes=None, preconditioner=None, after_mechanics=None,
                 after_step=None, log=None, max_halvings=4):
        self.driver, self.heart, self.pressures = driver, heart, pressures
        self.next_solve, self.circulation_time = next_solve, float(circulation_time)
        self.inactive = None if active_nodes is None else ~active_nodes
        self.preconditioner = preconditioner
        self.after_mechanics, self.after_step, self.log = after_mechanics, after_step, log
        self.max_halvings = int(max_halvings)
        self.last, self.due, self.step_length = 0.0, None, None
        self._accepted_active = None              # tension and stiffness of the last step

    def start(self, contraction_stretch, interval):
        """Begin at the contraction model's own stretch, moving to the mechanics' over ``interval``."""
        held = self.driver.stretch
        held.hold(contraction_stretch)
        nodal, cell = self.heart.coupling.stretch()
        held.advance(nodal, now=0.0, interval=interval)
        self.heart.active["stretch"] = cell
        self.last, self.due = 0.0, self.next_solve(0.0)

    def __call__(self, t, vm, calcium):
        if self.inactive is not None:
            calcium.masked_fill_(self.inactive, 0.0)
        self.driver(t, vm, calcium)
        if t >= self.due - 1e-9:
            self._mechanics(t)
        if self.after_step is not None:
            self.after_step(t, vm, calcium)

    def _mechanics(self, t):
        held = self.driver.stretch
        lam = held.value.clone()
        active = (self.driver.tension.clone(), self.driver.model.active_stiffness(lam))
        nodal, cell = self._advance(t, active, self.max_halvings)
        self.heart.active["stretch"] = cell
        self.due = self.next_solve(t)
        if self.due > t + 1e-9:
            held.advance(nodal, now=t, interval=self.due - t)

    def _advance(self, t, active, halvings):
        """Mechanics and circulation to ``t``; a step that fails is redone as two halves.

        A failed step leaves the accepted state untouched (:meth:`CavityPressures.step`
        restores it), so it can be retried from there in two steps of half the
        length, recursively -- the standard increment cutback of nonlinear
        finite-element solvers.  The active tension and stiffness
        are linear in time across the step, from the last accepted ones to
        ``active``.  The reference stretch of the stabilized active stress
        (``heart.active["stretch"]``) is the one the tension was computed for, so
        it stays the accepted stretch of the whole step's start until the whole
        step is done.  ``halvings`` bounds the recursion; at its end the failure
        is raised.  Returns the nodal and cell fibre stretch at ``t``.
        """
        try:
            return self._step(t, active)
        except RuntimeError as error:
            if halvings <= 0:
                raise
            middle = 0.5 * (self.last + t)
            if self.log is not None:
                self.log(f"mechanics step to {t:.4g} ms failed ({error}); "
                         f"redoing it as two steps of {t - middle:.4g} ms")
            start = self._accepted_active or active
            self._advance(middle, tuple(0.5 * (a + b) for a, b in zip(start, active)),
                          halvings - 1)
            return self._advance(t, active, halvings - 1)

    def _step(self, t, active):
        """One mechanics step to ``t`` at the given active tension and stiffness."""
        heart, pressures = self.heart, self.pressures
        heart.set_active(*active)
        dt = t - self.last
        heart.begin_step(dt, t)
        # A dynamic step of a new length changes the tangent's mass term, so
        # the preconditioner is rebuilt -- and so is the compliance estimate,
        # for a coupling that uses one.
        changed = self.step_length is not None and abs(dt - self.step_length) > 1e-8
        if changed and heart.dynamic is not None and self.preconditioner is not None:
            self.preconditioner.force_refresh()
        if pressures.needs_compliance and (self.step_length is None
                                           or (changed and heart.dynamic is not None)):
            pressures.compliance = CavityPressures.measure_compliance(heart, pressures.p)
            if self.log is not None:
                self.log("heart compliance (diagonal): "
                         f"{np.round(np.diag(pressures.compliance), 3).tolist()}")
        self.step_length = dt
        _, _, iterations, converged = pressures.step(self.circulation_time * dt, heart)
        heart.accept()
        self.last, self._accepted_active = t, active
        nodal, cell = heart.coupling.stretch()
        if self.after_mechanics is not None:
            self.after_mechanics(t, iterations, converged)
        return nodal, cell
