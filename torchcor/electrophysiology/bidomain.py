import time
import warnings
from pathlib import Path

import torch

from torchcor.core.assemble import Matrices1D_3DSurface, Matrices3D, Matrices3DSurface
from torchcor.core.mesh import Element, Elems, region_node_idx
from torchcor.core.preconditioner import Preconditioner
from torchcor.core.solver import ConjugateGradient
from torchcor.core.stimulation import Stimuli
from torchcor.electrophysiology.monodomain import Monodomain
from torchcor.mechanics.preconditioner import (SmoothedAggregationAMG, _aggregate, _matmul,
                                               _tentative)


def _compact(A: torch.Tensor) -> torch.Tensor:
    """The CSR matrix ``A`` with 32-bit indices, when they fit.

    A matrix-vector product reads every index once: 32-bit indices make the
    products, which dominate the run time, ~10% faster.
    """
    if A.values().numel() >= 2 ** 31 or A.crow_indices().dtype == torch.int32:
        return A
    return torch.sparse_csr_tensor(A.crow_indices().int(), A.col_indices().int(), A.values(),
                                   A.shape)


class ScalarAMG(SmoothedAggregationAMG):
    """Smoothed-aggregation multigrid for an operator with one unknown per node.

    :class:`~torchcor.mechanics.preconditioner.SmoothedAggregationAMG` with the
    constant as the near-null space instead of rigid-body modes, built once
    from a fixed CSR matrix by :meth:`build`.  The coarsest level is solved
    with a pseudo-inverse, so the operator may be singular with the constant
    as its null space, as the bidomain elliptic operator is without a ground.
    One application is one symmetric V-cycle, a valid preconditioner for CG.

    The default smoother is one damped Jacobi sweep (Chebyshev of degree 1)
    before and after the coarse correction.  Each extra degree costs one more
    product with the finest matrix per sweep: on the ventricle demo degree 2
    saves ~10% of the iterations but costs ~40% more per iteration.
    """

    def __init__(self, coarse_size: int = 2000, max_levels: int = 10, degree: int = 1) -> None:
        super().__init__(coordinates=None, coarse_size=coarse_size,
                         max_levels=max_levels, degree=degree)
        self.coarse_inverse = None

    def build(self, A: torch.Tensor) -> "ScalarAMG":
        """Build the hierarchy of the CSR matrix ``A``.

        The set-up draws random numbers (aggregation priorities, eigenvalue
        estimates) from a fixed seed of ``A``'s device generator, whose state is
        restored after: a matrix always gets the same hierarchy, so repeated
        simulations agree to round-off rather than to the solver tolerance.
        """
        generator = torch.cuda.default_generators[A.device.index] if A.is_cuda else torch.default_generator
        state = generator.get_state()
        generator.manual_seed(0)
        try:
            self.levels = []
            for P_tent, block in self._tentatives(A):
                level = self._level(A, block)
                P = self._smoothed(A, level, P_tent)
                R = P.t().to_sparse_csr()
                level.update(P=P, R=R)
                self.levels.append(level)
                A = _matmul(R, _matmul(A, P))
        finally:
            generator.set_state(state)
        self.coarse_inverse = torch.linalg.pinv(A.to_dense(), hermitian=True)
        for level in self.levels:                     # after the set-up, which needs 64-bit
            for key in ("A", "P", "R"):
                level[key] = _compact(level[key])
        return self

    def _tentatives(self, A: torch.Tensor):
        """Piecewise-constant tentative prolongators of every level."""
        B = torch.ones(A.shape[0], 1, dtype=A.dtype, device=A.device)
        tentatives = []
        while A.shape[0] > self.coarse_size and len(tentatives) < self.max_levels - 1:
            aggregate, n_aggregates = _aggregate(A, 1)
            if n_aggregates >= A.shape[0]:            # coarsening has stalled
                break
            P_tent, B = _tentative(aggregate, n_aggregates, B, 1)
            tentatives.append((P_tent, 1))
            A = _matmul(P_tent.t().to_sparse_csr(), _matmul(A, P_tent))
        return tentatives

    def _cycle(self, depth: int, b: torch.Tensor) -> torch.Tensor:
        if depth == len(self.levels):
            return self.coarse_inverse @ b
        return super()._cycle(depth, b)

    def _chebyshev(self, level: dict, b: torch.Tensor, x) -> torch.Tensor:
        """The parent's Chebyshev smoother, with its 1x1 diagonal blocks applied
        elementwise: a batched matrix product of 1x1 blocks is ~100x slower."""
        A, d_inv = level["A"], level["D_inv"].view(-1)
        lo, hi = level["interval"]
        theta, delta = (hi + lo) / 2.0, (hi - lo) / 2.0
        sigma = theta / delta
        rho = 1.0 / sigma
        r = b if x is None else b - A @ x
        d = d_inv * r / theta
        for step in range(self.degree):
            x = d if x is None else x + d
            if step + 1 == self.degree:               # only x is returned
                break
            r = r - A @ d
            rho_next = 1.0 / (2.0 * sigma - rho)
            d = rho_next * rho * d + (2.0 * rho_next / delta) * (d_inv * r)
            rho = rho_next
        return x


class MultigridConjugateGradient:
    """Conjugate gradients preconditioned with :class:`ScalarAMG`, for the elliptic system.

    The interface of :class:`~torchcor.core.solver.ConjugateGradient`:
    :meth:`initialize` sets the first guess, :meth:`solve` returns the solution
    and the number of iterations, and with ``linear_guess`` each solve starts
    from the linear extrapolation of the two before it.  With ``singular=True``
    the matrix's null space is the constant: the right-hand side, the
    preconditioned residuals and the solution are projected to zero mean.

    The iteration stops when the 2-norm of the preconditioned residual -- about
    the norm of the error -- is below ``a_tol``, or below ``r_tol`` times the
    norm of the current solution.
    """

    def __init__(self, A: torch.Tensor, singular: bool, **amg_options) -> None:
        self.singular = singular
        self.amg = ScalarAMG(**amg_options).build(A)
        self.A = self.amg.levels[0]["A"] if self.amg.levels else _compact(A)
        self.x = None
        self.x_prev = None
        self.linear_guess = True

    def initialize(self, x: torch.Tensor, linear_guess: bool = True) -> None:
        self.x = self._project(x.to(self.A.dtype).clone())
        self.x_prev = self.x.clone()
        self.linear_guess = linear_guess

    def _project(self, v: torch.Tensor) -> torch.Tensor:
        return v.sub_(v.mean()) if self.singular else v

    def _precondition(self, r: torch.Tensor) -> torch.Tensor:
        return self._project(self.amg.apply(r))

    def solve(self, b: torch.Tensor, a_tol: float = 1e-6, r_tol: float = 1e-6,
              max_iter: int = 500) -> tuple[torch.Tensor, int]:
        b = b.to(self.A.dtype)
        if self.singular:                             # out of place: b is the caller's
            b = b - b.mean()
        x_n = self.x                                  # x_n and x_n-1 are never changed in place
        x = 2.0 * x_n - self.x_prev if self.linear_guess else x_n.clone()
        self.x_prev = x_n

        r = b - self.A @ x
        z = self._precondition(r)
        p = z
        rz = torch.dot(r, z)
        n_iter = 0
        while True:
            z_norm, x_norm = torch.stack([torch.linalg.vector_norm(z),
                                          torch.linalg.vector_norm(x)]).tolist()
            if z_norm < a_tol or z_norm < r_tol * x_norm or n_iter == max_iter:
                break
            Ap = self.A @ p
            alpha = rz / torch.dot(p, Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            z = self._precondition(r)
            rz_next = torch.dot(r, z)
            p = z + (rz_next / rz) * p
            rz = rz_next
            n_iter += 1

        self.x = self._project(x)
        return self.x, n_iter


class Bidomain(Monodomain):
    """Bidomain model: transmembrane voltage and extracellular potential.

    Parameters are those of :class:`~torchcor.electrophysiology.Monodomain`.
    :meth:`solve` returns the transmembrane voltage frames, like the
    monodomain's; the extracellular potential at the same times is
    :attr:`Phi_e`.  Both are given on all mesh nodes; with a bath, ``Vm`` is NaN
    at the nodes inside the bath (those on the tissue's surface belong to the
    tissue).
    """

    def __init__(self, ionic_models, T, dt, device=None, dtype=None, mass_lumping=False):
        super().__init__(ionic_models, T, dt, device=device, dtype=dtype, mass_lumping=mass_lumping)

        self.K_i = None                    # intracellular stiffness / Chi, on the tissue nodes
        self.K_ie = None                   # bulk stiffness / Chi, all nodes, Dirichlet rows set
        self.M_e = None                    # mass matrix of all nodes, for injected currents
        self.elliptic = None               # MultigridConjugateGradient of K_ie

        self.bath = {}                     # element tag -> bath conductivity (S/m)
        self.tissue_nodes = None           # with a bath: the tissue's mesh nodes, ascending
        self._ionic_regions = [None if im.region_ids is None else list(im.region_ids)
                               for im in ionic_models]   # as given: load_mesh fills in None
        self._ionic_nodes = None           # each ionic model's nodes among the tissue nodes

        self.extracellular_stimuli = None  # injected currents (uA/cm^3)
        self.potential_stimuli = None      # electrode potentials (mV)
        self.ground_nodes = []             # node indices of grounded electrodes
        self.potential_nodes = []          # node indices of potential electrodes
        self.dirichlet_nodes = None        # all nodes whose phi_e is prescribed
        self.dirichlet_diagonal = None
        self.dirichlet_coupling = None     # K_ie columns of the potential electrodes

        self.phi_e = None                  # the latest phi_e, at the start of the last step
        self.Phi_e = None                  # phi_e frames from solve()
        self.ellip_a_tol, self.ellip_r_tol, self.ellip_max_iter = 1e-4, 1e-5, 500   # see solve()
        self.ellip_iter = 0                # elliptic CG iterations of the last step
        self.ellip_time = 0.0              # its solve time (with verbose)

    # ----- set-up ----- #
    def load_mesh(self, path="Data/ventricle/Case_1", unit_conversion=1000):
        self.bath, self.tissue_nodes = {}, None
        super().load_mesh(path, unit_conversion)
        self.extracellular_stimuli = Stimuli(self.n_nodes, self.device, self.dtype)
        self.potential_stimuli = Stimuli(self.n_nodes, self.device, self.dtype)

    def add_conductivity(self, region_ids, il, it, el=None, et=None):
        """Intracellular (``il``, ``it``) and extracellular (``el``, ``et``)
        conductivities along and across the fibres (S/m) of ``region_ids``
        (all regions if ``None``)."""
        if el is None or et is None:
            raise ValueError("the bidomain model needs the extracellular conductivities el and et")
        super().add_conductivity(region_ids, il, it, el, et)

    def add_extracellular_stimulus(self, vtx_filepath, start, duration, intensity,
                                   period=None, count=1):
        """Inject current into the extracellular space at the nodes of ``vtx_filepath``.

        ``intensity`` is a volume density in uA/cm^3 (openCARP's ``I_ex``),
        positive for a current source.  The pulse timing is that of
        :meth:`add_stimulus`.  Without a ground the net injected current is
        removed (spread over the mesh), as openCARP does.
        """
        if period is None:
            period = self.T
        self.extracellular_stimuli.add(vtx_filepath, start, duration, intensity, period, count)

    def add_extracellular_potential(self, vtx_filepath, start, duration, strength,
                                    period=None, count=1):
        """Clamp ``phi_e`` at the nodes of ``vtx_filepath`` to ``strength`` (mV) during
        the pulses, and to 0 mV between them (openCARP's closed-loop ``Phi_ex``)."""
        if period is None:
            period = self.T
        self.potential_stimuli.add(vtx_filepath, start, duration, strength, period, count)
        self.potential_nodes.append(self.potential_stimuli.load_stimulus_region(vtx_filepath))

    def add_ground(self, vtx_filepath):
        """Ground the nodes of ``vtx_filepath``: ``phi_e = 0`` there (openCARP's ``GND_ex``)."""
        self.ground_nodes.append(self.stimuli.load_stimulus_region(vtx_filepath))

    def add_bath(self, region_ids, conductivity=1.0):
        """Make the elements of ``region_ids`` a bath: extracellular space without
        cells, of isotropic conductivity ``conductivity`` (S/m; openCARP's ``g_bath``).

        The tissue is then the other elements, and ``Vm`` is solved for on their
        nodes only.  Bath elements have no ionic model (one with
        ``region_ids=None`` takes the other unlisted tags) and ignore the
        conductivities of :meth:`add_conductivity`.  Electrodes and grounds may
        lie anywhere; transmembrane stimuli act on tissue nodes only.
        """
        if self.elems is None:
            raise RuntimeError("load the mesh before adding a bath")
        tags, mesh_tags = {int(tag) for tag in region_ids}, set(self.unique_regions)
        if not tags <= mesh_tags:
            raise ValueError(f"bath tags {sorted(tags - mesh_tags)} are not in the mesh")
        if mesh_tags <= self.bath.keys() | tags:
            raise ValueError("every element would be in the bath: no tissue is left")
        if not conductivity > 0:
            raise ValueError(f"the bath conductivity must be positive, not {conductivity}")
        self.bath.update(dict.fromkeys(tags, float(conductivity)))
        self.tissue_nodes = region_node_idx(self.elems, sorted(mesh_tags - self.bath.keys()))
        self._assign_ionic_models()

    def _assign_ionic_models(self):
        """:meth:`Monodomain._assign_ionic_models` with no cells in the bath: a model
        with ``region_ids=None`` takes the unlisted tags of the tissue only, and
        no model may list a bath tag.  Tissue nodes left without a model are
        reported by :meth:`assemble`, once the bath is known."""
        for im, region_ids in zip(self.ionic_models, self._ionic_regions):
            im.region_ids = region_ids                # as given
        if self.bath:
            listed = set()
            for i, im in enumerate(self.ionic_models):
                tags = set() if im.region_ids is None else set(map(int, im.region_ids))
                if tags & self.bath.keys():
                    raise ValueError(f"ionic model {i} lists bath tags {sorted(tags & self.bath.keys())}")
                listed |= tags
            defaults = [im for im in self.ionic_models if im.region_ids is None]
            if len(defaults) == 1:                    # (the parent rejects more)
                defaults[0].region_ids = sorted(set(self.unique_regions) - self.bath.keys() - listed)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*have no ionic model")
            super()._assign_ionic_models()

    def _fem(self, nodes, elems):
        """``assemble(sigma) -> (K, M)``, in float64, over the elements ``elems``
        with vertices ``nodes``, for conductivity tensors ``sigma`` of all mesh elements."""
        f64 = torch.float64
        nodes = nodes.to(f64)

        def of(sigma, part):                          # the tensors of one element type
            return sigma if part.idx.numel() == sigma.shape[0] else sigma[part.idx]

        if elems.Ln.data is not None and elems.Tr.data is not None:
            return Matrices1D_3DSurface(vertices=nodes, elems=elems, device=self.device,
                                        dtype=f64).assemble_matrices
        if elems.Tr.data is not None:
            fem = Matrices3DSurface(vertices=nodes, triangles=elems.Tr.data, device=self.device, dtype=f64)
            return lambda sigma: fem.assemble_matrices(of(sigma, elems.Tr))
        if elems.Tt.data is not None:
            fem = Matrices3D(vertices=nodes, tetrahedrons=elems.Tt.data, device=self.device, dtype=f64)
            return lambda sigma: fem.assemble_matrices(of(sigma, elems.Tt))
        raise ValueError("the mesh has no line, triangle or tetrahedron elements")

    def _tissue_elems(self, local):
        """The tissue's elements, with their nodes renumbered by ``local`` (mesh -> tissue)."""
        bath = torch.tensor(sorted(self.bath), device=self.device)
        tissue = Elems()
        tissue.device = self.device
        for name in ("Ln", "Tr", "Tt"):
            part = getattr(self.elems, name)
            if part.data is not None:
                keep = ~torch.isin(part.region, bath)
                if keep.any():
                    setattr(tissue, name, Element(data=local[part.data[keep]], idx=part.idx[keep],
                                                  region=part.region[keep]))
        return tissue

    @staticmethod
    def _lumped(M):
        """The diagonal matrix of the row sums of ``M``."""
        n = M.shape[0]
        idx = torch.arange(n, device=M.device)
        return torch.sparse_coo_tensor(torch.stack([idx, idx]), torch.sparse.sum(M, dim=1).to_dense(),
                                       (n, n), check_invariants=False).coalesce()

    def assemble(self):
        self.sigma_i, self.sigma_e, self.sigma_m = self.conductivity.calculate_sigma(self.fibres)
        if self.sigma_i is None or self.sigma_e is None:
            raise ValueError("the bidomain model needs intra- and extracellular conductivities: "
                             "call add_conductivity with il, it, el and et")

        f64 = torch.float64
        sigma_i = self.sigma_i.to(f64)
        sigma_ie = sigma_i + self.sigma_e.to(f64)     # bulk conductivity
        assemble_mesh = assemble_tissue = self._fem(self.nodes, self.elems)
        self._ionic_nodes = [im.node_indices for im in self.ionic_models]
        if self.bath:
            g_bath = torch.zeros(self.regions.shape[0], dtype=f64, device=self.device)
            for tag, g in self.bath.items():
                g_bath[self.regions == tag] = g
            in_bath = g_bath > 0
            sigma_ie[in_bath] = g_bath[in_bath, None, None] * torch.eye(3, dtype=f64, device=self.device)
            local = torch.full((self.n_nodes,), -1, dtype=torch.long, device=self.device)
            local[self.tissue_nodes] = torch.arange(self.tissue_nodes.numel(), device=self.device)
            assemble_tissue = self._fem(self.nodes[self.tissue_nodes], self._tissue_elems(local))
            self._ionic_nodes = [local[idx] for idx in self._ionic_nodes]
            for stim in self.stimuli.stimulus_list:
                if bool(stim.stimulus[local < 0].any()):
                    warnings.warn(f"{stim.vtx_filepath}: its nodes in the bath get no "
                                  f"transmembrane stimulus")
        n_tissue = self.n_nodes if self.tissue_nodes is None else self.tissue_nodes.numel()
        n_free = n_tissue - sum(idx.numel() for idx in self._ionic_nodes)
        if n_free:
            warnings.warn(f"{n_free} tissue nodes have no ionic model: they carry no ionic "
                          f"current and start at 0 mV")

        # parabolic system, on the tissue nodes: the monodomain's with K_i in place of K
        K_i, M = assemble_tissue(sigma_i)
        K_i = (K_i / self.Chi).coalesce()
        if self.mass_lumping:
            M = self._lumped(M)
        A = (M * self.Cm + K_i * (self.dt * self.theta)).coalesce()
        self.pcd = Preconditioner()
        self.pcd.create_Jocobi(A)
        self.M = _compact(M.to_sparse_csr())
        self.K_i = _compact(K_i.to_sparse_csr())
        self.K = self.K_i
        self.A = _compact(A.to_sparse_csr())
        self.cg = ConjugateGradient(self.pcd, self.A, dtype=torch.float64)
        del K_i, M, A, sigma_i                        # free before the elliptic set-up

        # elliptic system, on all nodes; injected currents act through all nodes' mass matrix
        K_ie, M_e = assemble_mesh(sigma_ie)
        del sigma_ie
        K_ie = (K_ie / self.Chi).coalesce()
        self.M_e = self.M
        if self.bath:                                 # kept only if needed
            self.M_e = None
            if self.extracellular_stimuli.stimulus_list:
                self.M_e = _compact((self._lumped(M_e) if self.mass_lumping else M_e).to_sparse_csr())
        del M_e
        diagonal = torch.zeros(self.n_nodes, dtype=f64, device=self.device)
        rows, cols = K_ie.indices()
        on_diagonal = rows == cols
        diagonal[rows[on_diagonal]] = K_ie.values()[on_diagonal]
        if not bool((diagonal > 0).all()):
            raise ValueError(f"{int((diagonal <= 0).sum())} nodes have no conductivity: call "
                             f"add_conductivity or add_bath for every region of the mesh")
        K_ie = self._apply_dirichlet(K_ie, diagonal).to_sparse_csr()
        self.elliptic = MultigridConjugateGradient(K_ie, singular=self.dirichlet_nodes is None)
        self.K_ie = self.elliptic.A                   # the same matrix, with 32-bit indices

    def _apply_dirichlet(self, K_ie, diagonal):
        """Prescribe ``phi_e`` on grounded and potential-electrode nodes.

        Their rows and columns of ``K_ie`` are replaced by the diagonal entry,
        which keeps the system symmetric; the columns of the potential
        electrodes are kept in :attr:`dirichlet_coupling` to move their
        prescribed values to the right-hand side.
        """
        self.dirichlet_nodes = self.dirichlet_coupling = None
        if not self.ground_nodes and not self.potential_nodes:
            return K_ie
        nodes = torch.unique(torch.cat(self.ground_nodes + self.potential_nodes))
        fixed = torch.zeros(self.n_nodes, dtype=torch.bool, device=self.device)
        fixed[nodes] = True
        rows, cols = K_ie.indices()
        values = K_ie.values()
        if self.potential_nodes:
            coupled = fixed[cols] & ~fixed[rows]
            self.dirichlet_coupling = _compact(torch.sparse_coo_tensor(
                torch.stack([rows[coupled], cols[coupled]]), values[coupled],
                K_ie.shape, check_invariants=False).coalesce().to_sparse_csr())
        keep = ~(fixed[rows] | fixed[cols])
        self.dirichlet_nodes = nodes
        self.dirichlet_diagonal = diagonal[nodes]
        return torch.sparse_coo_tensor(
            torch.stack([torch.cat([rows[keep], nodes]), torch.cat([cols[keep], nodes])]),
            torch.cat([values[keep], self.dirichlet_diagonal]),
            K_ie.shape, check_invariants=False).coalesce()

    # ----- time stepping ----- #
    def _on_tissue(self, x):
        """The tissue nodes' values of ``x``, given on all nodes."""
        return x if self.tissue_nodes is None else x[self.tissue_nodes]

    def _on_mesh(self, x, fill=0.0):
        """``x``, given on the tissue nodes, on all nodes: ``fill`` in the bath."""
        if self.tissue_nodes is None:
            return x
        return x.new_full((self.n_nodes,), fill).index_copy_(0, self.tissue_nodes, x)

    @staticmethod
    def _active(stimuli, t):
        """Whether any pulse of ``stimuli`` is on at time ``t`` (see Stimuli.apply)."""
        for stim in stimuli.stimulus_list:
            since = t - stim.start
            if 0 <= since // stim.period < stim.count and since % stim.period < stim.duration:
                return True
        return False

    def _elliptic_rhs(self, u, t):
        """Right-hand side of the elliptic system for ``Vm = u`` (on the tissue nodes),
        stimuli at time ``t`` (``None``: no extracellular stimuli, electrodes held at 0 mV)."""
        b = self._on_mesh(-(self.K_i @ u))
        if t is not None and self._active(self.extracellular_stimuli, t):
            I_e = self.extracellular_stimuli.apply(t).to(torch.float64) * (1e-3 / self.Chi)
            b += self.M_e @ I_e                       # uA/cm^3 -> uA/mm^3, over Chi like K
        if self.dirichlet_nodes is not None:
            phi_D = None
            if t is not None and self._active(self.potential_stimuli, t):
                phi_D = self.potential_stimuli.apply(t).to(torch.float64)
                b -= self.dirichlet_coupling @ phi_D
            b[self.dirichlet_nodes] = 0.0 if phi_D is None else \
                self.dirichlet_diagonal * phi_D[self.dirichlet_nodes]
        return b

    def _solve_elliptic(self, u, t):
        """``phi_e`` on all nodes for ``Vm = u`` and the extracellular stimuli at time ``t``."""
        phi_e, n_iter = self.elliptic.solve(self._elliptic_rhs(u, t), a_tol=self.ellip_a_tol,
                                            r_tol=self.ellip_r_tol, max_iter=self.ellip_max_iter)
        if n_iter >= self.ellip_max_iter:
            raise Exception(f"the elliptic solve did not converge within {self.ellip_max_iter} "
                            f"iterations (t = {t} ms)")
        return phi_e, n_iter

    def step(self, u, t, a_tol, r_tol, max_iter, verbose=False):
        """Advance ``u = Vm``, on the tissue nodes, over the step that ends at time ``t``.

        Returns what :meth:`Monodomain.step` returns, with ``electric_time``
        covering both systems.  The step's elliptic solution -- ``phi_e`` at its
        start, on all nodes -- is left in :attr:`phi_e`, its iterations in
        :attr:`ellip_iter` and, with ``verbose``, its time in :attr:`ellip_time`.
        """
        ionic_time = electric_time = self.ellip_time = 0.0
        timed = verbose and self.device.type == "cuda"
        if verbose:
            if timed:
                torch.cuda.synchronize()
            start_time = time.time()
        t_mid = t - 0.5 * self.dt                     # the step's stimuli, at its midpoint
        u = u.to(torch.float64)

        ### elliptic: phi_e at the start of the step ###
        self.phi_e, self.ellip_iter = self._solve_elliptic(u, t_mid)
        if verbose:
            if timed:
                torch.cuda.synchronize()
            self.ellip_time = time.time() - start_time
            start_time = time.time()

        ### ionic, then the transmembrane stimulus (operator splitting) ###
        v = u.clone()
        for im, idx in zip(self.ionic_models, self._ionic_nodes):
            v[idx] += self.dt * im.differentiate(u[idx].to(self.dtype))
        v += self.dt * self._on_tissue(self.stimuli.apply(t_mid))
        if verbose:
            if timed:
                torch.cuda.synchronize()
            ionic_time = time.time() - start_time
            start_time = time.time()

        ### parabolic: Crank-Nicolson from v, with phi_e ###
        phi_e = self._on_tissue(self.phi_e)
        b = self.Cm * (self.M @ v) - self.dt * (self.K_i @ ((1.0 - self.theta) * v + phi_e))
        u, n_iter = self.cg.solve(b, a_tol=a_tol, r_tol=r_tol, max_iter=max_iter)
        if verbose:
            if timed:
                torch.cuda.synchronize()
            electric_time = time.time() - start_time + self.ellip_time

        return u, n_iter, ionic_time, electric_time

    def solve(self, a_tol, r_tol, max_iter, linear_guess=True, snapshot_interval=5, verbose=True,
              result_path=None, ellip_a_tol=1e-4, ellip_r_tol=1e-5, ellip_max_iter=500):
        """Run the simulation and return the ``(frames, nodes)`` transmembrane voltage.

        ``a_tol``, ``r_tol`` and ``max_iter`` set the parabolic solve, as for
        the monodomain model, and ``ellip_*`` the elliptic one (see
        :class:`MultigridConjugateGradient`).  The elliptic defaults leave an
        error far below the parabolic one's: on the ventricle demo, against a
        solve to 1e-10, activation times differ by < 0.001 ms and ``phi_e`` by
        < 0.05 mV.  Frames are taken every ``snapshot_interval`` ms from t = 0;
        :attr:`Phi_e` holds the extracellular potential at the same times.
        """
        self.result_path = None if result_path is None else Path(result_path)
        self.snapshot_interval = snapshot_interval
        self.ellip_a_tol, self.ellip_r_tol, self.ellip_max_iter = ellip_a_tol, ellip_r_tol, ellip_max_iter
        ts_per_frame = round(snapshot_interval / self.dt)
        if ts_per_frame < 1 or abs(snapshot_interval / self.dt - ts_per_frame) > 1e-9:
            raise ValueError(f"snapshot_interval = {snapshot_interval} ms is not a whole number "
                             f"of time steps of dt = {self.dt} ms")

        assemble_time = time.time()
        self.assemble()
        if verbose:
            levels = [level["A"].shape[0] for level in self.elliptic.amg.levels]
            levels.append(self.elliptic.amg.coarse_inverse.shape[0])
            print(f"assembled in {time.time() - assemble_time:.2f}s | elliptic multigrid levels: "
                  f"{levels}", flush=True)

        u = torch.zeros(self.M.shape[0], dtype=torch.float64, device=self.device)   # tissue nodes
        for im, idx in zip(self.ionic_models, self._ionic_nodes):
            u[idx] = im.initialize(idx.shape[0]).to(torch.float64)
        self.cg.initialize(x=u, linear_guess=linear_guess)
        self.elliptic.initialize(x=torch.zeros(self.n_nodes, dtype=torch.float64, device=self.device),
                                 linear_guess=linear_guess)

        t = 0.0
        solving_time = time.time()
        total_ionic_time = total_electric_time = total_ellip_time = 0.0
        n_total_iter = n_total_ellip_iter = 0
        nan = float("nan")                            # Vm in the bath
        Vm_frames = [self._on_mesh(u, nan).to(self.dtype, copy=True)]
        phie_frames = []
        for n in range(1, self.nt + 1):
            t = n * self.dt
            u, n_iter, ionic_time, electric_time = self.step(u, t, a_tol, r_tol, max_iter, verbose)
            if n_iter >= max_iter:
                raise Exception(f"the parabolic solve did not converge within {max_iter} "
                                f"iterations (t = {t:.4f} ms)")
            n_total_iter += n_iter
            n_total_ellip_iter += self.ellip_iter
            total_ionic_time += ionic_time
            total_electric_time += electric_time
            total_ellip_time += self.ellip_time

            if (n - 1) % ts_per_frame == 0:          # phi_e of the frame taken at step n - 1
                phie_frames.append(self.phi_e.to(self.dtype, copy=True))
            if n % ts_per_frame == 0:
                Vm_frames.append(self._on_mesh(u, nan).to(self.dtype, copy=True))
                if verbose and snapshot_interval != self.T:
                    print(f"t: {round(t, 1)}/{self.T} |",
                          f"Time elapsed: {round(time.time() - solving_time, 1)} |",
                          f"CG iter: {n_total_iter} |",
                          f"elliptic CG iter: {n_total_ellip_iter}", flush=True)
                n_total_iter = n_total_ellip_iter = 0
        if len(phie_frames) < len(Vm_frames):         # the last frame is the final state
            phi_e, _ = self._solve_elliptic(u.to(torch.float64), t + 0.5 * self.dt)
            phie_frames.append(phi_e.to(self.dtype, copy=True))

        if verbose:
            print(f"nodes: {self.n_nodes} | "
                  f"total_time: {time.time() - solving_time:.2f}s | "
                  f"ionic_time: {total_ionic_time:.2f}s | "
                  f"electric_time: {total_electric_time:.2f}s "
                  f"(elliptic: {total_ellip_time:.2f}s)", flush=True)

        self.Phi_e = torch.stack(phie_frames, dim=0)
        return torch.stack(Vm_frames, dim=0)
