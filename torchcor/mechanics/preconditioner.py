"""Preconditioners for the Krylov solvers of :mod:`torchcor.mechanics.linear`.

==================================  ===========================================
:class:`JacobiPreconditioner`       The diagonal
:class:`BlockJacobiPreconditioner`  The 3x3 nodal blocks; the default
:class:`SmoothedAggregationAMG`     Algebraic multigrid, for large meshes
==================================  ===========================================
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import torch


__all__ = [
    "Preconditioner", "JacobiPreconditioner", "BlockJacobiPreconditioner",
    "SmoothedAggregationAMG",
]


class Preconditioner(ABC):
    """Preconditioner action ``z = M^{-1} r``.

    ``update`` rebuilds it from the assembled values once per Newton step;
    ``apply`` (optional ``out`` buffer) runs once per Krylov iteration, on the
    matrix's device.  BiCGStab and GMRES apply it on the right; CG needs it SPD.
    """

    @abstractmethod
    def update(self, assembler, values: torch.Tensor) -> "Preconditioner":
        ...

    @abstractmethod
    def apply(self, r: torch.Tensor,
              out: Optional[torch.Tensor] = None) -> torch.Tensor:
        ...


class JacobiPreconditioner(Preconditioner):
    """Diagonal (point-Jacobi) scaling."""

    def __init__(self) -> None:
        self.inv_diag: Optional[torch.Tensor] = None

    def update(self, assembler, values: torch.Tensor) -> "JacobiPreconditioner":
        d = assembler.diagonal(values)
        self.inv_diag = torch.where(d.abs() > 0, d, torch.ones_like(d)).reciprocal()
        return self

    def apply(self, r: torch.Tensor,
              out: Optional[torch.Tensor] = None) -> torch.Tensor:
        return torch.mul(self.inv_diag, r, out=out)


class BlockJacobiPreconditioner(Preconditioner):
    """Exact inverse of the 3x3 nodal blocks (regularised; identity where singular)."""

    def __init__(self, regularisation: float = 1e-12) -> None:
        self.regularisation = float(regularisation)
        if not np.isfinite(self.regularisation) or self.regularisation < 0:
            raise ValueError("regularisation must be finite and non-negative")
        self.inv_blocks: Optional[torch.Tensor] = None

    def update(self, assembler, values: torch.Tensor) -> "BlockJacobiPreconditioner":
        B = assembler.nodal_blocks(values)
        eye = torch.eye(3, dtype=B.dtype, device=B.device)
        scale = B.diagonal(dim1=-2, dim2=-1).abs().amax(dim=-1).clamp_min(1.0)
        self.inv_blocks = _inverse_blocks(B + self.regularisation * scale[:, None, None] * eye)
        return self

    def apply(self, r: torch.Tensor,
              out: Optional[torch.Tensor] = None) -> torch.Tensor:
        rv = r.view(-1, 3, 1)
        if out is None:
            return torch.bmm(self.inv_blocks, rv).view(-1)
        torch.bmm(self.inv_blocks, rv, out=out.view(-1, 3, 1))
        return out


class SmoothedAggregationAMG(Preconditioner):
    r"""Smoothed-aggregation algebraic multigrid, one V-cycle per application.

    Vanek, Mandel and Brezina (1996); unlike block Jacobi, its iteration count
    barely grows with the mesh.

    Aggregates from a distance-two maximal independent set (Bell, Dalton and
    Olson 2012); rigid-body modes per aggregate as tentative prolongator, built
    once per pattern; one damped-Jacobi prolongator smoothing; Galerkin coarse
    matrices ``P^T A P``; symmetric block-Jacobi Chebyshev smoothing (valid in
    CG); LU on the coarsest level.

    Parameters
    ----------
    coordinates:
        ``(n_nodes, 3)`` node positions (approximate is fine) for the six
        rigid-body modes; without them only the three translations are used.
    coarse_size:
        Coarsening stops below this many unknowns.
    degree:
        Degree of the Chebyshev smoother.
    refresh_interval:
        Reuse the numerical hierarchy for this many ``update`` calls; pattern,
        dtype or device changes always rebuild.
    """

    def __init__(self, coordinates: Optional[torch.Tensor] = None,
                 coarse_size: int = 2000, max_levels: int = 10,
                 degree: int = 2, refresh_interval: int = 1) -> None:
        self.coordinates = coordinates
        self.coarse_size = int(coarse_size)
        self.max_levels = int(max_levels)
        self.degree = int(degree)
        if (not isinstance(refresh_interval, (int, np.integer))
                or refresh_interval < 1):
            raise ValueError("refresh_interval must be a positive integer")
        self.refresh_interval = int(refresh_interval)
        self._updates_since_refresh = self.refresh_interval
        self.refresh_count = 0
        self.reuse_count = 0
        self._pattern = None             # (pattern, [(P_tent, block size)] per level)
        self._assembler = None           # retain identity against pointer reuse
        self.levels = []

    def force_refresh(self) -> None:
        """Rebuild the numerical hierarchy at the next :meth:`update` call."""
        self._updates_since_refresh = self.refresh_interval

    def update(self, assembler, values: torch.Tensor) -> "SmoothedAggregationAMG":
        A = assembler.to_csr(values)
        coordinates = self.coordinates
        geometry = (None if coordinates is None else
                    (coordinates.data_ptr(), coordinates.shape, coordinates.dtype,
                     coordinates.device, coordinates._version))
        # CSR index views lack the assembler tensors' version counters; read those
        # to detect in-place pattern changes, and keep the assembler alive.
        index_versions = tuple(value._version if isinstance(value, torch.Tensor) else None
                               for value in (getattr(assembler, "crow_indices", None),
                                             getattr(assembler, "cols", None)))
        pattern = (id(assembler), A.crow_indices().data_ptr(), A.col_indices().data_ptr(),
                   index_versions,
                   A.shape, A.values().numel(), A.dtype, A.device, geometry)
        if self._pattern is None or self._pattern[0] != pattern:
            self._pattern = (pattern, self._tentatives(A))
            self._assembler = assembler
            self.force_refresh()
        if self._updates_since_refresh < self.refresh_interval:
            self._updates_since_refresh += 1
            self.reuse_count += 1
            return self
        # A reused hierarchy owns its values: the caller may reassemble into the
        # same buffer, and a mismatched fine matrix could break CG.
        if self.refresh_interval > 1:
            A = assembler.to_csr(values.clone())
        self.levels = []
        for P_tent, block in self._pattern[1]:
            level = self._level(A, block)
            P = self._smoothed(A, level, P_tent)
            R = P.t().to_sparse_csr()
            level.update(P=P, R=R)
            self.levels.append(level)
            A = _matmul(R, _matmul(A, P))
        coarse = A.to_dense()
        silent = coarse.diagonal() == 0           # coarse unknowns no aggregate spans
        coarse[silent, silent] = 1.0
        self.coarse = torch.linalg.lu_factor(coarse)
        self._updates_since_refresh = 1
        self.refresh_count += 1
        return self

    def _tentatives(self, A: torch.Tensor):
        """Tentative prolongators of every level, from the pattern and coordinates."""
        n, device, dtype = A.shape[0], A.device, A.dtype
        if self.coordinates is not None:
            x = torch.as_tensor(self.coordinates, dtype=dtype, device=device)
            x = x - x.mean(dim=0)
            zero, one = torch.zeros_like(x[:, 0]), torch.ones_like(x[:, 0])
            modes = [torch.stack([one, zero, zero], 1), torch.stack([zero, one, zero], 1),
                     torch.stack([zero, zero, one], 1),
                     torch.stack([zero, -x[:, 2], x[:, 1]], 1),   # rotations about
                     torch.stack([x[:, 2], zero, -x[:, 0]], 1),   # the centroid
                     torch.stack([-x[:, 1], x[:, 0], zero], 1)]
            B = torch.stack([m.reshape(-1) for m in modes], 1)
        else:
            B = torch.eye(3, dtype=dtype, device=device).repeat(n // 3, 1)
        block, tentatives = 3, []
        while A.shape[0] > self.coarse_size and len(tentatives) < self.max_levels - 1:
            aggregate, n_aggregates = _aggregate(A, block)
            if n_aggregates * B.shape[1] >= A.shape[0]:   # coarsening has stalled
                break
            P_tent, B = _tentative(aggregate, n_aggregates, B, block)
            tentatives.append((P_tent, block))
            # Aggregate the next level on the sparser unsmoothed Galerkin pattern.
            A = _matmul(P_tent.t().to_sparse_csr(), _matmul(A, P_tent))
            block = B.shape[1]
        return tentatives

    def _level(self, A: torch.Tensor, block: int) -> dict:
        """Block-Jacobi inverse and Chebyshev interval of one level."""
        rows = _rows(A)
        cols = A.col_indices()
        mine = rows // block == cols // block
        blocks = torch.zeros(A.shape[0] // block, block, block, dtype=A.dtype, device=A.device)
        blocks[rows[mine] // block, rows[mine] % block, cols[mine] % block] = A.values()[mine]
        D_inv = _smoother_blocks(blocks)
        # Chebyshev interval of D^-1 A: [lmax/30, 1.1 lmax], a common choice.  An
        # underestimated lmax amplifies modes above it: the cycle turns indefinite.
        lmax = _largest_eigenvalue(A, D_inv)
        return dict(A=A, D_inv=D_inv, block=block, interval=(lmax / 30.0, 1.1 * lmax))

    @staticmethod
    def _smoothed(A: torch.Tensor, level: dict, P_tent: torch.Tensor) -> torch.Tensor:
        """``P = (I - omega D^-1 A) P_tent``, with ``omega = 4/3 / lmax(D^-1 A)``."""
        omega = 4.0 / 3.0 / (level["interval"][1] / 1.1)
        correction = _block_left(level["D_inv"], _matmul(A, P_tent), level["block"])
        P = (P_tent.to_sparse_coo() - omega * correction.to_sparse_coo()).coalesce()
        return P.to_sparse_csr()

    def apply(self, r: torch.Tensor,
              out: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self._cycle(0, r)
        if out is None:
            return x
        out.copy_(x)
        return out

    def _cycle(self, depth: int, b: torch.Tensor) -> torch.Tensor:
        if depth == len(self.levels):
            return torch.linalg.lu_solve(*self.coarse, b[:, None])[:, 0]
        level = self.levels[depth]
        x = self._chebyshev(level, b, None)
        x = x + level["P"] @ self._cycle(depth + 1, level["R"] @ (b - level["A"] @ x))
        return self._chebyshev(level, b, x)

    def _chebyshev(self, level: dict, b: torch.Tensor,
                   x: Optional[torch.Tensor]) -> torch.Tensor:
        """``degree`` Chebyshev steps; ``None`` starts from zero without multiplying it."""
        A, D_inv = level["A"], level["D_inv"]
        lo, hi = level["interval"]
        theta, delta = (hi + lo) / 2.0, (hi - lo) / 2.0
        sigma = theta / delta
        rho = 1.0 / sigma
        if x is None:
            x = torch.zeros_like(b)
            r = b
        else:
            r = b - A @ x
        d = _block_apply(D_inv, r) / theta
        for step in range(self.degree):
            x = x + d
            # Only x is returned: skip the last residual and direction updates.
            if step + 1 == self.degree:
                break
            r = r - A @ d
            rho_next = 1.0 / (2.0 * sigma - rho)
            d = rho_next * rho * d + (2.0 * rho_next / delta) * _block_apply(D_inv, r)
            rho = rho_next
        return x


def _aggregate(A: torch.Tensor, block: int):
    """Aggregates of the node graph of ``A``: ``(aggregate per node, count)``. Roots
    are a random-priority distance-two MIS; each node joins a root within two steps."""
    device = A.device
    n = A.shape[0] // block
    nodes_i, nodes_j = _rows(A) // block, A.col_indices().long() // block
    edge = nodes_i != nodes_j
    key = torch.unique(torch.cat([nodes_i[edge] * n + nodes_j[edge],
                                  nodes_j[edge] * n + nodes_i[edge]]))
    i, j = key // n, key % n

    def neighbour_max(value):            # max over a node and its neighbours
        out = value.clone()
        return out.scatter_reduce_(0, i, value[j], reduce="amax")

    priority = torch.randperm(n, device=device)
    UNDECIDED, ROOT, OUT = 0, 1, 2
    state = torch.full((n,), UNDECIDED, dtype=torch.long, device=device)
    while bool((state == UNDECIDED).any()):
        # Undecided nodes compete by priority; a root beats everything.
        value = torch.where(state == UNDECIDED, priority,
                            torch.where(state == ROOT, n, -1))
        best = neighbour_max(neighbour_max(value))
        undecided = state == UNDECIDED
        state = torch.where(undecided & (best >= n), OUT, state)
        state = torch.where(undecided & (best < n) & (best == priority), ROOT, state)

    roots = state == ROOT
    root_of = torch.full((n,), -1, dtype=torch.long, device=device)
    root_of[priority[roots]] = torch.nonzero(roots).view(-1)
    # Join the highest-priority root one step away, then two steps away.
    owner = torch.where(roots, priority, -1)
    for _ in range(2):
        reach = neighbour_max(owner)
        owner = torch.where(owner >= 0, owner, reach)
    aggregate_root = torch.full((n,), -1, dtype=torch.long, device=device)
    aggregate_root[owner >= 0] = root_of[owner[owner >= 0]]
    lonely = aggregate_root < 0          # nodes with no root in reach: their own
    aggregate_root[lonely] = torch.nonzero(lonely).view(-1)
    _, aggregate = torch.unique(aggregate_root, return_inverse=True)
    return aggregate, int(aggregate.max()) + 1


def _tentative(aggregate: torch.Tensor, n_aggregates: int, B: torch.Tensor,
               block: int):
    """Tentative prolongator of ``B`` restricted to each aggregate, orthonormalised.

    Returns ``(P_tent, B_coarse)``: ``P_tent`` is ``(n, n_aggregates k)``, block
    diagonal by aggregate, with ``B = P_tent B_coarse``.  Modes an aggregate
    cannot represent (e.g. rotations of one node) are dropped, not left singular.
    """
    device, dtype = B.device, B.dtype
    n_nodes, k = B.shape[0] // block, B.shape[1]
    order = torch.argsort(aggregate, stable=True)
    counts = torch.bincount(aggregate, minlength=n_aggregates)
    start = torch.cumsum(counts, 0) - counts
    position = torch.arange(n_nodes, device=device) - start[aggregate[order]]
    rows_per = max(int(counts.max()) * block, k)
    batch = torch.zeros(n_aggregates, rows_per, k, dtype=dtype, device=device)
    component = torch.arange(block, device=device)
    agg = aggregate[order][:, None].expand(-1, block)
    slot = position[:, None] * block + component
    dof = order[:, None] * block + component
    batch[agg, slot] = B[dof]
    Q, R = torch.linalg.qr(batch)
    weak = R.diagonal(dim1=-2, dim2=-1).abs() <= \
        1e-10 * R.diagonal(dim1=-2, dim2=-1).abs().amax(dim=-1, keepdim=True)
    Q = Q.masked_fill(weak[:, None, :], 0.0)
    R = R.masked_fill(weak[:, :, None], 0.0)
    values = Q[agg, slot]                                   # (n_nodes, block, k)
    rows = dof[:, :, None].expand(-1, -1, k)
    cols = (agg * k)[:, :, None] + torch.arange(k, device=device)
    P = torch.sparse_coo_tensor(torch.stack([rows.reshape(-1), cols.reshape(-1)]),
                                values.reshape(-1), (n_nodes * block, n_aggregates * k),
                                check_invariants=False)
    return P.coalesce().to_sparse_csr(), R.reshape(n_aggregates * k, k)


def _matmul(A: torch.Tensor, B: torch.Tensor, budget: int = 40_000_000) -> torch.Tensor:
    """``A @ B`` for CSR matrices, in row blocks of at most ``budget`` terms
    ``A_ij B_jk`` to bound cuSPARSE's workspace."""
    crow, col, val = A.crow_indices(), A.col_indices(), A.values()
    terms = torch.cumsum((B.crow_indices()[1:] - B.crow_indices()[:-1])[col], 0)
    work = torch.cat([terms.new_zeros(1), terms])[crow]          # terms before each row
    del terms
    total = int(work[-1])
    cuts = torch.searchsorted(work, torch.arange(budget, max(total, budget), budget,
                                                 device=work.device)).tolist()
    bounds = sorted(set([0, *cuts, A.shape[0]]))
    crows, cols, vals, offset = [], [], [], 0
    for r0, r1 in zip(bounds[:-1], bounds[1:]):
        e0, e1 = int(crow[r0]), int(crow[r1])
        block = torch.sparse_csr_tensor(crow[r0:r1 + 1] - e0, col[e0:e1], val[e0:e1],
                                        size=(r1 - r0, A.shape[1]), check_invariants=False)
        C = block @ B
        crows.append(C.crow_indices()[:-1] + offset)
        cols.append(C.col_indices()); vals.append(C.values())
        offset += C.values().numel()
    crows.append(torch.tensor([offset], device=A.device, dtype=crows[0].dtype))
    return torch.sparse_csr_tensor(torch.cat(crows), torch.cat(cols), torch.cat(vals),
                                   size=(A.shape[0], B.shape[1]), check_invariants=False)


def _block_left(D_inv: torch.Tensor, M: torch.Tensor, block: int) -> torch.Tensor:
    """``D^-1 M`` for a block-diagonal ``D^-1`` and a CSR matrix ``M``."""
    n = M.shape[0]
    rows = torch.arange(n, device=M.device).repeat_interleave(block)
    cols = (torch.arange(n, device=M.device).view(-1, block)
            .repeat_interleave(block, dim=0).reshape(-1))
    D = torch.sparse_coo_tensor(torch.stack([rows, cols]), D_inv.reshape(-1),
                                (n, n), check_invariants=False).coalesce().to_sparse_csr()
    return _matmul(D, M)


def _block_apply(D_inv: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply a block-diagonal matrix ``(n_blocks, b, b)`` to a vector."""
    b = D_inv.shape[-1]
    return torch.bmm(D_inv, v.view(-1, b, 1)).view(-1)


def _inverse_blocks(blocks: torch.Tensor) -> torch.Tensor:
    """Inverse of every ``(b, b)`` block, identity where singular; no host sync."""
    eye = torch.eye(blocks.shape[-1], dtype=blocks.dtype, device=blocks.device)
    inverse, info = torch.linalg.inv_ex(blocks)
    ok = (info == 0) & torch.isfinite(inverse).flatten(1).all(dim=1)
    return torch.where(ok[:, None, None], inverse, eye).contiguous()


def _smoother_blocks(blocks: torch.Tensor, tol: float = 1e-6) -> torch.Tensor:
    """Block-Jacobi inverse for the Chebyshev smoother; point Jacobi where a block is not SPD.

    Chebyshev in ``D^-1 A`` needs ``D`` SPD, but a block can be singular in a
    sound matrix when an aggregate mode is a mesh mechanism (a tetrahedron
    hinged on one edge); the cycle is then indefinite and CG fails.  Blocks
    failing Cholesky, or with ``|B|_F |B^-1|_F > 1/tol``, use their positive
    diagonal entries instead (point Jacobi; zero where a diagonal entry is not
    positive).
    """
    _, not_spd = torch.linalg.cholesky_ex(0.5 * (blocks + blocks.mT))
    inverse, info = torch.linalg.inv_ex(blocks)
    condition = (torch.linalg.matrix_norm(blocks) * torch.linalg.matrix_norm(inverse))
    ok = (not_spd == 0) & (info == 0) & torch.isfinite(condition) & (condition * tol < 1.0)
    diagonal = blocks.diagonal(dim1=-2, dim2=-1)
    point = torch.diag_embed(torch.where(diagonal > 0, diagonal.reciprocal(),
                                         torch.zeros_like(diagonal)))
    return torch.where(ok[:, None, None], inverse, point).contiguous()


def _rows(A: torch.Tensor) -> torch.Tensor:
    """Row index of every stored entry of a CSR matrix."""
    crow = A.crow_indices()
    return torch.repeat_interleave(torch.arange(A.shape[0], device=A.device),
                                   crow[1:] - crow[:-1])


def _largest_eigenvalue(A: torch.Tensor, D_inv: torch.Tensor, steps: int = 20) -> float:
    """Largest eigenvalue of ``D^-1 A``, from the Lanczos matrix of a short
    block-Jacobi PCG run from a random start."""
    r = torch.rand(A.shape[0], dtype=A.dtype, device=A.device)
    z = _block_apply(D_inv, r)
    p, rz = z.clone(), torch.dot(r, z)
    alphas, betas = [], []
    for _ in range(steps):
        Ap = A @ p
        pAp = torch.dot(p, Ap)
        alpha, rz_old = rz / pAp, rz
        r = r - alpha * Ap
        z = _block_apply(D_inv, r)
        rz = torch.dot(r, z)
        a, b = float(alpha), float(rz / rz_old)
        if not (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0):
            break                                   # converged or lost definiteness
        alphas.append(a)
        betas.append(b)
        p = z + b * p
    if not alphas:                                  # one Rayleigh-like quotient instead
        v = torch.rand(A.shape[0], dtype=A.dtype, device=A.device)
        return float(torch.linalg.vector_norm(_block_apply(D_inv, A @ v))
                     / torch.linalg.vector_norm(v))
    k = len(alphas)
    T = np.zeros((k, k))
    for i in range(k):
        T[i, i] = 1.0 / alphas[i] + (betas[i - 1] / alphas[i - 1] if i else 0.0)
        if i + 1 < k:
            T[i, i + 1] = T[i + 1, i] = np.sqrt(betas[i]) / alphas[i]
    return float(np.linalg.eigvalsh(T).max())
