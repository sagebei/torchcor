"""Reference elements for :mod:`torchcor.mechanics`: shape functions and quadrature.

* Tensor-product Lagrange of order ``p`` on :math:`[-1, 1]^d`
  (:class:`LagrangeHex`, :class:`LagrangeQuad`), lexicographic node order::

      hex  (l, m, n) -> (l * (p + 1) + m) * (p + 1) + n
      quad (a, b)    -> a * (p + 1) + b

* Simplex Lagrange of order 1 or 2 (:class:`LagrangeTet`, :class:`LagrangeTri`):
  vertices, then edge midpoints in :attr:`EDGES` order (lexicographic in each
  edge's vertices; not Gmsh's order, see :mod:`torchcor.mechanics.mesh`).

Every class exposes ``points``/``weights`` (its rule), ``N``/``dN`` (the basis
there) and static ``basis(order, xi)``/``n_nodes(order)``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


__all__ = ["gauss_legendre_1d", "lagrange_basis_1d", "LagrangeHex",
           "LagrangeQuad", "LagrangeTet", "LagrangeTri"]


def gauss_legendre_1d(n: int, dtype: torch.dtype, device: torch.device
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
    """``n``-point Gauss-Legendre rule on ``[-1, 1]``."""
    x, w = np.polynomial.legendre.leggauss(int(n))
    return (torch.as_tensor(x, dtype=dtype, device=device),
            torch.as_tensor(w, dtype=dtype, device=device))


def lagrange_basis_1d(order: int, xi: torch.Tensor
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lagrange basis of degree ``p`` on equispaced nodes of ``[-1, 1]``.

    Returns ``(N, dN)`` at points ``xi`` ``(...,)``, each ``(..., p + 1)``.
    """
    p = int(order)
    dtype, device = xi.dtype, xi.device
    nodes = torch.linspace(-1.0, 1.0, p + 1, dtype=dtype, device=device)

    # denom[l] = prod_{m != l} (x_l - x_m)
    sep = nodes[:, None] - nodes[None, :]
    sep = sep + torch.eye(p + 1, dtype=dtype, device=device)
    denom = sep.prod(dim=1)

    diff = xi[..., None] - nodes                              # (..., m)
    eye = torch.eye(p + 1, dtype=torch.bool, device=device)

    # N_l = prod_{m != l} (xi - x_m) / denom_l
    M = diff[..., None, :].expand(*diff.shape[:-1], p + 1, p + 1)
    M = torch.where(eye, torch.ones_like(M), M)
    N = M.prod(dim=-1) / denom

    # dN_l = sum_{k != l} prod_{m != l, k} (xi - x_m) / denom_l
    idx = torch.arange(p + 1, device=device)
    skip = (idx[:, None, None] == idx[None, None, :]) | \
           (idx[None, :, None] == idx[None, None, :])          # [l, k, m]
    A = diff[..., None, None, :].expand(*diff.shape[:-1], p + 1, p + 1, p + 1)
    A = torch.where(skip, torch.ones_like(A), A)
    T = A.prod(dim=-1)                                         # [..., l, k]
    T = torch.where(eye, torch.zeros_like(T), T)               # drop k == l
    dN = T.sum(dim=-1) / denom

    return N, dN


def _supplied(rule, dim: int, dtype: torch.dtype, device: torch.device
              ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Validate a caller-supplied ``(points, weights)`` rule."""
    points, weights = (torch.as_tensor(a, dtype=dtype, device=device) for a in rule)
    if points.ndim != 2 or points.shape[1] != dim or weights.shape != points.shape[:1]:
        raise ValueError(f"a rule for this element needs (n, {dim}) points and "
                         f"(n,) weights, got {tuple(points.shape)} and "
                         f"{tuple(weights.shape)}")
    return points.contiguous(), weights.contiguous()


class _Element:
    """Sizes shared by every reference element."""

    @property
    def n_qp(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_en(self) -> int:
        return int(self.N.shape[1])

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"{type(self).__name__}(order={self.order}, "
                f"n_en={self.n_en}, n_qp={self.n_qp})")


class _TensorProduct(_Element):
    """Lagrange basis on the reference cube, with a Gauss-Legendre rule."""

    DIM = 0

    def __init__(self, order: int, n_gauss: Optional[int] = None,
                 dtype: torch.dtype = torch.float64,
                 device: Optional[torch.device] = None,
                 rule: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> None:
        self.order = int(order)
        self.n_gauss = int(n_gauss) if n_gauss is not None else self.order + 1
        device = torch.device(device) if device is not None else torch.device("cpu")

        if rule is not None:
            self.points, self.weights = _supplied(rule, self.DIM, dtype, device)
        else:
            g, w = gauss_legendre_1d(self.n_gauss, dtype, device)
            axes = torch.meshgrid(*([g] * self.DIM), indexing="ij")
            wts = torch.meshgrid(*([w] * self.DIM), indexing="ij")
            self.points = torch.stack([a.reshape(-1) for a in axes], dim=1)
            self.weights = torch.stack(wts).prod(dim=0).reshape(-1)
        self.N, self.dN = self.basis(self.order, self.points)

    @classmethod
    def n_nodes(cls, order: int) -> int:
        return (int(order) + 1) ** cls.DIM

    @classmethod
    def volume_quadrature(cls, order: int) -> int:
        """Gauss points per axis for volume terms on a curved order-``p`` cell.

        Covers the pressure mass matrix, so Q2 takes four points, not three.
        """
        return max(int(order) + 1, (5*int(order) - 1)//2)

    @classmethod
    def surface_quadrature(cls, order: int) -> int:
        """Gauss points per axis for a follower-pressure term (degree ``3p - 1``)."""
        return max(int(order) + 1, (3*int(order) + 1)//2)

    @classmethod
    def mass_quadrature(cls, order: int) -> int:
        """Gauss points per axis for the consistent mass matrix.

        Degree ``5p - 1`` per axis on a curved Qp cell, beyond the volume rule;
        the mass matrix is built once, so it gets its own rule.
        """
        return max(cls.volume_quadrature(order), -(-5*int(order)//2))

    @staticmethod
    def basis(order: int, xi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Basis and reference gradients at ``xi`` of shape ``(n, dim)``."""
        L = [lagrange_basis_1d(order, xi[:, d]) for d in range(xi.shape[-1])]

        def outer(derivative: int) -> torch.Tensor:
            out = L[0][derivative == 0]
            for d in range(1, len(L)):
                out = (out[:, :, None] * L[d][derivative == d][:, None, :]
                       ).reshape(xi.shape[0], -1)
            return out

        N = outer(-1)                                    # no derivative
        dN = torch.stack([outer(d) for d in range(len(L))], dim=-1)
        return N, dN


class LagrangeHex(_TensorProduct):
    """Tensor-product Lagrange hexahedron, nodes ``(l * (p + 1) + m) * (p + 1) + n``.

    Attributes: ``points`` ``(n_qp, 3)``, ``weights`` ``(n_qp,)``, ``N``
    ``(n_qp, n_en)`` and reference gradients ``dN`` ``(n_qp, n_en, 3)``.
    """

    DIM = 3


class LagrangeQuad(_TensorProduct):
    """Tensor-product Lagrange quadrilateral for surface terms.

    Node ``(a, b) -> a * (p + 1) + b``, with ``a`` along ``xi_1``.
    """

    DIM = 2


def _collapsed_rule(n: int, dim: int, dtype: torch.dtype, device: torch.device
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gauss rule on the reference simplex by the Duffy (collapsed-cube) map, any order."""
    x, w = gauss_legendre_1d(n, dtype, device)
    x, w = 0.5*(x + 1.0), 0.5*w                                # onto [0, 1]
    if dim == 2:
        u, v = torch.meshgrid(x, x, indexing="ij")
        wu, wv = torch.meshgrid(w, w, indexing="ij")
        points = torch.stack([u, v*(1.0 - u)], dim=-1).reshape(-1, 2)
        return points, (wu*wv*(1.0 - u)).reshape(-1)
    u, v, t = torch.meshgrid(x, x, x, indexing="ij")
    wu, wv, wt = torch.meshgrid(w, w, w, indexing="ij")
    points = torch.stack([u, v*(1.0 - u), t*(1.0 - u)*(1.0 - v)], dim=-1).reshape(-1, 3)
    return points, (wu*wv*wt*(1.0 - u)**2*(1.0 - v)).reshape(-1)


class _Simplex(_Element):
    """Lagrange basis of degree one or two on a reference simplex.

    Nodes are the vertices, then the edge midpoints in :attr:`EDGES` order.
    The basis uses barycentric coordinates ``lambda = (1 - sum(xi), xi)``.
    """

    EDGES: Tuple[Tuple[int, int], ...] = ()
    DIM = 0

    def __init__(self, order: int, n_gauss: Optional[int] = None,
                 dtype: torch.dtype = torch.float64,
                 device: Optional[torch.device] = None,
                 rule: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> None:
        self.order = int(order)
        if self.order not in (1, 2):
            raise ValueError(f"simplex order must be 1 or 2, got {order}")
        device = torch.device(device) if device is not None else torch.device("cpu")
        self.n_gauss = int(n_gauss) if n_gauss is not None else self.order + 1
        self.points, self.weights = (
            _supplied(rule, self.DIM, dtype, device) if rule is not None
            else _collapsed_rule(self.n_gauss, self.DIM, dtype, device))
        self.N, self.dN = self.basis(self.order, self.points)

    @classmethod
    def n_nodes(cls, order: int) -> int:
        return cls.DIM + 1 + (len(cls.EDGES) if int(order) == 2 else 0)

    @classmethod
    def volume_quadrature(cls, order: int) -> int:
        """Gauss points per axis for the volume terms of an order-``p`` cell.

        The collapsed rule is exact to degree ``2n - 3`` (not ``2n - 1``); this
        targets ``2p + 1``, an affine-cell mass matrix times a linear weight.
        Curved simplices need more, via ``quadrature_order``.
        """
        return (2*int(order) + 5)//2

    @classmethod
    def surface_quadrature(cls, order: int) -> int:
        """Gauss points per axis for a surface term: ``2n - 3 >= 3p - 1``."""
        return max(int(order) + 1, (3*int(order) + 3)//2)

    @classmethod
    def mass_quadrature(cls, order: int) -> int:
        """Gauss points per axis for the consistent mass matrix (degree ``5p - 3``)."""
        return max(cls.volume_quadrature(order), -(-5*int(order)//2))

    @classmethod
    def basis(cls, order: int, xi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Basis and reference gradients at ``xi`` of shape ``(n, DIM)``."""
        dim = cls.DIM
        lam = torch.cat([1.0 - xi.sum(dim=-1, keepdim=True), xi], dim=-1)
        grad = torch.zeros(dim + 1, dim, dtype=xi.dtype, device=xi.device)
        grad[0] = -1.0
        grad[1:] = torch.eye(dim, dtype=xi.dtype, device=xi.device)

        if int(order) == 1:
            return lam, grad.expand(xi.shape[0], -1, -1).clone()

        n_nodes = cls.n_nodes(2)
        N = torch.empty(xi.shape[0], n_nodes, dtype=xi.dtype, device=xi.device)
        dNdlam = torch.zeros(xi.shape[0], n_nodes, dim + 1,
                             dtype=xi.dtype, device=xi.device)
        for i in range(dim + 1):
            N[:, i] = lam[:, i]*(2.0*lam[:, i] - 1.0)
            dNdlam[:, i, i] = 4.0*lam[:, i] - 1.0
        for k, (a, b) in enumerate(cls.EDGES):
            j = dim + 1 + k
            N[:, j] = 4.0*lam[:, a]*lam[:, b]
            dNdlam[:, j, a] = 4.0*lam[:, b]
            dNdlam[:, j, b] = 4.0*lam[:, a]
        return N, dNdlam @ grad


class LagrangeTet(_Simplex):
    """Four- or ten-node tetrahedron."""

    EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    DIM = 3


class LagrangeTri(_Simplex):
    """Three- or six-node triangle, used for surface terms."""

    EDGES = ((0, 1), (0, 2), (1, 2))
    DIM = 2
