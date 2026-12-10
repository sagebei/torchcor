"""Boundary conditions for :mod:`torchcor.mechanics`.

:class:`DirichletBC`, :class:`FollowerPressure`, :class:`RobinBC`, the optional
:func:`normal_spring_pressure`, and :class:`DirichletConstraints`, which merges
Dirichlet conditions into one constrained DOF set.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import operator
from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch

from torchcor.mechanics.mesh import FaceSet


__all__ = ["DirichletBC", "FollowerPressure", "RobinBC",
           "DirichletConstraints", "normal_spring_pressure"]


def _index_vector(values, name: str, device: torch.device) -> torch.Tensor:
    """Accept one-dimensional integer indices; never truncate floating values."""
    if isinstance(values, (list, tuple)):
        if not values:
            return torch.empty(0, dtype=torch.long, device=device)
        if any(isinstance(v, bool) or (isinstance(v, torch.Tensor)
                                      and v.dtype == torch.bool) for v in values):
            raise ValueError(f"{name} must contain integer indices, not booleans")
    try:
        indices = torch.as_tensor(values, device=device)
    except (TypeError, ValueError, RuntimeError, OverflowError) as error:
        raise ValueError(f"{name} must contain integer indices within int64 range") from error
    if indices.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional sequence of indices")
    if indices.dtype not in (torch.uint8, torch.uint16, torch.uint32,
                              torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError(f"{name} must have integer dtype (uint64 is unsupported)")
    indices = indices.to(dtype=torch.long)
    if bool((indices < 0).any()):
        raise ValueError(f"{name} must contain nonnegative indices")
    return indices


@dataclass
class DirichletBC:
    """Prescribed displacement on ``nodes``, ``(n,)`` integer indices.

    ``components`` are 0, 1 or 2; ``values`` are finite, broadcastable to
    ``(n, len(components))``, and scaled by the continuation load factor.
    """

    nodes: torch.Tensor
    components: Sequence[int] = (0, 1, 2)
    values: float | torch.Tensor = 0.0
    name: str = ""

    @classmethod
    def on_surface(cls, mesh, surface: str, components: Sequence[int] = (0, 1, 2),
                   value=0.0) -> "DirichletBC":
        """Constrain a named surface of ``mesh``, e.g. ``"x-"`` or ``"base"``."""
        if surface in mesh.node_sets:
            nodes = mesh.node_set(surface)
        elif surface in mesh.face_sets:
            nodes = mesh.face_set(surface).nodes()
        else:
            raise KeyError(f"unknown surface {surface!r}; this mesh has "
                           f"{sorted(mesh.node_sets)}")
        return cls(nodes, components, value, name=surface)

    def dofs_and_values(self, dtype: torch.dtype, device: torch.device,
                        *, n_nodes: int | None = None
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
        nodes = _index_vector(self.nodes, "Dirichlet nodes", device)
        comps = _index_vector(self.components, "Dirichlet components", device)
        if bool((comps > 2).any()):
            raise ValueError("Dirichlet components must be 0, 1 or 2")
        # Bound nodes before multiplying by three so a DOF cannot overflow.
        max_node = (torch.iinfo(torch.long).max - 2) // 3
        if bool((nodes > max_node).any()):
            raise ValueError("Dirichlet node index is too large to form displacement DOFs")
        if n_nodes is not None and bool((nodes >= n_nodes).any()):
            raise ValueError(f"Dirichlet node index out of range for a mesh with {n_nodes} nodes")
        dofs = (3 * nodes[:, None] + comps[None, :]).reshape(-1)

        vals = torch.as_tensor(self.values, dtype=dtype, device=device)
        if not bool(torch.isfinite(vals).all()):
            raise ValueError("prescribed displacements must be finite")
        shape = (nodes.numel(), comps.numel())
        try:
            vals = vals.expand(shape).reshape(-1)
        except RuntimeError as error:
            raise ValueError(f"prescribed displacements with shape {tuple(vals.shape)} "
                             f"must broadcast to {shape} (nodes, components)") from error
        return dofs, vals.contiguous()


_LEVI_CIVITA: dict = {}


def _levi_civita(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (dtype, str(device))
    if key not in _LEVI_CIVITA:
        e = torch.zeros(3, 3, 3, dtype=dtype, device=device)
        e[0, 1, 2] = e[1, 2, 0] = e[2, 0, 1] = 1.0
        e[0, 2, 1] = e[2, 1, 0] = e[1, 0, 2] = -1.0
        _LEVI_CIVITA[key] = e
    return _LEVI_CIVITA[key]


@dataclass
class FollowerPressure:
    """Follower pressure on the *deformed* configuration of a surface.

    Traction ``t = -p n`` (deformed outward normal and area); positive pushes
    inwards.  ``pressure`` is a constant or per-face tensor (scaled by the load
    factor; a tensor may be updated in place), or a callable of time.
    """

    face_set: FaceSet
    pressure: Union[float, torch.Tensor, Callable[[float], float]]
    name: str = ""

    def __post_init__(self) -> None:
        if callable(self.pressure):
            return
        if isinstance(self.pressure, torch.Tensor) and self.pressure.ndim == 1:
            n_faces = self.face_set.connectivity.shape[0]
            if self.pressure.numel() != n_faces or not self.pressure.is_floating_point():
                raise ValueError(f"a per-face pressure must be a floating tensor of "
                                 f"{n_faces} values, one per face")
            if not bool(torch.isfinite(self.pressure).all()):
                raise ValueError("pressure must be finite")
            return
        if isinstance(self.pressure, torch.Tensor) and self.pressure.ndim != 0:
            raise ValueError("pressure must be a finite scalar or one value per face")
        try:
            self.pressure = float(self.pressure)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("pressure must be a finite scalar") from error
        if not math.isfinite(self.pressure):
            raise ValueError("pressure must be a finite scalar")

    @classmethod
    def on_surface(cls, mesh, surface: str, pressure) -> "FollowerPressure":
        """Load a named surface of ``mesh``, e.g. ``"z-"`` or ``"endo"``."""
        if surface not in mesh.face_sets:
            raise KeyError(f"unknown surface {surface!r}; this mesh has "
                           f"{sorted(mesh.face_sets)}")
        return cls(mesh.face_set(surface), pressure, name=surface)

    def contribution(self, x: torch.Tensor, quad, load_factor: float = 1.0,
                     tangent: bool = True, time: float = 0.0):
        """Nodal force ``(n_faces, n_nodes, 3)`` and non-symmetric load stiffness
        ``(n_faces, 3 n_nodes, 3 n_nodes)`` (``None`` unless ``tangent``) at ``x``."""
        conn = self.face_set.connectivity
        n_faces, n_nodes = conn.shape
        xf = x[conn]

        w, N = quad.weights, quad.N
        dN1, dN2 = quad.dN[..., 0], quad.dN[..., 1]
        g1 = torch.einsum("fai,qa->fqi", xf, dN1)
        g2 = torch.einsum("fai,qa->fqi", xf, dN2)
        nda = torch.linalg.cross(g1, g2, dim=-1)

        # A constant scales with the continuation factor, a schedule with time.
        p =(self.pressure(time) if callable(self.pressure)
             else load_factor * self.pressure)
        if isinstance(p, torch.Tensor) and p.ndim == 1:
            p = p.to(device=x.device, dtype=x.dtype)[:, None, None]
        force = -p * torch.einsum("q,qa,fqi->fai", w, N, nda)
        if not tangent:
            return force, None

        eps = _levi_civita(x.dtype, x.device)
        t1 = torch.einsum("ijm,qb,fqm->fqijb", eps, dN1, g2)
        t2 = torch.einsum("imj,qb,fqm->fqijb", eps, dN2, g1)
        if isinstance(p, torch.Tensor) and p.ndim == 3:
            p = p[..., None, None]
        K = -p * torch.einsum("q,qa,fqijb->faibj", w, N, t1 + t2)
        return force, K.reshape(n_faces, n_nodes * 3, n_nodes * 3)


@dataclass
class RobinBC:
    r"""Elastic and viscous (Robin) support over a surface, :math:`P N + k\,u + c\,\dot{u} = 0`.

    With ``normal_only`` only the normal component is restrained (tangential
    sliding free): :math:`(P N)\cdot N + k\,(u \cdot N) + c\,(\dot{u} \cdot N) = 0`.
    ``stiffness`` ``k`` and ``damping`` ``c`` are per unit *reference* area, so
    the matrices are constant.  ``rest``, ``(n_dofs,)``, makes the support act
    on ``u - rest``; set by :meth:`FiniteStrainProblem.anchor_supports`, e.g. a
    pericardium at rest at end-diastole (Strocchi et al. 2020).

    ``normal`` (with ``normal_only``) replaces the facet normal by that of a smooth
    surface: a callable mapping reference points ``(..., 3)``, on the problem's
    device and dtype, to normals of the same shape, evaluated at the surface
    quadrature points (or at the vertices, with ``discretisation="nodal"``).  Only the direction counts (the support is
    :math:`k\,n \otimes n`), so either sign and any non-zero length may be returned;
    the points lie on the discrete surface, so it must be defined just off the
    smooth one (e.g. a level-set gradient).  On a curved surface the facet normal
    adds a resistance to sliding that only vanishes as the mesh is refined; an
    analytic normal avoids it.  ``None`` (default) uses the facet normal.

    ``discretisation`` is how the support is put on the mesh.  ``"surface"``
    (default): the surface integral of :math:`k\,N_a N_b` (times
    :math:`n \otimes n` with ``normal_only``) over each face, consistent with the
    face's shape functions.  ``"nodal"``: one spring per node,
    :math:`k A_a\,n_a \otimes n_a` (or :math:`k A_a I`), :math:`A_a` the node's share
    of the area of the faces around it (diagonal, Hinton-Rock-Zienkiewicz
    lumping of the face integral: a third of each face per vertex on linear
    faces, positive shares for every node of quadratic ones) and :math:`n_a` the share-weighted mean of
    the faces' normals at the node, or ``normal`` evaluated there.  The same for
    the dashpot.
    """

    face_set: FaceSet
    stiffness: float = 0.0
    damping: float = 0.0
    normal_only: bool = False
    name: str = ""
    rest: Optional[torch.Tensor] = None
    normal: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    discretisation: str = "surface"

    def __post_init__(self) -> None:
        if self.discretisation not in ("surface", "nodal"):
            raise ValueError(f"support {self.name!r}: discretisation must be 'surface' or "
                             f"'nodal', got {self.discretisation!r}")
        if self.normal is not None and not callable(self.normal):
            raise TypeError(f"support {self.name!r}: normal must be a callable of the "
                            f"reference points, got {type(self.normal).__name__}")
        if self.normal is not None and not self.normal_only:
            raise ValueError(f"support {self.name!r}: a smooth normal needs normal_only=True")

    @classmethod
    def on_surface(cls, mesh, surface: str, stiffness: float = 0.0,
                   damping: float = 0.0, normal_only: bool = False,
                   normal: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                   discretisation: str = "surface") -> "RobinBC":
        """Support a named surface of ``mesh``, e.g. ``"epi"`` or ``"base"``."""
        if surface not in mesh.face_sets:
            raise KeyError(f"unknown surface {surface!r}; this mesh has "
                           f"{sorted(mesh.face_sets)}")
        return cls(mesh.face_set(surface), float(stiffness), float(damping),
                   bool(normal_only), name=surface, normal=normal,
                   discretisation=discretisation)

    def matrices(self, X: torch.Tensor, quad) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stiffness and damping face matrices, ``(n_faces, 3n, 3n)``, at reference ``X``."""
        if self.discretisation == "nodal":
            return self._nodal_matrices(X, quad)
        Xf = X[self.face_set.connectivity]
        w, N = quad.weights, quad.N
        g1 = torch.einsum("fai,qa->fqi", Xf, quad.dN[..., 0])
        g2 = torch.einsum("fai,qa->fqi", Xf, quad.dN[..., 1])
        nda = torch.linalg.cross(g1, g2, dim=-1)
        area = torch.linalg.vector_norm(nda, dim=-1)

        scale = w[None, :]*area                                   # (f, q)
        gram = torch.einsum("fq,qa,qb->fab", scale, N, N)         # (f, a, b)
        if self.normal_only:
            unit = (nda/area[..., None] if self.normal is None
                    else self._unit_normal(torch.einsum("qa,fai->fqi", N, Xf)))
            projector = torch.einsum("fq,qa,qb,fqi,fqj->faibj",
                                     scale, N, N, unit, unit)
        else:
            eye = torch.eye(3, dtype=X.dtype, device=X.device)
            projector = gram[:, :, None, :, None]*eye[None, None, :, None, :]

        n_faces, n_nodes = self.face_set.connectivity.shape
        block = projector.reshape(n_faces, n_nodes*3, n_nodes*3)
        return self.stiffness*block, self.damping*block

    def _nodal_matrices(self, X: torch.Tensor, quad) -> Tuple[torch.Tensor, torch.Tensor]:
        """Weighted nodal springs, as per-face blocks with node-diagonal 3x3 entries only.

        Face ``f`` gives its node ``a`` the share ``A_f d_a / sum_b d_b`` of its
        area, ``d_a = int N_a^2 dA`` (Hinton-Rock-Zienkiewicz lumping: positive,
        summing to the face area, a third per vertex on a linear face).  The
        direction is the node's unit normal: ``normal`` at the node, or the
        share-weighted mean of the faces' normals at the node.  Summed over the
        faces around a node the blocks give ``k A_a n_a n_a^T`` (or ``k A_a I``).
        """
        conn = self.face_set.connectivity
        n_faces, n_nodes = conn.shape
        Xf = X[conn]
        w, N = quad.weights, quad.N
        g1 = torch.einsum("fai,qa->fqi", Xf, quad.dN[..., 0])
        g2 = torch.einsum("fai,qa->fqi", Xf, quad.dN[..., 1])
        jacobian = torch.linalg.vector_norm(torch.linalg.cross(g1, g2, dim=-1), dim=-1)    # (f, q)
        diagonal = torch.einsum("q,fq,qa->fa", w, jacobian, N*N)                          # int N_a^2 dA
        area = torch.einsum("q,fq->f", w, jacobian)
        share = area[:, None]*diagonal/diagonal.sum(dim=1, keepdim=True)                # (f, a)

        if self.normal_only:
            if self.normal is not None:
                unit = self._unit_normal(Xf)                                             # (f, a, 3)
            else:
                # Each face's normal at its own nodes, then the share-weighted mean per node.
                _, dN = type(quad).basis(quad.order, _reference_nodes(quad.order, X))
                at_node = torch.linalg.cross(torch.einsum("fbi,ab->fai", Xf, dN[..., 0]),
                                             torch.einsum("fbi,ab->fai", Xf, dN[..., 1]), dim=-1)
                at_node = at_node/torch.linalg.vector_norm(at_node, dim=-1, keepdim=True)
                summed = torch.zeros_like(X).index_add_(
                    0, conn.reshape(-1), (share[..., None]*at_node).reshape(-1, 3))[conn]
                length = torch.linalg.vector_norm(summed, dim=-1, keepdim=True)
                if not bool((length > 0).all()):                                       # one sync, at setup
                    raise ValueError(f"support {self.name!r}: a nodal normal cancels out "
                                     f"(opposed faces around a node)")
                unit = summed/length
            projector = unit[..., :, None]*unit[..., None, :]                           # (f, a, 3, 3)
        else:
            projector = torch.eye(3, dtype=X.dtype, device=X.device).expand(n_faces, n_nodes, 3, 3)

        nodes = torch.arange(n_nodes, device=X.device)
        block = X.new_zeros(n_faces, n_nodes, 3, n_nodes, 3)
        block[:, nodes, :, nodes, :] = (share[..., None, None]*projector).transpose(0, 1)
        block = block.reshape(n_faces, n_nodes*3, n_nodes*3)
        return self.stiffness*block, self.damping*block

    def _unit_normal(self, points: torch.Tensor) -> torch.Tensor:
        """Unit ``normal`` at reference ``points`` (quadrature points or vertices), same shape."""
        smooth = torch.as_tensor(self.normal(points), dtype=points.dtype, device=points.device)
        if smooth.shape != points.shape:
            raise ValueError(f"support {self.name!r}: normal returned shape "
                             f"{tuple(smooth.shape)} for points {tuple(points.shape)}")
        length = torch.linalg.vector_norm(smooth, dim=-1, keepdim=True)
        if not bool(((length > 0) & torch.isfinite(length)).all()):     # one sync, at setup
            raise ValueError(f"support {self.name!r}: normal must be finite and non-zero "
                             f"at every point")
        return smooth/length


def _reference_nodes(order: int, like: torch.Tensor) -> torch.Tensor:
    """Reference coordinates of a Lagrange triangle's nodes: vertices, then the
    midpoints of edges (0, 1), (0, 2), (1, 2) (:class:`LagrangeTri` order)."""
    xi = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    if order == 2:
        xi += [[0.5, 0.0], [0.0, 0.5], [0.5, 0.5]]
    return torch.tensor(xi, dtype=like.dtype, device=like.device)


def normal_spring_pressure(support: RobinBC, points: torch.Tensor,
                           displacement: torch.Tensor) -> torch.Tensor:
    r"""The follower pressure that can take over a loaded normal support, per face.

    An optional modelling operation; nothing applies it.  Once a normal-only
    :class:`RobinBC` is put at rest at the loaded shape, this pressure, as a
    :class:`FollowerPressure` on the same faces, holds the surface in place:
    :math:`p = k\,(u \cdot n)\,a/A`, with ``u`` the face's mean displacement,
    ``n`` its deformed unit normal and ``a/A`` its deformed over reference area.

    ``n`` is the facet normal even when ``support`` has a smooth ``normal``: a
    follower pressure can only act along the facet.
    ``support`` must be ``normal_only``; ``points`` are reference coordinates
    ``(n_points, 3)``; ``displacement`` is ``(n_points, 3)`` or ``(3 n_points,)``.
    Returns one pressure per face, in stiffness units times length.
    """
    if not support.normal_only:
        raise ValueError("normal_spring_pressure applies to a normal-only support")
    faces = support.face_set.connectivity[:, :3]
    X = points[faces]
    x = X + displacement.reshape(-1, 3)[faces]
    reference = torch.linalg.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]).norm(dim=1)
    deformed = torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])   # n times 2a
    u = (x - X).mean(dim=1)
    stiffness = torch.as_tensor(support.stiffness, dtype=points.dtype,
                                device=points.device).reshape(-1)
    return stiffness * (u * deformed).sum(dim=1) / reference


class DirichletConstraints:
    """Sorted prescribed DOFs, values and masks merged from :class:`DirichletBC` objects;
    a DOF prescribed twice must agree within ``atol``."""

    def __init__(self, conditions: Sequence[DirichletBC], n_dofs: int,
                 dtype: torch.dtype, device: torch.device,
                 atol: float = 1e-12) -> None:
        if isinstance(n_dofs, bool) or (isinstance(n_dofs, torch.Tensor)
                                       and (n_dofs.dtype == torch.bool or n_dofs.ndim != 0)):
            raise ValueError("n_dofs must be a nonnegative integer multiple of 3")
        try:
            self.n_dofs = operator.index(n_dofs)
        except TypeError as error:
            raise ValueError("n_dofs must be a nonnegative integer multiple of 3") from error
        if self.n_dofs < 0 or self.n_dofs % 3 or self.n_dofs > torch.iinfo(torch.long).max:
            raise ValueError("n_dofs must be a nonnegative integer multiple of 3 within int64 range")
        try:
            atol = float(atol)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Dirichlet conflict tolerance must be finite and nonnegative") from error
        if not math.isfinite(atol) or atol < 0:
            raise ValueError("Dirichlet conflict tolerance must be finite and nonnegative")
        self.atol = atol
        self.dtype = dtype
        self.device = device

        dofs: List[torch.Tensor] = []
        vals: List[torch.Tensor] = []
        for bc in conditions:
            d, v = bc.dofs_and_values(dtype, device, n_nodes=self.n_dofs // 3)
            dofs.append(d)
            vals.append(v)

        if dofs:
            all_dofs = torch.cat(dofs)
            all_vals = torch.cat(vals)
            uniq, inv = torch.unique(all_dofs, return_inverse=True)

            hi = torch.full_like(uniq, -float("inf"), dtype=dtype)
            lo = torch.full_like(uniq, float("inf"), dtype=dtype)
            hi.scatter_reduce_(0, inv, all_vals, reduce="amax", include_self=False)
            lo.scatter_reduce_(0, inv, all_vals, reduce="amin", include_self=False)
            spread = (hi - lo).abs()
            if bool((spread > atol).any()):
                bad = uniq[spread > atol]
                raise ValueError(
                    f"conflicting Dirichlet data on {bad.numel()} degree(s) of "
                    f"freedom, e.g. DOF {int(bad[0])} "
                    f"(node {int(bad[0]) // 3}, component {int(bad[0]) % 3}) is "
                    f"prescribed both {float(lo[spread > atol][0])} and "
                    f"{float(hi[spread > atol][0])}")
            self.dofs, self.values = uniq, hi
        else:
            self.dofs = torch.zeros(0, dtype=torch.long, device=device)
            self.values = torch.zeros(0, dtype=dtype, device=device)

        self.mask = torch.zeros(self.n_dofs, dtype=torch.bool, device=device)
        self.mask[self.dofs] = True
        self.free_mask = ~self.mask
        # Multiplying by a float mask avoids the host sync of boolean indexing.
        self.free_scale = self.free_mask.to(dtype)

    def apply(self, u: torch.Tensor, load_factor: float = 1.0) -> torch.Tensor:
        """Write the prescribed values, scaled by ``load_factor``, into ``u``."""
        u[self.dofs] = load_factor * self.values
        return u

    def zero_constrained(self, v: torch.Tensor) -> torch.Tensor:
        """Zero the constrained entries of ``v`` in place, without syncing."""
        return v.masked_fill_(self.mask, 0.0)

    def free_norm(self, v: torch.Tensor) -> torch.Tensor:
        """``|v|`` over the free DOFs, as a device tensor (no host transfer)."""
        return torch.linalg.vector_norm(v * self.free_scale)
