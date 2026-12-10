"""Meshes and geometry utilities for :mod:`torchcor.mechanics`.

:class:`Mesh` holds the family-independent parts (sizes, named sets,
interpolation, point location).  :class:`HexMesh` is tensor-product Lagrange
of order ``p``; :class:`TetMesh` is unstructured tetrahedra of order 1 or 2.
Surfaces are registered by name with :meth:`Mesh.add_face_set` (loads) and
:meth:`Mesh.add_node_set` (constraints).

Node ordering
-------------
Hexahedral entities are lexicographic::

    hex  local node (l, m, n)  ->  (l * (p + 1) + m) * (p + 1) + n
    quad local node (a, b)     ->  a * (p + 1) + b

with :math:`\\xi_l = -1 + 2l/p` on :math:`[-1, 1]`.  Tetrahedra list vertices,
then edge midpoints in :attr:`LagrangeTet.EDGES` order, lexicographic in the
edge's vertices.  Gmsh tetra10 runs ``(0,1) (1,2) (0,2) (0,3) (2,3) (1,3)``, so
permute its nodes by ``[0, 1, 2, 3, 4, 6, 7, 5, 9, 8]`` -- or read the linear
cells and call :meth:`TetMesh.promote`.

Mesh files
----------
Plain text sharing one base name: ``.pts`` (points, micrometres), ``.elem``
(``Tt a b c d tag`` per tetrahedron), ``.lon`` (a fibre, and a sheet, per
element), ``.surf`` (triangles) and ``.dat`` (one value per element or point)::

    mesh, tags, fibres, sheets = read_carp("sims_folder/myocardium")
    owner = add_surface(mesh, "LV_endo", read_surface("sims_folder/LV_endo.surf"))
    volume = enclosed_volume(mesh.points, mesh.face_set("LV_endo").connectivity)
    write_carp("unloaded", mesh.points, mesh.cells, tags, fibres, sheets)

Face orientation
----------------
:class:`FaceSet` connectivities are ordered so that
:math:`\\partial_{\\xi_1} x \\times \\partial_{\\xi_2} x` points **out of** the
body; follower pressure loads use it, on deformed coordinates, as the
area-weighted normal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch

from torchcor.mechanics.elements import (
    LagrangeHex, LagrangeQuad, LagrangeTet, LagrangeTri)

__all__ = [
    "as_device",
    "FaceSet",
    "Mesh",
    "HexMesh",
    "TetMesh",
    "StructuredBoxMesh",
    "TruncatedEllipsoidMesh",
    "hex_face_local_nodes",
    "tet_face_local_nodes",
    "HEX_FACE_NAMES",
    "read_carp",
    "write_carp",
    "read_points",
    "read_surface",
    "read_element_data",
    "add_surface",
    "boundary_faces",
    "enclosed_volume",
    "is_closed_surface",
]


def as_device(spec: Optional[str | torch.device] = None) -> torch.device:
    """Normalise a device specification.

    ``None`` picks the current CUDA device if available, else CPU.  A bare
    ``"cuda"`` gets the current index, so it compares equal to tensor devices.
    """
    if spec is None:
        spec = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(spec)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"device {spec!r} requested but CUDA is not available")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
    return device


# Reference hex faces: ``axis`` of (l, m, n) is held at ``side`` (0 or p);
# ``param`` gives the free indices as (xi_1, xi_2) with d_xi1 x d_xi2 outward.
_HEX_FACES = {
    "x-": dict(axis=0, side="lo", param=(2, 1)),  # (zeta, eta) : e3 x e2 = -e1
    "x+": dict(axis=0, side="hi", param=(1, 2)),  # (eta, zeta) : e2 x e3 = +e1
    "y-": dict(axis=1, side="lo", param=(0, 2)),  # (xi,  zeta) : e1 x e3 = -e2
    "y+": dict(axis=1, side="hi", param=(2, 0)),  # (zeta, xi ) : e3 x e1 = +e2
    "z-": dict(axis=2, side="lo", param=(1, 0)),  # (eta, xi  ) : e2 x e1 = -e3
    "z+": dict(axis=2, side="hi", param=(0, 1)),  # (xi,  eta ) : e1 x e2 = +e3
}

HEX_FACE_NAMES: Tuple[str, ...] = tuple(_HEX_FACES)


def hex_face_local_nodes(order: int, face: str) -> np.ndarray:
    """Local node indices of one face of a reference hexahedron of order ``p``.

    ``(p + 1) ** 2`` indices, lexicographic in the outward ``(xi_1, xi_2)``.
    """
    if face not in _HEX_FACES:
        raise KeyError(f"unknown hex face {face!r}; expected one of {HEX_FACE_NAMES}")

    spec = _HEX_FACES[face]
    p = order
    fixed_axis, fixed_val = spec["axis"], (0 if spec["side"] == "lo" else p)
    d1, d2 = spec["param"]

    lmn = np.empty((p + 1, p + 1, 3), dtype=np.int64)
    lmn[..., fixed_axis] = fixed_val
    lmn[..., d1] = np.arange(p + 1)[:, None]
    lmn[..., d2] = np.arange(p + 1)[None, :]

    l, m, n = lmn[..., 0], lmn[..., 1], lmn[..., 2]
    return ((l * (p + 1) + m) * (p + 1) + n).reshape(-1)


@dataclass
class FaceSet:
    """A named set of element faces, used to carry surface boundary conditions.

    ``connectivity`` is ``(n_faces, nodes_per_face)`` in the face element's
    node order, with outward normal ``d_xi1 x d_xi2``; ``order`` is the
    surface element's polynomial order.
    """

    name: str
    connectivity: torch.Tensor
    order: int

    @property
    def n_faces(self) -> int:
        return int(self.connectivity.shape[0])

    @property
    def nodes_per_face(self) -> int:
        return int(self.connectivity.shape[1])

    def nodes(self) -> torch.Tensor:
        """Sorted unique node indices touched by this face set."""
        return torch.unique(self.connectivity.reshape(-1))

    def to(self, device: torch.device) -> "FaceSet":
        return FaceSet(self.name, self.connectivity.to(device), self.order)


class Mesh:
    """Nodes, cells and named sets, on a torch device.

    Subclasses pick the element family via :attr:`cell_element` and
    :attr:`face_element`.  ``points`` is ``(n_points, 3)``, ``cells``
    ``(n_cells, n_en)`` in the family's node order, ``order`` the degree ``p``.
    """

    cell_element: type                  # reference element of a cell
    face_element: type                  # reference element of a face
    vtk_cell_type: int                  # VTK id used by linear_cells()

    def __init__(
        self,
        points: torch.Tensor,
        cells: torch.Tensor,
        order: int,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        # Default to the device of the coordinates.
        if device is None and isinstance(points, torch.Tensor):
            device = points.device
        device = as_device(device)

        self.order = int(order)
        self.dtype = dtype
        self.device = device

        self.points = torch.as_tensor(points, dtype=dtype, device=device).contiguous()
        self.cells = torch.as_tensor(cells, dtype=torch.long, device=device).contiguous()

        expected = self.cell_element.n_nodes(self.order)
        if self.cells.shape[1] != expected:
            raise ValueError(
                f"order-{self.order} {self.cell_element.__name__} cells need "
                f"{expected} nodes per cell, got {self.cells.shape[1]}"
            )

        self.node_sets: Dict[str, torch.Tensor] = {}
        self.face_sets: Dict[str, FaceSet] = {}

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.cells.shape[0])

    @property
    def nodes_per_cell(self) -> int:
        return int(self.cells.shape[1])

    @property
    def n_dofs(self) -> int:
        """Number of displacement degrees of freedom (3 per node)."""
        return 3 * self.n_points

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"{type(self).__name__}(order={self.order}, n_points={self.n_points}, "
            f"n_cells={self.n_cells}, device={self.device})"
        )

    def to(self, device: torch.device) -> "Mesh":
        """Move the mesh (and all its sets) to ``device``, in place."""
        device = torch.device(device)
        self.device = device
        self.points = self.points.to(device)
        self.cells = self.cells.to(device)
        self.node_sets = {k: v.to(device) for k, v in self.node_sets.items()}
        self.face_sets = {k: v.to(device) for k, v in self.face_sets.items()}
        return self

    def add_node_set(self, name: str, nodes: torch.Tensor) -> torch.Tensor:
        nodes = torch.as_tensor(nodes, dtype=torch.long, device=self.device)
        self.node_sets[name] = nodes
        return nodes

    def add_face_set(self, face_set: FaceSet) -> FaceSet:
        self.face_sets[face_set.name] = face_set
        return face_set

    def node_set(self, name: str) -> torch.Tensor:
        return self.node_sets[name]

    def face_set(self, name: str) -> FaceSet:
        return self.face_sets[name]

    def nodes_where(self, predicate: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Node indices whose coordinates satisfy ``predicate(points) -> bool mask``."""
        return torch.nonzero(predicate(self.points), as_tuple=False).reshape(-1)

    def nodes_on_plane(self, axis: int, value: float, atol: float = 1e-9) -> torch.Tensor:
        """Node indices on the plane ``x[axis] == value``."""
        return self.nodes_where(lambda X: (X[:, axis] - value).abs() <= atol)

    def bounding_box(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.points.amin(dim=0), self.points.amax(dim=0)

    def interpolate_local(self, nodal_field: torch.Tensor, cells: torch.Tensor,
                          xi: torch.Tensor) -> torch.Tensor:
        """Evaluate a nodal field at reference ``xi`` ``(n, 3)`` in ``cells`` ``(n,)``."""
        field = torch.as_tensor(nodal_field, dtype=self.dtype, device=self.device)
        if xi.shape[0] == 0:
            return field.new_empty((0,) + field.shape[1:])
        N, _ = self.cell_element.basis(self.order, xi)

        values = field[self.cells[cells]]                    # (n, n_en, ...)
        extra = values.dim() - 2
        return (N.reshape(N.shape + (1,) * extra) * values).sum(dim=1)

    def locate(self, points: torch.Tensor, tolerance: float = 1e-8,
               outside: str = "raise") -> Tuple[torch.Tensor, torch.Tensor]:
        """Find the cell and reference coordinates of physical ``points``.

        Needed for :meth:`interpolate` and ``Mechanics.probe``.  Returns
        ``(cell_ids, xi)``.  ``tolerance`` is a distance in mesh units;
        ``outside='raise'`` rejects unlocated points, ``'clamp'`` permits a
        local projection.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement locate(), so it cannot be "
            "probed at Cartesian points")

    def _probe_points(self, points, tolerance: float, outside: str) -> torch.Tensor:
        """Normalise and validate the shared Cartesian probing arguments."""
        if outside not in ("raise", "clamp"):
            raise ValueError(f"outside must be 'raise' or 'clamp', got {outside!r}")
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        points = torch.as_tensor(points, dtype=self.dtype, device=self.device)
        if points.ndim == 0 or points.shape[-1] != 3:
            raise ValueError("points must have shape (..., 3)")
        points = points.reshape(-1, 3)
        if not bool(torch.isfinite(points).all()):
            raise ValueError("points must be finite")
        return points

    @staticmethod
    def _check_location(distance: torch.Tensor, tolerance: float, outside: str) -> None:
        if not bool(torch.isfinite(distance).all()):
            raise ValueError("point location produced a non-finite residual")
        missed = distance > tolerance
        if outside == "raise" and bool(missed.any()):
            raise ValueError(
                f"could not locate {int(missed.sum())} point(s) within the mesh; "
                f"largest residual distance is {float(distance.max()):.3e}. "
                "Use outside='clamp' to allow a local projection.")

    def refine_local(self, points: torch.Tensor, cells: torch.Tensor,
                     xi: torch.Tensor, tolerance: float = 1e-10,
                     iterations: int = 20) -> Tuple[torch.Tensor, torch.Tensor]:
        """Newton-solve ``x(xi) = points`` on the isoparametric map, from ``xi``.

        A small Jacobian-scaled regularisation keeps the step defined on
        collapsed edges.  Returns the corrected ``xi`` and residual distance.
        """
        if not isinstance(iterations, int) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        target = torch.as_tensor(points, dtype=self.dtype,
                                 device=self.device).reshape(-1, 3)
        if target.shape[0] == 0:
            return xi.clone(), target.new_empty(0)
        nodes = self.points[self.cells[cells]]                  # (n, n_en, 3)
        xi = xi.clone()
        eye = torch.eye(3, dtype=self.dtype, device=self.device)
        regularisation = max(1e-12, 10*torch.finfo(self.dtype).eps)
        for _ in range(iterations):
            N, dN = self.cell_element.basis(self.order, xi)      # (n, n_en, 3)

            residual = torch.einsum("na,nai->ni", N, nodes) - target
            if float(residual.norm(dim=1).max()) <= tolerance:
                break
            jacobian = torch.einsum("naj,nai->nij", dN, nodes)  # dx_i/dxi_j
            normal = jacobian.mT @ jacobian
            damping = regularisation * torch.diagonal(
                normal, dim1=-2, dim2=-1).amax(dim=-1).clamp(min=1e-30)
            normal = normal + damping[:, None, None]*eye
            step, info = torch.linalg.solve_ex(
                normal, jacobian.mT @ residual.unsqueeze(-1), check_errors=False)
            step = step.squeeze(-1)
            usable = (info == 0) & torch.isfinite(step).all(dim=-1)
            xi = torch.where(usable[:, None], self.clamp_reference(xi - step), xi)

        N, _ = self.cell_element.basis(self.order, xi)
        distance = (torch.einsum("na,nai->ni", N, nodes) - target).norm(dim=1)
        return xi, distance

    def interpolate(self, nodal_field: torch.Tensor, points: torch.Tensor,
                    **locate) -> torch.Tensor:
        """Evaluate a nodal field at physical ``points``; keywords go to :meth:`locate`."""
        return self.interpolate_local(nodal_field, *self.locate(points, **locate))

    def write_vtu(
        self,
        path: str | Path,
        point_data: Optional[Dict[str, torch.Tensor]] = None,
        displacement: Optional[torch.Tensor] = None,
    ) -> Path:
        """Write a ``.vtu`` file, subdividing high-order cells; deformed by ``displacement``."""
        from torchcor.mechanics import visualisation  # local: avoid cycle

        if displacement is None:
            return visualisation.write_mesh(path, self, point_data=point_data)
        return visualisation.write_deformed(path, self, displacement,
                                            point_data=point_data)


class HexMesh(Mesh):
    """A tensor-product hexahedral mesh; ``cells`` is ``(n_cells, (p + 1) ** 3)``."""

    cell_element = LagrangeHex
    face_element = LagrangeQuad
    vtk_cell_type = 12                                   # VTK_HEXAHEDRON

    def faces_of_cells(self, name: str, cell_ids: torch.Tensor, face: str) -> FaceSet:
        """Build a :class:`FaceSet` from ``face`` of the given cells."""
        local = torch.as_tensor(
            hex_face_local_nodes(self.order, face), dtype=torch.long, device=self.device
        )
        cell_ids = torch.as_tensor(cell_ids, dtype=torch.long, device=self.device)
        return FaceSet(name, self.cells[cell_ids][:, local].contiguous(), self.order)

    def linear_cells(self) -> np.ndarray:
        """Split every order-``p`` hex into ``p ** 3`` 8-node hexes, for VTK output."""
        p = self.order

        def lid(l, m, n):
            return (l * (p + 1) + m) * (p + 1) + n

        # VTK_HEXAHEDRON node order.
        corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                   (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
        local = np.array(
            [
                [lid(l + dl, m + dm, n + dn) for (dl, dm, dn) in corners]
                for l in range(p)
                for m in range(p)
                for n in range(p)
            ],
            dtype=np.int64,
        )
        cells = self.cells.detach().cpu().numpy()
        return cells[:, local].reshape(-1, 8)

    @staticmethod
    def clamp_reference(xi: torch.Tensor) -> torch.Tensor:
        """Project reference coordinates back into ``[-1, 1]^3``."""
        return xi.clamp(-1.0, 1.0)

    def _locate_neighbors(self, points, cells, xi, distance, tolerance):
        """Retry unresolved points in the 27 neighbouring cells, batched.

        Needs ``divisions`` numbered ``(i*nu + j)*nv + k``, last axis periodic.
        """
        nt, nu, nv = self.divisions
        offsets = torch.cartesian_prod(*[
            torch.arange(-1, 2, device=self.device) for _ in range(3)])
        pending = distance > tolerance
        for _ in range(nt + nu + nv):
            rows = pending.nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                break
            ids = cells[rows]
            index = torch.stack([ids//(nu*nv), (ids//nv) % nu, ids % nv], dim=-1)
            candidates = index[:, None, :] + offsets[None, :, :]
            valid = ((candidates[..., 0] >= 0) & (candidates[..., 0] < nt)
                     & (candidates[..., 1] >= 0) & (candidates[..., 1] < nu))
            candidates[..., 0].clamp_(0, nt - 1)
            candidates[..., 1].clamp_(0, nu - 1)
            candidates[..., 2].remainder_(nv)
            candidate_cells = ((candidates[..., 0]*nu + candidates[..., 1])*nv
                               + candidates[..., 2])
            guesses = (xi[rows, None, :] - 2*offsets).clamp(-1., 1.)
            refined, residual = self.refine_local(
                points[rows, None, :].expand(-1, 27, -1).reshape(-1, 3),
                candidate_cells.reshape(-1), guesses.reshape(-1, 3),
                tolerance=tolerance)
            residual = residual.reshape(-1, 27).masked_fill(~valid, float("inf"))
            best_distance, best = residual.min(dim=1)
            improved = best_distance < distance[rows]
            selected = torch.arange(rows.numel(), device=self.device)
            best_xi = refined.reshape(-1, 27, 3)[selected, best]
            best_cells = candidate_cells[selected, best]
            update = rows[improved]
            cells[update] = best_cells[improved]
            xi[update] = best_xi[improved]
            distance[update] = best_distance[improved]
            pending[rows] = improved & (best_distance > tolerance)
        return cells, xi, distance


def tet_face_local_nodes(order: int, face: int) -> np.ndarray:
    """Local nodes of the tetrahedron face opposite vertex ``face``.

    ``(b - a) x (c - a)`` points out of a positively oriented cell; for
    ``order == 2`` the midside nodes follow in :attr:`LagrangeTri.EDGES` order.
    """
    vertices = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))[int(face)]
    if int(order) == 1:
        return np.array(vertices, dtype=np.int64)
    mid = {frozenset(e): 4 + k for k, e in enumerate(LagrangeTet.EDGES)}
    return np.array(list(vertices) + [mid[frozenset((vertices[a], vertices[b]))]
                                      for a, b in LagrangeTri.EDGES], dtype=np.int64)


class TetMesh(Mesh):
    """An unstructured tetrahedral mesh, order 1 or 2.

    ``cells`` is ``(n_cells, 4)`` or ``(n_cells, 10)``: vertices, then midside
    nodes in :attr:`LagrangeTet.EDGES` order (not Gmsh's; see the module).
    """

    cell_element = LagrangeTet
    face_element = LagrangeTri
    vtk_cell_type = 10                                   # VTK_TETRA
    #: Largest intermediate :meth:`locate` will build, in tensor elements.
    BLOCK_ELEMENTS = 2**26

    def faces_of_cells(self, name: str, cell_ids: torch.Tensor, face: int) -> FaceSet:
        """Build a :class:`FaceSet` from the face opposite vertex ``face``."""
        local = torch.as_tensor(tet_face_local_nodes(self.order, face),
                                dtype=torch.long, device=self.device)
        cell_ids = torch.as_tensor(cell_ids, dtype=torch.long, device=self.device)
        return FaceSet(name, self.cells[cell_ids][:, local].contiguous(), self.order)

    def promote(self) -> "TetMesh":
        """Return the order-2 mesh with a node at every edge midpoint.

        The geometry is unchanged (cells stay affine).  Face sets gain their
        midside nodes, as does a node set named like a face set; other node
        sets are copied as they are.
        """
        if self.order != 1:
            raise ValueError("only a linear tetrahedral mesh can be promoted")
        n = self.n_points
        edges = torch.as_tensor(LagrangeTet.EDGES, dtype=torch.long, device=self.device)
        pairs = self.cells[:, edges]                              # (nc, 6, 2)
        # One integer per edge: sorted unique edges, searchable later.
        code, inverse = torch.unique(
            self._edge_code(pairs[..., 0], pairs[..., 1], n).reshape(-1),
            return_inverse=True)
        ends = torch.stack([code // n, code % n], dim=1)
        mesh = type(self)(
            torch.cat([self.points, self.points[ends].mean(dim=1)]),
            torch.cat([self.cells, n + inverse.reshape(-1, len(LagrangeTet.EDGES))], dim=1),
            2, self.device, self.dtype)

        mesh.node_sets = dict(self.node_sets)
        for name, faces in self.face_sets.items():
            tri = faces.connectivity
            mid = [n + torch.searchsorted(code, self._edge_code(tri[:, a], tri[:, b], n))
                   for a, b in LagrangeTri.EDGES]
            promoted = FaceSet(name, torch.cat([tri, torch.stack(mid, dim=1)],
                                               dim=1).contiguous(), 2)
            mesh.add_face_set(promoted)
            if name in mesh.node_sets:
                mesh.add_node_set(name, promoted.nodes())
        return mesh

    @staticmethod
    def _edge_code(a: torch.Tensor, b: torch.Tensor, n: int) -> torch.Tensor:
        """One increasing integer per undirected edge of an ``n``-node mesh."""
        return torch.minimum(a, b)*n + torch.maximum(a, b)

    @staticmethod
    def clamp_reference(xi: torch.Tensor) -> torch.Tensor:
        """Project reference coordinates back into the unit tetrahedron."""
        xi = xi.clamp_min(0.0)
        total = xi.sum(dim=-1, keepdim=True)
        return torch.where(total > 1.0, xi/total, xi)

    def locate(self, points: torch.Tensor, tolerance: float = 1e-8,
               outside: str = "raise") -> Tuple[torch.Tensor, torch.Tensor]:
        """Find the cell and reference coordinates of physical ``points``.

        Picks the cell whose smallest barycentric coordinate is largest
        (containing or nearest), then :meth:`refine_local` corrects for curvature.
        """
        pts = self._probe_points(points, tolerance, outside)
        corner = self.points[self.cells[:, :4]]                   # (nc, 4, 3)
        inverse = torch.linalg.inv((corner[:, 1:] - corner[:, :1]).mT)

        cells = pts.new_empty(pts.shape[0], dtype=torch.long)
        xi = pts.new_empty((pts.shape[0], 3))
        # Block the points so the cells x points array stays <= BLOCK_ELEMENTS.
        block = max(1, self.BLOCK_ELEMENTS // max(1, 3*self.n_cells))
        index = torch.arange(min(block, pts.shape[0]), device=self.device)
        for lo in range(0, pts.shape[0], block):
            here = pts[lo:lo + block]
            lam = inverse @ (here[None] - corner[:, :1]).mT        # (nc, 3, nb)
            best = torch.minimum(lam.amin(dim=1), 1.0 - lam.sum(dim=1)).argmax(dim=0)
            cells[lo:lo + block] = best
            xi[lo:lo + block] = lam[best, :, index[:here.shape[0]]]

        xi, distance = self.refine_local(pts, cells, self.clamp_reference(xi))
        self._check_location(distance, tolerance, outside)
        return cells, xi

    #: Split of a quadratic tetrahedron into eight: one per corner, then the
    #: octahedron cut along the diagonal between midpoints of (0,1) and (2,3).
    SUBDIVISION = ((0, 4, 5, 6), (4, 1, 7, 8), (5, 7, 2, 9), (6, 8, 9, 3),
                   (4, 5, 6, 9), (4, 5, 9, 7), (4, 9, 6, 8), (4, 7, 9, 8))
    #: ... and the four a quadratic triangle splits into.
    FACE_SUBDIVISION = ((0, 3, 4), (3, 1, 5), (4, 5, 2), (3, 5, 4))

    def refine(self) -> "TetMesh":
        """Split every cell into eight (red refinement), leaving the boundary exact.

        Each boundary facet becomes four coplanar facets, so unlike remeshing
        the surface and its normals are unchanged.
        """
        quadratic = self.promote()
        pick = lambda table: torch.as_tensor(table, dtype=torch.long,
                                             device=self.device)
        mesh = type(self)(quadratic.points,
                          quadratic.cells[:, pick(self.SUBDIVISION)].reshape(-1, 4),
                          1, self.device, self.dtype)
        mesh.node_sets = dict(quadratic.node_sets)
        for name, faces in quadratic.face_sets.items():
            mesh.add_face_set(FaceSet(
                name, faces.connectivity[:, pick(self.FACE_SUBDIVISION)]
                .reshape(-1, 3).contiguous(), 1))
        return mesh

    def linear_cells(self) -> np.ndarray:
        """Split every order-``p`` tetrahedron into ``p ** 3`` 4-node cells, for VTK."""
        cells = self.cells.detach().cpu().numpy()
        if self.order == 1:
            return cells
        return cells[:, np.array(self.SUBDIVISION, dtype=np.int64)].reshape(-1, 4)


class StructuredBoxMesh(HexMesh):
    """A structured order-``p`` hexahedral mesh of an axis-aligned box.

    Point location is closed-form.  The six sides are registered as face and
    node sets ``"x-"``, ``"x+"``, ``"y-"``, ``"y+"``, ``"z-"``, ``"z+"``.
    """

    def __init__(
        self,
        origin: Sequence[float],
        lengths: Sequence[float],
        divisions: Sequence[int],
        order: int = 2,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        origin = tuple(float(v) for v in origin)
        lengths = tuple(float(v) for v in lengths)
        divisions = tuple(int(v) for v in divisions)
        if len(origin) != 3 or len(lengths) != 3 or len(divisions) != 3:
            raise ValueError("origin, lengths and divisions must each have 3 entries")
        if min(divisions) < 1:
            raise ValueError(f"divisions must be >= 1, got {divisions}")
        if order < 1:
            raise ValueError(f"order must be >= 1, got {order}")

        p = int(order)
        nx, ny, nz = divisions
        shape = (p * nx + 1, p * ny + 1, p * nz + 1)

        device = as_device(device)

        # Nodes lexicographic in (i, j, k), k fastest.
        axes = [
            torch.linspace(origin[d], origin[d] + lengths[d], shape[d],
                           dtype=dtype, device=device)
            for d in range(3)
        ]
        grid = torch.meshgrid(*axes, indexing="ij")
        points = torch.stack([g.reshape(-1) for g in grid], dim=1)

        node_id = torch.arange(points.shape[0], device=device).reshape(shape)
        ex = torch.arange(nx, device=device)
        ey = torch.arange(ny, device=device)
        ez = torch.arange(nz, device=device)
        off = torch.arange(p + 1, device=device)

        i = (p * ex[:, None, None, None, None, None] + off[None, None, None, :, None, None])
        j = (p * ey[None, :, None, None, None, None] + off[None, None, None, None, :, None])
        k = (p * ez[None, None, :, None, None, None] + off[None, None, None, None, None, :])
        cells = node_id[i, j, k].reshape(nx * ny * nz, (p + 1) ** 3)

        super().__init__(points, cells, order=p, device=device, dtype=dtype)

        self.origin = origin
        self.lengths = lengths
        self.divisions = divisions
        self.node_shape = shape

        self._register_sides()

    def _register_sides(self) -> None:
        nx, ny, nz = self.divisions
        ex, ey, ez = torch.meshgrid(
            torch.arange(nx, device=self.device),
            torch.arange(ny, device=self.device),
            torch.arange(nz, device=self.device),
            indexing="ij",
        )
        cell_id = (ex * ny + ey) * nz + ez

        selectors = {
            "x-": cell_id[0, :, :], "x+": cell_id[-1, :, :],
            "y-": cell_id[:, 0, :], "y+": cell_id[:, -1, :],
            "z-": cell_id[:, :, 0], "z+": cell_id[:, :, -1],
        }
        for name, ids in selectors.items():
            fs = self.faces_of_cells(name, ids.reshape(-1), name)
            self.add_face_set(fs)
            self.add_node_set(name, fs.nodes())

    def locate(self, points: torch.Tensor, tolerance: float = 1e-8,
               outside: str = "raise") -> Tuple[torch.Tensor, torch.Tensor]:
        """Locate physical ``points``; returns ``(cell_ids, xi)``, ``xi`` in ``[-1, 1]^3``.

        Points beyond ``tolerance`` outside the box raise unless ``outside='clamp'``.
        """
        pts = self._probe_points(points, tolerance, outside)
        div = torch.tensor(self.divisions, dtype=self.dtype, device=self.device)
        org = torch.tensor(self.origin, dtype=self.dtype, device=self.device)
        lng = torch.tensor(self.lengths, dtype=self.dtype, device=self.device)

        # Position in element units, t in [0, n_elem] per direction.
        t = (pts - org) / lng * div
        t = t.clamp(torch.zeros_like(div), div)
        distance = (org + t/div*lng - pts).norm(dim=-1)
        self._check_location(distance, tolerance, outside)

        idx = t.floor().clamp(max=div - 1).to(torch.long)
        local = t - idx.to(self.dtype)  # in [0, 1]
        xi = 2.0 * local - 1.0

        nx, ny, nz = self.divisions
        cell_ids = (idx[:, 0] * ny + idx[:, 1]) * nz + idx[:, 2]
        return cell_ids, xi


class TruncatedEllipsoidMesh(HexMesh):
    r"""A truncated-ellipsoid ventricle, as in problems 2 and 3 of Land et al. (2015).

    Parametrised by ``(t, s, v)``: ``t`` transmural (0 endo, 1 epi), ``s`` from
    apex (0) to base (1), ``v`` periodic about the long axis.  With radii linear
    through the wall,

    .. math::

        x = r_s \sin u \cos v, \quad y = r_s \sin u \sin v, \quad z = r_l \cos u

    where ``u = -pi + s (u_base(t) + pi)`` and
    ``u_base(t) = -arccos(z_base / r_l(t))``, so the base is exactly planar.
    The seam at ``v = +-pi`` shares nodes and the apex is one node per ``t``
    (hexahedra with a collapsed edge).  Registers ``"endo"``, ``"epi"``, ``"base"``.
    """

    def __init__(
        self,
        divisions: Sequence[int] = (1, 8, 16),
        order: int = 2,
        endo: Tuple[float, float] = (7.0, 17.0),
        epi: Tuple[float, float] = (10.0, 20.0),
        base_z: float = 5.0,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        nt, nu, nv = (int(v) for v in divisions)
        if min(nt, nu) < 1 or nv < 3:
            raise ValueError(f"divisions must be >= (1, 1, 3), got {tuple(divisions)}")
        for name, radii in (("endo", endo), ("epi", epi)):
            if len(radii) != 2 or not all(np.isfinite(r) and r > 0 for r in radii):
                raise ValueError(f"{name} radii must be two finite positive "
                                 f"numbers, got {tuple(radii)}")
        if not (epi[0] > endo[0] and epi[1] > endo[1]):
            raise ValueError(f"the epicardium must enclose the endocardium, got "
                             f"endo={tuple(endo)}, epi={tuple(epi)}")
        if not np.isfinite(base_z):
            raise ValueError(f"base_z must be finite, got {base_z}")
        # arccos needs the base plane to cut both ellipsoids.
        if not (-endo[1] < base_z < endo[1] and -epi[1] < base_z < epi[1]):
            raise ValueError(f"the base plane z={base_z} must lie strictly inside "
                             f"both ellipsoids (|z| < {min(endo[1], epi[1])})")
        p = int(order)
        device = as_device(device)

        n1, n2, n3 = p*nt + 1, p*nu + 1, p*nv + 1
        t = torch.linspace(0., 1., n1, dtype=dtype, device=device)
        s_ = torch.linspace(0., 1., n2, dtype=dtype, device=device)
        # v runs +pi -> -pi so (t, s, v) is right-handed and cells not inverted.
        v = torch.linspace(torch.pi, -torch.pi, n3, dtype=dtype, device=device)

        rs = endo[0] + t*(epi[0] - endo[0])
        rl = endo[1] + t*(epi[1] - endo[1])
        u_base = -torch.arccos(base_z/rl)
        u = -torch.pi + s_[None, :]*(u_base[:, None] + torch.pi)      # (n1, n2)

        ring = rs[:, None]*torch.sin(u)                               # (n1, n2)
        points = torch.stack([
            ring[:, :, None]*torch.cos(v)[None, None, :],
            ring[:, :, None]*torch.sin(v)[None, None, :],
            (rl[:, None]*torch.cos(u))[:, :, None].expand(n1, n2, n3),
        ], dim=-1).reshape(-1, 3)

        ids = torch.arange(n1*n2*n3, device=device).reshape(n1, n2, n3)
        ids[:, :, -1] = ids[:, :, 0]              # close the circumferential seam
        ids[:, 0, :] = ids[:, 0, :1]              # collapse the apex to one node
        keep, inverse = torch.unique(ids.reshape(-1), return_inverse=True)
        points = points[keep]
        ids = inverse.reshape(n1, n2, n3)

        off = torch.arange(p + 1, device=device)
        i = p*torch.arange(nt, device=device)[:, None, None, None, None, None] + off[None, None, None, :, None, None]
        j = p*torch.arange(nu, device=device)[None, :, None, None, None, None] + off[None, None, None, None, :, None]
        k = p*torch.arange(nv, device=device)[None, None, :, None, None, None] + off[None, None, None, None, None, :]
        cells = ids[i, j, k].reshape(nt*nu*nv, (p + 1)**3)

        super().__init__(points, cells, order=p, device=device, dtype=dtype)

        self.divisions = (nt, nu, nv)
        self.endo, self.epi, self.base_z = tuple(endo), tuple(epi), float(base_z)

        cell_id = torch.arange(nt*nu*nv, device=device).reshape(nt, nu, nv)
        for name, ids_, face in (("endo", cell_id[0], "x-"), ("epi", cell_id[-1], "x+"),
                                 ("base", cell_id[:, -1], "y+")):
            fs = self.faces_of_cells(name, ids_.reshape(-1), face)
            self.add_face_set(fs)
            self.add_node_set(name, fs.nodes())

    def radii(self, t) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(rs, rl)`` at transmural position ``t``."""
        t = torch.as_tensor(t, dtype=self.dtype, device=self.device)
        return (self.endo[0] + t*(self.epi[0] - self.endo[0]),
                self.endo[1] + t*(self.epi[1] - self.endo[1]))

    def points_at(self, t, s, v) -> torch.Tensor:
        """Undeformed coordinates at parametric ``(t, s, v)``, shape ``(n, 3)``."""
        t, s, v = (torch.as_tensor(a, dtype=self.dtype, device=self.device)
                   for a in torch.broadcast_tensors(
                       *[torch.as_tensor(a, dtype=self.dtype, device=self.device)
                         for a in (t, s, v)]))
        rs, rl = self.radii(t)
        u = -torch.pi + s*(-torch.arccos(self.base_z/rl) + torch.pi)
        return torch.stack([rs*torch.sin(u)*torch.cos(v),
                            rs*torch.sin(u)*torch.sin(v),
                            rl*torch.cos(u)], dim=-1)

    def locate_parametric(self, t, s, v) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cell indices and reference coordinates for parametric ``(t, s, v)``, exactly."""
        t, s, v = torch.broadcast_tensors(
            *[torch.as_tensor(a, dtype=self.dtype, device=self.device)
              for a in (t, s, v)])
        nt, nu, nv = self.divisions
        t, s = t.reshape(-1), s.reshape(-1)
        if not all(bool(torch.isfinite(a).all()) for a in (t, s, v)):
            raise ValueError("parametric coordinates must be finite")
        for name, a in (("t", t), ("s", s)):
            if bool(((a < -1e-12) | (a > 1 + 1e-12)).any()):
                raise ValueError(f"{name} must lie in [0, 1]; got "
                                 f"[{float(a.min())}, {float(a.max())}]")
        # v is periodic: wrap, do not clamp.
        angle = torch.remainder((torch.pi - v.reshape(-1))/(2*torch.pi)*nv, nv)
        fracs = torch.stack([t.clamp(0., 1.)*nt, s.clamp(0., 1.)*nu, angle], dim=1)
        counts = torch.tensor([nt, nu, nv], dtype=self.dtype, device=self.device)
        index = fracs.floor().clamp(max=counts - 1).to(torch.long)
        xi = 2.0*(fracs - index.to(self.dtype)) - 1.0
        return (index[:, 0]*nu + index[:, 1])*nv + index[:, 2], xi

    def interpolate_at(self, nodal_field: torch.Tensor, t, s, v) -> torch.Tensor:
        """Evaluate a nodal field at parametric ``(t, s, v)``."""
        return self.interpolate_local(nodal_field, *self.locate_parametric(t, s, v))

    def to_parametric(self, points: torch.Tensor, iterations: int = 60):
        """Convert Cartesian points to ``(t, s, v)``.

        ``t`` solves the monotone ``(r/rs(t))^2 + (z/rl(t))^2 = 1`` by bisection;
        ``v`` and ``s`` are closed form.
        """
        q = torch.as_tensor(points, dtype=self.dtype, device=self.device).reshape(-1, 3)
        r = q[:, :2].norm(dim=1)
        # x = rs sin(u) cos(v) with sin(u) <= 0: the geometric azimuth is v + pi.
        v = torch.atan2(q[:, 1], q[:, 0]) - torch.pi

        lo = torch.zeros_like(r)
        hi = torch.ones_like(r)
        for _ in range(iterations):
            mid = 0.5*(lo + hi)
            rs, rl = self.radii(mid)
            outside = (r/rs)**2 + (q[:, 2]/rl)**2 > 1.0
            lo = torch.where(outside, mid, lo)
            hi = torch.where(outside, hi, mid)
        t = 0.5*(lo + hi)

        rs, rl = self.radii(t)
        u = -torch.atan2(r/rs, q[:, 2]/rl)                  # in [-pi, 0]
        s = (u + torch.pi)/(-torch.arccos(self.base_z/rl) + torch.pi)
        return t, s.clamp(0.0, 1.0), v

    def locate(self, points: torch.Tensor, tolerance: float = 1e-8,
               outside: str = "raise"):
        """Cell and reference coordinates of Cartesian ``points``.

        The analytic inverse of the ideal ellipsoid is Newton-corrected on the
        element geometry, trying neighbouring cells where it misses.
        ``outside='clamp'`` accepts the best local projection found, not
        necessarily the nearest boundary point.
        """
        points = self._probe_points(points, tolerance, outside)
        cells, xi = self.locate_parametric(*self.to_parametric(points))
        xi, distance = self.refine_local(points, cells, xi, tolerance=tolerance)
        if bool((distance > tolerance).any()):
            cells, xi, distance = self._locate_neighbors(
                points, cells, xi, distance, tolerance)
        self._check_location(distance, tolerance, outside)
        return cells, xi


#: Local vertices of the face opposite each tetrahedron vertex (unoriented).
_TET_FACES = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))


def read_carp(base, scale=1e-3, device=None, dtype=torch.float64):
    """``(mesh, tags, fibres, sheets)`` of the .pts/.elem/.lon mesh ``base``.

    ``base`` has no extension.  Points are multiplied by ``scale`` (micrometres
    to millimetres by default) and tetrahedra made positively oriented.
    ``tags`` are per-tetrahedron region tags; ``fibres``/``sheets`` are
    per-element directions, None if absent.
    """
    device = as_device(device)
    points = torch.as_tensor(_table(f"{base}.pts") * scale, dtype=dtype, device=device)
    elements = _frame(f"{base}.elem", columns=range(6))
    if not (elements[0] == "Tt").all():
        raise ValueError(f"{base}.elem: only tetrahedra ('Tt') are supported")
    cells = torch.as_tensor(elements[[1, 2, 3, 4]].to_numpy(), device=device)
    tags = torch.as_tensor(elements[5].to_numpy(), device=device)
    inverted = torch.linalg.det(points[cells[:, 1:]] - points[cells[:, :1]]) < 0
    cells[inverted] = cells[inverted][:, [0, 2, 1, 3]]
    mesh = TetMesh(points, cells, 1, device, dtype)

    fibres = sheets = None
    if Path(f"{base}.lon").exists():
        directions = torch.as_tensor(_table(f"{base}.lon"), dtype=dtype, device=device)
        fibres = directions[:, :3].contiguous()
        if directions.shape[1] == 6:
            sheets = directions[:, 3:].contiguous()
    return mesh, tags, fibres, sheets


def write_carp(base, points, cells, tags=None, fibres=None, sheets=None, scale=1e-3):
    """Write ``base.pts``, ``base.elem`` and, given fibres, ``base.lon``; returns ``base``.

    Inverse of :func:`read_carp`: points are divided by ``scale``; ``tags`` default to 0.
    """
    points, cells = _numpy(points) / scale, _numpy(cells)
    tags = np.zeros(len(cells), dtype=np.int64) if tags is None else _numpy(tags)
    if sheets is not None and fibres is None:
        raise ValueError("sheets need fibres")
    directions = [_numpy(d) for d in (fibres, sheets) if d is not None]
    if any(len(values) != len(cells) for values in (tags, *directions)):
        raise ValueError("tags, fibres and sheets need one row per element")

    import pandas as pd
    _write(f"{base}.pts", len(points), pd.DataFrame(points))
    elements = pd.DataFrame(cells)
    elements.insert(0, "type", "Tt")
    elements["tag"] = tags
    _write(f"{base}.elem", len(cells), elements)
    if directions:
        _write(f"{base}.lon", len(directions), pd.DataFrame(np.hstack(directions)))
    return Path(base)


def read_points(path, scale=1e-3, device=None, dtype=torch.float64):
    """``(n_points, 3)`` coordinates of a ``.pts`` file, times ``scale``."""
    return torch.as_tensor(_table(path) * scale, dtype=dtype, device=as_device(device))


def read_surface(path, device=None):
    """``(n_triangles, 3)`` vertex indices of a ``.surf`` file."""
    return torch.as_tensor(_table(path, columns=(1, 2, 3)), device=as_device(device))


def read_element_data(path, device=None, dtype=torch.float64):
    """One value per line of a ``.dat`` data file, e.g. a per-element scale."""
    values = _table(path, skip=0)
    values = values[:, 0] if values.shape[1] == 1 else values
    return torch.as_tensor(values, dtype=dtype, device=as_device(device))


def add_surface(mesh, name, triangles):
    """Register ``triangles`` as face set ``name``, facing out of the tissue.

    Each triangle must be a tetrahedron face (on an endocardium it then faces
    into the cavity).  Returns the owning tetrahedron of each triangle.
    """
    cells = mesh.cells
    triangles = torch.as_tensor(triangles, dtype=torch.long, device=cells.device)
    faces = _face_key(mesh, _tet_faces(cells)).reshape(-1)
    order = faces.argsort()
    wanted = _face_key(mesh, triangles)
    position = torch.searchsorted(faces[order], wanted).clamp(max=len(order) - 1)
    face = order[position]
    if not bool((faces[face] == wanted).all()):
        raise ValueError(f"{name}: a triangle is not a face of the mesh")
    owner = face // 4
    triangles = _facing_out(mesh.points, triangles, cells.reshape(-1)[face])
    mesh.add_face_set(FaceSet(name, triangles, 1))
    return owner


def boundary_faces(mesh):
    """``(n_faces, 3)`` outer surface of ``mesh``: faces of one tetrahedron only, facing out."""
    cells = mesh.cells
    faces = _tet_faces(cells).reshape(-1, 3)
    _, inverse, counts = torch.unique(_face_key(mesh, faces), return_inverse=True,
                                      return_counts=True)
    once = counts[inverse] == 1
    return _facing_out(mesh.points, faces[once], cells.reshape(-1)[once])


def is_closed_surface(triangles):
    """Whether a triangle surface is closed and consistently oriented.

    Every directed edge must be matched by its reverse equally often; this
    admits a surface touching itself along an edge, but not holes or flips.
    """
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    forward, forward_uses = torch.unique(edges, dim=0, return_counts=True)
    backward, backward_uses = torch.unique(edges.flip(1), dim=0, return_counts=True)
    return bool(torch.equal(forward, backward) and torch.equal(forward_uses, backward_uses))


def enclosed_volume(points, triangles, *, check_closed=True):
    """Volume ``|sum a . (b x c)| / 6`` inside a closed, oriented triangle surface.

    Raises unless :func:`is_closed_surface`, a check ``check_closed=False`` skips.
    """
    if check_closed and not is_closed_surface(triangles):
        raise ValueError("the surface is not closed and consistently oriented")
    a, b, c = (points[triangles[:, i]] for i in range(3))
    return abs(float((a * torch.linalg.cross(b, c)).sum())) / 6.0


def _tet_faces(cells):
    """``(n_cells, 4, 3)``: face ``i`` of each tetrahedron, opposite its vertex ``i``."""
    return cells[:, torch.tensor(_TET_FACES, device=cells.device)]


def _face_key(mesh, faces):
    """One integer per face, the same whatever the order of its vertices."""
    n = mesh.n_points
    if n ** 3 >= 2 ** 63:
        raise ValueError("too many points for a 64-bit face key")
    s = faces.sort(dim=-1).values
    return (s[..., 0] * n + s[..., 1]) * n + s[..., 2]


def _facing_out(points, triangles, opposite):
    """``triangles`` flipped where they face ``opposite`` (the fourth vertex)."""
    a, b, c = (points[triangles[:, i]] for i in range(3))
    inward = (torch.linalg.cross(b - a, c - a) * (points[opposite] - a)).sum(-1) > 0
    triangles = triangles.clone()
    triangles[inward] = triangles[inward][:, [0, 2, 1]]
    return triangles


def _frame(path, columns=None, skip=1):
    """The whitespace-separated rows of a mesh text file, after ``skip`` lines."""
    import pandas as pd
    return pd.read_csv(path, sep=r"\s+", header=None, skiprows=skip,
                       usecols=None if columns is None else list(columns))


def _table(path, columns=None, skip=1):
    """The same, as an array, for files of numbers only."""
    return _frame(path, columns, skip).to_numpy()


def _write(path, header, frame):
    """A mesh text file: the ``header`` line, then one row per line."""
    with open(path, "w") as f:
        f.write(f"{header}\n")
        frame.to_csv(f, sep=" ", header=False, index=False, float_format="%.10g")


def _numpy(values):
    """A NumPy array of ``values``, from the host if they are a tensor."""
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def _self_test() -> None:  # pragma: no cover - developer sanity check
    """Check face orientation: outward normals of the reference box."""
    from torchcor.mechanics.elements import LagrangeQuad

    for order in (1, 2, 3):
        mesh = StructuredBoxMesh((0.0, 0.0, 0.0), (2.0, 3.0, 4.0), (2, 2, 2), order=order)
        expected = {
            "x-": (0, -1.0), "x+": (0, 1.0),
            "y-": (1, -1.0), "y+": (1, 1.0),
            "z-": (2, -1.0), "z+": (2, 1.0),
        }
        quad = LagrangeQuad(order, dtype=mesh.dtype, device=mesh.device)
        for name, (axis, sign) in expected.items():
            fs = mesh.face_set(name)
            xf = mesh.points[fs.connectivity]
            g1 = torch.einsum("fai,qa->fqi", xf, quad.dN[..., 0])
            g2 = torch.einsum("fai,qa->fqi", xf, quad.dN[..., 1])
            nrm = torch.cross(g1, g2, dim=-1)
            nrm = nrm / nrm.norm(dim=-1, keepdim=True)
            ref = torch.zeros(3, dtype=mesh.dtype)
            ref[axis] = sign
            err = (nrm - ref).abs().max().item()
            assert err < 1e-12, f"order {order} face {name}: normal error {err}"
        print(f"order {order}: face orientation OK, {mesh.n_cells} cells, "
              f"{mesh.n_points} nodes")


if __name__ == "__main__":  # pragma: no cover
    _self_test()
