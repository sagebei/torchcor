"""Global assembly for :mod:`torchcor.mechanics`.

:class:`SparseAssembler` owns the fixed CSR pattern; assembly is one
scatter-add into its value array.  :class:`FiniteStrainProblem` evaluates
``R(u) = f_int(u) - f_ext(u)`` and its consistent tangent with batched
``einsum`` kernels over element chunks (the chunk loop only bounds memory).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from torchcor.mechanics import algebra

from torchcor.mechanics.boundary import (
    DirichletBC, DirichletConstraints, FollowerPressure, RobinBC,
)
from torchcor.mechanics.material import (
    AugmentedLagrangian, HyperelasticMaterial, MaterialAxes, OrientedMaterial,
)
from torchcor.mechanics.elements import LagrangeHex
from torchcor.mechanics.mesh import Mesh

@dataclass
class AssemblyInfo:
    """Scalar diagnostics of one assembly, held on device; :meth:`resolve` fetches
    them, plus any extra device scalars, in a single host transfer."""

    min_jacobian: torch.Tensor
    internal_norm: torch.Tensor
    external_norm: torch.Tensor
    residual_norm: torch.Tensor

    def resolve(self, *extra: torch.Tensor) -> Dict[str, float]:
        """One host transfer; extra values come back under ``"extra"``."""
        values = torch.stack([self.min_jacobian, self.internal_norm,
                              self.external_norm, self.residual_norm,
                              *extra]).tolist()
        info = {"min_J": values[0], "fint_norm": values[1],
                "fext_norm": values[2], "residual_norm": values[3]}
        if extra:
            info["extra"] = values[4:]
        return info


class SparseAssembler:
    """Fixed-pattern CSR assembler for one or more connectivity blocks.

    Parameters
    ----------
    n_dofs:
        Global number of dofs, three per node.
    connectivities:
        One ``(n_blocks, n_nodes)`` node table per contribution (volume
        elements, then faces); ``scatter(i)`` is the map of the ``i``-th.
    """

    def __init__(self, n_dofs: int, connectivities: Sequence[torch.Tensor],
                 device: torch.device) -> None:
        self.n_dofs = int(n_dofs)
        self.device = device
        if self.n_dofs % 3:
            raise ValueError("n_dofs must be three displacement components per node")
        n_nodes = self.n_dofs // 3
        tables = [torch.as_tensor(c, dtype=torch.long, device=device) for c in connectivities]
        comps = torch.arange(3, device=device)
        self.element_dofs: List[torch.Tensor] = [
            (3 * c[:, :, None] + comps).reshape(c.shape[0], -1).contiguous() for c in tables]

        # Pattern on node pairs: each coupled pair is a full 3x3 block and a
        # node's three rows share its neighbour list.  Pair ``p`` (row ``a``,
        # neighbour ``b`` at ``rank``) holds ``(3a+i, 3b+j)`` at
        # ``base[p] + i stride[p] + j``, in standard CSR order.
        keys = torch.cat([(c[:, :, None] * n_nodes + c[:, None, :]).reshape(-1)
                          for c in tables])
        keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        node_row = torch.div(keys, n_nodes, rounding_mode="floor")
        node_col = keys - node_row * n_nodes
        degree = torch.bincount(node_row, minlength=n_nodes)
        first = torch.cumsum(degree, 0) - degree               # first pair of each node row
        rank = torch.arange(keys.numel(), device=device) - first[node_row]
        self._pairs = keys                                     # for the transpose
        self._base = 9 * first[node_row] + 3 * rank
        self._stride = 3 * degree[node_row]
        self.nnz = 9 * int(keys.numel())
        # int32 positions halve the scatter maps (one per element-matrix entry).
        self._index_dtype = torch.int32 if self.nnz < 2 ** 31 else torch.long

        dof_degree = (3 * degree).repeat_interleave(3)          # entries in each dof row
        self.crow_indices = torch.cat([torch.zeros(1, dtype=torch.long, device=device),
                                       torch.cumsum(dof_degree, 0)])
        # Column of every entry: row (a, i) lists 3b + j over a's pairs, for each i.
        offset = (torch.arange(self.nnz, device=device)
                  - self.crow_indices[:-1].repeat_interleave(dof_degree))
        offset += (3 * first).repeat_interleave(3).repeat_interleave(dof_degree)
        self.cols = (3 * node_col[:, None] + comps).reshape(-1)[offset]
        del offset

        self.scatter_maps: List[torch.Tensor] = []
        done = 0
        for c in tables:
            k = c.shape[1]
            pairs = inverse[done:done + c.shape[0] * k * k].view(-1, k, k)
            done += pairs.numel()
            self.scatter_maps.append(self._scatter_map(pairs))
        del inverse

        # The diagonal 3x3 nodal blocks, for block Jacobi and the diagonal.
        diagonal = torch.nonzero(node_row == node_col, as_tuple=False).reshape(-1)
        block = (self._base[diagonal, None, None] + comps[:, None] * self._stride[diagonal, None, None]
                 + comps)                                       # (nodes, i, j)
        self._blk_pos = block.reshape(-1)
        self._blk_node = node_row[diagonal].repeat_interleave(9)
        self._blk_i = comps.repeat_interleave(3).repeat(diagonal.numel())
        self._blk_j = comps.repeat(3 * diagonal.numel())
        self._diag_pos = block.diagonal(dim1=1, dim2=2).reshape(-1)
        self._diag_rows = (3 * node_row[diagonal, None] + comps).reshape(-1)
        self._transpose_perm: Optional[torch.Tensor] = None
        self._constraint_ready = False

    def _scatter_map(self, pairs: torch.Tensor, chunk: int = 1 << 18) -> torch.Tensor:
        """Positions of the entries of ``(m, k, k)`` element node-pair tables, in
        local-matrix order (node s, component i, node t, component j)."""
        m, k = pairs.shape[0], pairs.shape[1]
        comps = torch.arange(3, device=self.device)
        out = torch.empty(m, k, 3, k, 3, dtype=self._index_dtype, device=self.device)
        for s0 in range(0, m, chunk):
            p = pairs[s0:s0 + chunk]
            out[s0:s0 + chunk] = (self._base[p][:, :, None, :, None]
                                  + comps[:, None, None] * self._stride[p][:, :, None, :, None]
                                  + comps)
        return out.reshape(-1)

    @property
    def rows(self) -> torch.Tensor:
        """Row of every stored entry; built on demand, it is the size of the matrix."""
        return torch.repeat_interleave(
            torch.arange(self.n_dofs, device=self.device),
            self.crow_indices[1:] - self.crow_indices[:-1])

    def scatter(self, index: int) -> torch.Tensor:
        return self.scatter_maps[index]

    def new_values(self, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(self.nnz, dtype=dtype, device=self.device)

    def accumulate(self, values: torch.Tensor, block: int,
                   local: torch.Tensor) -> torch.Tensor:
        """Scatter-add local matrices ``(n_blocks, nd, nd)`` into ``values``."""
        values.index_add_(0, self.scatter_maps[block], local.reshape(-1))
        return values

    def to_csr(self, values: torch.Tensor) -> torch.Tensor:
        return torch.sparse_csr_tensor(
            self.crow_indices, self.cols, values,
            size=(self.n_dofs, self.n_dofs), check_invariants=False)

    def set_constrained(self, constrained: torch.Tensor) -> None:
        """Register the constrained-dof mask used by :meth:`apply_constraints`."""
        self._off_mask = constrained[self.rows] | constrained[self.cols]
        self._diag_constrained = self._diag_pos[constrained[self._diag_rows]]
        self._constraint_ready = True

    def apply_constraints(self, values: torch.Tensor) -> torch.Tensor:
        """Zero constrained rows/columns, 1 on their diagonal; in place, no host sync."""
        if not self._constraint_ready:
            raise RuntimeError("call set_constrained() before apply_constraints()")
        values.masked_fill_(self._off_mask, 0.0)
        values[self._diag_constrained] = 1.0
        return values

    @property
    def transpose_perm(self) -> torch.Tensor:
        """Permutation ``P`` with ``values[P]`` the value array of ``A^T``.

        Needs a structurally symmetric pattern; built once by binary search
        over node pairs.  Entry ``(3a+i, 3b+j)`` of pair ``(a, b)`` maps to
        ``(3b+j, 3a+i)`` of pair ``(b, a)``.
        """
        if self._transpose_perm is None:
            n_nodes = self.n_dofs // 3
            row = torch.div(self._pairs, n_nodes, rounding_mode="floor")
            swapped = (self._pairs - row * n_nodes) * n_nodes + row
            partner = torch.searchsorted(self._pairs, swapped)
            if not bool((self._pairs[partner.clamp_max(self._pairs.numel() - 1)]
                         == swapped).all()):
                raise RuntimeError("sparsity pattern is not structurally symmetric")
            comps = torch.arange(3, device=self.device)
            i, j = comps[:, None], comps[None, :]
            here = (self._base[:, None, None] + i * self._stride[:, None, None] + j).reshape(-1)
            there = (self._base[partner, None, None] + j * self._stride[partner, None, None]
                     + i).reshape(-1)
            perm = torch.empty(self.nnz, dtype=self._index_dtype, device=self.device)
            perm[here] = there.to(self._index_dtype)
            self._transpose_perm = perm
        return self._transpose_perm

    def diagonal(self, values: torch.Tensor) -> torch.Tensor:
        d = torch.zeros(self.n_dofs, dtype=values.dtype, device=self.device)
        d[self._diag_rows] = values[self._diag_pos]
        return d

    def nodal_blocks(self, values: torch.Tensor) -> torch.Tensor:
        """Extract the ``(n_nodes, 3, 3)`` diagonal nodal blocks."""
        n_nodes = self.n_dofs // 3
        B = torch.zeros(n_nodes, 3, 3, dtype=values.dtype, device=self.device)
        B[self._blk_node, self._blk_i, self._blk_j] = values[self._blk_pos]
        return B


def volume_quadrature_order(order: int, element=LagrangeHex) -> int:
    """Gauss points per axis for the volume terms of an order-``order`` cell; public
    so callers sampling the same points (e.g. a fibre field) agree with assembly."""
    return element.volume_quadrature(int(order))


class FiniteStrainProblem:
    """Total-Lagrangian quasi-static finite-strain problem.

    Assembles ``R(u) = f_int(u) - f_ext(u)`` and its consistent tangent.
    Incompressibility uses a mixed pressure space of complete degree p-1 on the
    material's quadrature rule, eliminated locally, with augmented-Lagrangian
    multiplier updates.

    Parameters
    ----------
    mesh, material:
        Mesh (fixes element family and order); constitutive law in fibre axes.
    axes:
        Fibre frame; ``None`` means the global axes (no rotation).
    bulk_modulus:
        Augmented-Lagrangian penalty ``kappa``; affects conditioning, not the
        converged answer.  ``None`` leaves incompressibility to the material.
    dirichlet, pressures, robin:
        Prescribed displacements, follower pressures, Robin supports.
    chunk_size:
        Elements per batched kernel; caps peak memory.
    tangent_dtype:
        Optional precision of the whole tangent branch (material tangent, frame
        rotation, element contraction), run on a copy of the material refreshed
        at every evaluation.  Stress, residual and CSR values keep the mesh
        dtype, so float32 on a float64 mesh gives an approximate Newton tangent
        against an exact force balance; element stiffnesses stay in it until
        they are added to the CSR values.  ``None`` uses the mesh dtype.
    compile:
        ``torch.compile`` the element kernel and run it on equal batches of at
        most ``COMPILED_BATCH_ENTRIES`` element-stiffness entries (``chunk_size``
        unused): several times faster on large meshes, at the cost of a one-off
        compilation per batch.
    """

    COMPILED_BATCH_ENTRIES = 1 << 27     # 0.5 GiB of float32 element stiffness per batch

    def __init__(
        self,
        mesh: Mesh,
        material: HyperelasticMaterial,
        axes: Optional[MaterialAxes] = None,
        bulk_modulus: Optional[float] = 1.0e2,
        dirichlet: Sequence[DirichletBC] = (),
        pressures: Sequence[FollowerPressure] = (),
        robin: Sequence[RobinBC] = (),
        density: float = 0.0,
        viscosity: float = 0.0,
        chunk_size: int = 2048,
        bc_atol: float = 1e-12,
        quadrature_order: Optional[int] = None,
        surface_quadrature_order: Optional[int] = None,
        quadrature_rule=None,
        tangent_dtype: Optional[torch.dtype] = None,
        compile: bool = False,
    ) -> None:
        self.mesh = mesh
        self.material = material
        self.chunk_size = int(chunk_size)
        self.bc_atol = float(bc_atol)
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")

        if not mesh.dtype.is_floating_point:
            raise TypeError(f"mesh dtype must be a floating type, got {mesh.dtype}")

        # Move boundary data to the mesh device once, not on every assembly.
        self.dirichlet = list(dirichlet)
        on_device = lambda bc: (bc if bc.face_set.connectivity.device == mesh.device
                                else replace(bc, face_set=bc.face_set.to(mesh.device)))
        self.pressures = [on_device(bc) for bc in pressures]
        self.robin = [on_device(bc) for bc in robin]
        self.suspended = set()               # names of Robin supports switched off
        self.density = float(density)
        self.viscosity = float(viscosity)

        self.dtype = mesh.dtype
        if tangent_dtype not in (None, torch.float32, torch.float64):
            raise ValueError("tangent_dtype must be None, torch.float32 or torch.float64")
        self.tangent_dtype = tangent_dtype
        self.compile = bool(compile)
        self._compiled_elements = None
        self._tangent_oriented = None
        self.device = mesh.device
        self.n_dofs = mesh.n_dofs

        order = mesh.order
        n_gauss = (volume_quadrature_order(order, mesh.cell_element)
                   if quadrature_order is None else int(quadrature_order))
        if n_gauss < order + 1:
            raise ValueError("quadrature_order must be at least mesh.order + 1")
        self.elem_full = mesh.cell_element(order, n_gauss, self.dtype, self.device,
                                           rule=quadrature_rule)
        faces = (mesh.face_element.surface_quadrature(order)
                 if surface_quadrature_order is None else int(surface_quadrature_order))
        self.face_elem = mesh.face_element(order, faces, self.dtype, self.device)

        self.X = mesh.points
        self.cells = mesh.cells

        self.dNdX_full, self.w_full = self._reference_geometry(self.elem_full)

        self.oriented = OrientedMaterial(
            material, axes, self.dtype, self.device,
            batch_shape=(mesh.n_cells, self.elem_full.N.shape[0]),
            reference_points=(algebra.einsum("qa,eai->eqi", self.elem_full.N, self.X[self.cells])
                              if axes is not None and any(callable(v) for v in
                                  (axes.f, axes.s, axes.n)) else None))
        self.volumetric = None if bulk_modulus is None else AugmentedLagrangian(
            bulk_modulus, self.elem_full.points, self.w_full, order - 1)
        self.axes = axes

        self._setup_constraints()
        self._setup_assembler()
        self._eye3 = torch.eye(3, dtype=self.dtype, device=self.device)
        self._tangent_eye3 = self._eye3.to(tangent_dtype or self.dtype)
        # d(eta*Edot)/d(Edot): minor-symmetriser (gradient operators are unsymmetrised).
        eye = self._eye3
        self._viscous_tangent = (self.viscosity*0.5*(
            algebra.einsum("ik,jl->ijkl", eye, eye)
            + algebra.einsum("il,jk->ijkl", eye, eye))).reshape(9, 9)
        self._setup_linear_terms()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"FiniteStrainProblem({self.mesh.n_cells} cells, "
                f"{self.n_dofs} DOF, {self.material!r}, "
                f"device={self.device}, dtype={self.dtype})")

    def _reference_geometry(self, elem) -> Tuple[torch.Tensor, torch.Tensor]:
        Xe = self.X[self.cells]                                   # (ne, nen, 3)
        J0 = algebra.einsum("eaI,qaj->eqIj", Xe, elem.dN)           # dX_I / dxi_j
        detJ0 = torch.linalg.det(J0)
        if not bool((torch.isfinite(detJ0) & (detJ0 > 0)).all()):
            raise ValueError("mesh contains inverted or degenerate elements "
                             f"(min |J| = {float(detJ0.min()):.3e})")
        invJ0 = torch.linalg.inv(J0)
        dNdX = algebra.einsum("qaj,eqjI->eqaI", elem.dN, invJ0)
        w = elem.weights[None, :] * detJ0
        return dNdX.contiguous(), w.contiguous()

    def set_reference(self, points: torch.Tensor) -> "FiniteStrainProblem":
        """Change reference coordinates, keeping the connectivity and CSR pattern.

        Refreshes geometry, material frames, volume multipliers, mass and support
        matrices; boundary sets and materials must be unchanged.  Invalid geometry
        leaves the old state intact.  Used by inverse elastostatics.
        """
        points = torch.as_tensor(points, dtype=self.dtype, device=self.device)
        if points.shape != self.X.shape or not bool(torch.isfinite(points).all()):
            raise ValueError("reference points must be finite and match the mesh shape")
        old = self.X
        self.X = points.contiguous()
        try:
            gradients, weights = self._reference_geometry(self.elem_full)
            oriented = OrientedMaterial(
                self.material, self.axes, self.dtype, self.device,
                batch_shape=(self.mesh.n_cells, self.elem_full.N.shape[0]),
                reference_points=(algebra.einsum(
                    "qa,eai->eqi", self.elem_full.N, self.X[self.cells])
                    if self.axes is not None and any(callable(v) for v in
                        (self.axes.f, self.axes.s, self.axes.n)) else None))
            volumetric = (None if self.volumetric is None else AugmentedLagrangian(
                self.volumetric.kappa, self.elem_full.points, weights, self.mesh.order - 1))
        except Exception:
            self.X = old
            raise
        self.mesh.points = self.X
        self.dNdX_full, self.w_full = gradients, weights
        self.oriented, self.volumetric = oriented, volumetric
        self._tangent_oriented = None
        self._setup_linear_terms()
        return self

    def reference_volume(self) -> float:
        return float(self.w_full.sum())

    def _setup_constraints(self) -> None:
        self.constraints = DirichletConstraints(
            self.dirichlet, self.n_dofs, self.dtype, self.device, self.bc_atol)
        self.constrained_dofs = self.constraints.dofs
        self.constrained_values = self.constraints.values
        self.constrained_mask = self.constraints.mask
        self.free_mask = self.constraints.free_mask

    def apply_dirichlet(self, u: torch.Tensor, load_factor: float = 1.0) -> torch.Tensor:
        return self.constraints.apply(u, load_factor)

    def _setup_assembler(self) -> None:
        blocks = ([self.cells]
                  + [bc.face_set.connectivity for bc in self.pressures]
                  + [bc.face_set.connectivity for bc in self.robin])
        self.assembler = SparseAssembler(self.n_dofs, blocks, self.device)
        self.assembler.set_constrained(self.constrained_mask)

    def _setup_linear_terms(self) -> None:
        """Assemble the constant mass and Robin support matrices once (reference config)."""
        self.mass = self._mass_values() if self.density else None
        self._setup_supports()

    def _active_supports(self):
        """``(block, bc)`` for each Robin support not switched off."""
        first = 1 + len(self.pressures)
        return [(block, bc) for block, bc in enumerate(self.robin, start=first)
                if bc.name not in self.suspended]

    def _setup_supports(self) -> None:
        """The constant stiffness and damping of the Robin supports in use."""
        self.stiffness_support = None
        self.damping_support = None
        self.support_rest_force = None
        active = self._active_supports()
        if not active:
            return
        stiffness = self.assembler.new_values(self.dtype)
        damping = self.assembler.new_values(self.dtype)
        for block, bc in active:
            Ke, Ce = bc.matrices(self.X, self.face_elem)
            self.assembler.accumulate(stiffness, block, Ke)
            self.assembler.accumulate(damping, block, Ce)
        self.stiffness_support = stiffness
        self.damping_support = damping if bool(damping.any()) else None
        self._setup_support_rest()

    def _setup_support_rest(self) -> None:
        """Constant force ``sum K_bc rest_bc``: a support acting on ``u - rest`` is
        its reference form less this."""
        self.support_rest_force = None
        for block, bc in self._active_supports():
            if bc.rest is None:
                continue
            rest = bc.rest.reshape(-1).to(device=self.device, dtype=self.dtype)
            if rest.numel() != self.n_dofs or not bool(torch.isfinite(rest).all()):
                raise ValueError(f"support {bc.name!r}: rest must be {self.n_dofs} finite values")
            values = self.assembler.new_values(self.dtype)
            self.assembler.accumulate(values, block, bc.matrices(self.X, self.face_elem)[0])
            force = self.assembler.to_csr(values) @ rest
            self.support_rest_force = (force if self.support_rest_force is None
                                       else self.support_rest_force + force)

    def anchor_supports(self, displacement: torch.Tensor, names=None) -> None:
        """Put Robin supports at rest at ``displacement`` instead of the reference.

        Chosen by ``name`` (all if ``None``); each then acts on ``u - displacement``,
        e.g. a pericardium at rest at end-diastole.  The tangent is unchanged.
        """
        self._check_support_names(names)
        chosen = [bc for bc in self.robin if names is None or bc.name in names]
        rest = displacement.detach().reshape(-1).to(device=self.device, dtype=self.dtype).clone()
        for bc in chosen:
            bc.rest = rest
        self._setup_support_rest()

    def suspend_supports(self, names, suspended: bool = True) -> None:
        """Switch the Robin supports chosen by ``name`` off, or back on with
        ``suspended=False``, e.g. a pericardium left out while the heart is loaded
        and then put at rest at the loaded shape (:meth:`anchor_supports`).
        """
        self._check_support_names(names)
        self.suspended = (self.suspended | set(names) if suspended
                          else self.suspended - set(names))
        self._setup_supports()

    def _check_support_names(self, names) -> None:
        missing = set(names or ()) - {bc.name for bc in self.robin}
        if missing:
            raise KeyError(f"no support named {sorted(missing)}; this problem has "
                           f"{[bc.name for bc in self.robin]}")

    def _mass_values(self) -> torch.Tensor:
        """Consistent mass matrix in the assembler's value layout, on its own
        higher-degree rule (the integrand carries ``det J0``)."""
        values = self.assembler.new_values(self.dtype)
        order = self.mesh.order
        elem = self.mesh.cell_element(order, self.mesh.cell_element.mass_quadrature(
            order), self.dtype, self.device)
        N = elem.N
        for start in range(0, self.mesh.n_cells, self.chunk_size):
            sl = slice(start, min(start + self.chunk_size, self.mesh.n_cells))
            # det J0 only: dNdX at this rule would be the largest arrays here.
            J0 = algebra.einsum("eaI,qaj->eqIj", self.X[self.cells[sl]], elem.dN)
            gram = self.density*algebra.einsum(
                "eq,qa,qb->eab", elem.weights[None, :]*torch.linalg.det(J0), N, N)
            Me = (gram[:, :, None, :, None]
                  * self._eye3[None, None, :, None, :]).reshape(
                      gram.shape[0], -1, gram.shape[-1]*3)
            values.index_add_(
                0, self.assembler.scatter(0)[start*Me.shape[-1]**2:
                                             sl.stop*Me.shape[-1]**2],
                Me.reshape(-1))
        return values

    def _contribution(self, F, S, D9, dNdX, w, tangent, rate=None):
        """Element force (and stiffness) for one stress measure and quadrature rule.

        ``rate = (D, F_trial)`` adds a rate-dependent tangent branch whose trial
        side uses ``F_trial``, since the velocity depends on ``u`` through the
        time integrator.  The stiffness is returned in ``tangent_dtype``.
        """
        P = algebra.einsum("eqiI,eqIJ->eqiJ", F, S)
        fe = algebra.einsum("eq,eqiJ,eqaJ->eai", w, P, dNdX)
        if not tangent:
            return fe, None

        mixed = self.tangent_dtype is not None and self.tangent_dtype != F.dtype
        if mixed:
            F, S, D9, dNdX, w = (field.to(self.tangent_dtype)
                                 for field in (F, S, D9, dNdX, w))

        ne, nq, nen = dNdX.shape[0], dNdX.shape[1], dNdX.shape[2]
        M = algebra.einsum("eqiI,eqaJ->eqaiIJ", F, dNdX).reshape(ne, nq, nen * 3, 9)
        T = algebra.einsum("eqAm,eqmn->eqAn", M, D9)
        K = algebra.einsum("eq,eqAn,eqBn->eAB", w, T, M)

        if rate is not None:
            D9_rate, F_trial = rate
            if mixed:
                D9_rate, F_trial = D9_rate.to(self.tangent_dtype), F_trial.to(self.tangent_dtype)
            B = algebra.einsum("eqiI,eqaJ->eqaiIJ", F_trial, dNdX
                             ).reshape(ne, nq, nen * 3, 9)
            K = K + algebra.einsum("eq,eqAn,eqBn->eAB", w,
                                 algebra.einsum("eqAm,mn->eqAn", M, D9_rate), B)

        G = algebra.einsum("eqaI,eqIJ,eqbJ->eqab", dNdX, S, dNdX)
        Kg = algebra.einsum("eq,eqab->eab", w, G)
        K.view(ne, nen, 3, nen, 3).add_(
            Kg[:, :, None, :, None] * self._tangent_eye3[None, None, :, None, :])
        if mixed and rate is None:
            # Reduced-precision tangent: symmetrise the conservative internal
            # stiffness only; follower loads (assembled separately) and viscous
            # tangents stay nonsymmetric.
            K = 0.5 * (K + K.mT)
        return fe, K

    def _deformation_gradient(self, xe, dNdX):
        return algebra.einsum("eai,eqaI->eqiI", xe, dNdX)

    def _deformation_from_displacement(self, ue, dNdX):
        """F = I + grad(u) with the first nodal displacement removed (partition of
        unity): no cancellation on small elements, F = I for rigid translations."""
        return self._eye3 + self._deformation_gradient(ue - ue[:, :1, :], dNdX)

    def evaluate(self, u: torch.Tensor, load_factor: float = 1.0, tangent: bool = True,
                 velocity: Optional[torch.Tensor] = None,
                 velocity_scale: float = 0.0, time: float = 0.0
                 ) -> Tuple[torch.Tensor, Optional[torch.Tensor], AssemblyInfo]:
        """Assemble the residual (and tangent values) at displacement ``u``.

        Returns ``(R, values, info)``; ``values`` is ``None`` if ``tangent=False``
        and ``info`` stays on device (no host transfer here).  ``velocity`` drives
        viscosity and Robin damping; ``velocity_scale`` is ``d(velocity)/du`` from
        the time integrator.  Omit both for the quasi-static case.
        """
        xc = self.X + u.reshape(-1, 3)
        displacement = u.reshape(-1, 3)
        ve = None if velocity is None else velocity.reshape(-1, 3)
        R = torch.zeros(self.n_dofs, dtype=self.dtype, device=self.device)
        values = self.assembler.new_values(self.dtype) if tangent else None

        min_J: List[torch.Tensor] = []
        edofs = self.assembler.element_dofs[0]
        scatter = self.assembler.scatter(0)
        nd = edofs.shape[1]
        tangent_material = self._tangent_material() if tangent else None
        n = self.mesh.n_cells
        allowance = contextlib.nullcontext()
        if self.compile:
            import torch._dynamo as dynamo
            if self._compiled_elements is None:
                self._compiled_elements = torch.compile(self._element_forces, dynamic=False)
            element_forces = self._compiled_elements
            batches = max(1, -(-n * nd * nd // self.COMPILED_BATCH_ENTRIES))
            size = -(-n // batches)
            # Dynamo specialises on each batch's cell range, so each batch is its own
            # graph: allow the default recompilations per batch, for these calls only.
            allowance = dynamo.config.patch(
                cache_size_limit=dynamo.config.cache_size_limit * batches)
        else:
            element_forces, size = self._element_forces, self.chunk_size
        with allowance:
            for start in range(0, n, size):
                stop = min(start + size, n)
                fe, Ke, J_min = element_forces(displacement, ve, start, stop, tangent,
                                               load_factor, time, velocity_scale,
                                               tangent_material)
                min_J.append(J_min)
                R.index_add_(0, edofs[start:stop].reshape(-1), fe.reshape(-1))
                if tangent:    # widened from tangent_dtype one batch at a time
                    values.index_add_(0, scatter[start * nd * nd: stop * nd * nd],
                                      Ke.reshape(-1).to(values.dtype))

        if self.stiffness_support is not None:
            R += self.assembler.to_csr(self.stiffness_support) @ u
            if self.support_rest_force is not None:
                R -= self.support_rest_force
            if tangent:
                values += self.stiffness_support
        if self.damping_support is not None and velocity is not None:
            R += self.assembler.to_csr(self.damping_support) @ velocity
            if tangent:
                values += velocity_scale*self.damping_support

        # Internal force norm before the load is subtracted: the residual's scale.
        fint_norm = torch.linalg.vector_norm(R)

        fext_norm = self._add_pressure(xc, R, values, load_factor, tangent, time)

        return R, values, AssemblyInfo(
            min_jacobian=torch.stack(min_J).amin(),
            internal_norm=fint_norm,
            external_norm=fext_norm,
            residual_norm=self.constraints.free_norm(R),
        )

    def _tangent_material(self):
        """The material in ``tangent_dtype``, fields current; ``None`` if it is the mesh dtype."""
        if self.tangent_dtype is None or self.tangent_dtype == self.dtype:
            return None
        if self._tangent_oriented is None:
            self._tangent_oriented = self.oriented.with_dtype(self.tangent_dtype, self.device)
        else:
            self._tangent_oriented.refresh_from(self.oriented)
        return self._tangent_oriented

    def _element_forces(self, displacement, ve, start: int, stop: int, tangent: bool,
                        load_factor: float, time: float, velocity_scale: float,
                        tangent_material):
        """Element forces (and stiffness) of cells ``start:stop``, and their smallest J."""
        sl = slice(start, stop)
        F = self._deformation_from_displacement(displacement[self.cells[sl]],
                                               self.dNdX_full[sl])
        E = 0.5 * (algebra.einsum("eqiI,eqiJ->eqIJ", F, F) - self._eye3)
        if tangent and tangent_material is not None:
            # Stress from the original material; tangent wholly in tangent_dtype.
            S, _ = self.oriented.response(E, sl, False, load_factor=load_factor, time=time)
            _, D9 = tangent_material.response(E.to(self.tangent_dtype), sl, True,
                                              load_factor=load_factor, time=time)
        else:
            S, D9 = self.oriented.response(E, sl, tangent, load_factor=load_factor,
                                           time=time, tangent_dtype=self.tangent_dtype)
        if self.volumetric is None:
            J = algebra.det(F)
        else:
            Sv, Dv9, J = self.volumetric.response(F, sl, tangent)
            S = S + Sv
            D9 = D9 + Dv9 if tangent else None

        rate = None
        if ve is not None and self.viscosity:
            Fdot = self._deformation_gradient(ve[self.cells[sl]],
                                              self.dNdX_full[sl])
            S = S + self.viscosity*0.5*(
                algebra.einsum("eqiI,eqiJ->eqIJ", Fdot, F)
                + algebra.einsum("eqiI,eqiJ->eqIJ", F, Fdot))
            if tangent:
                rate = (self._viscous_tangent, velocity_scale*F + Fdot)

        fe, Ke = self._contribution(F, S, D9, self.dNdX_full[sl],
                                    self.w_full[sl], tangent, rate)
        if tangent and self.volumetric is not None:
            Ke = Ke + self.volumetric.stiffness(F, self.dNdX_full[sl], sl)
        return fe, Ke, J.amin()

    def _add_pressure(self, xc, R, values, load_factor, tangent, time=0.0) -> torch.Tensor:
        """Scatter each surface load's own contribution into the system."""
        external = torch.zeros((), dtype=self.dtype, device=self.device)
        for block, bc in enumerate(self.pressures, start=1):
            force, stiffness = bc.contribution(xc, self.face_elem, load_factor,
                                               tangent, time)
            external = external + (force ** 2).sum()
            R.index_add_(0, self.assembler.element_dofs[block].reshape(-1),
                         -force.reshape(-1))
            if tangent:
                values.index_add_(0, self.assembler.scatter(block),
                                  -stiffness.reshape(-1))
        return external.sqrt()

    @torch.no_grad()
    def cell_fields(self, u: torch.Tensor, load_factor: float = 1.0,
                    time: float = 0.0) -> Dict[str, torch.Tensor]:
        """Per-cell volume ratio, max ``|J-1|``, Green-Lagrange strain and Cauchy stress.

        Strain and J are reference-volume averages, stress (with the AL
        multiplier) a current-volume average.  Exact for affine P1 tetrahedra;
        otherwise quadrature summaries, unsmoothed.
        """
        displacement = u.reshape(-1, 3)
        names = ("jacobian", "volume_error", "green_lagrange_strain", "cauchy_stress")
        fields = {name: [] for name in names}
        admissible = []
        for start in range(0, self.mesh.n_cells, self.chunk_size):
            sl = slice(start, min(start + self.chunk_size, self.mesh.n_cells))
            F = self._deformation_from_displacement(displacement[self.cells[sl]],
                                                   self.dNdX_full[sl])
            J = algebra.det(F)
            E = 0.5 * (F.mT @ F - self._eye3)
            S, _ = self.oriented.response(E, sl, tangent=False,
                                          load_factor=load_factor, time=time)
            if self.volumetric is not None:
                S = S + self.volumetric.response(F, sl, tangent=False)[0]
            sigma = (F @ S @ F.mT) / J[..., None, None]
            admissible.append((torch.isfinite(J) & (J > 0)).all()
                              & torch.isfinite(E).all() & torch.isfinite(sigma).all())
            w = self.w_full[sl]
            v0, v = w.sum(1), (J * w).sum(1)
            fields["jacobian"].append(v / v0)
            fields["volume_error"].append((J - 1).abs().amax(1))
            fields["green_lagrange_strain"].append(
                (E * w[..., None, None]).sum(1) / v0[:, None, None])
            fields["cauchy_stress"].append(
                (sigma * (J * w)[..., None, None]).sum(1) / v[:, None, None])
        if not bool(torch.stack(admissible).all()):
            raise ValueError("cell fields require positive, finite Jacobians "
                             "and finite strain and stress")
        return {name: torch.cat(values) for name, values in fields.items()}

    def jacobians(self, u: torch.Tensor) -> torch.Tensor:
        """J = det F at the integration points."""
        dNdX = self.dNdX_full
        displacement = u.reshape(-1, 3)
        out = []
        for start in range(0, self.mesh.n_cells, self.chunk_size):
            sl = slice(start, min(start + self.chunk_size, self.mesh.n_cells))
            F = self._deformation_from_displacement(displacement[self.cells[sl]], dNdX[sl])
            out.append(algebra.det(F))
        return torch.cat(out, dim=0)

    def sample_jacobians(self, u: torch.Tensor,
                         n_gauss: Optional[int] = None
                         ) -> Tuple[torch.Tensor, torch.Tensor]:
        """J and physical weights at the assembly points, or on an ``n_gauss`` rule."""
        if n_gauss is None:
            return self.jacobians(u), self.w_full
        elem = self.mesh.cell_element(self.mesh.order, n_gauss, self.dtype, self.device)
        dNdX, w = self._reference_geometry(elem)
        displacement = u.reshape(-1, 3)
        out = []
        for start in range(0, self.mesh.n_cells, self.chunk_size):
            sl = slice(start, min(start + self.chunk_size, self.mesh.n_cells))
            out.append(torch.linalg.det(
                self._deformation_from_displacement(displacement[self.cells[sl]], dNdX[sl])))
        return torch.cat(out, dim=0), w

    def volume_error_per_cell(self, u: torch.Tensor,
                              n_gauss: Optional[int] = None) -> torch.Tensor:
        """Volume-weighted RMS ``|J - 1|`` in each element."""
        J, w = self.sample_jacobians(u, n_gauss)
        return (((J - 1.0) ** 2 * w).sum(dim=1) / w.sum(dim=1)).sqrt()

    def volume_error(self, u: torch.Tensor) -> float:
        """Maximum projected volume residual of the mixed constraint."""
        if self.volumetric is None:
            return 0.0
        return float(self.volumetric.residual(self.jacobians(u)).abs().max())

    def volume_diagnostics(self, u: torch.Tensor,
                           n_gauss: Optional[int] = None) -> Dict[str, float]:
        """Projected constraint residual and sampled local volume errors.

        ``constraint_error``: mixed moment residual at the assembly points.
        ``max_error``, volume-weighted ``rms_error``, ``min_jacobian``: J on the
        ``n_gauss`` rule (not a bound between samples).  ``volume_change``: dV/V.
        """
        Jr = self.jacobians(u)
        Jf, w = self.sample_jacobians(u, n_gauss)
        v0 = w.sum()
        constraint = (torch.zeros((), dtype=self.dtype, device=self.device)
                      if self.volumetric is None
                      else self.volumetric.residual(Jr).abs().amax())
        stats = torch.stack([
            constraint,
            (Jf - 1.0).abs().amax(),
            (((Jf - 1.0) ** 2 * w).sum() / v0).sqrt(),
            (Jf * w).sum() / v0 - 1.0,
            Jf.amin(),
        ]).tolist()
        return dict(zip(("constraint_error", "max_error", "rms_error",
                         "volume_change", "min_jacobian"), stats))

    @property
    def p_bar(self) -> torch.Tensor:
        """The incompressibility multiplier field (owned by :attr:`volumetric`)."""
        return None if self.volumetric is None else self.volumetric.multiplier

    def update_multipliers(self, u: torch.Tensor) -> float:
        """Uzawa update of the multiplier; returns the largest projected ``|J - 1|``
        (0.0 without a mixed constraint)."""
        J = self.jacobians(u)
        if self.volumetric is None:
            return 0.0
        self.volumetric.update(J)
        return float(self.volumetric.residual(J).abs().max())

    def reset_multipliers(self) -> None:
        if self.volumetric is not None:
            self.volumetric.reset()

    def deformed_points(self, u: torch.Tensor) -> torch.Tensor:
        return self.X + u.reshape(-1, 3)
