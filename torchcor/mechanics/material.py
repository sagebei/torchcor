"""Constitutive laws for :mod:`torchcor.mechanics`, batched over all quadrature points.

Each law is written in its local fibre frame (:class:`MaterialAxes`).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from copy import copy
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

import torch

from torchcor.mechanics import algebra


__all__ = ["HyperelasticMaterial", "GuccioneMaterial", "NeoHookeanMaterial",
           "CompositeMaterial", "VolumetricPenalty",
           "ActiveStressMaterial", "IsochoricMaterial", "HolzapfelOgdenMaterial",
           "MaterialAxes",
           "OrientedMaterial", "AugmentedLagrangian"]


def _determinant(A: torch.Tensor) -> torch.Tensor:
    """Batched 3x3 determinant by cofactors (``torch.linalg.det`` has wrong
    ``vmap(jacfwd)`` derivatives on CPU for batches above one)."""
    return (A[..., 0, 0]*(A[..., 1, 1]*A[..., 2, 2] - A[..., 1, 2]*A[..., 2, 1])
            - A[..., 0, 1]*(A[..., 1, 0]*A[..., 2, 2] - A[..., 1, 2]*A[..., 2, 0])
            + A[..., 0, 2]*(A[..., 1, 0]*A[..., 2, 1] - A[..., 1, 1]*A[..., 2, 0]))


def _inverse(A: torch.Tensor, determinant: Optional[torch.Tensor] = None
             ) -> torch.Tensor:
    """Batched 3x3 inverse by cofactors, for the same reason as above."""
    if determinant is None:
        determinant = _determinant(A)
    a, b, c = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    d, e, f = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    g, h, i = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]
    adjugate = torch.stack([
        torch.stack([e*i - f*h, c*h - b*i, b*f - c*e], dim=-1),
        torch.stack([f*g - d*i, a*i - c*g, c*d - a*f], dim=-1),
        torch.stack([d*h - e*g, b*g - a*h, a*e - b*d], dim=-1)], dim=-2)
    return adjugate/determinant[..., None, None]


def _copy_tensors(target, source) -> None:
    """Copy every tensor of ``source`` into the same-structured ``target``, recursively."""
    for name, value in vars(source).items():
        other = getattr(target, name, None)
        if isinstance(value, torch.Tensor):
            if isinstance(other, torch.Tensor) and other is not value:
                other.copy_(value)
        elif isinstance(value, HyperelasticMaterial):
            _copy_tensors(other, value)
        elif isinstance(value, (tuple, list)):
            for mine, theirs in zip(other, value):
                if isinstance(theirs, HyperelasticMaterial):
                    _copy_tensors(mine, theirs)


class HyperelasticMaterial(ABC):
    """Strain-energy law in the local fibre frame: Green-Lagrange strain to second
    Piola-Kirchhoff stress and tangent, both with *minor symmetry*."""

    @abstractmethod
    def stress_and_tangent(self, E: torch.Tensor
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``E`` ``(..., 3, 3)`` -> ``(S (..., 3, 3), D (..., 3, 3, 3, 3))``."""

    def stress(self, E: torch.Tensor) -> torch.Tensor:
        """Stress only; override where the tangent is expensive."""
        return self.stress_and_tangent(E)[0]

    def to(self, dtype: torch.dtype, device: torch.device, *, batch_shape=None):
        """Prepare tensor fields once for an optional (cell, quadrature) batch."""
        return self

    def for_cells(self, cells: slice):
        """Return this law restricted to a cell batch; uniform laws are shared."""
        return self

    def at_load(self, factor: float, time: float = 0.0):
        """Return this law at a continuation factor and time; passive laws are unchanged."""
        return self


class _CellParameters:
    """Parameters that are scalars, one value per cell, or ``(n_cells, n_quadrature)``;
    tensors are moved once by :meth:`to` and sliced by :meth:`for_cells`."""

    _parameters: Tuple[str, ...] = ()

    def _uniform(self) -> bool:
        return all(isinstance(getattr(self, name), float) for name in self._parameters)

    def to(self, dtype: torch.dtype, device: torch.device, *, batch_shape=None):
        if self._uniform():
            return self
        prepared = copy(self)
        for name in self._parameters:
            setattr(prepared, name, _prepare(getattr(self, name), name, dtype, device,
                                             batch_shape))
        return prepared

    def for_cells(self, cells: slice):
        if self._uniform():
            return self
        sliced = copy(self)
        for name in self._parameters:
            value = getattr(self, name)
            if not isinstance(value, float) and value.shape[0] != 1:
                setattr(sliced, name, value[cells])
        return sliced


def _parameter(value):
    """A scalar as a float; anything with several values as a tensor."""
    if isinstance(value, (int, float)):
        return float(value)
    value = torch.as_tensor(value)
    return float(value) if value.numel() == 1 else value


def _prepare(value, name: str, dtype: torch.dtype, device: torch.device, batch_shape):
    """A per-cell parameter on the device, broadcastable to ``batch_shape``."""
    if isinstance(value, float):
        return value
    value = torch.as_tensor(value, dtype=dtype, device=device)
    rank = 2 if batch_shape is None else len(batch_shape)
    if not 1 <= value.ndim <= rank or not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite, one value per cell or per point")
    value = value.reshape(value.shape + (1,) * (rank - value.ndim))
    if batch_shape is not None:
        try:
            compatible = torch.broadcast_shapes(value.shape, batch_shape) == tuple(batch_shape)
        except RuntimeError:
            compatible = False
        if not compatible:
            raise ValueError(f"{name} of shape {tuple(value.shape)} does not broadcast "
                             f"to the cell/quadrature shape {tuple(batch_shape)}")
    return value


def _trailing(value, dims: int):
    """A per-cell parameter with ``dims`` trailing axes for a tensor; a scalar as is."""
    return value if isinstance(value, float) else value.reshape(value.shape + (1,) * dims)


class GuccioneMaterial(_CellParameters, HyperelasticMaterial):
    r"""Transversely isotropic Fung-type law of Guccione et al., as in Land et al. (2015).

    .. math::

        W = \frac{C}{2}\left(e^{Q} - 1\right), \quad Q = \sum_{ij} B_{ij} E_{ij}^2, \quad
        B = \begin{pmatrix} b_f & b_{fs} & b_{fs} \\ b_{fs} & b_t & b_t \\
                            b_{fs} & b_t & b_t \end{pmatrix}

    in the fibre frame :math:`(f, s, n)`.  ``C`` is in stress units (kPa), the
    ``b`` dimensionless; each is a scalar or one per cell (``C = 0`` is off).
    """

    _parameters = ("C", "bf", "bt", "bfs")

    def __init__(self, C, bf, bt, bfs) -> None:
        self.C, self.bf, self.bt, self.bfs = (_parameter(v) for v in (C, bf, bt, bfs))
        self._B: Optional[torch.Tensor] = None
        self._B_parameters: Optional[Tuple[float, float, float]] = None

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        if not self._uniform():
            return "GuccioneMaterial(per cell)"
        return (f"GuccioneMaterial(C={self.C}, bf={self.bf}, bt={self.bt}, "
                f"bfs={self.bfs})")

    def coefficients(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """``B``, ``(3, 3)`` -- or ``(..., 3, 3)`` per cell."""
        parameters = (self.bf, self.bt, self.bfs)
        uniform = all(isinstance(v, float) for v in parameters)
        if (uniform and self._B is not None and self._B.dtype == dtype
                and self._B.device == device and self._B_parameters == parameters):
            return self._B
        b_f, b_t, b_fs = (torch.as_tensor(v, dtype=dtype, device=device) for v in parameters)
        b_f, b_t, b_fs = torch.broadcast_tensors(b_f, b_t, b_fs)
        cross, transverse = (torch.stack([b_fs, b_t, b_t], dim=-1) for _ in range(2))
        B = torch.stack([torch.stack([b_f, b_fs, b_fs], dim=-1), cross, transverse], dim=-2)
        if uniform:
            self._B, self._B_parameters = B, parameters
        return B

    def stress(self, E: torch.Tensor) -> torch.Tensor:
        B = self.coefficients(E.dtype, E.device)
        BE = B * E
        expQ = torch.exp((BE * E).sum(dim=(-2, -1)))
        return _trailing(self.C, 2) * expQ[..., None, None] * BE

    def stress_and_tangent(self, E: torch.Tensor
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = self.coefficients(E.dtype, E.device)

        BE = B * E
        Q = (BE * E).sum(dim=(-2, -1))
        expQ = torch.exp(Q)

        S = _trailing(self.C, 2) * expQ[..., None, None] * BE

        # D_ijkl = C e^Q [ 2 (B_ij E_ij)(B_kl E_kl)
        #                  + 1/2 B_ij (d_ik d_jl + d_il d_jk) ]
        outer = 2.0 * BE[..., :, :, None, None] * BE[..., None, None, :, :]

        eye = torch.eye(3, dtype=E.dtype, device=E.device)
        iso = 0.5 * B[..., :, :, None, None] * (
            eye[:, None, :, None] * eye[None, :, None, :]
            + eye[:, None, None, :] * eye[None, :, :, None]
        )
        D = _trailing(self.C, 4) * expQ[..., None, None, None, None] * (outer + iso)
        return S, D


class NeoHookeanMaterial(_CellParameters, HyperelasticMaterial):
    r"""Neo-Hookean :math:`W = \tfrac{\mu}{2}(\mathrm{tr}\,C - 3)`; ``mu`` scalar or per cell."""

    _parameters = ("mu",)

    def __init__(self, mu) -> None:
        self.mu = _parameter(mu)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"NeoHookeanMaterial(mu={self.mu})" if self._uniform()
                else "NeoHookeanMaterial(per cell)")

    def stress(self, E: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(3, dtype=E.dtype, device=E.device)
        return _trailing(self.mu, 2) * eye.expand_as(E)

    def stress_and_tangent(self, E: torch.Tensor
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        D = torch.zeros(E.shape + (3, 3), dtype=E.dtype, device=E.device)
        return self.stress(E), D


class CompositeMaterial(HyperelasticMaterial):
    """The sum of several laws, e.g. per-region via per-cell parameters::

        CompositeMaterial(GuccioneMaterial(C, bf, bt, bfs), NeoHookeanMaterial(mu))
    """

    def __init__(self, *laws: HyperelasticMaterial) -> None:
        if not laws:
            raise ValueError("a composite needs at least one law")
        self.laws = tuple(laws)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"CompositeMaterial({', '.join(map(repr, self.laws))})"

    def to(self, dtype: torch.dtype, device: torch.device, *, batch_shape=None):
        return CompositeMaterial(*(law.to(dtype, device, batch_shape=batch_shape)
                                   for law in self.laws))

    # Lists, not generators: torch.compile graph-breaks on a generator.
    def for_cells(self, cells: slice):
        return CompositeMaterial(*[law.for_cells(cells) for law in self.laws])

    def at_load(self, factor: float, time: float = 0.0):
        return CompositeMaterial(*[law.at_load(factor, time) for law in self.laws])

    def stress(self, E: torch.Tensor) -> torch.Tensor:
        return sum([law.stress(E) for law in self.laws])

    def stress_and_tangent(self, E: torch.Tensor
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        stresses, tangents = zip(*[law.stress_and_tangent(E) for law in self.laws])
        return sum(stresses), sum(tangents)


class VolumetricPenalty(HyperelasticMaterial):
    r"""A law plus the penalty :math:`\tfrac{\kappa}{2}(\ln J)^2` of Marx et al. (2022), eq. 2.

    .. math::

        S = \kappa \ln J\, C^{-1}, \qquad
        \mathbb{D} = \kappa \left[C^{-1} \otimes C^{-1}
            - \ln J \left(C^{-1} \odot C^{-1} + C^{-1} \bar\odot C^{-1}\right)\right].

    Use with ``Mechanics(bulk_modulus=None)`` (whose augmented Lagrangian
    locks linear tetrahedra), around an :class:`IsochoricMaterial`::

        VolumetricPenalty(IsochoricMaterial(GuccioneMaterial(...)), 1000.0)
    """

    def __init__(self, passive: HyperelasticMaterial, bulk_modulus: float) -> None:
        self.passive = passive
        self.bulk_modulus = float(bulk_modulus)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"VolumetricPenalty({self.passive!r}, bulk_modulus={self.bulk_modulus})"

    def to(self, dtype: torch.dtype, device: torch.device, *, batch_shape=None):
        passive = self.passive.to(dtype, device, batch_shape=batch_shape)
        return self if passive is self.passive else VolumetricPenalty(passive, self.bulk_modulus)

    def for_cells(self, cells: slice):
        passive = self.passive.for_cells(cells)
        return self if passive is self.passive else VolumetricPenalty(passive, self.bulk_modulus)

    def at_load(self, factor: float, time: float = 0.0):
        passive = self.passive.at_load(factor, time)
        return self if passive is self.passive else VolumetricPenalty(passive, self.bulk_modulus)

    def _volume(self, E: torch.Tensor):
        C = 2.0 * E + torch.eye(3, dtype=E.dtype, device=E.device)
        determinant = _determinant(C)
        return _inverse(C, determinant), 0.5 * torch.log(determinant)[..., None, None]

    def stress(self, E: torch.Tensor) -> torch.Tensor:
        C_inv, log_J = self._volume(E)
        return self.passive.stress(E) + self.bulk_modulus * log_J * C_inv

    def stress_and_tangent(self, E: torch.Tensor
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        S, D = self.passive.stress_and_tangent(E)
        C_inv, log_J = self._volume(E)
        outer = algebra.einsum("...ij,...kl->...ijkl", C_inv, C_inv)
        crossed = (algebra.einsum("...ik,...jl->...ijkl", C_inv, C_inv)
                   + algebra.einsum("...il,...jk->...ijkl", C_inv, C_inv))
        return (S + self.bulk_modulus * log_J * C_inv,
                D + self.bulk_modulus * (outer - log_J[..., None, None] * crossed))


class ActiveStressMaterial(HyperelasticMaterial):
    r"""A passive law plus an active tension along the fibre direction.

    Second Piola-Kirchhoff :math:`T_a\, f \otimes f` (Land et al. 2015, problem 3);
    a prescribed tension leaves the material tangent unchanged.  ``tension`` is
    in the passive law's stress units: a scalar, ``(n_cells, 1)``,
    ``(n_cells, n_quadrature)``, ``(n_quadrature,)``, or a uniform callable of
    time.  With ``ramp`` it is the full-load value scaled by the load factor.
    """

    def __init__(self, passive: HyperelasticMaterial, tension, *, ramp: bool = False) -> None:
        self.passive = passive
        self.tension = tension
        self.ramp = bool(ramp)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"ActiveStressMaterial({self.passive!r}, tension={self.tension}, "
                f"ramp={self.ramp})")

    def to(self, dtype: torch.dtype, device: torch.device, *, batch_shape=None):
        if callable(self.tension):
            return ActiveStressMaterial(
                self.passive.to(dtype, device, batch_shape=batch_shape),
                self.tension, ramp=self.ramp)
        tension = torch.as_tensor(self.tension, dtype=dtype, device=device)
        if tension.ndim > 2 or not bool(torch.isfinite(tension).all()):
            raise ValueError("active tension must be finite and have at most two dimensions")
        if batch_shape is not None:
            try:
                compatible = torch.broadcast_shapes(tension.shape, batch_shape) == batch_shape
            except RuntimeError:
                compatible = False
            if not compatible:
                raise ValueError(
                    f"active tension shape {tuple(tension.shape)} does not broadcast "
                    f"to the cell/quadrature shape {tuple(batch_shape)}; use "
                    "(n_cells, 1) for per-cell tension")
        passive = self.passive.to(dtype, device, batch_shape=batch_shape)
        return ActiveStressMaterial(passive, tension, ramp=self.ramp)

    def for_cells(self, cells: slice):
        passive = self.passive.for_cells(cells)
        if callable(self.tension):
            return (self if passive is self.passive else
                    ActiveStressMaterial(passive, self.tension, ramp=self.ramp))
        tension = torch.as_tensor(self.tension)
        if tension.ndim == 2 and tension.shape[0] != 1:
            tension = tension[cells]
        elif passive is self.passive:
            return self
        return ActiveStressMaterial(passive, tension, ramp=self.ramp)

    def at_load(self, factor: float, time: float = 0.0):
        passive = self.passive.at_load(factor, time)
        if callable(self.tension):
            return ActiveStressMaterial(passive, self.tension(time))
        if self.ramp:
            return ActiveStressMaterial(passive, torch.as_tensor(self.tension)*factor)
        return self if passive is self.passive else ActiveStressMaterial(passive, self.tension)

    def _add_active(self, S: torch.Tensor) -> torch.Tensor:
        Ta = torch.as_tensor(self.tension, dtype=S.dtype, device=S.device)
        S = S.clone()
        S[..., 0, 0] = S[..., 0, 0] + Ta
        return S

    def stress(self, E: torch.Tensor) -> torch.Tensor:
        return self._add_active(self.passive.stress(E))

    def stress_and_tangent(self, E: torch.Tensor
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        S, D = self.passive.stress_and_tangent(E)
        return self._add_active(S), D


class IsochoricMaterial(HyperelasticMaterial):
    r"""Applies a law to the volume-preserving part of the deformation only.

    The law is evaluated at :math:`\bar{E} = \tfrac12(J^{-2/3} C - I)`, giving

    .. math::

        S = J^{-2/3}\left(\bar{S} - \tfrac13 (\bar{S} : \bar{C})\, \bar{C}^{-1}\right),

    with :math:`S : C = 0` (the standard uncoupled volumetric-isochoric split).
    Wrap active stress outside it:
    ``ActiveStressMaterial(IsochoricMaterial(passive), tension)``.
    """

    def __init__(self, passive: HyperelasticMaterial) -> None:
        self.passive = passive

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"IsochoricMaterial({self.passive!r})"

    def to(self, dtype: torch.dtype, device: torch.device, *, batch_shape=None):
        passive = self.passive.to(dtype, device, batch_shape=batch_shape)
        return self if passive is self.passive else IsochoricMaterial(passive)

    def for_cells(self, cells: slice):
        passive = self.passive.for_cells(cells)
        return self if passive is self.passive else IsochoricMaterial(passive)

    def at_load(self, factor: float, time: float = 0.0):
        passive = self.passive.at_load(factor, time)
        return self if passive is self.passive else IsochoricMaterial(passive)

    _determinant = staticmethod(_determinant)

    def _kinematics(self, E: torch.Tensor):
        """Volume split without synchronizing CUDA on a singular trial state."""
        eye = torch.eye(3, dtype=E.dtype, device=E.device)
        C = 2.0*E + eye
        scale = self._determinant(C).pow(-1.0/3.0)
        Cbar = scale[..., None, None]*C
        # inv_ex: a collapsed trial yields non-finite values instead of raising.
        Cinv = algebra.inv_ex(C)[0]
        return C, Cinv, scale, Cbar, 0.5*(Cbar - eye)

    @staticmethod
    def _project_stress(Sbar, Cbar, Cinv, scale):
        trace = (Sbar*Cbar).sum(dim=(-2, -1))
        S = scale[..., None, None]*Sbar - (trace/3.0)[..., None, None]*Cinv
        return S, trace

    def stress(self, E: torch.Tensor) -> torch.Tensor:
        _, Cinv, scale, Cbar, Ebar = self._kinematics(E)
        return self._project_stress(self.passive.stress(Ebar), Cbar, Cinv, scale)[0]

    def stress_and_tangent(self, E: torch.Tensor
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        C, Cinv, scale, Cbar, Ebar = self._kinematics(E)
        Sbar, Dbar = self.passive.stress_and_tangent(Ebar)
        S, trace = self._project_stress(Sbar, Cbar, Cinv, scale)

        # P : (a^2 Dbar) : P^T, a = J^(-2/3), P = I_sym - (Cinv outer C)/3, expanded.
        D =scale.square()[..., None, None, None, None]*Dbar
        DC = algebra.einsum("...ijkl,...kl->...ij", D, C)
        CD = algebra.einsum("...ij,...ijkl->...kl", C, D)
        CDC = (C*DC).sum(dim=(-2, -1))
        inverse_outer = algebra.einsum("...ij,...kl->...ijkl", Cinv, Cinv)
        D = (D - (algebra.einsum("...ij,...kl->...ijkl", DC, Cinv)
                  + algebra.einsum("...ij,...kl->...ijkl", Cinv, CD))/3.0
             + (CDC/9.0)[..., None, None, None, None]*inverse_outer)

        # Derivatives of the volume scale and projector, minor-symmetrised.
        inverse_symmetric = 0.5*(
            algebra.einsum("...ik,...jl->...ijkl", Cinv, Cinv)
            + algebra.einsum("...il,...jk->...ijkl", Cinv, Cinv))
        D = (D - (2.0/3.0)*(algebra.einsum("...ij,...kl->...ijkl", S, Cinv)
                            + algebra.einsum("...ij,...kl->...ijkl", Cinv, S))
             + (2.0*trace/3.0)[..., None, None, None, None]
             * (inverse_symmetric - inverse_outer/3.0))
        return S, D


class HolzapfelOgdenMaterial(HyperelasticMaterial):
    r"""Orthotropic myocardium law of Holzapfel and Ogden (2009), in the local frame:

    .. math::

        \Psi = \frac{a}{2b}e^{b(\bar{I}_1 - 3)}
             + \sum_{i \in \{f, s\}} \frac{a_i}{2b_i}
               \chi(I_{4i})\left(e^{b_i(I_{4i} - 1)^2} - 1\right)
             + \frac{a_{fs}}{2b_{fs}}\left(e^{b_{fs}I_{8fs}^2} - 1\right)
             + \frac{\kappa}{4}\left(J^2 - 1 - 2\ln J\right)

    with :math:`\bar{I}_1 = J^{-2/3}\operatorname{tr}C`, :math:`I_{4f} = C_{11}`,
    :math:`I_{4s} = C_{22}`, :math:`I_{8fs} = C_{12}`, and the compression switch
    :math:`\chi(x) = (1 + e^{-k(x-1)})^{-1}`, ``k = compression_switch``.
    ``compression_switch=math.inf`` is the sharp switch, :math:`\chi(x) = 1` for
    :math:`x \ge 1` and 0 otherwise (1 at :math:`x = 1`, so the reference tangent
    keeps the fibre stiffness): the fibre and sheet terms are then convex,
    whereas the sigmoid makes the energy non-convex just below :math:`x = 1`
    (in :math:`-3.6 \lesssim k(x - 1) \lesssim -0.8` for :math:`k \gg \sqrt{b_i}`).
    ``a`` moduli are stresses, ``b`` exponents dimensionless.  ``bulk_modulus``
    is ``kappa``; zero (default) drops it, e.g. for :class:`AugmentedLagrangian`,
    though the fibre, sheet and shear terms still respond to volume change.
    """

    def __init__(self, a: float, b: float, a_f: float, b_f: float,
                 a_s: float, b_s: float, a_fs: float, b_fs: float, *,
                 bulk_modulus: float = 0.0,
                 compression_switch: float = 100.0) -> None:
        self.a, self.b = float(a), float(b)
        self.a_f, self.b_f = float(a_f), float(b_f)
        self.a_s, self.b_s = float(a_s), float(b_s)
        self.a_fs, self.b_fs = float(a_fs), float(b_fs)
        self.bulk_modulus = float(bulk_modulus)
        self.compression_switch = float(compression_switch)
        if not self.compression_switch > 0.0:
            raise ValueError(f"compression_switch must be positive (math.inf for the sharp "
                             f"switch), got {compression_switch!r}")

    def _switch(self, I4: torch.Tensor):
        """``chi(I4)`` and its first two derivatives (zero for the sharp switch)."""
        if math.isinf(self.compression_switch):
            switch = (I4 >= 1.0).to(I4.dtype)
            zero = torch.zeros_like(I4)
            return switch, zero, zero
        k = self.compression_switch
        switch = torch.sigmoid(k*(I4 - 1.0))
        d1 = k*switch*(1.0 - switch)
        return switch, d1, d1*k*(1.0 - 2.0*switch)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"HolzapfelOgdenMaterial(a={self.a}, b={self.b}, "
                f"a_f={self.a_f}, b_f={self.b_f}, a_s={self.a_s}, "
                f"b_s={self.b_s}, a_fs={self.a_fs}, b_fs={self.b_fs}, "
                f"bulk_modulus={self.bulk_modulus}, "
                f"compression_switch={self.compression_switch})")

    def energy(self, E: torch.Tensor) -> torch.Tensor:
        """Strain energy per unit reference volume."""
        eye = torch.eye(3, dtype=E.dtype, device=E.device)
        C = 2.0*E + eye
        J2 = _determinant(C)
        Ibar1 = J2.pow(-1.0/3.0)*C.diagonal(dim1=-2, dim2=-1).sum(-1)

        psi = self.a/(2.0*self.b)*torch.exp(self.b*(Ibar1 - 3.0))
        for I4, a_i, b_i in ((C[..., 0, 0], self.a_f, self.b_f),
                             (C[..., 1, 1], self.a_s, self.b_s)):
            switch = self._switch(I4)[0]
            psi = psi + a_i/(2.0*b_i)*switch*torch.expm1(b_i*(I4 - 1.0).square())
        I8 = C[..., 0, 1]
        psi = psi + self.a_fs/(2.0*self.b_fs)*torch.expm1(self.b_fs*I8.square())
        if self.bulk_modulus:
            psi = psi + self.bulk_modulus/4.0*(J2 - 1.0 - torch.log(J2))
        return psi

    def stress(self, E: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(3, dtype=E.dtype, device=E.device)
        C = 2.0*E + eye
        J2 = _determinant(C)
        Cinv = _inverse(C, J2)
        I1 = C.diagonal(dim1=-2, dim2=-1).sum(-1)
        scale = J2.pow(-1.0/3.0)
        Ibar1 = scale*I1

        # Isotropic, on the volume-preserving part only.
        dpsi = self.a/2.0*torch.exp(self.b*(Ibar1 - 3.0))
        S = (2.0*dpsi*scale)[..., None, None]*(eye - (I1/3.0)[..., None, None]*Cinv)

        # Fibre and sheet: I4 is a diagonal entry of C.
        S = S.clone()
        for k, (a_i, b_i) in enumerate(((self.a_f, self.b_f),
                                        (self.a_s, self.b_s))):
            I4 = C[..., k, k]
            switch, dswitch, _ = self._switch(I4)
            grown = torch.expm1(b_i*(I4 - 1.0).square())
            dpsi = a_i/(2.0*b_i)*(dswitch*grown
                                  + switch*2.0*b_i*(I4 - 1.0)*(grown + 1.0))
            S[..., k, k] = S[..., k, k] + 2.0*dpsi

        # Fibre-sheet shear, symmetric off-diagonal.
        I8 = C[..., 0, 1]
        shear = self.a_fs*I8*torch.exp(self.b_fs*I8.square())
        S[..., 0, 1] = S[..., 0, 1] + shear
        S[..., 1, 0] = S[..., 1, 0] + shear

        if self.bulk_modulus:
            S = S + (self.bulk_modulus/2.0*(J2 - 1.0))[..., None, None]*Cinv
        return S

    def stress_and_tangent(self, E: torch.Tensor
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stress and ``dS/dE`` in closed form, symmetrised in ``(k, l)``."""
        eye = torch.eye(3, dtype=E.dtype, device=E.device)
        C = 2.0*E + eye
        J2 = _determinant(C)
        Cinv = _inverse(C, J2)
        I1 = C.diagonal(dim1=-2, dim2=-1).sum(-1)
        g = J2.pow(-1.0/3.0)
        outer = lambda a, b: a[..., :, :, None, None]*b[..., None, None, :, :]

        # dJ2/dC = J2 C^-T, d(C^-1)_ij/dC_kl = -(C^-1)_ik (C^-1)_lj.
        CinvT = Cinv.mT
        dCinv = -algebra.einsum("...ik,...lj->...ijkl", Cinv, Cinv)

        # Isotropic, isochoric; dg/dC = -(g/3) C^-T, dI1/dC = I.
        A = g[..., None, None]*(eye - (I1/3.0)[..., None, None]*Cinv)
        expo = torch.exp(self.b*(g*I1 - 3.0))
        dg = -(g/3.0)[..., None, None]*CinvT
        dA = algebra.einsum("...kl,ij->...ijkl", dg, eye)
        dA = dA - algebra.einsum("...kl,...ij->...ijkl",
                               (dg*I1[..., None, None] + g[..., None, None]*eye)/3.0,
                               Cinv)
        dA = dA - (g*I1/3.0)[..., None, None, None, None]*dCinv
        D = 2.0*self.a*(self.b*expo[..., None, None, None, None]*outer(A, A)
                        + expo[..., None, None, None, None]*dA)

        for k, (a_i, b_i) in enumerate(((self.a_f, self.b_f),
                                        (self.a_s, self.b_s))):
            I4 = C[..., k, k]
            switch, d1, d2 = self._switch(I4)
            grown = torch.expm1(b_i*(I4 - 1.0).square())
            second = a_i/(2.0*b_i)*(
                d2*grown
                + 2.0*d1*2.0*b_i*(I4 - 1.0)*(grown + 1.0)
                + switch*2.0*b_i*(grown + 1.0)*(1.0 + 2.0*b_i*(I4 - 1.0).square()))
            D[..., k, k, k, k] = D[..., k, k, k, k] + 4.0*second

        # Shear reads C[0, 1] only; the (k, l) symmetrisation below splits it.
        I8 = C[..., 0, 1]
        shear = 2.0*self.a_fs*torch.exp(self.b_fs*I8.square())*(
            1.0 + 2.0*self.b_fs*I8.square())
        D[..., 0, 1, 0, 1] = D[..., 0, 1, 0, 1] + shear
        D[..., 1, 0, 0, 1] = D[..., 1, 0, 0, 1] + shear

        if self.bulk_modulus:
            D = D + (self.bulk_modulus*J2)[..., None, None, None, None]*outer(Cinv, CinvT)
            D = D + (self.bulk_modulus*(J2 - 1.0))[..., None, None, None, None]*dCinv

        D = 0.5*(D + D.transpose(-2, -1))
        return self.stress(E), D


@dataclass
class MaterialAxes:
    """Local orthonormal fibre, sheet, normal frame ``(f, s, n)``; ``s``, ``n`` optional.

    Each is ``(3,)``, ``(n_cells, 3)``, ``(n_cells, n_quadrature, 3)`` or a
    callable of the reference quadrature coordinates."""

    f: Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]
    s: Optional[Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]] = None
    n: Optional[Union[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]] = None

    #: Orthonormality tolerance for a supplied frame.
    atol: float = 1e-8

    def rotation(self, dtype: torch.dtype, device: torch.device, *,
                 reference_points: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Orthonormal ``R`` with columns ``(f, s, n)``, ``n = f x s`` (a supplied ``n``
        only fixes the sign); degenerate directions raise ``ValueError``."""
        directions = []
        for value, name in zip((self.f, self.s, self.n), ("fibre f", "sheet s", "normal n")):
            if value is None:
                directions.append(None)
                continue
            if callable(value):
                if reference_points is None:
                    raise ValueError("callable material directions need reference_points")
                value = value(reference_points)
            value = torch.as_tensor(value, dtype=dtype, device=device)
            if value.ndim not in (1, 2, 3) or value.shape[-1] != 3 or value.numel() == 0:
                raise ValueError(f"{name} must have shape (3,), (n_cells, 3), "
                                 "or (n_cells, n_quadrature, 3)")
            directions.append(value)
        if any(v is not None and v.ndim == 3 for v in directions):
            directions = [v[:, None, :] if v is not None and v.ndim == 2 else v
                          for v in directions]
        try:
            shape = torch.broadcast_shapes(*(v.shape for v in directions if v is not None))
        except RuntimeError as error:
            raise ValueError("material direction fields have incompatible batch shapes") from error
        f, trial, given = [v.expand(shape) if v is not None else None for v in directions]
        f = self._unit(f, "fibre direction f")

        if trial is None:
            # The axis least aligned with f.
            eye = torch.eye(3, dtype=dtype, device=device)
            trial = eye[f.abs().argmin(dim=-1)]
        else:
            self._unit(trial, "sheet direction s")
        s = self._unit(trial - (trial * f).sum(-1, keepdim=True) * f,
                       "sheet direction s (after removing its fibre component; "
                       "is it parallel to f?)")

        n = torch.linalg.cross(f, s, dim=-1)
        if given is not None:
            given = self._unit(given, "normal direction n")
            alignment = (given * n).sum(-1)
            if float(alignment.abs().min()) < 1.0 - self.atol:
                raise ValueError(
                    "normal direction n is not orthogonal to both f and s "
                    f"(|n . (f x s)| = {float(alignment.abs().min()):.6f}, expected 1); "
                    "supply an orthogonal frame or leave n unset to have it built")
            n = torch.sign(alignment)[..., None] * n

        return torch.stack([f, s, n], dim=-1)

    @classmethod
    def _unit(cls, v: torch.Tensor, what: str) -> torch.Tensor:
        """Normalise ``v``, rejecting zero-length or non-finite directions."""
        norm = v.norm(dim=-1, keepdim=True)
        if not bool(torch.isfinite(v).all()):
            raise ValueError(f"{what} contains non-finite entries")
        if float(norm.min()) <= cls.atol:
            raise ValueError(f"{what} has zero (or near-zero) length")
        return v / norm

    @staticmethod
    def voigt9_rotation(R: torch.Tensor) -> torch.Tensor:
        """9x9 operator ``Q`` with ``vec(R^T A R) = Q vec(A)`` (row-major vec)."""
        Q = algebra.einsum("...ki,...lj->...ijkl", R, R)
        return Q.reshape(R.shape[:-2] + (9, 9))


class OrientedMaterial:
    """A material written in a local frame, evaluated in the global one.

    Only the 3x3 frame is stored; the 9x9 rotation is rebuilt per cell batch
    to save memory.  An identity frame is skipped."""

    def __init__(self, material: HyperelasticMaterial,
                 axes: Optional[MaterialAxes],
                 dtype: torch.dtype, device: torch.device, *, batch_shape=None,
                 reference_points: Optional[torch.Tensor] = None) -> None:
        self.material = material.to(dtype, device, batch_shape=batch_shape)
        self.axes = axes
        self.frame: Optional[torch.Tensor] = None
        self.per_cell = False

        if axes is None:
            return
        R = axes.rotation(dtype, device, reference_points=reference_points)
        if R.dim() == 3:
            R = R[:, None]
        if batch_shape is not None:
            try:
                compatible = torch.broadcast_shapes(R.shape[:-2], batch_shape) == batch_shape
            except RuntimeError:
                compatible = False
            if not compatible:
                raise ValueError(f"material axes batch shape {tuple(R.shape[:-2])} does not "
                                 f"broadcast to cell/quadrature shape {tuple(batch_shape)}")
        eye = torch.eye(3, dtype=dtype, device=device)
        if R.dim() == 2 and torch.allclose(R, eye, atol=1e-14):
            return
        self.frame = R
        self.per_cell = R.dim() > 3

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        frame = "global axes" if self.frame is None else (
            "spatial frame" if self.per_cell else "uniform frame")
        return f"OrientedMaterial({self.material!r}, {frame})"

    def with_dtype(self, dtype: torch.dtype, device: torch.device) -> "OrientedMaterial":
        """The same material and frame in ``dtype``; keep it current with :meth:`refresh_from`."""
        twin = copy(self)
        twin.material = self.material.to(dtype, device)
        twin.frame = None if self.frame is None else self.frame.to(dtype)
        return twin

    def refresh_from(self, source: "OrientedMaterial") -> None:
        """Copy every tensor field of ``source``'s material into this copy's."""
        _copy_tensors(self.material, source.material)

    def response(self, E: torch.Tensor, cells: slice = slice(None),
                 tangent: bool = True, load_factor: float = 1.0,
                 time: float = 0.0, tangent_dtype: Optional[torch.dtype] = None
                 ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Stress and (optionally) the 9x9 tangent in the global frame;
        ``tangent_dtype`` lowers the tangent's precision only."""
        material = self.material.for_cells(cells).at_load(load_factor, time)
        if self.frame is None:
            if not tangent:
                return material.stress(E), None
            S, D = material.stress_and_tangent(E)
            D = D.reshape(D.shape[:-4] + (9, 9))
            return S, D if tangent_dtype is None else D.to(tangent_dtype)

        R =(self.frame[cells] if self.per_cell and self.frame.shape[0] != 1
             else self.frame)
        Q = MaterialAxes.voigt9_rotation(R)

        E_local = algebra.einsum("...mn,...n->...m", Q, E.flatten(-2)).reshape(E.shape)
        if not tangent:
            S_local = material.stress(E_local)
            S = algebra.einsum("...ma,...m->...a", Q, S_local.flatten(-2))
            return S.reshape(E.shape), None

        S_local, D_local = material.stress_and_tangent(E_local)
        S = algebra.einsum("...ma,...m->...a", Q, S_local.flatten(-2))
        D_local = D_local.reshape(D_local.shape[:-4] + (9, 9))
        if tangent_dtype is not None and tangent_dtype != E.dtype:
            Q, D_local = Q.to(tangent_dtype), D_local.to(tangent_dtype)
        D = algebra.einsum("...ma,...mn,...nb->...ab", Q, D_local, Q)
        if tangent_dtype is not None and tangent_dtype != E.dtype:
            # Restore major symmetry lost to low-precision roundoff.
            D =0.5 * (D + D.mT)
        return S.reshape(E.shape), D


class AugmentedLagrangian:
    r"""Mixed incompressibility with local pressure and dilatation fields.

    Pressure basis H: complete polynomials of degree ``p - 1`` (DG P1 for Q2).
    With M = integral(H H^T), b = integral(H (J-1)), the energy is
    ``lambda.b + kappa/2 b.M^-1.b``, updated ``lambda += kappa M^-1 b``; J = 1
    holds in these moments only.  :meth:`stiffness` adds the nonlocal tangent.
    """

    def __init__(self, bulk_modulus: float, points: torch.Tensor,
                 weights: torch.Tensor, degree: int) -> None:
        self.kappa = float(bulk_modulus)
        if not 0.0 < self.kappa < float("inf"):
            raise ValueError("bulk_modulus must be finite and positive")
        if degree < 0:
            raise ValueError("pressure degree must be non-negative")
        powers = [(i, j, k) for n in range(degree + 1)
                  for i in range(n + 1) for j in range(n - i + 1)
                  for k in [n - i - j]]
        self.basis = torch.stack([
            points[:, 0]**i * points[:, 1]**j * points[:, 2]**k
            for i, j, k in powers], dim=-1)
        self.weights = weights
        weighted = weights[..., None] * self.basis
        mass = algebra.einsum("qm,eqn->emn", self.basis, weighted)
        self.mass_inverse = torch.linalg.inv(mass)
        self.projector = torch.linalg.solve(mass, weighted.mT)
        self.multiplier = weights.new_zeros(weights.shape[0], len(powers))

    def __repr__(self) -> str:
        return (f"AugmentedLagrangian(kappa={self.kappa}, "
                f"pressure_modes={self.basis.shape[1]})")

    def coefficients(self, J: torch.Tensor, cells: slice = slice(None)):
        """Coefficients of the physical-volume projection of J-1."""
        return algebra.einsum("emq,eq->em", self.projector[cells], J - 1.0)

    def residual(self, J: torch.Tensor) -> torch.Tensor:
        """Projected volume violation evaluated at the integration points."""
        return self.coefficients(J) @ self.basis.mT

    def response(self, F: torch.Tensor, cells: slice = slice(None),
                 tangent: bool = True):
        """Pressure stress, its derivative at fixed pressure, and ``J``; non-finite if invalid."""
        C = F.mT @ F
        J = algebra.det(F)
        Cinv = algebra.inv_ex(C)[0]
        pressure = (self.multiplier[cells]
                    + self.kappa*self.coefficients(J, cells)) @ self.basis.mT
        gJ = pressure * J
        S = gJ[..., None, None] * Cinv
        if not tangent:
            return S, None, J
        cc = Cinv[..., :, :, None, None] * Cinv[..., None, None, :, :]
        cx = (Cinv[..., :, None, :, None] * Cinv[..., None, :, None, :]
              + Cinv[..., :, None, None, :] * Cinv[..., None, :, :, None])
        D = gJ[..., None, None, None, None] * (cc - cx)
        return S, D.flatten(-4, -3).flatten(-2, -1), J

    def stiffness(self, F: torch.Tensor, dNdX: torch.Tensor,
                  cells: slice = slice(None)) -> torch.Tensor:
        """Consistent condensed dilatational stiffness kappa B^T M^-1 B."""
        J = algebra.det(F)
        inverse = algebra.inv_ex(F)[0]
        B = algebra.einsum("eq,eqIi,eqaI,qm->emai",
                         self.weights[cells]*J, inverse, dNdX, self.basis)
        B = B.flatten(-2)
        return self.kappa * (B.mT @ self.mass_inverse[cells] @ B)

    def update(self, J: torch.Tensor) -> None:
        self.multiplier.add_(self.kappa*self.coefficients(J))

    def reset(self) -> None:
        self.multiplier.zero_()
