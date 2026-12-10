"""Krylov solvers for :mod:`torchcor.mechanics`; their preconditioners are in
:mod:`torchcor.mechanics.preconditioner`.

The tangent is sparse CSR on its device; no dense matrix is formed.  Work
vectors are allocated once per solve and updated in place; the convergence
test runs on device and is read back only every ``check_interval`` iterations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import copy
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from torchcor.mechanics.preconditioner import (
    BlockJacobiPreconditioner, JacobiPreconditioner, Preconditioner,
)


__all__ = ["KrylovResult", "KrylovSolver", "ConjugateGradient", "BiCGStab", "GMRES"]


@dataclass
class KrylovResult:
    x: torch.Tensor
    iterations: int
    residual: float
    converged: bool
    #: CG met negative curvature: ``x`` is the last iterate before it, a
    #: descent direction for Newton-CG rather than a solution.
    truncated: bool = False


class KrylovSolver(ABC):
    """Preconditioned Krylov solver operating on a torch sparse CSR matrix.

    Parameters
    ----------
    rtol, atol:
        Tolerances on the true residual ``|b - A x|``.  ``rtol`` much below
        ``1e-8`` is not reliably attainable (the recursive residual drifts).
    check_interval:
        How often the on-device convergence test is read back to the host;
        converged updates are frozen on device until then.
    """

    def __init__(self, preconditioner: Optional[Preconditioner] = None,
                 rtol: float = 1e-8, atol: float = 1e-14,
                 max_iter: int = 5000, check_interval: int = 10) -> None:
        self.preconditioner = preconditioner or BlockJacobiPreconditioner()
        self.rtol = float(rtol)
        self.atol = float(atol)
        if not (np.isfinite(self.rtol) and self.rtol >= 0
                and np.isfinite(self.atol) and self.atol >= 0):
            raise ValueError("Krylov tolerances must be finite and non-negative")
        if self.rtol == 0 and self.atol == 0:
            raise ValueError("at least one Krylov tolerance must be positive")
        if not isinstance(max_iter, (int, np.integer)) or max_iter < 0:
            raise ValueError("max_iter must be a non-negative integer")
        if not isinstance(check_interval, (int, np.integer)) or check_interval < 1:
            raise ValueError("check_interval must be a positive integer")
        self.max_iter = int(max_iter)
        self.check_interval = int(check_interval)

    @abstractmethod
    def solve(self, A: torch.Tensor, b: torch.Tensor,
              x0: Optional[torch.Tensor] = None) -> KrylovResult:
        ...

    @staticmethod
    def _true_residual(A: torch.Tensor, b: torch.Tensor,
                       x: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(b - A @ x)

    def _target(self, b: torch.Tensor, scale: float = 1.0) -> float:
        """Stopping threshold, in the units of the scaled system."""
        return max(self.atol / scale, self.rtol * float(torch.linalg.vector_norm(b)))

    @staticmethod
    def _accept(residual: float, target: float) -> bool:
        """Success needs a finite residual meeting a finite target (not ``inf <= inf``)."""
        return np.isfinite(residual) and np.isfinite(target) and residual <= target

    def _scale_of(self, b: torch.Tensor) -> Optional[float]:
        """``max|b|``, to keep the norm of a huge ``b`` finite; ``None`` if ``b`` is
        not finite.  ``A`` is not scaled."""
        scale = float(b.abs().amax())
        if not np.isfinite(scale):
            return None
        # The atol floor keeps atol/scale representable for subnormal b.
        return 1.0 if scale == 0.0 else max(scale, self.atol)

    def _finish(self, A, b, x, iterations, scale, target,
                allow_success=True) -> KrylovResult:
        """Verify the true residual and the returned, rescaled solution."""
        result = x*scale
        residual, finite = torch.stack([
            self._true_residual(A, b, x),
            torch.isfinite(result).all().to(b.dtype)]).tolist()
        physical_residual = residual*scale
        if not finite or not np.isfinite(physical_residual):
            return KrylovResult(torch.zeros_like(x), iterations, float("inf"), False)
        return KrylovResult(result, iterations, physical_residual,
                            allow_success and self._accept(residual, target))

    def _due(self, it: int) -> bool:
        """Read the test back every iteration at first, then every ``check_interval``."""
        return (it <= self.check_interval or it % self.check_interval == 0
                or it == self.max_iter)

    @staticmethod
    def _safe_div(num: torch.Tensor, den: torch.Tensor,
                  one: torch.Tensor) -> torch.Tensor:
        """Guard inactive zero denominators; callers flag actual breakdowns."""
        zero = den == 0
        return torch.where(zero, 0.0, num) / torch.where(zero, one, den)


class ConjugateGradient(KrylovSolver):
    """Preconditioned conjugate gradients for symmetric positive-definite systems.

    The curvature ``p . A p`` is monitored on device; when it turns non-positive
    (indefinite tangent) the solve stops and returns the current iterate marked
    ``truncated`` -- the Steihaug rule of Newton-CG (Nocedal and Wright 2006,
    Alg. 7.1) -- or the preconditioned residual if no step was taken.
    Convergence is confirmed on the true residual.
    """

    def solve(self, A: torch.Tensor, b: torch.Tensor,
              x0: Optional[torch.Tensor] = None) -> KrylovResult:
        scale = self._scale_of(b)
        if scale is None:
            return KrylovResult(torch.zeros_like(b), 0, float("inf"), False)
        if scale != 1.0:
            b = b / scale
            x0 = None if x0 is None else x0 / scale

        x = torch.zeros_like(b) if x0 is None else x0.clone()
        r = b - A @ x
        target = self._target(b, scale)

        res_dev = torch.linalg.vector_norm(r)
        res = float(res_dev)
        if self._accept(res, target):
            return self._finish(A, b, x, 0, scale, target)
        if not np.isfinite(res) or self.max_iter == 0:
            return self._finish(A, b, x, 0, scale, target, allow_success=False)

        z = self.preconditioner.apply(r)
        p = z.clone()
        checkpoint = x.clone()
        rz = torch.dot(r, z)
        one = torch.ones((), dtype=b.dtype, device=b.device)
        running = torch.ones((), dtype=torch.bool, device=b.device)
        breakdown = torch.zeros_like(running)

        it = 0
        for it in range(1, self.max_iter + 1):
            Ap = A @ p
            pAp = torch.dot(p, Ap)
            bad = ((pAp <= 0) | (rz <= 0)
                   | ~torch.isfinite(pAp) | ~torch.isfinite(rz))
            breakdown.logical_or_(running & bad)
            running.logical_and_(~breakdown)
            alpha = torch.where(running, self._safe_div(rz, pAp, one), 0.0)

            x.addcmul_(p, alpha)
            r.addcmul_(Ap, alpha, value=-1.0)

            res_dev = torch.linalg.vector_norm(r)
            running.logical_and_(res_dev > target)
            if self._due(it):
                # One host transfer for the stopping and definiteness tests.
                res, failed = torch.stack([res_dev, breakdown.to(b.dtype)]).tolist()
                if not np.isfinite(res):
                    return self._finish(A, b, checkpoint, it, scale, target,
                                        allow_success=False)
                if failed:
                    # Newton-CG: last iterate, or steepest descent if still zero.
                    direction = x if bool((x != 0).any()) else \
                        self.preconditioner.apply(b - A @ x)
                    result = self._finish(A, b, direction, it, scale, target,
                                          allow_success=False)
                    result.truncated = bool(torch.isfinite(result.x).all())
                    return result
                if self._accept(res, target):
                    break
                checkpoint.copy_(x)

            self.preconditioner.apply(r, out=z)
            rz_new = torch.dot(r, z)
            p.mul_(self._safe_div(rz_new, rz, one)).add_(z)
            rz = rz_new

        return self._finish(A, b, x, it, scale, target)


class _BiCGStabState:
    """Fixed work buffers shared by eager execution and optional CUDA graphs."""

    def __init__(self, A, preconditioner, block_size, capture_enabled):
        self.capture_enabled = capture_enabled
        self.A = A
        self.preconditioner = preconditioner
        if capture_enabled:
            self.A = torch.sparse_csr_tensor(
                A.crow_indices(), A.col_indices(), A.values().clone(), size=A.shape,
                dtype=A.dtype, device=A.device, check_invariants=False)
            self.preconditioner = copy(preconditioner)
            for name, value in vars(preconditioner).items():
                if isinstance(value, torch.Tensor):
                    setattr(self.preconditioner, name, value.clone())
        self.block_size = block_size
        self.graph = None
        self.vectors = {name: torch.empty(A.shape[0], dtype=A.dtype, device=A.device)
                        for name in ("x", "r", "r0", "p", "v", "y", "z", "s", "t")}
        self.scalars = {name: torch.empty((), dtype=A.dtype, device=A.device)
                        for name in ("rho", "alpha", "omega", "residual", "target", "rho_scale")}
        self.flags = {name: torch.zeros((), dtype=torch.bool, device=A.device)
                      for name in ("running", "breakdown", "rho_breakdown")}
        self.one = torch.ones((), dtype=A.dtype, device=A.device)

    def sync_problem(self, A, preconditioner):
        if not self.capture_enabled:
            self.A, self.preconditioner = A, preconditioner
            return
        self.A.values().copy_(A.values())
        for name, value in vars(preconditioner).items():
            if isinstance(value, torch.Tensor):
                getattr(self.preconditioner, name).copy_(value)

    def reset(self, x, residual, norm, target):
        self.vectors["x"].copy_(x)
        self.vectors["r"].copy_(residual)
        self.scalars["target"].fill_(target)
        self.restart(norm)

    def restart(self, norm):
        v, s, f = self.vectors, self.scalars, self.flags
        v["r0"].copy_(v["r"])
        v["p"].zero_()
        v["v"].zero_()
        for name in ("rho", "alpha", "omega"):
            s[name].fill_(1.0)
        s["residual"].fill_(norm)
        s["rho_scale"].fill_(torch.finfo(self.A.dtype).eps*norm)
        f["running"].fill_(True)
        f["breakdown"].zero_()
        f["rho_breakdown"].zero_()

    def step(self):
        v, s, f = self.vectors, self.scalars, self.flags
        divide = BiCGStab._safe_div
        rho_new = torch.dot(v["r0"], v["r"])
        f["rho_breakdown"].logical_or_(
            f["running"] & (rho_new.abs() <= s["rho_scale"]*s["residual"]))
        f["running"].logical_and_(~f["rho_breakdown"])
        beta = divide(rho_new, s["rho"], self.one)*divide(s["alpha"], s["omega"], self.one)
        beta = torch.where(f["running"], beta, 0.0)
        v["p"].addcmul_(v["v"], s["omega"], value=-1.0).mul_(beta).add_(v["r"])
        s["rho"].copy_(rho_new)
        self.preconditioner.apply(v["p"], out=v["y"])
        torch.mv(self.A, v["y"], out=v["v"])
        denominator = torch.dot(v["r0"], v["v"])
        f["breakdown"].logical_or_(
            f["running"] & ((denominator == 0) | ~torch.isfinite(denominator)))
        f["running"].logical_and_(~f["breakdown"])
        s["alpha"].copy_(torch.where(
            f["running"], divide(s["rho"], denominator, self.one), 0.0))
        v["s"].copy_(v["r"]).addcmul_(v["v"], s["alpha"], value=-1.0)
        v["x"].addcmul_(v["y"], s["alpha"])
        self.preconditioner.apply(v["s"], out=v["z"])
        torch.mv(self.A, v["z"], out=v["t"])
        ts, tt = torch.dot(v["t"], v["s"]), torch.dot(v["t"], v["t"])
        s["omega"].copy_(torch.where(f["running"], divide(ts, tt, self.one), 0.0))
        v["x"].addcmul_(v["z"], s["omega"])
        v["r"].copy_(v["s"]).addcmul_(v["t"], s["omega"], value=-1.0)
        s["residual"].copy_(torch.linalg.vector_norm(v["r"]))
        bad_omega = ((ts == 0) | (tt == 0) | ~torch.isfinite(ts) | ~torch.isfinite(tt))
        f["breakdown"].logical_or_(
            f["running"] & (s["residual"] > s["target"]) & bad_omega)
        f["running"].logical_and_((s["residual"] > s["target"]) & ~f["breakdown"])

    def capture(self):
        buffers = {**self.vectors, **self.scalars, **self.flags}
        saved = {name: tensor.clone() for name, tensor in buffers.items()}
        stream = torch.cuda.Stream(device=self.A.device)
        stream.wait_stream(torch.cuda.current_stream(self.A.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.step()
        torch.cuda.current_stream(self.A.device).wait_stream(stream)
        for name, tensor in buffers.items():
            tensor.copy_(saved[name])
        stream.wait_stream(torch.cuda.current_stream(self.A.device))
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            for _ in range(self.block_size):
                self.step()
        for name, tensor in buffers.items():
            tensor.copy_(saved[name])
        torch.cuda.synchronize(self.A.device)


class BiCGStab(KrylovSolver):
    """Right-preconditioned BiCGStab for a general non-symmetric CSR matrix.

    Templates recurrence (Barrett et al. 1994).  Lost shadow-residual
    orthogonality restarts; a zero alpha denominator or omega before convergence
    is a breakdown (last inspected iterate, failed).  Convergence is confirmed
    on the true residual, restarting from it if needed.  ``use_cuda_graph``
    replays ``check_interval`` iterations as one CUDA graph for the built-in
    Jacobi preconditioners, once a solve exceeds ``check_interval`` iterations.
    """

    max_replacements: int = 8

    def __init__(self, preconditioner: Optional[Preconditioner] = None,
                 rtol: float = 1e-8, atol: float = 1e-14,
                 max_iter: int = 5000, check_interval: int = 10,
                 use_cuda_graph: bool = True) -> None:
        super().__init__(preconditioner, rtol, atol, max_iter, check_interval)
        self.use_cuda_graph = bool(use_cuda_graph)
        self._state = None
        self._signature = None

    def solve(self, A, b, x0=None):
        scale = self._scale_of(b)
        if scale is None:
            return KrylovResult(torch.zeros_like(b), 0, float("inf"), False)
        if scale != 1.0:
            b = b/scale
            x0 = None if x0 is None else x0/scale
        x = torch.zeros_like(b) if x0 is None else x0.clone()
        r = b - A @ x
        target = self._target(b, scale)
        norm = float(torch.linalg.vector_norm(r))
        if self._accept(norm, target):
            return self._finish(A, b, x, 0, scale, target)
        if not np.isfinite(norm) or self.max_iter == 0:
            return self._finish(A, b, x, 0, scale, target, allow_success=False)
        capture_enabled = (self.use_cuda_graph and A.is_cuda
                           and type(self.preconditioner) in
                           (JacobiPreconditioner, BlockJacobiPreconditioner))
        buffers = tuple((name, value.shape, value.dtype, value.device)
                        for name, value in vars(self.preconditioner).items()
                        if isinstance(value, torch.Tensor))
        signature = (A.crow_indices().data_ptr(), A.col_indices().data_ptr(),
                     A.shape, A.dtype, A.device, type(self.preconditioner),
                     buffers, self.check_interval, capture_enabled)
        if self._state is None or self._signature != signature:
            self._state = _BiCGStabState(
                A, self.preconditioner, self.check_interval, capture_enabled)
            self._signature = signature
        state = self._state
        state.sync_problem(A, self.preconditioner)
        state.reset(x, r, norm, target)
        v, scalars, flags = state.vectors, state.scalars, state.flags
        checkpoint = x.clone()
        replacements, iterations = 0, 0
        while iterations < self.max_iter:
            if (state.capture_enabled and iterations >= self.check_interval
                    and self.max_iter - iterations >= self.check_interval):
                if state.graph is None:
                    state.capture()
                state.graph.replay()
                iterations += self.check_interval
            else:
                state.step()
                iterations += 1
                if not self._due(iterations):
                    continue
            norm, failed, rho_bad = torch.stack([
                scalars["residual"], flags["breakdown"].to(b.dtype),
                flags["rho_breakdown"].to(b.dtype)]).tolist()
            if not np.isfinite(norm) or failed:
                return self._finish(A, b, checkpoint, iterations, scale, target,
                                    allow_success=False)
            if self._accept(norm, target) or rho_bad:
                r_true = b - A @ v["x"]
                norm = float(torch.linalg.vector_norm(r_true))
                if self._accept(norm, target):
                    break
                if not np.isfinite(norm):
                    return self._finish(A, b, checkpoint, iterations, scale, target,
                                        allow_success=False)
                if not rho_bad:
                    if replacements >= self.max_replacements:
                        break
                    replacements += 1
                checkpoint.copy_(v["x"])
                v["r"].copy_(r_true)
                state.restart(norm)
            else:
                checkpoint.copy_(v["x"])
        return self._finish(A, b, v["x"], iterations, scale, target)


class GMRES(KrylovSolver):
    """Restarted, right-preconditioned GMRES(m) for a general non-symmetric CSR matrix.

    Saad and Schultz (1986); Saad (2003), Alg. 9.5.  Minimises the residual over
    each cycle with no breakdown short of the exact solution, at the cost of
    ``restart + 1`` basis vectors.  Classical Gram-Schmidt twice (Giraud et al.
    2005) on device; Givens rotations on the host, one transfer per iteration.
    Each cycle's result is confirmed on the true residual.
    """

    def __init__(self, preconditioner: Optional[Preconditioner] = None,
                 rtol: float = 1e-8, atol: float = 1e-14,
                 max_iter: int = 5000, check_interval: int = 10,
                 restart: int = 30) -> None:
        super().__init__(preconditioner, rtol, atol, max_iter, check_interval)
        if not isinstance(restart, (int, np.integer)) or restart < 1:
            raise ValueError("restart must be a positive integer")
        self.restart = int(restart)

    def solve(self, A, b, x0=None):
        scale = self._scale_of(b)
        if scale is None:
            return KrylovResult(torch.zeros_like(b), 0, float("inf"), False)
        if scale != 1.0:
            b = b/scale
            x0 = None if x0 is None else x0/scale
        x = torch.zeros_like(b) if x0 is None else x0.clone()
        target = self._target(b, scale)
        m = self.restart
        V = torch.empty(m + 1, b.shape[0], dtype=b.dtype, device=b.device)
        z = torch.empty_like(b)
        iterations = 0
        while True:
            r = b - A @ x
            beta = float(torch.linalg.vector_norm(r))
            if self._accept(beta, target):
                break
            if not np.isfinite(beta) or iterations >= self.max_iter:
                return self._finish(A, b, x, iterations, scale, target, allow_success=False)
            V[0] = r / beta
            H = np.zeros((m + 1, m))
            cs, sn = np.zeros(m), np.zeros(m)
            g = np.zeros(m + 1)
            g[0] = beta
            k = 0
            for j in range(m):
                self.preconditioner.apply(V[j], out=z)
                w = A @ z
                basis = V[:j + 1]
                h = torch.mv(basis, w)
                w -= torch.mv(basis.T, h)
                h2 = torch.mv(basis, w)                 # second pass: keeps V orthonormal
                w -= torch.mv(basis.T, h2)
                h += h2
                norm = torch.linalg.vector_norm(w)
                column = torch.cat([h, norm.reshape(1)]).tolist()
                iterations += 1
                k = j + 1
                if not np.all(np.isfinite(column)):
                    return self._finish(A, b, x, iterations, scale, target, allow_success=False)
                H[:j + 2, j] = column
                for i in range(j):                      # earlier rotations on the new column
                    H[i, j], H[i + 1, j] = (cs[i]*H[i, j] + sn[i]*H[i + 1, j],
                                            -sn[i]*H[i, j] + cs[i]*H[i + 1, j])
                denominator = np.hypot(H[j, j], H[j + 1, j])
                cs[j], sn[j] = ((1.0, 0.0) if denominator == 0.0 else
                                (H[j, j]/denominator, H[j + 1, j]/denominator))
                H[j, j], H[j + 1, j] = cs[j]*H[j, j] + sn[j]*H[j + 1, j], 0.0
                g[j], g[j + 1] = cs[j]*g[j], -sn[j]*g[j]
                happy = column[-1] <= np.finfo(float).eps*beta     # exact solution in the basis
                if happy or self._accept(abs(g[j + 1]), target) or iterations >= self.max_iter:
                    break
                V[j + 1] = w / norm
            # Back-substitution on the triangular part, then x += M^-1 V y.
            y = np.zeros(k)
            for i in range(k - 1, -1, -1):
                if H[i, i] == 0.0:
                    return self._finish(A, b, x, iterations, scale, target, allow_success=False)
                y[i] = (g[i] - H[i, i + 1:k] @ y[i + 1:]) / H[i, i]
            update = torch.mv(V[:k].T, torch.as_tensor(y, dtype=b.dtype, device=b.device))
            x += self.preconditioner.apply(update)
        return self._finish(A, b, x, iterations, scale, target)
