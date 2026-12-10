import time

import torch

from torchcor.electrophysiology.bidomain import Bidomain


class PseudoBidomain(Bidomain):
    def _parabolic_conductivity(self):
        return self.sigma_m

    def step(self, u, t, a_tol, r_tol, max_iter, verbose=False):
        """:meth:`Bidomain.step` with no ``phi_e`` in the parabolic system: ``phi_e`` is solved
        only in a step that starts at a frame, from that frame's ``Vm``."""
        ionic_time = electric_time = self.ellip_time = 0.0
        timed = verbose and self.device.type == "cuda"
        if verbose:
            if timed:
                torch.cuda.synchronize()
            start_time = time.time()
        t_mid = t - 0.5 * self.dt
        u = u.to(torch.float64)

        ### elliptic, at a frame only ###
        self.ellip_iter = 0
        if (round(t / self.dt) - 1) % round(self.snapshot_interval / self.dt) == 0:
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

        ### parabolic: Crank-Nicolson from v ###
        b = self.Cm * (self.M @ v) - self.dt * (self.K_i @ ((1.0 - self.theta) * v))
        u, n_iter = self.cg.solve(b, a_tol=a_tol, r_tol=r_tol, max_iter=max_iter)
        if verbose:
            if timed:
                torch.cuda.synchronize()
            electric_time = time.time() - start_time + self.ellip_time

        return u, n_iter, ionic_time, electric_time
