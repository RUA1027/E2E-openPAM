# -*- coding: utf-8 -*-
"""
K-step unrolled FISTA / PnP-FISTA for openPAM (the "physical unrolled network" R^(K)_{theta, psi}).

One block, identical to openPAM's Solver_PnP_FISTA (Feng et al.) when all parameters take their default values:
    g^k     = A^T (A z^k - y)
    u^k     = z^k - eta_k g^k
    x^{k+1} = prox_k(u^k)          prox = soft-threshold(., lam * eta_k)      ('l1'  : classical FISTA / LASSO)
                                   prox = D_omega(., sigma = lam * eta_k)      ('pnp' : frozen pretrained denoiser)
    z^{k+1} = x^{k+1} + beta_k (x^{k+1} - x^k)
with openPAM defaults eta_k = 1/L, beta_k = (t_k - 1)/t_{k+1} (Nesterov/FISTA), lam = 5e-3, x^0 = measurement.

Trainable (progressively unlocked) parameters, all optional:
    lam      (inverse-problem hyper-parameter, changes the inner optimum)    lam    = softplus(raw_lam)
    eta_k    (finite-K trajectory, learned optimiser)                          eta_k  = (2/L) * sigmoid(raw_eta_k)
    beta_k   (finite-K trajectory, learned optimiser)                          beta_k = sigmoid(raw_beta_k)
The (0, 2/L) bound on eta keeps every gradient step non-expansive for any learned value (stability for any K).
Denoiser weights are never trained.  Gradient checkpointing per iteration keeps memory O(1) in K without changing
the finite-K objective (unlike truncated back-propagation).
"""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .denoisers import soft_threshold


def fista_betas(K):
    """Classical FISTA momentum sequence beta_k = (t_k - 1) / t_{k+1}, t_0 = 1 (as in openPAM)."""
    t = 1.0
    out = []
    for _ in range(K):
        t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
        out.append((t - 1) / t_new)
        t = t_new
    return out


def _logit(p, eps=1e-12):
    # eps tiny: FISTA's beta_0 = 0 must be represented (sigmoid(-27.6) ~ 1e-12), otherwise the default solver
    # deviates systematically from openPAM's (an early version used 1e-4, i.e. beta_0 = 1e-4)
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def _inv_softplus(v):
    return math.log(math.expm1(v))


class UnrolledFISTA(nn.Module):
    def __init__(self, K, L, reg='l1', denoiser=None, lam=5e-3, learn_lam=False, learn_eta=False, learn_beta=False,
                 init='zero', positivity=False, ckpt=True, grad_last=0):
        """
        Args:
            K        : number of unrolled iterations used in training (can be overridden at call time).
            L        : Lipschitz constant of the data-term gradient (OpenPAMOperator.lipschitz()).
            reg      : 'l1' (soft threshold) or 'pnp' (frozen denoiser passed as `denoiser`).
            lam      : regularisation weight (openPAM default 5e-3); the per-step strength is lam * eta_k.
            init     : x^0 = 'zero' | 'adjoint' (eta A^T y) | 'measurement' (y itself, openPAM's choice).
            positivity : clamp x >= 0 after every prox (openPAM: False).
            ckpt     : gradient checkpoint each iteration when gradients are required.
            grad_last: if > 0, only the last `grad_last` iterations are differentiated (truncated back-propagation:
                       the first K - grad_last iterations run under no_grad).  Lets a long deployed solver (e.g.
                       openPAM's 60 iterations) be trained at affordable memory/compute, at the price of a
                       truncation bias that decays geometrically if the iteration is locally contractive
                       (Shaban et al. 2019).  0 = exact finite-K gradient (default).
        """
        super().__init__()
        if reg == 'pnp' and denoiser is None:
            raise ValueError('reg="pnp" needs a denoiser')
        self.K, self.L, self.reg = int(K), float(L), reg
        self.denoiser = denoiser
        self.init, self.positivity, self.ckpt = init, positivity, ckpt
        self.grad_last = int(grad_last)
        self.raw_lam = nn.Parameter(torch.tensor(_inv_softplus(lam)), requires_grad=learn_lam)
        self.raw_eta = nn.Parameter(torch.zeros(self.K), requires_grad=learn_eta)       # sigmoid(0) * 2/L = 1/L
        self.raw_beta = nn.Parameter(torch.tensor([_logit(b) for b in fista_betas(self.K)]),
                                     requires_grad=learn_beta)
        self.learn_beta = learn_beta

    # ------------------------------------------------------------------ parameters
    def set_trainable(self, lam=None, eta=None, beta=None):
        if lam is not None:
            self.raw_lam.requires_grad_(lam)
        if eta is not None:
            self.raw_eta.requires_grad_(eta)
        if beta is not None:
            self.raw_beta.requires_grad_(beta)
            self.learn_beta = beta

    def lam(self):
        return nn.functional.softplus(self.raw_lam)

    def etas(self, K):
        eta = (2.0 / self.L) * torch.sigmoid(self.raw_eta)
        if K > eta.numel():                       # extrapolation beyond the trained depth: repeat the last value
            eta = torch.cat([eta, eta[-1:].expand(K - eta.numel())])
        return eta[:K]

    def betas(self, K):
        """Momentum schedule for K iterations.  Beyond the trained depth K_t the classical FISTA sequence is
        continued, shifted by the learned deviation of the LAST TRAINABLE entry beta_{K_t-2} (beta_{K_t-1} only
        produces z^{K_t}, which is never used, so it never receives a gradient).  The rule depends only on the
        parameter values: with untouched (FISTA-initialised) parameters it reproduces FISTA exactly, so merely
        enabling learn_beta cannot change the extrapolated solver."""
        beta = torch.sigmoid(self.raw_beta)
        Kt = beta.numel()
        if K > Kt:
            ref = fista_betas(K)
            dev = beta[Kt - 2] - ref[Kt - 2] if Kt >= 2 else beta.new_zeros(())
            tail = torch.tensor(ref[Kt:], device=beta.device, dtype=beta.dtype) + dev
            beta = torch.cat([beta, tail.clamp(0.0, 0.9999)])
        return beta[:K]

    def summary(self):
        with torch.no_grad():
            return {'lam': float(self.lam()), 'eta*L': (self.etas(self.K) * self.L).tolist(),
                    'beta': self.betas(self.K).tolist()}

    # ------------------------------------------------------------------ iteration
    def _prox(self, u, strength):
        if self.reg == 'l1':
            return soft_threshold(u, strength)
        return self.denoiser(u, strength)

    def _step(self, x, z, y, eta, beta, lam, op):
        grad = op.At(op.A(z) - y)
        u = z - eta * grad
        xn = self._prox(u, lam * eta)
        if self.positivity:
            xn = torch.clamp(xn, min=0.0)
        zn = xn + beta * (xn - x)
        return xn, zn

    def forward(self, y, op, K=None, x0=None, return_traj=False, traj_every=1):
        K = self.K if K is None else int(K)
        eta, beta, lam = self.etas(K), self.betas(K), self.lam()
        if x0 is not None:
            x = x0
        elif self.init == 'zero':
            x = torch.zeros_like(y)
        elif self.init == 'adjoint':
            x = op.At(y) / self.L
        elif self.init == 'measurement':
            x = y
        else:
            raise ValueError(self.init)
        z = x
        traj = []
        grad_on = torch.is_grad_enabled()
        use_ckpt = self.ckpt and grad_on
        n_free = max(0, K - self.grad_last) if (self.grad_last > 0 and grad_on) else 0
        for k in range(K):
            if k < n_free:
                with torch.no_grad():
                    x, z = self._step(x, z, y, eta[k], beta[k], lam, op)
            elif use_ckpt:
                x, z = checkpoint(self._step, x, z, y, eta[k], beta[k], lam, op, use_reentrant=False)
            else:
                x, z = self._step(x, z, y, eta[k], beta[k], lam, op)
            if return_traj and ((k + 1) % traj_every == 0 or k == K - 1):
                traj.append(x.detach())
        return (x, traj) if return_traj else x


def objective(x, y, op):
    """Data-fidelity value 0.5 ||y - A x||^2 per batch element (openPAM's convergence monitor)."""
    r = y - op.A(x)
    return 0.5 * torch.sum(r ** 2, dim=tuple(range(1, r.dim())))
