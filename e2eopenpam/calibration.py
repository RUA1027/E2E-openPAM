# -*- coding: utf-8 -*-
"""
Calibration of the differentiable optical model against the PSF stacks shipped with openPAM (Stage-1 "PSF
consistency test"), and model-based phase retrieval of phase masks from measured / simulated PSF stacks.

1. fit_clear_pupil_scale : a clear circular pupil has only two dimensionless degrees of freedom on a pixel grid,
   s = NA * dx / lambda (lateral) and a = NA^2 * dz / (n * lambda) (axial).  Grid search against the shipped
   Gaussian stack identifies them and tests the intensity-vs-amplitude hypothesis (exponent p of |U|^2p).
2. retrieve_phase       : pixel-wise phase retrieval  theta* = argmax_theta mean_z cos(g_theta(z), g_ref(z))
   with the point-sampled MFT engine (matches how the shipped stacks were sampled), multi-start, Adam.
"""
import math

import torch

from . import optics


def cos_sim_slices(a, b, eps=1e-12):
    a = a.reshape(a.shape[0], -1)
    b = b.reshape(b.shape[0], -1)
    return torch.sum(a * b, 1) / (a.norm(dim=1) * b.norm(dim=1) + eps)


def prepare_reference(stack_raw):
    """Shipped stacks have a constant background floor (~20 counts): subtract the global minimum, no power."""
    a = stack_raw.double()
    return (a - a.min()).float()


def fit_clear_pupil_scale(stack_raw, zc=100, exclude=(100,), z_step=3, dz_halfrange=90,
                          dx_grid=None, dz_grid=None, powers=(0.5, 1.0, 2.0), wavelength=0.532, NA=0.2, M=96):
    """Grid search of (dx, dz, p) maximising mean per-slice cosine similarity between |U|^(2p) (p=1: intensity,
    p=0.5: amplitude, p=2: intensity squared) and the reference stack.  Returns (best dict, full table)."""
    ref = prepare_reference(stack_raw)
    W = ref.shape[-1]
    zsel = [k for k in range(zc - dz_halfrange, zc + dz_halfrange + 1, z_step) if k not in exclude and 0 <= k < ref.shape[0]]
    refs = ref[zsel]
    dx_grid = dx_grid if dx_grid is not None else torch.arange(1.0, 3.01, 0.1).tolist()
    dz_grid = dz_grid if dz_grid is not None else torch.arange(2.0, 4.01, 0.1).tolist()
    theta = torch.zeros(M, M)
    table = []
    for dx in dx_grid:
        for dz in dz_grid:
            z_um = torch.tensor([(k - zc) * dz for k in zsel])
            I = optics.psf_mft_point(theta, z_um, W, wavelength, NA, 1.0, dx, normalize='none')
            for p in powers:
                c = cos_sim_slices(I ** p, refs).mean().item()
                table.append({'dx': round(dx, 3), 'dz': round(dz, 3), 'p': p, 'cos': c})
    best = max(table, key=lambda r: r['cos'])
    best['s=NA*dx/lam'] = NA * best['dx'] / wavelength
    best['a=NA^2*dz/lam'] = NA ** 2 * best['dz'] / wavelength
    return best, table


def per_slice_similarity(theta, stack_raw, dx, dz, zc=100, wavelength=0.532, NA=0.2, p=1.0, center=None):
    ref = prepare_reference(stack_raw)
    W = ref.shape[-1]
    z_um = (torch.arange(ref.shape[0]) - zc).double() * dz
    I = optics.psf_mft_point(theta, z_um, W, wavelength, NA, 1.0, dx, center=center, normalize='none')
    return cos_sim_slices(I ** p, ref)


def retrieve_phase(stack_raw, inits, dx=2.0, dz=3.0, zc=100, z_halfrange=60, exclude=(100,), z_step=1,
                   wavelength=0.532, NA=0.2, iters=1500, lr=0.05, tv_weight=0.0, p=1.0, center=None, log_every=250,
                   device='cpu', verbose=True):
    """Multi-start pixel-wise phase retrieval.  `inits` maps a name to an (M, M) phase.  Returns
    dict(best_name, theta, cos_mean, history{name: [...]}, results{name: cos_mean})."""
    ref = prepare_reference(stack_raw).to(device)
    W = ref.shape[-1]
    zsel = [k for k in range(zc - z_halfrange, zc + z_halfrange + 1, z_step) if k not in exclude and 0 <= k < ref.shape[0]]
    refs = ref[zsel]
    refs = refs / refs.norm(dim=(-2, -1), keepdim=True)
    z_um = torch.tensor([(k - zc) * dz for k in zsel], device=device, dtype=torch.float64)
    results, hist, thetas = {}, {}, {}
    for name, th0 in inits.items():
        th = torch.nn.Parameter(th0.clone().float().to(device))
        opt = torch.optim.Adam([th], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr * 0.05)
        h = []
        for it in range(iters):
            opt.zero_grad()
            I = optics.psf_mft_point(th, z_um, W, wavelength, NA, 1.0, dx, center=center, normalize='none')
            I = I ** p
            c = cos_sim_slices(I, refs)
            loss = 1 - c.mean()
            if tv_weight > 0:
                loss = loss + tv_weight * (torch.mean(torch.diff(th, dim=0) ** 2) + torch.mean(torch.diff(th, dim=1) ** 2))
            loss.backward()
            opt.step()
            sched.step()
            if it % log_every == 0 or it == iters - 1:
                cm, cmin = c.detach().mean().item(), c.detach().min().item()
                h.append((it, cm))
                if verbose:
                    print(f'  [{name}] it {it:5d}  mean cos {cm:.5f}  min cos {cmin:.4f}')
        results[name] = h[-1][1]
        hist[name] = h
        thetas[name] = th.detach().cpu()
    best = max(results, key=results.get)
    return {'best_name': best, 'theta': thetas[best], 'cos_mean': results[best], 'results': results,
            'history': hist, 'thetas': thetas, 'z_selected': zsel}
