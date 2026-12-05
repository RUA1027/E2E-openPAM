# -*- coding: utf-8 -*-
"""
End-to-end training:  theta (and optionally lam, eta_k, beta_k)  <-  L_rec( R^(K)(A_theta x + n; A_theta), x ).

    for step:
        x      ~ training phantoms (fresh seeds, never reused; val/test seeds are disjoint)
        g      = PSFModel(PhaseMask())                 # differentiable optics, energy conserving
        y      = A_g x + n,  n ~ N(0, s^2), s = sigma_abs * logU(noise_aug)      # NOT detached
        x_hat  = UnrolledFISTA(y, A_g)                 # K steps, frozen denoiser, gradient checkpointing
        loss   = L_rec(x_hat, x) [+ mu_corr L_corr(g) + mu_smooth R(theta)]
        backward through solver -> operator & measurement -> PSF -> theta

Colab-friendly: everything (config, logs, phase snapshots, checkpoints) lives in cfg.run_dir() (put it on Google
Drive); `train(cfg)` resumes automatically from ckpt_last.pt after a disconnect.
"""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data, metrics, optics, physics, solvers
from .pipeline import (ExpConfig, adapt_to_hardware, build_mask, build_physics, build_solver, calibrate_noise, get_device,
                       phantom_generator, roi, strip_denoiser)


# ----------------------------------------------------------------------------------------------------------------
def rec_loss(xh, x, kind='l1', ssim_weight=0.2):
    if kind == 'l1':
        return torch.mean(torch.abs(xh - x))
    if kind == 'mse':
        return torch.mean((xh - x) ** 2)
    if kind == 'l1+ssim':
        return torch.mean(torch.abs(xh - x)) + ssim_weight * (1 - metrics.ssim3d(torch.clamp(xh, 0, None), x).mean())
    raise ValueError(kind)


def corr_loss(g, zslice):
    """Mean squared off-diagonal depth correlation of the PSF inside the object slab (optional prior)."""
    C = optics.depth_correlation_matrix(g[zslice[0]:zslice[1]])
    off = C - torch.diag(torch.diag(C))
    n = C.shape[0]
    return (off ** 2).sum() / (n * (n - 1))


def phase_smoothness(theta, aperture):
    dy = 1 - torch.cos(theta[1:, :] - theta[:-1, :])
    dx = 1 - torch.cos(theta[:, 1:] - theta[:, :-1])
    my = aperture[1:, :] * aperture[:-1, :]
    mx = aperture[:, 1:] * aperture[:, :-1]
    return (dy * my).sum() / my.sum() + (dx * mx).sum() / mx.sum()


# 'S3mse' re-runs S3 with the MSE loss on S3's own phantom / noise stream (common random numbers: only the loss differs)
_STAGE_SUFFIX = {'S3': 1, 'S4a': 2, 'S4b': 3, 'S5': 4, 'C1': 5, 'C2': 6, 'C3': 7, 'S2cont': 8, 'S3mse': 1}


def _stage_index(name):
    """Sub-block index of a run from its name suffix (Stage 2 and independent runs: 0)."""
    return _STAGE_SUFFIX.get(name.rsplit('_', 1)[-1], 0)


def _jsonl(path, rec):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')


# ----------------------------------------------------------------------------------------------------------------
class ValSet:
    """Fixed validation volumes + fixed noise realisations (seeded) -> deterministic validation loss."""

    def __init__(self, cfg, device, kind=None, n=None, split='val'):
        gen = phantom_generator(cfg, device)
        n = n or cfg.n_val
        kind = kind or cfg.val_kind
        self.x = torch.stack([gen(kind, data.SPLIT_OFFSETS[split] + i)[0] for i in range(n)], 0)
        g = torch.Generator(device=device).manual_seed(12345)
        self.noise = torch.randn(self.x.shape, device=device, generator=g)

    def batches(self, bs):
        for s in range(0, self.x.shape[0], bs):
            yield self.x[s:s + bs], self.noise[s:s + bs]


@torch.no_grad()
def validate(mask, solver, psfm, op, valset, cfg, K_list, sigma, bs=2):
    op.set_psf(psfm(mask()))
    out = {}
    for K in K_list:
        losses, ps, ss, ns = [], [], [], []
        for x, nz in valset.batches(bs):
            y = op.A(x) + sigma * nz
            xh = solver(y, op, K=K)
            losses.append(float(rec_loss(xh, x, cfg.loss, cfg.ssim_weight)) * x.shape[0])
            m = metrics.all_metrics(xh, x, roi=roi(cfg))
            ps += m['psnr'].tolist()
            ss += m['ssim'].tolist()
            ns += m['nmse'].tolist()
        n = valset.x.shape[0]
        out[K] = {'loss': sum(losses) / n, 'psnr': float(np.mean(ps)), 'ssim': float(np.mean(ss)),
                  'nmse': float(np.mean(ns))}
    return out


def _init_from(run_dir, mask, solver, device):
    """Progressive training: load phase + solver parameters of a previous stage (best checkpoint)."""
    path = os.path.join(run_dir, 'ckpt_best.pt')
    if not os.path.exists(path):
        path = os.path.join(run_dir, 'ckpt_last.pt')
    ck = torch.load(path, map_location=device)
    mask.load_state_dict(ck['mask'])
    sd = ck['solver']
    own = solver.state_dict()
    for k, v in sd.items():
        if k in own and own[k].shape == v.shape:
            own[k].copy_(v)
        elif k in own:   # different K: copy the common prefix of per-iteration parameters
            n = min(own[k].numel(), v.numel())
            own[k].view(-1)[:n].copy_(v.view(-1)[:n])
    print(f'[train] initialised from {path} (step {ck.get("step")})')


def train(cfg: ExpConfig, max_minutes=None, verbose=True):
    cfg = adapt_to_hardware(cfg)          # amp dtype / device of THIS machine (configs may come from another GPU)
    device = get_device(cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rd = cfg.run_dir()
    os.makedirs(rd, exist_ok=True)
    os.makedirs(os.path.join(rd, 'phase_snapshots'), exist_ok=True)

    psfm, op, L = build_physics(cfg, device)
    if cfg.sigma_abs is None:
        cfg.sigma_abs = calibrate_noise(cfg, device)
    cfg.save()
    mask = build_mask(cfg, device)
    solver = build_solver(cfg, L, device)
    if cfg.init_from:
        _init_from(cfg.init_from, mask, solver, device)
    solver.set_trainable(lam=cfg.learn_lam, eta=cfg.learn_eta, beta=cfg.learn_beta)
    for p in mask.parameters():
        p.requires_grad_(cfg.learn_phase)

    groups = []
    if cfg.learn_phase:
        groups.append({'params': list(mask.parameters()), 'lr': cfg.lr_phase, 'name': 'phase'})
    if cfg.learn_lam:
        groups.append({'params': [solver.raw_lam], 'lr': cfg.lr_lam, 'name': 'lam'})
    if cfg.learn_eta:
        groups.append({'params': [solver.raw_eta], 'lr': cfg.lr_eta, 'name': 'eta'})
    if cfg.learn_beta:
        groups.append({'params': [solver.raw_beta], 'lr': cfg.lr_beta, 'name': 'beta'})
    if not groups:
        raise ValueError('nothing to train')
    opt = torch.optim.Adam(groups)

    def lr_lambda(step):
        if step < cfg.warmup:
            return (step + 1) / cfg.warmup
        t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    gen = phantom_generator(cfg, device)
    # each training seed owns a disjoint block of 100k phantom seeds inside the 'train' range [0, 10M); inside it,
    # every progressive / control stage gets its own 10k sub-block (fine-tuning sees NEW phantoms and noise, not a
    # replay of the Stage-2 stream).  Independent experiments with the same seed (e.g. solver-only) deliberately
    # share sub-block 0 with Stage 2 (common random numbers -> better paired comparisons).
    stage = _stage_index(cfg.name)
    assert 0 <= cfg.seed < 99 and cfg.steps * cfg.batch < 10_000, 'phantom seed blocks would overlap'
    stream = data.TrainStream(gen, cfg.train_kind, cfg.batch, start_seed=cfg.seed * 100_000 + stage * 10_000)
    valset = ValSet(cfg, device)
    noise_gen = torch.Generator(device=device).manual_seed(cfg.seed + 777 + 1000 * stage)
    zf = cfg.Nz // 2
    zslab = (zf - cfg.slab, zf + cfg.slab + 1)

    step0, best = 0, float('inf')
    last = os.path.join(rd, 'ckpt_last.pt')

    def save(path, step, best):
        torch.save({'mask': mask.state_dict(), 'solver': strip_denoiser(solver.state_dict()), 'opt': opt.state_dict(),
                    'sched': sched.state_dict(), 'stream': stream.state_dict(), 'noise_gen': noise_gen.get_state(),
                    'step': step, 'best': best, 'cfg': cfg.to_dict()}, path + '.tmp')
        os.replace(path + '.tmp', path)

    if os.path.exists(last):
        ck = torch.load(last, map_location=device)
        mask.load_state_dict(ck['mask'])
        solver.load_state_dict(ck['solver'], strict=False)
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        stream.load_state_dict(ck['stream'])
        if 'noise_gen' in ck:
            noise_gen.set_state(ck['noise_gen'].cpu())        # generator states are CPU ByteTensors
        step0, best = ck['step'], ck['best']
        print(f'[train] resumed from step {step0}')
    else:
        v = validate(mask, solver, psfm, op, valset, cfg, cfg.K_eval, cfg.sigma_abs)
        _jsonl(os.path.join(rd, 'val_log.jsonl'), {'step': 0, **{f'K{k}': d for k, d in v.items()}})
        np.save(os.path.join(rd, 'phase_snapshots', 'theta_00000.npy'), mask().detach().cpu().numpy())
        if verbose:
            print(f'[val] step 0  ' + '  '.join(f'K={k}: loss {d["loss"]:.5f} PSNR {d["psnr"]:.2f} SSIM {d["ssim"]:.4f}'
                                                for k, d in v.items()))
        # the initial state is a candidate too: a stage that never improves on its initialisation keeps it.  (Before
        # round 3, ckpt_best was the best of the evaluations from step eval_every on -- possibly WORSE than the init,
        # and the next progressive stage then started from that degraded state.)
        best = v[cfg.K_eval[0]]['loss']
        save(os.path.join(rd, 'ckpt_best.pt'), 0, best)
        np.save(os.path.join(rd, 'theta_best.npy'), mask().detach().cpu().numpy())

    t0 = time.time()
    lo, hi = cfg.noise_aug
    for step in range(step0, cfg.steps):
        x = stream.next()
        B = x.shape[0]
        u = torch.rand(B, device=device, generator=noise_gen)
        sig = cfg.sigma_abs * torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        theta = mask()
        g = psfm(theta)
        op.set_psf(g)
        y = op.A(x)
        y = y + sig.view(B, 1, 1, 1) * torch.randn(y.shape, device=device, generator=noise_gen)
        xh = solver(y, op)
        loss = rec_loss(xh, x, cfg.loss, cfg.ssim_weight)
        total = loss
        if cfg.corr_weight > 0:
            total = total + cfg.corr_weight * corr_loss(g, zslab)
        if cfg.smooth_weight > 0:
            # penalise only the learned residual: the hand-designed base may contain vortex singularities
            total = total + cfg.smooth_weight * phase_smoothness(mask.residual(), mask.aperture)
        opt.zero_grad(set_to_none=True)
        total.backward()
        gnorm = 0.0
        if cfg.learn_phase:
            gp = [p for p in mask.parameters() if p.grad is not None]
            gnorm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in gp))) if gp else 0.0
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(mask.parameters(), cfg.grad_clip)
        th_before = theta.detach()
        opt.step()
        sched.step()
        s = step + 1
        if s % cfg.log_every == 0 or s == 1:
            with torch.no_grad():
                ap = mask.aperture.bool()
                # rad / step (|.| so that a complex pupil field -- a fixed shaped beam -- is handled too)
                dth = float(torch.sqrt(torch.mean(torch.abs(mask()[ap] - th_before[ap]) ** 2)))
                drift = float(torch.sqrt(torch.mean(mask.residual()[ap] ** 2)))         # rad from the init
            rec = {'step': s, 'loss': float(loss.detach()), 'total': float(total.detach()), 'gnorm_phase': gnorm,
                   'dtheta_rms': dth, 'residual_rms': drift,
                   'lr': sched.get_last_lr()[0], 'time_min': (time.time() - t0) / 60}
            rec.update({k: v for k, v in solver.summary().items() if k == 'lam'})
            _jsonl(os.path.join(rd, 'train_log.jsonl'), rec)
            if verbose:
                print(f'step {s:5d}  loss {float(loss):.5f}  |g| {gnorm:.2e}  dtheta {dth:.3f}  resid {drift:.3f} rad  '
                      f'lam {rec["lam"]:.2e}  {(time.time() - t0) / max(1, s - step0):.2f}s/it')
        if s % cfg.eval_every == 0 or s == cfg.steps:
            v = validate(mask, solver, psfm, op, valset, cfg, cfg.K_eval, cfg.sigma_abs)
            _jsonl(os.path.join(rd, 'val_log.jsonl'), {'step': s, **{f'K{k}': d for k, d in v.items()},
                                                        'solver': solver.summary()})
            np.save(os.path.join(rd, 'phase_snapshots', f'theta_{s:05d}.npy'), mask().detach().cpu().numpy())
            vk = v[cfg.K_eval[0]]['loss']
            if verbose:
                print(f'[val] step {s}  ' + '  '.join(f'K={k}: loss {d["loss"]:.5f} PSNR {d["psnr"]:.2f} '
                                                      f'SSIM {d["ssim"]:.4f}' for k, d in v.items()))
            if vk < best:
                best = vk
                save(os.path.join(rd, 'ckpt_best.pt'), s, best)
                np.save(os.path.join(rd, 'theta_best.npy'), mask().detach().cpu().numpy())
        if s % cfg.ckpt_every == 0 or s == cfg.steps:
            save(last, s, best)
        if max_minutes is not None and (time.time() - t0) / 60 > max_minutes:
            save(last, s, best)
            print(f'[train] time budget reached at step {s}; call train(cfg) again to resume')
            return rd
    np.save(os.path.join(rd, 'theta_last.npy'), mask().detach().cpu().numpy())
    with open(os.path.join(rd, 'DONE'), 'w') as f:
        f.write('done\n')
    return rd


def load_run(run_dir, device=None, which='best'):
    """Rebuild (cfg, mask, solver, psfm, op) of a finished run for evaluation."""
    cfg = adapt_to_hardware(ExpConfig.load(os.path.join(run_dir, 'config.json')))
    device = device or get_device(cfg)
    psfm, op, L = build_physics(cfg, device)
    mask = build_mask(cfg, device)
    solver = build_solver(cfg, L, device)
    path = os.path.join(run_dir, f'ckpt_{which}.pt')
    if not os.path.exists(path):
        path = os.path.join(run_dir, 'ckpt_last.pt')
    ck = torch.load(path, map_location=device)
    mask.load_state_dict(ck['mask'])
    solver.load_state_dict(ck['solver'], strict=False)
    for p in list(mask.parameters()) + [solver.raw_lam, solver.raw_eta, solver.raw_beta]:
        p.requires_grad_(False)
    return cfg, mask, solver, psfm, op
