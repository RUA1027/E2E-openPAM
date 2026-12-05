# -*- coding: utf-8 -*-
"""Figures for the thesis (matplotlib only).  Every function returns the Figure; save with fig.savefig(...)."""
import json
import math
import os

import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt

from . import optics


def _np(t):
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


def plot_phases(thetas, ncol=None, title=''):
    names = list(thetas)
    ncol = ncol or len(names)
    nrow = math.ceil(len(names) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.6 * nrow), squeeze=False)
    for ax, n in zip(axs.flat, names):
        th = thetas[n]
        M = th.shape[-1]
        _, _, rho, _ = optics.pupil_grid(M)
        inside = _np(rho) <= 1
        if torch.is_tensor(th) and torch.is_complex(th):
            # complex pupil (beam-shaping designs): phase where the beam has light, blank where |A| ~ 0
            inside = inside & (_np(th.abs()) > 0.05)
            th = torch.angle(th)
        w = np.where(inside, np.mod(_np(th), 2 * np.pi), np.nan)
        im = ax.imshow(w, cmap='twilight', vmin=0, vmax=2 * np.pi)
        ax.set_title(n, fontsize=9)
        ax.axis('off')
    for ax in list(axs.flat)[len(names):]:
        ax.axis('off')
    fig.colorbar(im, ax=axs, shrink=0.7, label='phase (rad, wrapped)')
    fig.suptitle(title)
    return fig


def plot_psf_montage(psfs, offsets_slices=(-36, -24, -12, -4, 0, 4, 12, 24, 36), crop=24, dz=3.0, gamma=0.5):
    """psfs: {name: (Nz, N, N) centred PSF}.  Rows = designs, columns = depth offsets (+ an x-z section)."""
    names = list(psfs)
    ncol = len(offsets_slices) + 1
    fig, axs = plt.subplots(len(names), ncol, figsize=(1.6 * ncol, 1.7 * len(names)), squeeze=False)
    for r, n in enumerate(names):
        g = _np(psfs[n])
        Nz, N, _ = g.shape
        zf, c = Nz // 2, N // 2
        for j, o in enumerate(offsets_slices):
            sl = g[zf + o, c - crop // 2:c + crop // 2, c - crop // 2:c + crop // 2]
            axs[r, j].imshow(sl ** gamma, cmap='hot')
            axs[r, j].set_xticks([]), axs[r, j].set_yticks([])
            if r == 0:
                axs[r, j].set_title(f'{o * dz:+.0f} um', fontsize=8)
        xz = g[zf + min(offsets_slices):zf + max(offsets_slices) + 1, c, c - crop // 2:c + crop // 2]
        axs[r, -1].imshow(xz ** gamma, cmap='hot', aspect=dz / 2.0)
        axs[r, -1].set_xticks([]), axs[r, -1].set_yticks([])
        axs[r, 0].set_ylabel(n, fontsize=9)
        if r == 0:
            axs[r, -1].set_title('x-z', fontsize=8)
    fig.tight_layout()
    return fig


def plot_corr(mats, dz=3.0):
    names = list(mats)
    fig, axs = plt.subplots(1, len(names), figsize=(3 * len(names), 2.8), squeeze=False)
    for ax, n in zip(axs[0], names):
        C = _np(mats[n])
        h = C.shape[0] // 2 * dz
        im = ax.imshow(C, vmin=0, vmax=1, cmap='viridis', extent=[-h, h, h, -h])
        ax.set_title(n, fontsize=9)
        ax.set_xlabel('z (um)')
    fig.colorbar(im, ax=axs, shrink=0.8, label='PSF depth correlation')
    return fig


def plot_crlb(curves, dz=3.0, Nz=None):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for n, (k, c) in curves.items():
        k = _np(k)
        zf = (Nz // 2) if Nz else 0
        ax.semilogy((k - zf) * dz, _np(c), label=n)
    ax.set_xlabel('depth from focus (um)')
    ax.set_ylabel('axial CRLB std (um)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_svals(svals, bins=80):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for n, s in svals.items():
        s = _np(s).ravel()
        s = s / s.max()
        ax.hist(np.log10(np.clip(s, 1e-8, None)), bins=bins, histtype='step', density=True, label=n)
    ax.set_xlabel('log10(sigma / sigma_max)')
    ax.set_ylabel('density')
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_recons(gt, recs, roi=None, gamma=1.0, title=''):
    """Columns: GT + designs; rows: x-y MIP over the slab, x-z MIP."""
    items = [('ground truth', gt)] + list(recs.items())
    fig, axs = plt.subplots(2, len(items), figsize=(2.6 * len(items), 4.6), squeeze=False)
    for j, (n, v) in enumerate(items):
        v = np.clip(_np(v), 0, None)
        if roi is not None:
            v = v[roi[0]:roi[1]]
        vmax = max(1e-6, np.percentile(v, 99.9))
        axs[0, j].imshow((v.max(axis=0) / vmax).clip(0, 1) ** gamma, cmap='hot')
        axs[1, j].imshow((v.max(axis=1) / vmax).clip(0, 1) ** gamma, cmap='hot', aspect=1.5)
        axs[0, j].set_title(n, fontsize=9)
        for a in axs[:, j]:
            a.set_xticks([]), a.set_yticks([])
    axs[0, 0].set_ylabel('x-y MIP')
    axs[1, 0].set_ylabel('x-z MIP')
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def plot_training(run_dirs, K_key=None):
    """run_dirs: {label: run_dir}.  Left: training loss (smoothed); right: validation PSNR."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for lab, rd in run_dirs.items():
        tr = read_jsonl(os.path.join(rd, 'train_log.jsonl'))
        va = read_jsonl(os.path.join(rd, 'val_log.jsonl'))
        if tr:
            s = np.array([r['step'] for r in tr])
            l = np.array([r['loss'] for r in tr])
            k = max(1, len(l) // 30)
            ls = np.convolve(l, np.ones(k) / k, mode='valid')
            axs[0].plot(s[k - 1:], ls, label=lab)
        if va:
            key = K_key or [k for k in va[0] if k.startswith('K')][0]
            axs[1].plot([r['step'] for r in va], [r[key]['psnr'] for r in va], 'o-', ms=3, label=f'{lab} ({key})')
    axs[0].set_xlabel('step'), axs[0].set_ylabel('train loss'), axs[0].set_yscale('log')
    axs[1].set_xlabel('step'), axs[1].set_ylabel('val PSNR (dB)')
    for a in axs:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    return fig


def plot_metric_vs(df, x, y='psnr', hue='design', style=None, logx=False, title=''):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for n, d in df.groupby(hue):
        d = d.sort_values(x)
        ax.plot(d[x], d[y], 'o-', ms=3, label=str(n))
    if logx:
        ax.set_xscale('log')
    ax.set_xlabel(x), ax.set_ylabel(y), ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
