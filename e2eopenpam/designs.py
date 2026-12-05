# -*- coding: utf-8 -*-
"""Registry of phase-mask designs used as baselines / initialisations (all on the normalised M x M pupil grid)."""
import math
import os

import numpy as np
import torch

from . import assets, optics


def get_design(name, M=64, NA=0.2, wavelength_um=0.532, fft_radius=None):
    """name:
        'gauss'                  clear pupil (conventional OR-PAM focus)
        'vortex:<charge>'        fractional spiral phase charge * phi (e.g. 'vortex:1.5')
        'dh_gl'                  analytic Gauss-Laguerre double-helix phase
        'openpam' (alias 'dh')   ORIGINAL openPAM fractional-vortex mask, retrieved by model-based phase retrieval from
                                 the simulated 0.2-NA stack shipped as 'dh_psf_stack_z2um_0.2NA.tif' (the repo README
                                 labels that stack 'fractional vortex beam'); PSF cosine similarity 0.99995

        'random:<seed>'          smooth random phase (ablation: does the init matter?)
        'file:<path.npy>'        any saved mask (e.g. a learned one)
      classical extended-depth-of-field (EDOF) baselines (see edof_design):
        'na:<NA_eff>'            under-filled objective: top-hat beam of effective NA (COMPLEX pupil, lossless)
        'gbeam:<w>'              Gaussian beam, 1/e^2 intensity radius w (pupil units)   (COMPLEX pupil, lossless)
        'cubic:<alpha>'          cubic phase 2 pi alpha (u^3 + v^3): Airy-type / wavefront-coding EDOF
        'axicon:<z0>:<z1>:<rho0>' axicon + defocus whose focal line covers depths z0..z1 (um) with annuli rho0..1
    The returned phase is resampled to M x M if the stored mask has another size."""
    if name.split(':')[0] in ('na', 'gbeam', 'cubic', 'axicon'):
        return edof_design(name, M, NA=NA, wavelength_um=wavelength_um, fft_radius=fft_radius)
    if name == 'gauss':
        th = optics.mask_flat(M)
    elif name.startswith('vortex:'):
        th = optics.mask_fractional_vortex(M, float(name.split(':')[1]))
    elif name == 'dh_gl':
        th = optics.mask_double_helix_gl(M)
    elif name in ('openpam', 'dh'):
        th = assets.load_mask('openpam')
    elif name.startswith('random:'):
        g = torch.Generator().manual_seed(int(name.split(':')[1]))
        raw = torch.randn(1, 1, 8, 8, generator=g) * 3.0
        th = torch.nn.functional.interpolate(raw, size=(M, M), mode='bicubic', align_corners=False)[0, 0]
    elif name.startswith('file:'):
        th = torch.from_numpy(np.load(name[5:]).astype(np.float32))
    else:
        raise ValueError(f'unknown design {name}')
    if th.shape[-1] != M:
        # resample the complex field exp(i theta), never theta itself (stored masks are unwrapped and contain
        # 2*pi*l vortex cuts that bilinear interpolation of theta would smear into wrong phases)
        cs = torch.stack([torch.cos(th), torch.sin(th)])[None]
        cs = torch.nn.functional.interpolate(cs, size=(M, M), mode='bilinear', align_corners=False)[0]
        th = torch.atan2(cs[1], cs[0])
    _, _, rho, _ = optics.pupil_grid(M)
    return th * (rho <= 1).float()


def axicon_coefficients(z0_um, z1_um, rho0, NA=0.2, wavelength_um=0.532):
    """theta = 2 pi (-a rho + b rho^2) (a, b in waves).  With the defocus phase -pi z NA^2 rho^2 / lambda of the PSF
    model, the annulus at pupil radius rho is in phase on axis (stationary phase) at
        z(rho) = (lambda / NA^2) (2 b - a / rho),
    so requiring z(rho0) = z0 and z(1) = z1 gives a line focus spanning z0..z1 (annuli rho < rho0 land beyond z0)."""
    s = wavelength_um / NA ** 2
    m0, m1 = z0_um / s, z1_um / s
    a = (m1 - m0) / (1.0 / rho0 - 1.0)
    b = (m1 + a) / 2.0
    return a, b


def edof_design(name, M=64, NA=0.2, wavelength_um=0.532, fft_radius=None):
    """Classical extended-depth-of-field pupils (round-1 analysis, risk R2).  Amplitude designs are returned as a
    COMPLEX pupil field A e^{i phi}; they model lossless beam shaping (a narrower / Gaussian beam fills only part of
    the objective pupil), so the PSF engine normalises them by their own energy and they keep the full laser power.
    Phase designs are real.  Slopes are checked against the M x M sampling (< 0.5 wave per mask pixel) and, if
    `fft_radius` (pupil radius in FFT samples of the PSF engine) is given, against the engine's pupil sampling.
    Analytic designs model CONTINUOUS plates: generate them on a fine grid (M >= 4 x the FFT samples per mask
    pixel, e.g. M = 256), otherwise the bilinear resampling of a steep phase dims the pupil (see PSFModel)."""
    u, v, rho, _ = optics.pupil_grid(M, dtype=torch.float64)
    ap = (rho <= 1).double()
    kind, *par = name.split(':')
    if kind == 'na':
        r = float(par[0]) / NA
        if not 0 < r <= 1:
            raise ValueError(f'effective NA must be in (0, {NA}]')
        return torch.complex((rho <= r).double() * ap, torch.zeros_like(rho)).to(torch.complex64)
    if kind == 'gbeam':
        w = float(par[0])
        return torch.complex(torch.exp(-rho ** 2 / w ** 2) * ap, torch.zeros_like(rho)).to(torch.complex64)
    if kind == 'cubic':
        alpha = float(par[0])
        g = 3 * alpha                                        # waves per unit pupil radius at the pupil edge
        th = 2 * math.pi * alpha * (u ** 3 + v ** 3)
    elif kind == 'axicon':
        z0, z1, rho0 = float(par[0]), float(par[1]), float(par[2])
        a, b = axicon_coefficients(z0, z1, rho0, NA, wavelength_um)
        g = max(abs(a), abs(2 * b - a))
        th = 2 * math.pi * (-a * rho + b * rho ** 2)
    else:
        raise ValueError(name)
    for n_per_radius, what in [(M / 2, f'{M} x {M} mask grid'), (fft_radius, 'pupil sampling of the PSF engine')]:
        if n_per_radius is not None and g / n_per_radius >= 0.5:
            raise ValueError(f'{name}: phase slope {g / n_per_radius:.2f} wave/sample aliases on the {what}')
    # NOT multiplied by the aperture: the analytic phase continues smoothly beyond rho = 1 (where the pupil amplitude
    # is zero anyway), so the resampling sees no artificial phase step at the rim (a step would dim the edge ring)
    return th.float()


def available_designs():
    names = ['gauss', 'openpam', 'dh_gl', 'vortex:1.5', 'vortex:2.5']
    return [n for n in names if n != 'openpam' or os.path.exists(os.path.join(assets.ASSET_DIR, 'mask_openpam.npy'))]
