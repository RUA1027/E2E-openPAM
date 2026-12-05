# -*- coding: utf-8 -*-
"""
Round 4 (notebook 08): the lateral-resolution-sensitive setting.

Why: the openPAM paper fixes the objective at NA = 0.2 and claims that the phase plate keeps DIFFRACTION-LIMITED
lateral resolution (theory 0.51 M^2 lambda / NA = 1.9 um with M^2 = 1.4, measured 2.6 um) over a ~750 um depth of
field, whereas OR-PAM degrades quickly with defocus (2.6 -> 4.5 um at 45 um).  Rounds 1-3 ran on 2-um voxels with
5-10 um vessels, where lateral resolution below ~4 um is invisible and a low-NA beam (which gives the resolution up)
wins.  Here the grid is refined to dx = 1 um (N = 128 keeps the 128-um field), objects span +-240 um (slab 80,
Nz 256), the targets are capillaries of 2-4 um, 1-3 um beads, isolated 1-um beads and 1-um bead pairs 2-8 um apart,
and the analysis is centred on the LATERAL WIDTH VERSUS DEPTH:

  PSF level (optics only, no noise / solver)   un-binned intensity on the dx/3 grid of the physical 'pixel' engine
      (fov 2: alias-free to +-640 um) at depths -400..400 um: main-lobe FWHM (equivalent diameter of the half-maximum
      region around the peak) and its energy fraction, FWHM along x / y, 50 %-encircled-energy diameter (around the
      centroid), peak (Strehl-like), lateral MTF at periods 8 / 4 / 3 / 2 um.  -> 'lateral DOF' = longest depth range
      over which the main lobe stays <= 2 x / 3 x the in-focus width of the clear NA-0.2 pupil ('strict': and holds
      >= 1/4 of the focused Airy main-lobe energy, see lateral_dof), and a check of the paper's qualitative claims.
  reconstruction level   bead FWHM_x / FWHM_y / FWHM_z vs depth, lateral two-point resolvability vs separation and
      depth band, PSNR / SSIM overall and per depth band (0-80, 80-160, 160-240 um from focus) on capillary phantoms;
      FISTA-l1 (K = 10, 100) and PnP-FFDNet (K = 10), lambda tuned per design on the validation split.

Designs: OR-PAM (clear pupil 'gauss' and a Gaussian beam filling the NA-0.2 pupil, 'ORPAM-gbeam1'), the openPAM
mask, the best cubic and the best axicon phase (selected on validation), the coarse-grid E2E-zern mask of rounds 2-3
(transfer), and E2E-zern retrained on the fine grid (Track A, several seeds).  Low-NA beams (EDOF:NA*, EDOF:gbeam*)
are evaluated as REFERENCE ONLY: they trade away the NA-0.2 resolution that the real system must keep.
All evaluations use the physical 'pixel' engine; the E2E masks are trained on the continuous Zernike engine
(physcheck.RETRAIN_VARIANTS['zern']), exactly as in rounds 2-3.  Model limitation: a uniformly filled pupil with
M^2 = 1, so the in-focus FWHM is 0.51 lambda / NA = 1.36 um (paper theory 1.9 um, measured 2.6 um); compare trends.
"""
import math
import os

import numpy as np
import torch

from . import designs, evaluate, metrics, optics, physcheck, viz
from . import experiments as E
from . import stage345 as S
from .pipeline import build_physics, roi

FINE_GRID = dict(N=128, dx=1.0, slab=80, Nz=256, train_kind='fine_mixed', val_kind='fine_mixed')
FINE_VARIANT = 'fine-zern'                       # run name A_l1-fine-zern_gauss_s<seed>
COARSE_RUN = 'A_l1-zern_gauss_s0'                # E2E-zern of rounds 2-3 (2-um grid, +-120 um), for transfer
EVAL_ENGINE = 'pixel'
TEST_KINDS = ('fine_mixed', 'capillaries')
SOLVERS = (('l1', 10), ('l1', 100), ('ffdnet', 10))
DEPTH_BANDS_UM = ((0.0, 80.0), (80.0, 160.0), (160.0, None))      # |z| from focus; the last band runs to the ROI end
BAND_LABELS = ('0-80 um', '80-160 um', '160-240 um')
PSF_Z_UM = tuple(float(z) for z in range(-400, 401, 5))
MTF_PERIODS_UM = (8.0, 4.0, 3.0, 2.0)
Z_REPORT_UM = (0, 45, 100, 160, 240, 375)
BEAD_WIN = 9                                     # +-9 um lateral window: FWHM up to ~18 um is measurable
# resolution targets at the nominal noise AND as bright calibration beads (noise x 0.1): with the absolute noise
# calibrated on capillary phantoms a 1-um bead 30 um out of focus of the clear pupil is at ~1 sigma, so at the
# nominal SNR the bead width far from focus is noise-limited for every design.  lambda is scaled with sigma (the
# l1 threshold is proportional to the noise level), the solvers are otherwise those tuned at the nominal noise.
RES_NOISE = (1.0, 0.1)
EXTRA = {'ORPAM-gbeam1': 'gbeam:1.0'}            # OR-PAM with a Gaussian beam filling the NA-0.2 pupil (1/e^2 = rim)
REF_PREFIX = ('EDOF:NA', 'EDOF:gbeam')


# ----------------------------------------------------------------------------------------------------------------
# configuration and training
# ----------------------------------------------------------------------------------------------------------------
def fine_config(runs_root, model_dir, **kw):
    """Fine grid on the round-1 ('train') engine; the absolute noise is calibrated once on 'fine_mixed' validation
    phantoms of this grid (cached in runs/baselines/noise.json) and shared by every design."""
    return E.base_config(runs_root, model_dir, **{**FINE_GRID, **kw})


def eval_cfg(base):
    return physcheck.engine_cfg(base, EVAL_ENGINE)


def stage2_fine_config(base, seed, lam, **kw):
    """Track-A E2E retraining on the fine grid: continuous Zernike plate (modes 4-36 on 192 x 192, 'nominal'
    normalisation), flat initial phase, fixed lambda (tuned for the clear pupil at K = 10)."""
    return E.stage2_config(base, 'A_l1', init='gauss', seed=seed, lam=lam, variant=FINE_VARIANT,
                           **{**physcheck.RETRAIN_VARIANTS['zern'], **kw})


def fine_runs(runs_root):
    return E.seed_runs(runs_root, f'A_l1-{FINE_VARIANT}_gauss')


# ----------------------------------------------------------------------------------------------------------------
# designs
# ----------------------------------------------------------------------------------------------------------------
def is_reference(name):
    """Low-NA beams: shown only as a reference (they give up the NA-0.2 lateral resolution)."""
    return name.startswith(REF_PREFIX)


def role(name):
    if is_reference(name):
        return 'reference'
    if name in ('gauss', 'ORPAM-gbeam1'):
        return 'OR-PAM'
    if name == 'openpam':
        return 'openPAM'
    if name.startswith('EDOF:cubic'):
        return 'cubic'
    if name.startswith('EDOF:axicon'):
        return 'axicon'
    if name.startswith('E2E-coarse'):
        return 'E2E-coarse'
    if name.startswith('E2E-fine'):
        return 'E2E-fine'
    if name.startswith('E2E-v2'):
        return 'E2E-v2'
    return 'other'


def _theta_of_run(rd):
    p = os.path.join(rd, 'theta_best.npy')
    if os.path.exists(p):
        return torch.from_numpy(np.load(p))
    return E.learned_design(rd)[0]


def candidate_designs(cfg, runs_root):
    """Every design of round 4 before the validation selection of the EDOF families."""
    th = {'gauss': designs.get_design('gauss', cfg.M), 'openpam': designs.get_design('openpam', cfg.M)}
    fft_radius = cfg.NA / cfg.wavelength * cfg.N * cfg.dx
    for n, spec in EXTRA.items():
        th[n] = designs.get_design(spec, physcheck.EDOF_M, NA=cfg.NA, wavelength_um=cfg.wavelength,
                                   fft_radius=fft_radius)
    th.update(physcheck.edof_designs(cfg, verbose=False))
    rd = os.path.join(runs_root, COARSE_RUN)
    if E._has_run(rd):
        th['E2E-coarse[A-zern]'] = _theta_of_run(rd)
    else:
        print(f'[fine] {COARSE_RUN} not found -> the coarse-grid E2E mask (transfer) is skipped')
    for seed, rd in fine_runs(runs_root).items():
        th[f'E2E-fine[A-zern]#s{seed}'] = _theta_of_run(rd)
    return th


def select_edof(tuned, names, reg='l1', K=10):
    """Best member (lowest validation NMSE at its tuned lambda) of every EDOF family: cubic, axicon, low-NA beam."""
    fams = {'cubic': ('EDOF:cubic',), 'axicon': ('EDOF:axicon',), 'beam': REF_PREFIX}
    out = {}
    for fam, pre in fams.items():
        best, bv = None, float('inf')
        for n in names:
            t = tuned.get(f'{n}|{reg}|K{K}')
            if not n.startswith(pre) or t is None:
                continue
            v = min(r['nmse'] for r in t['grid'])
            if v < bv:
                best, bv = n, v
        if best is not None:
            out[fam] = best
    return out


def tune_window(cfg, device, thetas, tuned_path, reg='l1', K=100, ref_K=10, half=4, n_val=8):
    """Validation lambda search at K on a window of +-half sqrt(2)-grid points around each design's optimum at ref_K
    (the full 15-point grid at K = 100 is the most expensive step on the fine grid).  Warns if the optimum lands on
    the window edge (then widen `half`)."""
    grid = S.GRIDS_FINE[reg]
    tuned = E.load_json(tuned_path, {})
    for n, th in thetas.items():
        ref = tuned.get(f'{n}|{reg}|K{ref_K}')
        if ref is None:
            win = grid
        else:
            i = int(np.argmin([abs(math.log(g / ref['lam'])) for g in grid]))
            win = grid[max(0, i - half):i + half + 1]
        tuned = E.tune_all(cfg, device, {n: th}, [reg], [K], tuned_path, n_val=n_val, grids={reg: win})
        lam = tuned[f'{n}|{reg}|K{K}']['lam']
        if lam in (win[0], win[-1]) and lam not in (grid[0], grid[-1]):
            print(f'[fine] WARNING {n} {reg} K{K}: lambda* = {lam:g} on the window edge -> rerun with a larger half')
    return tuned


def finalists(cands, sel):
    """Designs of the full evaluation: OR-PAM (2), openPAM, best cubic / axicon, E2E (coarse transfer, fine seeds) and
    the reference beams (best low-NA beam on validation + gbeam0.35 of rounds 2-3)."""
    keep = ['gauss', 'ORPAM-gbeam1', 'openpam', sel.get('cubic'), sel.get('axicon')]
    keep += [n for n in cands if n.startswith(('E2E-coarse', 'E2E-fine'))]
    keep += [sel.get('beam'), 'EDOF:gbeam0.35']
    out = {}
    for n in keep:
        if n is not None and n in cands and n not in out:
            out[n] = cands[n]
    return out


def design_order(names):
    rank = {'OR-PAM': 0, 'openPAM': 1, 'cubic': 2, 'axicon': 3, 'E2E-coarse': 4, 'E2E-fine': 5, 'E2E-v2': 6,
            'other': 7, 'reference': 8}
    return sorted(names, key=lambda n: (rank[role(n)], n))


_COLORS = {'OR-PAM': 'k', 'openPAM': 'tab:blue', 'cubic': 'tab:green', 'axicon': 'tab:purple', 'E2E-coarse': 'tab:orange',
           'E2E-fine': 'tab:pink', 'E2E-v2': 'tab:red', 'other': 'tab:brown', 'reference': '0.55'}


def _style(name):
    r = role(name)
    ls = '--' if r == 'reference' or name == 'ORPAM-gbeam1' or (r.startswith('E2E-') and not name.endswith('#s0'))         else '-'
    lab = name + (' (reference)' if r == 'reference' else '')
    return dict(color=_COLORS[r], ls=ls, lw=1.0 if ls == '--' else 1.6, label=lab)


def _cached1(out_dir, name, key, fn, force=False):
    """Run fn() -> rows once; kept as <name>.csv and reused while `key` (written to <name>.key) is unchanged."""
    import pandas as pd
    p, pk = os.path.join(out_dir, f'{name}.csv'), os.path.join(out_dir, f'{name}.key')
    if not force and os.path.exists(p) and os.path.exists(pk) and open(pk).read().strip() == key:
        print(f'[fine] {name}: cached')
        return pd.read_csv(p)
    df = pd.DataFrame(fn())
    df.to_csv(p, index=False)
    with open(pk, 'w') as f:
        f.write(key)
    print(f'[fine] {name}: done ({len(df)} rows)')
    return df


# ----------------------------------------------------------------------------------------------------------------
# PSF level: lateral width / MTF versus depth
# ----------------------------------------------------------------------------------------------------------------
def _defocus_kz(cfg, Ns, h, device):
    """Angular-spectrum defocus kernel of optics.PSFModel (non-paraxial) on an Ns x Ns grid of spacing h."""
    f = torch.fft.fftfreq(Ns, d=h, dtype=torch.float64)
    FY, FX = torch.meshgrid(f, f, indexing='ij')
    fr2 = FX ** 2 + FY ** 2
    k0 = cfg.n_medium / cfg.wavelength
    kz = 2 * math.pi * (torch.sqrt(torch.clamp(k0 ** 2 - fr2, min=0.0)) - k0)
    return kz.to(device), torch.sqrt(fr2).float().to(device)


@torch.no_grad()
def psf_depth_profile(cfg, device, theta, z_um=PSF_Z_UM, chunk=8, periods_um=MTF_PERIODS_UM, xz_half_um=40.0):
    """Lateral descriptors of the OPTICAL intensity PSF (no voxel integration, sampling dx / q) at depths z_um, with
    the pupil sampling of the physical 'pixel' engine on a fov >= 2 domain (alias-free to fov N dx / (2 NA)).
    Returns (rows, xz) with xz = max-projection over y, centred, cropped to +-xz_half_um (for x-z section plots)."""
    from scipy import ndimage
    fov = max(int(cfg.pupil_fov), 2)
    psfm = optics.PSFModel(cfg.N, 1, cfg.wavelength, cfg.NA, cfg.n_medium, cfg.dx, cfg.dz, oversample=cfg.oversample,
                           pupil_norm=cfg.pupil_norm, resample=cfg.pupil_resample, fov=fov).to(device)
    Ns, h = psfm.Ns, cfg.dx / psfm.q
    P = psfm.pupil_field(theta.to(device)).to(torch.complex64)
    kz, fr = _defocus_kz(cfg, Ns, h, device)
    df = 1.0 / (Ns * h)
    rings = {p: (fr - 1.0 / p).abs() <= 1.5 * df for p in periods_um}
    c = Ns // 2
    ar = (torch.arange(Ns, device=device, dtype=torch.float32) - c) * h
    w = min(int(round(xz_half_um / h)), c - 1)          # crop never wider than the computed domain
    zs = torch.as_tensor(z_um, dtype=torch.float64)
    rows, xz = [], []
    for s in range(0, zs.numel(), chunk):
        zc = zs[s:s + chunk]
        D = torch.exp(1j * kz[None] * zc.to(device)[:, None, None]).to(torch.complex64)
        U = torch.fft.ifft2(P[None] * D)
        I = U.real ** 2 + U.imag ** 2
        I = I / I.sum(dim=(-2, -1), keepdim=True)              # every design delivers the same energy (lossless)
        O = torch.fft.fft2(I).abs()                             # lateral MTF, O[0, 0] = 1
        xz.append(torch.fft.fftshift(I, dim=(-2, -1)).amax(dim=-2)[:, c - w:c + w + 1].cpu())
        for i in range(I.shape[0]):
            k = int(torch.argmax(I[i]))
            iy, ix = k // Ns, k % Ns
            Ic = torch.roll(I[i], shifts=(c - iy, c - ix), dims=(0, 1))      # peak at the centre
            pk = float(Ic[c, c])
            lab, _ = ndimage.label((Ic >= pk / 2).cpu().numpy())
            comp = torch.from_numpy(lab == lab[c, c]).to(device)
            # 50 % encircled energy around the intensity CENTROID (standard definition; around the peak it would be
            # inflated for a defocused pupil, whose brightest Fresnel ripple can sit near the rim of the blur disc)
            yc, xc = float((Ic.sum(1) * ar).sum()), float((Ic.sum(0) * ar).sum())
            Rc = torch.sqrt((ar[:, None] - yc) ** 2 + (ar[None, :] - xc) ** 2).flatten()
            order = torch.argsort(Rc)
            cum = torch.cumsum(Ic.flatten()[order], 0)
            j = min(int(torch.searchsorted(cum, torch.tensor([0.5], device=device, dtype=cum.dtype))[0]),
                    Rc.numel() - 1)
            row = {'z_um': float(zc[i]), 'd_main': 2 * math.sqrt(float(comp.sum()) * h * h / math.pi),
                   'fwhm_x': metrics.fwhm_1d(Ic[c], h), 'fwhm_y': metrics.fwhm_1d(Ic[:, c], h),
                   'ee50_d': 2 * float(Rc[order[j]]), 'e_main': float(Ic[comp].sum()),
                   'peak': pk, 'peak_shift_um': math.hypot(((iy + c) % Ns - c) * h, ((ix + c) % Ns - c) * h)}
            for p, m in rings.items():
                v = O[i][m]
                row[f'mtf_{p:g}um'] = float(v.mean())
                row[f'mtf_{p:g}um_p10'] = float(torch.quantile(v, 0.1))
            rows.append(row)
    return rows, torch.cat(xz, 0).numpy()


def psf_analysis(cfg, device, thetas, out_dir, z_um=PSF_Z_UM, force=False):
    """psf_depth_profile of every design (cached: psf_profile.csv + psf_xz.npz)."""
    os.makedirs(out_dir, exist_ok=True)
    npz = os.path.join(out_dir, 'psf_xz.npz')
    key = S._key({n: E._signature(cfg, t) for n, t in thetas.items()}, list(z_um), EVAL_ENGINE, 'psf-v1')
    store = {}

    def fn():
        rows = []
        for n, th in thetas.items():
            r, xz = psf_depth_profile(cfg, device, th, z_um)
            rows += [{'design': n, **x} for x in r]
            store[n] = xz
        np.savez_compressed(npz, **{k.replace('/', '|'): v for k, v in store.items()}, z_um=np.asarray(z_um))
        return rows
    df = _cached1(out_dir, 'psf_profile', key, fn, force=force or not os.path.exists(npz))
    xz = dict(np.load(npz))
    return df, {k.replace('|', '/'): v for k, v in xz.items() if k != 'z_um'}


def focal_width(psf_df, design='gauss', col='d_main'):
    d = psf_df[psf_df.design == design]
    return float(d.loc[(d.z_um).abs().idxmin(), col])


E_FRAC = 0.25        # a 'focus' must hold >= 1/4 of the energy of the focused Airy main lobe (see lateral_dof)


def lateral_dof(psf_df, ref_width, factors=(2.0, 3.0), col='d_main', e_ref=None, e_frac=E_FRAC):
    """Per design and threshold t = factor x ref_width: total depth (um) with col <= t and the longest contiguous
    depth interval with col <= t (start, end).
    e_ref (strict definition): additionally require e_main >= e_frac * e_ref (e_ref = main-lobe energy of the focused
    clear pupil).  Without it a defocused clear pupil 'keeps' a 1.4-um main lobe at many depths: the weak on-axis
    Fresnel spot inside its blur disc (~2 % of the energy) is as narrow as the focus.  A Bessel (axicon) core is
    narrow at every depth but holds only ~3 % of the energy -- the strict definition rejects it too, the width-only
    one accepts it; both are reported."""
    import pandas as pd
    rows = []
    for n, d in psf_df.groupby('design'):
        d = d.sort_values('z_um')
        z = d.z_um.values
        step = float(np.median(np.diff(z))) if len(z) > 1 else 0.0
        for f in factors:
            ok = d[col].values <= f * ref_width
            if e_ref is not None:
                ok &= d['e_main'].values >= e_frac * e_ref
            best, cur, b0, bs = 0, 0, None, None
            for i, o in enumerate(ok):
                cur = cur + 1 if o else 0
                if cur == 1:
                    b0 = i
                if cur > best:
                    best, bs = cur, b0
            rows.append({'design': n, 'metric': col, 'factor': round(f, 3), 'threshold_um': f * ref_width,
                         'definition': 'strict' if e_ref is not None else 'width-only',
                         'dof_total_um': float(ok.sum() * step),
                         'dof_contig_um': float(best * step),
                         'contig_from_um': float(z[bs]) if best else float('nan'),
                         'contig_to_um': float(z[bs + best - 1]) if best else float('nan'),
                         'z_range_um': f'{z.min():.0f}..{z.max():.0f}'})
    return pd.DataFrame(rows)


def dof_table(psf_df, factors=(2.0, 3.0)):
    """Strict and width-only lateral DOF (longest contiguous range, um) of every design, thresholds relative to the
    in-focus main lobe of the clear pupil."""
    import pandas as pd
    w0, e0 = focal_width(psf_df, 'gauss'), focal_width(psf_df, 'gauss', 'e_main')
    return pd.concat([lateral_dof(psf_df, w0, factors, e_ref=e0), lateral_dof(psf_df, w0, factors)], ignore_index=True)


def psf_report(psf_df, depths=Z_REPORT_UM, cols=('d_main', 'e_main', 'ee50_d', 'mtf_3um', 'mtf_2um', 'peak')):
    """Descriptors at |z| in depths (mean of +z and -z), one row per design and depth."""
    import pandas as pd
    rows = []
    for n, d in psf_df.groupby('design'):
        for z in depths:
            sel = d[np.isclose(d.z_um.abs(), z)]
            if sel.empty:
                continue
            rows.append({'design': n, '|z| um': z, **{c: float(sel[c].mean()) for c in cols if c in sel}})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------
# reconstruction level
# ----------------------------------------------------------------------------------------------------------------
def band_slices(cfg, bands=DEPTH_BANDS_UM):
    """Slice indices of the ROI (slab +- margin) in each |z| band."""
    zf = cfg.Nz // 2
    z0, z1 = roi(cfg)
    idx = torch.arange(z0, z1)
    az = (idx - zf).abs().float() * cfg.dz
    out = []
    for lo, hi in bands:
        m = az >= lo
        if hi is not None:
            m &= az < hi
        out.append(idx[m])
    return out


def _spec_fn(tuned):
    def f(d, reg, K):
        key = f'{d}|{reg}|K{K}'
        return {'reg': reg, 'lam': tuned[key]['lam']} if key in tuned else None
    return f


@torch.no_grad()
def image_suite(cfg, device, thetas, spec_fn, testsets, solvers=SOLVERS, psfm=None, op=None, L=None, verbose=True):
    """Per-volume PSNR / SSIM / NMSE in the ROI and PSNR per |z| band (identical objects and noise for every design)."""
    if psfm is None:
        psfm, op, L = build_physics(cfg, device)
    bands = [b.to(device) for b in band_slices(cfg)]
    pv = []
    for d, th in thetas.items():
        op.set_psf(psfm(th.to(device)))
        for reg, K in solvers:
            sp = spec_fn(d, reg, K)
            if sp is None:
                continue
            sol = evaluate.make_solver(cfg, L, device, reg, sp['lam'], K)
            for tname, ts in testsets.items():
                ps = []
                for s in range(0, ts.x.shape[0], 2):
                    x, nz = ts.x[s:s + 2], ts.noise[s:s + 2]
                    xh = evaluate.recon(op, sol, x, nz, cfg.sigma_abs, K)
                    m = metrics.all_metrics(xh, x, roi=roi(cfg))
                    xc = torch.clamp(xh, min=0)
                    for i in range(x.shape[0]):
                        r = {'design': d, 'solver': f'{reg}_tuned', 'reg': reg, 'lam': sp['lam'], 'K': K,
                             'noise_factor': 1.0, 'test': tname, 'volume': s + i,
                             'psnr': float(m['psnr'][i]), 'ssim': float(m['ssim'][i]), 'nmse': float(m['nmse'][i])}
                        for b, idx in enumerate(bands):
                            gt_b = x[i:i + 1, idx]
                            r[f'psnr_band{b}'] = (float(metrics.psnr(xc[i:i + 1, idx], gt_b)[0])
                                                  if idx.numel() and float(gt_b.max()) > 0 else float('nan'))
                        pv.append(r)
                        ps.append(r['psnr'])
                if verbose:
                    print(f'{d:>22s} | {reg:>6s} K={K:3d} | {tname:>11s} | PSNR {np.mean(ps):6.2f}')
    return pv


@torch.no_grad()
def resolution_suite_fine(cfg, device, thetas, spec_fn, tb=None, tp=None, solvers=SOLVERS, psfm=None, op=None, L=None,
                          noise_factors=RES_NOISE):
    """Bead FWHM (x, y, z) vs depth on tb ('fine_bead_grid') and lateral two-point resolvability on tp
    ('fine_lateral_pairs'); either may be None.  Every noise factor nf uses sigma = nf * sigma_abs and lambda =
    nf * lambda_tuned (see RES_NOISE).  Ground-truth bead widths are added as design 'ground_truth' (object size, not
    resolution).  Returns (bead_rows, pair_rows)."""
    if psfm is None:
        psfm, op, L = build_physics(cfg, device)
    zf = cfg.Nz // 2
    beads, pairs = [], []
    for d, th in thetas.items():
        op.set_psf(psfm(th.to(device)))
        for reg, K in solvers:
            sp = spec_fn(d, reg, K)
            if sp is None:
                continue
            for nf in noise_factors:
                sol = evaluate.make_solver(cfg, L, device, reg, sp['lam'] * nf, K)
                key = {'design': d, 'solver': f'{reg}_tuned', 'K': K, 'noise_factor': nf}
                sig = cfg.sigma_abs * nf
                for i in range(tb.x.shape[0] if tb is not None else 0):
                    xh = evaluate.recon(op, sol, tb.x[i:i + 1], tb.noise[i:i + 1], sig, K)[0]
                    for j, r in enumerate(metrics.bead_fwhm(xh, tb.meta[i]['beads'], cfg.dx, cfg.dz, win_xy=BEAD_WIN)):
                        beads.append({**key, 'volume': i, 'bead': j, 'z_um': (r['iz'] - zf) * cfg.dz, **r})
                for i in range(tp.x.shape[0] if tp is not None else 0):
                    xh = evaluate.recon(op, sol, tp.x[i:i + 1], tp.noise[i:i + 1], sig, K)[0]
                    for j, r in enumerate(metrics.lateral_pair_resolved(xh, tp.meta[i]['pairs'])):
                        pairs.append({**key, 'volume': i, 'pair': j, **r})
    for i in range(tb.x.shape[0] if tb is not None else 0):
        for j, r in enumerate(metrics.bead_fwhm(tb.x[i], tb.meta[i]['beads'], cfg.dx, cfg.dz, win_xy=BEAD_WIN)):
            beads.append({'design': 'ground_truth', 'solver': '-', 'K': 0, 'noise_factor': 0.0, 'volume': i,
                          'bead': j, 'z_um': (r['iz'] - zf) * cfg.dz, **r})
    return beads, pairs


def evaluate_fine(cfg, device, thetas, out_dir, tuned, n_test=12, kinds=TEST_KINDS, solvers=SOLVERS, n_beads=6,
                  n_pairs=6, force=False, res_noise=RES_NOISE):
    """Image-quality and resolution evaluation of the finalists under `cfg` (= eval_cfg(base)); cached CSVs."""
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    spec = _spec_fn(tuned)
    psfm, op, L = build_physics(cfg, device)
    sigd = {n: E._signature(cfg, th) for n, th in thetas.items()}
    lams = {n: {f'{r}K{K}': (spec(n, r, K) or {}).get('lam') for r, K in solvers} for n in thetas}
    R = {}

    def image():
        ts = {k: evaluate.TestSet(cfg, device, k, n_test) for k in kinds}
        return image_suite(cfg, device, thetas, spec, ts, solvers, psfm, op, L)
    R['image'] = _cached1(out_dir, 'image', S._key(sigd, lams, n_test, list(kinds), list(solvers)), image, force)

    def beads():
        tb = evaluate.TestSet(cfg, device, 'fine_bead_grid', n_beads)
        return resolution_suite_fine(cfg, device, thetas, spec, tb, None, solvers, psfm, op, L, res_noise)[0]
    R['beads'] = _cached1(out_dir, 'beads', S._key(sigd, lams, n_beads, list(solvers), BEAD_WIN, list(res_noise)),
                          beads, force)

    def pairs():
        tp = evaluate.TestSet(cfg, device, 'fine_lateral_pairs', n_pairs)
        return resolution_suite_fine(cfg, device, thetas, spec, None, tp, solvers, psfm, op, L, res_noise)[1]
    R['pairs'] = _cached1(out_dir, 'lateral_pairs', S._key(sigd, lams, n_pairs, list(solvers), list(res_noise)), pairs,
                          force)
    return R


# ----------------------------------------------------------------------------------------------------------------
# statistics and tables
# ----------------------------------------------------------------------------------------------------------------
def band_of(z_um):
    az = abs(float(z_um))
    for b, (lo, hi) in enumerate(DEPTH_BANDS_UM):
        if az >= lo and (hi is None or az < hi):
            return BAND_LABELS[b]
    return BAND_LABELS[-1]


def _median_capped(v, cap):
    """Median with unmeasurable widths (NaN: wider than the window) counted as +inf; returned as '>cap'."""
    a = np.where(np.isnan(np.asarray(v, float)), np.inf, np.asarray(v, float))
    if a.size == 0:
        return float('nan')
    m = float(np.median(a))
    return m if np.isfinite(m) else float(cap)


def _sel(df, solver, K, nf):
    m = (df.solver == solver) & (df.K == K)
    if 'noise_factor' in df:
        m &= np.isclose(df.noise_factor.astype(float), nf)
    return m


def bead_table(beads, col='fwhm_x', solver='l1_tuned', K=100, nf=1.0):
    """Median bead width per design and |z| band (NaN -> > window), with the fraction of measurable beads."""
    import pandas as pd
    d = beads[_sel(beads, solver, K, nf) | (beads.design == 'ground_truth')].copy()
    if d.empty or not _sel(d, solver, K, nf).any():                     # e.g. FFDNet switched off
        return pd.DataFrame(), pd.DataFrame()
    d['band'] = d.z_um.map(band_of)
    cap = 2 * BEAD_WIN * 1.0
    rows = []
    for (n, b), g in d.groupby(['design', 'band']):
        rows.append({'design': n, 'band': b, f'median_{col}_um': _median_capped(g[col], cap),
                     'frac_measurable': float(np.isfinite(g[col]).mean()), 'n': len(g)})
    t = pd.DataFrame(rows)
    return t.pivot_table(index='design', columns='band', values=f'median_{col}_um'), \
        t.pivot_table(index='design', columns='band', values='frac_measurable')


def pair_table(pairs, solver='l1_tuned', K=100, nf=1.0):
    """Fraction of lateral pairs resolved per design, |z| band and separation; resolution limit per band = smallest
    separation from which on every larger separation is resolved in >= 50 % of the pairs."""
    import pandas as pd
    d = pairs[_sel(pairs, solver, K, nf)].copy()
    if d.empty:                                                          # e.g. FFDNet switched off
        return pd.DataFrame(), pd.DataFrame()
    d['band'] = d.z_um.map(band_of)
    frac = d.groupby(['design', 'band', 'sep_um'])['resolved'].mean().reset_index()
    lim = []
    for (n, b), g in frac.groupby(['design', 'band']):
        g = g.sort_values('sep_um', ascending=False)
        lim_s = float('nan')
        for s, f in zip(g.sep_um, g.resolved):
            if f < 0.5:
                break
            lim_s = s
        lim.append({'design': n, 'band': b, 'limit_um': lim_s})
    return frac, pd.DataFrame(lim).pivot_table(index='design', columns='band', values='limit_um')


def image_comparisons(pv, reference='openpam', metrics_=('psnr', 'ssim', 'psnr_band0', 'psnr_band1', 'psnr_band2')):
    """Paired bootstrap of every design vs `reference` (per volume) and seed-level statistics of E2E-fine."""
    import pandas as pd
    by = ('solver', 'K', 'test', 'noise_factor')
    # a depth band without any object in a volume has no PSNR (NaN, identical for every design): drop those volumes
    # per metric so that the paired statistics use the volumes where the band is defined
    c1 = pd.concat([E.comparison_table(pv[pv[m].notna()], m, reference=reference, by=by) for m in metrics_ if m in pv],
                   ignore_index=True)
    c2 = pd.concat([E.seed_summary(pv[pv[m].notna()], m, reference=reference, by=by) for m in metrics_ if m in pv],
                   ignore_index=True)
    return c1, c2


# ----------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------
def plot_psf_vs_depth(psf_df, names, path, ref_width=None):
    import matplotlib.pyplot as plt
    cols = [('d_main', 'main-lobe FWHM (equivalent diameter, um)', True), ('e_main', 'main-lobe energy fraction', True),
            ('ee50_d', '50% encircled-energy diameter (um)', True), ('mtf_3um', 'MTF at 3-um period', True),
            ('mtf_2um', 'MTF at 2-um period', True)]
    fig, axs = plt.subplots(1, 5, figsize=(23, 4))
    for ax, (c, lab, logy) in zip(axs, cols):
        for n in design_order(names):
            d = psf_df[psf_df.design == n].sort_values('z_um')
            if not d.empty:
                ax.plot(d.z_um, d[c], **_style(n))
        if logy:
            ax.set_yscale('log')
        if c == 'd_main' and ref_width:
            for f in (2.0, 3.0):
                ax.axhline(f * ref_width, color='k', lw=0.6, ls=':')
        if c == 'e_main' and (psf_df.design == 'gauss').any():
            ax.axhline(E_FRAC * focal_width(psf_df, 'gauss', 'e_main'), color='k', lw=0.6, ls=':')
        ax.set_xlabel('defocus z (um)')
        ax.set_title(lab, fontsize=9)
        ax.grid(alpha=0.3)
    axs[-1].legend(fontsize=6, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.suptitle('Lateral width and MTF of the optical PSF vs depth (physical pixel engine, no voxel integration)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def plot_psf_xz(xz, names, path, z_um=PSF_Z_UM, h_um=1.0 / 3):
    """x-z sections (max over y), every depth row normalised to its own maximum: the width of the bright band
    is the lateral spot size at that depth.  h_um = lateral sampling of psf_depth_profile (dx / q)."""
    import matplotlib.pyplot as plt
    names = [n for n in design_order(names) if n in xz]
    fig, axs = plt.subplots(1, len(names), figsize=(1.9 * len(names) + 1, 5.5), squeeze=False)
    for ax, n in zip(axs[0], names):
        a = xz[n]
        half = (a.shape[1] - 1) / 2 * h_um
        ax.imshow(np.log10(a / a.max(axis=1, keepdims=True) + 1e-4), aspect='auto', cmap='magma', vmin=-2, vmax=0,
                  extent=[-half, half, z_um[-1], z_um[0]])
        ax.set_title(n + ('\n(reference)' if is_reference(n) else ''), fontsize=7)
        ax.set_xlabel('x (um)', fontsize=7)
        ax.tick_params(labelsize=6)
    axs[0, 0].set_ylabel('z (um)')
    fig.suptitle('x-z sections of the PSF (max projection along y, log10, every depth normalised to its maximum)',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def plot_bead_fwhm(beads, names, path, solver='l1_tuned', K=100, col='fwhm_x', nf=1.0):
    import matplotlib.pyplot as plt
    edges = np.arange(-260, 261, 40)                # 40-um bins centred on -240 ... 0 ... 240 um (focus in one bin)
    mids = 0.5 * (edges[1:] + edges[:-1])
    cap = 2 * BEAD_WIN
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for n in design_order(names) + ['ground_truth']:
        d = beads[(beads.design == n) & (_sel(beads, solver, K, nf) | (beads.design == 'ground_truth'))]
        if d.empty:
            continue
        med = [_median_capped(d[(d.z_um >= a) & (d.z_um < b)][col], cap) for a, b in zip(edges[:-1], edges[1:])]
        st = dict(color='k', ls=':', lw=1, label='ground truth (object size)') if n == 'ground_truth' else _style(n)
        ax.plot(mids, med, marker='o', ms=3, **st)
    ax.axhline(cap, color='0.7', lw=0.6)
    ax.text(0.01, cap, f'>= {cap} um: no half-maximum inside the window (not resolved)', fontsize=7, color='0.4',
            va='bottom', transform=ax.get_yaxis_transform())
    ax.set_xlabel('bead depth z (um)')
    ax.set_ylabel(f'median {col.upper()} of reconstructed beads (um)')
    ax.set_title(f'Reconstructed lateral resolution vs depth (1-um beads, {solver} K={K}, noise x{nf:g})', fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def plot_pairs(frac, names, path, title=''):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(BAND_LABELS), figsize=(16, 3.8), sharey=True)
    if title:
        fig.suptitle(title, fontsize=9)
    for ax, b in zip(axs, BAND_LABELS):
        for n in design_order(names):
            d = frac[(frac.design == n) & (frac.band == b)].sort_values('sep_um')
            if not d.empty:
                ax.plot(d.sep_um, d.resolved, marker='o', ms=3, **_style(n))
        ax.set_title(f'|z| = {b}', fontsize=9)
        ax.set_xlabel('pair separation (um)')
        ax.axhline(0.5, color='k', lw=0.5, ls=':')
        ax.grid(alpha=0.3)
    axs[0].set_ylabel('fraction resolved (Rayleigh criterion)')
    axs[-1].legend(fontsize=6, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def plot_band_psnr(pv, names, path, test='capillaries', solver='l1_tuned', K=100):
    import matplotlib.pyplot as plt
    d = pv[(pv.test == test) & (pv.solver == solver) & (pv.K == K)]
    names = [n for n in design_order(names) if n in set(d.design)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / max(1, len(names))
    for i, n in enumerate(names):
        g = d[d.design == n]
        v = [g[f'psnr_band{b}'].mean() for b in range(len(BAND_LABELS))]
        st = _style(n)
        ax.bar(np.arange(len(BAND_LABELS)) + i * w, v, w, color=st['color'], label=st['label'],
               alpha=0.5 if st['ls'] == '--' else 0.9, hatch='//' if is_reference(n) else None)
    ax.set_xticks(np.arange(len(BAND_LABELS)) + 0.4 - w / 2)
    ax.set_xticklabels([f'|z| {b}' for b in BAND_LABELS])
    ax.set_ylabel('PSNR (dB)')
    lo = np.nanmin([d[f'psnr_band{b}'].mean() for b in range(len(BAND_LABELS))]) if len(d) else 0
    ax.set_ylim(bottom=max(0, lo - 6))
    ax.set_title(f'Reconstruction quality per depth band ({test}, {solver} K={K})', fontsize=9)
    ax.legend(fontsize=6, ncol=3)
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


@torch.no_grad()
def plot_recon_examples(cfg, device, thetas, tuned, path, kind='capillaries', solver=('l1', 100), volume=0):
    """x-z max projection of one test volume and x-y max projection of its deepest band, per design."""
    import matplotlib.pyplot as plt
    psfm, op, L = build_physics(cfg, device)
    ts = evaluate.TestSet(cfg, device, kind, volume + 1)
    x, nz = ts.x[volume:volume + 1], ts.noise[volume:volume + 1]
    z0, z1 = roi(cfg)
    zf = cfg.Nz // 2
    # deepest band (above or below focus) that contains objects in this volume
    deep, dlab = torch.arange(zf, z1), 'below focus'
    for b, lab in zip(reversed(band_slices(cfg)), reversed(BAND_LABELS)):
        cand = [(b[b > zf], f'+{lab}'), (b[b < zf], f'-{lab}')]
        cand = [(i, l) for i, l in cand if i.numel() and float(x[0, i.to(x.device)].max()) > 0]
        if cand:
            deep, dlab = max(cand, key=lambda c: float(x[0, c[0].to(x.device)].sum()))
            break
    recs = {'ground truth': x[0]}
    spec = _spec_fn(tuned)
    for n in design_order(thetas):
        sp = spec(n, *solver)
        if sp is None:
            continue
        op.set_psf(psfm(thetas[n].to(device)))
        sol = evaluate.make_solver(cfg, L, device, solver[0], sp['lam'], solver[1])
        recs[n] = torch.clamp(evaluate.recon(op, sol, x, nz, cfg.sigma_abs, solver[1])[0], min=0)
    fig, axs = plt.subplots(2, len(recs), figsize=(1.7 * len(recs) + 1, 6.5), squeeze=False)
    for j, (n, v) in enumerate(recs.items()):
        v = v.cpu()
        axs[0, j].imshow(v[z0:z1].amax(dim=1), aspect='auto', cmap='hot', vmin=0, vmax=1,
                         extent=[0, cfg.N * cfg.dx, (z1 - cfg.Nz // 2) * cfg.dz, (z0 - cfg.Nz // 2) * cfg.dz])
        axs[1, j].imshow(v[deep.cpu()].amax(dim=0), cmap='hot', vmin=0, vmax=1)
        axs[0, j].set_title(n + (' (ref.)' if is_reference(n) else ''), fontsize=6)
        for a in axs[:, j]:
            a.tick_params(labelsize=5)
    axs[0, 0].set_ylabel('z (um), x-z max projection', fontsize=7)
    axs[1, 0].set_ylabel(f'deepest band with objects (z = {dlab}), x-y projection', fontsize=7)
    fig.suptitle(f'{kind} test volume {volume}: {solver[0]} K={solver[1]} (lambda tuned per design)', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def plot_phantoms(cfg, device, path, kinds=('fine_mixed', 'capillaries', 'fine_bead_grid', 'fine_lateral_pairs')):
    import matplotlib.pyplot as plt
    from .pipeline import phantom_generator
    gen = phantom_generator(cfg, device)
    z0, z1 = roi(cfg)
    fig, axs = plt.subplots(2, len(kinds), figsize=(3.2 * len(kinds), 6.5))
    for j, k in enumerate(kinds):
        v = gen(k, 20_000_000)[0].cpu()
        axs[0, j].imshow(v[z0:z1].amax(dim=1), aspect='auto', cmap='hot',
                         extent=[0, cfg.N * cfg.dx, (z1 - cfg.Nz // 2) * cfg.dz, (z0 - cfg.Nz // 2) * cfg.dz])
        axs[1, j].imshow(v.amax(dim=0), cmap='hot', extent=[0, cfg.N * cfg.dx, cfg.N * cfg.dx, 0])
        axs[0, j].set_title(k, fontsize=9)
    axs[0, 0].set_ylabel('z (um)')
    axs[1, 0].set_ylabel('y (um)')
    fig.suptitle(f'Fine-grid phantoms (dx = {cfg.dx:g} um, objects within +-{cfg.slab * cfg.dz:.0f} um of focus)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    return fig


# ----------------------------------------------------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------------------------------------------------
def _fmt_width(v, cap=2 * BEAD_WIN):
    return f'≥{cap}' if v >= cap else f'{v:.2f}'


def write_summary_nb08(out_dir, cfg, thetas, psf_df, R, sel, runs_root):
    import pandas as pd
    L = ['# Notebook 08 · 横向分辨率敏感设定（dx = 1 um，±240 um）结果汇总（自动生成）', '',
         f'网格 N = {cfg.N}，dx = {cfg.dx:g} um，dz = {cfg.dz:g} um，Nz = {cfg.Nz}，物体在焦面 ±{cfg.slab * cfg.dz:.0f} um；'
         f'NA = {cfg.NA}，λ = {cfg.wavelength} um；噪声 σ = {cfg.sigma_abs:.3e}（在 fine_mixed 上标定，所有设计相同）。'
         '评估一律用物理 `pixel` 引擎；E2E 相位在连续 Zernike 引擎上训练。**低 NA 光束（EDOF:NA*、EDOF:gbeam*）只作参照**：'
         '真实系统的物镜 NA 固定为 0.2，必须保持对应的横向分辨率。', '']
    st = pd.DataFrame(E.run_status(runs_root))
    if not st.empty:
        st = st[st.run.str.contains(f'-{FINE_VARIANT}_', regex=False)]
        if not st.empty:
            L += ['## 0. 训练运行状态（E2E-fine）', '', st.round(3).to_markdown(index=False), '']
    L += ['## 1. 进入完整评估的设计（EDOF 家族按验证集 NMSE 选出）', '',
          '| 角色 | 设计 |', '|---|---|'] + [f'| {role(n)} | {n} |' for n in design_order(thetas)] + ['']
    if sel:
        L += ['验证集选择：' + '，'.join(f'{k} → `{v}`' for k, v in sel.items()), '']
    w0 = focal_width(psf_df, 'gauss')
    L += ['## 2. 光学 PSF：横向宽度与 MTF 随深度', '',
          f'透明光瞳（OR-PAM）焦点处主瓣半高宽 = **{w0:.2f} um**（理论 0.51 λ/NA = {0.51 * cfg.wavelength / cfg.NA:.2f} um；'
          '论文含 M² = 1.4 的理论值 1.90 um，实测 2.6 um。本模型 M² = 1，所以只比较趋势）。', '']
    rep = psf_report(psf_df[psf_df.design.isin(list(thetas))])
    if not rep.empty:
        for c, title in [('d_main', '主瓣半高宽（等效直径，um）'), ('e_main', '主瓣能量占比'),
                         ('ee50_d', '50% 能量直径（绕质心，um）'), ('mtf_3um', 'MTF @ 3 um 周期（半径方向平均）')]:
            t = rep.pivot_table(index='design', columns='|z| um', values=c).reindex(design_order(rep.design.unique()))
            L += [f'### {title}', '', t.round(3).to_markdown(), '']
    dof = dof_table(psf_df[psf_df.design.isin(list(thetas) + ['gauss'])])
    if not dof.empty:
        t = dof.pivot_table(index='design', columns=['definition', 'factor'], values='dof_contig_um').reindex(
            design_order(dof.design.unique()))
        t.columns = [f'{"严格" if d == "strict" else "只看宽度"} ≤{f:g}×（{f * w0:.2f} um）' for d, f in t.columns]
        L += ['### 横向景深：主瓣宽度不超过阈值的最长连续深度范围（um；计算范围 ±400 um）', '',
              f'"严格"还要求主瓣至少包含聚焦艾里斑主瓣能量的 {E_FRAC:g}（排除离焦光斑中心能量约 2% 的弱衍射亮点；'
              '轴锥镜的贝塞尔核很窄但只含约 3% 的能量，也会被排除）；"只看宽度"不加能量条件。', '',
              t.round(0).to_markdown(), '']
    beads, pairs, pv = R['beads'], R['pairs'], R['image']
    L += ['## 3. 重建珠子的横向 FWHM_x 中位数（um；≥%d 表示窗口内测不到半高 = 未分辨）' % (2 * BEAD_WIN), '',
          '分辨率靶在两种信噪比下评估：名义噪声（×1，与图像质量相同）和明亮的标定珠子（噪声 ×0.1，λ 按噪声同比缩小）。'
          '名义噪声下，透明光瞳离焦 30 um 的 1 um 珠子峰值只有约 1σ，远离焦点处的宽度主要由噪声决定。', '']
    for nf in RES_NOISE:
        for so, K in SOLVERS:
            if nf != 1.0 and (so, K) != ('l1', 100):
                continue
            tb, tf = bead_table(beads, 'fwhm_x', f'{so}_tuned', K, nf)
            if tb.empty:
                continue
            tb = tb.reindex([n for n in design_order(list(tb.index)) if n != 'ground_truth'] + ['ground_truth'])
            L += [f'### {so} K={K}，噪声 ×{nf:g}', '', tb.map(lambda v: _fmt_width(v) if np.isfinite(v) else '—').to_markdown(),
                  '']
    for nf in RES_NOISE:
        tz, _ = bead_table(beads, 'fwhm_z', 'l1_tuned', 100, nf)
        if not tz.empty:
            L += [f'### 重建珠子的轴向 FWHM_z 中位数（um；l1 K=100，噪声 ×{nf:g}）', '', tz.round(1).to_markdown(), '']
    L += ['## 4. 横向两点分辨极限（um；≥50% 点对可分辨的最小间距；— 表示 8 um 也分不开）', '']
    for nf in RES_NOISE:
        for so, K in SOLVERS:
            if nf != 1.0 and (so, K) != ('l1', 100):
                continue
            frac, lim = pair_table(pairs, f'{so}_tuned', K, nf)
            if lim.empty:
                continue
            lim = lim.reindex(design_order(list(lim.index)))
            L += [f'### {so} K={K}，噪声 ×{nf:g}', '', lim.map(lambda v: f'{v:g}' if np.isfinite(v) else '—').to_markdown(), '']
            if so == 'l1' and K == 100:
                t = frac.pivot_table(index=['design', 'band'], columns='sep_um', values='resolved').round(2)
                L += [f'可分辨比例（l1 K=100，噪声 ×{nf:g}）：', '', t.to_markdown(), '']
    L += ['## 5. 图像质量（PSNR dB，ROI 内；以及各深度段）', '']
    for (so, K), g in pv.groupby(['solver', 'K']):
        t = g.groupby(['design', 'test'])[['psnr', 'ssim', 'psnr_band0', 'psnr_band1', 'psnr_band2']].mean()
        t = t.reset_index().pivot_table(index='design', columns='test', values='psnr').reindex(
            design_order(g.design.unique()))
        L += [f'### {so} K={K}：整体 PSNR', '', t.round(2).to_markdown(), '']
        tb = g[g.test == 'capillaries'].groupby('design')[[f'psnr_band{b}' for b in range(3)]].mean()
        if not tb.empty:
            tb.columns = [f'|z| {b}' for b in BAND_LABELS]
            L += [f'### {so} K={K}：capillaries 各深度段 PSNR', '', tb.reindex(design_order(tb.index)).round(2).to_markdown(), '']
    c1, c2 = image_comparisons(pv)
    c1.to_csv(os.path.join(out_dir, 'paired_vs_openpam.csv'), index=False)
    c2.to_csv(os.path.join(out_dir, 'seed_summary_vs_openpam.csv'), index=False)
    if not c2.empty:
        cols = ['solver', 'K', 'test', 'metric', 'family', 'n_seeds', 'mean_diff', 'ci_lo', 'ci_hi', 'per_seed']
        L += ['## 6. E2E-fine 相对 openPAM（种子级两级 bootstrap，95% CI）', '', c2[cols].round(3).to_markdown(index=False), '']
    if not c1.empty:
        d = c1[(c1.metric == 'psnr') & ~c1.design.str.contains('#s[12]', regex=True)]
        cols = ['solver', 'K', 'test', 'design', 'mean_diff', 'ci_lo', 'ci_hi', 'frac_positive', 'n']
        L += ['## 7. 各设计相对 openPAM 的 PSNR 配对差异（按体积配对）', '', d[cols].round(3).to_markdown(index=False), '']
    v = verdicts_nb08(cfg, psf_df, R, thetas, sel, c1, c2)
    L += ['## 8. 自动判读', ''] + v
    path = os.path.join(out_dir, 'summary_nb08.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    return path


def _psf_at(psf_df, n, z, col='d_main'):
    d = psf_df[(psf_df.design == n) & np.isclose(psf_df.z_um.abs(), z)]
    return float(d[col].mean()) if not d.empty else float('nan')


def verdicts_nb08(cfg, psf_df, R, thetas, sel, c1, c2):
    out = []
    w0 = focal_width(psf_df, 'gauss')
    dof = dof_table(psf_df[psf_df.design.isin(list(thetas) + ['gauss'])])

    def dof_of(n, f=2.0, definition='strict'):
        d = dof[(dof.design == n) & np.isclose(dof.factor, f) & (dof.definition == definition)]
        return float(d.dof_contig_um.iloc[0]) if not d.empty else float('nan')
    # (1) the paper's qualitative claims at PSF level
    for n in ('gauss', 'ORPAM-gbeam1'):
        if n in thetas:
            a, b = _psf_at(psf_df, n, 0), _psf_at(psf_df, n, 45)
            e1, e2 = _psf_at(psf_df, n, 0, 'ee50_d'), _psf_at(psf_df, n, 45, 'ee50_d')
            out.append(f'- 论文判据 1（OR-PAM 离焦后横向分辨率迅速变差；论文 2.6 → 4.5 um @ 45 um）：`{n}` 50% 能量直径 '
                       f'{e1:.2f} um（焦点）→ {e2:.2f} um（离焦 45 um），{e2 / e1:.1f} 倍；严格横向景深（≤ 2× 焦点宽度）'
                       f'{dof_of(n):.0f} um（主瓣宽度 {a:.2f} → {b:.2f} um：离焦后剩下的窄主瓣是能量很低的中心衍射亮点）')
    if 'openpam' in thetas:
        for f in (2.0, 3.0):
            d_o, d_g = dof_of('openpam', f), dof_of('gauss', f)
            if d_o > 2 * d_g:
                verdict = '定性复现（openPAM 明显更长）' + ('' if d_o >= 700 else '，但远短于论文的约 750 um')
            else:
                verdict = '未复现（本模型中 openPAM 的景深没有明显长于 OR-PAM）'
            out.append(f'- 论文判据 2（openPAM 在长景深内保持衍射极限横向分辨率；论文约 750 um）：严格定义、主瓣 ≤ {f:g}× 焦点宽度'
                       f'（{f * w0:.2f} um）的连续深度范围：openPAM {d_o:.0f} um，OR-PAM {d_g:.0f} um → {verdict}')
        if np.isfinite(_psf_at(psf_df, 'openpam', 240)):
            out.append(f'- |z| = 240 um 处：openPAM 主瓣 {_psf_at(psf_df, "openpam", 240):.2f} um、主瓣能量 '
                       f'{_psf_at(psf_df, "openpam", 240, "e_main"):.3f}、50% 能量直径 '
                       f'{_psf_at(psf_df, "openpam", 240, "ee50_d"):.1f} um（OR-PAM {_psf_at(psf_df, "gauss", 240, "ee50_d"):.1f} um）')
    # (2) the paper's claim at reconstruction level (Fig. 4: OR-PAM 7.5 -> 14-39 um, openPAM 7.5 -> 7.6-10.7 um)
    beads = R['beads']
    for nf in RES_NOISE:
        tb, _ = bead_table(beads, 'fwhm_x', 'l1_tuned', 100, nf)
        if not tb.empty and {'gauss', 'openpam'} <= set(tb.index):
            g, o = tb.loc['gauss'], tb.loc['openpam']
            out.append(f'- 论文判据 3（重建图像：OR-PAM 离焦后 FWHM 增大数倍，openPAM 基本保持；噪声 ×{nf:g}）：重建珠子 FWHM_x '
                       f'中位数（l1 K=100）OR-PAM {" / ".join(_fmt_width(g[b]) for b in BAND_LABELS if b in g)} um，openPAM '
                       f'{" / ".join(_fmt_width(o[b]) for b in BAND_LABELS if b in o)} um（|z| = {" / ".join(BAND_LABELS)}）')
    # (3) E2E-fine vs openPAM and the classical phase EDOF designs
    if c2 is not None and not c2.empty:
        for r in c2[(c2.metric.isin(['psnr', 'psnr_band2'])) & (c2.solver == 'l1_tuned') & c2.mean_diff.notna()].itertuples():
            s = '显著 >0' if r.ci_lo > 0 else ('显著 <0' if r.ci_hi < 0 else '不显著')
            out.append(f'- {r.family} vs openPAM（{r.test}，l1 K={r.K}，{r.metric}）：{r.mean_diff:+.2f} dB '
                       f'[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]（{r.n_seeds} 个种子，{s}）')
    if c1 is not None and not c1.empty:
        best = c1[(c1.metric == 'psnr') & (c1.solver == 'l1_tuned') & (c1.K == 100) & (c1.test == 'capillaries')]
        if not best.empty:
            b = best.sort_values('mean_diff', ascending=False)
            top = b[~b.design.map(is_reference)].head(3)
            out.append('- capillaries（l1 K=100）PSNR 排名前三的 NA-0.2 设计（相对 openPAM）：' +
                       '；'.join(f'`{r.design}` {r.mean_diff:+.2f} dB' for r in top.itertuples()))
            ref = b[b.design.map(is_reference)]
            for r in ref.itertuples():
                out.append(f'- 参照 `{r.design}`（低 NA，只作参照）：相对 openPAM {r.mean_diff:+.2f} dB [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]')
    # (3b) E2E-fine against the best classical phase designs and against the coarse-grid E2E mask (seed level)
    pv = R['image']
    for ref in (sel.get('cubic'), sel.get('axicon'), 'E2E-coarse[A-zern]'):
        if ref is None or ref not in set(pv.design):
            continue
        ss = E.seed_summary(pv[(pv.solver == 'l1_tuned')], 'psnr', reference=ref)
        for r in ss[ss.family.str.startswith('E2E-fine') & ss.mean_diff.notna()].itertuples():
            s = '显著 >0' if r.ci_lo > 0 else ('显著 <0' if r.ci_hi < 0 else '不显著')
            out.append(f'- {r.family} vs `{ref}`（{r.test}，l1 K={r.K}，PSNR）：{r.mean_diff:+.2f} dB '
                       f'[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]（{s}）')
    # (4) lateral two-point limits of the reference beam vs the NA-0.2 designs
    for nf in RES_NOISE:
        _, lim = pair_table(R['pairs'], 'l1_tuned', 100, nf)
        if lim.empty:
            continue
        for n in design_order(list(lim.index)):
            out.append(f'- 两点分辨极限（l1 K=100，噪声 ×{nf:g}）`{n}`：' + ' / '.join(
                (f'{lim.loc[n, b]:g}' if b in lim.columns and np.isfinite(lim.loc[n, b]) else '—') for b in BAND_LABELS)
                + f' um（|z| = {" / ".join(BAND_LABELS)}）' + ('  ← 低 NA 参照' if is_reference(n) else ''))
    for n in [m for m in thetas if is_reference(m)]:
        v3, g3 = _psf_at(psf_df, n, 0, 'mtf_3um'), _psf_at(psf_df, "gauss", 0, "mtf_3um")
        v2 = _psf_at(psf_df, n, 0, 'mtf_2um')
        out.append(f'- `{n}`（参照）焦点处 MTF @ 3 um = {v3:.3f}（OR-PAM {g3:.3f}，为其 {100 * v3 / g3:.0f}%），MTF @ 2 um = '
                   f'{v2:.4f}：低 NA 光束在光学上就削弱' + ('（2 um 周期已接近截止）' if v2 < 1e-3 else '') +
                   '了细节对应的高空间频率，求解器只能恢复测量里还留下的信息')
    return out or ['（没有可判读的结果）']
