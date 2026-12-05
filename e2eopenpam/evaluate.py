# -*- coding: utf-8 -*-
"""
Evaluation suites (all reconstructions under torch.no_grad, fixed seeds, identical noise realisations per design):

  evaluate_designs   : designs x solvers x K x noise level x test-object family  -> PSNR / SSIM / NMSE / MAE
  tune_lambda        : per-design lambda grid search on the VALIDATION split (fair baselines)
  resolution_suite   : axial-pair resolvability vs separation, bead FWHM (lateral / axial) vs depth
  analyze_design     : PSF depth correlation, axial CRLB, singular-value spectrum of A_theta
  robustness_suite   : measurement generated with a perturbed system (noise, defocus, phase error, quantisation,
                       axial scaling, h(t) mismatch), reconstruction with the nominal model
Rows are plain dicts -> pandas.DataFrame(rows).to_csv(...) in the notebooks.
"""
import copy
import math

import numpy as np
import torch

from . import data, metrics, optics, physics, solvers
from .pipeline import build_denoiser, build_physics, phantom_generator, roi


# ----------------------------------------------------------------------------------------------------------------
class TestSet:
    def __init__(self, cfg, device, kind, n, split='test', slab=None, seed_offset=0):
        gen = phantom_generator(cfg, device)
        self.kind = kind
        items = [gen(kind, data.SPLIT_OFFSETS[split] + seed_offset + i, slab) for i in range(n)]
        self.x = torch.stack([v for v, _ in items], 0)
        self.meta = [m for _, m in items]
        # noise realisations: identical for every design (paired comparisons), but distinct between splits
        # (lambda tuned on 'val' never sees the 'test' noise) and between object families
        import zlib
        nseed = 4242 + seed_offset + {'train': 0, 'val': 1, 'test': 2}[split] * 100_000 + zlib.crc32(kind.encode()) % 50_000
        g = torch.Generator(device=device).manual_seed(nseed)
        self.noise = torch.randn(self.x.shape, device=device, generator=g)


def make_testsets(cfg, device, n=8, kinds=('mixed', 'vessels', 'beads', 'dense_vessels'), slab=None):
    return {k: TestSet(cfg, device, k, n, slab=slab) for k in kinds}


def make_solver(cfg, L, device, reg, lam, K, eta=None, beta=None, x0=None):
    """Fixed-parameter solver ('l1' | 'drunet' | 'ffdnet'), optionally with learned eta/beta tensors copied in."""
    den = None if reg == 'l1' else build_denoiser(cfg.replace(reg=reg), device)
    s = solvers.UnrolledFISTA(K, L, reg='l1' if reg == 'l1' else 'pnp', denoiser=den, lam=lam,
                              init=x0 or cfg.x0, positivity=cfg.positivity, ckpt=False).to(device)
    with torch.no_grad():
        if eta is not None:
            s.raw_eta.data = eta.clone().to(device)
        if beta is not None:
            s.raw_beta.data = beta.clone().to(device)
            s.learn_beta = True
    return s


@torch.no_grad()
def recon(op, solver, x, noise, sigma, K):
    y = op.A(x) + sigma * noise
    return solver(y, op, K=K)


@torch.no_grad()
def eval_batch(op, solver, ts, sigma, K, cfg, bs=2, keep=False, per_volume=False):
    out = {'psnr': [], 'ssim': [], 'nmse': [], 'mae': []}
    recs = []
    for s in range(0, ts.x.shape[0], bs):
        x, nz = ts.x[s:s + bs], ts.noise[s:s + bs]
        xh = recon(op, solver, x, nz, sigma, K)
        m = metrics.all_metrics(xh, x, roi=roi(cfg))
        for k in out:
            out[k] += m[k].tolist()
        if keep:
            recs.append(xh.cpu())
    res = {k: float(np.mean(v)) for k, v in out.items()}
    res.update({k + '_std': float(np.std(v)) for k, v in out.items()})
    ret = [res]
    if keep:
        ret.append(torch.cat(recs, 0))
    if per_volume:
        ret.append(out)
    return ret[0] if len(ret) == 1 else tuple(ret)


def paired_bootstrap(a, b, n_boot=10000, seed=0, ci=0.95):
    """Mean of the paired difference a_i - b_i (same test volumes and noise) with a bootstrap CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    bs = d[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {'mean_diff': float(d.mean()), 'ci_lo': float(lo), 'ci_hi': float(hi), 'n': int(d.size),
            'frac_positive': float((d > 0).mean())}


def evaluate_designs(cfg, device, design_thetas, solver_specs, testsets, K_list=(10, 30, 60), noise_factors=(1.0,),
                     psfm=None, op=None, L=None, verbose=True, per_volume_rows=None):
    """design_thetas: {name: theta (M x M)};  solver_specs: {name: dict(reg, lam, eta(optional), beta(optional))}
    or a callable(design_name) -> such a dict (e.g. per-design tuned lambda).
    If `per_volume_rows` is a list, one row per test volume is appended to it (for paired statistics)."""
    if psfm is None:
        psfm, op, L = build_physics(cfg, device)
    rows = []
    for dname, theta in design_thetas.items():
        op.set_psf(psfm(theta.to(device)))
        specs = solver_specs(dname) if callable(solver_specs) else solver_specs
        for sname, sp in specs.items():
            for K in K_list:
                solver = make_solver(cfg, L, device, sp['reg'], sp['lam'], K, sp.get('eta'), sp.get('beta'))
                for nf in noise_factors:
                    for tname, ts in testsets.items():
                        r, pv = eval_batch(op, solver, ts, cfg.sigma_abs * nf, K, cfg, per_volume=True)
                        key = {'design': dname, 'solver': sname, 'reg': sp['reg'], 'lam': sp['lam'], 'K': K,
                               'noise_factor': nf, 'test': tname}
                        rows.append({**key, **r})
                        if per_volume_rows is not None:
                            for i in range(len(pv['psnr'])):
                                per_volume_rows.append({**key, 'volume': i, **{k: v[i] for k, v in pv.items()}})
                        if verbose:
                            print(f'{dname:>14s} | {sname:>10s} | K={K:3d} | noise x{nf:<4g} | {tname:>13s} | '
                                  f'PSNR {r["psnr"]:6.2f}  SSIM {r["ssim"]:.4f}  NMSE {r["nmse"]:.4f}')
    return rows


def tune_lambda(cfg, device, theta, reg, K, lams, valset, psfm=None, op=None, L=None, metric='nmse'):
    """Grid search of lambda on the validation split for a fixed design / solver / K.  Returns (best_lam, rows)."""
    if psfm is None:
        psfm, op, L = build_physics(cfg, device)
    op.set_psf(psfm(theta.to(device)))
    rows = []
    for lam in lams:
        solver = make_solver(cfg, L, device, reg, lam, K)
        r = eval_batch(op, solver, valset, cfg.sigma_abs, K, cfg)
        rows.append({'lam': lam, **r})
    key = (lambda r: r['nmse']) if metric == 'nmse' else (lambda r: -r[metric])
    best = min(rows, key=key)
    return best['lam'], rows


# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def resolution_suite(cfg, device, design_thetas, solver_spec_fn, K, n_pairs_vol=4, n_grid_vol=4, psfm=None, op=None,
                     L=None, noise_factor=1.0):
    """Axial-pair resolvability (fraction resolved per separation) and bead FWHM vs depth for every design."""
    if psfm is None:
        psfm, op, L = build_physics(cfg, device)
    tp = TestSet(cfg, device, 'axial_pairs', n_pairs_vol)
    tg = TestSet(cfg, device, 'bead_grid', n_grid_vol)
    pair_rows, fwhm_rows = [], []
    for dname, theta in design_thetas.items():
        op.set_psf(psfm(theta.to(device)))
        sp = solver_spec_fn(dname)
        solver = make_solver(cfg, L, device, sp['reg'], sp['lam'], K, sp.get('eta'), sp.get('beta'))
        for i in range(tp.x.shape[0]):
            xh = recon(op, solver, tp.x[i:i + 1], tp.noise[i:i + 1], cfg.sigma_abs * noise_factor, K)[0]
            pairs = tp.meta[i]['pairs']
            for p, r in zip(pairs, metrics.axial_pair_resolved(xh, pairs)):
                # depth of the pair centre from the focal plane (for depth-resolved reporting)
                pair_rows.append({'design': dname, 'z_um': ((p['z1'] + p['z2']) / 2 - cfg.Nz // 2) * cfg.dz, **r})
        for i in range(tg.x.shape[0]):
            xh = recon(op, solver, tg.x[i:i + 1], tg.noise[i:i + 1], cfg.sigma_abs * noise_factor, K)[0]
            for r in metrics.bead_fwhm(xh, tg.meta[i]['beads'], cfg.dx, cfg.dz):
                fwhm_rows.append({'design': dname, 'depth_um': (r['iz'] - cfg.Nz // 2) * cfg.dz, **r})
        # reference: FWHM of the ground-truth beads themselves (object size, not resolution)
    for i in range(tg.x.shape[0]):
        for r in metrics.bead_fwhm(tg.x[i], tg.meta[i]['beads'], cfg.dx, cfg.dz):
            fwhm_rows.append({'design': 'ground_truth', 'depth_um': (r['iz'] - cfg.Nz // 2) * cfg.dz, **r})
    return pair_rows, fwhm_rows


@torch.no_grad()
def lateral_pair_suite(cfg, device, design_thetas, solver_spec_fn, K, n_vol=4, psfm=None, op=None, L=None,
                       noise_factor=1.0):
    """Lateral two-point resolvability (pairs 4-16 um apart along x, random depths) for every design."""
    if psfm is None:
        psfm, op, L = build_physics(cfg, device)
    tp = TestSet(cfg, device, 'lateral_pairs', n_vol)
    rows = []
    for dname, theta in design_thetas.items():
        op.set_psf(psfm(theta.to(device)))
        sp = solver_spec_fn(dname)
        solver = make_solver(cfg, L, device, sp['reg'], sp['lam'], K, sp.get('eta'), sp.get('beta'))
        for i in range(tp.x.shape[0]):
            xh = recon(op, solver, tp.x[i:i + 1], tp.noise[i:i + 1], cfg.sigma_abs * noise_factor, K)[0]
            for r in metrics.lateral_pair_resolved(xh, tp.meta[i]['pairs']):
                rows.append({'design': dname, **r})
    return rows


# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def analyze_design(cfg, device, theta, psfm=None, op=None, svd=True):
    """Encoding-quality / conditioning descriptors of a phase mask (independent of any reconstruction)."""
    if psfm is None:
        psfm, op, _ = build_physics(cfg, device)
    g = psfm(theta.to(device))
    op.set_psf(g)
    zf = cfg.Nz // 2
    z0, z1 = zf - cfg.slab, zf + cfg.slab + 1
    C = optics.depth_correlation_matrix(g[z0:z1])
    Cs = optics.depth_correlation_matrix_maxshift(g[z0:z1])
    n = C.shape[0]
    off = ~torch.eye(n, dtype=torch.bool, device=C.device)
    band = (torch.arange(n)[:, None] - torch.arange(n)[None, :]).abs().to(C.device)
    out = {'corr_mean_offdiag': float(C[off].mean()), 'corr_maxshift_mean_offdiag': float(Cs[off].mean()),
           'corr_neighbors_1': float(C[band == 1].mean()), 'corr_neighbors_2': float(C[band == 2].mean()),
           'corr_maxshift_neighbors_1': float(Cs[band == 1].mean()),
           'corr_maxshift_neighbors_2': float(Cs[band == 2].mean()),
           'peak_intensity_focus': float(g[zf].max()), 'peak_intensity_mean_slab': float(g[z0:z1].amax(dim=(1, 2)).mean())}
    ks, crlb = metrics.axial_crlb(op, cfg.sigma_abs, z_range=(z0, z1), dz=cfg.dz)
    out['crlb_z_median_um'] = float(crlb.median())
    out['crlb_z_mean_um'] = float(crlb.mean())
    if svd:
        s = op.singular_values()
        out.update({'sv_' + k: v for k, v in metrics.spectrum_summary(s).items()})
    arrays = {'psf_centered': optics.PSFModel.centered(g).cpu(), 'corr': C.cpu(), 'corr_maxshift': Cs.cpu(),
              'crlb_k': ks, 'crlb_um': crlb}
    if svd:
        arrays['svals'] = s.flatten().cpu()
    return out, arrays


# ----------------------------------------------------------------------------------------------------------------
# "Inverse crime" control: measurements simulated on a 2x finer grid, reconstructed with the nominal coarse model
# ----------------------------------------------------------------------------------------------------------------
def _tri_pool2(x, dim):
    """Centred [1/4, 1/2, 1/4] smoothing along `dim` (periodic) followed by stride-2 sampling: coarse voxel i is
    the local average around fine sample 2i (same centre as the coarse voxel)."""
    y = 0.25 * torch.roll(x, 1, dims=dim) + 0.5 * x + 0.25 * torch.roll(x, -1, dims=dim)
    idx = torch.arange(0, x.shape[dim], 2, device=x.device)
    return torch.index_select(y, dim, idx)


class FineGridSimulator:
    """Measurement generator on a grid refined by 2 in x, y and z (dx/2, dz/2 = dt/2), sharing the physical
    object (same phantom seeds in micrometres), the same optics and h(t) (cubic interpolation at half samples,
    time origin pinned to fine sample 2*argmax so the coarse and fine time axes coincide).  The fine measurement
    is sampled at the coarse scan positions / ToF samples; the coarse ground truth is the centred local average
    of the fine object.  Reconstruction always uses the nominal coarse operator -> no inverse crime."""

    def __init__(self, cfg, device):
        from scipy.interpolate import CubicSpline
        from . import assets
        self.cfg, self.device = cfg, device
        N2, Nz2 = 2 * cfg.N, 2 * cfg.Nz
        self.psf_f = optics.PSFModel(N2, Nz2, cfg.wavelength, cfg.NA, cfg.n_medium, cfg.dx / 2, cfg.dz / 2,
                                     z_focus=2 * (cfg.Nz // 2), oversample=cfg.oversample,
                                     psf_power=cfg.psf_power, pupil_norm=cfg.pupil_norm,
                                     resample=cfg.pupil_resample, fov=cfg.pupil_fov).to(device)
        h = physics.normalize_ht(assets.load_ht_raw()).double().numpy()
        t = np.arange(h.size)
        hf = CubicSpline(t, h)(np.arange(0, h.size - 1 + 1e-9, 0.5)) / 2.0        # midpoint rule over dz/2
        i0 = int(np.argmax(h))
        self.op_f = physics.OpenPAMOperator(torch.from_numpy(hf).float(), Nz2, N2, device)
        self.op_f.h = physics.embed_ht(torch.from_numpy(hf).float(), Nz2, origin=2 * i0).to(device)
        self.op_f.H = torch.fft.rfft(self.op_f.h)
        self.gen_f = data.PhantomGenerator(N2, Nz2, cfg.dx / 2, cfg.dz / 2, z_focus=2 * (cfg.Nz // 2),
                                           slab=2 * cfg.slab, device=device)

    def set_theta(self, theta):
        self.op_f.set_psf(self.psf_f(theta.to(self.device)))

    def object(self, kind, seed):
        xf = self.gen_f(kind, seed)[0]
        xc = xf
        for d in (0, 1, 2):
            xc = _tri_pool2(xc, d)
        return xf, xc

    @torch.no_grad()
    def measure(self, xf):
        y = self.op_f.A(xf[None])[0]
        return y[::2, ::2, ::2]


@torch.no_grad()
def inverse_crime_suite(cfg, device, design_thetas, solver_spec_fn, K, n=4, kind='mixed', verbose=True,
                        per_volume_rows=None):
    """For every design: PSNR/SSIM/NMSE when the measurement comes from the SAME coarse model ('coarse', inverse
    crime) vs from the 2x finer simulator ('fine'), identical objects and noise.  A design whose advantage
    survives in the 'fine' column does not owe it to the discretisation shared by data and reconstruction."""
    psfm, op, L = build_physics(cfg, device)
    fs = FineGridSimulator(cfg, device)
    objs = [fs.object(kind, data.SPLIT_OFFSETS['test'] + 900_000 + i) for i in range(n)]
    g = torch.Generator(device=device).manual_seed(777)
    noise = [torch.randn(cfg.Nz, cfg.N, cfg.N, device=device, generator=g) for _ in range(n)]
    rows = []
    for dname, theta in design_thetas.items():
        op.set_psf(psfm(theta.to(device)))
        fs.set_theta(theta)
        sp = solver_spec_fn(dname)
        solver = make_solver(cfg, L, device, sp['reg'], sp['lam'], K, sp.get('eta'), sp.get('beta'))
        for mode in ('coarse', 'fine'):
            ps, ss, ns = [], [], []
            for vol, ((xf, xc), nz) in enumerate(zip(objs, noise)):
                y = op.A(xc[None])[0] if mode == 'coarse' else fs.measure(xf)
                xh = solver((y + cfg.sigma_abs * nz)[None], op, K=K)
                m = metrics.all_metrics(xh, xc[None], roi=roi(cfg))
                ps.append(float(m['psnr'][0]))
                ss.append(float(m['ssim'][0]))
                ns.append(float(m['nmse'][0]))
                if per_volume_rows is not None:
                    per_volume_rows.append({'design': dname, 'measurement': mode, 'volume': vol, 'psnr': ps[-1],
                                            'ssim': ss[-1], 'nmse': ns[-1]})
            rows.append({'design': dname, 'measurement': mode, 'psnr': float(np.mean(ps)), 'ssim': float(np.mean(ss)),
                         'nmse': float(np.mean(ns)), 'K': K})
            if verbose:
                print(f'{dname:>16s} | {mode:6s} | PSNR {rows[-1]["psnr"]:6.2f}  SSIM {rows[-1]["ssim"]:.4f}')
    return rows


# ----------------------------------------------------------------------------------------------------------------
def stretch_ht(ht, factor):
    """Time-stretch h(t) by `factor` (>1: slower / lower-frequency transducer) around its peak, by interpolation."""
    h = ht.detach().cpu().double().numpy()
    i0 = int(np.argmax(h))
    t = np.arange(h.size) - i0
    hs = np.interp(t / factor, t, h, left=0.0, right=0.0)
    hs = torch.from_numpy(hs).float()
    hs = hs - hs.mean()
    # keep the energy of the (already normalised) input: openPAM's h / sum(h^2) is NOT idempotent, re-applying it
    # would rescale the measurement by ~1 / sum(h^2) (a x12 gain error instead of a pure shape mismatch)
    return hs * (torch.as_tensor(h).float().norm() / hs.norm())


def smooth_random_phase(M, rms, seed, corr=6):
    """Smooth random phase error whose rms INSIDE the pupil (rho <= 1) equals `rms` (rad)."""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(1, 1, corr, corr, generator=g)
    ph = torch.nn.functional.interpolate(raw, size=(M, M), mode='bicubic', align_corners=False)[0, 0]
    ap = optics.pupil_grid(M)[2] <= 1
    ph = ph - ph[ap].mean()
    return ph * (rms / ph[ap].std()) * ap.float()


@torch.no_grad()
def robustness_suite(cfg, device, design_thetas, solver_spec_fn, K, testset, perturbations=None, verbose=True,
                     n_err_seeds=10, per_volume_rows=None):
    """For each perturbation the MEASUREMENT is simulated with a perturbed system while the reconstruction uses the
    nominal (design) model -- the usual test of sensitivity to calibration errors.
    Random perturbations (phase errors) are drawn `n_err_seeds` times with the SAME realisations for every design;
    with `per_volume_rows` one row per (perturbation, realisation, volume) is recorded for paired statistics."""
    from . import assets
    psfm, op, L = build_physics(cfg, device)
    ht0 = physics.normalize_ht(assets.load_ht_raw())
    perturbations = perturbations or [
        ('nominal', {}),
        ('noise_x0.5', {'noise': 0.5}), ('noise_x2', {'noise': 2.0}), ('noise_x4', {'noise': 4.0}),
        ('focus_shift_+2', {'focus_shift': 2}), ('focus_shift_-4', {'focus_shift': -4}),
        ('phase_err_0.2rad', {'phase_rms': 0.2}), ('phase_err_0.5rad', {'phase_rms': 0.5}),
        ('quant_16lv', {'quant': 16}), ('quant_8lv', {'quant': 8}), ('quant_4lv', {'quant': 4}),
        ('axial_scale_+3%', {'dz_scale': 1.03}), ('axial_scale_-3%', {'dz_scale': 0.97}),
        ('ht_stretch_+5%', {'ht_stretch': 1.05}), ('ht_stretch_-5%', {'ht_stretch': 0.95}),
        ('ht_shift_1', {'ht_shift': 1}),
    ]
    rows = []
    for dname, theta in design_thetas.items():
        theta = theta.to(device)
        sp = solver_spec_fn(dname)
        solver = make_solver(cfg, L, device, sp['reg'], sp['lam'], K, sp.get('eta'), sp.get('beta'))
        op.set_psf(psfm(theta))                         # nominal model used by the reconstruction
        for pname, p in perturbations:
            zf = cfg.Nz // 2 + p.get('focus_shift', 0)
            psf_true = optics.PSFModel(cfg.N, cfg.Nz, cfg.wavelength, cfg.NA, cfg.n_medium, cfg.dx,
                                       cfg.dz * p.get('dz_scale', 1.0), z_focus=zf, oversample=cfg.oversample,
                                       psf_power=cfg.psf_power, pupil_norm=cfg.pupil_norm,
                                       resample=cfg.pupil_resample, fov=cfg.pupil_fov).to(device)
            ht = ht0
            if 'ht_stretch' in p:
                ht = stretch_ht(ht0, p['ht_stretch'])
            ps, ss, ns = [], [], []
            for es in (range(n_err_seeds) if 'phase_rms' in p else [None]):
                # --- perturbed acquisition system ---
                th_true = theta
                if 'phase_rms' in p:
                    # smooth fabrication / SLM error (outside the aperture it is irrelevant: zero pupil amplitude)
                    # error map on the mask's own grid (masks may be 192 x 192 / 512 x 512, not cfg.M); the smooth
                    # map is band-limited (corr x corr control points), so its statistics do not depend on the grid
                    err = smooth_random_phase(theta.shape[-1], p['phase_rms'], seed=1000 + es).to(device)
                    th_true = theta * torch.exp(1j * err) if torch.is_complex(theta) else theta + err
                if 'quant' in p:
                    th_true = (theta.abs() * torch.exp(1j * optics.quantize_phase(torch.angle(theta), p['quant']))
                               if torch.is_complex(theta) else optics.quantize_phase(theta, p['quant']))
                op_true = physics.OpenPAMOperator(ht, cfg.Nz, cfg.N, device).set_psf(psf_true(th_true))
                if 'ht_shift' in p:
                    op_true.h = torch.roll(op_true.h, p['ht_shift'])
                    op_true.H = torch.fft.rfft(op_true.h)
                sig = cfg.sigma_abs * p.get('noise', 1.0)
                vol = 0
                for s in range(0, testset.x.shape[0], 2):
                    x, nz = testset.x[s:s + 2], testset.noise[s:s + 2]
                    y = op_true.A(x) + sig * nz
                    xh = solver(y, op, K=K)
                    m = metrics.all_metrics(xh, x, roi=roi(cfg))
                    ps += m['psnr'].tolist()
                    ss += m['ssim'].tolist()
                    ns += m['nmse'].tolist()
                    if per_volume_rows is not None:
                        for i in range(x.shape[0]):
                            per_volume_rows.append({'design': dname, 'perturbation': pname,
                                                    'err_seed': -1 if es is None else es, 'volume': vol + i,
                                                    'psnr': float(m['psnr'][i]), 'ssim': float(m['ssim'][i]),
                                                    'nmse': float(m['nmse'][i])})
                    vol += x.shape[0]
            row = {'design': dname, 'perturbation': pname, 'psnr': float(np.mean(ps)), 'ssim': float(np.mean(ss)),
                   'nmse': float(np.mean(ns))}
            rows.append(row)
            if verbose:
                print(f'{dname:>14s} | {pname:>18s} | PSNR {row["psnr"]:6.2f} SSIM {row["ssim"]:.4f} NMSE {row["nmse"]:.4f}')
    return rows
