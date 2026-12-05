# -*- coding: utf-8 -*-
"""
Round 4b (notebook 09): corrected E2E training in the lateral-resolution-sensitive setting, a replica of the paper's
Fig. 4 (8-um carbon fibres across depth) and a noise sweep of the resolution targets.

Why (docs/实验结果分析_第四轮_横向分辨率_nb08.md, section 5): the round-4 E2E masks (A_l1-fine-zern) failed because
  (1) at K = 10 every NA-0.2 phase design reconstructs about equally well -- the only rewarded direction was a lower
      effective NA;
  (2) the training engine (bilinear resampling, 'nominal' norm, fov 1) turns phase slopes beyond ~1 wave per pupil
      sample into DARK pupil regions (an absorbing aperture = a lower NA), whereas physically that light is scattered
      into a halo;
  (3) ckpt_best / theta_best were selected by the validation L1 loss (late, steepest state), not by PSNR.
The corrected E2E ('E2E-v2', run names A_l1-fine2_<init>_s<seed>) therefore
  * trains on the physical 'pixel' engine itself (fov 2, flat pixels, no light loss): training = evaluation model;
  * unrolls K = 50 FISTA steps with truncated back-propagation through the last 10 (grad_last), so the benefit of an
    extended depth of field -- visible only for converged reconstructions -- enters the objective;
  * uses the MSE loss, so that the checkpoint criterion (validation loss at K = 100) is PSNR;
  * starts from the best classical designs (cubic5: E2E refinement; openPAM: refinement of the paper's design) at a
    small learning rate, with a flat start as a from-scratch control; trains at the evaluation noise level.
diagnose_nb08 checks the diagnosis on the real round-4 runs (validation curves, which step theta_best is, phase
slopes, training-engine transmission, train-vs-physical PSF agreement).

Fig. 4 replica ('fiber_layers'): straight 8-um fibres at 10 depths across +-300 um (slab 100, Nz 320), lateral and
axial FWHM of the reconstructed fibres per depth region, at the noise of the fine setting and lower.  The paper:
openPAM 7.5 / 7.6 / 10.3 / 10.7 um, OR-PAM 7.5 / 14.1 / 34.6 / 39.0 um in regions I-IV (region depths not given; here
|z| = 0-50 / 50-150 / 150-250 / 250-300 um).

Every evaluation is cached PER DESIGN (adding the E2E runs later only evaluates the new designs).
"""
import hashlib
import math
import os

import numpy as np
import torch

from . import evaluate, fine, metrics, optics, viz
from . import experiments as E
from . import stage345 as S
from .pipeline import ExpConfig, build_physics, roi

NOISE_SWEEP = (1.0, 0.3, 0.1)
V2_VARIANT = 'fine2'
# tag: (init spec for designs.get_design, mask grid M, design whose tuned lambda the run uses)
V2_INITS = {'cubic': ('cubic:5.0', 192, 'EDOF:cubic5'), 'openpam': ('openpam', 64, 'openpam'),
            'flat': ('gauss', 192, 'gauss')}
V2_LR = {'cubic': 0.005, 'openpam': 0.005, 'flat': 0.01}
V2_TRAIN = dict(K=50, grad_last=10, K_eval=(100,), loss='mse', steps=500, warmup=20, batch=4, n_val=8, eval_every=50,
                ckpt_every=25, log_every=10, noise_aug=(1.0, 1.0), phase_param='zernike', zernike_J=36)
K_TRAIN = 50
FIG4_GRID = dict(slab=100, Nz=320, val_kind='fiber_layers')
FIG4_REGIONS_UM = ((0.0, 50.0), (50.0, 150.0), (150.0, 250.0), (250.0, None))
FIG4_LABELS = ('I: 0-50 um', 'II: 50-150 um', 'III: 150-250 um', 'IV: 250-300 um')
PAPER_FIG4 = {'openpam': (7.5, 7.6, 10.3, 10.7), 'gauss': (7.5, 14.1, 34.6, 39.0)}
FIBER_HALF_UM = 40.0
FIG4_SOLVERS = (('l1', 10), ('l1', 100))


# ----------------------------------------------------------------------------------------------------------------
# corrected E2E
# ----------------------------------------------------------------------------------------------------------------
def v2_config(ecfg, tag, seed, lam, **kw):
    """E2E-v2 run on the physical engine (ecfg = fine.eval_cfg(base)); name A_l1-fine2_<init>_s<seed>."""
    spec, M, _ = V2_INITS[tag]
    return E.stage2_config(ecfg, 'A_l1', init=spec, seed=seed, lam=lam, variant=V2_VARIANT,
                           **{**V2_TRAIN, 'M': M, 'lr_phase': V2_LR[tag], **kw})


def v2_ref_design(tag):
    return V2_INITS[tag][2]


def v2_init_designs(tags=tuple(V2_INITS)):
    """The exact starting plates of the E2E-v2 runs ({'init:<tag>': theta}); the training lambda (K = 50) is tuned on
    them, so every run starts from its own validation-optimal solver."""
    from . import designs
    return {f'init:{t}': designs.get_design(V2_INITS[t][0], V2_INITS[t][1]) for t in tags}


def v2_prefix(tag):
    return f'A_l1-{V2_VARIANT}_{V2_INITS[tag][0].replace(":", "")}'


def v2_runs(runs_root, tags=tuple(V2_INITS)):
    """{(tag, seed): run_dir} of finished E2E-v2 runs."""
    return {(t, s): rd for t in tags for s, rd in E.seed_runs(runs_root, v2_prefix(t)).items()}


def v2_designs(runs_root):
    return {f'E2E-v2[{t}]#s{s}': fine._theta_of_run(rd) for (t, s), rd in sorted(v2_runs(runs_root).items())}


def baseline_designs(ecfg, runs_root, tuned):
    """Round-4 finalists without the failed E2E-fine masks (EDOF families re-selected from the validation lambdas)."""
    cands = {n: t for n, t in fine.candidate_designs(ecfg, runs_root).items() if not n.startswith('E2E-fine')}
    sel = fine.select_edof(tuned, list(cands))
    return fine.finalists(cands, sel), sel, cands


# ----------------------------------------------------------------------------------------------------------------
# diagnosis of the round-4 E2E runs
# ----------------------------------------------------------------------------------------------------------------
def _slope_waves_per_sample(theta, cfg, fov):
    """max and 90th percentile of |grad theta| inside the pupil, in waves per FFT pupil sample of an engine with
    this fov (Nyquist: 0.5)."""
    th = theta.detach().double().cpu()
    M = th.shape[-1]
    rho = optics.pupil_grid(M, dtype=torch.float64)[2]
    gy, gx = torch.gradient(th, spacing=2.0 / M)
    s = torch.sqrt(gy ** 2 + gx ** 2)[rho <= 1 - 3.0 / M] / (2 * math.pi)        # waves per unit pupil radius
    radius_samples = cfg.NA / cfg.wavelength * fov * cfg.N * cfg.dx
    return float(s.max() / radius_samples), float(torch.quantile(s, 0.9) / radius_samples)


@torch.no_grad()
def engine_agreement(theta, cfg, device='cpu', z_um=(-200.0, -100.0, 0.0, 100.0, 200.0), r_um=6.0):
    """PSF stacks of the round-4 training engine (bilinear, 'nominal', fov 1) and of the physical 'pixel' engine at a
    few depths: transmission of the training engine, cosine similarity, energy within r_um of the peak."""
    th = theta.to(device)
    out = {'T_train': None, 'cos': [], 'ee_train': [], 'ee_phys': []}
    for zz in z_um:
        a = optics.PSFModel(cfg.N, 1, cfg.wavelength, cfg.NA, cfg.n_medium, cfg.dx, 1.0, z_focus=-zz,
                            oversample=cfg.oversample, pupil_norm='nominal', resample='bilinear', fov=1).to(device)
        b = optics.PSFModel(cfg.N, 1, cfg.wavelength, cfg.NA, cfg.n_medium, cfg.dx, 1.0, z_focus=-zz,
                            oversample=cfg.oversample, pupil_norm='actual', resample='pixel', fov=2).to(device)
        if out['T_train'] is None:
            out['T_train'] = a.transmission(th)
        ga, gb = a(th)[0], b(th)[0]
        out['cos'].append(float(torch.nn.functional.cosine_similarity(ga.flatten(), gb.flatten(), dim=0)))
        for g, k in ((ga, 'ee_train'), (gb, 'ee_phys')):
            N = g.shape[-1]
            i = int(torch.argmax(g))
            iy, ix = i // N, i % N
            ar = torch.arange(N, device=g.device)
            dy = torch.minimum((ar - iy) % N, (iy - ar) % N)
            dx = torch.minimum((ar - ix) % N, (ix - ar) % N)
            m = (dy[:, None] ** 2 + dx[None, :] ** 2) <= (r_um / cfg.dx) ** 2
            out[k].append(float(g[m].sum() / g.sum()))
    return {'T_train': out['T_train'], 'cos_min': min(out['cos']), 'cos_mean': float(np.mean(out['cos'])),
            'ee6_train': float(np.mean(out['ee_train'])), 'ee6_phys': float(np.mean(out['ee_phys']))}


def diagnose_nb08(runs_root, device='cpu'):
    """For every round-4 E2E run: best validation step by L1 loss vs by PSNR, the step theta_best comes from, phase
    drift and slope, training-engine transmission and train-vs-physical PSF agreement.  Returns (DataFrame, curves)."""
    import pandas as pd
    rows, curves = [], {}
    for seed, rd in sorted(fine.fine_runs(runs_root).items()):
        cfg = ExpConfig.load(os.path.join(rd, 'config.json'))
        va = viz.read_jsonl(os.path.join(rd, 'val_log.jsonl'))
        tr = viz.read_jsonl(os.path.join(rd, 'train_log.jsonl'))
        k = [kk for kk in va[0] if kk.startswith('K')][0]
        k2 = [kk for kk in va[0] if kk.startswith('K')][-1]
        curves[os.path.basename(rd)] = [{'step': r['step'], 'loss': r[k]['loss'], 'psnr': r[k]['psnr'],
                                         'psnr_long': r[k2]['psnr']} for r in va]
        best_loss = min(va, key=lambda r: r[k]['loss'])
        best_psnr = max(va, key=lambda r: r[k]['psnr'])
        th = torch.from_numpy(np.load(os.path.join(rd, 'theta_best.npy'))).float()
        snaps = sorted(f for f in os.listdir(os.path.join(rd, 'phase_snapshots')) if f.endswith('.npy'))
        diffs = {int(f[6:11]): float(np.abs(np.load(os.path.join(rd, 'phase_snapshots', f)) - th.numpy()).max())
                 for f in snaps}
        step_best = min(diffs, key=diffs.get) if diffs else None
        th0 = torch.from_numpy(np.load(os.path.join(rd, 'phase_snapshots', snaps[0]))).float() if snaps else None
        smax1, s90_1 = _slope_waves_per_sample(th, cfg, 1)
        smax2, _ = _slope_waves_per_sample(th, cfg, 2)
        agree = engine_agreement(th, cfg, device)
        rows.append({'run': os.path.basename(rd), 'best_step_by_val_loss(L1)': best_loss['step'],
                     'best_step_by_val_psnr': best_psnr['step'], 'theta_best_is_step': step_best,
                     f'val_psnr_{k}_init': va[0][k]['psnr'], f'val_psnr_{k}_at_theta_best':
                         next((r[k]['psnr'] for r in va if r['step'] == step_best), float('nan')),
                     f'val_psnr_{k}_best': best_psnr[k]['psnr'],
                     'residual_rms_end_rad': tr[-1]['residual_rms'] if tr else float('nan'),
                     'phase_change_rms_rad': float(torch.sqrt(torch.mean((th - th0)[optics.pupil_grid(th.shape[-1])[2] <= 1] ** 2)))
                     if th0 is not None else float('nan'),
                     'slope_max_fov1(wave/sample)': smax1, 'slope_p90_fov1': s90_1, 'slope_max_fov2': smax2, **agree})
    return pd.DataFrame(rows), curves


def plot_val_curves(curves, path, title, marks=None):
    """Validation loss and PSNR vs step for a set of runs (marks: {run: step} of theta_best)."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
    for run, c in curves.items():
        st = [r['step'] for r in c]
        for ax, key in zip(axs, ('loss', 'psnr', 'psnr_long')):
            l, = ax.plot(st, [r[key] for r in c], 'o-', ms=2, label=run)
            if marks and run in marks and marks[run] is not None:
                y = [r[key] for r in c if r['step'] == marks[run]]
                if y:
                    ax.plot([marks[run]], y, 's', ms=7, mfc='none', color=l.get_color())
    for ax, t in zip(axs, ('validation loss (checkpoint criterion)', 'validation PSNR (training K)',
                           'validation PSNR (longest K_eval)')):
        ax.set_title(t, fontsize=9)
        ax.set_xlabel('step')
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=6)
    fig.suptitle(title + ('  (square = theta_best)' if marks else ''), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return fig


def v2_curves(runs_root):
    out = {}
    for (t, s), rd in sorted(v2_runs(runs_root).items()):
        va = viz.read_jsonl(os.path.join(rd, 'val_log.jsonl'))
        k = [kk for kk in va[0] if kk.startswith('K')][0]
        out[os.path.basename(rd)] = [{'step': r['step'], 'loss': r[k]['loss'], 'psnr': r[k]['psnr'],
                                      'psnr_long': r[k]['psnr']} for r in va]
    return out


def v2_status(runs_root):
    """Per E2E-v2 run: validation PSNR (K = 100) at the start and at the best checkpoint, best step, phase change
    and slope of the learned plate."""
    import pandas as pd
    rows = []
    for (t, s), rd in sorted(v2_runs(runs_root).items()):
        cfg = ExpConfig.load(os.path.join(rd, 'config.json'))
        va = viz.read_jsonl(os.path.join(rd, 'val_log.jsonl'))
        k = [kk for kk in va[0] if kk.startswith('K')][0]
        best = min(va, key=lambda r: r[k]['loss'])
        th = fine._theta_of_run(rd).float()
        th0 = torch.from_numpy(np.load(os.path.join(rd, 'phase_snapshots', 'theta_00000.npy'))).float()
        ap = optics.pupil_grid(th.shape[-1])[2] <= 1
        rows.append({'run': os.path.basename(rd), 'init': t, 'seed': s, 'lam': cfg.lam, 'steps': cfg.steps,
                     f'val_psnr_{k}_init': va[0][k]['psnr'], f'val_psnr_{k}_best': best[k]['psnr'],
                     'gain_dB': best[k]['psnr'] - va[0][k]['psnr'], 'best_step': best['step'],
                     'phase_change_rms_rad': float(torch.sqrt(torch.mean((th - th0)[ap] ** 2))),
                     'slope_max_fov2(wave/sample)': _slope_waves_per_sample(th, cfg, 2)[0]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------
# Fig. 4 replica and per-design cached evaluation
# ----------------------------------------------------------------------------------------------------------------
def fig4_config(ecfg):
    """+-300 um fibre volume on the fine grid; same absolute noise as the fine setting (same instrument)."""
    return ecfg.replace(**FIG4_GRID)


def region_of(z_um):
    az = abs(float(z_um))
    for i, (lo, hi) in enumerate(FIG4_REGIONS_UM):
        if az >= lo and (hi is None or az < hi):
            return FIG4_LABELS[i]
    return FIG4_LABELS[-1]


@torch.no_grad()
def fig4_suite(cfg, device, thetas, spec_fn, ts, solvers=FIG4_SOLVERS, noise_factors=NOISE_SWEEP, psfm=None, op=None,
               L=None):
    """Fibre FWHM (lateral, axial) per fibre for every design / solver / noise factor (lambda scaled with the noise,
    as for the resolution targets)."""
    rows = []
    for d, th in thetas.items():
        op.set_psf(psfm(th.to(device)))
        for reg, K in solvers:
            sp = spec_fn(d, reg, K)
            if sp is None:
                continue
            for nf in noise_factors:
                sol = evaluate.make_solver(cfg, L, device, reg, sp['lam'] * nf, K)
                for i in range(ts.x.shape[0]):
                    xh = evaluate.recon(op, sol, ts.x[i:i + 1], ts.noise[i:i + 1], cfg.sigma_abs * nf, K)[0]
                    for j, r in enumerate(metrics.fiber_fwhm(xh, ts.meta[i]['fibers'], cfg.dx, cfg.dz,
                                                             half_len_um=FIBER_HALF_UM)):
                        rows.append({'design': d, 'solver': f'{reg}_tuned', 'K': K, 'noise_factor': nf, 'volume': i,
                                     'fiber': j, **r})
    return rows


class _Lazy:
    """Physics objects and test sets built only when some design actually has to be evaluated."""

    def __init__(self, fn):
        self.fn, self.v = fn, None

    def __call__(self):
        if self.v is None:
            self.v = self.fn()
        return self.v


def per_design(out_dir, name, cfg, thetas, extra, fn, force=False):
    """Rows of fn(design, theta) for every design, cached per design under out_dir/name/ (key = mask content + grid
    + engine + extra(design)); a later call with more designs only evaluates the new ones."""
    import pandas as pd
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    out = []
    for n, th in thetas.items():
        safe = hashlib.sha1(n.encode()).hexdigest()[:12]
        key = S._key(E._signature(cfg, th) if th is not None else 'none', extra(n))
        p, pk = os.path.join(d, f'{safe}.csv'), os.path.join(d, f'{safe}.key')
        if not force and os.path.exists(p) and os.path.exists(pk) and open(pk).read().strip() == key:
            df = pd.read_csv(p)
        else:
            rows = fn(n, th)
            df = pd.DataFrame(rows if rows else [{'design': n}])
            df.to_csv(p, index=False)
            with open(pk, 'w') as f:
                f.write(key)
            print(f'[nb09] {name}: {n} evaluated ({len(rows)} rows)')
        out.append(df)
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    other = [c for c in df.columns if c != 'design']
    return df.dropna(how='all', subset=other).reset_index(drop=True) if other else df.iloc[0:0]


def evaluate_nb09(ecfg, device, thetas, out_dir, tuned, tuned_fig4, n_test=12, kinds=fine.TEST_KINDS,
                  solvers=fine.SOLVERS, noise_sweep=NOISE_SWEEP, n_beads=6, n_pairs=6, n_fig4=6, force=False):
    """Image quality (nominal noise), beads / pairs at every noise factor, Fig. 4 fibre replica -- per-design cache."""
    fcfg = fig4_config(ecfg)
    spec, spec4 = fine._spec_fn(tuned), fine._spec_fn(tuned_fig4)
    lam = lambda sp, n, solv: {f'{r}K{K}': (sp(n, r, K) or {}).get('lam') for r, K in solv}
    phys = _Lazy(lambda: build_physics(ecfg, device))
    phys4 = _Lazy(lambda: build_physics(fcfg, device))
    ts_img = _Lazy(lambda: {k: evaluate.TestSet(ecfg, device, k, n_test) for k in kinds})
    ts_b = _Lazy(lambda: evaluate.TestSet(ecfg, device, 'fine_bead_grid', n_beads))
    ts_p = _Lazy(lambda: evaluate.TestSet(ecfg, device, 'fine_lateral_pairs', n_pairs))
    ts_f = _Lazy(lambda: evaluate.TestSet(fcfg, device, 'fiber_layers', n_fig4))
    R = {}

    def img(n, th):
        p, o, L = phys()
        return fine.image_suite(ecfg, device, {n: th}, spec, ts_img(), solvers, p, o, L, verbose=False)
    R['image'] = per_design(out_dir, 'image', ecfg, thetas, lambda n: (lam(spec, n, solvers), n_test, list(kinds)), img,
                            force)

    def beads(n, th):
        p, o, L = phys()
        rows = fine.resolution_suite_fine(ecfg, device, {n: th}, spec, ts_b(), None, solvers, p, o, L, noise_sweep)[0]
        return [r for r in rows if r['design'] != 'ground_truth']
    key_r = lambda n: (lam(spec, n, solvers), list(noise_sweep), fine.BEAD_WIN)
    R['beads'] = per_design(out_dir, 'beads', ecfg, thetas, lambda n: (key_r(n), n_beads), beads, force)

    def pairs(n, th):
        p, o, L = phys()
        return fine.resolution_suite_fine(ecfg, device, {n: th}, spec, None, ts_p(), solvers, p, o, L, noise_sweep)[1]
    R['pairs'] = per_design(out_dir, 'pairs', ecfg, thetas, lambda n: (key_r(n), n_pairs), pairs, force)

    def fib(n, th):
        p, o, L = phys4()
        return fig4_suite(fcfg, device, {n: th}, spec4, ts_f(), FIG4_SOLVERS, noise_sweep, p, o, L)
    R['fig4'] = per_design(out_dir, 'fig4', fcfg, thetas, lambda n: (lam(spec4, n, FIG4_SOLVERS), list(noise_sweep),
                                                                       n_fig4, FIBER_HALF_UM), fib, force)
    # ground truth (object size), once
    import pandas as pd
    gt_b = per_design(out_dir, 'beads_gt', ecfg, {'ground_truth': None}, lambda n: (n_beads, fine.BEAD_WIN),
                      lambda n, th: [{'design': 'ground_truth', 'solver': '-', 'K': 0, 'noise_factor': 0.0,
                                      'volume': i, 'bead': j, 'z_um': (r['iz'] - ecfg.Nz // 2) * ecfg.dz, **r}
                                     for i in range(n_beads) for j, r in enumerate(metrics.bead_fwhm(
                                         ts_b().x[i], ts_b().meta[i]['beads'], ecfg.dx, ecfg.dz, win_xy=fine.BEAD_WIN))])
    gt_f = per_design(out_dir, 'fig4_gt', fcfg, {'ground_truth': None}, lambda n: (n_fig4, FIBER_HALF_UM),
                      lambda n, th: [{'design': 'ground_truth', 'solver': '-', 'K': 0, 'noise_factor': 0.0,
                                      'volume': i, 'fiber': j, **r}
                                     for i in range(n_fig4) for j, r in enumerate(metrics.fiber_fwhm(
                                         ts_f().x[i], ts_f().meta[i]['fibers'], fcfg.dx, fcfg.dz,
                                         half_len_um=FIBER_HALF_UM))])
    R['beads'] = pd.concat([R['beads'], gt_b], ignore_index=True)
    R['fig4'] = pd.concat([R['fig4'], gt_f], ignore_index=True)
    return R


def fig4_table(rows, col='fwhm_lat', solver='l1_tuned', K=100, nf=1.0):
    """Median fibre FWHM per design and depth region (unmeasurable -> 2 x half window) and measurable fraction."""
    import pandas as pd
    d = rows[fine._sel(rows, solver, K, nf) | (rows.design == 'ground_truth')].copy()
    if d.empty or not fine._sel(d, solver, K, nf).any():
        return pd.DataFrame(), pd.DataFrame()
    d['region'] = d.z_um.map(region_of)
    cap = 2 * FIBER_HALF_UM
    t = d.groupby(['design', 'region'])[col].agg(lambda v: fine._median_capped(v, cap)).unstack('region')
    f = d.groupby(['design', 'region'])[col].agg(lambda v: float(np.isfinite(v).mean())).unstack('region')
    cols = [c for c in FIG4_LABELS if c in t.columns]
    return t[cols], f[cols]


def plot_fig4(rows, names, path, nfs=NOISE_SWEEP, solver='l1_tuned', K=100):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, len(nfs), figsize=(5.2 * len(nfs) + 2, 7), squeeze=False)
    x = np.arange(len(FIG4_LABELS))
    cap = 2 * FIBER_HALF_UM
    for j, nf in enumerate(nfs):
        for i, col in enumerate(('fwhm_lat', 'fwhm_ax')):
            ax = axs[i, j]
            t, _ = fig4_table(rows, col, solver, K, nf)
            for n in fine.design_order([n for n in names if n in t.index]) + ['ground_truth']:
                if n not in t.index:
                    continue
                st = dict(color='k', ls=':', lw=1, label='ground truth') if n == 'ground_truth' else fine._style(n)
                ax.plot(x, [t.loc[n].get(c, np.nan) for c in FIG4_LABELS], marker='o', ms=3, **st)
            if col == 'fwhm_lat':
                for n, vals in PAPER_FIG4.items():
                    ax.plot(x, vals, marker='*', ms=9, ls='none', color=fine._style(n)['color'],
                            label=f'paper Fig. 4: {n}')
            ax.axhline(cap, color='0.7', lw=0.6)
            ax.set_xticks(x)
            ax.set_xticklabels(FIG4_LABELS, fontsize=7)
            ax.set_yscale('log')
            ax.set_title(f'{"lateral" if col == "fwhm_lat" else "axial"} FWHM of 8-um fibres, noise x{nf:g}', fontsize=9)
            ax.grid(alpha=0.3)
    axs[0, -1].legend(fontsize=6, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.suptitle(f'Fig. 4 replica: reconstructed fibre width vs depth region ({solver} K={K}; {cap:g} um = unresolved)',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return fig


@torch.no_grad()
def plot_fig4_examples(ecfg, device, thetas, tuned_fig4, path, names=None, solver=('l1', 100), nf=1.0, volume=0):
    """x-z max projections of one fibre volume (paper Fig. 4a-b style)."""
    import matplotlib.pyplot as plt
    fcfg = fig4_config(ecfg)
    psfm, op, L = build_physics(fcfg, device)
    ts = evaluate.TestSet(fcfg, device, 'fiber_layers', volume + 1)
    x, nz = ts.x[volume:volume + 1], ts.noise[volume:volume + 1]
    spec = fine._spec_fn(tuned_fig4)
    recs = {'ground truth': x[0]}
    for n in fine.design_order(names or list(thetas)):
        sp = spec(n, *solver)
        if sp is None:
            continue
        op.set_psf(psfm(thetas[n].to(device)))
        sol = evaluate.make_solver(fcfg, L, device, solver[0], sp['lam'] * nf, solver[1])
        recs[n] = torch.clamp(evaluate.recon(op, sol, x, nz, fcfg.sigma_abs * nf, solver[1])[0], min=0)
    z0, z1 = roi(fcfg)
    zf = fcfg.Nz // 2
    fig, axs = plt.subplots(1, len(recs), figsize=(1.6 * len(recs) + 1, 6), squeeze=False)
    for ax, (n, v) in zip(axs[0], recs.items()):
        v = v.cpu()[z0:z1].amax(dim=1)
        ax.imshow(v / max(float(v.max()), 1e-12), aspect='auto', cmap='hot', vmin=0, vmax=1,
                  extent=[0, fcfg.N * fcfg.dx, (z1 - zf) * fcfg.dz, (z0 - zf) * fcfg.dz])
        ax.set_title(n + (' (ref.)' if fine.is_reference(n) else ''), fontsize=6)
        ax.tick_params(labelsize=5)
    axs[0, 0].set_ylabel('z (um), x-z max projection', fontsize=7)
    fig.suptitle(f'fibre volume {volume}: {solver[0]} K={solver[1]}, noise x{nf:g} (each panel normalised)', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return fig


# ----------------------------------------------------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------------------------------------------------
def _sig(r):
    return '显著 >0' if r.ci_lo > 0 else ('显著 <0' if r.ci_hi < 0 else '不显著')


def _seed_vs(pv, ref, family_prefix='E2E-v2', metrics_=('psnr', 'psnr_band2')):
    import pandas as pd
    if ref not in set(pv.design):
        return pd.DataFrame()
    by = ('solver', 'K', 'test', 'noise_factor')
    out = [E.seed_summary(pv[pv[m].notna()], m, reference=ref, by=by) for m in metrics_ if m in pv]
    out = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return out[out.family.str.startswith(family_prefix)] if not out.empty else out


def write_summary_nb09(out_dir, ecfg, thetas, sel, R, diag, v2st, runs_root, psf_df=None):
    import pandas as pd
    L = ['# Notebook 09 · 修正后的 E2E、论文图 4 复现、分辨率靶噪声扫描（自动生成）', '',
         f'细网格：N = {ecfg.N}，dx = {ecfg.dx:g} um，dz = {ecfg.dz:g} um；图像质量与珠子 / 点对：物体在 ±{ecfg.slab * ecfg.dz:.0f} um；'
         f'图 4 复现：8 um 纤维在 ±{FIG4_GRID["slab"] * ecfg.dz:.0f} um（Nz {FIG4_GRID["Nz"]}）。噪声 σ = {ecfg.sigma_abs:.3e}，'
         f'噪声扫描 ×{" / ×".join(f"{v:g}" for v in NOISE_SWEEP)}（λ 随噪声同比缩放）。评估一律用物理 `pixel` 引擎。'
         '**低 NA 光束只作参照。**', '']
    if diag is not None and not diag.empty:
        L += ['## 0. 第四轮 E2E-fine 失败的核实（真实运行）', '', diag.round(4).to_markdown(index=False), '']
    if v2st is not None and not v2st.empty:
        L += ['## 1. 修正后的 E2E（E2E-v2）训练', '',
              '物理引擎上训练，K = 50（最后 10 步反传），MSE 损失，按验证集 K = 100 的 MSE（= PSNR）选检查点；从 cubic5 / openPAM 热启动，'
              '平面起点作对照。', '', v2st.round(4).to_markdown(index=False), '']
    pv = R['image']
    pv = pv[pv.design.isin(list(thetas))]
    L += ['## 2. 图像质量（PSNR dB，名义噪声）', '']
    for (so, K), g in pv.groupby(['solver', 'K']):
        t = g.pivot_table(index='design', columns='test', values='psnr').reindex(fine.design_order(g.design.unique()))
        tb = g[g.test == 'capillaries'].groupby('design')[[f'psnr_band{b}' for b in range(3)]].mean()
        tb.columns = [f'capillaries |z| {b}' for b in fine.BAND_LABELS]
        L += [f'### {so} K={K}', '', pd.concat([t, tb], axis=1).reindex(fine.design_order(t.index)).round(2).to_markdown(), '']
    comps = []
    for ref in (sel.get('cubic'), 'openpam', 'gauss', 'E2E-coarse[A-zern]'):
        c = _seed_vs(pv, ref)
        if not c.empty:
            comps.append(c)
    if comps:
        c = pd.concat(comps, ignore_index=True)
        c.to_csv(os.path.join(out_dir, 'seed_comparisons_nb09.csv'), index=False)
        cols = ['solver', 'K', 'test', 'metric', 'family', 'vs', 'n_seeds', 'mean_diff', 'ci_lo', 'ci_hi', 'per_seed']
        L += ['### E2E-v2 的种子级配对比较（两级 bootstrap，95% CI）', '', c[cols].round(3).to_markdown(index=False), '']
    c1, _ = fine.image_comparisons(pv)
    if not c1.empty:
        d = c1[(c1.metric == 'psnr') & (c1.K == 100)]
        L += ['### 各设计相对 openPAM（PSNR，ℓ1 K = 100，按体积配对）', '',
              d[['test', 'design', 'mean_diff', 'ci_lo', 'ci_hi', 'n']].round(3).to_markdown(index=False), '']
    beads, pairs = R['beads'], R['pairs']
    L += ['## 3. 分辨率靶的噪声扫描（ℓ1 K = 100）', '',
          f'珠子 FWHM_x 中位数（um；≥{2 * fine.BEAD_WIN} = 窗口内测不到半高）与两点分辨极限（um；— = 8 um 也分不开）。论文图 3c：'
          'openPAM 在焦面和离焦 45 um 处约 2.6 um，OR-PAM 2.6 → 4.5 um。', '']
    for nf in NOISE_SWEEP:
        tb, _ = fine.bead_table(beads, 'fwhm_x', 'l1_tuned', 100, nf)
        _, lim = fine.pair_table(pairs, 'l1_tuned', 100, nf)
        if tb.empty:
            continue
        tb = tb.reindex([n for n in fine.design_order(list(tb.index)) if n != 'ground_truth'] + ['ground_truth'])
        t = tb.map(lambda v: fine._fmt_width(v) if np.isfinite(v) else '—')
        t.columns = [f'FWHM {c}' for c in t.columns]
        if not lim.empty:
            l2 = lim.map(lambda v: f'{v:g}' if np.isfinite(v) else '—')
            l2.columns = [f'两点 {c}' for c in l2.columns]
            t = t.join(l2, how='left')
        L += [f'### 噪声 ×{nf:g}', '', t.fillna('—').to_markdown(), '']
    f4 = R['fig4']
    L += ['## 4. 论文图 4 复现：8 um 纤维的重建宽度随深度（ℓ1 K = 100）', '',
          f'区域按 |z| 划分：{"，".join(FIG4_LABELS)}（论文没有给出各区域的深度，这里是本研究的划分）。'
          f'≥{2 * FIBER_HALF_UM:g} = 窗口内测不到半高。论文（横向剖面）：openPAM {" / ".join(map(str, PAPER_FIG4["openpam"]))} um，'
          f'OR-PAM {" / ".join(map(str, PAPER_FIG4["gauss"]))} um。', '']
    for nf in NOISE_SWEEP:
        for col, lab in (('fwhm_lat', '横向'), ('fwhm_ax', '轴向')):
            t, fr = fig4_table(f4, col, 'l1_tuned', 100, nf)
            if t.empty:
                continue
            t = t.reindex([n for n in fine.design_order(list(t.index)) if n != 'ground_truth'] + ['ground_truth'])
            L += [f'### {lab} FWHM，噪声 ×{nf:g}', '',
                  t.map(lambda v: (f'≥{2 * FIBER_HALF_UM:g}' if v >= 2 * FIBER_HALF_UM else f'{v:.1f}')
                        if np.isfinite(v) else '—').to_markdown(), '']
    L += ['## 5. 自动判读', ''] + verdicts_nb09(thetas, sel, R, diag, v2st)
    path = os.path.join(out_dir, 'summary_nb09.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    return path


def verdicts_nb09(thetas, sel, R, diag, v2st):
    import pandas as pd
    out = []
    if diag is not None and not diag.empty:
        for d in diag.to_dict('records'):
            out.append(f'- 诊断 `{d["run"]}`：theta_best 来自第 {d["theta_best_is_step"]} 步（按验证 L1 最优的是第 '
                       f'{d["best_step_by_val_loss(L1)"]} 步，按 PSNR 最优的是第 {d["best_step_by_val_psnr"]} 步）；'
                       f'相位最大斜率 {d["slope_max_fov1(wave/sample)"]:.2f} 波/采样点（训练引擎 fov 1，Nyquist 0.5）；'
                       f'训练引擎透过率 {d["T_train"]:.2f}；两引擎 PSF 余弦相似度最低 {d["cos_min"]:.3f}，'
                       f'6 um 内能量 训练 {d["ee6_train"]:.3f} / 物理 {d["ee6_phys"]:.3f}')
    pv = R['image']
    for ref, what in ((sel.get('cubic'), '最好的预设计相位（三次相位）'), ('openpam', 'openPAM'), ('gauss', 'OR-PAM')):
        c = _seed_vs(pv, ref, metrics_=('psnr',))
        if c.empty:
            continue
        for r in c[(c.solver == 'l1_tuned')].itertuples():
            out.append(f'- {r.family} vs {what} `{ref}`（{r.test}，ℓ1 K={r.K}）：{r.mean_diff:+.2f} dB '
                       f'[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]（{r.n_seeds} 个种子，{_sig(r)}）')
    f4 = R['fig4']
    for nf in NOISE_SWEEP:
        t, _ = fig4_table(f4, 'fwhm_lat', 'l1_tuned', 100, nf)
        if t.empty:
            continue
        for n in [m for m in ('openpam', 'gauss', sel.get('cubic')) if m in t.index]:
            vals = ' / '.join((f'≥{2 * FIBER_HALF_UM:g}' if v >= 2 * FIBER_HALF_UM else f'{v:.1f}') if np.isfinite(v) else '—'
                              for v in t.loc[n])
            paper = PAPER_FIG4.get(n)
            out.append(f'- 图 4 复现（噪声 ×{nf:g}）`{n}` 纤维横向 FWHM：{vals} um' +
                       (f'（论文 {" / ".join(map(str, paper))} um）' if paper else ''))
    return out or ['（没有可判读的结果）']
