# -*- coding: utf-8 -*-
"""
Round-2 physics checks (notebook 05), motivated by the round-1 analysis (docs/实验结果分析_Colab第一轮.md).

  P0-a  'free apodisation' (risk R1).  The learned masks carry pixel checkerboards; with complex bilinear resampling
        of the 64 x 64 mask and normalisation by the ACTUAL pupil energy, pupil regions dimmed by the resampling cost
        no light.  Every design is re-evaluated with three PSF engines (each with its own validation-tuned lambda):
          'train'  round-1 engine (bilinear, 'actual' normalisation)
          'lossy'  same resampling, dips counted as LOST light (worst case: the diffracted light leaves the system)
          'pixel'  flat 64 x 64 phase pixels on a 2x finer pupil sampling (fov = 2): lossless, the diffraction orders
                   of the pixel structure land where a real pixelated plate would put them (physically faithful)
  P0-b  classical extended-depth-of-field baselines (risk R2): under-filled / Gaussian beams (lower effective NA,
        lossless beam shaping), cubic (Airy-type) and axicon (Bessel-type) phases.
  P0-c  E2E retraining under physical constraints (RETRAIN_VARIANTS) -> masks that cannot exploit the loophole.

The measurement noise is the same ABSOLUTE sigma for every engine and design (calibrated once on the clear pupil),
so light lost by a design lowers its SNR, exactly as in an experiment.
"""
import os

import numpy as np
import torch

from . import designs, evaluate, viz
from . import experiments as E
from .pipeline import build_physics

ENGINES = {
    'train': dict(pupil_norm='actual', pupil_resample='bilinear', pupil_fov=1),
    'lossy': dict(pupil_norm='nominal', pupil_resample='bilinear', pupil_fov=1),
    'pixel': dict(pupil_norm='actual', pupil_resample='pixel', pupil_fov=2),
}

# P0-c: every variant starts from a FLAT phase (round 1 showed the init does not matter: gauss-init = openpam-init),
# so that no hand-designed vortex (with its own resampling dips) is baked into the base of the mask.
# 'zern' is a CONTINUOUS freeform plate: Zernike modes 4..36 evaluated on a fine 192 x 192 grid (~2 mask samples per
# FFT sample, so the bilinear resampling creates no dips; 'nominal' only makes sure of it).
RETRAIN_VARIANTS = {
    'zern': dict(phase_param='zernike', M=192, pupil_norm='nominal'),
    'pixphys': dict(phase_param='pixel', pupil_resample='pixel', pupil_fov=2),  # trained on the physical pixel engine
    'pixnom': dict(phase_param='pixel', pupil_norm='nominal'),                  # round-1 engine, but dips cost light
    'smooth2': dict(phase_param='pixel', smooth_sigma=2.0, pupil_norm='nominal'),
}


def engine_cfg(base, engine):
    return base.replace(**ENGINES[engine])


# ----------------------------------------------------------------------------------------------------------------
# designs
# ----------------------------------------------------------------------------------------------------------------
EDOF_M = 512      # analytic EDOF pupils = continuous plates / beams: sampled finely (resampling loss <= 1.1 %)


def edof_specs(cfg):
    """(label, get_design name) of the classical EDOF baselines for the depth range of `cfg`."""
    Z = cfg.slab * cfg.dz
    specs = [(f'EDOF:NA{na:.3f}'.rstrip('0'), f'na:{na}') for na in (0.05, 0.075, 0.1, 0.125, 0.15)]
    specs += [(f'EDOF:gbeam{w}', f'gbeam:{w}') for w in (0.35, 0.5, 0.7)]
    specs += [(f'EDOF:cubic{a:g}', f'cubic:{a}') for a in (1.0, 2.0, 3.5, 5.0, 7.0)]
    specs += [(f'EDOF:axicon{z:.0f}/{r}', f'axicon:{-z}:{z}:{r}') for z, r in ((Z, 0.25), (Z, 0.35), (2 * Z / 3, 0.3))]
    return specs


def edof_designs(cfg, verbose=True, M=EDOF_M):
    out = {}
    fft_radius = cfg.NA / cfg.wavelength * cfg.N * cfg.dx      # pupil radius in FFT samples (fov = 1)
    for label, name in edof_specs(cfg):
        try:
            out[label] = designs.get_design(name, M, NA=cfg.NA, wavelength_um=cfg.wavelength, fft_radius=fft_radius)
        except ValueError as e:          # e.g. an axicon whose slope aliases on the mask grid for this depth range
            if verbose:
                print(f'[edof] {label} skipped: {e}')
    return out


def round1_designs(runs_root, designs_dir, cfg, inits=('openpam', 'gauss')):
    """Baselines + round-1 learned masks (Track A, every finished seed; the init ablation only for `inits`)."""
    th = E.design_library(cfg, designs_dir)
    for init in inits:
        itag = init.replace(':', '')
        label = 'A_l1' if init == 'openpam' else f'A_l1,init={itag}'
        for seed, rd in E.seed_runs(runs_root, f'A_l1_{itag}').items():
            th[f'E2E-phase[{label}]#s{seed}'] = E.learned_design(rd)[0]
    return th


def retrain_config(base, variant, seed, lam):
    """Track-A retraining under a physical constraint; run name A_l1-<variant>_gauss_s<seed>."""
    return E.stage2_config(base, 'A_l1', init='gauss', seed=seed, lam=lam, variant=variant,
                           **RETRAIN_VARIANTS[variant])


def retrained_designs(runs_root, variants=tuple(RETRAIN_VARIANTS)):
    out = {}
    for v in variants:
        for seed, rd in E.seed_runs(runs_root, f'A_l1-{v}_gauss').items():
            out[f'E2E-{v}[A_l1]#s{seed}'] = E.learned_design(rd)[0]
    return out


# ----------------------------------------------------------------------------------------------------------------
# P0-a: optical diagnostics of every design under every engine
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def psf_stats(g, cfg, radii_um=(4.0, 10.0), far_um=20.0):
    """Slab-averaged descriptors of a PSF stack g (Nz, N, N) in FFT-origin layout: light reaching the sample
    (slice sum = transmission T), peak intensity, energy encircled within r of each slice's peak, energy farther
    than far_um (halo / ghost spots)."""
    zf = cfg.Nz // 2
    sl = g[zf - cfg.slab:zf + cfg.slab + 1]
    D, N, _ = sl.shape
    tot = sl.sum(dim=(-2, -1))
    flat = sl.reshape(D, -1).argmax(dim=1)
    iy, ix = flat // N, flat % N
    ar = torch.arange(N, device=g.device)
    dy = (ar[None, :] - iy[:, None]) % N
    dy = torch.minimum(dy, N - dy)
    dx = (ar[None, :] - ix[:, None]) % N
    dx = torch.minimum(dx, N - dx)
    r2 = (dy[:, :, None] ** 2 + dx[:, None, :] ** 2).float() * cfg.dx ** 2
    out = {'T_slab_mean': float(tot.mean()), 'peak_mean': float(sl.amax(dim=(-2, -1)).mean())}
    for r in radii_um:
        out[f'ee{r:g}um'] = float(((sl * (r2 <= r * r)).sum(dim=(-2, -1)) / tot).mean())
    out[f'far{far_um:g}um'] = float(((sl * (r2 > far_um ** 2)).sum(dim=(-2, -1)) / tot).mean())
    return out


@torch.no_grad()
def optics_table(base, device, thetas, engines=tuple(ENGINES)):
    """One row per (design, engine): resampling transmission T (bilinear engine) + psf_stats."""
    import pandas as pd
    rows = []
    for eng in engines:
        cfg = engine_cfg(base, eng)
        psfm, _, _ = build_physics(cfg, device)
        for n, th in thetas.items():
            th = th.to(device)
            g = psfm(th)
            rows.append({'design': n, 'engine': eng, 'T_resample': psfm.transmission(th), **psf_stats(g, cfg)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------
# P0-a/b/c: reconstruction quality under every engine, each design with its own tuned lambda
# ----------------------------------------------------------------------------------------------------------------
def evaluate_engines(base, device, thetas, out_dir, engines=tuple(ENGINES), solvers=(('l1', 10), ('l1', 100),
                     ('ffdnet', 10)), n_test=16, kinds=('mixed', 'vessels', 'beads', 'dense_vessels')):
    """Returns (rows, per_volume_rows); both carry an 'engine' column.  Tuned lambdas are cached per engine in
    out_dir/tuned_lambda_<engine>.json (re-running the cell only evaluates what is missing from the cache)."""
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    rows, pv = [], []
    for eng in engines:
        cfg = engine_cfg(base, eng)
        tpath = os.path.join(out_dir, f'tuned_lambda_{eng}.json')
        for reg in sorted({r for r, _ in solvers}):
            tuned = E.tune_all(cfg, device, thetas, [reg], sorted({K for r, K in solvers if r == reg}), tpath)
        psfm, op, L = build_physics(cfg, device)
        ts = evaluate.make_testsets(cfg, device, n=n_test, kinds=kinds)       # same objects / noise for all engines
        for reg, K in solvers:
            spec = lambda d, reg=reg, K=K: {f'{reg}_tuned': E.tuned_spec(tuned, d, reg, K)}
            pv_e = []
            r = evaluate.evaluate_designs(cfg, device, thetas, spec, ts, K_list=(K,), psfm=psfm, op=op, L=L,
                                          per_volume_rows=pv_e, verbose=False)
            rows += [{'engine': eng, **x} for x in r]
            pv += [{'engine': eng, **x} for x in pv_e]
        print(f'[evaluate_engines] engine {eng}: done ({len(thetas)} designs)')
        del ts
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'metrics.csv'), index=False)
    pd.DataFrame(pv).to_csv(os.path.join(out_dir, 'metrics_per_volume.csv'), index=False)
    return rows, pv


def best_edof_by_val(out_dir, engine, reg, K, edof_labels):
    """The EDOF baseline with the lowest VALIDATION NMSE at its tuned lambda (selection never sees the test set)."""
    tuned = E.load_json(os.path.join(out_dir, f'tuned_lambda_{engine}.json'), {})
    best, best_v = None, float('inf')
    for lab in edof_labels:
        t = tuned.get(f'{lab}|{reg}|K{K}')
        if t is None:
            continue
        v = min(r['nmse'] for r in t['grid'])
        if v < best_v:
            best, best_v = lab, v
    return best


def comparisons(pv_df, out_dir, edof_labels):
    """(1) every design vs openPAM, per engine; (2) seed-level statistics of the learned families vs openPAM;
    (3) seed-level statistics of the learned families vs the validation-selected best EDOF baseline."""
    import pandas as pd
    by = ('engine', 'solver', 'K', 'test', 'noise_factor')
    c1 = pd.concat([E.comparison_table(pv_df, m, by=by) for m in ('psnr', 'ssim')], ignore_index=True)
    c2 = E.seed_summary(pv_df, 'psnr', by=by)
    c3 = []
    for (eng, solver, K), g in pv_df.groupby(['engine', 'solver', 'K']):
        ref = best_edof_by_val(out_dir, eng, solver.split('_')[0], int(K), edof_labels)
        if ref is None:
            continue
        s = E.seed_summary(g, 'psnr', reference=ref, by=by)
        s['best_edof'] = ref
        c3.append(s)
    c3 = pd.concat(c3, ignore_index=True) if c3 else pd.DataFrame()
    c1.to_csv(os.path.join(out_dir, 'paired_vs_openpam.csv'), index=False)
    c2.to_csv(os.path.join(out_dir, 'seed_summary_vs_openpam.csv'), index=False)
    c3.to_csv(os.path.join(out_dir, 'seed_summary_vs_best_edof.csv'), index=False)
    return c1, c2, c3


# ----------------------------------------------------------------------------------------------------------------
# figures + summary
# ----------------------------------------------------------------------------------------------------------------
def plot_engine_bars(df, out_path, solver='l1_tuned', K=100, test='mixed', order=None):
    import matplotlib.pyplot as plt
    d = df[(df.solver == solver) & (df.K == K) & (df.test == test)]
    t = d.pivot_table(index='design', columns='engine', values='psnr')
    if order:
        t = t.reindex([o for o in order if o in t.index])
    fig, ax = plt.subplots(figsize=(max(6, 0.42 * len(t)), 3.8))
    w = 0.8 / max(1, t.shape[1])
    for j, eng in enumerate(t.columns):
        ax.bar(np.arange(len(t)) + j * w, t[eng].values, w, label=eng)
    ax.set_xticks(np.arange(len(t)) + 0.4 - w / 2)
    ax.set_xticklabels(t.index, rotation=75, fontsize=7)
    lo = np.nanmin(t.values)
    ax.set_ylim(lo - 1.0, np.nanmax(t.values) + 0.5)
    ax.set_ylabel(f'PSNR (dB)  {solver} K={K} {test}')
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    return fig


def design_order(names):
    """Baselines, EDOF families, round-1 E2E, retrained E2E (for tables / figures)."""
    key = lambda n: (0 if n in ('gauss', 'openpam', 'dh_gl', 'crlb_openpam') else
                     1 if n.startswith('EDOF:') else 2 if n.startswith('E2E-phase') else 3, n)
    return sorted(names, key=key)


def write_p0_summary(out_dir, df, opt_df, c1, c2, c3, title='Notebook 05 · 物理核查（P0）结果汇总（自动生成）',
                     filename='summary_P0.md'):
    import pandas as pd
    L = [f'# {title}', '']
    order = design_order(df.design.unique())
    L += ['## 1. 光瞳透过率与 PSF 能量分布（板内平均）', '',
          '`T_resample`：重采样后剩下的光瞳能量比例（棋盘格漏洞的直接度量，光滑相位≈1）；`T_slab_mean`：到达样品的光'
          '（`lossy` 引擎下 = T，其余引擎 = 1）；`ee4um`/`ee10um`：峰值周围 4/10 µm 内的能量比例；`far20um`：20 µm 以外'
          '（光晕 / 鬼像）的能量比例。', '']
    o = opt_df.copy()
    o['design'] = pd.Categorical(o.design, [x for x in order if x in set(o.design)], ordered=True)
    L += [o.sort_values(['design', 'engine']).round(3).to_markdown(index=False), '']
    for solver, K in [('l1_tuned', 100), ('l1_tuned', 10), ('ffdnet_tuned', 10)]:
        d = df[(df.solver == solver) & (df.K == K) & (df.test == 'mixed')]
        if d.empty:
            continue
        t = d.pivot_table(index='design', columns='engine', values='psnr').reindex(
            [x for x in order if x in set(d.design)]).round(2)
        L += [f'## 2. PSNR（mixed，{solver}，K={K}）：设计 × 引擎', '', t.to_markdown(), '']
    if not c2.empty:
        s = c2[(c2.test == 'mixed') & (c2.metric == 'psnr')].round(3)
        L += ['## 3. 学习到的相位板 vs openPAM（种子级两级 bootstrap，mixed）', '',
              s[['engine', 'solver', 'K', 'family', 'n_seeds', 'mean_diff', 'ci_lo', 'ci_hi', 'per_seed']]
              .to_markdown(index=False), '']
    if not c3.empty:
        s = c3[(c3.test == 'mixed') & (c3.metric == 'psnr')].round(3)
        L += ['## 4. 学习到的相位板 vs 最佳经典 EDOF 基线（按验证集选出，种子级，mixed）', '',
              s[['engine', 'solver', 'K', 'best_edof', 'family', 'n_seeds', 'mean_diff', 'ci_lo', 'ci_hi']]
              .to_markdown(index=False), '']
    c = c1[(c1.test == 'mixed') & (c1.metric == 'psnr') & (c1.K == 100)].round(3)
    if not c.empty:
        c = c.copy()
        c['design'] = pd.Categorical(c.design, [x for x in order if x in set(c.design)], ordered=True)
        L += ['## 5. 每个设计 vs openPAM（按体积配对，l1 K100，mixed）', '',
              c.sort_values(['engine', 'design'])[['engine', 'design', 'mean_diff', 'ci_lo', 'ci_hi', 'frac_positive']]
              .to_markdown(index=False), '']
    L += ['## 6. 自动判读（只给数字，结论请结合 notebook 中的判读说明）', '']
    L += verdict_lines(c2, c3)
    path = os.path.join(out_dir, filename)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    return path


def verdict_lines(c2, c3, settings=(('l1_tuned', 100), ('l1_tuned', 10), ('ffdnet_tuned', 10))):
    """Mean PSNR difference [95% CI] of every learned family per engine, vs openPAM and vs the best EDOF baseline."""
    out = []
    if c2.empty:
        return ['(no learned designs evaluated)']
    for solver, K in settings:
        s = c2[(c2.test == 'mixed') & (c2.metric == 'psnr') & (c2.solver == solver) & (c2.K == K)]
        if s.empty:
            continue
        out += ['', f'**{solver}, K={K}, mixed**', '']
        for fam, g in s.groupby('family'):
            parts = [f'{r.engine}: {r.mean_diff:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]' for r in g.itertuples()]
            out.append(f'- {fam} vs openPAM — ' + ' | '.join(parts))
        if not c3.empty:
            s = c3[(c3.test == 'mixed') & (c3.metric == 'psnr') & (c3.solver == solver) & (c3.K == K)]
            for fam, g in s.groupby('family'):
                parts = [f'{r.engine}: {r.mean_diff:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] (vs {r.best_edof})'
                         for r in g.itertuples()]
                out.append(f'- {fam} vs best EDOF — ' + ' | '.join(parts))
    return out
