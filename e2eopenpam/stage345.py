# -*- coding: utf-8 -*-
"""
Round 3 (notebook 06): milestones M4-M6 of the research plan with physically faithful optics.

Round 2 (notebook 05) showed that the round-1 E2E / CRLB masks owed their advantage to a resampling loophole; only
masks trained under physical constraints are valid -- 'zern' (continuous Zernike plate) and 'pixphys' (pixelated
plate trained on the 'pixel' engine).  Starting from those masks this module redoes

  M4  theta + lambda                       (S3)   bilevel inverse-hyper-parameter learning
  M5  theta + lambda + eta_k + beta_k      (S4a, S4b, S5) + budget-matched phase-only control chain (C1, C2, C3,
                                           S2cont) + solver-only ablation, for FISTA-l1 (Track A) and PnP-FISTA with
                                           a FROZEN pretrained FFDNet (Track B)
  M6  physical interpretation under the 'pixel' engine: phases / PSFs / depth correlation / conditioning / CRLB;
      axial AND lateral two-point resolution, bead FWHM vs depth; solver-depth generalisation (learned schedules
      beyond K_train vs FISTA re-tuned at every K); noise and system-mismatch robustness; inverse crime
  plus the open items of M3 (every morphology, noise sweep).

Changes w.r.t. round 1 (each addresses an identified cause of the failed S3 stage):
  * solver stages train at the EVALUATION noise level (noise_aug = (1, 1)); with the round-1 augmentation
    (sigma x 0.5-2) the learned lambda and the validation-tuned lambda target different optima;
  * learning rate of raw lambda 0.005 instead of 0.02 (Adam moved lambda by up to a factor e^0.02 per step);
  * train() keeps the step-0 state as a best-checkpoint candidate (round 1 handed a DEGRADED S3 state to S4a);
  * sqrt(2)-spaced lambda grids, extended downwards for FFDNet (round 1 hit the lower grid boundary).
Every evaluation step is cached as CSV in the output directory and skipped on a re-run (Colab disconnects); the
cache is invalidated automatically when the set of designs / learned solvers changes.

Round 3 showed that the remaining S3 deficit is a loss / metric mismatch (the L1 training loss prefers a ~3x larger
lambda than PSNR does).  Notebook 07 (functions at the end of this module) therefore re-runs S3 with the MSE loss,
gives the best classical beam the SAME learned-solver schedule as the E2E chains (fixed-design chains) and replicates
the original openPAM backend on Colab (M2).
"""
import hashlib
import json
import math
import os

import numpy as np
import torch

from . import evaluate, physcheck, viz
from . import experiments as E
from .pipeline import ExpConfig, build_physics

EVAL_ENGINE = 'pixel'          # physically faithful PSF engine (round 2)
FIXED_NOISE = (1.0, 1.0)
LR_LAM = 0.005


def _sqrt2_grid(lo, n):
    return [float(f'{lo * 2 ** (k / 2):.4g}') for k in range(n)]


GRIDS_FINE = {'l1': _sqrt2_grid(2.5e-4, 15),           # 2.5e-4 ... 3.2e-2 (contains the round-1 factor-2 points)
              'ffdnet': _sqrt2_grid(3.125e-4, 15)}     # 3.1e-4 ... 4e-2  (round 1 stopped at 1e-3)
K_EXT = (5, 10, 15, 20, 30)
K_SWEEP = (5, 10, 20, 50, 100, 200)
TRACK_SHORT = {'A_l1': 'A', 'B_ffdnet': 'B', 'C_drunet': 'C'}
FIXED_SOLVER = {'A_l1': 'l1', 'B_ffdnet': 'ffdnet', 'C_drunet': 'drunet'}
FAMILIES = (('A_l1', 'zern'), ('A_l1', 'pixphys'), ('B_ffdnet', 'zern'))
STAGES = (('S3', 'E2E-lam'), ('S4a', 'E2E-lam-eta'), ('S4b', 'E2E-lam-eta-beta'), ('S5', 'E2E-full'))


def eval_cfg(base):
    return physcheck.engine_cfg(base, EVAL_ENGINE)


def fam_label(track, variant):
    return f'{TRACK_SHORT[track]}-{variant}'


# ----------------------------------------------------------------------------------------------------------------
# training configurations
# ----------------------------------------------------------------------------------------------------------------
def stage2_phys_config(base, track, variant, seed, lam, tag=None):
    """Stage-2 (phase only) run under a physical constraint (physcheck.RETRAIN_VARIANTS), from a flat phase.  Run
    name <track>-<tag or variant>_gauss_s<seed>; the Track-A 'zern' / 'pixphys' runs already exist (notebook 05)."""
    return E.stage2_config(base, track, init='gauss', seed=seed, lam=lam, variant=tag or variant,
                           **physcheck.RETRAIN_VARIANTS[variant])


def chain_configs(stage2_dir, control=True):
    """S3 -> S4a -> S4b -> S5 and the budget-matched control chain C1 -> C2 -> C3 -> S2cont (experiments.
    progressive_configs), trained at the evaluation noise level with a slower lambda."""
    cfg2 = ExpConfig.load(os.path.join(stage2_dir, 'config.json'))
    return [c.replace(noise_aug=FIXED_NOISE, lr_lam=LR_LAM)
            for c in E.progressive_configs(cfg2, stage2_dir, control=control)]


def solver_only_config(base, track, lam, seed):
    """Ablation: original openPAM mask FIXED (physical 'pixel' engine), only lambda / eta_k / beta_k learned."""
    t = dict(E.TRACKS[track])
    t['steps'] = max(200, t['steps'] // 3)
    return eval_cfg(base).replace(name=f'{track}-phys_solveronly_s{seed}', init='openpam', seed=seed, lam=lam,
                                  learn_phase=False, learn_lam=True, learn_eta=True, learn_beta=True,
                                  noise_aug=FIXED_NOISE, lr_lam=LR_LAM, **t)


# ----------------------------------------------------------------------------------------------------------------
# designs and learned solvers
# ----------------------------------------------------------------------------------------------------------------
def collect(runs_root, designs_dir, cfg, families=FAMILIES,
            edof_keep=('EDOF:gbeam0.35', 'EDOF:NA0.075', 'EDOF:cubic2'), round1_ref=True):
    """Returns (thetas, groups, provenance).

    thetas  baselines (gauss, openpam, dh_gl, crlb_openpam), the best classical EDOF baselines of round 2, the
            round-1 (loophole) mask for reference, and per family <lab> = A-zern / A-pixphys / B-zern and seed:
              E2E-phase[<lab>]#s   Stage 2 (phase only)        E2E-phase-budget[<lab>]#s   control chain end (S2cont)
              E2E-lam[...]  (S3)   E2E-lam-eta[...] (S4a)      E2E-lam-eta-beta[...] (S4b) E2E-full[...] (S5)
    groups  learned solvers: learned:<stage>[<lab>]#s and learned:solveronly[<A|B>]#s, each evaluated on its own
            phase and on openPAM / the Stage-2 / the budget phase (paired statistics, transfer, interaction)."""
    thetas = E.design_library(cfg, designs_dir)
    ed = physcheck.edof_designs(cfg, verbose=False)
    thetas.update({k: ed[k] for k in edof_keep if k in ed})
    if round1_ref:
        r1 = E.seed_runs(runs_root, 'A_l1_openpam')
        if 0 in r1:
            thetas['E2E-phase[A_l1]#s0'] = E.learned_design(r1[0])[0]
    groups, prov = [], {}
    for track, v in families:
        lab = fam_label(track, v)
        for seed, rd in E.seed_runs(runs_root, f'{track}-{v}_gauss').items():
            n2, nb = f'E2E-phase[{lab}]#s{seed}', f'E2E-phase-budget[{lab}]#s{seed}'
            thetas[n2], prov[n2] = E.learned_design(rd)[0], rd
            if E._has_run(rd + '_S2cont'):
                thetas[nb], prov[nb] = E.learned_design(rd + '_S2cont')[0], rd + '_S2cont'
            for tag, short in STAGES:
                if not E._has_run(rd + '_' + tag):
                    continue
                th, sp, c = E.learned_design(rd + '_' + tag)
                nd = f'{short}[{lab}]#s{seed}'
                thetas[nd], prov[nd] = th, rd + '_' + tag
                groups.append({'solver': f'learned:{tag}[{lab}]#s{seed}', 'spec': dict(sp, K=c.K), 'track': track,
                               'family': lab, 'stage': tag, 'seed': seed, 'run': rd + '_' + tag,
                               'designs': [nd, 'openpam', n2] + ([nb] if nb in thetas else [])})
    for track in sorted({t for t, _ in families}):
        ts = TRACK_SHORT[track]
        for seed, rd in E.seed_runs(runs_root, f'{track}-phys_solveronly').items():
            _, sp, c = E.learned_design(rd)
            ds = ['openpam'] + [n for n in thetas if n.endswith(f'#s{seed}') and f'[{ts}-' in n
                                and (n.startswith('E2E-phase[') or n.startswith('E2E-phase-budget['))]
            groups.append({'solver': f'learned:solveronly[{ts}]#s{seed}', 'spec': dict(sp, K=c.K), 'track': track,
                           'family': ts, 'stage': 'solveronly', 'seed': seed, 'run': rd, 'designs': ds})
            prov[f'solveronly[{ts}]#s{seed}'] = rd
    return thetas, groups, prov


def core_designs(thetas, families=FAMILIES):
    """Designs that enter the expensive analyses (seed 0 of every learned family)."""
    names = ['gauss', 'openpam', 'crlb_openpam', 'EDOF:gbeam0.35', 'EDOF:cubic2', 'E2E-phase[A_l1]#s0']
    for track, v in families:
        lab = fam_label(track, v)
        names += [f'E2E-phase[{lab}]#s0', f'E2E-full[{lab}]#s0']
    return {n: thetas[n] for n in names if n in thetas}


# ----------------------------------------------------------------------------------------------------------------
# cached evaluation steps
# ----------------------------------------------------------------------------------------------------------------
def _key(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _cached(out_dir, name, key, fn, force=False):
    """Run fn() -> (rows, per_volume_rows) once; results are kept as CSV and reused while `key` is unchanged."""
    import pandas as pd
    p1, p2, pk = [os.path.join(out_dir, f'{name}{s}') for s in ('.csv', '_per_volume.csv', '.key')]
    if not force and os.path.exists(p1) and os.path.exists(pk) and open(pk).read().strip() == key:
        print(f'[round3] {name}: cached')
        return pd.read_csv(p1), (pd.read_csv(p2) if os.path.exists(p2) else pd.DataFrame())
    rows, pv = fn()
    df, pvdf = pd.DataFrame(rows), pd.DataFrame(pv)
    df.to_csv(p1, index=False)
    pvdf.to_csv(p2, index=False)
    with open(pk, 'w') as f:
        f.write(key)
    print(f'[round3] {name}: done ({len(df)} rows)')
    return df, pvdf


def _sub(d, names):
    return {n: d[n] for n in names if n in d}


def evaluate_round3(cfg, device, thetas, groups, out_dir, n_test=16, kinds=('mixed', 'vessels', 'beads',
                    'dense_vessels'), with_ffdnet=True, with_drunet=True, n_drunet=8, k_ext=K_EXT, k_sweep=K_SWEEP,
                    noise_factors=(0.5, 1.0, 2.0, 4.0), n_err_seeds=10, with_fine=True, n_fine=16, n_res=4,
                    force=False):
    """All evaluations of round 3 under `cfg` (use eval_cfg(base)).  Returns a dict of DataFrames."""
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    tpath = os.path.join(out_dir, 'tuned_lambda.json')
    core = core_designs(thetas)
    regs = ['l1'] + (['ffdnet'] if with_ffdnet else [])
    tuned = E.tune_all(cfg, device, thetas, ['l1'], [10, 100], tpath, grids=GRIDS_FINE)
    if with_ffdnet:
        tuned = E.tune_all(cfg, device, thetas, ['ffdnet'], [10], tpath, grids=GRIDS_FINE)
    psfm, op, L = build_physics(cfg, device)
    ts = evaluate.make_testsets(cfg, device, n=n_test, kinds=kinds)
    sig_designs = {n: E._signature(cfg, th) for n, th in thetas.items()}
    sig_groups = [(g['solver'], g['designs'], {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in g['spec'].items()})
                  for g in groups]
    R = {}

    # (1) every design with fixed solvers and its own validation-tuned lambda (every morphology) -------------------
    def fixed():
        rows, pv = [], []
        for reg, K in [('l1', 10), ('l1', 100)] + ([('ffdnet', 10)] if with_ffdnet else []):
            spec = lambda d, reg=reg, K=K: {f'{reg}_tuned': E.tuned_spec(tuned, d, reg, K)}
            rows += evaluate.evaluate_designs(cfg, device, thetas, spec, ts, K_list=(K,), psfm=psfm, op=op, L=L,
                                              per_volume_rows=pv, verbose=False)
        return rows, pv
    R['fixed'] = _cached(out_dir, 'fixed', _key(sig_designs, regs, n_test, kinds), fixed, force)

    # (2) original openPAM reconstruction setting (frozen DRUNet, lambda 5e-3, K = 60) on the core designs ---------
    if with_drunet:
        def drunet():
            pv = []
            tsd = {k: E._subset(ts[k], n_drunet) for k in ('mixed', 'vessels') if k in ts}
            rows = evaluate.evaluate_designs(cfg, device, core, {'drunet_orig': {'reg': 'drunet', 'lam': 5e-3}}, tsd,
                                             K_list=(60,), psfm=psfm, op=op, L=L, per_volume_rows=pv, verbose=False)
            return rows, pv
        R['drunet'] = _cached(out_dir, 'drunet', _key(_sub(sig_designs, core), n_drunet), drunet, force)

    # (3) learned solvers: own K on every morphology, other depths (K generalisation) on 'mixed' ------------------
    def learned():
        rows, pv = [], []
        for g in groups:
            sp, Kt = g['spec'], int(g['spec']['K'])
            ds = _sub(thetas, g['designs'])
            rows += evaluate.evaluate_designs(cfg, device, ds, {g['solver']: sp}, ts, K_list=(Kt,), psfm=psfm, op=op,
                                              L=L, per_volume_rows=pv, verbose=False)
            ks = tuple(k for k in k_ext if k != Kt)
            if ks:
                rows += evaluate.evaluate_designs(cfg, device, ds, {g['solver']: sp}, {'mixed': ts['mixed']},
                                                  K_list=ks, psfm=psfm, op=op, L=L, per_volume_rows=pv, verbose=False)
        return rows, pv
    R['learned'] = _cached(out_dir, 'learned', _key(sig_designs, sig_groups, k_ext, n_test), learned, force)

    # (4) solver-depth generalisation of hand-tuned FISTA: lambda re-tuned at every K (core designs, 'mixed') -----
    def ksweep():
        kp = os.path.join(out_dir, 'tuned_lambda_ksweep.json')
        tk = E.tune_all(cfg, device, core, ['l1'], list(k_sweep), kp, grids=GRIDS_FINE)
        rows, pv = [], []
        for K in k_sweep:
            spec = lambda d, K=K: {'l1_tuned@K': E.tuned_spec(tk, d, 'l1', K)}
            rows += evaluate.evaluate_designs(cfg, device, core, spec, {'mixed': ts['mixed']}, K_list=(K,), psfm=psfm,
                                              op=op, L=L, per_volume_rows=pv, verbose=False)
        return rows, pv
    R['ksweep'] = _cached(out_dir, 'ksweep', _key(_sub(sig_designs, core), k_sweep), ksweep, force)

    # (5) noise sweep: tuned FISTA (lambda tuned at the nominal noise) and the learned S5 / solver-only solvers ---
    def noise():
        rows, pv = [], []
        for K in (10, 100):
            spec = lambda d, K=K: {'l1_tuned': E.tuned_spec(tuned, d, 'l1', K)}
            rows += evaluate.evaluate_designs(cfg, device, core, spec, {'mixed': ts['mixed']}, K_list=(K,),
                                              noise_factors=noise_factors, psfm=psfm, op=op, L=L, per_volume_rows=pv,
                                              verbose=False)
        for g in groups:
            if g['seed'] == 0 and g['stage'] in ('S5', 'solveronly'):
                rows += evaluate.evaluate_designs(cfg, device, _sub(thetas, g['designs']), {g['solver']: g['spec']},
                                                  {'mixed': ts['mixed']}, K_list=(int(g['spec']['K']),),
                                                  noise_factors=noise_factors, psfm=psfm, op=op, L=L,
                                                  per_volume_rows=pv, verbose=False)
        return rows, pv
    R['noise'] = _cached(out_dir, 'noise', _key(_sub(sig_designs, core), sig_groups, noise_factors), noise, force)

    # (6) robustness to system mismatch: tuned FISTA K=100 on the core designs, and the learned S5 solver ---------
    def robust():
        rows, pv = [], []
        r = evaluate.robustness_suite(cfg, device, core, lambda d: E.tuned_spec(tuned, d, 'l1', 100), 100,
                                      ts['mixed'], verbose=False, n_err_seeds=n_err_seeds, per_volume_rows=pv)
        rows += [{'solver': 'l1_tuned', 'K': 100, **x} for x in r]
        for x in pv:
            x.setdefault('solver', 'l1_tuned')
        g5 = [g for g in groups if g['stage'] == 'S5' and g['seed'] == 0 and g['family'] == 'A-zern']
        if g5:
            g = g5[0]
            ds = _sub(thetas, ['openpam', f'E2E-phase[{g["family"]}]#s0', f'E2E-full[{g["family"]}]#s0'])
            pv2 = []
            r = evaluate.robustness_suite(cfg, device, ds, lambda d: g['spec'], int(g['spec']['K']), ts['mixed'],
                                          verbose=False, n_err_seeds=n_err_seeds, per_volume_rows=pv2)
            rows += [{'solver': g['solver'], 'K': int(g['spec']['K']), **x} for x in r]
            pv += [{'solver': g['solver'], **x} for x in pv2]
        return rows, pv
    R['robust'] = _cached(out_dir, 'robust', _key(_sub(sig_designs, core), sig_groups, n_err_seeds), robust, force)

    # (7) resolution targets (tuned FISTA K=100): axial pairs, lateral pairs, bead FWHM vs depth --------------------
    def resolution():
        spec = lambda d: E.tuned_spec(tuned, d, 'l1', 100)
        pr, fr = evaluate.resolution_suite(cfg, device, core, spec, K=100, n_pairs_vol=n_res, n_grid_vol=n_res,
                                           psfm=psfm, op=op, L=L)
        lr = evaluate.lateral_pair_suite(cfg, device, core, spec, K=100, n_vol=n_res, psfm=psfm, op=op, L=L)
        rows = [{'target': 'axial_pair', **x} for x in pr] + [{'target': 'lateral_pair', **x} for x in lr]
        return rows, [{'target': 'bead', **x} for x in fr]
    R['resolution'] = _cached(out_dir, 'resolution', _key(_sub(sig_designs, core), n_res), resolution, force)

    # (8) inverse crime: measurements from the 2x finer simulator, reconstruction with the nominal model ----------
    if with_fine:
        def fine():
            pv = []
            rows = evaluate.inverse_crime_suite(cfg, device, core, lambda d: E.tuned_spec(tuned, d, 'l1', 100), 100,
                                                n=n_fine, verbose=False, per_volume_rows=pv)
            return rows, pv
        R['fine'] = _cached(out_dir, 'fine', _key(_sub(sig_designs, core), n_fine), fine, force)
    R['tuned'] = tuned
    return R


# ----------------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------------
def linear_contrast(pv, terms, seeds, test='mixed', nf=1.0, n_boot=5000, rng_seed=0, metric='psnr'):
    """Seed-level two-level bootstrap of a linear combination of per-volume metrics.
    terms: [(coef, design_fmt, solver_fmt, K)], '{s}' in the formats is replaced by the seed.  Volumes are paired
    (identical objects and noise for every design / solver).  Returns None if no seed has all terms."""
    per_seed, used = [], []
    for s in seeds:
        series = []
        for coef, dfmt, sfmt, K in terms:
            d, so = dfmt.format(s=s), sfmt.format(s=s)
            g = pv[(pv.design == d) & (pv.solver == so) & (pv.K == K) & (pv.test == test)
                   & np.isclose(pv.noise_factor.astype(float), nf)]
            if g.empty:
                series = None
                break
            series.append(coef * g.groupby('volume')[metric].mean())
        if not series:
            continue
        common = series[0].index
        for v in series[1:]:
            common = common.intersection(v.index)
        if len(common) == 0:
            continue
        per_seed.append(sum(v.loc[common] for v in series).values.astype(float))
        used.append(s)
    if not per_seed:
        return None
    means = np.array([a.mean() for a in per_seed])
    rng = np.random.default_rng(rng_seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        ss = rng.integers(0, len(per_seed), len(per_seed))
        boots[b] = np.mean([per_seed[i][rng.integers(0, per_seed[i].size, per_seed[i].size)].mean() for i in ss])
    return {'n_seeds': len(per_seed), 'seeds': ','.join(map(str, used)), 'mean': float(means.mean()),
            'sd_seeds': float(means.std(ddof=1)) if len(means) > 1 else float('nan'),
            'ci_lo': float(np.quantile(boots, 0.025)), 'ci_hi': float(np.quantile(boots, 0.975)),
            'per_seed': ';'.join(f'{m:.3f}' for m in means), 'n_vol': int(per_seed[0].size)}


def contrast_specs(track, lab, K=10):
    fs = f'{FIXED_SOLVER[track]}_tuned'
    so = f'learned:solveronly[{TRACK_SHORT[track]}]#s{{s}}'
    P2, PB = f'E2E-phase[{lab}]#s{{s}}', f'E2E-phase-budget[{lab}]#s{{s}}'
    st = {tag: (f'{short}[{lab}]#s{{s}}', f'learned:{tag}[{lab}]#s{{s}}') for tag, short in STAGES}
    specs = [
        ('M3', 'E2E 相位（Stage 2）vs openPAM，同一调好 λ 的求解器', [(1, P2, fs, K), (-1, 'openpam', fs, K)]),
        ('M3', '预算匹配纯相位链（S2cont）vs openPAM', [(1, PB, fs, K), (-1, 'openpam', fs, K)]),
        ('M4', 'θ+λ（S3，学到的 λ）vs 纯相位（S2cont + 网格调好的 λ）', [(1, *st['S3'], K), (-1, PB, fs, K)]),
        ('M4', 'S3 相位 + 网格调好的 λ vs 纯相位（相位本身是否变好）', [(1, st['S3'][0], fs, K), (-1, PB, fs, K)]),
        ('M5', '+η_k（S4a）vs 纯相位', [(1, *st['S4a'], K), (-1, PB, fs, K)]),
        ('M5', '+η_k+β_k（S4b）vs 纯相位', [(1, *st['S4b'], K), (-1, PB, fs, K)]),
        ('M5', '全联合（S5）vs 纯相位', [(1, *st['S5'], K), (-1, PB, fs, K)]),
        ('M5', '全联合（S5）vs openPAM + 调好的求解器（总增益）', [(1, *st['S5'], K), (-1, 'openpam', fs, K)]),
        ('M5', '求解器效应：openPAM + solver-only vs openPAM + 调好的求解器', [(1, 'openpam', so, K), (-1, 'openpam', fs, K)]),
        ('M5', '交互项：相位 × 学到的求解器（差中差）',
         [(1, PB, so, K), (-1, 'openpam', so, K), (-1, PB, fs, K), (1, 'openpam', fs, K)]),
        ('M5', '协同设计：S5 联合 vs（纯相位 + 单独学的求解器）', [(1, *st['S5'], K), (-1, PB, so, K)]),
        ('M5', 'S5 求解器迁移到 openPAM vs solver-only 求解器', [(1, 'openpam', st['S5'][1], K), (-1, 'openpam', so, K)]),
    ]
    if track == 'A_l1':
        specs.append(('Q3', 'E2E 相位 vs openPAM，K=100（λ 重新调，K_test > K_train）',
                      [(1, P2, 'l1_tuned', 100), (-1, 'openpam', 'l1_tuned', 100)]))
    return specs


def contrasts(pv, groups, families=FAMILIES):
    import pandas as pd
    out = []
    for track, v in families:
        lab = fam_label(track, v)
        seeds = sorted({g['seed'] for g in groups if g['family'] == lab})
        if not seeds:
            seeds = [0, 1, 2]
        for m, desc, terms in contrast_specs(track, lab):
            r = linear_contrast(pv, terms, seeds)
            if r is not None:
                out.append({'family': lab, 'milestone': m, 'contrast': desc, **r})
    return pd.DataFrame(out)


def learned_parameters(groups, tuned=None):
    """lambda, eta_k * L, beta_k of every learned solver + degeneracy flags."""
    import pandas as pd
    rows = []
    for g in groups:
        sp = g['spec']
        r = {'solver': g['solver'], 'family': g['family'], 'stage': g['stage'], 'seed': g['seed'], 'K': sp['K'],
             'lam': float(sp['lam'])}
        if sp.get('eta') is not None:
            eL = 2 * torch.sigmoid(sp['eta'].float())
            r.update({'etaL_mean': float(eL.mean()), 'etaL_min': float(eL.min()), 'etaL_max': float(eL.max()),
                      'frac_etaL_at_bound(>1.95)': float((eL > 1.95).float().mean()), 'etaL': np.round(eL.numpy(), 3).tolist()})
        if sp.get('beta') is not None:
            b = torch.sigmoid(sp['beta'].float())
            r.update({'beta_min': float(b[:-1].min()), 'beta_max': float(b[:-1].max()),
                      'frac_beta>0.99': float((b[:-1] > 0.99).float().mean()), 'beta': np.round(b.numpy(), 3).tolist()})
        rows.append(r)
    return pd.DataFrame(rows)


def lambda_table(groups, tuned, runs_root):
    """M4: Stage-2 lambda, grid-tuned lambda of the phase-only budget mask, learned lambda (best checkpoint and last
    validation) of S3 / S5, best step of S3 (0 = learning lambda never beat the initial value)."""
    import pandas as pd
    rows = []
    for g in groups:
        if g['stage'] not in ('S3', 'S5'):
            continue
        lab, s = g['family'], g['seed']
        track = g['track']
        reg = FIXED_SOLVER[track]
        pb = f'E2E-phase-budget[{lab}]#s{s}|{reg}|K10'
        t = tuned.get(pb, {})
        grid = [x['lam'] for x in t.get('grid', [])]
        va = viz.read_jsonl(os.path.join(g['run'], 'val_log.jsonl'))
        kk = [k for k in (va[0] if va else {}) if k.startswith('K')]
        best_step = min(va, key=lambda r: r[kk[0]]['loss'])['step'] if va and kk else None
        last_lam = [r['solver']['lam'] for r in va if 'solver' in r]
        cfg = E.load_json(os.path.join(g['run'], 'config.json'), {})
        rows.append({'family': lab, 'seed': s, 'stage': g['stage'], 'lam_init(Stage2)': cfg.get('lam'),
                     'lam_grid_tuned(budget, val)': t.get('lam'),
                     'grid_edge': (t.get('lam') in (min(grid), max(grid))) if grid else None,
                     'lam_learned(best ckpt)': float(g['spec']['lam']),
                     'lam_learned(last val)': last_lam[-1] if last_lam else None, 'best_val_step': best_step})
    return pd.DataFrame(rows)


def lambda_trajectories(groups):
    """{solver: (steps, lam)} from train_log.jsonl of the S3 / S5 runs."""
    out = {}
    for g in groups:
        if g['stage'] in ('S3', 'S5'):
            tr = viz.read_jsonl(os.path.join(g['run'], 'train_log.jsonl'))
            if tr:
                out[g['solver']] = ([r['step'] for r in tr if 'lam' in r], [r['lam'] for r in tr if 'lam' in r])
    return out


# ----------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------
def plot_schedules(par_df, path):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    for r in par_df.itertuples():
        lab = f'{r.stage} {r.family} s{r.seed}'
        if isinstance(getattr(r, 'etaL', None), list):
            axs[0].plot(range(1, len(r.etaL) + 1), r.etaL, 'o-', ms=2, lw=1, label=lab)
        if isinstance(getattr(r, 'beta', None), list):
            axs[1].plot(range(1, len(r.beta) + 1), r.beta, 'o-', ms=2, lw=1, label=lab)
    st = sorted(par_df.stage.unique())
    for i, s in enumerate(st):
        d = par_df[par_df.stage == s]
        axs[2].scatter([i] * len(d), d.lam, s=14)
    axs[2].set_xticks(range(len(st)))
    axs[2].set_xticklabels(st)
    axs[2].set_yscale('log')
    axs[0].axhline(2.0, color='k', lw=0.6, ls='--')
    axs[0].axhline(1.0, color='gray', lw=0.6, ls=':')
    axs[0].set_title('eta_k * L  (FISTA: 1, bound: 2)')
    axs[1].set_title('beta_k  (FISTA init)')
    axs[2].set_title('lambda')
    for a in axs[:2]:
        a.set_xlabel('iteration k')
        a.grid(alpha=0.3)
    axs[0].legend(fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def plot_lambda_traj(traj, lam_ref, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for n, (s, l) in traj.items():
        ax.plot(s, l, lw=1, label=n.replace('learned:', ''))
    for lab, v in lam_ref.items():
        ax.axhline(v, ls='--', lw=0.8, color='k')
        ax.text(0, v, f' grid-tuned {lab}', fontsize=6, va='bottom')
    ax.set_yscale('log')
    ax.set_xlabel('step (within the stage)')
    ax.set_ylabel('lambda')
    ax.legend(fontsize=5, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def plot_k_generalisation(learned_df, ksweep_df, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4))
    d = learned_df[(learned_df.test == 'mixed') & np.isclose(learned_df.noise_factor, 1.0)
                   & learned_df.solver.str.contains('#s0') & learned_df.solver.str.contains('S5|solveronly')]
    for (so, de), g in d.groupby(['solver', 'design']):
        if ('solveronly' in so and de != 'openpam') or ('S5' in so and not de.startswith('E2E-full')):
            continue
        g = g.sort_values('K')
        ax.plot(g.K, g.psnr, 'o-', ms=3, label=f'{de} | {so.replace("learned:", "")}')
    for de, g in ksweep_df.groupby('design'):
        if de in ('openpam', 'gauss', 'EDOF:gbeam0.35') or de.startswith('E2E-phase[A-zern]'):
            g = g.sort_values('K')
            ax.plot(g.K, g.psnr, 's--', ms=3, lw=1, label=f'{de} | FISTA, lambda re-tuned per K')
    ax.set_xscale('log')
    ax.set_xlabel('K (iterations at test time)')
    ax.set_ylabel('PSNR (dB), mixed')
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def plot_resolution(res_df, path):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, tgt in zip(axs, ('axial_pair', 'lateral_pair')):
        d = res_df[res_df.target == tgt]
        for de, g in d.groupby('design'):
            m = g.groupby('sep_um')['resolved'].mean()
            ax.plot(m.index, m.values, 'o-', ms=3, label=de)
        ax.set_title(f'fraction resolved: {tgt}')
        ax.set_xlabel('separation (um)')
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


# ----------------------------------------------------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------------------------------------------------
def _depth_bin(z):
    a = abs(z)
    return '|z|<=30' if a <= 30 else ('30<|z|<=75' if a <= 75 else '|z|>75')


def write_summary(out_dir, R, groups, thetas, runs_root, families=FAMILIES):
    import pandas as pd
    L = ['# Notebook 06 · 第三轮（M3 收尾 + M4–M6）结果汇总（自动生成）', '',
         '全部评估使用物理 `pixel` PSF 引擎；λ 在验证集上按设计、按求解器单独调（√2 步长网格）。'
         '统计：按体积配对；学习到的设计 / 求解器做种子级两级 bootstrap（95% CI）。', '']
    fx, fxpv = R['fixed']
    lr, lrpv = R['learned']
    pv_all = pd.concat([fxpv, lrpv], ignore_index=True)
    # --- run status
    st = pd.DataFrame(E.run_status(runs_root))
    if not st.empty:
        st = st[st.run.str.contains(r'-(?:zern|pixphys)_gauss_s\d|-phys_solveronly', regex=True)]
        L += ['## 0. 训练运行状态（第三轮相关）', '', st.round(3).to_markdown(index=False), '']
    # --- M3
    order = [n for n in ['gauss', 'openpam', 'dh_gl', 'crlb_openpam', 'EDOF:gbeam0.35', 'EDOF:NA0.075', 'EDOF:cubic2',
                         'E2E-phase[A_l1]#s0'] if n in thetas] + sorted(n for n in thetas if n.startswith('E2E-') and '[A_l1]' not in n)
    for solver, K in [('l1_tuned', 100), ('l1_tuned', 10), ('ffdnet_tuned', 10)]:
        d = fx[(fx.solver == solver) & (fx.K == K)]
        if d.empty:
            continue
        t = d.pivot_table(index='design', columns='test', values='psnr').reindex([o for o in order if o in set(d.design)])
        L += [f'## 1. M3：PSNR（{solver}, K={K}）各形态', '', t.round(2).to_markdown(), '']
    ss = E.seed_summary(fxpv, 'psnr')
    if not ss.empty:
        s = ss[ss.family.str.startswith('E2E-phase[') & ~ss.family.str.contains('A_l1')].round(3)
        L += ['## 2. M3：E2E 相位 vs openPAM（种子级，各形态、固定求解器）', '',
              s[['solver', 'K', 'test', 'family', 'n_seeds', 'mean_diff', 'ci_lo', 'ci_hi', 'per_seed']]
              .to_markdown(index=False), '']
    if 'noise' in R:
        nd = R['noise'][0]
        if not nd.empty:
            t = nd.pivot_table(index=['solver', 'K', 'design'], columns='noise_factor', values='psnr').round(2)
            L += ['## 3. M3/M5：噪声扫描（mixed；固定求解器的 λ 按名义噪声调；学习到的求解器在名义噪声下训练）', '',
                  t.to_markdown(), '']
    # --- M4 / M5 contrasts
    tuned = R.get('tuned', {})
    lam_df = lambda_table(groups, tuned, runs_root)
    if not lam_df.empty:
        L += ['## 4. M4：λ（网格最优 vs 学习得到；best_val_step = 0 表示学 λ 从未优于初值）', '',
              lam_df.round(5).to_markdown(index=False), '']
    con = contrasts(pv_all, groups, families)
    if not con.empty:
        L += ['## 5. M3–M5 对照（mixed，K=10 除非注明；种子级两级 bootstrap）', '',
              con.round(3)[['family', 'milestone', 'contrast', 'n_seeds', 'mean', 'ci_lo', 'ci_hi', 'per_seed']]
              .to_markdown(index=False), '']
        con.to_csv(os.path.join(out_dir, 'contrasts.csv'), index=False)
    par = learned_parameters(groups)
    if not par.empty:
        cols = [c for c in ['solver', 'stage', 'K', 'lam', 'etaL_mean', 'etaL_min', 'etaL_max', 'frac_etaL_at_bound(>1.95)',
                            'beta_min', 'beta_max', 'frac_beta>0.99'] if c in par]
        L += ['## 6. M5：学到的求解器参数（η_k·L：FISTA = 1，上界 2；β_k）', '', par[cols].round(4).to_markdown(index=False), '']
        par.to_json(os.path.join(out_dir, 'learned_parameters.json'), orient='records', indent=1)
    # --- K generalisation
    d = lr[(lr.test == 'mixed') & np.isclose(lr.noise_factor, 1.0)]
    if not d.empty:
        t = d.pivot_table(index=['solver', 'design'], columns='K', values='psnr').round(2)
        L += ['## 7. M5/M6：学习到的求解器的深度泛化（mixed；K_train = 10，K>10 时 η 取最后一步、β 沿 FISTA 序列外推）', '',
              t.to_markdown(), '']
    if 'ksweep' in R and not R['ksweep'][0].empty:
        t = R['ksweep'][0].pivot_table(index='design', columns='K', values='psnr').round(2)
        L += ['## 8. M6：手调 FISTA 的深度泛化（每个 K 都重新调 λ，mixed）', '', t.to_markdown(), '']
    # --- M6: robustness, resolution, inverse crime
    if 'robust' in R and not R['robust'][1].empty:
        rb = R['robust'][1]
        nom = rb[rb.perturbation == 'nominal'][['solver', 'design', 'volume', 'psnr']].rename(columns={'psnr': 'psnr_nom'})
        drop = rb[rb.perturbation != 'nominal'].merge(nom, on=['solver', 'design', 'volume'])
        drop['psnr_drop'] = drop['psnr'] - drop['psnr_nom']
        c = E.paired_vs_reference(drop, ['solver', 'perturbation'], metric='psnr_drop', pair_on=('err_seed', 'volume'))
        if not c.empty:
            t = c.pivot_table(index=['solver', 'design'], columns='perturbation', values='mean_diff').round(2)
            L += ['## 9. M6：系统失配鲁棒性——PSNR 下降量相对 openPAM 的配对差（>0 = 比 openPAM 更稳健）', '',
                  t.to_markdown(), '']
            c.to_csv(os.path.join(out_dir, 'robustness_drop_vs_openpam.csv'), index=False)
        t = R['robust'][0].pivot_table(index=['solver', 'design'], columns='perturbation', values='psnr').round(2)
        L += ['## 10. M6：系统失配下的绝对 PSNR', '', t.to_markdown(), '']
    if 'resolution' in R:
        res, beads = R['resolution']
        if not res.empty:
            for tgt in ('axial_pair', 'lateral_pair'):
                d = res[res.target == tgt]
                if d.empty:
                    continue
                t = d.pivot_table(index='design', columns='sep_um', values='resolved').round(2)
                L += [f'## 11. M6：{tgt} 可分辨比例（按间距 µm，全部深度）', '', t.to_markdown(), '']
                d = d.assign(depth=d.z_um.map(_depth_bin))
                t = d.pivot_table(index='design', columns='depth', values='contrast').round(3)
                L += [f'## 12. M6：{tgt} 平均对比度（按深度分层）', '', t.to_markdown(), '']
        if not beads.empty:
            b = beads[beads.design != 'ground_truth'].assign(depth=lambda x: x.depth_um.map(_depth_bin))
            t = b.groupby(['design', 'depth'])[['fwhm_x', 'fwhm_z']].median().unstack('depth').round(2)
            L += ['## 13. M6：珠子 FWHM 中位数（µm；x = 横向，z = 轴向）', '', t.to_markdown(), '']
    if 'fine' in R and not R['fine'][1].empty:
        c = E.paired_vs_reference(R['fine'][1], ['measurement'])
        if not c.empty:
            L += ['## 14. M6：逆问题罪对照（相对 openPAM 的配对差；fine = 2 倍细网格生成测量）', '',
                  c.round(3)[['measurement', 'design', 'mean_diff', 'ci_lo', 'ci_hi', 'n']].to_markdown(index=False), '']
    if 'drunet' in R and not R['drunet'][0].empty:
        t = R['drunet'][0].pivot_table(index='design', columns='test', values='psnr').round(2)
        L += ['## 15. 原始 openPAM 重建设置（冻结 DRUNet，λ = 5e-3，K = 60）', '', t.to_markdown(), '']
    da = os.path.join(out_dir, 'design_analysis', 'design_analysis.csv')
    if os.path.exists(da):
        a = pd.read_csv(da, index_col=0)
        keep = [c for c in ['corr_mean_offdiag', 'corr_maxshift_neighbors_1', 'crlb_point_z_mean_um', 'crlb_point_x_mean_um',
                            'optical_to_tof_info_ratio_mean', 'peak_intensity_mean_slab', 'sv_frac_above_0.01',
                            'phase_drift_from_init_rad'] if c in a]
        L += ['## 16. M6：相位板物理分析（`pixel` 引擎）', '', a[keep].round(4).to_markdown(), '']
    L += ['## 17. 里程碑自动核对（只给数字，结论见 notebook 判读说明）', ''] + milestone_lines(con, par, lam_df, lr)
    path = os.path.join(out_dir, 'summary_round3.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    return path


def milestone_lines(con, par, lam_df, lr):
    out = []

    def pick(fam, key):
        if con is None or con.empty:
            return None
        d = con[(con.family == fam) & con.contrast.str.startswith(key)]
        return None if d.empty else d.iloc[0]

    for fam in sorted(con.family.unique()) if con is not None and not con.empty else []:
        out.append(f'**{fam}**')
        for key, crit in [('E2E 相位（Stage 2）', 'M3：E2E 相位优于 openPAM'),
                          ('θ+λ（S3', 'M4：θ+λ 优于纯相位'),
                          ('全联合（S5）vs 纯相位', 'M5：全联合优于纯相位'),
                          ('全联合（S5）vs openPAM', 'M5：全联合相对 openPAM 的总增益'),
                          ('交互项', 'M5：相位 × 求解器交互'),
                          ('协同设计', 'M5：联合训练优于分别训练')]:
            r = pick(fam, key)
            if r is not None:
                sig = '显著 >0' if r.ci_lo > 0 else ('显著 <0' if r.ci_hi < 0 else '不显著')
                out.append(f'- {crit}：{r["mean"]:+.2f} dB [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]（{sig}，{int(r.n_seeds)} 个种子）')
        if lam_df is not None and not lam_df.empty:
            d = lam_df[(lam_df.family == fam) & (lam_df.stage == 'S3')]
            if len(d):
                lam = d['lam_learned(best ckpt)'].astype(float)
                cv = float(lam.std(ddof=1) / lam.mean()) if len(lam) > 1 else float('nan')
                out.append(f'- M4 参数稳定性：S3 学到的 λ = {", ".join(f"{v:.2e}" for v in lam)}（种子间变异系数 {cv:.2f}）；'
                           f'网格最优 λ（纯相位）= {", ".join(f"{v:.2e}" for v in d["lam_grid_tuned(budget, val)"].astype(float))}')
        if par is not None and not par.empty and 'frac_etaL_at_bound(>1.95)' in par:
            d = par[(par.family == fam) & (par.stage == 'S5')]
            if len(d):
                out.append(f'- M5 退化检查：S5 中 η_k·L 贴上界（>1.95）的比例 = '
                           f'{", ".join(f"{v:.2f}" for v in d["frac_etaL_at_bound(>1.95)"])}；'
                           f'β_k > 0.99 的比例 = {", ".join(f"{v:.2f}" for v in d.get("frac_beta>0.99", []))}')
        if lr is not None and not lr.empty:
            d = lr[(lr.test == 'mixed') & np.isclose(lr.noise_factor, 1.0) & (lr.solver == f'learned:S5[{fam}]#s0')
                   & lr.design.str.startswith('E2E-full')]
            if len(d):
                m = d.groupby('K')['psnr'].mean()
                if 10 in m.index and m.index.max() > 10:
                    out.append(f'- M5/M6 深度泛化：S5（种子 0）K=10 → K={m.index.max()}：{m[10]:.2f} → {m[m.index.max()]:.2f} dB')
        out.append('')
    return out or ['（没有可核对的学习结果）']


# ================================================================================================================
# Round 3b (notebook 07): best classical beam + learned solver, S3 with the MSE loss, M2 replication on Colab
# ================================================================================================================
FIXED_DESIGNS = {            # tag: (designs.get_design spec, mask grid M)
    'openpam': ('openpam', 64),
    'gauss': ('gauss', 64),
    'gbeam035': ('gbeam:0.35', physcheck.EDOF_M),
    'na0075': ('na:0.075', physcheck.EDOF_M),
    'cubic2': ('cubic:2.0', physcheck.EDOF_M),
}
# round-3 name of each fixed design (its validation-tuned lambda is reused as the chain's initial lambda)
FIXED_LABEL = {'openpam': 'openpam', 'gauss': 'gauss', 'gbeam035': 'EDOF:gbeam0.35', 'na0075': 'EDOF:NA0.075',
               'cubic2': 'EDOF:cubic2'}


def _e2e_label(track):
    return f'E2E-phase[{fam_label(track, "zern")}]#s0'


def fix_name(tag, ts):
    """Design name of a fixed design in notebook 07 (the frozen E2E phase differs between tracks A and B)."""
    return f'fix:e2ezern-{ts}' if tag == 'e2ezern' else f'fix:{tag}'


def fixed_design_spec(runs_root, tag, track='A_l1'):
    """(design spec, mask grid M) of a fixed design; 'e2ezern' = the Stage-2 zern mask (seed 0) OF THE SAME TRACK,
    frozen as a design (its best checkpoint, theta_best.npy)."""
    if tag in FIXED_DESIGNS:
        return FIXED_DESIGNS[tag]
    if tag == 'e2ezern':
        p = os.path.join(runs_root, f'{track}-zern_gauss_s0', 'theta_best.npy')
        return 'file:' + p, int(np.load(p).shape[-1])
    raise KeyError(tag)


def fixed_lambda(tuned3, tag, track):
    reg = FIXED_SOLVER[track]
    label = _e2e_label(track) if tag == 'e2ezern' else FIXED_LABEL[tag]
    return E.tuned_spec(tuned3, label, reg, 10, fallback=8e-3 if reg == 'l1' else 2.5e-3)['lam']


def fixed_chain_configs(base, track, tag, spec, M, lam, seed=0):
    """The progressive solver schedule S3 -> S4a -> S4b -> S5 of the E2E chains (same steps per stage, warm-up,
    evaluation-level noise, lambda learning rate and phantom sub-blocks) with the optical design FIXED: every design
    gets an equally trained learned solver.  Trained on the physical 'pixel' engine."""
    t = dict(E.TRACKS[track])
    steps = max(200, t.pop('steps') // 3)
    c0 = eval_cfg(base).replace(init=spec, M=M, seed=seed, lam=lam, learn_phase=False, noise_aug=FIXED_NOISE,
                                lr_lam=LR_LAM, warmup=20, steps=steps, **t)
    out, prev = [], None
    for stag, flags, _ in E.PROGRESSIVE:
        c = c0.replace(name=f'{track}-fix-{tag}_s{seed}_{stag}', init_from=prev, learn_lam=False, learn_eta=False,
                       learn_beta=False).replace(**flags)
        out.append(c)
        prev = c.run_dir()
    return out


def s3mse_config(stage2_dir):
    """S3 (phase + lambda) re-run with the MSE loss -- aligned with PSNR -- from the same Stage-2 checkpoint, with the
    same schedule and the same phantom / noise stream as S3 (run name <stage2>_S3mse)."""
    s3 = [c for c in chain_configs(stage2_dir, control=False) if c.name.endswith('_S3')][0]
    return s3.replace(name=s3.name + 'mse', loss='mse')


def run_m2(openpam_dir, model_dir, out_dir, K=10):
    """M2: numerical replication of the ORIGINAL openPAM PnP-FISTA backend (CUDA) with both pretrained denoisers."""
    res = []
    for den in ('drunet', 'ffdnet'):
        try:
            r = E.replicate_original_pnp(openpam_dir, model_dir, 'cuda', denoiser=den, K=K)
            r['consistent(rel_l2<1e-3)'] = bool(r['rel_l2_diff'] < 1e-3)
        except Exception as e:                       # report, do not stop the notebook
            r = {'denoiser': den, 'error': repr(e)[:400]}
        res.append(r)
    E.save_json(res, os.path.join(out_dir, 'm2_replication.json'))
    return res


def collect_nb07(runs_root, designs_dir, cfg, families=FAMILIES, fixed_tracks=('A_l1', 'B_ffdnet'),
                 fixed_tags=tuple(FIXED_DESIGNS) + ('e2ezern',)):
    """Designs and learned solvers of notebook 07 (each group carries 'eval': 'full' = own K on every morphology +
    other depths on 'mixed', 'k10' = own K only, 'none' = parameters reported but not evaluated):
      fix:<tag>                       fixed designs with their learned chains learned:<stage>[<A|B>-fix-<tag>]#s0
      E2E-lam-mse[<lab>]#s            S3 re-run with the MSE loss, solver learned:S3mse[<lab>]#s
      E2E-phase-budget / E2E-lam / E2E-full   round-3 references (phase-only budget mask, S3 (L1), S5 seed 0)."""
    th3, g3, prov = collect(runs_root, designs_dir, cfg, families, round1_ref=False)
    thetas = {n: th3[n] for n in th3 if n in ('openpam', 'gauss') or n.startswith(('E2E-phase-budget[', 'E2E-lam['))
              or (n.startswith('E2E-full[') and n.endswith('#s0'))}
    groups = []
    for g in g3:
        if g['stage'] == 'S3':
            groups.append(dict(g, designs=[g['designs'][0]], eval='k10'))
        elif g['stage'] == 'S5' and g['seed'] == 0:
            groups.append(dict(g, designs=[g['designs'][0]], eval='full'))
    for track, v in families:
        lab = fam_label(track, v)
        for seed, rd in E.seed_runs(runs_root, f'{track}-{v}_gauss').items():
            if not E._has_run(rd + '_S3mse'):
                continue
            th, sp, c = E.learned_design(rd + '_S3mse')
            nd = f'E2E-lam-mse[{lab}]#s{seed}'
            thetas[nd], prov[nd] = th, rd + '_S3mse'
            groups.append({'solver': f'learned:S3mse[{lab}]#s{seed}', 'spec': dict(sp, K=c.K), 'track': track,
                           'family': lab, 'stage': 'S3mse', 'seed': seed, 'run': rd + '_S3mse', 'designs': [nd],
                           'eval': 'k10'})
    for track in fixed_tracks:
        ts = TRACK_SHORT[track]
        for tag in fixed_tags:
            for stag, _, _ in E.PROGRESSIVE:
                rd = os.path.join(runs_root, f'{track}-fix-{tag}_s0_{stag}')
                if not E._has_run(rd):
                    continue
                th, sp, c = E.learned_design(rd)
                nd = fix_name(tag, ts)
                thetas.setdefault(nd, th)
                prov.setdefault(nd, rd)
                groups.append({'solver': f'learned:{stag}[{ts}-fix-{tag}]#s0', 'spec': dict(sp, K=c.K),
                               'track': track, 'family': f'{ts}-fix-{tag}', 'stage': stag, 'seed': 0, 'run': rd,
                               'designs': [nd], 'eval': 'full' if stag == 'S5' else 'none'})
    return thetas, groups, prov


def evaluate_nb07(cfg, device, thetas, groups, out_dir, n_test=16, kinds=('mixed', 'vessels', 'beads',
                  'dense_vessels'), with_ffdnet=True, k_ext=K_EXT, force=False):
    """Fixed solvers (lambda tuned per design on the sqrt(2) grid) and every learned solver of notebook 07."""
    os.makedirs(out_dir, exist_ok=True)
    tpath = os.path.join(out_dir, 'tuned_lambda.json')
    th_ff = {n: t for n, t in thetas.items() if n.startswith('fix:') or '[B-' in n or n in ('openpam', 'gauss')}
    tuned = E.tune_all(cfg, device, thetas, ['l1'], [10, 100], tpath, grids=GRIDS_FINE)
    if with_ffdnet:
        tuned = E.tune_all(cfg, device, th_ff, ['ffdnet'], [10], tpath, grids=GRIDS_FINE)
    psfm, op, L = build_physics(cfg, device)
    ts = evaluate.make_testsets(cfg, device, n=n_test, kinds=kinds)
    sigd = {n: E._signature(cfg, th) for n, th in thetas.items()}
    sigg = [(g['solver'], g['designs'], g.get('eval'),
             {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in g['spec'].items()}) for g in groups]
    R = {'tuned': tuned}

    def fixed():
        rows, pv = [], []
        for reg, K, th in [('l1', 10, thetas), ('l1', 100, thetas)] + ([('ffdnet', 10, th_ff)] if with_ffdnet else []):
            spec = lambda d, reg=reg, K=K: {f'{reg}_tuned': E.tuned_spec(tuned, d, reg, K)}
            rows += evaluate.evaluate_designs(cfg, device, th, spec, ts, K_list=(K,), psfm=psfm, op=op, L=L,
                                              per_volume_rows=pv, verbose=False)
        return rows, pv
    R['fixed'] = _cached(out_dir, 'fixed', _key(sigd, with_ffdnet, n_test, kinds), fixed, force)

    def learned():
        rows, pv = [], []
        for g in groups:
            if g.get('eval', 'k10') == 'none':
                continue
            sp, Kt = g['spec'], int(g['spec']['K'])
            ds = _sub(thetas, g['designs'])
            rows += evaluate.evaluate_designs(cfg, device, ds, {g['solver']: sp}, ts, K_list=(Kt,), psfm=psfm, op=op,
                                              L=L, per_volume_rows=pv, verbose=False)
            ks = tuple(k for k in k_ext if k != Kt)
            if g.get('eval') == 'full' and ks:
                rows += evaluate.evaluate_designs(cfg, device, ds, {g['solver']: sp}, {'mixed': ts['mixed']},
                                                  K_list=ks, psfm=psfm, op=op, L=L, per_volume_rows=pv, verbose=False)
        return rows, pv
    R['learned'] = _cached(out_dir, 'learned', _key(sigd, sigg, k_ext, n_test, kinds), learned, force)
    return R


def nb07_contrasts(pv, groups, families=FAMILIES):
    """P1: every fixed design with its learned solver (vs its tuned fixed solver, vs openPAM, the best beam vs the E2E
    phase at K = 10 / 15 / 20); check: fixed-E2E-phase chain vs the round-3 joint chain; M4: S3 with the MSE loss."""
    import pandas as pd
    rows = []
    have = {g['solver'] for g in groups}

    def add(item, desc, terms, seeds=(0,)):
        r = linear_contrast(pv, terms, seeds)
        if r is not None:
            rows.append({'item': item, 'contrast': desc, **r})

    for track in ('A_l1', 'B_ffdnet'):
        ts, fs = TRACK_SHORT[track], f'{FIXED_SOLVER[track]}_tuned'
        s5 = lambda tag, ts=ts: (fix_name(tag, ts), f'learned:S5[{ts}-fix-{tag}]#s0')
        tags = [t for t in list(FIXED_DESIGNS) + ['e2ezern'] if f'learned:S5[{ts}-fix-{t}]#s0' in have]
        for tag in tags:
            add('P1', f'[{ts}] {tag}：学到的求解器 vs 调好的 {fs}（K=10）',
                [(1, *s5(tag), 10), (-1, fix_name(tag, ts), fs, 10)])
            if tag != 'openpam' and 'openpam' in tags:
                add('P1', f'[{ts}] {tag} + 学到的求解器 vs openPAM + 学到的求解器（K=10）',
                    [(1, *s5(tag), 10), (-1, *s5('openpam'), 10)])
        fam = 'A-zern' if track == 'A_l1' else 'B-zern'
        e2e = ('e2ezern' in tags and s5('e2ezern')) or (f'learned:S5[{fam}]#s0' in have
                                                         and (f'E2E-full[{fam}]#s0', f'learned:S5[{fam}]#s0'))
        if 'gbeam035' in tags and e2e:
            for K in (10, 15, 20):
                add('P1', f'[{ts}] 低 NA 光束 + 学到的求解器 vs E2E 相位 + 学到的求解器（K={K}）',
                    [(1, *s5('gbeam035'), K), (-1, *e2e, K)])
        if 'cubic2' in tags and e2e:
            add('P1', f'[{ts}] 三次相位 + 学到的求解器 vs E2E 相位 + 学到的求解器（K=10）',
                [(1, *s5('cubic2'), 10), (-1, *e2e, 10)])
        if 'e2ezern' in tags and f'learned:S5[{fam}]#s0' in have:
            add('check', f'[{ts}] 固定 E2E 相位的求解器链 vs 第三轮联合链（应 ≈ 0）',
                [(1, *s5('e2ezern'), 10), (-1, f'E2E-full[{fam}]#s0', f'learned:S5[{fam}]#s0', 10)])
    for track, v in families:
        lab, fs = fam_label(track, v), f'{FIXED_SOLVER[track]}_tuned'
        seeds = sorted({g['seed'] for g in groups if g['family'] == lab and g['stage'] == 'S3mse'})
        if not seeds:
            continue
        PB, mse = f'E2E-phase-budget[{lab}]#s{{s}}', (f'E2E-lam-mse[{lab}]#s{{s}}', f'learned:S3mse[{lab}]#s{{s}}')
        l1 = (f'E2E-lam[{lab}]#s{{s}}', f'learned:S3[{lab}]#s{{s}}')
        add('M4', f'[{lab}] θ+λ（S3，MSE 损失）vs 纯相位（网格调好的 λ）', [(1, *mse, 10), (-1, PB, fs, 10)], seeds)
        add('M4', f'[{lab}] θ+λ（S3，MSE 损失）vs θ+λ（S3，L1 损失）', [(1, *mse, 10), (-1, *l1, 10)], seeds)
        add('M4', f'[{lab}] θ+λ（S3，L1 损失）vs 纯相位（复核第三轮）', [(1, *l1, 10), (-1, PB, fs, 10)], seeds)
        add('M4', f'[{lab}] S3-MSE 的相位 + 网格调好的 λ vs 纯相位（相位是否变化）', [(1, mse[0], fs, 10), (-1, PB, fs, 10)],
            seeds)
    return pd.DataFrame(rows)


def lambda_table_nb07(groups, tuned):
    """M4: learned lambda (L1 vs MSE loss) next to the grid optimum, with the best validation step by LOSS (the
    checkpoint criterion) and by PSNR (the evaluation metric): with the MSE loss both should agree."""
    import pandas as pd
    rows = []
    for g in groups:
        if g['stage'] not in ('S3', 'S3mse'):
            continue
        reg = FIXED_SOLVER[g['track']]
        # reference lambda: the phase-only budget mask for an E2E family, the design itself for a fixed design
        ref = g['designs'][0] if '-fix-' in g['family'] else f'E2E-phase-budget[{g["family"]}]#s{g["seed"]}'
        t = tuned.get(f'{ref}|{reg}|K10', {})
        va = viz.read_jsonl(os.path.join(g['run'], 'val_log.jsonl'))
        kk = [k for k in (va[0] if va else {}) if k.startswith('K')]
        by_loss = min(va, key=lambda r: r[kk[0]]['loss'])['step'] if va and kk else None
        by_psnr = max(va, key=lambda r: r[kk[0]]['psnr'])['step'] if va and kk else None
        rows.append({'family': g['family'], 'seed': g['seed'], 'stage': g['stage'], 'lam_learned': float(g['spec']['lam']),
                     'lam_grid_tuned(val NMSE)': t.get('lam'), 'best_step_by_val_loss': by_loss,
                     'best_step_by_val_psnr': by_psnr})
    return pd.DataFrame(rows)


def plot_fixed_kgen(learned_df, path):
    import matplotlib.pyplot as plt
    d = learned_df[(learned_df.test == 'mixed') & np.isclose(learned_df.noise_factor, 1.0)
                   & learned_df.solver.str.contains(r'learned:S5\[', regex=True)]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for (so, de), g in d.groupby(['solver', 'design']):
        g = g.sort_values('K')
        ax.plot(g.K, g.psnr, 'o-', ms=3, label=f'{de} | {so.replace("learned:", "")}')
    ax.set_xlabel('K (iterations at test time; trained at K = 10)')
    ax.set_ylabel('PSNR (dB), mixed')
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def write_summary_nb07(out_dir, R, groups, runs_root):
    import pandas as pd
    L = ['# Notebook 07 · 第三轮补充（低 NA 光束 + 学习求解器、S3-MSE、M2）结果汇总（自动生成）', '',
         '全部使用物理 `pixel` PSF 引擎；固定设计的求解器链与第三轮 E2E 链的训练流程完全相同（S3→S4a→S4b→S5，每段步数、'
         'warm-up、噪声、λ 学习率、训练数据流都一致）。统计：按体积配对，种子级两级 bootstrap（95% CI）。', '']
    st = pd.DataFrame(E.run_status(runs_root))
    if not st.empty:
        st = st[st.run.str.contains(r'-fix-|_S3mse', regex=True)]
        if not st.empty:
            L += ['## 0. 训练运行状态', '', st.round(3).to_markdown(index=False), '']
    m2 = E.load_json(os.path.join(out_dir, 'm2_replication.json'))
    if m2:
        L += ['## 1. M2：与原始 openPAM 后端逐数值复现（CUDA，真实预训练权重，K = 10）', '',
              pd.DataFrame(m2).to_markdown(index=False), '']
    fx, fxpv = R['fixed']
    lr, lrpv = R['learned']
    pv = pd.concat([fxpv, lrpv], ignore_index=True)
    # best-system table (mixed)
    rows = []
    for g in groups:
        if g.get('eval') != 'full':
            continue
        d = lr[(lr.solver == g['solver']) & (lr.test == 'mixed') & np.isclose(lr.noise_factor, 1.0)
               & (lr.design == g['designs'][0])]
        if d.empty:
            continue
        de = g['designs'][0]
        best = d.loc[d.psnr.idxmax()]
        fs = f'{FIXED_SOLVER[g["track"]]}_tuned'
        f10 = fx[(fx.design == de) & (fx.solver == fs) & (fx.K == 10) & (fx.test == 'mixed')].psnr
        f100 = fx[(fx.design == de) & (fx.solver == 'l1_tuned') & (fx.K == 100) & (fx.test == 'mixed')].psnr
        rows.append({'design': de, 'learned solver': g['solver'].replace('learned:', ''),
                     f'tuned {fs} K10': float(f10.iloc[0]) if len(f10) else float('nan'),
                     'learned K10': float(d[d.K == 10].psnr.iloc[0]) if (d.K == 10).any() else float('nan'),
                     'learned best K': f'{best.psnr:.2f} (K={int(best.K)})',
                     'tuned l1 K100': float(f100.iloc[0]) if len(f100) else float('nan')})
    if rows:
        L += ['## 2. 各设计配学到的求解器（mixed，PSNR dB）', '', pd.DataFrame(rows).round(2).to_markdown(index=False), '']
    d = lr[(lr.K == 10) & np.isclose(lr.noise_factor, 1.0)]
    if not d.empty:
        t = d.pivot_table(index=['solver', 'design'], columns='test', values='psnr').round(2)
        L += ['## 3. 学到的求解器在各形态上的 PSNR（K = 10）', '', t.to_markdown(), '']
    con = nb07_contrasts(pv, groups)
    if not con.empty:
        con.to_csv(os.path.join(out_dir, 'contrasts_nb07.csv'), index=False)
        L += ['## 4. 对照（mixed；种子级两级 bootstrap，单种子时 CI 只反映体积间变化）', '',
              con.round(3)[['item', 'contrast', 'n_seeds', 'mean', 'ci_lo', 'ci_hi', 'per_seed']].to_markdown(index=False), '']
    lt = lambda_table_nb07(groups, R.get('tuned', {}))
    if not lt.empty:
        L += ['## 5. M4：λ（L1 vs MSE 损失 vs 网格最优），以及最佳验证步按损失 / 按 PSNR 是否一致', '',
              lt.round(5).to_markdown(index=False), '']
    par = learned_parameters([g for g in groups if '-fix-' in g['family']])
    if not par.empty:
        cols = [c for c in ['solver', 'stage', 'lam', 'etaL_mean', 'etaL_min', 'etaL_max', 'frac_etaL_at_bound(>1.95)',
                            'beta_min', 'beta_max', 'frac_beta>0.99'] if c in par]
        L += ['## 6. 固定设计学到的求解器参数（η_k·L：FISTA = 1，上界 2）', '', par[cols].round(4).to_markdown(index=False), '']
    d = lr[(lr.test == 'mixed') & np.isclose(lr.noise_factor, 1.0) & lr.solver.str.contains(r'learned:S5\[', regex=True)]
    if not d.empty:
        t = d.pivot_table(index=['solver', 'design'], columns='K', values='psnr').round(2)
        L += ['## 7. 学到的求解器的深度泛化（mixed，K_train = 10）', '', t.to_markdown(), '']
    L += ['## 8. 自动判读', ''] + nb07_verdicts(con, m2)
    path = os.path.join(out_dir, 'summary_nb07.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))
    return path


def nb07_verdicts(con, m2):
    out = []

    def sig(r):
        return '显著 >0' if r.ci_lo > 0 else ('显著 <0' if r.ci_hi < 0 else '不显著')
    if con is not None and not con.empty:
        for key in ('低 NA 光束 + 学到的求解器 vs E2E', '三次相位 + 学到的求解器', 'θ+λ（S3，MSE 损失）vs 纯相位',
                    'θ+λ（S3，MSE 损失）vs θ+λ（S3，L1', '固定 E2E 相位的求解器链'):
            for r in con[con.contrast.str.contains(key, regex=False)].itertuples():
                out.append(f'- {r.contrast}：{r.mean:+.2f} dB [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]（{sig(r)}）')
    for r in (m2 or []):
        if 'error' in r:
            out.append(f'- M2（{r["denoiser"]}）：运行失败：{r["error"]}')
        else:
            out.append(f'- M2（{r["denoiser"]}）：相对 L2 差 {r["rel_l2_diff"]:.2e}，相对最大差 {r["rel_max_diff"]:.2e} → '
                       f'{"与原后端一致" if r["rel_l2_diff"] < 1e-3 else "存在差异，需要检查"}')
    return out or ['（没有可判读的结果）']
