# -*- coding: utf-8 -*-
"""
Tests of the round-3 additions (notebook 06): lateral resolution target, step-0 best checkpoint, seed-level linear
contrasts, masks on non-default grids, progressive-chain configuration.
Run:  python -m pytest -q tests            (CPU is fine; sizes are tiny)
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2eopenpam import data, designs, evaluate, metrics, optics, pipeline, stage345, train  # noqa: E402
from e2eopenpam import experiments as E  # noqa: E402


def tiny_cfg(tmp, **kw):
    return pipeline.ExpConfig(out_root=str(tmp), device='cpu', N=16, Nz=128, slab=8, M=16, K=2, batch=1, n_val=2,
                              K_eval=(2,), sigma_abs=0.01, amp=False, eval_every=2, ckpt_every=2, log_every=1,
                              warmup=1, **kw)


# ------------------------------------------------------------------------------------------------ lateral pairs
def test_lateral_pairs_target_and_metric():
    gen = data.PhantomGenerator(32, 64, slab=12)
    x, meta = gen('lateral_pairs', 3)
    assert torch.equal(x, gen('lateral_pairs', 3)[0])                       # deterministic
    pairs = meta['pairs']
    assert len(pairs) == 8 and {p['sep_um'] for p in pairs} <= {4.0, 6.0, 8.0, 10.0, 12.0, 16.0}
    for p in pairs:                                                         # both beads on voxel centres, unit peak
        assert abs(float(x[p['iz'], p['iy'], p['ix1']]) - 1) < 1e-6 and abs(float(x[p['iz'], p['iy'], p['ix2']]) - 1) < 1e-6
    r = metrics.lateral_pair_resolved(x, pairs)
    assert all(v['resolved'] for v in r)                                    # the ground truth resolves every pair
    # strong lateral blur: close pairs merge, the widest ones stay resolved
    k = torch.exp(-torch.arange(-6, 7).float() ** 2 / (2 * 2.0 ** 2))
    xb = torch.nn.functional.conv1d(x.reshape(-1, 1, 32), (k / k.sum()).view(1, 1, -1), padding=6).reshape(x.shape)
    rb = metrics.lateral_pair_resolved(xb, pairs)
    by = {}
    for p, v in zip(pairs, rb):
        by.setdefault(p['sep_um'], []).append(v['resolved'])
    assert not any(by.get(4.0, [False])) and all(by.get(16.0, [True]))


# ------------------------------------------------------------------------------------------------ training
def test_train_keeps_initial_state_as_best(tmp_path):
    """A stage whose updates only make things worse must hand its INITIAL state on (round-1 S3 bug)."""
    cfg = tiny_cfg(tmp_path, name='bad_lr', init='openpam', steps=2, lr_phase=50.0)
    rd = train.train(cfg, verbose=False)
    va = [r for r in __import__('e2eopenpam.viz', fromlist=['read_jsonl']).read_jsonl(os.path.join(rd, 'val_log.jsonl'))]
    l0 = va[0]['K2']['loss']
    ck = torch.load(os.path.join(rd, 'ckpt_best.pt'), map_location='cpu')
    assert ck['best'] <= l0 + 1e-12
    assert ck['best'] == min(r['K2']['loss'] for r in va)
    if va[-1]['K2']['loss'] > l0:
        assert ck['step'] == 0


def test_chain_and_solver_only_configs(tmp_path):
    cfg2 = stage345.stage2_phys_config(tiny_cfg(tmp_path), 'A_l1', 'zern', 0, 8e-3)
    assert cfg2.name == 'A_l1-zern_gauss_s0' and cfg2.phase_param == 'zernike' and cfg2.M == 192
    cfg2.save()
    chain = stage345.chain_configs(cfg2.run_dir())
    names = [c.name.rsplit('_', 1)[-1] for c in chain]
    assert names == ['S3', 'S4a', 'S4b', 'S5', 'C1', 'C2', 'C3', 'S2cont']
    assert all(c.noise_aug == (1.0, 1.0) and c.lr_lam == stage345.LR_LAM for c in chain)
    assert chain[0].init_from == cfg2.run_dir() and chain[1].init_from == chain[0].run_dir()
    assert chain[3].learn_lam and chain[3].learn_eta and chain[3].learn_beta and not chain[4].learn_lam
    so = stage345.solver_only_config(tiny_cfg(tmp_path), 'B_ffdnet', 2.5e-3, 1)
    assert so.name == 'B_ffdnet-phys_solveronly_s1' and so.pupil_resample == 'pixel' and so.pupil_fov == 2
    assert not so.learn_phase and so.learn_lam and so.learn_eta and so.learn_beta and so.reg == 'ffdnet'
    for k in (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2):                              # round-1 grid points are kept
        assert any(abs(g - k) / k < 1e-3 for g in stage345.GRIDS_FINE['l1'])
    assert min(stage345.GRIDS_FINE['ffdnet']) < 1e-3                          # round 1 hit the 1e-3 boundary


# ------------------------------------------------------------------------------------------------ statistics
def test_linear_contrast_recovers_known_effects():
    rng = np.random.default_rng(0)
    rows = []
    a, b, c = 1.0, 0.5, 0.25                                                  # phase, solver, interaction effects
    for s in (0, 1, 2):
        base = 30 + rng.normal(0, 1, 12)
        for phase in (0, 1):
            for solver in (0, 1):
                d = f'E2E[x]#s{s}' if phase else 'openpam'
                so = f'learned[x]#s{s}' if solver else 'fixed'
                for v in range(12):
                    rows.append({'design': d, 'solver': so, 'K': 10, 'test': 'mixed', 'noise_factor': 1.0,
                                 'volume': v, 'psnr': base[v] + a * phase + b * solver + c * phase * solver})
    pv = pd.DataFrame(rows)
    r = stage345.linear_contrast(pv, [(1, 'E2E[x]#s{s}', 'fixed', 10), (-1, 'openpam', 'fixed', 10)], [0, 1, 2])
    assert abs(r['mean'] - a) < 1e-9 and r['n_seeds'] == 3 and r['ci_lo'] <= a <= r['ci_hi']
    dd = [(1, 'E2E[x]#s{s}', 'learned[x]#s{s}', 10), (-1, 'openpam', 'learned[x]#s{s}', 10),
          (-1, 'E2E[x]#s{s}', 'fixed', 10), (1, 'openpam', 'fixed', 10)]
    assert abs(stage345.linear_contrast(pv, dd, [0, 1, 2])['mean'] - c) < 1e-9
    assert stage345.linear_contrast(pv, [(1, 'missing', 'fixed', 10)], [0]) is None


# ------------------------------------------------------------------------------------------------ any-grid masks
def test_phase_drift_and_robustness_on_other_mask_grids(tmp_path):
    th = designs.get_design('cubic:1', 192)
    assert E.phase_drift(th, 'gauss') > 0.1                                  # 192 x 192 mask vs flat init
    cfg = tiny_cfg(tmp_path)
    ts = evaluate.TestSet(cfg, torch.device('cpu'), 'mixed', 1)
    rows = evaluate.robustness_suite(cfg, torch.device('cpu'), {'big': designs.get_design('cubic:1', 48),
                                                                'beam': designs.get_design('gbeam:0.5', 40)},
                                     lambda d: {'reg': 'l1', 'lam': 5e-3}, 2, ts, verbose=False, n_err_seeds=1,
                                     perturbations=[('nominal', {}), ('phase_err_0.2rad', {'phase_rms': 0.2}),
                                                    ('quant_4lv', {'quant': 4})])
    assert len(rows) == 6 and all(math.isfinite(r['psnr']) for r in rows)
