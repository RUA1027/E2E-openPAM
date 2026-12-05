# -*- coding: utf-8 -*-
"""
Tests of the notebook-07 additions: fixed shaped-beam pupils in training, fixed-design solver chains, S3 with the MSE
loss, notebook-07 contrasts.
Run:  python -m pytest -q tests            (CPU is fine; sizes are tiny)
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2eopenpam import designs, optics, pipeline, stage345, train  # noqa: E402
from e2eopenpam import experiments as E  # noqa: E402


def tiny_cfg(tmp, **kw):
    return pipeline.ExpConfig(out_root=str(tmp), device='cpu', N=16, Nz=128, slab=8, M=16, K=2, batch=1, n_val=2,
                              K_eval=(2,), sigma_abs=0.01, amp=False, eval_every=2, ckpt_every=2, log_every=1,
                              warmup=1, **kw)


def test_phase_mask_keeps_a_complex_beam():
    beam = designs.get_design('gbeam:0.35', 32)
    m = optics.PhaseMask(32, init=beam)
    ap = m.aperture
    out = m()
    assert torch.is_complex(out)
    assert torch.allclose(out.abs(), beam.abs() * ap, atol=1e-6)            # amplitude kept (round 3 dropped it)
    with torch.no_grad():
        m.delta.fill_(0.3)
    assert torch.allclose(m(), beam * torch.exp(torch.tensor(0.3j)) * ap, atol=1e-6)


def test_fixed_chain_s3mse_configs(tmp_path):
    base = tiny_cfg(tmp_path)
    chain = stage345.fixed_chain_configs(base, 'A_l1', 'gbeam035', 'gbeam:0.35', 512, 1.1e-2)
    assert [c.name for c in chain] == [f'A_l1-fix-gbeam035_s0_{t}' for t in ('S3', 'S4a', 'S4b', 'S5')]
    assert all(not c.learn_phase and c.init == 'gbeam:0.35' and c.M == 512 and c.noise_aug == (1.0, 1.0)
               and c.pupil_resample == 'pixel' and c.pupil_fov == 2 and c.steps == 500 for c in chain)
    assert chain[0].init_from is None and chain[2].init_from == chain[1].run_dir()
    assert [(c.learn_lam, c.learn_eta, c.learn_beta) for c in chain] == [(True, False, False), (True, True, False),
                                                                         (True, True, True), (True, True, True)]
    assert stage345.fixed_chain_configs(base, 'B_ffdnet', 'gbeam035', 'gbeam:0.35', 512, 1e-2)[0].steps == 200
    cfg2 = stage345.stage2_phys_config(base, 'A_l1', 'zern', 1, 8e-3)
    cfg2.save()
    c = stage345.s3mse_config(cfg2.run_dir())
    assert c.name == 'A_l1-zern_gauss_s1_S3mse' and c.loss == 'mse' and c.init_from == cfg2.run_dir()
    assert c.learn_lam and not c.learn_eta and c.noise_aug == (1.0, 1.0)
    assert train._stage_index(c.name) == train._stage_index(cfg2.name + '_S3') == 1    # same data stream as S3


def test_fixed_beam_chain_trains_and_reloads(tmp_path):
    base = tiny_cfg(tmp_path)
    short = dict(steps=2, eval_every=2, ckpt_every=2, n_val=2, batch=1, warmup=1, K=2, K_eval=(2,))
    chain = [c.replace(**short) for c in stage345.fixed_chain_configs(base, 'A_l1', 'gbeam035', 'gbeam:0.35', 32, 8e-3)]
    for c in chain[:2]:                                                     # S3 (lambda), S4a (+eta) from S3
        train.train(c, verbose=False)
        assert E.is_done(c.run_dir())
    th, sp, cfg = E.learned_design(chain[1].run_dir())
    assert torch.is_complex(th) and th.shape == (32, 32) and 'eta' in sp
    assert torch.allclose(th.abs(), designs.get_design('gbeam:0.35', 32).abs() * optics.PhaseMask(32).aperture,
                          atol=1e-6)                                          # the beam itself was never changed


def test_nb07_contrasts_use_track_specific_fixed_names():
    rows = []
    for d, so, val in [('fix:gbeam035', 'learned:S5[A-fix-gbeam035]#s0', 31.0),
                       ('fix:e2ezern-A', 'learned:S5[A-fix-e2ezern]#s0', 30.0),
                       ('fix:gbeam035', 'l1_tuned', 29.0), ('fix:e2ezern-A', 'l1_tuned', 28.0)]:
        for K in (10, 15, 20):
            for v in range(4):
                rows.append({'design': d, 'solver': so, 'K': K, 'test': 'mixed', 'noise_factor': 1.0, 'volume': v,
                             'psnr': val + 0.01 * v})
    groups = [{'solver': 'learned:S5[A-fix-gbeam035]#s0', 'family': 'A-fix-gbeam035', 'stage': 'S5', 'seed': 0},
              {'solver': 'learned:S5[A-fix-e2ezern]#s0', 'family': 'A-fix-e2ezern', 'stage': 'S5', 'seed': 0}]
    con = stage345.nb07_contrasts(pd.DataFrame(rows), groups)
    beam_vs_e2e = con[con.contrast.str.contains('低 NA 光束 + 学到的求解器 vs E2E', regex=False)
                      & con.contrast.str.contains('K=10', regex=False)]
    assert len(beam_vs_e2e) == 1 and abs(beam_vs_e2e['mean'].iloc[0] - 1.0) < 1e-9
    solver_gain = con[con.contrast.str.contains('gbeam035：学到的求解器', regex=False)]
    assert abs(solver_gain['mean'].iloc[0] - 2.0) < 1e-9
