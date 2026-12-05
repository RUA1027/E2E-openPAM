# -*- coding: utf-8 -*-
"""
Tests of the notebook-09 additions: Fig.-4 fibre phantom and fibre FWHM, corrected E2E configuration, engine-agreement
diagnosis, phase-slope measure, per-design caching.
Run:  python -m pytest -q tests            (CPU is fine; sizes are tiny)
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2eopenpam import data, designs, fine, fine2, metrics, optics, pipeline  # noqa: E402


def test_fiber_layers_ground_truth_width():
    gen = data.PhantomGenerator(64, 224, 1.0, 3.0, slab=60)
    v, m = gen('fiber_layers', 2)
    f = m['fibers']
    assert len(f) == 10 and abs(float(v.max()) - 1) < 1e-6
    iz = np.array([x['iz'] for x in f])
    assert iz.min() >= 112 - 58 and iz.max() <= 112 + 58 and len(set(iz)) == 10      # one fibre per depth
    r = metrics.fiber_fwhm(v, f, 1.0, 3.0, half_len_um=20)
    lat = np.array([x['fwhm_lat'] for x in r])
    assert np.all(np.abs(lat - 8.0) < 0.5)                                           # 8-um fibres
    assert all(abs(x['fwhm_ax'] - 8.0) < 1.5 for x in r)                              # axial, 3-um sampling


def test_fiber_fwhm_grows_with_blur_and_saturates_to_nan():
    gen = data.PhantomGenerator(64, 160, 1.0, 3.0, slab=40)
    v, m = gen('fiber_layers', 3)
    k = torch.exp(-torch.arange(-12, 13.0) ** 2 / (2 * 4.0 ** 2))
    k = (k / k.sum()).view(1, 1, 1, -1)
    vb = torch.nn.functional.conv2d(v[:, None], k, padding=(0, 12))
    vb = torch.nn.functional.conv2d(vb, k.transpose(-1, -2), padding=(12, 0))[:, 0]    # lateral Gaussian blur, sigma 4
    w0 = np.nanmedian([x['fwhm_lat'] for x in metrics.fiber_fwhm(v, m['fibers'], half_len_um=20)])
    w1 = np.nanmedian([x['fwhm_lat'] for x in metrics.fiber_fwhm(vb, m['fibers'], half_len_um=20)])
    assert w1 > w0 + 3
    flat = torch.ones_like(v)                                                          # no structure at all
    assert all(math.isnan(x['fwhm_lat']) for x in metrics.fiber_fwhm(flat, m['fibers'], half_len_um=20))


def test_v2_config():
    ecfg = fine.eval_cfg(pipeline.ExpConfig(N=32, dx=1.0, Nz=64, slab=10, sigma_abs=1e-3, val_kind='fine_mixed'))
    c = fine2.v2_config(ecfg, 'cubic', 1, 1e-3)
    assert c.name == 'A_l1-fine2_cubic5.0_s1' and c.init == 'cubic:5.0' and c.M == 192
    assert (c.pupil_resample, c.pupil_fov, c.pupil_norm) == ('pixel', 2, 'actual')        # trained = evaluated engine
    assert (c.K, c.grad_last, c.loss, c.K_eval, c.noise_aug) == (50, 10, 'mse', (100,), (1.0, 1.0))
    assert c.phase_param == 'zernike' and c.learn_phase and not c.learn_lam and c.lr_phase == 0.005
    o = fine2.v2_config(ecfg, 'openpam', 0, 1e-3, steps=7)
    assert o.M == 64 and o.steps == 7 and o.name == 'A_l1-fine2_openpam_s0'
    assert fine2.v2_prefix('flat') == 'A_l1-fine2_gauss' and fine2.v2_ref_design('cubic') == 'EDOF:cubic5'
    inits = fine2.v2_init_designs()
    assert set(inits) == {'init:cubic', 'init:openpam', 'init:flat'} and inits['init:openpam'].shape == (64, 64)
    m = pipeline.build_mask(c, 'cpu')                                                     # cubic base, Zernike residual
    assert torch.allclose(m(), designs.get_design('cubic:5.0', 192) * m.aperture, atol=1e-6)


def test_slope_measure():
    cfg = pipeline.ExpConfig(N=128, dx=1.0)
    u = optics.pupil_grid(192, dtype=torch.float64)[0]
    th = 2 * math.pi * 10.0 * u                                     # 10 waves per pupil radius (tilt)
    smax, s90 = fine2._slope_waves_per_sample(th, cfg, 1)
    radius = 0.2 / 0.532 * 128
    assert abs(smax - 10.0 / radius) < 1e-3 and abs(s90 - smax) < 1e-3


def test_engine_agreement_smooth_vs_steep():
    cfg = pipeline.ExpConfig(N=32, dx=1.0)
    a = fine2.engine_agreement(designs.get_design('gauss', 192), cfg, z_um=(0.0, 30.0))
    assert a['T_train'] > 0.999 and a['cos_min'] > 0.995          # tiny 32-um field: slight wrap differences
    _, _, rho, phi = optics.pupil_grid(192)
    g = torch.Generator().manual_seed(0)
    th = sum(10 * (2 * torch.rand((), generator=g) - 1) * optics.zernike(j, rho, phi) for j in range(4, 37))
    b = fine2.engine_agreement(th, cfg, z_um=(0.0, 30.0))
    assert b['T_train'] < 0.7                         # steep phases go dark in the round-4 training engine


def test_per_design_cache(tmp_path):
    cfg = pipeline.ExpConfig(sigma_abs=1e-3)
    calls = []

    def fn(n, th):
        calls.append(n)
        return [{'design': n, 'v': float(th.sum())}] if n != 'empty' else []
    th = {'a': torch.zeros(4, 4), 'b': torch.ones(4, 4)}
    d1 = fine2.per_design(str(tmp_path), 'x', cfg, th, lambda n: 1, fn)
    d2 = fine2.per_design(str(tmp_path), 'x', cfg, {**th, 'c': torch.ones(4, 4) * 2, 'empty': torch.ones(4, 4)},
                          lambda n: 1, fn)
    assert calls == ['a', 'b', 'c', 'empty'] and len(d1) == 2 and list(d2.design) == ['a', 'b', 'c']
    fine2.per_design(str(tmp_path), 'x', cfg, {'a': th['a']}, lambda n: 2, fn)          # key change -> recomputed
    assert calls[-1] == 'a'


def test_fig4_regions_and_table():
    assert fine2.region_of(-20) == fine2.FIG4_LABELS[0] and fine2.region_of(290) == fine2.FIG4_LABELS[3]
    rows = pd.DataFrame({'design': ['openpam'] * 3 + ['ground_truth'], 'solver': ['l1_tuned'] * 3 + ['-'],
                         'K': [100] * 3 + [0], 'noise_factor': [1.0] * 3 + [0.0], 'z_um': [10, 100, 280, 0],
                         'fwhm_lat': [8.0, 11.0, np.nan, 8.0], 'fwhm_ax': [9.0, 9.0, 9.0, 8.6]})
    t, f = fine2.fig4_table(rows)
    assert t.loc['openpam', fine2.FIG4_LABELS[1]] == 11.0
    assert t.loc['openpam', fine2.FIG4_LABELS[3]] == 2 * fine2.FIBER_HALF_UM and f.loc['openpam', fine2.FIG4_LABELS[3]] == 0
    assert fine2.fig4_table(rows, nf=0.3)[0].empty
    assert len(fine2.PAPER_FIG4['openpam']) == len(fine2.FIG4_LABELS)


def test_fig4_config_keeps_noise_and_changes_cache_signature():
    from e2eopenpam import experiments as E
    ecfg = fine.eval_cfg(pipeline.ExpConfig(N=128, dx=1.0, Nz=256, slab=80, sigma_abs=1.6e-3, val_kind='fine_mixed'))
    f = fine2.fig4_config(ecfg)
    assert (f.slab, f.Nz, f.val_kind, f.sigma_abs) == (100, 320, 'fiber_layers', 1.6e-3)
    th = torch.zeros(4, 4)
    assert E._signature(f, th) != E._signature(ecfg, th)
