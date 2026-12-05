# -*- coding: utf-8 -*-
"""
Tests of the notebook-08 additions (lateral-resolution-sensitive setting, dx = 1 um): fine phantoms, the optical
PSF width / MTF analysis against closed-form optics, depth bands, resolution tables, cache keys.
Run:  python -m pytest -q tests            (CPU is fine; sizes are tiny)
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2eopenpam import data, designs, fine, pipeline  # noqa: E402
from e2eopenpam import experiments as E  # noqa: E402


def psf_cfg(N=32, **kw):
    return pipeline.ExpConfig(device='cpu', N=N, dx=1.0, Nz=64, slab=16, pupil_resample='pixel', pupil_fov=2,
                              sigma_abs=0.01, **kw)


def test_fine_phantom_kinds():
    gen = data.PhantomGenerator(48, 96, 1.0, 3.0, slab=24)
    for k in ('capillaries', 'fine_beads', 'fine_mixed', 'fine_bead_grid', 'fine_lateral_pairs'):
        v, meta = gen(k, 3)
        assert v.shape == (96, 48, 48) and abs(float(v.max()) - 1) < 1e-6, k
        assert torch.equal(v, gen(k, 3)[0]), k                                # deterministic
    _, m = gen('fine_lateral_pairs', 1)
    assert {p['sep_um'] for p in m['pairs']} <= {2.0, 3.0, 4.0, 5.0, 6.0, 8.0}
    assert all(p['ix2'] - p['ix1'] >= 2 for p in m['pairs'])


def test_stratified_depths_fill_every_bin():
    gen = data.PhantomGenerator(120, 256, 1.0, 3.0, slab=80)
    _, m = gen('fine_bead_grid', 5)
    iz = np.array([b['iz'] for b in m['beads']])
    assert len(iz) == 36 and iz.min() >= 128 - 78 and iz.max() <= 128 + 78
    counts = np.histogram(iz, bins=3, range=(128 - 78, 128 + 78 + 1))[0]
    assert counts.max() - counts.min() <= 1                                # evenly spread over the slab


def test_old_kinds_unchanged_by_the_new_options():
    """The round 1-3 phantoms must be bit-identical (training streams / test sets are reused across rounds)."""
    gen = data.PhantomGenerator(32, 64, 2.0, 3.0, slab=10)
    v, m = gen('bead_grid', 7)
    g = torch.Generator().manual_seed(7 * 1_000_003 + __import__('zlib').crc32(b'bead_grid') % 1_000_003)
    lo, hi = gen.z_focus - gen.slab + 2, gen.z_focus + gen.slab - 2
    ref = [round(lo + (hi - lo) * torch.rand((), generator=g).item()) for _ in range(len(m['beads']))]
    assert [b['iz'] for b in m['beads']] == ref


def test_piecewise_tube_rendering_matches_single_box():
    gen = data.PhantomGenerator(48, 64, 1.0, 3.0, slab=16)
    g = torch.Generator().manual_seed(0)
    pts = gen._curve(g, [96.0, 24.0, 24.0], 0.3, 0.1, 90.0)
    rad = torch.full((pts.shape[0],), 1.5)
    a, b = torch.zeros(64, 48, 48), torch.zeros(64, 48, 48)
    gen._render_tube(a, pts, rad, 0.8)
    gen._render_tube(b, pts, rad, 0.8, piece=16)
    inside = a > 0.4
    assert inside.sum() > 50
    # identical inside the tube up to the float rounding of torch.cdist (matrix-multiply distance formula, ~1e-4)
    assert torch.allclose(a[inside], b[inside], atol=1e-3)
    assert float((a - b).abs().max()) <= 0.02 * 0.8 + 1e-6                # only the faint tail is cut


@torch.no_grad()
def test_focal_fwhm_is_diffraction_limited():
    cfg = psf_cfg(32)
    rows, xz = fine.psf_depth_profile(cfg, 'cpu', designs.get_design('gauss', 64), z_um=(0.0,))
    theory = 0.514 * cfg.wavelength / cfg.NA                              # Airy intensity FWHM = 1.37 um
    r = rows[0]
    assert abs(r['fwhm_x'] - theory) / theory < 0.06, r
    assert abs(r['d_main'] - theory) / theory < 0.08, r
    assert abs(r['fwhm_x'] - r['fwhm_y']) < 0.05
    assert r['peak_shift_um'] < 1e-6 and xz.shape[0] == 1


@torch.no_grad()
def test_defocused_spot_follows_geometric_optics():
    cfg = psf_cfg(64)
    z = 100.0
    rows, _ = fine.psf_depth_profile(cfg, 'cpu', designs.get_design('gauss', 64), z_um=(0.0, 45.0, z))
    R = z * cfg.NA / math.sqrt(1 - cfg.NA ** 2)                          # geometric blur radius of the cone
    ee50 = 2 * R / math.sqrt(2)                                          # uniform disc: 50 % inside R / sqrt(2)
    assert abs(rows[2]['ee50_d'] - ee50) / ee50 < 0.15, rows[2]
    assert rows[1]['ee50_d'] > 3 * rows[0]['ee50_d']                       # OR-PAM degrades fast with defocus
    assert rows[2]['peak'] < 0.05 * rows[0]['peak']


@torch.no_grad()
def test_mtf_cutoff_of_a_low_na_beam():
    cfg = psf_cfg(32)
    beam = designs.get_design('na:0.1', 256)                              # cutoff period lambda / (2 NA) = 2.66 um
    rb, _ = fine.psf_depth_profile(cfg, 'cpu', beam, z_um=(0.0,))
    rg, _ = fine.psf_depth_profile(cfg, 'cpu', designs.get_design('gauss', 64), z_um=(0.0,))
    assert rb[0]['mtf_2um'] < 1e-3 and rg[0]['mtf_2um'] > 0.05
    assert rb[0]['mtf_8um'] > 0.1
    assert rb[0]['d_main'] > 1.8 * rg[0]['d_main']                        # FWHM scales with 1 / NA


def test_lateral_dof_and_reports():
    z = np.arange(-20, 21, 5.0)
    d = pd.DataFrame({'design': 'a', 'z_um': z, 'd_main': 1 + np.abs(z) / 10, 'e_main': 0.4, 'ee50_d': 2.0,
                      'mtf_3um': 0.3, 'mtf_2um': 0.1, 'peak': 0.01})
    d = pd.concat([d, d.assign(design='b', d_main=np.where(np.abs(z) == 20, 1.0, 9.0)),
                   d.assign(design='gauss', d_main=1.0, e_main=np.where(z == 0, 0.4, 0.02))])   # weak Fresnel spots
    t = fine.lateral_dof(d, 1.0, factors=(2.0,))
    a, b = t.set_index('design').loc['a'], t.set_index('design').loc['b']
    assert a.dof_contig_um == 25 and a.contig_from_um == -10 and a.contig_to_um == 10   # |z| <= 10: 5 samples
    assert b.dof_total_um == 10 and b.dof_contig_um == 5                   # two isolated dips are not a DOF
    assert fine.focal_width(d, 'a') == 1.0
    dt = fine.dof_table(d).set_index(['design', 'definition', 'factor']).dof_contig_um
    assert dt[('gauss', 'width-only', 2.0)] == 45 and dt[('gauss', 'strict', 2.0)] == 5      # energy guard
    assert dt[('a', 'strict', 2.0)] == 25
    rep = fine.psf_report(d, depths=(0, 20))
    assert set(rep['|z| um']) == {0, 20}


def test_depth_bands_partition_the_roi():
    cfg = pipeline.ExpConfig(N=16, dx=1.0, Nz=256, slab=80, dz=3.0)
    bands = fine.band_slices(cfg)
    z0, z1 = pipeline.roi(cfg)
    allidx = torch.cat(bands).sort().values
    assert torch.equal(allidx, torch.arange(z0, z1))                     # disjoint and complete
    assert fine.band_of(-79) == fine.BAND_LABELS[0] and fine.band_of(200) == fine.BAND_LABELS[2]


def test_bead_and_pair_tables():
    beads = pd.DataFrame({'design': ['x'] * 4 + ['ground_truth'], 'solver': ['l1_tuned'] * 4 + ['-'],
                          'K': [100] * 4 + [0], 'noise_factor': [1.0] * 4 + [0.0], 'z_um': [0, 10, 200, 210, 0],
                          'fwhm_x': [2.0, 2.2, np.nan, np.nan, 1.0]})
    beads = pd.concat([beads, beads.iloc[:4].assign(noise_factor=0.1, fwhm_x=1.5)], ignore_index=True)
    med, frac = fine.bead_table(beads)
    assert med.loc['x', fine.BAND_LABELS[0]] == 2.1 and med.loc['x', fine.BAND_LABELS[2]] == 2 * fine.BEAD_WIN
    assert frac.loc['x', fine.BAND_LABELS[2]] == 0
    assert fine.bead_table(beads, nf=0.1)[0].loc['x', fine.BAND_LABELS[2]] == 1.5      # the bright-bead SNR
    pairs = pd.DataFrame({'design': 'x', 'solver': 'l1_tuned', 'K': 100, 'z_um': 0.0,
                          'sep_um': [2, 3, 4, 8, 8], 'resolved': [True, False, True, True, True]})
    _, lim = fine.pair_table(pairs)
    assert lim.loc['x', fine.BAND_LABELS[0]] == 4                          # 3 um fails -> limit 4 um
    assert fine.pair_table(pairs, 'ffdnet_tuned', 10)[1].empty            # solver not evaluated -> empty, no error
    assert fine.bead_table(beads, 'fwhm_x', 'ffdnet_tuned', 10)[0].empty


def test_edof_selection_and_finalists():
    grid = lambda v: {'grid': [{'nmse': v}, {'nmse': v + 1}]}
    tuned = {'EDOF:cubic2|l1|K10': grid(0.3), 'EDOF:cubic5|l1|K10': grid(0.2), 'EDOF:axicon240/0.25|l1|K10': grid(0.4),
             'EDOF:NA0.075|l1|K10': grid(0.1), 'EDOF:gbeam0.35|l1|K10': grid(0.15)}
    sel = fine.select_edof(tuned, [k.split('|')[0] for k in tuned])
    assert sel == {'cubic': 'EDOF:cubic5', 'axicon': 'EDOF:axicon240/0.25', 'beam': 'EDOF:NA0.075'}
    cands = {n: torch.zeros(4, 4) for n in ['gauss', 'ORPAM-gbeam1', 'openpam', 'EDOF:cubic2', 'EDOF:cubic5',
                                            'EDOF:axicon240/0.25', 'EDOF:NA0.075', 'EDOF:gbeam0.35',
                                            'E2E-fine[A-zern]#s0', 'E2E-coarse[A-zern]']}
    fin = fine.finalists(cands, sel)
    assert 'EDOF:cubic2' not in fin and {'EDOF:cubic5', 'EDOF:NA0.075', 'EDOF:gbeam0.35', 'E2E-fine[A-zern]#s0'} <= set(fin)
    assert fine.is_reference('EDOF:NA0.075') and not fine.is_reference('ORPAM-gbeam1')
    assert fine.design_order(list(fin))[-1].startswith('EDOF:')           # references last


def test_cache_keys_of_rounds_1to3_unchanged():
    c = pipeline.ExpConfig(sigma_abs=1e-3)
    assert '|dx' not in E._signature(c, torch.zeros(4, 4))
    f = c.replace(dx=1.0, N=128, val_kind='fine_mixed')
    assert E._signature(f, torch.zeros(4, 4)).endswith('|dx1|valfine_mixed')
