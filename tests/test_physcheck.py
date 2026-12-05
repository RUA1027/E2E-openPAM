# -*- coding: utf-8 -*-
"""
Tests of the round-2 PSF engines and EDOF baselines (notebook 05).
Run:  python -m pytest -q tests            (CPU is fine; sizes are tiny)
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2eopenpam import optics, physics, designs, assets, crlb, pipeline, physcheck  # noqa: E402
from e2eopenpam import experiments as E  # noqa: E402

N, Nz, M = 32, 64, 32


def checkerboard(M, amp=math.pi / 2):
    i, j = torch.meshgrid(torch.arange(M), torch.arange(M), indexing='ij')
    ap = (optics.pupil_grid(M)[2] <= 1).float()
    return amp * (((i + j) % 2).float() * 2 - 1) * ap


def psf(**kw):
    return optics.PSFModel(N, Nz, oversample=3, **kw)


def cos_sim(a, b):
    return float((a * b).sum() / (a.norm() * b.norm()))


# ------------------------------------------------------------------------------------------------ engines
def test_fov2_matches_fov1_for_smooth_masks():
    """Folding a 2x larger periodic domain reproduces the default engine for smooth masks (near focus)."""
    for th in [torch.zeros(M, M), designs.get_design('cubic:0.5', M)]:
        g1 = psf()(th)
        g2 = psf(fov=2)(th)
        g3 = psf(fov=2, resample='pixel')(th)
        zf = Nz // 2
        for k in range(zf - 10, zf + 11, 5):
            assert cos_sim(g1[k], g2[k]) > 0.999, (k, cos_sim(g1[k], g2[k]))
            assert cos_sim(g2[k], g3[k]) > 0.98, (k, cos_sim(g2[k], g3[k]))
        s = g2.sum(dim=(-2, -1))
        assert torch.allclose(s, torch.ones_like(s), atol=1e-4)


def test_nominal_norm_counts_resampling_loss():
    th = checkerboard(M)
    p_act, p_nom = psf(), psf(pupil_norm='nominal')
    T = p_nom.transmission(th)
    assert T < 0.2, T                                    # bilinear resampling removes most of the light
    s_act = p_act(th).sum(dim=(-2, -1))
    s_nom = p_nom(th).sum(dim=(-2, -1))
    assert torch.allclose(s_act, torch.ones_like(s_act), atol=1e-4)
    assert torch.allclose(s_nom, torch.full_like(s_nom, T), rtol=1e-3)
    # the physical pixel engine is lossless for any phase-only mask
    p_pix = psf(pupil_norm='nominal', resample='pixel', fov=2)
    assert p_pix.transmission(th) > 0.999
    s_pix = p_pix(th).sum(dim=(-2, -1))
    assert torch.allclose(s_pix, torch.ones_like(s_pix), atol=1e-4)
    # a smooth but steep phase on a COARSE grid is dimmed too (bilinear dips between pixels) ...
    p = psf(pupil_norm='nominal')
    t_coarse = p.transmission(designs.get_design('cubic:0.5', M))
    # ... while the same continuous phase sampled finely is not (how the EDOF baselines are generated)
    t_fine = p.transmission(designs.get_design('cubic:0.5', 4 * M))
    assert t_coarse < 0.99 and t_fine > 0.998, (t_coarse, t_fine)
    # zeroing the phase outside the pupil (as round-1 masks do) adds a rim step that dims the edge ring
    ap = (optics.pupil_grid(4 * M)[2] <= 1).float()
    assert p.transmission(designs.get_design('cubic:0.5', 4 * M) * ap) < t_fine


def test_pixel_engine_sends_checkerboard_light_to_ghost_spots():
    """A +-pi/2 pixel checkerboard has no zero order: its light goes to diffraction orders displaced by
    1 / (2 * pixel pitch in the pupil) = 21.3 um here (42.5 um for the production 64 x 64 mask)."""
    g = psf(resample='pixel', fov=2)(checkerboard(M))[Nz // 2]
    off = 1.0 / (2 * 2 * (0.2 / 0.532) / M)               # um
    period = N * 2.0                                       # periodic lateral field (FFT layout, origin at 0)

    def energy_near(x0, y0, r=6.0):
        pos = torch.arange(N).float() * 2.0
        dx = torch.remainder(pos - x0, period)
        dx = torch.minimum(dx, period - dx)
        dy = torch.remainder(pos - y0, period)
        dy = torch.minimum(dy, period - dy)
        return float((g * ((dy[:, None] ** 2 + dx[None, :] ** 2) <= r * r)).sum() / g.sum())
    centre = energy_near(0.0, 0.0)
    ghosts = sum(energy_near(sx * off, sy * off) for sx in (-1, 1) for sy in (-1, 1))
    assert centre < 0.1, centre
    assert ghosts > 0.5, ghosts


def test_gradient_flows_through_pixel_engine():
    mask = optics.PhaseMask(M, init=torch.zeros(M, M))
    g = psf(resample='pixel', fov=2)(mask())
    loss = (g[Nz // 2 + 5] * torch.linspace(0, 1, N * N).view(N, N)).sum()
    loss.backward()
    assert mask.delta.grad is not None and mask.delta.grad.abs().sum() > 0


# ------------------------------------------------------------------------------------------------ EDOF designs
def test_beam_shaping_designs_are_lossless_and_extend_the_depth_of_field():
    p = psf(pupil_norm='nominal')
    gauss = p(designs.get_design('gauss', M))
    for name in ['na:0.1', 'gbeam:0.5']:
        th = designs.get_design(name, M)
        assert torch.is_complex(th)
        assert p.transmission(th) > 0.999                  # beam shaping is not a loss
        g = p(th)
        s = g.sum(dim=(-2, -1))
        assert torch.allclose(s, torch.ones_like(s), atol=1e-3)
        zf = Nz // 2
        assert float(g[zf].max()) < float(gauss[zf].max())                    # wider focus ...
        assert float(g[zf + 20].max()) > float(gauss[zf + 20].max())          # ... but longer depth of field (60 um)


def test_edof_guards_and_axicon_mapping():
    with pytest.raises(ValueError):
        designs.get_design('cubic:6', 64)                  # 18 waves at the edge alias on a 64 x 64 grid
    with pytest.raises(ValueError):
        designs.get_design('na:0.3', 64)                   # larger than the system NA
    a, b = designs.axicon_coefficients(-120.0, 120.0, 0.25)
    s = 0.532 / 0.2 ** 2
    z = lambda r: s * (2 * b - a / r)
    assert abs(z(0.25) + 120.0) < 1e-6 and abs(z(1.0) - 120.0) < 1e-6
    with pytest.raises(ValueError):
        designs.get_design('cubic:9', 256, fft_radius=48.1)  # fine mask grid, but aliases on the FFT pupil grid
    cfg = pipeline.ExpConfig(device='cpu')
    th = physcheck.edof_designs(cfg, verbose=False)
    assert len(th) == len(physcheck.edof_specs(cfg))      # every default EDOF baseline is valid at D40
    p = optics.PSFModel(cfg.N, 8, oversample=3, pupil_norm='nominal')
    pp = optics.PSFModel(cfg.N, 8, oversample=3, resample='pixel', fov=2)
    for name, t in th.items():
        assert p.transmission(t) > 0.985, name              # continuous plates / beams: ~no resampling loss
        assert pp.transmission(t) > 0.999, name


def test_crlb_runs_on_complex_designs_and_fov2():
    ht = physics.normalize_ht(assets.load_ht_raw())
    z = torch.tensor([-30.0, 0.0, 30.0])
    c1 = crlb.PointFisher(psf(), ht, 3.0, 0.01).crlb(torch.zeros(M, M), z)
    c2 = crlb.PointFisher(psf(fov=2), ht, 3.0, 0.01).crlb(torch.zeros(M, M), z)
    assert torch.isfinite(c2).all()
    assert torch.allclose(c1[:, :2], c2[:, :2], rtol=0.05), (c1, c2)
    c3 = crlb.PointFisher(psf(pupil_norm='nominal'), ht, 3.0, 0.01).crlb(designs.get_design('na:0.1', M), z)
    assert torch.isfinite(c3).all()


# ------------------------------------------------------------------------------------------------ bookkeeping
def test_signature_separates_engines_and_complex_designs():
    cfg = pipeline.ExpConfig(device='cpu', sigma_abs=1e-3)
    th = designs.get_design('na:0.1', M)
    s0 = E._signature(cfg, th)
    assert s0 != E._signature(cfg, designs.get_design('gbeam:0.5', M))
    assert s0 != E._signature(cfg.replace(pupil_norm='nominal'), th)
    real = torch.zeros(M, M)
    assert '|eng' not in E._signature(cfg, real)           # round-1 caches stay valid


def test_psf_stats_and_optics_table():
    cfg = pipeline.ExpConfig(device='cpu', N=N, Nz=Nz, M=M, slab=10)
    p = optics.PSFModel(N, Nz, oversample=3, pupil_norm='nominal')
    st = physcheck.psf_stats(p(torch.zeros(M, M)), cfg)
    assert abs(st['T_slab_mean'] - 1) < 1e-4 and st['ee10um'] > 0.8
    st2 = physcheck.psf_stats(p(checkerboard(M)), cfg)
    assert abs(st2['T_slab_mean'] - p.transmission(checkerboard(M))) < 1e-3
    df = physcheck.optics_table(cfg, torch.device('cpu'), {'gauss': torch.zeros(M, M), 'cb': checkerboard(M)})
    assert set(df.engine) == set(physcheck.ENGINES) and len(df) == 6
