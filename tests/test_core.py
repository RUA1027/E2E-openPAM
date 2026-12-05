# -*- coding: utf-8 -*-
"""
Gradient-debugging checklist of the research plan (section 36), as executable tests.
Run:  python -m pytest -q tests            (CPU is fine; sizes are tiny)
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2eopenpam import optics, physics, solvers, denoisers, data, metrics, assets, designs  # noqa: E402

torch.manual_seed(0)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def small_setup(N=32, Nz=64, M=32, dtype=torch.float32):
    ht = physics.normalize_ht(assets.load_ht_raw())
    psf = optics.PSFModel(N, Nz, oversample=3).to(DEV)
    mask = optics.PhaseMask(M, init=optics.mask_fractional_vortex(M, 1.5)).to(DEV)
    op = physics.OpenPAMOperator(ht, Nz, N, DEV)
    return ht, psf, mask, op


# ------------------------------------------------------------------------------------------------ optics
def test_psf_energy_conservation_any_phase():
    _, psf, _, _ = small_setup()
    for init in [optics.mask_flat(32), optics.mask_fractional_vortex(32, 2.3), 5 * torch.randn(32, 32)]:
        g = psf(init.to(DEV))
        s = g.sum(dim=(-2, -1))
        assert torch.allclose(s, torch.ones_like(s), atol=1e-4), s


def test_psf_invariant_to_2pi_representation():
    """exp(i theta) is 2*pi periodic: wrapping, adding 2*pi*k fields or quantising in R vs after wrapping must not
    change the PSF (the pupil is resampled as a complex field)."""
    _, psf, _, _ = small_setup()
    th = designs.get_design('openpam', 32).to(DEV)
    g0 = psf(th)
    k = torch.randint(-3, 4, th.shape, generator=torch.Generator().manual_seed(0)).float().to(DEV)
    for alt in [optics.wrap_phase(th), th + 2 * math.pi * k]:
        g1 = psf(alt)
        assert float((g1 - g0).norm() / g0.norm()) < 1e-4


def test_clear_pupil_matches_airy_fwhm():
    # point-sampled MFT focus of a clear pupil: FWHM ~ 0.514 lambda / NA
    lam, NA = 0.532, 0.2
    g = optics.psf_mft_point(torch.zeros(96, 96), torch.tensor([0.0]), 81, lam, NA, dx_um=0.1, center=40)
    prof = g[0, 40]
    fw = metrics.fwhm_1d(prof, 0.1)
    assert abs(fw - 0.5145 * lam / NA) / (0.5145 * lam / NA) < 0.03, fw


def test_phase_to_psf_gradient_nonzero():
    _, psf, mask, _ = small_setup()
    g = psf(mask())
    loss = (g[10] * torch.linspace(0, 1, g[10].numel(), device=DEV).view_as(g[10])).sum()
    loss.backward()
    assert mask.delta.grad is not None and mask.delta.grad.abs().sum() > 0


def test_gl_double_helix_rotates_two_lobes():
    """Analytic GL double-helix mask: two dominant lobes whose axis rotates monotonically with defocus."""
    import numpy as np
    with pytest.raises(ValueError):
        optics.mask_double_helix_gl(32, modes=((1, 1), (3, 5)))          # n < |m| is not a valid GL mode
    th = optics.mask_double_helix_gl(64)
    z = torch.tensor([-90.0, -60.0, -30.0, 30.0, 60.0, 90.0])
    g = optics.psf_mft_point(th, z, 48, dx_um=1.0, center=23.5).numpy()
    yy, xx = np.mgrid[:48, :48] - 23.5
    phi = np.arctan2(yy, xx)
    w = g * (((xx ** 2 + yy ** 2) < 144)[None])
    c2 = np.abs((w * np.exp(2j * phi)).sum((1, 2))) / w.sum((1, 2))
    c4 = np.abs((w * np.exp(4j * phi)).sum((1, 2))) / w.sum((1, 2))
    ang = 0.5 * np.degrees(np.angle((w * np.exp(2j * phi)).sum((1, 2))))
    assert np.all(c2 > c4), (c2, c4)
    assert ang[0] < ang[1] < ang[2] and ang[3] < ang[4] < ang[5], ang      # monotonic on each side of focus


def test_zernike_orthonormality():
    _, _, rho, phi = optics.pupil_grid(256, dtype=torch.float64)
    Z = torch.stack([optics.zernike(j, rho, phi) for j in range(1, 16)])
    msk = rho <= 1
    G = (Z[:, msk] @ Z[:, msk].T) / msk.sum()
    assert torch.allclose(G, torch.eye(15, dtype=G.dtype), atol=3e-2), G.diag()


# ------------------------------------------------------------------------------------------------ operator
def test_adjoint():
    _, psf, mask, op = small_setup()
    op.set_psf(psf(mask()).detach())
    x = torch.randn(2, op.Nz, op.N, op.N, device=DEV, dtype=torch.float32)
    y = torch.randn(2, op.Nz, op.N, op.N, device=DEV, dtype=torch.float32)
    lhs = torch.sum(op.A(x) * y).double()
    rhs = torch.sum(x * op.At(y)).double()
    rel = abs(lhs - rhs) / abs(lhs)
    assert rel < 1e-5, float(rel)


def test_lipschitz_phase_independent_and_matches_power_iteration():
    _, psf, _, op = small_setup()
    Ls = []
    for init in [optics.mask_flat(32), optics.mask_fractional_vortex(32, 1.5), 3 * torch.randn(32, 32)]:
        op.set_psf(psf(init.to(DEV)))
        Ls.append(op.lipschitz())
        pi = physics.power_iteration(op, (1, op.Nz, op.N, op.N), iters=300, tol=1e-9, device=DEV,
                                     generator=torch.Generator(device=DEV).manual_seed(0))
        assert pi <= Ls[-1] * (1 + 1e-4) and pi > 0.97 * Ls[-1], (pi, Ls[-1])
    assert max(Ls) - min(Ls) < 1e-4 * max(Ls), Ls


def test_singular_values_match_operator_norm():
    _, psf, mask, op = small_setup(N=16, Nz=32)
    op.set_psf(psf(mask()).detach())
    s = op.singular_values()
    assert abs(float(s.max()) ** 2 - op.lipschitz()) < 1e-4 * op.lipschitz()


def test_original_openpam_operator_equivalence():
    """Our operator == openPAM_Forward_FFT / openPAM_Adjoint_FFT (CUDA-only code run on CPU via text patch)."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'openPAM-main')
    path = os.path.join(root, 'openPAM_Operators.py')
    if not os.path.exists(path):
        pytest.skip('original openPAM repo not found next to E2E_openPAM')
    src = open(path, encoding='utf-8').read().replace(".cuda()", "").replace("device = 'cuda'", "device = 'cpu'")
    ns = {}
    exec(compile(src, path, 'exec'), ns)
    W, N, Nz = 12, 40, 160          # original requires Nz >= ~2*max(argmax, len-argmax) of h(t)
    psf_win = torch.rand(Nz, W, W)
    psf_win = psf_win / psf_win.sum(dim=(1, 2), keepdim=True)
    ht = physics.normalize_ht(assets.load_ht_raw())
    x = torch.randn(N, N, Nz)
    y_ref = ns['openPAM_Forward_FFT'](x, psf_win.permute(1, 2, 0), ht.view(1, -1))
    at_ref = ns['openPAM_Adjoint_FFT'](x, psf_win.permute(1, 2, 0), ht.view(1, -1))
    op = physics.OpenPAMOperator(ht, Nz, N, 'cpu').set_psf_window(psf_win)
    y = op.A(x.permute(2, 0, 1)[None])[0].permute(1, 2, 0)
    at = op.At(x.permute(2, 0, 1)[None])[0].permute(1, 2, 0)
    assert torch.allclose(y, y_ref, atol=1e-5 * y_ref.abs().max()), (y - y_ref).abs().max()
    assert torch.allclose(at, at_ref, atol=1e-5 * at_ref.abs().max()), (at - at_ref).abs().max()


def _load_original_solver(denoiser_net):
    """Original openPAM Solver_FISTA_PnP.py, patched textually to run on CPU and to use `denoiser_net`
    (the same network instance as ours) instead of loading weights from ./model_zoo."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'openPAM-main')
    path = os.path.join(root, 'Solver_FISTA_PnP.py')
    if not os.path.exists(path):
        pytest.skip('original openPAM repo not found next to E2E_openPAM')
    src = open(path, encoding='utf-8').read()
    src = (src.replace('import kornia.filters as kf', '')                       # imported but unused
              .replace('from vision_networks import *', '')
              .replace('from utils_module import pad2modulo', '')
              .replace('from utils_module import numpy2cuda, cuda2numpy', '')
              .replace('.cuda()', '').replace("device = 'cuda'", "device = 'cpu'")
              .replace('torch.cuda.empty_cache()', 'pass'))
    ns = {'load_model': lambda: denoiser_net, 'load_model_DRUNet': lambda: denoiser_net,
          'load_model_Restormer': lambda: denoiser_net}
    exec(compile(src, path, 'exec'), ns)
    return ns


@pytest.mark.parametrize('name', ['ffdnet', 'drunet'])
def test_original_pnp_fista_numerical_equivalence(name):
    """Fixed-parameter UnrolledFISTA == openPAM's Solver_PnP_FISTA (same PSF, h, lambda=5e-3, x0 = b, step 1/L,
    same denoiser instance incl. min-max normalisation and the 3e-3 soft threshold)."""
    torch.manual_seed(0)
    den = denoisers.FrozenDenoiser(name, weights=None, allow_random=True, chunk=1000, amp=False)
    ns = _load_original_solver(den.net)
    N, Nz, K = 48, 32, 5           # A, At are passed in, so the original Nz >= ~150 constraint does not apply
    psf_win = assets.load_provided_stack('dh')[100 - Nz // 2:100 + Nz // 2]
    ht = physics.normalize_ht(assets.load_ht_raw())
    x = data.PhantomGenerator(N, Nz, slab=8)('mixed', 3)[0]
    op = physics.OpenPAMOperator(ht, Nz, N, 'cpu').set_psf_window(psf_win)
    b = op.A(x[None])[0]
    b = b / b.abs().max() + 0.02 * torch.randn_like(b)
    L = op.lipschitz()
    A = lambda v: op.A(v.permute(2, 0, 1)[None])[0].permute(1, 2, 0)
    At = lambda v: op.At(v.permute(2, 0, 1)[None])[0].permute(1, 2, 0)
    opt = {'lambda': 5e-3, 'maxiter': K, 'vis': 0, 'step': L, 'POScond': False, 'tol': -float('inf'), 'denoiser': name}
    bx = b.permute(1, 2, 0).contiguous()
    x_orig, _ = ns['Solver_PnP_FISTA'](A, At, bx, bx.clone(), opt)
    sol = solvers.UnrolledFISTA(K, L, reg='pnp', denoiser=den, lam=5e-3, init='measurement', ckpt=False)
    with torch.no_grad():
        x_ours = sol(b[None], op)[0].permute(1, 2, 0)
    rel = float((x_ours - x_orig).norm() / x_orig.norm())
    assert rel < 1e-4, rel


# ------------------------------------------------------------------------------------------------ gradients
def test_phase_finite_difference_gradient_float64():
    """dL/dtheta_i (autograd) vs central finite differences through PSF -> A -> y -> K-step FISTA -> loss."""
    torch.set_default_dtype(torch.float64)
    try:
        N, Nz, M = 16, 32, 16
        ht = physics.normalize_ht(assets.load_ht_raw()).double()
        psfm = optics.PSFModel(N, Nz, oversample=3).double()
        psfm.defocus = psfm.defocus.to(torch.complex128)
        op = physics.OpenPAMOperator(ht, Nz, N, 'cpu')
        op.h, op.H = op.h.double(), torch.fft.rfft(op.h.double())
        gen = data.PhantomGenerator(N, Nz, slab=6)
        x_gt = gen('beads', 3)[0].double()[None]
        theta0 = optics.mask_fractional_vortex(M, 1.5).double()

        def loss_fn(theta):
            op.set_psf(psfm(theta))                         # the production PSF engine, run in float64
            y = op.A(x_gt)
            sol = solvers.UnrolledFISTA(K=4, L=op.lipschitz(), reg='l1', lam=1e-3, ckpt=False).double()
            xh = sol(y, op)
            return torch.mean((xh - x_gt) ** 2)

        th = theta0.clone().requires_grad_(True)
        L = loss_fn(th)
        L.backward()
        g_auto = th.grad
        idx = [(M // 2, M // 2 + 3), (M // 2 - 4, M // 2 + 1), (M // 2 + 5, M // 2 - 2)]
        eps = 1e-5
        for (i, j) in idx:
            tp, tm = theta0.clone(), theta0.clone()
            tp[i, j] += eps
            tm[i, j] -= eps
            g_fd = (loss_fn(tp) - loss_fn(tm)) / (2 * eps)
            assert abs(float(g_fd) - float(g_auto[i, j])) <= 1e-4 * abs(float(g_fd)) + 1e-12, (i, j, float(g_fd), float(g_auto[i, j]))
    finally:
        torch.set_default_dtype(torch.float32)


def test_eta_finite_difference_gradient():
    torch.set_default_dtype(torch.float64)
    try:
        N, Nz = 16, 32
        ht = physics.normalize_ht(assets.load_ht_raw()).double()
        op = physics.OpenPAMOperator(ht, Nz, N, 'cpu')
        op.h, op.H = op.h.double(), torch.fft.rfft(op.h.double())
        psfm = optics.PSFModel(N, Nz, oversample=1)
        op.set_psf(psfm(optics.mask_fractional_vortex(16, 1.5)).double())
        x_gt = data.PhantomGenerator(N, Nz, slab=6)('beads', 5)[0].double()[None]
        y = op.A(x_gt)
        sol = solvers.UnrolledFISTA(K=5, L=op.lipschitz(), reg='l1', lam=2e-3, learn_eta=True, learn_beta=True,
                                    learn_lam=True, ckpt=True).double()
        L = torch.mean((sol(y, op) - x_gt) ** 2)
        L.backward()
        for name in ['raw_eta', 'raw_beta']:
            p = getattr(sol, name)
            k = 2
            eps = 1e-6
            with torch.no_grad():
                p[k] += eps
                lp = torch.mean((sol(y, op) - x_gt) ** 2)
                p[k] -= 2 * eps
                lm = torch.mean((sol(y, op) - x_gt) ** 2)
                p[k] += eps
            fd = float((lp - lm) / (2 * eps))
            assert abs(fd - float(p.grad[k])) <= 1e-4 * abs(fd) + 1e-12, (name, fd, float(p.grad[k]))
        assert sol.raw_lam.grad is not None and sol.raw_lam.grad.abs() > 0
    finally:
        torch.set_default_dtype(torch.float32)


def test_measurement_path_not_detached():
    """Gradient must flow through BOTH y_theta = A_theta x and the data-consistency operator."""
    _, psf, mask, op = small_setup(N=16, Nz=32, M=16)
    x_gt = data.PhantomGenerator(16, 32, slab=6)('beads', 1)[0][None].to(DEV)
    g = psf(mask())
    op.set_psf(g)
    y = op.A(x_gt)
    sol = solvers.UnrolledFISTA(K=3, L=op.lipschitz(), reg='l1', lam=1e-3, ckpt=False)
    # path 1 only: freeze the operator used inside the solver
    op_fixed = physics.OpenPAMOperator(physics.normalize_ht(assets.load_ht_raw()), 32, 16, DEV).set_psf(g.detach())
    l1 = torch.mean((sol(y, op_fixed) - x_gt) ** 2)
    g1 = torch.autograd.grad(l1, mask.delta, retain_graph=True)[0]
    l_all = torch.mean((sol(y, op) - x_gt) ** 2)
    g_all = torch.autograd.grad(l_all, mask.delta)[0]
    assert g1.abs().sum() > 0 and g_all.abs().sum() > 0
    assert not torch.allclose(g1, g_all)          # the data-consistency path contributes too


def test_checkpoint_equals_plain_backprop():
    _, psf, mask, op = small_setup(N=16, Nz=32, M=16)
    x_gt = data.PhantomGenerator(16, 32, slab=6)('mixed', 2)[0][None].to(DEV)
    grads = []
    for ck in [False, True]:
        mask.delta.grad = None
        op.set_psf(psf(mask()))
        y = op.A(x_gt)
        sol = solvers.UnrolledFISTA(K=6, L=op.lipschitz(), reg='l1', lam=1e-3, ckpt=ck)
        torch.mean(torch.abs(sol(y, op) - x_gt)).backward()
        grads.append(mask.delta.grad.clone())
    assert torch.allclose(grads[0], grads[1], rtol=1e-4, atol=1e-8)


def test_beta_extrapolation_depends_only_on_values():
    """Untouched (FISTA-initialised) momentum must extrapolate exactly as FISTA, whether or not learn_beta is on."""
    s1 = solvers.UnrolledFISTA(10, 0.75, learn_beta=False)
    s2 = solvers.UnrolledFISTA(10, 0.75, learn_beta=True)
    ref = torch.tensor(solvers.fista_betas(30))
    assert torch.allclose(s1.betas(30), ref, atol=2e-4) and torch.allclose(s2.betas(30), ref, atol=2e-4)
    with torch.no_grad():
        s2.raw_beta[-1] += 3.0          # the last entry never receives a gradient: it must not drive extrapolation
    assert torch.allclose(s2.betas(30)[10:], ref[10:], atol=2e-4)


def test_grad_scale_identity_is_exact():
    from e2eopenpam.denoisers import _ScaleGrad
    x = torch.randn(5, requires_grad=True)
    y = (_ScaleGrad.apply(torch.sin(_ScaleGrad.apply(x, 1 / 1024.)), 1024.) ** 2).sum()
    g1, = torch.autograd.grad(y, x)
    g2, = torch.autograd.grad((torch.sin(x) ** 2).sum(), x)
    assert torch.allclose(g1, g2)


# ------------------------------------------------------------------------------------------------ denoiser
def test_frozen_denoiser_weights_frozen_but_input_and_sigma_gradients_flow():
    den = denoisers.FrozenDenoiser('drunet', weights=None, allow_random=True, chunk=8).to(DEV)
    u = torch.randn(1, 12, 16, 16, device=DEV, requires_grad=True)
    sigma = torch.tensor(0.02, device=DEV, requires_grad=True)
    out = den(u, sigma)
    out.square().mean().backward()
    assert all(p.grad is None for p in den.net.parameters())
    assert all(not p.requires_grad for p in den.net.parameters())
    assert u.grad is not None and u.grad.abs().sum() > 0
    assert sigma.grad is not None and sigma.grad.abs() > 0
    den.train()
    assert not den.net.training


def test_pnp_unrolled_backprop_reaches_phase():
    _, psf, mask, op = small_setup(N=16, Nz=24, M=16)
    den = denoisers.FrozenDenoiser('ffdnet', weights=None, allow_random=True, chunk=8).to(DEV)
    x_gt = data.PhantomGenerator(16, 24, slab=5)('beads', 4)[0][None].to(DEV)
    op.set_psf(psf(mask()))
    y = op.A(x_gt)
    sol = solvers.UnrolledFISTA(K=3, L=op.lipschitz(), reg='pnp', denoiser=den, lam=5e-3, ckpt=True)
    torch.mean(torch.abs(sol(y, op) - x_gt)).backward()
    assert mask.delta.grad is not None and mask.delta.grad.abs().sum() > 0


# ------------------------------------------------------------------------------------------------ CRLB
def test_crlb_derivatives_and_fisher_match_finite_differences():
    from e2eopenpam import crlb
    torch.manual_seed(0)
    N, Nz, M = 32, 64, 32
    ht = physics.normalize_ht(assets.load_ht_raw())
    psfm = optics.PSFModel(N, Nz, oversample=3)
    pf = crlb.PointFisher(psfm, ht, 3.0, sigma=0.01)
    th = optics.mask_fractional_vortex(M, 1.5)
    z0, d = torch.tensor([20.0]), 0.01
    g, gz, gx, _ = pf.psf_and_derivatives(th, z0)
    gp, _, _, _ = pf.psf_and_derivatives(th, z0 + d)
    gm, _, _, _ = pf.psf_and_derivatives(th, z0 - d)
    fd = (gp - gm) / (2 * d)
    assert (fd - gz).abs().max() < 2e-3 * gz.abs().max(), float((fd - gz).abs().max() / gz.abs().max())
    gxp, _, _, _ = pf.psf_and_derivatives(th, z0, x0_um=d)
    gxm, _, _, _ = pf.psf_and_derivatives(th, z0, x0_um=-d)
    fdx = (gxp - gxm) / (2 * d)
    assert (fdx - gx).abs().max() < 2e-3 * gx.abs().max()
    # J_zz against a brute-force derivative of the full separable measurement h(t - z0) (x) g_z0
    h = physics.embed_ht(ht, Nz).double()
    Hf = torch.fft.rfft(h)
    fr = torch.fft.rfftfreq(Nz).double()

    def mu(zum):
        hs = torch.fft.irfft(Hf * torch.exp(-2j * math.pi * fr * zum / 3.0), n=Nz)       # h(t - z0/dz)
        gg = pf.psf_and_derivatives(th, torch.tensor([zum]))[0][0].double()
        return hs[:, None, None] * gg[None]
    dmu = (mu(20.0 + d) - mu(20.0 - d)) / (2 * d)
    Jzz_bf = float(torch.sum(dmu ** 2)) / 0.01 ** 2
    Jzz = float(pf.fisher(th, z0)[0, 0, 0])
    assert abs(Jzz - Jzz_bf) / Jzz_bf < 1e-2, (Jzz, Jzz_bf)


def test_fine_grid_simulator_consistent_with_coarse_model():
    """2x finer simulator (no inverse crime) agrees with the coarse model to a few % on a smooth object."""
    from e2eopenpam import pipeline, evaluate, designs
    cfg = pipeline.ExpConfig(device='cpu', N=16, Nz=128, slab=12, M=32)
    psfm, op, _ = pipeline.build_physics(cfg, torch.device('cpu'))
    fs = evaluate.FineGridSimulator(cfg, torch.device('cpu'))
    th = designs.get_design('openpam', cfg.M)
    op.set_psf(psfm(th))
    fs.set_theta(th)
    xf = torch.zeros(2 * cfg.Nz, 2 * cfg.N, 2 * cfg.N)
    fs.gen_f._render_gaussians(xf, torch.tensor([[cfg.Nz // 2 * cfg.dz + 7.0, 15.0, 17.0]]), torch.tensor([6.0]),
                               torch.tensor([1.0]))
    xc = xf
    for d in (0, 1, 2):
        xc = evaluate._tri_pool2(xc, d)
    yc = op.A(xc[None])[0]
    yf = fs.measure(xf)
    rel = float((yf - yc).norm() / yc.norm())
    assert rel < 0.05, rel


# ------------------------------------------------------------------------------------------------ data / metrics
def test_phantoms_deterministic_and_in_range():
    gen = data.PhantomGenerator(32, 64, slab=12)
    for kind in ['vessels', 'beads', 'fibers', 'mixed', 'axial_pairs', 'bead_grid', 'dense_vessels']:
        a, _ = gen(kind, 11)
        b, _ = gen(kind, 11)
        assert torch.equal(a, b)
        assert float(a.min()) >= 0 and abs(float(a.max()) - 1) < 1e-6
        # meaningful content (> 1 % of max) stays inside the slab up to the soft object edges
        z = torch.nonzero(a.amax(dim=(1, 2)) > 1e-2).flatten()
        assert z.min() >= 32 - 12 - 2 and z.max() <= 32 + 12 + 2, (kind, z.min(), z.max())


def test_metrics_sanity():
    gen = data.PhantomGenerator(32, 64, slab=12)
    gt = gen('mixed', 1)[0][None]
    m = metrics.all_metrics(gt, gt)
    assert float(m['ssim'][0]) > 0.999 and float(m['nmse'][0]) < 1e-10
    noisy = gt + 0.05 * torch.randn_like(gt)
    m2 = metrics.all_metrics(noisy, gt)
    assert float(m2['psnr'][0]) < 40
