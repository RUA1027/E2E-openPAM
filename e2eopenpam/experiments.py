# -*- coding: utf-8 -*-
"""
High-level experiment recipes used by the Colab notebooks (keeps notebooks thin and the logic testable).

Directory layout on Google Drive (RUNS = <project>/runs):
    RUNS/designs/            phase masks (.npy) incl. the CRLB-optimised baseline, design analysis CSV/figures
    RUNS/calibration/        PSF-model calibration report
    RUNS/baselines/          tuned lambdas (tuned_lambda.json), Stage-0 metrics, replication check
    RUNS/<track>_<init>_s<seed>/   Stage-2 runs;  RUNS/<...>_S3 / _S4a / _S4b / _S5  progressive stages
    RUNS/final/              final tables (CSV), figures (PNG/PDF) and summary.md
"""
import glob
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch

from . import assets, calibration, crlb, data, designs, evaluate, optics, physics, viz
from .pipeline import ExpConfig, build_physics, calibrate_noise, get_device
from .train import load_run, train

TRACKS = {
    # name        solver       K   batch steps lr_phase   (cost per step: see the notebook-00 benchmark)
    'A_l1':      dict(reg='l1', K=10, batch=4, steps=1500, lr_phase=0.02, eval_every=100, ckpt_every=100,
                      n_val=12, K_eval=(10, 100)),
    'B_ffdnet':  dict(reg='ffdnet', K=10, batch=2, steps=600, lr_phase=0.02, eval_every=50, ckpt_every=25,
                      n_val=12, K_eval=(10, 30)),
    'C_drunet':  dict(reg='drunet', K=8, batch=1, steps=300, lr_phase=0.02, eval_every=50, ckpt_every=10,
                      n_val=6, K_eval=(8, 24)),
}
LAM_GRIDS = {
    # factor-2 grid; the local diagnostic at the production grid selected lambda at the old lower bound (1e-3),
    # so the grid now extends down to 6e-5
    'l1': [6.25e-5, 1.25e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2],
    'ffdnet': [1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2, 4e-2],
    'drunet': [1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2, 4e-2],
}


# ----------------------------------------------------------------------------------------------------------------
def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def gpu_profile():
    if not torch.cuda.is_available():
        return {'gpu': None, 'amp_dtype': 'fp16', 'vram_gb': 0}
    p = torch.cuda.get_device_properties(0)
    # NOTE: torch.cuda.is_bf16_supported() also counts *emulated* bf16 (True on a T4, where it is very slow);
    # native bf16 needs compute capability >= 8.0 (A100 / L4 / H100)
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    return {'gpu': p.name, 'vram_gb': round(p.total_memory / 2 ** 30, 1), 'bf16_native': bf16,
            'amp_dtype': 'bf16' if bf16 else 'fp16'}


def base_config(runs_root, model_dir, **kw):
    prof = gpu_profile()
    cfg = ExpConfig(out_root=runs_root, model_dir=model_dir, amp_dtype=prof['amp_dtype'],
                    device='cuda' if torch.cuda.is_available() else 'cpu')
    cfg = cfg.replace(**kw)
    if cfg.sigma_abs is None:
        cache = os.path.join(runs_root, 'baselines', 'noise.json')
        key = f'N{cfg.N}_Nz{cfg.Nz}_slab{cfg.slab}_rel{cfg.noise_rel}_p{cfg.psf_power}_q{cfg.oversample}'
        if cfg.dx != 2.0 or cfg.val_kind != 'mixed':          # fine setting (keeps the round 1-3 keys unchanged)
            key += f'_dx{cfg.dx:g}_ref{cfg.val_kind}'
        d = load_json(cache, {})
        if key not in d:
            d[key] = calibrate_noise(cfg, get_device(cfg))
            save_json(d, cache)
        cfg = cfg.replace(sigma_abs=d[key])
    return cfg


# ----------------------------------------------------------------------------------------------------------------
# Stage 1: calibration of the optical model + design library
# ----------------------------------------------------------------------------------------------------------------
def calibration_report(out_dir, device='cpu', retrieve=False, iters=1500):
    """(1) clear-pupil fit of the shipped Gaussian stack (dx, dz, intensity exponent); (2) per-slice similarity of
    the model PSFs (gauss / openpam masks) with the shipped stacks; (3) optional re-run of the phase retrieval."""
    os.makedirs(out_dir, exist_ok=True)
    best, table = calibration.fit_clear_pupil_scale(
        assets.load_raw_stack('gauss'), dx_grid=np.arange(1.6, 2.41, 0.1).tolist(),
        dz_grid=np.arange(2.5, 3.51, 0.1).tolist(), powers=(0.5, 1.0, 2.0))
    save_json({'best': best, 'table': table}, os.path.join(out_dir, 'clear_pupil_fit.json'))
    rep = {'clear_pupil_best': best}
    best_by_p = {}
    for r in table:
        if r['p'] not in best_by_p or r['cos'] > best_by_p[r['p']]['cos']:
            best_by_p[r['p']] = r
    rep['best_by_exponent'] = {str(k): v for k, v in best_by_p.items()}
    sims = {}
    for name, stack in [('gauss', 'gauss'), ('openpam', 'dh')]:
        th = designs.get_design(name, 64)
        s = calibration.per_slice_similarity(th, assets.load_raw_stack(stack), 2.0, 3.0)
        sims[name] = s.numpy().tolist()
        idx = [k for k in range(40, 161) if k != 100]
        rep[f'{name}_mean_cos_pm60'] = float(s[idx].mean())
        rep[f'{name}_min_cos_pm60'] = float(s[idx].min())
    if retrieve:
        M = 64
        g = torch.Generator().manual_seed(1)
        inits = {'dh_gl': optics.mask_double_helix_gl(M), 'flat_rand': 0.5 * torch.randn(M, M, generator=g),
                 'vortex1.5': optics.mask_fractional_vortex(M, 1.5), 'vortex2.5': optics.mask_fractional_vortex(M, 2.5)}
        res = calibration.retrieve_phase(assets.load_raw_stack('dh'), inits, iters=iters, device=device)
        rep['retrieval'] = res['results']
        np.save(os.path.join(out_dir, 'mask_openpam_retrieved_again.npy'), res['theta'].numpy())
        ths = list(res['thetas'].values())
        ap = (optics.pupil_grid(M)[2] <= 1)
        coh = [[float(torch.abs(torch.mean(torch.exp(1j * (a[ap] - b[ap]))))) for b in ths] for a in ths]
        rep['retrieval_pairwise_coherence'] = coh
    save_json({'report': rep, 'per_slice_cos': sims}, os.path.join(out_dir, 'calibration_report.json'))
    # figure: shipped vs model PSFs
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(4, 9, figsize=(14, 6.5))
    offs = [-80, -60, -40, -20, 0, 20, 40, 60, 80]
    for r, (name, stack) in enumerate([('gauss', 'gauss'), ('openpam', 'dh')]):
        ref = calibration.prepare_reference(assets.load_raw_stack(stack))
        th = designs.get_design(name, 64)
        z_um = torch.tensor([o * 3.0 for o in offs])
        mod = optics.psf_mft_point(th, z_um, 36, normalize='none')
        for j, o in enumerate(offs):
            k = 100 + o if o != 0 else 99
            axs[2 * r, j].imshow(ref[k] ** 0.5, cmap='hot')
            axs[2 * r + 1, j].imshow(mod[j] ** 0.5, cmap='hot')
            axs[2 * r, j].set_title(f'{o * 3:+d} um', fontsize=8)
            for a in (axs[2 * r, j], axs[2 * r + 1, j]):
                a.set_xticks([]), a.set_yticks([])
        axs[2 * r, 0].set_ylabel(f'{name}\nshipped', fontsize=8)
        axs[2 * r + 1, 0].set_ylabel(f'{name}\nour model', fontsize=8)
    fig.suptitle('openPAM shipped PSF stacks vs differentiable optical model (sqrt display)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'psf_model_vs_shipped.png'), dpi=130)
    return rep


def build_crlb_design(cfg, device, out_dir, init='openpam', iters=400, lr=0.02, objective='z'):
    """Classical Fisher-information (CRLB) design over the object slab, starting from `init`."""
    path = os.path.join(out_dir, f'mask_crlb_{init}.npy')
    if os.path.exists(path):
        return torch.from_numpy(np.load(path))
    psfm, op, _ = build_physics(cfg, device)
    pf = crlb.PointFisher(psfm, physics.normalize_ht(assets.load_ht_raw()), cfg.dz, cfg.sigma_abs)
    mask = optics.PhaseMask(cfg.M, 'pixel', init=designs.get_design(init, cfg.M)).to(device)
    z = torch.arange(-cfg.slab, cfg.slab + 1, 5).float() * cfg.dz
    hist = crlb.optimize_crlb_mask(pf, mask, z.to(device), iters=iters, lr=lr, objective=objective)
    th = mask().detach().cpu()
    os.makedirs(out_dir, exist_ok=True)
    np.save(path, th.numpy())
    save_json({'history': hist, 'init': init, 'iters': iters, 'objective': objective},
              os.path.join(out_dir, f'mask_crlb_{init}.json'))
    return th


def design_library(cfg, designs_dir, names=('gauss', 'openpam', 'dh_gl', 'crlb_openpam')):
    out = {}
    for n in names:
        if n.startswith('crlb_'):
            p = os.path.join(designs_dir, f'mask_{n}.npy')
            if os.path.exists(p):
                out[n] = torch.from_numpy(np.load(p))
            else:
                print(f'[design_library] {p} missing (run build_crlb_design first) -> skipped')
        else:
            out[n] = designs.get_design(n, cfg.M)
    return out


def analyze_designs(cfg, device, thetas, out_dir, svd=True):
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    psfm, op, _ = build_physics(cfg, device)
    # analytic point-source Fisher information is implemented for the one-photon PSF only (psf_power = 1)
    pf = (crlb.PointFisher(psfm, physics.normalize_ht(assets.load_ht_raw()), cfg.dz, cfg.sigma_abs)
          if cfg.psf_power == 1.0 else None)
    rows, psfs, corrs, crlbs, svals, decomp = [], {}, {}, {}, {}, {}
    z = torch.arange(-cfg.slab, cfg.slab + 1, 2).float() * cfg.dz
    for n, th in thetas.items():
        s, arr = evaluate.analyze_design(cfg, device, th, psfm, op, svd=svd)
        s['design'] = n
        if pf is not None:
            with torch.no_grad():
                c = pf.crlb(th.to(device), z.to(device)).cpu()
                tof, opt_ = pf.axial_terms(th.to(device), z.to(device))
            s.update({'crlb_point_z_mean_um': float(c[:, 0].mean()), 'crlb_point_x_mean_um': float(c[:, 1].mean()),
                      'optical_to_tof_info_ratio_mean': float((opt_ / tof).mean())})
            crlbs[n] = (z / cfg.dz + cfg.Nz // 2, c[:, 0])
            decomp[n] = (z.numpy(), tof.cpu().numpy(), opt_.cpu().numpy())
        rows.append(s)
        psfs[n] = arr['psf_centered']
        corrs[n] = arr['corr']
        if svd:
            svals[n] = arr['svals']
    df = pd.DataFrame(rows).set_index('design')
    df.to_csv(os.path.join(out_dir, 'design_analysis.csv'))
    viz.plot_phases(thetas).savefig(os.path.join(out_dir, 'phases.png'), dpi=130)
    viz.plot_psf_montage(psfs).savefig(os.path.join(out_dir, 'psf_montage.png'), dpi=130)
    viz.plot_corr(corrs).savefig(os.path.join(out_dir, 'psf_depth_correlation.png'), dpi=130)
    if svd:
        viz.plot_svals(svals).savefig(os.path.join(out_dir, 'singular_values.png'), dpi=130)
    if pf is None:
        return df
    viz.plot_crlb(crlbs, cfg.dz, cfg.Nz).savefig(os.path.join(out_dir, 'crlb_axial.png'), dpi=130)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for n, (zz, tof, opt_) in decomp.items():
        l, = ax.semilogy(zz, tof, '-', label=f'{n} ToF')
        ax.semilogy(zz, opt_, '--', color=l.get_color(), label=f'{n} optical')
    ax.set_xlabel('depth from focus (um)'), ax.set_ylabel('axial Fisher information (a.u.)')
    ax.legend(fontsize=6, ncol=2), ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fisher_decomposition.png'), dpi=130)
    return df


# ----------------------------------------------------------------------------------------------------------------
# Stage 0: baselines with tuned lambda
# ----------------------------------------------------------------------------------------------------------------
def _signature(cfg, th):
    """Content hash of the mask + the grid/noise settings a tuned lambda is valid for."""
    import hashlib
    t = th.detach().cpu()
    t = torch.view_as_real(t.to(torch.complex64)) if torch.is_complex(t) else t.float()
    h = hashlib.sha1(np.ascontiguousarray(t.numpy()).tobytes()).hexdigest()[:12]
    sig = f'{h}|N{cfg.N}|Nz{cfg.Nz}|slab{cfg.slab}|sig{cfg.sigma_abs:.4e}|p{cfg.psf_power}'
    if cfg.dx != 2.0 or cfg.val_kind != 'mixed':              # fine setting (round 1-3 signatures unchanged)
        sig += f'|dx{cfg.dx:g}|val{cfg.val_kind}'
    # PSF-engine fields only when they differ from the round-1 defaults (keeps existing caches valid)
    eng = (cfg.pupil_norm, cfg.pupil_resample, cfg.pupil_fov)
    return sig if eng == ('actual', 'bilinear', 1) else sig + '|eng{}-{}-{}'.format(*eng)


def tune_all(cfg, device, thetas, regs, K_list, out_path, n_val=8, grids=None):
    """Grid-search lambda per (design, reg, K) on the VALIDATION split; cached in out_path (json).  An entry is
    reused only if the mask content and the grid/noise settings are unchanged (a learned mask behind the same label
    -- e.g. a resumed or re-selected run -- is re-tuned).  `grids` overrides LAM_GRIDS per regulariser."""
    grids = {**LAM_GRIDS, **(grids or {})}
    tuned = load_json(out_path, {})
    psfm, op, L = build_physics(cfg, device)
    vs = None
    for d, th in thetas.items():
        sig = _signature(cfg, th)
        for reg in regs:
            for K in K_list:
                key = f'{d}|{reg}|K{K}'
                if key in tuned and tuned[key].get('signature') == sig:
                    continue
                if vs is None:
                    vs = evaluate.TestSet(cfg, device, cfg.val_kind, n_val, split='val')
                t0 = time.time()
                lam, rows = evaluate.tune_lambda(cfg, device, th, reg, K, grids[reg], vs, psfm, op, L)
                tuned[key] = {'lam': lam, 'grid': rows, 'signature': sig}
                save_json(tuned, out_path)
                best = min(rows, key=lambda r: r['nmse'])
                print(f'{key:>32s}: lam* = {lam:.1e}  val NMSE {best["nmse"]:.4f}  PSNR {best["psnr"]:.2f}  '
                      f'({time.time() - t0:.0f}s)')
    return tuned


def tuned_spec(tuned, design, reg, K, fallback=None):
    key = f'{design}|{reg}|K{K}'
    if key in tuned:
        return {'reg': reg, 'lam': tuned[key]['lam']}
    if fallback is not None:
        return {'reg': reg, 'lam': fallback}
    raise KeyError(key)


def replicate_original_pnp(openpam_dir, model_dir, device='cuda', denoiser='drunet', N=48, Nz=160, K=10, seed=0):
    """Numerical replication of the ORIGINAL openPAM Solver_PnP_FISTA by our differentiable UnrolledFISTA with
    identical settings (shipped fractional-vortex PSF stack with nonlinear_pow 2, lambda 5e-3, x0 = measurement,
    step 1/L, no positivity, same denoiser).  Returns relative max / L2 differences of the reconstructions."""
    from . import denoisers, solvers
    if not torch.cuda.is_available():
        raise RuntimeError('the original openPAM code is CUDA-only')
    sys.path.insert(0, openpam_dir)
    import openPAM_Operators as O          # noqa: E402  (original code)
    import Solver_FISTA_PnP as S           # noqa: E402
    cwd = os.getcwd()
    os.chdir(os.path.dirname(os.path.abspath(model_dir)))      # original loads ./model_zoo/<name>.pth
    try:
        psf = assets.load_provided_stack('dh')[100 - Nz // 2:100 + Nz // 2]     # (Nz, 36, 36), preprocessed like the repo
        ht = physics.normalize_ht(assets.load_ht_raw())
        gen = data.PhantomGenerator(N, Nz, slab=30)
        x = gen('mixed', 777 + seed)[0]                                         # (Nz, N, N)
        op = physics.OpenPAMOperator(ht, Nz, N, 'cuda').set_psf_window(psf.cuda())
        b = op.A(x.cuda()[None])[0]
        b = b / b.abs().max()
        g = torch.Generator(device='cuda').manual_seed(seed)
        b = torch.clamp(b + (10 / 255) * torch.randn(b.shape, device='cuda', generator=g), -1, 1)
        L = op.lipschitz()
        A = lambda v: O.openPAM_Forward_FFT(v, psf.permute(1, 2, 0), ht.view(1, -1))
        AT = lambda v: O.openPAM_Adjoint_FFT(v, psf.permute(1, 2, 0), ht.view(1, -1))
        opt = {'lambda': 5e-3, 'maxiter': K, 'vis': 0, 'step': L, 'POScond': False, 'tol': -float('inf'),
               'denoiser': denoiser}
        b_xyz = b.permute(1, 2, 0).contiguous()
        x_orig, _ = S.Solver_PnP_FISTA(A, AT, b_xyz, b_xyz.clone(), opt)
        x_orig = x_orig.permute(2, 0, 1)
        den = denoisers.FrozenDenoiser(denoiser, weights=os.path.join(model_dir, denoisers.DENOISER_FILES[denoiser]),
                                       amp=False, chunk=Nz).cuda()
        sol = solvers.UnrolledFISTA(K, L, reg='pnp', denoiser=den, lam=5e-3, init='measurement', ckpt=False).cuda()
        with torch.no_grad():
            x_ours = sol(b[None], op)[0]
        d = (x_ours - x_orig)
        return {'rel_max_diff': float(d.abs().max() / x_orig.abs().max()),
                'rel_l2_diff': float(d.norm() / x_orig.norm()), 'K': K, 'denoiser': denoiser, 'L': L}
    finally:
        os.chdir(cwd)


def run_baselines(cfg, device, thetas, tuned, out_dir, K_list=(10, 100), regs=('l1',), n_test=8,
                  kinds=('mixed', 'vessels', 'beads', 'dense_vessels'), original_setting=True):
    """Stage 0: every design with its OWN tuned lambda (fair) + openPAM's original PnP setting (lambda 5e-3, K=60)."""
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    ts = evaluate.make_testsets(cfg, device, n=n_test, kinds=kinds)
    psfm, op, L = build_physics(cfg, device)
    rows, pv = [], []
    for reg in regs:
        for K in K_list:
            spec = lambda d, reg=reg, K=K: {f'{reg}_tuned': tuned_spec(tuned, d, reg, K)}
            rows += evaluate.evaluate_designs(cfg, device, thetas, spec, ts, K_list=(K,), psfm=psfm, op=op, L=L,
                                              per_volume_rows=pv)
    if original_setting:
        rows += evaluate.evaluate_designs(cfg, device, thetas, {'drunet_orig': {'reg': 'drunet', 'lam': 5e-3}}, ts,
                                          K_list=(60,), psfm=psfm, op=op, L=L, per_volume_rows=pv)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'baseline_metrics.csv'), index=False)
    pd.DataFrame(pv).to_csv(os.path.join(out_dir, 'baseline_metrics_per_volume.csv'), index=False)
    # qualitative figure on the first 'mixed' test volume
    x = ts['mixed'].x[:1]
    nz = ts['mixed'].noise[:1]
    recs = {}
    for d, th in thetas.items():
        op.set_psf(psfm(th.to(device)))
        sp = tuned_spec(tuned, d, regs[0], K_list[0])
        sol = evaluate.make_solver(cfg, L, device, sp['reg'], sp['lam'], K_list[0])
        recs[d] = evaluate.recon(op, sol, x, nz, cfg.sigma_abs, K_list[0])[0].cpu()
    from .pipeline import roi
    viz.plot_recons(x[0].cpu(), recs, roi=roi(cfg), title=f'{regs[0]} K={K_list[0]} (tuned lambda)').savefig(
        os.path.join(out_dir, 'baseline_recons.png'), dpi=130)
    return df


# ----------------------------------------------------------------------------------------------------------------
# Stages 2-5
# ----------------------------------------------------------------------------------------------------------------
DEPTH_SETTINGS = {
    # variant tag : grid overrides.  'D40' is the default (objects within +-120 um of focus).  'D80' doubles the
    # depth range (+-240 um) to probe the extended-depth regime where openPAM claims its advantage; Nz is enlarged
    # so that the acoustic tail of the deepest objects does not wrap into the object slab, and N=64 keeps the
    # defocus chirp alias-free (N*dx/(2NA) = 320 um > 240+ um).
    'D20': dict(slab=20, Nz=128),
    'D40': dict(slab=40, Nz=160),
    'D80': dict(slab=80, Nz=256),
}


def depth_config(runs_root, model_dir, variant='D40', noise='fixed', **kw):
    """Grid of a depth-range variant.  noise='fixed' (default) uses the ABSOLUTE noise calibrated on the D40
    reference set for every variant (transducer noise does not depend on how deep the sample extends), so that
    the depth sweep isolates the effect of the depth range.  noise='per_variant' recalibrates on the variant's own
    phantoms (secondary analysis; confounds depth with SNR)."""
    if noise == 'fixed' and 'sigma_abs' not in kw:
        # reference = the same grid/optics (N, M, psf_power, noise_rel, ...) at the D40 depth range
        ref = base_config(runs_root, model_dir, **{**{k: v for k, v in kw.items() if k not in ('slab', 'Nz')},
                                                    **DEPTH_SETTINGS['D40']})
        kw = {**kw, 'sigma_abs': ref.sigma_abs}
    return base_config(runs_root, model_dir, **{**DEPTH_SETTINGS[variant], **kw})


def stage2_config(base, track, init='openpam', seed=0, lam=None, variant=None, **kw):
    """Run name = <track>[-<variant>]_<init>_s<seed>  (variant e.g. 'D80' for the extended-depth setting)."""
    t = dict(TRACKS[track])
    tr = f'{track}-{variant}' if variant else track
    cfg = base.replace(name=f'{tr}_{init.replace(":", "")}_s{seed}', init=init, seed=seed, learn_phase=True,
                       learn_lam=False, learn_eta=False, learn_beta=False, **t)
    if lam is not None:
        cfg = cfg.replace(lam=lam)
    return cfg.replace(**kw)


PROGRESSIVE = [  # tag, solver parameters unlocked, phase-lr scale   (research plan section 33, steps B-E)
    ('S3', dict(learn_lam=True), 1.0),
    ('S4a', dict(learn_lam=True, learn_eta=True), 1.0),
    ('S4b', dict(learn_lam=True, learn_eta=True, learn_beta=True), 1.0),
    ('S5', dict(learn_lam=True, learn_eta=True, learn_beta=True), 0.5),
]
CONTROL_TAGS = ['C1', 'C2', 'C3', 'S2cont']


def progressive_configs(stage2_cfg, stage2_dir, steps=None, control=True):
    """Main chain (plan section 33): S3 +lambda, S4a +eta_k, S4b +beta_k, S5 all jointly (phase lr halved); the phase
    keeps training in every stage, as in the plan.  Because that gives the E2E-full phase extra updates, the
    BUDGET-MATCHED CONTROL chain C1, C2, C3, S2cont continues phase-only training from the same Stage-2 checkpoint
    with exactly the same number of steps, warm-ups and learning-rate restarts.  'E2E-full' vs 'E2E-phase-budget'
    then isolates the effect of learning the solver; 'E2E-full' vs 'E2E-phase' alone would not.
    Each stage starts from the best checkpoint of the previous one.  Returns a list of configs (run them in order)."""
    steps = steps or max(200, stage2_cfg.steps // 3)
    out = []
    prev = stage2_dir
    for tag, flags, lr_scale in PROGRESSIVE:
        c = stage2_cfg.replace(name=f'{stage2_cfg.name}_{tag}', init_from=prev, steps=steps, warmup=20,
                               lr_phase=stage2_cfg.lr_phase * lr_scale, **flags)
        out.append(c)
        prev = c.run_dir()
    if control:
        prev = stage2_dir
        for ctag, (_, _, lr_scale) in zip(CONTROL_TAGS, PROGRESSIVE):
            c = stage2_cfg.replace(name=f'{stage2_cfg.name}_{ctag}', init_from=prev, steps=steps, warmup=20,
                                   lr_phase=stage2_cfg.lr_phase * lr_scale, learn_lam=False, learn_eta=False,
                                   learn_beta=False)
            out.append(c)
            prev = c.run_dir()
    return out


def solver_only_config(base, track, lam, seed=0, steps=None):
    """Ablation: original openPAM mask FIXED, only lambda / eta / beta learned (isolates the solver gain)."""
    t = dict(TRACKS[track])
    t['steps'] = steps or max(200, t['steps'] // 3)
    return base.replace(name=f'{track}_solveronly_s{seed}', init='openpam', seed=seed, lam=lam, learn_phase=False,
                        learn_lam=True, learn_eta=True, learn_beta=True, **t)


def run_status(runs_root):
    """Table of all runs: steps done, best val loss, finished?"""
    rows = []
    for cfgp in sorted(glob.glob(os.path.join(runs_root, '*', 'config.json'))):
        rd = os.path.dirname(cfgp)
        va = viz.read_jsonl(os.path.join(rd, 'val_log.jsonl'))
        c = load_json(cfgp)
        best = None
        if va:
            k = [kk for kk in va[0] if kk.startswith('K')][0]
            best = max(va, key=lambda r: r[k]['psnr'])
            best = {'step': best['step'], 'val_psnr': best[k]['psnr'], 'val_ssim': best[k]['ssim'],
                    'init_psnr': va[0][k]['psnr']}
        rows.append({'run': os.path.basename(rd), 'reg': c.get('reg'), 'steps': c.get('steps'),
                     'last_val_step': va[-1]['step'] if va else 0, 'done': os.path.exists(os.path.join(rd, 'DONE')),
                     **(best or {})})
    return rows


def benchmark_tracks(base, tracks=('A_l1', 'B_ffdnet', 'C_drunet'), n_steps=3):
    """Seconds per training step and peak GPU memory of each track on the current GPU (for planning)."""
    return [dict(track=tr, **benchmark_config(stage2_config(base, tr), n_steps)) for tr in tracks]


def benchmark_config(cfg, n_steps=3):
    """Seconds per training step (incl. phantom generation) and peak GPU memory of one training config."""
    from .pipeline import build_mask, build_solver, phantom_generator
    from .train import rec_loss
    dev = get_device(cfg)
    try:
        psfm, op, L = build_physics(cfg, dev)
        mask = build_mask(cfg, dev)
        sol = build_solver(cfg, L, dev)
        gen = phantom_generator(cfg, dev)
        stream = data.TrainStream(gen, cfg.train_kind, cfg.batch, start_seed=9_000_000)
        if dev.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        ts, td = [], []
        for i in range(n_steps + 1):
            t0 = time.time()
            x = stream.next()                       # fresh phantoms every step, exactly as in train()
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            if i > 0:
                td.append(time.time() - t0)
            op.set_psf(psfm(mask()))
            y = op.A(x) + cfg.sigma_abs * torch.randn_like(x)
            loss = rec_loss(sol(y, op), x)
            loss.backward()
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            if i > 0:                               # first step includes cuDNN autotuning
                ts.append(time.time() - t0)
        sps = float(np.mean(ts))
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else float('nan')
        return {'reg': cfg.reg, 'K': cfg.K, 'batch': cfg.batch, 's_per_step': round(sps, 3),
                'of_which_data_s': round(float(np.mean(td)), 3), 'peak_mem_GB': round(mem, 2),
                'default_steps': cfg.steps, 'est_minutes_default': round(sps * cfg.steps / 60, 1)}
    except Exception as e:                          # e.g. out of memory on a small GPU
        return {'error': repr(e)[:200]}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------
# Final evaluation
# ----------------------------------------------------------------------------------------------------------------
def learned_design(run_dir, device='cpu'):
    """(theta, solver_params) of a finished run; solver params are copied only if they were learned."""
    cfg, mask, solver, _, _ = load_run(run_dir, device=torch.device(device))
    sp = {'reg': cfg.reg, 'lam': float(solver.lam())}
    if cfg.learn_eta:
        sp['eta'] = solver.raw_eta.detach().cpu()
    if cfg.learn_beta:
        sp['beta'] = solver.raw_beta.detach().cpu()
    return mask().detach().cpu(), sp, cfg


def comparison_table(pv_df, metric='psnr', reference='openpam', by=('solver', 'K', 'test', 'noise_factor')):
    """Paired bootstrap of every design against `reference` on identical volumes / noise."""
    import pandas as pd
    out = []
    for keys, g in pv_df.groupby(list(by)):
        ref = g[g.design == reference].sort_values('volume')
        if ref.empty:
            continue
        for d, gd in g.groupby('design'):
            if d == reference:
                continue
            gd = gd.sort_values('volume')
            if len(gd) != len(ref):
                continue
            r = evaluate.paired_bootstrap(gd[metric].values, ref[metric].values)
            out.append({**dict(zip(by, keys)), 'design': d, 'vs': reference, 'metric': metric, **r})
    return pd.DataFrame(out)


def is_done(rd):
    return os.path.exists(os.path.join(rd, 'DONE'))


def seed_runs(runs_root, prefix, require_done=True):
    """{seed: run_dir} of Stage-2 runs named <prefix>_s<seed> (no stage suffix).  By default only FINISHED runs
    (DONE file) are returned; an interrupted run (time budget / disconnect) is reported and skipped, so that it is
    neither chained into later stages nor evaluated as a final result.  Re-run its training cell to finish it."""
    out = {}
    for rd in sorted(glob.glob(os.path.join(runs_root, prefix + '_s*'))):
        tail = os.path.basename(rd)[len(prefix) + 1:]
        if not (tail.startswith('s') and tail[1:].isdigit()):
            continue
        if require_done and not is_done(rd):
            if os.path.exists(os.path.join(rd, 'config.json')):
                print(f'[seed_runs] WARNING: {os.path.basename(rd)} is not finished (no DONE file) -> skipped')
            continue
        if os.path.exists(os.path.join(rd, 'ckpt_best.pt')) or os.path.exists(os.path.join(rd, 'ckpt_last.pt')):
            out[int(tail[1:])] = rd
    return out


def _best_val_loss(rd):
    va = viz.read_jsonl(os.path.join(rd, 'val_log.jsonl'))
    if not va:
        return float('inf')
    k = [kk for kk in va[0] if kk.startswith('K')][0]
    return min(r[k]['loss'] for r in va)


def best_seed_run(runs_root, prefix):
    """Among Stage-2 runs <prefix>_s<seed>, the one with the lowest validation loss at the first K_eval -- the SAME
    criterion that selects ckpt_best inside a run (only used to pick a starting point, never to report results:
    the final evaluation uses every seed)."""
    runs = seed_runs(runs_root, prefix)
    return min(runs.values(), key=_best_val_loss) if runs else None


def _has_run(rd):
    """A finished run (DONE) with a checkpoint; unfinished ones are reported and ignored."""
    if not os.path.exists(os.path.join(rd, 'config.json')):
        return False
    if not is_done(rd):
        print(f'[collect] WARNING: {os.path.basename(rd)} is not finished (no DONE file) -> skipped')
        return False
    return os.path.exists(os.path.join(rd, 'ckpt_best.pt')) or os.path.exists(os.path.join(rd, 'ckpt_last.pt'))


def collect_final_designs(runs_root, designs_dir, cfg, base_names=('gauss', 'openpam', 'dh_gl', 'crlb_openpam'),
                          tracks=('A_l1', 'B_ffdnet', 'C_drunet'), inits=('openpam', 'gauss', 'dh_gl', 'random:0')):
    """Every finished run that enters the final evaluation.  Returns (thetas, solver_groups, provenance):

    thetas         {name: theta}; learned names carry the seed, e.g. 'E2E-phase[A_l1]#s0',
                   'E2E-phase[A_l1,init=gauss]#s0', 'E2E-phase-budget[A_l1]#s0' (budget-matched control),
                   'E2E-inv[A_l1]#s0' (S3: phase + lambda), 'E2E-full[A_l1]#s0' (S5)
    solver_groups  list of {'solver': name, 'spec': learned solver (reg, lam, eta, beta, K), 'designs': [...]}: each
                   learned solver is evaluated on its own phase AND on 'openpam' and the matching Stage-2 phase, so
                   that every learned-solver group contains the reference for paired statistics (S3, S5, solver-only)
    """
    thetas = design_library(cfg, designs_dir, base_names)
    groups, prov = [], {}
    for tr in tracks:
        for init in inits:
            itag = init.replace(':', '')
            label = f'{tr}' if init == 'openpam' else f'{tr},init={itag}'
            for seed, rd in seed_runs(runs_root, f'{tr}_{itag}').items():
                th, _, _ = learned_design(rd)
                name = f'E2E-phase[{label}]#s{seed}'
                thetas[name], prov[name] = th, rd
                if init != 'openpam':
                    continue
                if _has_run(rd + '_S2cont'):
                    n2 = f'E2E-phase-budget[{tr}]#s{seed}'
                    thetas[n2], prov[n2] = learned_design(rd + '_S2cont')[0], rd + '_S2cont'
                for tag, short in [('S3', 'E2E-inv'), ('S5', 'E2E-full')]:
                    if _has_run(rd + '_' + tag):
                        th_s, sp_s, c_s = learned_design(rd + '_' + tag)
                        n3 = f'{short}[{tr}]#s{seed}'
                        thetas[n3], prov[n3] = th_s, rd + '_' + tag
                        groups.append({'solver': f'learned:{tag}[{tr}]#s{seed}', 'spec': dict(sp_s, K=c_s.K),
                                       'designs': [n3, 'openpam', name]})
        for seed, rd in seed_runs(runs_root, f'{tr}_solveronly').items():
            _, sp_o, c_o = learned_design(rd)
            stage2 = f'E2E-phase[{tr}]#s{seed}'
            groups.append({'solver': f'learned:solveronly[{tr}]#s{seed}', 'spec': dict(sp_o, K=c_o.K),
                           'designs': ['openpam'] + ([stage2] if stage2 in thetas else [])})
            prov[f'solveronly[{tr}]#s{seed}'] = rd
    return thetas, groups, prov


def _family(name):
    return name.split('#s')[0]


def seed_summary(pv_df, metric='psnr', reference='openpam', by=('solver', 'K', 'test', 'noise_factor'), n_boot=5000,
                 seed=0):
    """Seed-level statistics of learned designs vs `reference`: per-seed mean paired difference, mean +- sd across
    seeds, and a two-level bootstrap CI (resample seeds, then volumes within each seed), so that the variability of
    the TRAINING (not only of the test volumes) enters the interval."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    pv_df = pv_df.copy()
    # learned solvers are named per seed ('learned:S5[A_l1]#s0'); pooling across seeds happens on the seed-stripped
    # solver label, while the reference ('openpam') is always taken from the SAME seed's group
    pv_df['solver_family'] = pv_df['solver'].map(_family)
    pv_df['design_family'] = pv_df['design'].map(_family)
    by_f = ['solver_family'] + [b for b in by if b != 'solver']
    out = []
    for keys, g in pv_df.groupby(by_f):
        fams = {}
        for _, gs in g.groupby('solver'):                          # one group per seed for learned solvers
            ref = gs[gs.design == reference].set_index('volume')[metric]
            if ref.empty:
                continue
            for d, gd in gs[gs.design.str.contains('#s')].groupby('design'):
                gd = gd.set_index('volume')[metric]
                common = gd.index.intersection(ref.index)
                fams.setdefault(_family(d), []).append((d, (gd[common] - ref[common]).values))
        for fam, lst in fams.items():
            diffs = [v for _, v in lst]
            per_seed = np.array([v.mean() for v in diffs])
            boots = np.empty(n_boot)
            for b in range(n_boot):
                ss = rng.integers(0, len(diffs), len(diffs))
                boots[b] = np.mean([diffs[s][rng.integers(0, diffs[s].size, diffs[s].size)].mean() for s in ss])
            out.append({'solver': keys[0], **dict(zip(by_f[1:], keys[1:])), 'family': fam, 'vs': reference,
                        'metric': metric, 'n_seeds': len(diffs), 'mean_diff': float(per_seed.mean()),
                        'sd_across_seeds': float(per_seed.std(ddof=1)) if len(diffs) > 1 else float('nan'),
                        'ci_lo': float(np.quantile(boots, 0.025)), 'ci_hi': float(np.quantile(boots, 0.975)),
                        'per_seed': ';'.join(f'{v:.3f}' for v in per_seed)})
    return pd.DataFrame(out)


def _subset(ts, n):
    import copy
    t = copy.copy(ts)
    t.x, t.noise, t.meta = ts.x[:n], ts.noise[:n], ts.meta[:n]
    return t


def _plot_subset(names):
    """Baselines + seed-0 learned designs (keeps sweep figures readable; the CSVs contain every seed)."""
    return [n for n in names if '#s' not in n or n.endswith('#s0')]


def phase_drift(theta, init, M=None):
    """Circular rms distance (rad) between a learned mask and its initialisation, inside the pupil.  The grid size
    is taken from the mask itself (masks may live on other grids than cfg.M, e.g. 192 x 192 Zernike plates)."""
    M = theta.shape[-1]
    th0 = designs.get_design(init, M)
    ap = optics.pupil_grid(M)[2] <= 1
    d = torch.angle(torch.exp(1j * (theta.double() - th0.double())))[ap]
    d = d - torch.angle(torch.mean(torch.exp(1j * d)))        # remove an irrelevant global piston
    d = torch.angle(torch.exp(1j * d))
    return float(torch.sqrt(torch.mean(d ** 2)))


def paired_vs_reference(pv_df, keys, metric='psnr', reference='openpam', pair_on=('volume',)):
    """Generic paired bootstrap of every design against `reference` within groups `keys`."""
    import pandas as pd
    out = []
    for kv, g in pv_df.groupby(list(keys)):
        kv = kv if isinstance(kv, tuple) else (kv,)
        ref = g[g.design == reference].set_index(list(pair_on))[metric]
        if ref.empty:
            continue
        for d, gd in g.groupby('design'):
            if d == reference:
                continue
            gd = gd.set_index(list(pair_on))[metric]
            common = gd.index.intersection(ref.index)
            if len(common) == 0:
                continue
            r = evaluate.paired_bootstrap(gd[common].values, ref[common].values)
            out.append({**dict(zip(keys, kv)), 'design': d, 'vs': reference, 'metric': metric, **r})
    return pd.DataFrame(out)


def final_evaluation(cfg, device, thetas, solver_groups, tuned_path, out_dir, n_test=16,
                     kinds=('mixed', 'vessels', 'beads', 'dense_vessels'), with_ffdnet=True, with_drunet=True,
                     K_sweep=(5, 10, 20, 30, 60, 100, 200), noise_sweep=(0.5, 1.0, 2.0, 4.0), n_drunet=8,
                     with_fine=True, n_fine=16, n_err_seeds=10, provenance=None):
    """Complete evaluation.  `thetas`, `solver_groups`, `provenance` come from collect_final_designs."""
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    tuned = tune_all(cfg, device, thetas, ['l1'], [10, 100], tuned_path)
    if with_ffdnet:
        tuned = tune_all(cfg, device, thetas, ['ffdnet'], [10], tuned_path)
    psfm, op, L = build_physics(cfg, device)
    ts = evaluate.make_testsets(cfg, device, n=n_test, kinds=kinds)
    rows, pv = [], []
    # (1) fixed solvers: every design (every seed) with its OWN validation-tuned lambda (fair comparison)
    for reg, K in [('l1', 10), ('l1', 100)] + ([('ffdnet', 10)] if with_ffdnet else []):
        spec = lambda d, reg=reg, K=K: {f'{reg}_tuned': tuned_spec(tuned, d, reg, K)}
        rows += evaluate.evaluate_designs(cfg, device, thetas, spec, ts, K_list=(K,), psfm=psfm, op=op, L=L,
                                          per_volume_rows=pv)
    if with_drunet:
        # the ORIGINAL openPAM reconstruction setting (DRUNet, lambda 5e-3, K = 60) is by far the most expensive
        # evaluation: baselines + seed-0 learned designs, first n_drunet volumes of 'mixed' and 'vessels'
        ts_dr = {k: _subset(ts[k], n_drunet) for k in ('mixed', 'vessels') if k in ts}
        th_dr = {k: v for k, v in thetas.items() if k in _plot_subset(thetas)}
        rows += evaluate.evaluate_designs(cfg, device, th_dr, {'drunet_orig': {'reg': 'drunet', 'lam': 5e-3}}, ts_dr,
                                          K_list=(60,), psfm=psfm, op=op, L=L, per_volume_rows=pv)
    # (2) learned solvers (S3, S5, solver-only): each evaluated on its own phase AND on openpam / the Stage-2 phase,
    #     so every learned-solver group contains the reference -> paired statistics are defined (Q4)
    for grp in solver_groups:
        sp = grp['spec']
        names = [n for n in grp['designs'] if n in thetas]
        rows += evaluate.evaluate_designs(cfg, device, {n: thetas[n] for n in names}, {grp['solver']: sp}, ts,
                                          K_list=(sp['K'],), psfm=psfm, op=op, L=L, per_volume_rows=pv)
    df = pd.DataFrame(rows)
    pvdf = pd.DataFrame(pv)
    df.to_csv(os.path.join(out_dir, 'main_metrics.csv'), index=False)
    pvdf.to_csv(os.path.join(out_dir, 'main_metrics_per_volume.csv'), index=False)
    comp = pd.concat([comparison_table(pvdf, m) for m in ('psnr', 'ssim')], ignore_index=True)
    comp.to_csv(os.path.join(out_dir, 'paired_bootstrap_vs_openpam.csv'), index=False)
    ss = pd.concat([seed_summary(pvdf, m) for m in ('psnr', 'ssim')], ignore_index=True)
    ss.to_csv(os.path.join(out_dir, 'seed_summary_vs_openpam.csv'), index=False)
    # (3) solver-depth generalisation (lambda tuned at K=10, run longer) and (4) noise sweep
    ks_rows = evaluate.evaluate_designs(cfg, device, thetas, lambda d: {'l1@K10lam': tuned_spec(tuned, d, 'l1', 10)},
                                        {'mixed': ts['mixed']}, K_list=K_sweep, psfm=psfm, op=op, L=L, verbose=False)
    ksdf = pd.DataFrame(ks_rows)
    ksdf.to_csv(os.path.join(out_dir, 'k_sweep.csv'), index=False)
    viz.plot_metric_vs(ksdf[ksdf.design.isin(_plot_subset(thetas))], 'K', 'psnr', logx=True,
                       title='solver-depth generalisation (FISTA-l1, lambda tuned at K=10)').savefig(
        os.path.join(out_dir, 'k_sweep.png'), dpi=130)
    ns_rows = evaluate.evaluate_designs(cfg, device, thetas, lambda d: {'l1_tuned': tuned_spec(tuned, d, 'l1', 100)},
                                        {'mixed': ts['mixed']}, K_list=(100,), noise_factors=noise_sweep, psfm=psfm,
                                        op=op, L=L, verbose=False)
    nsdf = pd.DataFrame(ns_rows)
    nsdf.to_csv(os.path.join(out_dir, 'noise_sweep.csv'), index=False)
    viz.plot_metric_vs(nsdf[nsdf.design.isin(_plot_subset(thetas))], 'noise_factor', 'psnr', logx=True,
                       title='noise robustness (train/test noise mismatch)').savefig(
        os.path.join(out_dir, 'noise_sweep.png'), dpi=130)
    # (5) robustness to system mismatch: paired statistics of the DROP (perturbed - nominal) vs openpam
    rb_pv = []
    # (baselines + seed-0 learned designs: 10 error realisations x n_test volumes keep the paired statistics tight)
    th_sub = {k: v for k, v in thetas.items() if k in _plot_subset(thetas)}
    rb = evaluate.robustness_suite(cfg, device, th_sub, lambda d: tuned_spec(tuned, d, 'l1', 100), 100, ts['mixed'],
                                   verbose=False, n_err_seeds=n_err_seeds, per_volume_rows=rb_pv)
    pd.DataFrame(rb).to_csv(os.path.join(out_dir, 'robustness.csv'), index=False)
    rbdf = pd.DataFrame(rb_pv)
    rbdf.to_csv(os.path.join(out_dir, 'robustness_per_volume.csv'), index=False)
    nom = rbdf[rbdf.perturbation == 'nominal'][['design', 'volume', 'psnr']].rename(columns={'psnr': 'psnr_nom'})
    drop = rbdf[rbdf.perturbation != 'nominal'].merge(nom, on=['design', 'volume'])
    drop['psnr_drop'] = drop['psnr'] - drop['psnr_nom']
    paired_vs_reference(drop, ['perturbation'], metric='psnr_drop', pair_on=('err_seed', 'volume')).to_csv(
        os.path.join(out_dir, 'robustness_drop_vs_openpam.csv'), index=False)
    # (6) resolution targets
    pr, fr = evaluate.resolution_suite(cfg, device, thetas, lambda d: tuned_spec(tuned, d, 'l1', 100), K=100,
                                       psfm=psfm, op=op, L=L)
    prdf, frdf = pd.DataFrame(pr), pd.DataFrame(fr)
    prdf.to_csv(os.path.join(out_dir, 'axial_pairs.csv'), index=False)
    frdf.to_csv(os.path.join(out_dir, 'bead_fwhm.csv'), index=False)
    res = prdf.groupby(['design', 'sep_um'])['resolved'].mean().reset_index()
    viz.plot_metric_vs(res[res.design.isin(_plot_subset(thetas))], 'sep_um', 'resolved',
                       title='fraction of axial pairs resolved').savefig(os.path.join(out_dir, 'axial_pairs.png'), dpi=130)
    # (7) inverse-crime control: measurements from a 2x finer simulator, nominal coarse reconstruction
    if with_fine:
        ic_pv = []
        ic = evaluate.inverse_crime_suite(cfg, device, th_sub, lambda d: tuned_spec(tuned, d, 'l1', 100), 100,
                                          n=n_fine, verbose=False, per_volume_rows=ic_pv)
        pd.DataFrame(ic).to_csv(os.path.join(out_dir, 'inverse_crime.csv'), index=False)
        paired_vs_reference(pd.DataFrame(ic_pv), ['measurement']).to_csv(
            os.path.join(out_dir, 'inverse_crime_paired_vs_openpam.csv'), index=False)
    # (8) physical analysis of every design (incl. learned and the init ablations): does E2E rediscover depth
    #     decorrelation?  The drift from each mask's initialisation is reported next to the correlation metrics.
    dfa = analyze_designs(cfg, device, thetas, os.path.join(out_dir, 'design_analysis'))
    if provenance:
        drift = {}
        for n, rd in provenance.items():
            if n in thetas and os.path.exists(os.path.join(rd, 'config.json')):
                drift[n] = phase_drift(thetas[n], load_json(os.path.join(rd, 'config.json'))['init'], cfg.M)
        dfa['phase_drift_from_init_rad'] = [drift.get(n, float('nan')) for n in dfa.index]
        dfa.to_csv(os.path.join(out_dir, 'design_analysis', 'design_analysis.csv'))
    return df


def write_summary(out_dir, runs_root=None):
    """Markdown digest of the final CSVs (copy-paste ready for the thesis draft)."""
    import pandas as pd
    lines = ['# E2E-openPAM 实验结果汇总（自动生成）', '']
    p = os.path.join(out_dir, 'main_metrics.csv')
    if os.path.exists(p):
        df = pd.read_csv(p)
        for (solver, K), g in df.groupby(['solver', 'K']):
            t = g.pivot_table(index='design', columns='test', values='psnr').round(2)
            lines += [f'## PSNR (dB) — solver `{solver}`, K={K}', '', t.to_markdown(), '']
            t = g.pivot_table(index='design', columns='test', values='ssim').round(4)
            lines += [f'## SSIM — solver `{solver}`, K={K}', '', t.to_markdown(), '']
    p = os.path.join(out_dir, 'paired_bootstrap_vs_openpam.csv')
    if os.path.exists(p):
        c = pd.read_csv(p)
        c = c[c.metric == 'psnr'].round(3)
        cols = ['solver', 'K', 'test', 'design', 'mean_diff', 'ci_lo', 'ci_hi', 'frac_positive', 'n']
        lines += ['## 相对原始 openPAM 相位板的配对差异（PSNR，95% bootstrap CI，按测试体积配对）', '',
                  c[cols].to_markdown(index=False), '']
    p = os.path.join(out_dir, 'seed_summary_vs_openpam.csv')
    if os.path.exists(p):
        c = pd.read_csv(p)
        c = c[c.metric == 'psnr'].round(3)
        cols = ['solver', 'K', 'test', 'family', 'n_seeds', 'mean_diff', 'sd_across_seeds', 'ci_lo', 'ci_hi', 'per_seed']
        lines += ['## 种子级统计（PSNR 差值 vs openPAM；两级 bootstrap：先抽种子再抽体积）', '',
                  c[cols].to_markdown(index=False), '']
    p = os.path.join(out_dir, 'robustness_drop_vs_openpam.csv')
    if os.path.exists(p):
        c = pd.read_csv(p).round(4)
        lines += ['## 鲁棒性：PSNR 下降量（扰动 − 名义）相对 openPAM 的配对差异（>0 表示比 openPAM 更稳健）', '',
                  c[['perturbation', 'design', 'mean_diff', 'ci_lo', 'ci_hi', 'n']].to_markdown(index=False), '']
    p = os.path.join(out_dir, 'inverse_crime_paired_vs_openpam.csv')
    if os.path.exists(p):
        c = pd.read_csv(p).round(3)
        lines += ['## 逆问题罪对照的配对差异（PSNR vs openPAM；fine = 2 倍细网格生成的测量）', '',
                  c[['measurement', 'design', 'mean_diff', 'ci_lo', 'ci_hi', 'n']].to_markdown(index=False), '']
    for name, title, col in [('k_sweep.csv', '求解深度泛化（K sweep）', 'K'), ('noise_sweep.csv', '噪声失配', 'noise_factor'),
                             ('robustness.csv', '系统失配鲁棒性', 'perturbation')]:
        p = os.path.join(out_dir, name)
        if os.path.exists(p):
            d = pd.read_csv(p)
            lines += [f'## {title}（PSNR）', '', d.pivot_table(index='design', columns=col, values='psnr').round(2).to_markdown(), '']
    p = os.path.join(out_dir, 'inverse_crime.csv')
    if os.path.exists(p):
        d = pd.read_csv(p)
        lines += ['## 逆问题罪对照：同模型生成（coarse） vs 2 倍细网格生成（fine）的测量（PSNR）', '',
                  d.pivot_table(index='design', columns='measurement', values='psnr').round(2).to_markdown(), '']
    p = os.path.join(out_dir, 'axial_pairs.csv')
    if os.path.exists(p):
        d = pd.read_csv(p)
        lines += ['## 轴向点对可分辨比例', '', d.pivot_table(index='design', columns='sep_um', values='resolved').round(2).to_markdown(), '']
    p = os.path.join(out_dir, 'design_analysis', 'design_analysis.csv')
    if os.path.exists(p):
        d = pd.read_csv(p, index_col=0)
        keep = [c for c in ['corr_mean_offdiag', 'corr_maxshift_neighbors_1', 'crlb_point_z_mean_um', 'crlb_point_x_mean_um',
                            'optical_to_tof_info_ratio_mean', 'peak_intensity_mean_slab', 'sv_frac_above_0.01',
                            'phase_drift_from_init_rad'] if c in d]
        lines += ['## 相位板物理分析', '', d[keep].round(4).to_markdown(), '']
    if runs_root:
        st = pd.DataFrame(run_status(runs_root))
        if not st.empty:
            lines += ['## 训练运行状态', '', st.round(3).to_markdown(index=False), '']
    path = os.path.join(out_dir, 'summary.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return path
