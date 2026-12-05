# -*- coding: utf-8 -*-
"""
Experiment configuration and builders shared by training and evaluation.

All experiments are fully described by an ExpConfig (saved as config.json in the run directory), so every number
in the thesis can be traced back to a config + a git-free snapshot of this package.
"""
import dataclasses
import json
import math
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch

from . import assets, data, denoisers, designs, optics, physics, solvers


@dataclass
class ExpConfig:
    name: str = 'debug'
    out_root: str = './runs'
    seed: int = 0
    device: str = 'cuda'
    # ---------------- grid / physics (calibrated effective optics, see calibration.py) ----------------
    N: int = 64                      # lateral grid (voxels), periodic
    Nz: int = 160                    # axial grid (ToF samples); 160 keeps the acoustic tail of the slab un-aliased
    dx: float = 2.0                  # um
    dz: float = 3.0                  # um  (= 1.5 um/ns * 2 ns)
    wavelength: float = 0.532        # um
    NA: float = 0.2
    n_medium: float = 1.0            # effective index of the calibrated defocus model
    oversample: int = 3              # voxel integration of the intensity
    psf_power: float = 1.0           # 1: one-photon PA (physical); 2: reproduces openPAM's simulation script
    # PSF engine (see optics.PSFModel; round-1 results used the defaults 'actual' / 'bilinear' / 1)
    pupil_norm: str = 'actual'       # 'actual' | 'nominal' (resampling dips count as lost light)
    pupil_resample: str = 'bilinear' # 'bilinear' | 'pixel' (flat M x M phase pixels, use with pupil_fov=2)
    pupil_fov: int = 1               # field computed on a fov-times larger periodic domain, folded back
    # ---------------- phase mask ----------------
    M: int = 64                      # pupil parameter grid
    phase_param: str = 'pixel'       # 'pixel' | 'zernike'
    init: str = 'openpam'            # see designs.get_design (original openPAM fractional-vortex mask)
    smooth_sigma: float = 0.0        # Gaussian re-parameterisation of the pixel phase (pupil pixels)
    zernike_J: int = 36              # highest Noll index (modes 4..J) for phase_param='zernike'
    # ---------------- solver ----------------
    reg: str = 'l1'                  # 'l1' | 'drunet' | 'ffdnet'
    K: int = 10                      # unrolled iterations in training
    lam: float = 2e-3                # regularisation weight (l1: threshold lam*eta; pnp: sigma = lam*eta)
    x0: str = 'zero'                 # 'zero' | 'adjoint' | 'measurement'
    positivity: bool = False
    learn_phase: bool = True
    learn_lam: bool = False
    learn_eta: bool = False
    learn_beta: bool = False
    model_dir: str = './model_zoo'   # where drunet_gray.pth / ffdnet_gray.pth live (downloaded if missing)
    amp: bool = True                 # autocast for the denoiser (GPU only)
    amp_dtype: str = 'fp16'          # 'fp16' (T4/V100) | 'bf16' (A100/L4/H100)
    den_chunk: int = 64              # slices per denoiser call (each chunk is checkpointed -> bounded memory)
    ckpt: bool = True                # gradient checkpointing per iteration
    grad_last: int = 0               # >0: truncated backprop through the last grad_last iterations only
    # ---------------- noise ----------------
    noise_rel: float = 0.03          # sigma_abs = noise_rel * (median peak |A_gauss x| over the reference set)
    noise_aug: Tuple[float, float] = (0.5, 2.0)   # training: sigma ~ log-uniform(lo, hi) * sigma_abs
    sigma_abs: Optional[float] = None             # filled in by calibrate_noise (same for every design!)
    # ---------------- data ----------------
    train_kind: str = 'mixed'
    slab: int = 40                   # objects within z_focus +- slab slices
    batch: int = 4
    n_val: int = 12
    val_kind: str = 'mixed'
    # ---------------- optimisation ----------------
    steps: int = 1500
    lr_phase: float = 0.03
    lr_lam: float = 0.02
    lr_eta: float = 0.02
    lr_beta: float = 0.02
    warmup: int = 50
    grad_clip: float = 0.0           # 0 = off (gradient norm clipping on the phase)
    loss: str = 'l1'                 # 'l1' | 'mse' | 'l1+ssim'
    ssim_weight: float = 0.2
    corr_weight: float = 0.0         # optional PSF depth-decorrelation prior (section 23.1 of the plan)
    smooth_weight: float = 0.0       # optional phase smoothness 1 - cos(grad theta)
    eval_every: int = 100
    ckpt_every: int = 100
    log_every: int = 10
    K_eval: Tuple[int, ...] = (10, 30)
    init_from: Optional[str] = None  # run dir of a previous stage: phase (and solver params) initialised from it

    def run_dir(self):
        return os.path.join(self.out_root, self.name)

    def to_dict(self):
        return dataclasses.asdict(self)

    def save(self, path=None):
        path = path or os.path.join(self.run_dir(), 'config.json')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @staticmethod
    def load(path):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        for k in ('noise_aug', 'K_eval'):
            if k in d and d[k] is not None:
                d[k] = tuple(d[k])
        known = {f.name for f in dataclasses.fields(ExpConfig)}
        return ExpConfig(**{k: v for k, v in d.items() if k in known})

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


# ----------------------------------------------------------------------------------------------------------------
def hardware_amp_dtype():
    """Autocast dtype for the CURRENT GPU: bf16 only with native support (compute capability >= 8.0); fp16
    otherwise.  (torch.cuda.is_bf16_supported() also counts emulated bf16, e.g. True on a T4.)"""
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return 'bf16'
    return 'fp16'


def adapt_to_hardware(cfg):
    """Hardware fields are not part of the experiment: when a saved config is reused (resume, progressive stages,
    evaluation) on another Colab GPU, re-derive them from the current machine."""
    dev = 'cpu' if (cfg.device == 'cpu' or not torch.cuda.is_available()) else 'cuda'
    return cfg.replace(amp_dtype=hardware_amp_dtype(), device=dev)


def get_device(cfg):
    if cfg.device == 'cuda' and not torch.cuda.is_available():
        print('[pipeline] CUDA not available -> CPU')
        return torch.device('cpu')
    return torch.device(cfg.device)


def build_physics(cfg, device):
    psfm = optics.PSFModel(cfg.N, cfg.Nz, cfg.wavelength, cfg.NA, cfg.n_medium, cfg.dx, cfg.dz,
                           oversample=cfg.oversample, psf_power=cfg.psf_power, pupil_norm=cfg.pupil_norm,
                           resample=cfg.pupil_resample, fov=cfg.pupil_fov).to(device)
    ht = physics.normalize_ht(assets.load_ht_raw())
    op = physics.OpenPAMOperator(ht, cfg.Nz, cfg.N, device)
    op.set_psf(psfm(designs.get_design('gauss', cfg.M).to(device)))
    L = op.lipschitz()                 # phase independent for energy-normalised PSFs (tested)
    return psfm, op, L


def build_mask(cfg, device, theta_init=None):
    th = designs.get_design(cfg.init, cfg.M) if theta_init is None else theta_init
    zmodes = tuple(range(4, cfg.zernike_J + 1))
    m = optics.PhaseMask(cfg.M, cfg.phase_param, init=th, smooth_sigma=cfg.smooth_sigma, zernike_modes=zmodes)
    m = m.to(device)
    for p in m.parameters():
        p.requires_grad_(cfg.learn_phase)
    return m


_DENOISER_CACHE = {}


def build_denoiser(cfg, device):
    if cfg.reg == 'l1':
        return None
    key = (cfg.reg, str(device), cfg.amp, cfg.amp_dtype, cfg.den_chunk)
    if key not in _DENOISER_CACHE:
        _DENOISER_CACHE[key] = denoisers.load_denoiser(cfg.reg, cfg.model_dir, device, amp=cfg.amp,
                                                       amp_dtype=cfg.amp_dtype, chunk=cfg.den_chunk)
    return _DENOISER_CACHE[key]


def build_solver(cfg, L, device, denoiser=None, K=None):
    reg = 'l1' if cfg.reg == 'l1' else 'pnp'
    if reg == 'pnp' and denoiser is None:
        denoiser = build_denoiser(cfg, device)
    s = solvers.UnrolledFISTA(K or cfg.K, L, reg=reg, denoiser=denoiser, lam=cfg.lam, learn_lam=cfg.learn_lam,
                              learn_eta=cfg.learn_eta, learn_beta=cfg.learn_beta, init=cfg.x0,
                              positivity=cfg.positivity, ckpt=cfg.ckpt, grad_last=cfg.grad_last)
    return s.to(device)


def phantom_generator(cfg, device):
    return data.PhantomGenerator(cfg.N, cfg.Nz, cfg.dx, cfg.dz, slab=cfg.slab, device=device)


def roi(cfg, margin=8):
    zf = cfg.Nz // 2
    return (max(0, zf - cfg.slab - margin), min(cfg.Nz, zf + cfg.slab + margin + 1))


def calibrate_noise(cfg, device, n_ref=16):
    """Absolute noise std shared by all designs: noise_rel * median_i max|A_gauss x_i| over a fixed reference set
    (validation phantoms of cfg.val_kind -- 'mixed' in rounds 1-3, 'fine_mixed' in the fine setting).  Deterministic
    for a given grid -> identical across runs."""
    psfm, op, _ = build_physics(cfg, device)
    gen = phantom_generator(cfg, device)
    peaks = []
    with torch.no_grad():
        for i in range(n_ref):
            x = gen(cfg.val_kind, data.SPLIT_OFFSETS['val'] + 500_000 + i)[0][None]
            peaks.append(float(op.A(x).abs().max()))
    peaks = torch.tensor(peaks)
    return float(cfg.noise_rel * peaks.median())


def strip_denoiser(sd):
    return {k: v for k, v in sd.items() if not k.startswith('denoiser.')}
