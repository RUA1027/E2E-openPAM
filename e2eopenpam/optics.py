# -*- coding: utf-8 -*-
"""
Differentiable optical layer of E2E-openPAM:  phase mask theta  ->  3D excitation PSF g_theta(x, y, z).

Physics (scalar, monochromatic, one-photon excitation, intensity PSF):
    P(f)      = A(f) * exp(i * theta(f))                         pupil field, |f| <= NA / lambda
    U_z(r)    = IFT{ P(f) * exp(i * 2*pi * z * (sqrt((n/lambda)^2 - |f|^2) - n/lambda)) }
    g_z(r)    = |U_z(r)|^2   (integrated over each voxel, normalised so that sum_r g_z(r) = 1)

Two numerical engines are provided:
  * PSFModel         ("fft_box", default for E2E):  oversampled FFT on the periodic lateral grid of the volume,
                     voxel (box) integration of the intensity, Parseval energy normalisation.  Energy is exactly
                     conserved for every phase mask, so the optimiser cannot "create" light by scattering it out
                     of a cropped window (a loophole of crop-then-renormalise).  Lateral boundary is periodic,
                     consistent with the FFT-based openPAM operator.
  * psf_mft_point    ("mft_point", for calibration): matrix Fourier transform (chirp-z equivalent) evaluated on an
                     arbitrary W x W window with point sampling and per-slice window normalisation; this reproduces
                     the PSF stacks shipped with openPAM (see calibration.py) and is used for phase retrieval.

The phase mask is always defined on a fixed M x M *normalised* pupil grid (pupil radius = 1), independent of the
volume size, and resampled differentiably (bilinear grid_sample) onto whatever pupil sampling an engine needs.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------------------------------
# Normalised pupil grid and analytic phase masks
# --------------------------------------------------------------------------------------------------------------------
def pupil_grid(M, device=None, dtype=torch.float32):
    """Pixel-centre coordinates of an M x M grid covering [-1, 1]^2 (pixel edges at +-1).

    Returns u (x / columns), v (y / rows), rho, phi, each of shape (M, M)."""
    c = (torch.arange(M, device=device, dtype=dtype) - (M - 1) / 2.0) / (M / 2.0)
    v, u = torch.meshgrid(c, c, indexing='ij')
    rho = torch.sqrt(u ** 2 + v ** 2)
    phi = torch.atan2(v, u)
    return u, v, rho, phi


def noll_to_nm(j):
    """Noll index (j >= 1) -> radial order n and azimuthal frequency m (signed)."""
    if j < 1:
        raise ValueError('Noll index starts at 1')
    n = 0
    j1 = j - 1
    while j1 > n:
        n += 1
        j1 -= n
    m = (-1) ** j * ((n % 2) + 2 * int((j1 + ((n + 1) % 2)) / 2.0))
    return n, m


def zernike(j, rho, phi):
    """Noll-normalised Zernike polynomial Z_j on the unit disc (zero outside)."""
    n, m = noll_to_nm(j)
    ma = abs(m)
    R = torch.zeros_like(rho)
    for k in range((n - ma) // 2 + 1):
        c = (-1) ** k * math.factorial(n - k) / (
            math.factorial(k) * math.factorial((n + ma) // 2 - k) * math.factorial((n - ma) // 2 - k))
        R = R + c * rho ** (n - 2 * k)
    if m == 0:
        Z = math.sqrt(n + 1) * R
    elif m > 0:
        Z = math.sqrt(2 * (n + 1)) * R * torch.cos(ma * phi)
    else:
        Z = math.sqrt(2 * (n + 1)) * R * torch.sin(ma * phi)
    return Z * (rho <= 1).to(rho.dtype)


def mask_flat(M):
    """Clear pupil (conventional Gaussian-focus OR-PAM)."""
    return torch.zeros(M, M)


def mask_fractional_vortex(M, charge=1.5, orientation=0.0):
    """Fractional spiral phase  theta = charge * ((phi - orientation) mod 2*pi).

    A non-integer charge leaves a radial phase step of 2*pi*frac(charge) along phi = orientation, which breaks the
    rotational symmetry of the vortex focus and makes the PSF rotate / change shape with defocus."""
    _, _, _, phi = pupil_grid(M, dtype=torch.float64)
    th = charge * torch.remainder(phi - orientation, 2 * math.pi)
    return th.float()


def _genlaguerre(p, a, x):
    """Generalised Laguerre polynomial L_p^a(x) by the three-term recurrence."""
    if p == 0:
        return torch.ones_like(x)
    L0 = torch.ones_like(x)
    L1 = 1.0 + a - x
    for k in range(1, p):
        L0, L1 = L1, ((2 * k + 1 + a - x) * L1 - (k + a) * L0) / (k + 1)
    return L1


def mask_double_helix_gl(M, modes=((1, 1), (5, 3), (9, 5), (13, 7), (17, 9)), w0=0.45, weights=None):
    """Phase of a superposition of Gauss-Laguerre modes GL(n, m) (n = 2p + |m| total order, m azimuthal index)
    lying on a line in the (n, m) plane.

    Following the rotating-PSF construction of Piestun et al. / Pavani & Piestun (2008), modes
    (n, m) = (1, 1), (5, 3), (9, 5), (13, 7), (17, 9) (azimuthal step Delta m = 2, Gouy-phase step Delta n = 4)
    give two intensity lobes that rotate with defocus (double helix).  Only the phase of the superposition is kept
    (phase-only mask); this is an *analytic starting point*, not the efficiency-optimised DH mask of Pavani &
    Piestun (which used iterative optimisation)."""
    u, v, rho, phi = pupil_grid(M, dtype=torch.float64)
    weights = weights or [1.0] * len(modes)
    field = torch.zeros(M, M, dtype=torch.complex128)
    for (n, m), wgt in zip(modes, weights):
        if n < abs(m) or (n - abs(m)) % 2:
            raise ValueError(f'invalid Gauss-Laguerre mode (n={n}, m={m}): need n >= |m| and n - |m| even')
        p = (n - abs(m)) // 2
        r2 = (rho / w0) ** 2
        amp = (math.sqrt(2) * rho / w0) ** abs(m) * _genlaguerre(p, abs(m), 2 * r2) * torch.exp(-r2)
        amp = amp / (amp.abs().max() + 1e-12)
        field = field + wgt * amp * torch.exp(1j * m * phi)
    return torch.angle(field).float()


def wrap_phase(theta):
    """Wrap a phase map into [0, 2*pi) (for display / fabrication)."""
    return torch.remainder(theta, 2 * math.pi)


def quantize_phase(theta, levels):
    """Hard quantisation to `levels` equally spaced phase levels in [0, 2*pi) (fabrication / SLM model)."""
    step = 2 * math.pi / levels
    return torch.round(wrap_phase(theta) / step) * step


# --------------------------------------------------------------------------------------------------------------------
# Trainable phase mask
# --------------------------------------------------------------------------------------------------------------------
def _gaussian_kernel1d(sigma, device=None):
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


class PhaseMask(nn.Module):
    """Residual phase parameterisation on an M x M normalised pupil grid:

        theta = theta_0  +  sum_j c_j Z_j  +  S_sigma * delta

    theta_0 : fixed hand design (e.g. the openPAM fractional-vortex mask), stored as a buffer.  Keeping it explicit
              preserves its phase singularities, which a smooth Zernike basis cannot represent.
    c_j     : Zernike coefficients (Noll j in `zernike_modes`; piston/tip/tilt excluded by default), param in
              {'zernike', 'zernike+pixel'}; start at 0.
    delta   : free per-pixel residual, param in {'pixel', 'zernike+pixel'}; start at 0; optional Gaussian smoothing
              re-parameterisation S_sigma (suppresses high pupil frequencies).
    theta is unconstrained in R during training (exp(i theta) is 2*pi periodic); wrap only for display/fabrication.
    """

    def __init__(self, M=64, param='pixel', init=None, smooth_sigma=0.0, zernike_modes=tuple(range(4, 37))):
        super().__init__()
        if param not in ('pixel', 'zernike', 'zernike+pixel'):
            raise ValueError(f'unknown phase parameterisation {param}')
        self.M = M
        self.param = param
        self.smooth_sigma = float(smooth_sigma)
        _, _, rho, phi = pupil_grid(M)
        self.register_buffer('aperture', (rho <= 1.0).float())
        # a COMPLEX init is a fixed pupil field A e^{i phi} (e.g. a shaped beam); the learned residual is then applied
        # as an extra phase factor e^{i delta}.  A real init is a phase map (the usual case).
        if init is None:
            init = torch.zeros(M, M)
        else:
            init = torch.as_tensor(init).clone()
            init = init.to(torch.complex64) if torch.is_complex(init) else init.float()
        if init.shape != (M, M):
            raise ValueError(f'init phase must be {M}x{M}, got {tuple(init.shape)}')
        self.register_buffer('base', init)
        if 'pixel' in param:
            self.delta = nn.Parameter(torch.zeros(M, M))
        if 'zernike' in param:
            self.register_buffer('basis', torch.stack([zernike(j, rho, phi) for j in zernike_modes]))
            self.zernike_modes = tuple(zernike_modes)
            self.coef = nn.Parameter(torch.zeros(len(zernike_modes)))

    def residual(self):
        """theta - theta_0 (the learned part)."""
        r = torch.zeros_like(self.base)
        if 'pixel' in self.param:
            d = self.delta
            if self.smooth_sigma > 0:
                k = _gaussian_kernel1d(self.smooth_sigma, d.device)
                p = (k.numel() - 1) // 2
                t = d[None, None]
                t = F.conv2d(F.pad(t, (p, p, 0, 0), mode='replicate'), k.view(1, 1, 1, -1))
                t = F.conv2d(F.pad(t, (0, 0, p, p), mode='replicate'), k.view(1, 1, -1, 1))
                d = t[0, 0]
            r = r + d
        if 'zernike' in self.param:
            r = r + torch.einsum('j,jhw->hw', self.coef, self.basis)
        return r * self.aperture

    def forward(self):
        if torch.is_complex(self.base):
            return self.base * torch.exp(1j * self.residual()) * self.aperture
        return (self.base + self.residual()) * self.aperture


# --------------------------------------------------------------------------------------------------------------------
# Physical PSF engine for E2E training (periodic, voxel-integrated, energy conserving)
# --------------------------------------------------------------------------------------------------------------------
_WARNED = set()


class PSFModel(nn.Module):
    """3D excitation PSF on the (periodic) voxel grid of the reconstruction volume.

    Args:
        N, Nz        : lateral and axial grid size of the volume (PSF has the same lateral size, origin at [0, 0]).
        wavelength_um, NA, n_medium : optics.  NOTE: the default effective parameters (0.532 um, NA 0.2, n = 1,
                       dx = 2 um, dz = 3 um) were *calibrated* so that a clear pupil reproduces the Gaussian PSF
                       stack shipped with openPAM (cosine similarity > 0.999 near focus, see calibration.py).
        dx_um, dz_um : voxel size (dz = speed of sound * ToF sampling = 1.5 um/ns * 2 ns).
        z_focus      : index of the focal plane along z (default Nz // 2).
        oversample   : odd integer q; the field is computed on a q-times finer lateral grid and the intensity is
                       integrated over each voxel (box filter).  q = 3 makes the intensity alias-free for NA 0.2.
        apodization  : None (uniform pupil) or 1/e^2 radius of a Gaussian pupil amplitude in pupil units.
        nonparaxial  : use the exact angular-spectrum defocus kernel (default) or the paraxial (Fresnel) one.
        pupil_norm   : 'actual' (default, used for all round-1 results): every slice is normalised by the energy of
                       the RESAMPLED pupil field, so amplitude dips created by the resampling cost nothing.
                       'nominal': normalised by the energy the pupil would have without phase-induced dips (the clear
                       aperture for a phase-only mask, the resampled |A| for a complex pupil), so light removed by
                       the resampling counts as lost (worst case: diffracted light leaves the system).
        resample     : 'bilinear' (default) or 'pixel' (nearest neighbour = the mask is a grid of flat M x M phase
                       pixels with 100 % fill factor; |P| stays 1, no light is removed).  Use 'pixel' with fov >= 2.
        fov          : integer s >= 1.  The field is computed on an s-times larger periodic lateral domain (finer pupil
                       sampling: ~3 FFT samples per mask pixel for s = 2) and the intensity is folded back onto the
                       N x N periodic grid -- exact for the periodic objects of this model.  With resample='pixel'
                       this places the diffraction orders of the pixel structure (ghost spots ~ +-42 um) where a real
                       pixelated plate would put them.

    forward(theta_M) -> g  of shape (Nz, N, N); with pupil_norm='actual' every slice sums to 1 (Parseval), with
    'nominal' to the pupil transmission T <= 1.  theta_M may be real (phase, rad) or complex (pupil field A e^{i phi},
    e.g. an under-filled / Gaussian beam: lossless beam shaping, normalised by its own energy).
    """

    def __init__(self, N, Nz, wavelength_um=0.532, NA=0.2, n_medium=1.0, dx_um=2.0, dz_um=3.0, z_focus=None,
                 oversample=3, apodization=None, nonparaxial=True, psf_power=1.0, pupil_norm='actual',
                 resample='bilinear', fov=1):
        super().__init__()
        if oversample % 2 != 1:
            raise ValueError('oversample must be odd so that voxels stay centred on the optical axis')
        if pupil_norm not in ('actual', 'nominal'):
            raise ValueError(f'unknown pupil_norm {pupil_norm}')
        if resample not in ('bilinear', 'pixel'):
            raise ValueError(f'unknown resample {resample}')
        if int(fov) < 1:
            raise ValueError('fov must be an integer >= 1')
        # psf_power = 1: one-photon excitation (physical).  psf_power = 2 reproduces the openPAM simulation script,
        # which squares the (already intensity) PSF stacks ("nonlinear_pow = 2") -> an I^2, two-photon-like PSF.
        self.psf_power = float(psf_power)
        self.pupil_norm, self.resample, self.fov = pupil_norm, resample, int(fov)
        self.N, self.Nz, self.q = int(N), int(Nz), int(oversample)
        self.wavelength, self.NA, self.n = float(wavelength_um), float(NA), float(n_medium)
        self.dx, self.dz = float(dx_um), float(dz_um)
        self.z_focus = float(Nz // 2 if z_focus is None else z_focus)
        self.Nf = self.q * self.N                     # fine lateral grid the intensity is folded onto
        Nf = self.Ns = self.fov * self.Nf             # grid of the field computation (pupil sampling 1 / (fov N dx))
        fmax = self.NA / self.wavelength
        f = torch.fft.fftfreq(Nf, d=self.dx / self.q, dtype=torch.float64)          # cycles / um
        FY, FX = torch.meshgrid(f, f, indexing='ij')
        fr2 = FX ** 2 + FY ** 2
        aperture = (fr2 <= fmax ** 2)
        amp = aperture.double()
        if apodization is not None:
            amp = amp * torch.exp(-2.0 * fr2 / (fmax * apodization) ** 2)
        self.register_buffer('pupil_amp', amp.float())
        self.register_buffer('aperture_f', aperture.float())
        # sampling grid of the normalised pupil coordinates (x -> columns, y -> rows) for grid_sample
        grid = torch.stack([FX / fmax, FY / fmax], dim=-1).float()
        self.register_buffer('grid', grid[None])                                      # (1, Nf, Nf, 2)
        z = (torch.arange(self.Nz, dtype=torch.float64) - self.z_focus) * self.dz      # um, depth from focus
        k0 = self.n / self.wavelength
        if nonparaxial:
            kz = 2 * math.pi * (torch.sqrt(torch.clamp(k0 ** 2 - fr2, min=0.0)) - k0)
        else:
            kz = -math.pi * self.wavelength * fr2 / self.n
        # slice by slice (same float64 arithmetic as the former one-shot expression): the peak host memory stays at one
        # complex128 slice instead of several (Nz, Ns, Ns) complex128 temporaries -- matters for fov = 2 on fine grids
        defocus = torch.empty(self.Nz, Nf, Nf, dtype=torch.complex64)
        for i in range(self.Nz):
            defocus[i] = (torch.exp(1j * kz * z[i]) * aperture).to(torch.complex64)
        self.register_buffer('defocus', defocus)                                       # (Nz, Ns, Ns)
        self.energy_norm = float(Nf * Nf / torch.sum(amp ** 2).item())
        # Nyquist check of the defocus chirp on the pupil grid (wrap-around of strongly defocused PSFs)
        zmax = float(z.abs().max())
        self.max_unaliased_depth_um = self.fov * self.N * self.dx / (2 * self.NA)
        key = (self.N, self.Nz, self.dx, self.dz, self.NA, self.fov)
        if zmax > self.max_unaliased_depth_um and key not in _WARNED:
            _WARNED.add(key)
            print(f'[PSFModel] warning: |z| up to {zmax:.0f} um exceeds the alias-free defocus range '
                  f'{self.max_unaliased_depth_um:.0f} um for this lateral field; far slices will wrap laterally '
                  f'(harmless if no object lies there).')

    def _resample(self, chans):
        mode = 'bilinear' if self.resample == 'bilinear' else 'nearest'
        return F.grid_sample(chans, self.grid, mode=mode, padding_mode='border', align_corners=False)[0]

    def pupil_field(self, theta_M):
        """Complex pupil field P = A * exp(i theta) on the FFT pupil grid.

        The M x M mask is resampled by bilinear interpolation of the COMPLEX field (cos theta, sin theta), not of
        theta itself: theta is kept unwrapped during training and hand designs contain 2*pi*l phase cuts (vortices),
        so interpolating theta would smear every cut into spurious intermediate phases and make the PSF depend on
        the (physically irrelevant) 2*pi representation of the mask.  Interpolating exp(i theta) is exactly
        invariant to theta -> theta + 2*pi*k.  The amplitude dip it produces at sharp phase steps is renormalised
        away with pupil_norm='actual' and counted as lost light with 'nominal' (see norm_factor).
        A complex theta_M is taken as the pupil field itself (real and imaginary parts are resampled)."""
        if torch.is_complex(theta_M):
            t = theta_M[None, None]
            ch = torch.cat([t.real, t.imag], 1).to(self.grid.dtype)
        else:
            t = theta_M[None, None].to(self.grid.dtype)      # follows the module precision (float64 in tests)
            ch = torch.cat([torch.cos(t), torch.sin(t)], 1)
        cs = self._resample(ch)
        return self.pupil_amp * torch.complex(cs[0], cs[1])                            # (Ns, Ns)

    def nominal_energy(self, theta_M):
        """Pupil energy without phase-induced resampling dips: clear aperture for a phase mask, resampled |A| for a
        complex pupil (the beam-shaping amplitude is part of the design, not a loss)."""
        if torch.is_complex(theta_M):
            a = self._resample(theta_M.abs()[None, None].to(self.grid.dtype))[0]
            return torch.sum((self.pupil_amp * a) ** 2 * self.aperture_f)
        return torch.sum(self.pupil_amp ** 2 * self.aperture_f)

    def energy_norm_for(self, P):
        """Parseval: sum_x |ifft2(P D_z)|^2 = sum_f |P|^2 / Ns^2 for every z (|D_z| = aperture)."""
        e = torch.sum((P.real ** 2 + P.imag ** 2) * self.aperture_f)
        return (self.Ns * self.Ns) / e

    def norm_factor(self, theta_M, P):
        """Intensity scale applied after the voxel integration (see pupil_norm)."""
        if self.pupil_norm == 'actual':
            return self.energy_norm_for(P)
        return (self.Ns * self.Ns) / self.nominal_energy(theta_M)

    @torch.no_grad()
    def transmission(self, theta_M):
        """Fraction of the nominal pupil energy that survives the resampling (1 for smooth masks)."""
        P = self.pupil_field(theta_M)
        e = torch.sum((P.real ** 2 + P.imag ** 2) * self.aperture_f)
        return float(e / self.nominal_energy(theta_M))

    def pupil_phase(self, theta_M):
        """Phase of the resampled pupil field (for display)."""
        return torch.angle(self.pupil_field(theta_M))

    def field(self, theta_M, z_index=None):
        P = self.pupil_field(theta_M)
        D = self.defocus if z_index is None else self.defocus[z_index]
        return torch.fft.ifft2(P[None] * D), P                                         # (Z, Ns, Ns)

    def box(self, Inten):
        """Fold the fov x fov periodic domain onto the N x N grid (exact for periodic objects), then voxel
        integration: voxel j collects fine samples j*q - q//2 ... j*q + q//2 (centred on the voxel)."""
        q, N, s, Nf = self.q, self.N, self.fov, self.Nf
        if s > 1:
            # FFT layout (origin at index 0): fine sample i lands on i mod Nf
            Inten = Inten.reshape(Inten.shape[0], s, Nf, s, Nf).sum(dim=(1, 3))
        if q > 1:
            Inten = torch.roll(Inten, shifts=(q // 2, q // 2), dims=(-2, -1))
            Inten = Inten.reshape(Inten.shape[0], N, q, N, q).sum(dim=(2, 4))
        return Inten

    def forward(self, theta_M, z_index=None):
        U, P = self.field(theta_M, z_index)
        Inten = self.box(U.real ** 2 + U.imag ** 2)
        if self.psf_power != 1.0:
            # on the full periodic grid per-slice normalisation == energy normalisation (no light can leave)
            Inten = Inten ** self.psf_power
            Inten = Inten / Inten.sum(dim=(-2, -1), keepdim=True)
            if self.pupil_norm == 'nominal':
                Inten = Inten * (self.energy_norm_for(P) / self.norm_factor(theta_M, P)) ** (-self.psf_power)
            return Inten
        return Inten * self.norm_factor(theta_M, P)

    @staticmethod
    def centered(g):
        """FFT-origin layout -> centred layout (for display)."""
        return torch.fft.fftshift(g, dim=(-2, -1))


# --------------------------------------------------------------------------------------------------------------------
# Calibration engine: point-sampled PSF on an arbitrary window (matrix Fourier transform)
# --------------------------------------------------------------------------------------------------------------------
def psf_mft_point(theta_M, z_um, W, wavelength_um=0.532, NA=0.2, n_medium=1.0, dx_um=2.0, center=None,
                  apodization=None, normalize='window', nonparaxial=True):
    """Point-sampled intensity PSF on a W x W window via a matrix Fourier transform (exact DTFT evaluation).

    Args:
        theta_M : (M, M) phase on the normalised pupil grid (the pupil is sampled at those M x M points).
        z_um    : 1D tensor of defocus distances (um).
        center  : optical-axis position in window pixel units (default (W - 1) / 2, i.e. between pixels for even W,
                  which matches the openPAM PSF stacks whose energy centroid is at 17.5 for W = 36).
        normalize : 'window' (each slice sums to 1 inside the window, as in openPAM) or 'none'.
    Returns: (Z, W, W) tensor.
    """
    M = theta_M.shape[-1]
    dev = theta_M.device
    u, v, rho, _ = pupil_grid(M, device=dev, dtype=torch.float64)
    fmax = NA / wavelength_um
    amp = (rho <= 1).double()
    if apodization is not None:
        amp = amp * torch.exp(-2.0 * rho ** 2 / apodization ** 2)
    c = (W - 1) / 2.0 if center is None else center
    x = (torch.arange(W, device=dev, dtype=torch.float64) - c) * dx_um                  # um
    fu = u[0] * fmax                                                                    # (M,) cycles/um along x
    E = torch.exp(2j * math.pi * x[:, None] * fu[None, :])                              # (W, M)
    fr2 = (u * fmax) ** 2 + (v * fmax) ** 2
    k0 = n_medium / wavelength_um
    if nonparaxial:
        kz = 2 * math.pi * (torch.sqrt(torch.clamp(k0 ** 2 - fr2, min=0.0)) - k0)
    else:
        kz = -math.pi * wavelength_um * fr2 / n_medium
    z = torch.as_tensor(z_um, device=dev, dtype=torch.float64)
    P = amp * torch.exp(1j * theta_M.to(torch.float64))                                 # (M, M)
    Pz = P[None] * torch.exp(1j * kz[None] * z[:, None, None])                          # (Z, M, M)
    U = E[None] @ Pz @ E.T[None]                                                        # (Z, W, W)  rows=y, cols=x
    Inten = (U.real ** 2 + U.imag ** 2)
    if normalize == 'window':
        Inten = Inten / Inten.sum(dim=(-2, -1), keepdim=True)
    return Inten.float()


# --------------------------------------------------------------------------------------------------------------------
# PSF analysis utilities
# --------------------------------------------------------------------------------------------------------------------
def depth_correlation_matrix(g, eps=1e-12):
    """Normalised zero-shift cross-correlation C_ij = <g_i, g_j> / (|g_i| |g_j|) between depth slices (Z, H, W)."""
    v = g.reshape(g.shape[0], -1).double()
    v = v / (v.norm(dim=1, keepdim=True) + eps)
    return (v @ v.T).float()


def depth_correlation_matrix_maxshift(g, eps=1e-12):
    """Like depth_correlation_matrix but maximised over all (circular) lateral shifts -- a shift-invariant measure
    of how distinguishable two depth slices are irrespective of where the object sits laterally."""
    gc = g.double() - g.double().mean(dim=(-2, -1), keepdim=True)
    G = torch.fft.rfft2(gc)
    nrm = gc.flatten(1).norm(dim=1)
    Z = g.shape[0]
    C = torch.zeros(Z, Z, dtype=torch.float64, device=g.device)
    for i in range(Z):
        xc = torch.fft.irfft2(G[i:i + 1] * torch.conj(G), s=g.shape[-2:])               # (Z, H, W)
        C[i] = xc.flatten(1).amax(dim=1) / (nrm[i] * nrm + eps)
    return C.float()
