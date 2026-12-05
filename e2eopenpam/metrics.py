# -*- coding: utf-8 -*-
"""
Evaluation metrics for 3D reconstructions and for phase-mask / operator analysis.

Conventions (stated explicitly because they change the numbers):
  * ground truth x_gt in [0, 1] (max = 1 per volume), physical scale -- the reconstruction is NOT re-normalised
    unless `scale_invariant=True` (then the least-squares optimal scale a* = <x, gt>/<x, x> is applied first);
  * the reconstruction is clamped to >= 0 before metrics (openPAM keeps the positive part of the solution);
  * metrics are computed inside an ROI = object slab +/- `margin` slices (the empty part of the volume would
    otherwise inflate PSNR/SSIM); NMSE uses the same ROI.
"""
import math

import torch
import torch.nn.functional as F


def _roi(x, roi):
    if roi is None:
        return x
    z0, z1 = roi
    return x[..., int(z0):int(z1), :, :]


def prep(x, gt, roi=None, clamp=True, scale_invariant=False):
    x = _roi(x, roi)
    gt = _roi(gt, roi)
    if clamp:
        x = torch.clamp(x, min=0.0)
    if scale_invariant:
        dims = tuple(range(1, x.dim()))
        a = torch.sum(x * gt, dim=dims, keepdim=True) / torch.sum(x * x, dim=dims, keepdim=True).clamp_min(1e-12)
        x = a * x
    return x, gt


def psnr(x, gt, data_range=1.0):
    dims = tuple(range(1, x.dim()))
    mse = torch.mean((x - gt) ** 2, dim=dims)
    return 10 * torch.log10(data_range ** 2 / mse.clamp_min(1e-20))


def nmse(x, gt):
    dims = tuple(range(1, x.dim()))
    return torch.sum((x - gt) ** 2, dim=dims) / torch.sum(gt ** 2, dim=dims).clamp_min(1e-20)


def mae(x, gt):
    dims = tuple(range(1, x.dim()))
    return torch.mean(torch.abs(x - gt), dim=dims)


def _gauss3d(sigma=1.5, size=7, device=None):
    r = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-r ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return g


def ssim3d(x, gt, data_range=1.0, sigma=1.5, size=7):
    """Mean 3D SSIM with a separable Gaussian window (Wang et al. 2004 constants K1=0.01, K2=0.03)."""
    if x.dim() == 3:
        x, gt = x[None], gt[None]
    g = _gauss3d(sigma, size, x.device)
    pad = size // 2

    def filt(v):
        v = v[:, None]
        v = F.conv3d(F.pad(v, (0, 0, 0, 0, pad, pad), mode='replicate'), g.view(1, 1, -1, 1, 1))
        v = F.conv3d(F.pad(v, (0, 0, pad, pad, 0, 0), mode='replicate'), g.view(1, 1, 1, -1, 1))
        v = F.conv3d(F.pad(v, (pad, pad, 0, 0, 0, 0), mode='replicate'), g.view(1, 1, 1, 1, -1))
        return v[:, 0]

    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu1, mu2 = filt(x), filt(gt)
    s11 = filt(x * x) - mu1 ** 2
    s22 = filt(gt * gt) - mu2 ** 2
    s12 = filt(x * gt) - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s11 + s22 + C2))
    return ssim_map.mean(dim=tuple(range(1, ssim_map.dim())))


def all_metrics(x, gt, roi=None, scale_invariant=False):
    """Dict of batch-averaged metrics (python floats) plus per-sample tensors."""
    xr, gr = prep(x, gt, roi, clamp=True, scale_invariant=scale_invariant)
    out = {'psnr': psnr(xr, gr), 'ssim': ssim3d(xr, gr), 'nmse': nmse(xr, gr), 'mae': mae(xr, gr)}
    return {k: v.detach().cpu() for k, v in out.items()}


# --------------------------------------------------------------------------------------------------------------------
# Resolution analysis on dedicated targets
# --------------------------------------------------------------------------------------------------------------------
def fwhm_1d(profile, spacing=1.0):
    """FWHM of the main peak of a 1D non-negative profile by linear interpolation of the half-maximum crossings."""
    p = profile.detach().double().cpu()
    i = int(torch.argmax(p))
    pk = float(p[i])
    if pk <= 0:
        return float('nan')
    half = pk / 2
    l = i
    while l > 0 and p[l] > half:
        l -= 1
    r = i
    while r < p.numel() - 1 and p[r] > half:
        r += 1
    if p[l] > half or p[r] > half:
        return float('nan')                        # profile does not fall below half max inside the window
    xl = l + (half - p[l]) / (p[l + 1] - p[l])
    xr = r - 1 + (p[r - 1] - half) / (p[r - 1] - p[r])
    return float((xr - xl) * spacing)


def bead_fwhm(recon, beads, dx=2.0, dz=3.0, win_xy=6, win_z=12):
    """Lateral (x) and axial FWHM (um) of isolated beads (bead_grid targets). Returns list of dicts with depth."""
    r = torch.clamp(recon, min=0)
    Nz, Ny, Nx = r.shape
    out = []
    for b in beads:
        iz, iy, ix = int(b['iz']), int(b['iy']), int(b['ix'])
        z0, z1 = max(0, iz - win_z), min(Nz, iz + win_z + 1)
        y0, y1 = max(0, iy - win_xy), min(Ny, iy + win_xy + 1)
        x0, x1 = max(0, ix - win_xy), min(Nx, ix + win_xy + 1)
        sub = r[z0:z1, y0:y1, x0:x1]
        if sub.max() <= 0:
            out.append({'iz': iz, 'fwhm_x': float('nan'), 'fwhm_y': float('nan'), 'fwhm_z': float('nan'),
                        'peak_shift_z': float('nan'), 'peak_shift_xy': float('nan')})
            continue
        kz, ky, kx = [int(v) for v in torch.nonzero(sub == sub.max())[0]]
        out.append({'iz': iz,
                    'fwhm_x': fwhm_1d(sub[kz, ky, :], dx),
                    'fwhm_y': fwhm_1d(sub[kz, :, kx], dx),
                    'fwhm_z': fwhm_1d(sub[:, ky, kx], dz),
                    'peak_shift_z': float((z0 + kz - iz) * dz),
                    'peak_shift_xy': float(math.hypot(y0 + ky - iy, x0 + kx - ix) * dx)})
    return out


def fiber_fwhm(recon, fibers, dx=1.0, dz=3.0, n_samples=7, half_len_um=40.0, step_um=0.5, win_z=2, axial_half=30,
               along_frac=0.35):
    """Lateral and axial FWHM of straight fibres lying parallel to the surface ('fiber_layers' targets; the paper's
    Fig. 4 line profiles).  At n_samples points along each fibre axis (within +-along_frac of the field around the
    fibre centre):
      lateral : profile perpendicular to the fibre in the x-y plane, through the max projection over the fibre slice
                +-win_z slices (tolerates a small axial misplacement), bilinear sampling every step_um over
                +-half_len_um, periodic in x / y like the reconstruction;
      axial   : profile along z through the fibre axis (max over +-1 voxel laterally), +-axial_half slices.
    Returns one dict per fibre: median lateral / axial FWHM (NaN where the profile never falls to half maximum inside
    the window, i.e. unresolved), the fraction of measurable samples and the depth."""
    r = torch.clamp(recon, min=0)
    Nz, Ny, Nx = r.shape
    s = torch.arange(-half_len_um, half_len_um + 1e-6, step_um, device=r.device)
    out = []
    for f in fibers:
        iz = int(f['iz'])
        sl = r[max(0, iz - win_z):iz + win_z + 1].amax(dim=0)
        (cy, cx), (dy, dxd) = f['c_um'], f['dir']
        ny, nx = -dxd, dy                                        # unit normal in the y-x plane
        lat, ax = [], []
        for t in torch.linspace(-along_frac * Nx * dx, along_frac * Nx * dx, n_samples).tolist():
            py, px = cy + t * dy, cx + t * dxd
            fy = torch.remainder((py + s * ny) / dx, Ny)
            fx = torch.remainder((px + s * nx) / dx, Nx)
            y0, x0 = fy.floor().long(), fx.floor().long()
            wy, wx = fy - y0, fx - x0
            y1, x1 = (y0 + 1) % Ny, (x0 + 1) % Nx
            prof = ((1 - wy) * (1 - wx) * sl[y0, x0] + (1 - wy) * wx * sl[y0, x1] + wy * (1 - wx) * sl[y1, x0]
                    + wy * wx * sl[y1, x1])
            lat.append(fwhm_1d(prof, step_um))
            iy, ix = int(round(py / dx)) % Ny, int(round(px / dx)) % Nx
            ys = torch.arange(iy - 1, iy + 2) % Ny
            xs = torch.arange(ix - 1, ix + 2) % Nx
            pz = r[max(0, iz - axial_half):iz + axial_half + 1][:, ys][:, :, xs].amax(dim=(1, 2))
            ax.append(fwhm_1d(pz, dz))
        lat_t, ax_t = torch.tensor(lat), torch.tensor(ax)
        out.append({'iz': iz, 'z_um': float(f['z_um']),
                    'fwhm_lat': float(torch.nanmedian(lat_t)) if torch.isfinite(lat_t).any() else float('nan'),
                    'fwhm_ax': float(torch.nanmedian(ax_t)) if torch.isfinite(ax_t).any() else float('nan'),
                    'frac_lat_measurable': float(torch.isfinite(lat_t).float().mean()),
                    'frac_ax_measurable': float(torch.isfinite(ax_t).float().mean())})
    return out


def axial_pair_resolved(recon, pairs, dip_ratio=0.811, win_xy=1):
    """Is each axial pair resolved?  Profile along z at the pair's (x, y) (max over a +-win_xy neighbourhood);
    resolved if both peaks are present and the valley between them is below dip_ratio * min(peak1, peak2).
    Convention: 0.811 = Rayleigh dip of two equal sinc^2 profiles (axial intensity of a circular pupil);
    0.735 would be the lateral (2D Airy) Rayleigh value.  The continuous `contrast` = 1 - valley/peak is also
    returned so that any other criterion can be applied afterwards.  Returns list of dicts."""
    r = torch.clamp(recon, min=0)
    Nz, Ny, Nx = r.shape
    out = []
    for p in pairs:
        iy, ix = int(p['iy']), int(p['ix'])
        prof = r[:, max(0, iy - win_xy):iy + win_xy + 1, max(0, ix - win_xy):ix + win_xy + 1].amax(dim=(1, 2))
        z1, z2 = p['z1'], p['z2']
        k1, k2 = int(math.floor(z1)), int(math.ceil(z2))
        a = max(0, k1 - 1)
        b = min(Nz - 1, k2 + 1)
        seg = prof[a:b + 1]
        # peaks: maxima in the lower / upper halves around each nominal position
        mid = (z1 + z2) / 2
        m = int(round(mid))
        lo = prof[a:max(a + 1, m)]
        hi = prof[min(m + 1, b):b + 1]
        if lo.numel() == 0 or hi.numel() == 0 or seg.max() <= 0:
            out.append({'sep_um': p['sep_um'], 'resolved': False, 'contrast': 0.0})
            continue
        p1 = float(lo.max())
        p2 = float(hi.max())
        i1 = a + int(torch.argmax(lo))
        i2 = min(m + 1, b) + int(torch.argmax(hi))
        valley = float(prof[i1:i2 + 1].min()) if i2 >= i1 else 0.0
        pk = min(p1, p2)
        contrast = 0.0 if pk <= 0 else max(0.0, 1.0 - valley / pk)
        out.append({'sep_um': p['sep_um'], 'resolved': bool(pk > 0 and valley < dip_ratio * pk and i2 > i1),
                    'contrast': contrast})
    return out


def lateral_pair_resolved(recon, pairs, dip_ratio=0.735, win=1):
    """Is each lateral pair resolved?  Profile along x through the pair's row, taking the max over a +-win
    neighbourhood in z and y (tolerates a small axial / lateral misplacement of the reconstruction).  The peaks are
    the maxima within +-1 voxel of each nominal bead position; resolved if the valley between them is below
    dip_ratio * min(peak1, peak2) (0.735 = Rayleigh dip of two equal 2D Airy patterns).  Returns list of dicts with
    the continuous `contrast` = 1 - valley / min(peak) and the pair depth."""
    r = torch.clamp(recon, min=0)
    Nz, Ny, Nx = r.shape
    out = []
    for p in pairs:
        iz, iy, x1, x2 = int(p['iz']), int(p['iy']), int(p['ix1']), int(p['ix2'])
        prof = r[max(0, iz - win):iz + win + 1, max(0, iy - win):iy + win + 1, :].amax(dim=(0, 1))
        a1, b1 = max(0, x1 - 1), min(Nx, x1 + 2)
        a2, b2 = max(0, x2 - 1), min(Nx, x2 + 2)
        i1 = a1 + int(torch.argmax(prof[a1:b1]))
        i2 = a2 + int(torch.argmax(prof[a2:b2]))
        p1, p2 = float(prof[i1]), float(prof[i2])
        pk = min(p1, p2)
        if pk <= 0 or i2 <= i1 + 1:                 # no light, or the two maxima are adjacent / coincide
            out.append({'sep_um': p['sep_um'], 'z_um': p.get('z_um', float('nan')), 'resolved': False,
                        'contrast': 0.0})
            continue
        valley = float(prof[i1 + 1:i2].min())
        contrast = max(0.0, 1.0 - valley / pk)
        out.append({'sep_um': p['sep_um'], 'z_um': p.get('z_um', float('nan')),
                    'resolved': bool(valley < dip_ratio * pk), 'contrast': contrast})
    return out


# --------------------------------------------------------------------------------------------------------------------
# Encoding-quality / conditioning analysis
# --------------------------------------------------------------------------------------------------------------------
def axial_crlb(op, sigma_noise, iy=0, ix=0, z_range=None, dz=3.0):
    """Cramer-Rao lower bound on the axial position of a point absorber at lateral (iy, ix), per depth index.

    mu_k = A e_k (measurement of a unit point at depth k).  With white Gaussian noise of std sigma,
    Fisher information J(z) = ||d mu / dz||^2 / sigma^2, d mu/dz ~ (mu_{k+1} - mu_{k-1}) / (2 dz).
    Returns (depth_indices, crlb_std_um).  The amplitude is assumed known (optimistic bound)."""
    Nz, N = op.Nz, op.N
    ks = list(range(1, Nz - 1)) if z_range is None else list(range(max(1, z_range[0]), min(Nz - 1, z_range[1])))
    e = torch.zeros(len(ks) + 2, Nz, N, N, device=op.H.device)
    allk = [ks[0] - 1] + ks + [ks[-1] + 1]
    for n, k in enumerate(allk):
        e[n, k, iy, ix] = 1.0
    mu = op.A(e)
    d = (mu[2:] - mu[:-2]) / (2 * dz)
    J = torch.sum(d ** 2, dim=(1, 2, 3)) / sigma_noise ** 2
    return torch.tensor(ks), (1.0 / torch.sqrt(J.clamp_min(1e-30))).cpu()


def spectrum_summary(svals, rel_tol=(1e-1, 1e-2, 1e-3)):
    """Summaries of the singular-value distribution of A (svals: any shape)."""
    s = svals.flatten().double()
    smax = float(s.max())
    out = {'smax': smax, 'n': int(s.numel())}
    for t in rel_tol:
        out[f'frac_above_{t:g}'] = float((s > t * smax).double().mean())
    out['log_mean'] = float(torch.log10(s.clamp_min(1e-12 * smax) / smax).mean())
    return out
