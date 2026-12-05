# -*- coding: utf-8 -*-
"""
Fisher information / Cramer-Rao bound of a point absorber for the openPAM forward model, and a CRLB-optimised phase
mask (the classical, decoder-agnostic PSF-engineering baseline of Shechtman et al., PRL 2014).

For a point absorber of amplitude a at (x0, y0, z0) the noiseless measurement is SEPARABLE:
        mu(t, x) = a * h(t - z0)  (x)  g_{z0}(x - x0)
(time of flight shifts h; the depth selects the optical PSF slice).  With white Gaussian noise of std sigma,
with  Eh = ||h||^2,  Ed = ||dh/dz||^2  and  <dh/dz, h> = 0  (h periodic), the Fisher matrix over (z0, x0, y0, a) is

    J_zz = a^2 (Ed ||g||^2 + Eh ||g_z||^2) / sigma^2          <- time-of-flight term  +  optical-encoding term
    J_zx = a^2 Eh <g_z, g_x> / sigma^2,   J_xx = a^2 Eh ||g_x||^2 / sigma^2,   ...
    J_za = a Eh <g_z, g> / sigma^2,       J_aa = Eh ||g||^2 / sigma^2

so the axial information is an explicit sum of an acoustic part (favours concentrated PSFs, large ||g||^2) and an
optical part (favours PSFs that change quickly with depth, large ||dg/dz||^2).  All PSF derivatives are computed
exactly from the field:  dU/dz0 = IFT{P i k_z e^{i k_z z0}},  dU/dx0 = IFT{P (-2 pi i f_x) e^{i k_z z0}},
dI = 2 Re(conj(U) dU),  followed by the same voxel integration / energy normalisation as optics.PSFModel.
"""
import math

import torch

from . import optics, physics


class PointFisher:
    def __init__(self, psfm: optics.PSFModel, ht, dz_um, sigma):
        if psfm.psf_power != 1.0:
            raise NotImplementedError('PointFisher models the one-photon (linear intensity) PSF only; '
                                      f'psf_power={psfm.psf_power} is not supported')
        self.psfm = psfm
        self.dz = float(dz_um)
        self.sigma = float(sigma)
        dev = psfm.pupil_amp.device
        Ns, q = psfm.Ns, psfm.q                                         # field grid (fov * q * N)
        f = torch.fft.fftfreq(Ns, d=psfm.dx / q, dtype=torch.float64).to(dev)
        FY, FX = torch.meshgrid(f, f, indexing='ij')
        k0 = psfm.n / psfm.wavelength
        self.kz = (2 * math.pi * (torch.sqrt(torch.clamp(k0 ** 2 - FX ** 2 - FY ** 2, min=0.0)) - k0)).float()
        self.FX, self.FY = FX.float(), FY.float()
        # acoustic constants: h embedded on the ToF grid, derivative w.r.t. depth in um
        h = physics.embed_ht(ht, psfm.Nz).double()
        Hf = torch.fft.rfft(h)
        freq = torch.fft.rfftfreq(psfm.Nz).double()                     # cycles / sample
        dh_dt = torch.fft.irfft(Hf * (2j * math.pi * freq), n=psfm.Nz)  # d h / d t  (per sample)
        self.Eh = float(torch.sum(h ** 2))
        self.Ed = float(torch.sum(dh_dt ** 2)) / self.dz ** 2           # per um^2  (dh(t - z0)/dz0 = -h'/dz)

    def psf_and_derivatives(self, theta_M, z_um, x0_um=0.0, y0_um=0.0):
        """g, dg/dz0, dg/dx0, dg/dy0 on the voxel grid for point sources at depths z_um (D,) and lateral offset
        (same pupil resampling and energy normalisation as optics.PSFModel)."""
        P = self.psfm.pupil_field(theta_M)
        nrm = self.psfm.norm_factor(theta_M, P)
        box = lambda I: self.psfm.box(I) * nrm
        z = torch.as_tensor(z_um, dtype=torch.float32, device=P.device)
        shift = torch.exp(-2j * math.pi * (self.FX * x0_um + self.FY * y0_um))
        Pz = P[None] * shift[None] * torch.exp(1j * self.kz[None] * z[:, None, None])         # (D, Nf, Nf)
        U = torch.fft.ifft2(Pz)
        Uz = torch.fft.ifft2(Pz * (1j * self.kz)[None])
        Ux = torch.fft.ifft2(Pz * (-2j * math.pi * self.FX)[None])
        Uy = torch.fft.ifft2(Pz * (-2j * math.pi * self.FY)[None])
        Uc = torch.conj(U)
        g = box((U.real ** 2 + U.imag ** 2))
        gz = box(2 * torch.real(Uc * Uz))
        gx = box(2 * torch.real(Uc * Ux))
        gy = box(2 * torch.real(Uc * Uy))
        return g, gz, gx, gy

    def fisher(self, theta_M, z_um, amplitude=1.0, x0_um=0.0, y0_um=0.0):
        """(D, 4, 4) Fisher matrices over (z0, x0, y0, a)."""
        g, gz, gx, gy = self.psf_and_derivatives(theta_M, z_um, x0_um, y0_um)
        a, Eh, Ed, s2 = amplitude, self.Eh, self.Ed, self.sigma ** 2
        ip = lambda u, v: torch.sum(u * v, dim=(-2, -1))
        J = torch.zeros(g.shape[0], 4, 4, device=g.device, dtype=g.dtype)
        J[:, 0, 0] = a * a * (Ed * ip(g, g) + Eh * ip(gz, gz))
        J[:, 1, 1] = a * a * Eh * ip(gx, gx)
        J[:, 2, 2] = a * a * Eh * ip(gy, gy)
        J[:, 3, 3] = Eh * ip(g, g)
        J[:, 0, 1] = J[:, 1, 0] = a * a * Eh * ip(gz, gx)
        J[:, 0, 2] = J[:, 2, 0] = a * a * Eh * ip(gz, gy)
        J[:, 1, 2] = J[:, 2, 1] = a * a * Eh * ip(gx, gy)
        J[:, 0, 3] = J[:, 3, 0] = a * Eh * ip(gz, g)
        J[:, 1, 3] = J[:, 3, 1] = a * Eh * ip(gx, g)
        J[:, 2, 3] = J[:, 3, 2] = a * Eh * ip(gy, g)
        return J / s2

    def crlb(self, theta_M, z_um, amplitude=1.0, x0_um=0.0, y0_um=0.0):
        """sqrt(diag(J^-1)) -> (D, 4): std bounds of (z [um], x [um], y [um], a)."""
        J = self.fisher(theta_M, z_um, amplitude, x0_um, y0_um).double()
        J = J + 1e-12 * torch.eye(4, dtype=J.dtype, device=J.device) * J.diagonal(dim1=-2, dim2=-1).abs().max()
        C = torch.linalg.inv(J)
        return torch.sqrt(torch.clamp(C.diagonal(dim1=-2, dim2=-1), min=0)).float()

    def axial_terms(self, theta_M, z_um):
        """Decomposition of J_zz into its time-of-flight and optical-encoding parts (per unit a, sigma)."""
        g, gz, _, _ = self.psf_and_derivatives(theta_M, z_um)
        tof = self.Ed * torch.sum(g * g, dim=(-2, -1))
        opt = self.Eh * torch.sum(gz * gz, dim=(-2, -1))
        return tof, opt


def optimize_crlb_mask(fisher, mask, z_um, iters=400, lr=0.02, objective='z', x0s=(0.0, 1.0), log_every=50,
                       verbose=True):
    """Minimise the mean CRLB over depths (and two lateral sub-voxel positions).  objective: 'z' (axial std) or
    'xyz' (sqrt of the trace of the position covariance)."""
    opt = torch.optim.Adam([p for p in mask.parameters() if p.requires_grad], lr=lr)
    hist = []
    for it in range(iters):
        opt.zero_grad()
        th = mask()
        vals = []
        for x0 in x0s:
            c = fisher.crlb(th, z_um, x0_um=x0)
            vals.append(c[:, 0] if objective == 'z' else torch.sqrt((c[:, :3] ** 2).sum(dim=1)))
        loss = torch.stack(vals).mean()
        loss.backward()
        opt.step()
        if it % log_every == 0 or it == iters - 1:
            lv = loss.item()
            hist.append((it, lv))
            if verbose:
                print(f'  [crlb] it {it:4d}  mean CRLB ({objective}) = {lv:.4f} um')
    return hist
