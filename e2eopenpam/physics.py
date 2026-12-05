# -*- coding: utf-8 -*-
"""
Differentiable openPAM forward / adjoint operator.

    y = A_theta x + n,     A_theta = H_t  o  G_theta
    G_theta : depth-dependent lateral convolution  p(:, :, z) = g_theta(:, :, z) *_{xy} x(:, :, z)
    H_t     : temporal (= axial, via time of flight) convolution with the transducer impulse response h(t)

Layout used everywhere in this package:  x, y of shape (B, Nz, Ny, Nx)  (depth first, so every depth slice is a
2D image -- convenient for 2D denoisers).  Boundary conditions are periodic in all three dimensions (FFT
convolution), exactly as in openPAM_Operators.py.  The shift conventions reproduce openPAM_Forward_FFT /
openPAM_Adjoint_FFT: the PSF window centre pixel and the arg-max of h(t) are mapped to the convolution origin (bit-identical to openPAM for even Nz; for odd Nz with Nz//2 odd, openPAM's round-half-to-even places h one sample later).

Everything is differentiable with respect to x and to the PSF (hence to the phase mask) -- no .detach() anywhere.
"""
import numpy as np
import torch


def embed_psf_window(psf_win, N):
    """Embed a (Nz, W, W) PSF window into an (Nz, N, N) FFT-origin kernel exactly as openPAM does
    (zero padding to N, window placed at round((N - W) / 2), then ifftshift)."""
    Nz, W1, W2 = psf_win.shape
    if W1 > N or W2 > N:
        raise ValueError(f'PSF window {W1}x{W2} is larger than the lateral grid N={N}')
    s1, s2 = int(np.round((N - W1) / 2.0)), int(np.round((N - W2) / 2.0))
    full = psf_win.new_zeros(Nz, N, N)
    full[:, s1:s1 + W1, s2:s2 + W2] = psf_win
    return torch.fft.ifftshift(full, dim=(-2, -1))


def embed_ht(ht, Nz, origin=None):
    """Circularly place h(t) so that sample `origin` (default: its arg-max) lands at index 0 (time origin =
    positive peak of h).

    Equivalent to openPAM's placement at round(Nz / 2) - argmax followed by ifftshift (for even Nz), but also
    valid when Nz < 2 * max(argmax, len - argmax).  If len(ht) > Nz the tail wraps around (a warning is printed)."""
    ht = torch.as_tensor(ht).flatten().float()
    if ht.numel() > Nz:
        print(f'[embed_ht] warning: h(t) has {ht.numel()} samples > Nz = {Nz}; it will wrap around.')
    i0 = int(torch.argmax(ht).item()) if origin is None else int(origin)
    idx = (torch.arange(ht.numel()) - i0) % Nz
    h = torch.zeros(Nz, dtype=ht.dtype)
    h.index_add_(0, idx, ht)
    return h


def normalize_ht(ht_raw):
    """openPAM normalisation of the transducer response: zero mean, then divide by its energy."""
    ht = torch.as_tensor(ht_raw).flatten().float()
    ht = ht - ht.mean()
    return ht / torch.sum(ht ** 2)


class OpenPAMOperator:
    """A_theta and A_theta^T on volumes of shape (B, Nz, N, N).

    Usage:
        op = OpenPAMOperator(ht, Nz, N, device)
        op.set_psf(g)            # g: (Nz, N, N) FFT-origin PSF (e.g. PSFModel output), differentiable
        y = op.A(x); xb = op.At(y)
    """

    def __init__(self, ht, Nz, N, device='cpu'):
        self.Nz, self.N = int(Nz), int(N)
        self.device = torch.device(device)
        self.h = embed_ht(ht, Nz).to(self.device)
        self.H = torch.fft.rfft(self.h)                         # (Nz//2+1,)
        self.G = None

    # ---------------- PSF handling ----------------
    def set_psf(self, psf):
        """psf: (Nz, N, N) or (B, Nz, N, N) in FFT-origin layout."""
        if psf.shape[-3:] != (self.Nz, self.N, self.N):
            raise ValueError(f'PSF shape {tuple(psf.shape)} does not match grid {(self.Nz, self.N, self.N)}')
        self.G = torch.fft.rfft2(psf)
        return self

    def set_psf_window(self, psf_win):
        """Original-openPAM style W x W PSF window (centre pixel = W // 2 for even W)."""
        return self.set_psf(embed_psf_window(psf_win, self.N))

    # ---------------- operators ----------------
    def A(self, x):
        X = torch.fft.rfft2(x) * self.G
        p = torch.fft.irfft2(X, s=(self.N, self.N))
        P = torch.fft.rfft(p, dim=-3) * self.H[:, None, None]
        return torch.fft.irfft(P, n=self.Nz, dim=-3)

    def At(self, y):
        Y = torch.fft.rfft(y, dim=-3) * torch.conj(self.H)[:, None, None]
        q = torch.fft.irfft(Y, n=self.Nz, dim=-3)
        Q = torch.fft.rfft2(q) * torch.conj(self.G)
        return torch.fft.irfft2(Q, s=(self.N, self.N))

    def AtA(self, x):
        return self.At(self.A(x))

    # ---------------- spectral quantities ----------------
    def lipschitz(self):
        """Exact Lipschitz constant of grad(0.5||Ax - y||^2) = max over lateral frequencies k of ||A_k||^2.

        For energy-normalised PSFs (sum_xy g_z = 1 for every z) G_z(k = 0) = 1, hence ||A_0|| = max|H| is attained
        and L = max|H|^2 independently of the phase mask.  We return the general bound max|H|^2 * max|G|^2."""
        g = torch.abs(self.G).max() if self.G is not None else torch.tensor(1.0)
        return float((torch.abs(self.H).max() ** 2 * g ** 2).item())

    def lateral_blocks(self, ky=None, kx=None):
        """Nz x Nz matrices A_k = C_h diag(G_z(k)) for the requested lateral frequencies.

        Because the lateral convolution is diagonalised by the 2D DFT, A is unitarily block-diagonal with one
        Nz x Nz block per lateral frequency k; the singular values of A are the union of those of the blocks."""
        if self.G is None:
            raise RuntimeError('set_psf first')
        G = self.G if self.G.dim() == 3 else self.G[0]
        Gk = G[:, ky, kx] if ky is not None else G.reshape(self.Nz, -1)                # (Nz, nk)
        h = self.h
        idx = (torch.arange(self.Nz, device=h.device)[:, None] - torch.arange(self.Nz, device=h.device)[None, :]) % self.Nz
        C = h[idx].to(Gk.dtype)                                                         # circulant (Nz, Nz)
        return C[None] * Gk.T[:, None, :]                                               # (nk, Nz, Nz)

    def singular_values(self, chunk=256):
        """All N*N*Nz singular values of A (exact, via the lateral block decomposition).  The SVDs are computed on
        the rfft2 half plane only; blocks for k and -k are complex conjugates (same singular values), so every
        half-plane column kx that has a distinct mirror (0 < kx < N/2, and kx = N/2 for odd N) is counted twice,
        which restores the full multiset (correct weights for histograms / fractions, not just max and min)."""
        G = self.G if self.G.dim() == 3 else self.G[0]
        Gf = G.reshape(self.Nz, -1)
        h = self.h
        idx = (torch.arange(self.Nz, device=h.device)[:, None] - torch.arange(self.Nz, device=h.device)[None, :]) % self.Nz
        C = h[idx].to(Gf.dtype)
        out = []
        for s in range(0, Gf.shape[1], chunk):
            blocks = C[None] * Gf[:, s:s + chunk].T[:, None, :]
            out.append(torch.linalg.svdvals(blocks))
        s_half = torch.cat(out, 0)                                                      # (N*(N//2+1), Nz)
        kx = torch.arange(self.N // 2 + 1, device=s_half.device).repeat(self.N)
        mirrored = (kx > 0) & ~((self.N % 2 == 0) & (kx == self.N // 2))
        return torch.repeat_interleave(s_half, 1 + mirrored.long(), dim=0)              # (N*N, Nz)


def power_iteration(op, shape, iters=100, tol=1e-6, device='cpu', generator=None):
    """Largest eigenvalue of A^T A by power iteration (what openPAM uses to set the FISTA step)."""
    b = torch.rand(shape, device=device, generator=generator)
    b = b / b.norm()
    lam_old = 0.0
    lam = 0.0
    for _ in range(iters):
        nb = op.AtA(b)
        lam = float(torch.sum(b * nb).item())
        b = nb / nb.norm()
        if abs(lam - lam_old) <= tol * abs(lam):
            break
        lam_old = lam
    return lam


# --------------------------------------------------------------------------------------------------------------------
# Measurement noise
# --------------------------------------------------------------------------------------------------------------------
def add_gaussian_noise(y, sigma, generator=None):
    """Additive white Gaussian noise with ABSOLUTE standard deviation sigma (scalar or (B,) tensor).

    Physical rationale: transducer / amplifier thermal noise does not depend on the illumination pattern, so all
    phase-mask designs must face the same absolute noise level; a design that spreads light lowers its own peak
    signal and therefore its SNR -- a genuine trade-off that the E2E optimiser has to discover.  (Normalising the
    noise to each measurement's own peak, as in a quick simulation script, would unfairly favour spread PSFs.)"""
    sigma = torch.as_tensor(sigma, dtype=y.dtype, device=y.device)
    if sigma.dim() == 1:
        sigma = sigma.view(-1, *([1] * (y.dim() - 1)))
    n = torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=generator)
    return y + sigma * n


def snr_db(y_clean, y_noisy):
    """Per-sample SNR in dB: 10 log10(||y||^2 / ||n||^2)."""
    dims = tuple(range(1, y_clean.dim()))
    s = torch.sum(y_clean ** 2, dim=dims)
    n = torch.sum((y_noisy - y_clean) ** 2, dim=dims)
    return 10 * torch.log10(s / n)


def peak_snr_db(y_clean, sigma):
    """Peak SNR in dB: 20 log10(max|y| / sigma)  (the convention of the openPAM simulation script)."""
    dims = tuple(range(1, y_clean.dim()))
    return 20 * torch.log10(torch.amax(torch.abs(y_clean), dim=dims) / sigma)
