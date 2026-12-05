# -*- coding: utf-8 -*-
"""
Proximal / denoising operators for (PnP-)FISTA.

* soft_threshold          : prox of lambda*||x||_1 (classical FISTA / LASSO)
* FrozenDenoiser('drunet'|'ffdnet') : the pretrained DPIR/KAIR denoisers used by openPAM, wrapped so that
      - network weights are frozen (requires_grad = False, eval mode)            -> dL/d(omega) = 0
      - gradients still flow to the input u and to the noise level sigma          -> dL/du, dL/dsigma != 0
  (i.e. NO torch.no_grad / inference_mode / detach, unlike openPAM's inference-only denoise_net)
  and the pre/post-processing of openPAM's denoise_net is reproduced exactly:
      global min-max normalisation of the volume -> slice-wise 2D denoising with a constant noise-level map
      -> de-normalisation -> soft threshold 3e-3.
"""
import os
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

DENOISER_URLS = {
    # official KAIR release assets (same files as openPAM's model_zoo)
    'drunet': 'https://github.com/cszn/KAIR/releases/download/v1.0/drunet_gray.pth',
    'ffdnet': 'https://github.com/cszn/KAIR/releases/download/v1.0/ffdnet_gray.pth',
}
DENOISER_FILES = {'drunet': 'drunet_gray.pth', 'ffdnet': 'ffdnet_gray.pth'}


class _ScaleGrad(torch.autograd.Function):
    """Identity in the forward pass; multiplies the incoming gradient by `scale` in the backward pass."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.scale, None


def soft_threshold(z, tau):
    """sign(z) * max(|z| - tau, 0)  (differentiable a.e. in z and tau)."""
    return torch.sign(z) * F.relu(torch.abs(z) - tau)


def download_weights(name, model_dir):
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, DENOISER_FILES[name])
    if not os.path.exists(path):
        print(f'downloading {name} weights -> {path}')
        urllib.request.urlretrieve(DENOISER_URLS[name], path)
    return path


def build_network(name):
    if name == 'drunet':
        from .nets.network_unet import UNetRes
        return UNetRes(in_nc=2, out_nc=1, nc=[64, 128, 256, 512], nb=4, act_mode='R',
                       downsample_mode='strideconv', upsample_mode='convtranspose')
    if name == 'ffdnet':
        from .nets.network_ffdnet import FFDNet
        return FFDNet(in_nc=1, out_nc=1, nc=64, nb=15, act_mode='R')
    raise ValueError(name)


class FrozenDenoiser(nn.Module):
    """Pretrained 2D denoiser applied slice-by-slice along z, weights frozen, differentiable w.r.t. input & sigma.

    Args:
        name        : 'drunet' or 'ffdnet'
        weights     : path to the .pth file; if None and allow_random is True the network keeps its random
                      initialisation (ONLY for unit tests of gradient plumbing on machines without the weights).
        chunk       : number of slices processed per network call (memory control).
        amp         : run the network under autocast (fp16 on T4/V100, bf16 on A100/L4 if amp_dtype='bf16').
        ckpt_chunks : gradient-checkpoint every chunk (recompute activations in backward; big memory saving).
        post_l1     : final soft threshold of openPAM's denoise_net (3e-3); set 0 to disable.
    """

    def __init__(self, name='drunet', weights=None, chunk=64, amp=False, amp_dtype='fp16', ckpt_chunks=True,
                 post_l1=3e-3, allow_random=False):
        super().__init__()
        self.name = name
        self.net = build_network(name)
        if weights is not None:
            sd = torch.load(weights, map_location='cpu')
            self.net.load_state_dict(sd, strict=True)
        elif not allow_random:
            raise ValueError('pretrained weights required (pass allow_random=True only for plumbing tests)')
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.chunk = int(chunk)
        self.amp = bool(amp)
        self.amp_dtype = torch.bfloat16 if amp_dtype == 'bf16' else torch.float16
        self.ckpt_chunks = bool(ckpt_chunks)
        self.post_l1 = float(post_l1)

    def train(self, mode=True):
        # the wrapped network must stay in eval mode whatever the parent module does
        super().train(mode)
        self.net.eval()
        return self

    # Loss scaling for fp16 back-propagation through the frozen network: per-voxel gradients of a volume-mean loss
    # are ~1e-6, i.e. in fp16's subnormal range (smallest normal 6.1e-5).  The gradient is multiplied by
    # GRAD_SCALE when it enters the fp16 region (network output) and divided again when it leaves (network inputs),
    # which is exact in the forward pass and keeps the fp16 backward in the normal range.  Not needed for bf16/fp32.
    GRAD_SCALE = 2.0 ** 14

    def _net_call(self, v, sigma):
        """v: (n, 1, H, W) in [0, 1]; sigma: 0-dim tensor (noise level on the [0, 1] scale)."""
        n, _, H, W = v.shape
        use_amp = self.amp and v.is_cuda
        scale = self.GRAD_SCALE if (use_amp and self.amp_dtype == torch.float16 and torch.is_grad_enabled()) else 1.0
        if scale != 1.0:
            v = _ScaleGrad.apply(v, 1.0 / scale)
            sigma = _ScaleGrad.apply(sigma, 1.0 / scale)
        out = self._net_forward(v, sigma, n, H, W, use_amp)
        if scale != 1.0:
            out = _ScaleGrad.apply(out, scale)
        return out

    def _net_forward(self, v, sigma, n, H, W, use_amp):
        with torch.autocast(device_type=v.device.type, dtype=self.amp_dtype, enabled=use_amp):
            if self.name == 'drunet':
                # DRUNet has 3 stride-2 stages: pad H, W to multiples of 8 (replicate), crop afterwards
                ph, pw = (-H) % 8, (-W) % 8
                vp = F.pad(v, (0, pw, 0, ph), mode='replicate') if (ph or pw) else v
                nm = sigma.to(v.dtype).reshape(1, 1, 1, 1).expand(n, 1, H + ph, W + pw)
                out = self.net(torch.cat([vp, nm], dim=1))[..., :H, :W]
            else:
                out = self.net(v, sigma.to(v.dtype).reshape(1, 1, 1, 1).expand(n, 1, 1, 1))
        return out.float()

    # noise levels seen in training of the pretrained models (on the [0, 1] scale)
    SIGMA_MAX = {'drunet': 50 / 255, 'ffdnet': 75 / 255}

    def forward(self, u, sigma):
        """u: (B, Nz, H, W) real volume;  sigma: scalar tensor (may require grad).  sigma is clamped to the training
        range of the pretrained network (a learned lambda cannot push the denoiser out of distribution)."""
        B, Nz, H, W = u.shape
        sigma = torch.as_tensor(sigma, dtype=u.dtype, device=u.device).clamp(1e-4, self.SIGMA_MAX[self.name])
        mn = u.amin(dim=(1, 2, 3), keepdim=True)                       # openPAM: global min-max per volume
        v = u - mn
        mx = v.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
        v = (v / mx).reshape(B * Nz, 1, H, W)
        outs = []
        for s in range(0, B * Nz, self.chunk):
            vc = v[s:s + self.chunk]
            if self.ckpt_chunks and torch.is_grad_enabled() and (vc.requires_grad or sigma.requires_grad):
                outs.append(checkpoint(self._net_call, vc, sigma, use_reentrant=False))
            else:
                outs.append(self._net_call(vc, sigma))
        out = torch.cat(outs, 0).reshape(B, Nz, H, W)
        out = out * mx + mn
        if self.post_l1 > 0:
            out = soft_threshold(out, self.post_l1)
        return out


def load_denoiser(name, model_dir, device, download=True, **kw):
    path = os.path.join(model_dir, DENOISER_FILES[name])
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(path)
        path = download_weights(name, model_dir)
    return FrozenDenoiser(name, weights=path, **kw).to(device)
