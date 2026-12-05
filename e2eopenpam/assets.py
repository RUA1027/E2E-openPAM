# -*- coding: utf-8 -*-
"""Access to the calibrated openPAM data shipped with the repository (ht and PSF stacks)."""
import io
import os
import zipfile

import numpy as np
import torch

ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets')


def _imread(path_or_bytes):
    import tifffile
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return tifffile.imread(io.BytesIO(path_or_bytes))
    return tifffile.imread(path_or_bytes)


def load_ht_raw(path=None):
    """Transducer impulse response h(t) (112 samples at 2 ns, extracted by openPAM's Procht.py)."""
    return torch.from_numpy(np.asarray(_imread(path or os.path.join(ASSET_DIR, 'ht.tif')), dtype=np.float32).ravel())


def load_provided_stack(name, nonlinear_pow=2.0, path=None):
    """Simulated 0.2-NA PSF stacks shipped with openPAM ('gauss' or 'dh'), preprocessed EXACTLY as in
    generate_sim_gauss_dh_meas.py: norm01 over the stack, clip < 0, power `nonlinear_pow`, per-slice sum = 1.
    Returns (Nz=201, 36, 36) tensor (depth first); focal plane at index 100 (that slice is numerically anomalous
    in the shipped stacks -- its total energy is ~5x lower than its neighbours)."""
    f = path or os.path.join(ASSET_DIR, f'{name}_psf_stack_z2um_0.2NA.tif')
    a = np.asarray(_imread(f), dtype=np.float64)
    a = a - a.min()
    a = a / a.max()
    a[a < 0] = 0
    a = a ** nonlinear_pow
    a = a / a.sum(axis=(1, 2), keepdims=True)
    return torch.from_numpy(a.astype(np.float32))


def load_raw_stack(name, path=None):
    f = path or os.path.join(ASSET_DIR, f'{name}_psf_stack_z2um_0.2NA.tif')
    return torch.from_numpy(np.asarray(_imread(f), dtype=np.float32))


def load_experimental_stack(zip_path):
    """Experimental openPAM (fractional-vortex) PSF stack psf_stack_z2um.tif (751 x 102 x 102, dz = 2 um in air)
    read directly from ExpData_DH/ht_psf.zip."""
    with zipfile.ZipFile(zip_path) as z:
        raw = z.read('psf_stack_z2um.tif')
    return torch.from_numpy(np.asarray(_imread(raw), dtype=np.float32))


def load_mask(name):
    """Phase masks produced by calibration.py and stored as .npy in assets/ (e.g. 'dh_retrieved')."""
    return torch.from_numpy(np.load(os.path.join(ASSET_DIR, f'mask_{name}.npy')).astype(np.float32))


def save_mask(name, theta, directory=None):
    d = directory or ASSET_DIR
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, f'mask_{name}.npy'), theta.detach().cpu().numpy().astype(np.float32))
