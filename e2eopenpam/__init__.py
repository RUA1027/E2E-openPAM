# -*- coding: utf-8 -*-
"""
E2E-openPAM: end-to-end differentiable phase-mask design for optically encoded photoacoustic microscopy
through physics-based algorithm unrolling (phase mask -> 3D PSF -> openPAM forward model -> K-step (PnP-)FISTA).

Modules
    optics      phase mask parameterisations, differentiable PSF engines (energy-conserving FFT / calibration MFT)
    physics     openPAM forward / adjoint operator, Lipschitz constant, exact singular values, noise
    denoisers   soft threshold, frozen pretrained DRUNet / FFDNet (gradients w.r.t. input and sigma)
    solvers     K-step unrolled FISTA / PnP-FISTA with progressively learnable lam, eta_k, beta_k
    data        synthetic vascular / bead / fibre phantoms and resolution targets with disjoint seed splits
    metrics     PSNR, 3D SSIM, NMSE, FWHM, axial-pair resolvability, axial CRLB, spectrum summaries
    calibration fit of the optical model to the shipped PSF stacks, phase retrieval of the DH / openPAM masks
    designs     registry of phase-mask designs (gauss, dh, vortex, learned ...)
    train       E2E training loop (stages 2-5), checkpoint / resume (Colab friendly)
    evaluate    evaluation suites: baselines, K-generalisation, cross-solver, robustness, resolution
    viz         figures
"""
__version__ = '0.1.0'
