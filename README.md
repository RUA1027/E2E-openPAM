# E2E-openPAM | Differentiable optical design for photoacoustic microscopy

> **Development disclosure.** I published this project after the experiments, without uploading code and results to GitHub as the work progressed. I developed the implementation, tests and experiment analyses with an AI coding assistant. I was responsible for manually checking the code and numerical results, interpreting the optical model, identifying invalid comparisons and revising the experimental workflow.

Can a pupil phase mask designed through the reconstructed image resolve more detail at depth than a mask designed from its optical response alone? I studied that question in simulation for my undergraduate thesis at Zhejiang University. Prof. Xiao-Hua Feng, a co-developer of openPAM, proposed the topic and supervised the work. I implemented the differentiable model, checked its operators against openPAM and ran the optical-design and reconstruction experiments.

The best corrected designs gained about 0.2 dB over a classical cubic phase on simulated vessel-like objects. Cubic phase still separated finer bead pairs in the shallowest and deepest test regions. Both measurements matter for a microscope that needs to image vessels and distinguish nearby objects.

![Reconstruction of the same capillary volume through different pupil designs](report/figures/r4_recon_examples.png)

The leftmost column is the known volume. The upper row projects each reconstruction onto the x–z plane. The lower row isolates vessels 160 to 240 µm from focus, where an ordinary focused beam has already broadened.

## From the pupil to a reconstructed volume

A pupil phase pattern changes how the excitation spot spreads with depth. At each scan location the photoacoustic receiver also measures acoustic time of flight. The forward operator combines the depth-dependent optical excitation with the receiver's impulse response. I backpropagated a volume reconstruction loss through this operator and an unrolled solver to update the phase. The code supports FISTA with an ℓ1 penalty and plug-and-play FISTA with a frozen denoiser. The final fine-grid comparison uses ℓ1 FISTA. [Optics](e2eopenpam/optics.py) · [Photoacoustic operators](e2eopenpam/physics.py) · [Solvers](e2eopenpam/solvers.py)

Before optimizing a mask, I compared the simulated point-spread functions (PSFs) with the released optical stacks. The clear-pupil model reached a cosine similarity of 0.9999 near focus. The mask recovered from the openPAM stack reproduced its PSF at 0.99995 similarity. This checks the reference propagation and sampling. It still leaves open how the model behaves on unfamiliar pupil patterns. [Calibration experiment](notebooks/01_calibration_and_baselines.ipynb)

![Released Gaussian and openPAM point-spread functions alongside their simulated counterparts at several depths](report/figures/r0_psf_calibration.png)

## A mask that performed well for the wrong reason

An early learned phase beat openPAM by 1.44 dB in the training model. Its outer pupil had developed a fine checkerboard. Bilinear interpolation of the complex field canceled neighboring values, and normalization by transmitted energy hid the loss of light. Only 48% of the pupil energy survived resampling. When I modeled flat, lossless pupil pixels at twice the sampling, the same pattern diffracted light into satellite spots. Its score fell to 0.79 dB **below** openPAM. [Optical checks](notebooks/05_physics_checks.ipynb)

![Same two masks propagated through three optical models, with a grid of satellite spots in the bottom row](report/figures/r2_loophole_three_engines.png)

The alternating rows show the reference and learned masks. In the bottom row the learned mask produces a 3 × 3 array of spots roughly 42 µm apart. The openPAM reference varies little across the three models.

A second problem surfaced on the finer grid. Ten reconstruction steps during training favored a different mask from the one that performed well after 100 steps. Validation L1 kept falling after PSNR had peaked. For the corrected runs I trained in the lossless pixel model with 50 FISTA steps, differentiated through the final ten, and selected checkpoints by validation MSE at 100 steps. A flat-pupil initialization provided a check on how much of the result came from starting with a good cubic phase. [Corrected training implementation](e2eopenpam/fine2.py)

## Fixed-aperture results and resolution

The main comparison uses numerical aperture (NA) 0.2, 1 µm lateral sampling, 100 reconstruction steps and 12 simulated volumes per object class. The low-NA row is a separate reference. The bead test uses bright 1 µm pairs at one tenth of nominal noise. Each triplet gives the smallest resolved separation at 0 to 80, 80 to 160 and 160 to 240 µm from focus. [PSNR data](results/fine-grid-psnr.csv) · [Resolution protocol](report/E2E-OpenPAM_Report.tex)

| Pupil design | Capillaries, dB | Mixed volumes, dB | Bead-pair limit by depth, µm |
| --- | ---: | ---: | --- |
| Clear pupil | 34.85 | 35.43 | 5 / unresolved / unresolved |
| Published openPAM mask | 35.18 | 35.86 | 3 / 6 / unresolved |
| Cubic phase | 35.82 | 36.52 | 2 / 3 / 4 |
| E2E-v2, cubic start (two seeds) | 35.99, 36.05 | 36.73, 36.79 | 3 / 3 / 6 |
| E2E-v2, flat start (one seed) | 36.01 | 36.76 | unreported |
| Low-NA reference (0.05) | 37.60 | 38.32 | 5 / 6 / 6 |

![Axial sections through the PSFs for clear, cubic, learned and reduced-aperture designs](report/figures/r4_psf_xz.png)

In these sections each depth is normalized separately, so the visible core describes its shape. Cubic phase and E2E-v2 both hold a narrow core across much of the depth range. In the separate simulated 8 µm fibre experiment, the deepest region gave lateral widths of 11.5 µm for openPAM, 10.9 µm for cubic phase and 9.0 to 9.4 µm for the two cubic-start runs. The narrower fibre measurement and the coarser two-bead separation describe different targets. [Fibre-width results](report/figures/r4_fig4_replica.png)

![Capillary reconstruction PSNR broken down by depth band](report/figures/r4_psnr_by_depth.png)

The corrected design gained most over cubic phase near focus and at intermediate depths. It gave back 0.09 to 0.12 dB in the deepest band. All results above concern simulated reconstructions. A fabricated phase plate and an independently measured receiver response would be needed for a bench comparison.

## Run and inspect

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Start with the [setup notebook](notebooks/00_setup_and_tests.ipynb) for the CPU checks and the [final experiment](notebooks/09_e2e_fixed_fig4_noise.ipynb) for fine-grid training, fibre reconstruction and noise sweeps. The Colab notebooks use `MyDrive/E2E_openPAM` and specify their saved-run prerequisites. Full design optimization used a GPU. The [upstream openPAM code](https://github.com/zju-ymli/openPAM) supplies the reference operators and optical data. Optional denoiser weights come from [KAIR](https://github.com/cszn/KAIR).
