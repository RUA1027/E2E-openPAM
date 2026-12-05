# E2E-openPAM | Differentiable optical design for photoacoustic microscopy

> **Development disclosure.** I published this project after the experiments, without uploading code and results to GitHub as the work progressed. I developed the implementation, tests and experiment analyses with an AI coding assistant. I was responsible for manually checking the code and numerical results, interpreting the optical model, identifying invalid comparisons and revising the experimental workflow.

In optically encoded photoacoustic microscopy, a pupil phase mask shapes the excitation point-spread function (PSF) across depth. The receiver also sees ultrasonic time of flight. This simulation study tests whether optimizing the pupil through the final 3D reconstruction improves on a mask designed from optical criteria. The differentiable path runs from the pupil through 3D PSFs and the photoacoustic forward operator into unrolled FISTA or plug-and-play FISTA with a frozen denoiser.

## What the simulations showed

An early apparent improvement of **1.44 dB** over the openPAM mask reversed to **−0.79 dB** under a physically faithful propagation model. The optimizer had exploited interpolation that removed energy from a high-frequency pupil pattern. A later fine-grid run exposed a second issue. Short training unrolls and an L1 checkpoint criterion selected a mask that scored worse on long-run PSNR. I compared pupil transmission and PSFs across engines, constrained the phase using a low-dimensional pupil model, and selected checkpoints under the same reconstruction metric used for evaluation.

With **NA 0.2**, a **1 µm lateral grid** and **100 FISTA steps**, the two corrected runs initialized from cubic phase achieved **35.99–36.05 dB** on 12 simulated capillary volumes. The openPAM reference scored **35.18 dB**, and the cubic phase baseline scored **35.82 dB**. On 12 mixed volumes the corresponding values were **36.73–36.79**, **35.86** and **36.52 dB**. The low-NA reference scored higher on PSNR while resolving close bead pairs less well near focus. The claimed comparisons are simulation results, and global PSNR and two-point resolution are reported separately.

![Depth-dependent capillary reconstruction PSNR on the fine grid](report/figures/r4_psnr_by_depth.png)

The simulation topic was proposed and supervised by Prof. Xiao-Hua Feng, a co-developer of openPAM.

[Fine-grid PSNR values](results/fine-grid-psnr.csv)

## Run and inspect

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

- `e2eopenpam/optics.py` and `physics.py` define the optical and photoacoustic operators.
- `e2eopenpam/solvers.py` and `train.py` implement the reconstruction and optimization paths.
- `notebooks/00_setup_and_tests.ipynb` starts the Colab workflow. The notebooks expect this folder at `MyDrive/E2E_openPAM`. The final corrected comparison is in `notebooks/09_e2e_fixed_fig4_noise.ipynb`; its prerequisites and saved-run inputs are documented in the notebook. Full design optimization was run with a GPU.
- The [technical report](report/E2E-OpenPAM_Report.tex) records the optics checks, baseline settings and resolved failure modes. The original [openPAM implementation](https://github.com/zju-ymli/openPAM) supplies the comparison data and forward model reference. The optional pretrained denoisers come from [KAIR](https://github.com/cszn/KAIR).
