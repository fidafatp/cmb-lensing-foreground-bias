# Extragalactic-foreground bias in CMB lensing × galaxy cross-correlations

A small, self-contained flat-sky simulation study. It asks: **how much does a non-Gaussian
extragalactic foreground in the CMB temperature map bias the CMB-lensing × galaxy cross-spectrum
$C_L^{\kappa g}$, and how well do two simple mitigations remove that bias, and at what statistical cost?**

This is a toy model built to learn the problem end to end (simulation → quadratic estimator →
cross-spectrum → bias → mitigation). It is not a substitute for analyses on real data with realistic
foreground simulations (e.g. for Simons Observatory or DESI), and it makes no claim about real-world
bias amplitudes.

![bias and trade-off](figures/fig_bias_tradeoff.png)

## Headline results

Setup: 625 deg² periodic flat-sky patch, Planck-like ΛCDM spectra from CAMB, 6 μK-arcmin white noise,
1.4′ beam, T multipoles 100 ≤ ℓ ≤ ℓ_max, foreground with D₃₀₀₀ = 4 μK² and lognormal (strongly
non-Gaussian) statistics, 100 paired simulations. The "amplitude" A is a least-squares rescaling of
the true $C_L^{\kappa g}$ template over 30 < L < 900 (true value 1).

| Analysis | Amplitude bias ΔA (±) | Error σ_A (625 deg² box) | Bias in σ, scaled to 10 000 deg²* |
|---|---|---|---|
| baseline (ℓ_max = 3000) | −0.0733 ± 0.0015 | 0.028 | **≈ 10.4σ** |
| ℓ_max = 2000 | −0.0070 ± 0.0004 | 0.055 | 0.51σ |
| ℓ_max = 1500 | −0.0010 ± 0.0003 | 0.090 | 0.04σ |
| 2-channel deprojection, exact SED | 0 (by construction) | 0.033 | 0 |
| 2-channel deprojection, SED 8% off | −0.0010 ± 0.0001 | 0.033 | 0.13σ |

\* Illustrative only: σ_A rescaled by √(625 / 10 000), ignoring that a real survey changes the L range
and noise properties.

What this shows, within the toy model:

1. An unmitigated foreground that is correlated with the galaxies biases the cross-spectrum low by
   about 6–12% depending on scale (strongest at the largest scales).
2. Cutting the maximum temperature multipole removes most of the bias but pays heavily in statistical
   power (error ×2 for ℓ_max = 2000, ×3.2 for 1500).
3. Using two frequency channels to null the foreground costs only ~16% in error, and is robust to a
   modest error in the assumed foreground frequency scaling (bias 0.13σ for an 8% error), but its
   exactness here is partly an artefact of the model: the foreground is a single component with a
   known, spatially constant SED.

## Method

All code is in `lensfg/core.py`.

1. **Simulate** (`make_sim`): Gaussian lensing potential φ from CAMB; unlensed CMB remapped by ∇φ
   (cubic interpolation); mock galaxy field correlated with κ (coefficient 0.6) and with the foreground
   through a shared clustering field; lognormal foreground template; independent white noise per channel.
2. **Observe** (`observe`): linear combination of two frequency channels. CMB has unit response in both;
   the foreground scales as (1, 0.6).
3. **Reconstruct** (`QE`): temperature quadratic estimator in gradient form with inverse-variance
   filtering of the measured total spectrum. The normalization (response) is calibrated on signal-only
   simulations and then checked against truth (below).
4. **Measure** (`cross_spectrum`): binned $C_L^{\hat\kappa g}$, with and without foreground in the
   *same* simulation, so the bias is a low-variance paired difference.
5. **Mitigate**: lower ℓ_max; or combine channels with weights that sum to 1 and null the assumed
   foreground SED ("deprojection").

### Validation

Without foreground, the estimator recovers the input convergence and cross-spectrum to within
~1–2% at L ≳ 80 (right panel). At the lowest bin (L ≈ 47, few modes in this box) the recovered power is
~9% low, so treat that bin with caution.

![validation](figures/fig_validation.png)

![maps](figures/fig_maps.png)

## Reproduce

```bash
pip install -r requirements.txt
python run_experiment.py --nsims 100      # ~1 minute on 2 cores; writes results/
python make_figures.py                    # writes figures/
pytest -q                                 # 9 fast tests
```

Everything is seeded (`--seed`, default 2026).

## Limitations (please read)

- **Flat-sky, periodic, no mask:** no curved-sky effects, no mean-field from masks or anisotropic noise.
- **Gaussian lensing and galaxies:** only the foreground is non-Gaussian. Real galaxies are non-linear
  tracers with bias and shot noise.
- **Toy foreground:** one lognormal component built from a power-law clustering field (C_ell ∝ ell^-1) that is shared with the
  galaxies, and a constant SED. Real tSZ, CIB and radio sources have different spatial and spectral behaviour,
  and the true foreground–galaxy correlation is not known a priori.
- **Temperature only:** no polarization, no shear, no bias-hardening estimator (the natural next step).
- **Statistical errors** are measured from 100 sims in a 625 deg² box and rescaled crudely to a survey
  area; treat the σ-scaled numbers as illustrative.
- The foreground amplitude (D₃₀₀₀ = 4 μK²) is a free parameter chosen for illustration; bias scales
  with it.

## Ideas for extension

- Replace the gradient-QE with a bias-hardened or shear estimator and compare to deprojection.
- Add polarization and study delensing efficiency for B-modes, where the same foregrounds matter.
- Use realistic foreground simulations and curved-sky tools (`pixell`, `healpy`, `NaMaster`, `lenspyx`).
- Vary foreground amplitude and galaxy–foreground correlation and fit bias scaling laws.

## Layout

```
lensfg/core.py        simulation, estimator, spectra
run_experiment.py     paired bias/mitigation experiment
make_figures.py       plots
tests/                unit and end-to-end tests
results/              summary.json, results.npz
figures/              PNG figures
```
