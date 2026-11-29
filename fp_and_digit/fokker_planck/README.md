# SUMMARY

For Section 4.4 experiments, run following commands:

```bash
python run_experiment.py --case doublewell --out runs_1 --noft
python run_experiment.py --case doublewell --out runs_2 --noft --kill
```



# FokkerPlanck

Train and evaluate a two-stage generator for native 2D particle clouds. The ordinary experiment targets the equilibrium law. Adding `--kill` targets the quasi-stationary law of particles conditioned on survival. Both support the anisotropic Ornstein–Uhlenbeck (`ou`) and coupled double-well (`doublewell`) potentials.

## Run an experiment

From this folder, install the dependencies once with Python 3.10 or newer. For CUDA, install the PyTorch build appropriate for your GPU.

```bash
python -m pip install -r requirements.txt
```

Each example generates data, trains, evaluates independent clouds and writes the four figures.

```bash
python run_experiment.py --case doublewell --seed 0 --out runs
python run_experiment.py --case doublewell --kill --seed 0 --out runs
python run_experiment.py --case doublewell --kill --noft --seed 0 --out runs_noft
```

Use `--case ou` for OU or `--case both` to run both potentials. The default `full` profile runs seeds 0, 1 and 2 unless you supply `--seed N` or `--seeds N M ...`. The `quick` and `smoke` profiles default to seed 0. For a short end-to-end check, use:

```bash
python run_experiment.py --case both --kill --profile smoke --device cpu --out runs_smoke
```

Ordinary runs write to `OUT/CASE/seed_N/` and killed runs to `OUT/killed/CASE/seed_N/`. Use separate output roots when comparing fine-tuning budgets for the same case, mode and seed. Repeat the original command with `--resume` to continue a compatible run from the last saved optimization step. For runs produced by earlier code, use a fresh output root when training with this version.

## Fine-tuning budget and checkpoints

`fp2d/config.py` defines `ft_updates_per_a`. Edit the `Config` dataclass default for full runs, or the corresponding assignment in `Config.preset` for quick or smoke runs. Total fine-tuning updates per model equal this setting multiplied by the number of training parameter values.

| Profile | Updates per training value | Training values | Total fine-tuning updates |
|---|---:|---:|---:|
| Full | 200 | 8 | 1,600 |
| Quick | 10 | 8 | 80 |
| Smoke | 2 | 2 | 4 |

To override a preset for one run, save `{"ft_updates_per_a": 50}` as `overrides.json` and add `--config overrides.json`. With eight training values this gives 400 updates. `--noft` sets the effective count to zero after all overrides. The run’s `config.json` records the effective settings.

| Figure label | Checkpoints and inference |
|---|---|
| MeanFlow | The validation-selected baseline. With fine-tuning it is saved in `checkpoints/mf_pre_finetune.pt`. With `--noft` it is `checkpoints/mf_selected.pt`. |
| Two-step | Run `mf_selected.pt`, then the residual corrector `dp_selected.pt`. With fine-tuning, the selected MF is the best validation checkpoint within the fine-tuning phase. Without it, DP uses the baseline. |

The same evaluation source cloud feeds both methods. The corrector retains its existing identity fallback if training fails to improve its validation score. The run records that decision in `selection.json`. Resumable optimizer states and training histories remain in each run directory.

## Physics and parameter grid

The diffusion coefficient is 0.2. In intrinsic coordinates rotated by 45°, the potentials are `a*(q1² + 4*q2²)/2` for OU and `a*((q1² − 1)²/4 + (q2 − q1/2)²)` for the double well. Networks take native two-coordinate particles and one scalar conditioning input, `2*log10(a/0.25)/log10(16) − 1`. This input extends beyond the training interval without clipping.

Full and quick use eight logarithmically spaced training strengths from 0.25 to 4, seven geometric midpoints for interpolation, and 0.2, 4.5 and 5 for extrapolation. Four separate validation conditions select checkpoints. Smoke uses the training endpoints, 1 for interpolation and 5 for extrapolation.

For killed OU, the field is `0.2*(q1+1)²` and the QSD is Gaussian. For the killed double well, `κ(q1,a) = A(a)*(1+tanh(q1/2))`. Its transition spans twice the spatial scale of the original tanh. A fixed amplitude schedule in `fp2d/physics.py` accounts for slower interwell exchange at large potential strength. Log-linear interpolation between calibration points supplies the amplitude within 0.2–5. Outside that interval the nearest endpoint amplitude is used and the population ratio is unverified there.

The double-well QSD sampler computes a positive backward ground state on a reflecting grid, then uses it to rejection-sample continuous Gibbs particles. We define top-right and bottom-left basins by positive and negative `q1=(x+y)/sqrt(2)`. See `VALIDATION.md` for measured populations.

## Final evaluation

The training command automatically calls `fp2d/evaluate_figures.py`. Each run writes four PNGs under `figures/`.

| File | Interpretation |
|---|---|
| `particles_train.png` | Source, reference, MeanFlow and Two-step densities at training parameter values, using independent evaluation draws. |
| `particles_test.png` | The same four columns at interpolation and extrapolation values. The color scale is shared within each row. |
| `distribution_errors.png` | Raw histogram Wasserstein-2 distance by parameter and split. Reference self-distance measures finite-sample variability. The full profile uses 96×96 bins. |
| `eigenvalues.png` | Ordinary FP shows the first nonzero relaxation rate estimated by a Dirichlet/Ritz calculation. Killed FP shows the principal survival-decay rate estimated by the ensemble mean of κ. Each is plotted against analytic OU or finite-volume double-well truth. |

Each model uses the same histogram bounds across all final comparisons. With multiple evaluation replicates the metric plots show the mean and sampling standard deviation; the particle panels show replicate zero. To regenerate just the figures from a completed run:

```bash
python -m fp2d.evaluate_figures --case doublewell --kill --seed 0 --out runs
```

## Random seeds

`run_experiment.py` calls `fp2d/cli.py`, which stores each requested integer in its run’s `Config.seed`. In `fp2d/common.py`, `seed_for(seed, *namespace)` hashes a JSON list with SHA-256, interprets its first eight bytes as a little-endian integer and reduces modulo `2**63 - 1`. `rng_for` initializes NumPy generators from these derived seeds.

| Consumer | What receives a derived seed |
|---|---|
| `cli.py` → `models.py` | Torch initialization for the model pair, keyed by case. |
| `data.py` → `physics.py` / `qsd.py` | Training and validation targets, validation sources, spectral validation samples, final references and independent self-references. Keys identify purpose, case, parameter and, for final clouds, replicate. |
| `training.py` → `transport.py` / `models.py` | Balanced condition order by phase and cycle, NumPy minibatch indices and Torch draws by phase and update, and OT pairing sources/permutations by case, parameter and refresh. Torch draws include MeanFlow times and source noise during fine-tuning and DP training. |
| `evaluate_figures.py` | A fresh Gaussian source keyed by run seed, `final_source`, case, parameter and replicate. Each model sees the same particles. |
| `spectral.py` | The numerical eigensolver uses its own fixed starting-vector seed 17. The reference spectrum is independent of the training seed. |

Reusing a seed across matched runs aligns initialization and source streams. Changing the root seed changes the stochastic replicate. The full preset’s three seeds are three independently trained model pairs per case.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
