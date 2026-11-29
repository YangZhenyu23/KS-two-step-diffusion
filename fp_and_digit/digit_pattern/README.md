# MNIST particle simulation with MeanFlow and DeepParticle

This project learns an average-velocity transport from independent 2D standard normal particles to particle distributions extracted from MNIST handwriting. A class-conditioned DeepParticle corrector then refines the MeanFlow output.

The reference set contains **five fixed classes: CLS:3, CLS:5, CLS:7, CLS:8, and CLS:9**, with one handwritten reference per class. CLS:5 is pixel-for-pixel identical to the former ID:0; the other seven 5s have been removed from the active dataset. The four new digits were selected by visual inspection for recognizable strokes and are saved locally in `mnist_data/fixed_references.npz`. At inference, choose a class or draw one of the five classes randomly, then map a fresh Gaussian ensemble through the shared network. All particles in an ensemble share the same class.

## Quick start

Extract `particle_simulation.zip`, open a terminal in its `particle_simulation` directory, and install:

```bash
python -m pip install -r requirements.txt
jupyter lab generate_particles.ipynb
```

The notebook defaults to the bundled Stage I checkpoint `example_run/meanflow.pt`. To view corrected particles after training, set `CHECKPOINT = PROJECT_DIR / "runs" / "my_run" / "two_step.pt"` and use the same `SAMPLING_STEPS` as in training. Run all cells, then rerun **Generate a new result** to display a fresh result as both a particle scatter plot and a 28×28 density image. Both panels use exactly the same generated coordinates. The demo uses **16 MeanFlow updates**; set `SAMPLING_STEPS = 1` to inspect one-step generation. One-step outputs remain rough in this small experiment. The included checkpoint and prepared dataset work offline; no MNIST download or training is needed for this demo.

`CLASS_LABEL = None` selects one of the five fixed classes randomly. Set it to `3`, `5`, `7`, `8`, or `9` to generate a specific digit. Keep `SEED = None` for independent randomness on each execution. A fixed seed is only for deliberately reproducing a result.

## Data preparation

The bundled `mnist_data/particles.npz` contains the selected source images, digit labels, original MNIST training indices, and separate training/reference particle clouds. It includes 8,192 training and 4,096 independently sampled reference particles per image.

To regenerate particle clouds from the **same fixed reference images**, use a new output directory:

```bash
python prepare_data.py --output-dir mnist_data_resampled
# A different particle seed never changes the selected images:
python prepare_data.py --output-dir mnist_data_resampled_89 --seed 89
```

Preparation, training, and inference all work offline. The preparation command reads the bundled reference bank; it does not download MNIST or select random images. See `DATA_SOURCE.md` for the exact original MNIST indices. The seed, particle counts, threshold, and jitter retain their previous defaults.

Pixels below normalized intensity 0.15 are excluded. A foreground pixel is sampled with probability proportional to its intensity, and its center is perturbed uniformly by at most 0.45 pixel in each axis. Every target particle therefore stays inside a selected foreground pixel. Coordinates are normalized to `[-1,1]²`, with y pointing upward. `targets_01.png` compares source images and sampled targets.

## Train

```bash
python train.py --data mnist_data/particles.npz --output-dir runs/my_run
```

Stage I uses the supervised MeanFlow identity on independent Gaussian/observed-target pairs. The Stage I defaults match the included run: 12,000 updates, batch size 2,048, ordinary MSE, three coordinate frequency bands, and uniform times with explicit full-interval coverage. These time-sampling and backbone choices adapt the paper to thin 2D strokes; see `METHOD.md`. Gaussian inputs refresh every update. `--refresh-every 4` allows a small amount of source reuse; target particles and classes are still redrawn each update. Noise, targets, and times use separate random generators. There is no nearest-neighbor assignment, sorting, or optimal transport coupling during Stage I.

Each training example is a **single particle** with its digit class. The network is a conditional 2D MLP; it is not a transformer over whole images or a particle-interaction network. During generation, it applies the same learned transport to all particles. See `METHOD.md` for equations and the comparison with standard MeanFlow.

The public class labels map to internal embedding indices `0..4` in the order `[3,5,7,8,9]`. Both networks use their own learned embedding table with this ordering.

Stage II freezes MeanFlow and uses its configured sampling step count (default 16). Each DeepParticle update samples a fresh Gaussian cloud and a training cloud from one class. The residual corrector starts at the identity and minimizes exact minibatch squared Wasserstein distance plus a mean squared displacement penalty. Defaults are 250 total updates (50 per digit), 128 particles per cloud, a constant learning rate of 0.0001, and displacement weight 0.001. Adjust these with `--dp-steps`, `--dp-batch-size`, `--dp-learning-rate`, and `--dp-displacement-weight`. Training saves the final weights of each stage.

A run saves Stage I weights in `meanflow.pt`, both stages in `two_step.pt`, stage-specific histories, intermediate MeanFlow comparisons, and final two-step results under `test/`. Existing output directories are not overwritten. Use a new output directory for another run. Checkpoints contain inference weights and metadata, not optimizer state for resuming training.

## Generate and evaluate

Random generations, without loading target particles:

```bash
python evaluate.py --checkpoint example_run/meanflow.pt --trials 4
python evaluate.py --checkpoint runs/my_run/two_step.pt --digit 5 --trials 3
# Inspect the one-step baseline:
python evaluate.py --checkpoint example_run/meanflow.pt --sampling-steps 1
```

Compare all selected targets against independently generated particles:

```bash
python evaluate.py --checkpoint runs/my_run/two_step.pt --data mnist_data/particles.npz
```

The final figure `test/comparison_01.png` has five columns (3, 5, 7, 8, 9) and five rows (fixed reference, target particles, MeanFlow particles, Two-step particles, and pixelized two-step generation). Each stage uses the same Gaussian draws. `samples.npz` stores the intermediate cloud as `meanflow_particles` and the final cloud as `particles`. The metrics file includes sliced W2 for both stages against the same held-out points and common projection directions. Loading a Stage I checkpoint produces the original four-row layout.

Each invocation uses new random sources by default. `--seed` is an explicit reproducibility override. The optional comparison checks the dataset fingerprint to prevent a class from silently referring to a different reference image.

Evaluation reports Monte Carlo sliced Wasserstein-2 distances against independently sampled reference clouds from the **same selected images**. This tests the learned distributions and new Gaussian inputs; it does not test unseen handwriting, digit classification accuracy, or generalization to the full MNIST dataset. Original images stored in the checkpoint are only for reference display; generation uses network weights, class embedding, and Gaussian inputs.

The renderer remains differentiable with respect to particle coordinates, but it is used only for visualization in this project. It is not part of the training objective.

## Files

| File | Purpose |
|---|---|
| `prepare_data.py`, `mnist_particles.py` | Fixed local references and stroke particle sampling |
| `meanflow.py`, `objectives.py` | Conditional average-velocity network and supervised MeanFlow loss |
| `deepparticle.py` | Class-conditioned residual corrector and exact minibatch OT training |
| `train.py`, `experiment.py` | Random coupling, training, checkpoints, generation, diagnostics |
| `rasterizer.py`, `evaluate.py` | Differentiable density rendering and fresh evaluations |
| `generate_particles.ipynb` | Load the checkpoint and visualize random generations |
| `mnist_data/` | Fixed reference bank, prepared dataset, and target previews |
| `example_run/` | Trained checkpoint, configuration, history, and generated results |
| `METHOD.md`, `EXPERIMENT_REPORT.md`, `DATA_SOURCE.md` | Mathematics, measured results, and provenance |
| `test_pipeline.py` | Offline tests for sampling, coupling, loss, checkpoints, and rendering |

Run the tests with `python -m unittest -v test_pipeline`.

Earlier classifier files and the old demonstration run are archived separately in `legacy_classifier`. They are excluded from the active ZIP and are not loaded by this code. Capstone is unchanged.
