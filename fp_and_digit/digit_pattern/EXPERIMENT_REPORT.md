# Fixed-class MNIST particle experiment

The active reference set contains exactly five classes: **3, 5, 7, 8, 9**, with
one locally stored image per class. CLS:5 is the exact former ID:0 image; the
other seven 5s are removed. The new reference images were selected by visual
inspection and remain fixed across runs and particle seeds. See `DATA_SOURCE.md`.

## Unchanged training settings

- 8,192 training particles and 4,096 independently sampled reference particles per class.
- Brightness-weighted foreground pixels, threshold 0.15, uniform jitter bounded to 0.45 pixel.
- Shared conditional MLP: four hidden layers of width 128, 24-dimensional class embeddings, three spatial frequency bands, and time embeddings.
- 12,000 Adam updates, batch size 2,048, independent Gaussian source/target pairing, source refresh every update.
- Ordinary stopped-target MeanFlow MSE; uniform times, 75% diagonal pairs, 12.5% full intervals, and 12.5% other off-diagonal intervals.
- Learning rate 0.001, cosine decay to 0.0001, gradient clipping at 5.0; seed 88 and two CPU threads.
- Logging every 1,000 steps and intermediate evaluation every 3,000 steps, matching the previous example run.
- 16 MeanFlow updates per default generation, with the one-step baseline also included.

Only the reference set and number of embedding entries (eight to five) changed.
`train.py`, `meanflow.py`, `objectives.py`, and `rasterizer.py` are byte-for-byte
unchanged. All original configuration values other than dataset/output paths
and the dataset fingerprint were compared and verified equal.

Training-loop wall time was 219.1 seconds, including intermediate
checks, using PyTorch 2.15.0+cpu and Python 3.12. This timing is not a benchmark.
The completed checkpoint, configuration, and loss history are in `example_run/`.

## Fresh evaluation

Each class generates 2,048 fresh Gaussian-source particles. Reference clouds
come from the independently sampled particles for the same five images.
Monte Carlo sliced W2 uses 128 directions in normalized coordinates; it is
neither digit accuracy nor full 2D W2.

| Class | MNIST training index | 16-step sliced W2 | 1-step sliced W2 | Prior sliced W2, 16-step trial |
|---|---:|---:|---:|---:|
| CLS:3 | 7 | 0.0235 | 0.0471 | 0.6555 |
| CLS:5 | 43245 | 0.0250 | 0.0701 | 0.6493 |
| CLS:7 | 84 | 0.0296 | 0.0773 | 0.6530 |
| CLS:8 | 46 | 0.0234 | 0.0631 | 0.6815 |
| CLS:9 | 19 | 0.0178 | 0.0630 | 0.7329 |
| **Mean** | — | **0.0239** | **0.0641** | **0.6744** |

The two evaluations use separate fresh sources; seeds are recorded in their
metrics files. `comparison_01.png` and `one_step_comparison.png` both have five
columns in class order 3, 5, 7, 8, 9. Their four rows show fixed references,
target particles, generated particles, and pixelized generations. The digits
are kept upright; only the panel arrangement is transposed.

The 16-step output visually retains the five recognizable digit shapes, with
some off-stroke particles and smoothing. One-step outputs remain less faithful;
this update does not establish successful one-step generation. Training loss
and the default sampling-step count were not changed to improve this run.

## Verification

All **11 offline unit tests passed**. In addition to the previous sampling,
coupling, MeanFlow, renderer, and checkpoint tests, the suite verifies the
exact original CLS:5 image hash, the five fixed labels and MNIST indices,
reference stability across particle seeds, class-to-embedding mapping, and the
four-row/five-column comparison contents.

The bundled dataset was regenerated offline with network access disabled and
its full fingerprint matched exactly. CLI generation with `--digit 5` was
checked against the retrained checkpoint. Notebook schema validation passed,
and all four code cells executed successfully in one Python process with their
actual plots saved. A standalone Jupyter kernel could not launch in this
execution environment because socket operations are restricted.

## Scope

This model learns five fixed target distributions. It does not learn all
handwriting styles for those digit classes or demonstrate unseen-image
generalization. No classifier or classifier-derived targets are used.
The source images stored in the checkpoint are for reference display only;
generation uses the learned network, a class embedding, and fresh noise.
