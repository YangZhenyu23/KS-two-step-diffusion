# Fixed MNIST reference provenance

The active reference set contains one fixed handwritten image per digit class.
Images are stored locally in `mnist_data/fixed_references.npz` and copied into
the prepared particle dataset. Preparation does not download MNIST, make a
random image selection, or change references when the particle seed changes.

| Class | Original MNIST training index (zero-based) | Selection |
|---|---:|---|
| CLS:3 | 7 | Visually checked; distinct upper and lower curves |
| CLS:5 | 43245 | Exact former ID:0, preserved without image changes |
| CLS:7 | 84 | Visually checked; clear top bar and descending stroke |
| CLS:8 | 46 | Visually checked; two recognizable loops |
| CLS:9 | 19 | Visually checked; upper loop and descending tail |

The former ID:1 through ID:7 references are absent from the active bank and
particle dataset. The new images were selected once from the original MNIST
training archives, after inspecting candidate images. Their pixels are stored
unchanged. The source index and label of each image are retained in the bank,
dataset metadata, checkpoint, and evaluation metrics.

The SHA-256 of the CLS:5 image's raw 28×28 uint8 pixels is
`36164b52ff5ad46247cee304f08069720d2d59f76f7300ac2190347d0c781f69`.
The test suite checks this against the former ID:0 image identity.

Original MNIST dataset: Yann LeCun, Corinna Cortes, and Christopher J. C. Burges,
[MNIST database](https://yann.lecun.com/exdb/mnist/).
The archives used for this one-time selection were downloaded from the
`https://ossci-datasets.s3.amazonaws.com/mnist/` mirror and verified against
the checksums in the [official torchvision MNIST implementation](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py):

| Archive | MD5 |
|---|---|
| `train-images-idx3-ubyte.gz` | `f68b3c2dcbeaaa9fbdd348bbdeb94873` |
| `train-labels-idx1-ubyte.gz` | `d53e105ee54ea40749a09fcbcd1e9432` |

The ZIP contains only the five selected images and derived particle clouds,
not the full MNIST archives. NPZ files are loaded with `allow_pickle=False`.
`fixed_references.npz` contains `images`, `labels`, and `mnist_indices`;
`particles.npz` additionally contains `train_particles`, `test_particles`, and
a JSON metadata string. Defaults remain 8,192 training and 4,096 reference
particles per class, seed 88, threshold 0.15, and jitter bounded to 0.45 pixel.

Reference particles use a separate random stream from training particles.
They describe the same fixed images. The `test_particles` key does not refer
to the official MNIST test split or unseen handwriting.
