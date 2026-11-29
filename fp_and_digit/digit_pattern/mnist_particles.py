"""MNIST images -> bounded-jitter target clouds; no classifier dependencies."""
import hashlib
import json
from pathlib import Path

import numpy as np

FIXED_CLASSES = (3, 5, 7, 8, 9)
FIXED_MNIST_INDICES = (7, 43245, 84, 46, 19)
FIXED_REFERENCES = Path(__file__).resolve().parent / "mnist_data" / "fixed_references.npz"


def make_fixed_dataset(reference_path=FIXED_REFERENCES, train_particles=8192,
                       test_particles=4096, seed=88, threshold=0.15, jitter_pixels=0.45):
    """Sample clouds from the five bundled references; never select MNIST images.

    Changing the seed changes particle coordinates only. The class-5 reference
    is the exact former ID:0 image (MNIST training index 43245).
    """
    with np.load(reference_path, allow_pickle=False) as saved:
        images, labels, indices = (saved[k].copy() for k in ("images", "labels", "mnist_indices"))
    if (images.shape != (5, 28, 28) or images.dtype != np.uint8
            or not np.array_equal(labels, FIXED_CLASSES)
            or not np.array_equal(indices, FIXED_MNIST_INDICES)):
        raise ValueError("Expected the fixed CLS:3,5,7,8,9 reference bank in canonical order.")
    # Keep the prior preparation stream layout (selection, training, reference).
    _, train_seed, test_seed = np.random.SeedSequence(seed).spawn(3)
    train_rng, test_rng = np.random.default_rng(train_seed), np.random.default_rng(test_seed)
    train = np.stack([sample_stroke_particles(im, train_particles, train_rng, threshold, jitter_pixels)
                      for im in images])
    test = np.stack([sample_stroke_particles(im, test_particles, test_rng, threshold, jitter_pixels)
                     for im in images])
    metadata = dict(format_version=2, source="MNIST training split, fixed local references",
                    digits=list(FIXED_CLASSES), images_per_digit=1, n_conditions=5,
                    mnist_indices=indices.tolist(), selection="Fixed, visually reviewed references; no random image selection",
                    preserved_reference="CLS:5 is the exact former ID:0 image (MNIST index 43245)",
                    seed=seed, train_particles=train_particles, test_particles=test_particles,
                    threshold=threshold, jitter_pixels=jitter_pixels,
                    condition_meaning="Digit class; internal indices 0..4 map to CLS:3,5,7,8,9",
                    evaluation_scope="Fresh particles from the same fixed references; not unseen handwriting",
                    coordinates="x=2*(column+0.5+jitter_x)/28-1; y=1-2*(row+0.5+jitter_y)/28")
    return dict(images=images, labels=labels, mnist_indices=indices,
                train_particles=train, test_particles=test,
                metadata_json=np.array(json.dumps(metadata)))


def sample_stroke_particles(image, count, rng, threshold=0.15, jitter_pixels=0.45):
    """Sample brightness-weighted pixels; jitter stays within that pixel's cell.

    `image` is uint8 [28,28]. Output [N,2] is in [-1,1]^2, with y upwards.
    Jitter is uniform in a square, bounded by jitter_pixels <= 0.5 per axis.
    Thus particles cannot wander arbitrarily away from the original stroke.
    """
    image = np.asarray(image)
    if image.shape != (28, 28) or image.dtype != np.uint8:
        raise ValueError("Expected uint8 MNIST image [28,28].")
    if count < 1 or not 0 <= threshold < 1 or not 0 < jitter_pixels <= 0.5:
        raise ValueError("Require count>0, threshold in [0,1), jitter_pixels in (0,0.5].")
    intensity = image.astype(np.float64) / 255.0
    weights = np.where((intensity >= threshold) & (intensity > 0), intensity, 0).ravel()
    if weights.sum() <= 0:
        raise ValueError("No foreground pixels survive the threshold.")
    flat = rng.choice(28 * 28, count, replace=True, p=weights / weights.sum())
    row, col = np.divmod(flat, 28)
    jitter = rng.uniform(-jitter_pixels, jitter_pixels, size=(count, 2))
    x = 2 * (col + 0.5 + jitter[:, 0]) / 28 - 1
    y = 1 - 2 * (row + 0.5 + jitter[:, 1]) / 28
    return np.stack([x, y], axis=-1).astype(np.float32)


def load_dataset(path):
    with np.load(path, allow_pickle=False) as saved:
        data = {k: saved[k].copy() for k in saved.files}
    metadata = json.loads(str(data["metadata_json"]))
    count = len(data["images"])
    if metadata.get("format_version") != 2 or count < 1 or data["images"].shape != (count, 28, 28):
        raise ValueError("Unsupported or invalid particle dataset.")
    if data["images"].dtype != np.uint8 or data["labels"].shape != (count,) or data["mnist_indices"].shape != (count,):
        raise ValueError("Invalid image or condition metadata.")
    if metadata["n_conditions"] != count or ((data["labels"] < 0) | (data["labels"] > 9)).any():
        raise ValueError("Invalid condition count or labels.")
    for key in ("train_particles", "test_particles"):
        a = data[key]
        if a.ndim != 3 or a.shape[0] != count or a.shape[1] < 1 or a.shape[-1] != 2 or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key}: expected finite [conditions,N,2].")
    data["metadata"] = metadata
    return data


def dataset_fingerprint(data):
    h = hashlib.sha256()
    for key in ("images", "labels", "mnist_indices", "train_particles", "test_particles"):
        a = np.ascontiguousarray(data[key])
        h.update(key.encode()); h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    h.update(str(data["metadata_json"]).encode())
    return h.hexdigest()
