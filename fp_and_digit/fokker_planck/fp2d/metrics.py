"""Raw Euclidean W2 on hard histograms, and separately labeled sliced W2."""
import numpy as np
import ot
from scipy.spatial.distance import cdist


def common_halfwidth(clouds, initial=5.):
    largest = max(float(np.max(np.abs(x))) for x in clouds)
    if not np.isfinite(largest):
        raise ValueError("Nonfinite particles in metric computation")
    return max(initial, np.ceil(largest*1.001*2)/2)


def histogram(x, bins=96, halfwidth=5.):
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("Metrics require finite (N,2) particles")
    overflow = int(np.any(np.abs(x) > halfwidth, axis=1).sum())
    if overflow:
        raise ValueError(f"{overflow} particles overflow histogram; expand common domain first")
    edges = np.linspace(-halfwidth, halfwidth, bins+1)
    hist, _, _ = np.histogram2d(x[:, 0], x[:, 1], bins=(edges, edges))
    centers = (edges[:-1]+edges[1:])/2
    i, j = np.nonzero(hist)
    # We normalize by the original N, not by a truncated in-box count.
    return hist[i, j]/len(x), np.column_stack((centers[i], centers[j])), overflow


def histogram_w2(x, y, bins=96, halfwidth=5.):
    a, px, _ = histogram(x, bins, halfwidth)
    b, py, _ = histogram(y, bins, halfwidth)
    cost = cdist(px, py, metric="sqeuclidean")
    w2sq, log = ot.emd2(a, b, cost, numItermax=1000000, log=True, numThreads=1)
    if log.get("warning"):
        raise RuntimeError(f"Exact histogram OT failed: {log['warning']}")
    return float(np.sqrt(max(0., w2sq)))


def sliced_w2(x, y, directions=256, seed=314159):
    if len(x) != len(y):
        raise ValueError("Sliced W2 protocol uses equal cloud counts")
    d = np.random.default_rng(seed).normal(size=(directions, 2))
    d /= np.linalg.norm(d, axis=1)[:, None]
    sums = []
    for block in np.array_split(d, max(1, int(np.ceil(directions/16)))):
        a = np.sort(np.asarray(x, dtype=float)@block.T, axis=0)
        b = np.sort(np.asarray(y, dtype=float)@block.T, axis=0)
        sums.extend(np.mean((a-b)**2, axis=0))
    return float(np.sqrt(np.mean(sums)))
