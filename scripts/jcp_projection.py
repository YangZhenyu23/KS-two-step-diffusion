"""Rebuild the small, binned illustration from the *pilot* KS checkpoint (CPU)."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fullscale import evaluate, scale_shape
from fullscale.model import sample_two_param
from fullscale.train import load_two
from dp_two_param import TwoParamCorrector, apply_corrector

DATA = ROOT / "results/fullscale"
OUT = DATA / "jcp/pilot_histograms.json"


def main():
    pilot = DATA / "extrapolation"
    mf_path = pilot / "mf_s88/mf_two_param.pt"
    dp_path = pilot / "dp_s88/dp_corrector.pt"
    cell = "s19_m05"  # maximum grid shear, baseline diffusivity
    base = DATA / "data/full"
    files = {p["key"]: p for p in json.loads((base / "manifest.json").read_text())["cells"]}
    path = base / files[cell]["file"]
    spec = json.loads((DATA / "round2_v1/calibration.json").read_text())["physics"]
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in (mf_path, dp_path)}
    mf, info = load_two(mf_path, "cpu")
    dp_info = torch.load(dp_path, map_location="cpu", weights_only=True)
    assert info["seed"] == dp_info["seed"] == 88
    assert set(info["cells"]) == set(spec["cells"]) and cell not in spec["cells"]
    dp = TwoParamCorrector()
    dp.load_state_dict(dp_info["model"])
    dp.eval()
    with np.load(path, allow_pickle=False) as f:
        source, ref = torch.from_numpy(f["source"]), f["reference"]
        meta = json.loads(f["meta"].item())
        assert np.array_equal(f["initial"], source.numpy())
    # The archive embeds wall time. Pin coordinate bytes separately.
    assert all(v == files[cell][k] for k, v in meta.items() if k != "seconds")
    hashes["reference"] = sha256(ref.tobytes()).hexdigest()
    hashes["source"] = sha256(source.numpy().tobytes()).hexdigest()
    assert hashes["reference"] == "9408c1f5b1db7ff5bec99ad046c6def8314191d16f00b4e306f9b1be16690b63"
    assert hashes["source"] == files[cell]["initial_sha256"]
    sigma, mu = meta["sigma"], meta["mu"]
    assert (sigma, mu) == (200, 1)
    raw = sample_two_param(mf, source, sigma, mu)
    fixed = scale_shape.restore(scale_shape.normalize(raw[None])[0][0], spec, sigma, mu)
    clouds = [ref, raw.numpy(), apply_corrector(dp, raw, sigma, mu), fixed.numpy()]
    grid = evaluate.shared_edges(clouds, 16)
    target = evaluate.measure(ref, grid, 16)
    scores = []
    for x in clouds:
        a = x.astype(np.float64)
        center = a.mean(0)
        radius = np.sqrt(((a-center)**2).sum(1).mean())
        w2 = 0. if x is ref else evaluate.solve(target, evaluate.measure(x, grid, 16))["w2"]
        scores.append(dict(cx=center[0], radius=radius, w2=w2))
    print(scores)
    # Match paper_reproduction/ks.py::_projections(bins=None, density=True).
    # Store counts, not particle positions; divide by N and bin area at render time.
    lo = np.min([x.min(0) for x in clouds], axis=0).astype(float)
    hi = np.max([x.max(0) for x in clouds], axis=0).astype(float)
    edges = [np.arange(np.floor(l/.05)*.05-.05, np.ceil(h/.05)*.05+.075, .05)
             for l, h in zip(lo, hi)]
    counts = []
    for x in clouds:
        assert x.shape == (100000, 3) and np.isfinite(x).all()
        row = []
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            hist = np.histogram2d(x[:, a], x[:, b], bins=(edges[a], edges[b]))[0]
            assert hist.sum() == len(x)
            row.append(hist.astype(int).tolist())
        counts.append(row)
    result = dict(cell=cell, sigma=sigma, mu=mu, seed=88, n=len(ref), sha256=hashes, scores=scores,
                  rows=["Reference", "MF", "MF + DP", "Calibrated MF"],
                  edges=[e.round(6).tolist() for e in edges], counts=counts)
    payload = json.dumps(result, separators=(",", ":")) + "\n"
    assert len(payload.encode()) < 5_000_000
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(payload, encoding="utf8")
    print(OUT, len(payload), "bytes")


if __name__ == "__main__":
    main()
