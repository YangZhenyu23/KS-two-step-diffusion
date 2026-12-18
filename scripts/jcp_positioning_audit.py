"""Post-hoc analysis of the archived 4/16-step comparison. No new OT or simulation."""
from collections import defaultdict
from hashlib import sha256
import json

import numpy as np

if __package__:
    from . import independent_centroid_audit as audit
else:
    import independent_centroid_audit as audit


def translate(w0, w1, delta, offset):
    """Interpolate/extrapolate squared OT cost under a pure axial translation."""
    if np.any(abs(delta) < 1e-10):
        raise ValueError("translation is too small to invert")
    t = offset / delta
    square = w0**2 + t*(w1**2-w0**2) + t*(t-1)*delta**2
    assert np.all(square >= 0)
    return np.sqrt(square)


def main():
    root = audit.ROOT / "paired_revision_v1"
    checks = json.loads((root / "audit.json").read_text())
    files = {**checks["files"], "plan.json": checks["protocol"]}
    for name, digest in files.items():
        assert sha256((root / name).read_bytes()).hexdigest() == digest
    plan = json.loads((root / "plan.json").read_text())
    assert sha256((audit.ROOT / "round6_v1/training_moments.csv").read_bytes()).hexdigest() == plan["training_sha256"]
    train = audit.load("round6_v1/training_moments.csv")
    refs = audit.load("paired_revision_v1/references.csv")
    cases = plan["cases"]
    assert [r["key"] for r in refs] == [r["key"] for r in cases]
    x = audit.design(train)
    h = audit.design(cases) @ np.linalg.solve(x.T@x + .001*np.diag([0,1,1,1,1,1]), x.T)
    f4, f16 = (audit.anchor(cases, l) for l in (4, 16))
    g4, g16 = (audit.anchor(train, l) for l in (4, 16))
    c4, c16 = (audit.column(refs, f"c{l}_x") for l in (4, 16))
    mu = audit.column(cases, "mu")
    goals = {name:np.array([r["targets_xyzr"][name] for r in cases])
             for name in ("B4", "A4", "B16", "A16", "P9")}
    for before, after in [("B4","A4"), ("B16","A16"), ("B16","P9")]:
        np.testing.assert_array_equal(goals[before][:,1:], goals[after][:,1:])
    b4, a4, b16, a16, p9 = [goals[k][:,0] for k in ("B4","A4","B16","A16","P9")]
    np.testing.assert_allclose(a4-b4, (f16-f4)+(f4-h@g4), atol=1e-12, rtol=0)
    np.testing.assert_allclose(a16-b16, f16-h@g16, atol=1e-12, rtol=0)

    groups = defaultdict(dict)
    for r in audit.load("paired_revision_v1/detail.csv"):
        if r["level"] == "16" and r["metric"] == "particle":
            groups[(r["key"], r["seed"], r["draw"])][r["arm"]] = float(r["w2"])
    assert len(groups) == 360 and all(len(g)==8 for g in groups.values())
    index = {c["key"]:i for i, c in enumerate(cases)}
    ix = np.array([index[k[0]] for k in groups])
    assert np.all(np.bincount(ix)==15)
    w = {k:np.array([r[k] for r in groups.values()]) for k in plan["arms"]}
    def from_b16(center):
        return translate(w["B16"], w["A16"], (a16-b16)[ix], (center-b16)[ix])

    error = np.max(abs(from_b16(p9)-w["P9"]))
    print(f"P9 reconstruction max error {error:.3g}")
    assert error < 1e-10
    free = from_b16(f16)
    joint = mu > 4
    delta = w["B16"]-w["A16"]
    for label, mask in [("joint",joint), ("shear",~joint)]:
        print(label)
        for name, arr in [("reference 16-4", c16-c4), ("free 16-4", f16-f4),
                          ("free 4 minus its ridge prediction", f4-h@g4),
                          ("A4-B4", a4-b4), ("A16-B16",a16-b16),
                          ("B4 error", b4-c16), ("A4 error",a4-c16),
                          ("full cloud squared OT reduction B16 to A16",
                           (b16-c16)**2-(a16-c16)**2)]:
            print(f"  mean {name}: {arr[mask].mean():.8f}")
        for name, pred, cost in [("B16",b16,w["B16"]), ("P9",p9,w["P9"]),
                                 ("free x only with B16 radius",f16,free), ("A16",a16,w["A16"])]:
            rmse = np.sqrt(np.mean((pred[mask]-c16[mask])**2))
            print(f"  {name}: axial RMSE {rmse:.8f}, particle W2 {cost[mask[ix]].mean():.8f}")
        diff = (free-w["A16"])[mask[ix]].mean()
        print(f"  Residual vs free x only: {100*diff/free[mask[ix]].mean():.4f}%")
    for label, mask in [("all",joint), ("omit 13.6",joint & (mu<13.6)),
                        ("4.8",mu==4.8), ("8.9",mu==8.9), ("13.6",mu==13.6)]:
        effect = delta[mask[ix]].sum()
        pct = 100*effect/w["B16"][mask[ix]].sum()
        share = 100*effect/delta[joint[ix]].sum()
        print(f"{label}: A16 vs B16 gain {pct:.5f}%, share of absolute reduction {share:.5f}%")


if __name__ == "__main__":
    main()
