"""Read-only SHA256 verifier for all locked ks_projection scripts and check manifests.

Does not import Torch or initialize CUDA. Safe to run while background jobs are active.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PKG = Path(__file__).resolve().parent
FP = ROOT / "results/fullscale/force_projection"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    checked = 0
    failures: list[str] = []

    def expect(label: str, path: Path, digest: str) -> None:
        nonlocal checked
        checked += 1
        if not path.is_file():
            failures.append(f"MISSING {label}: {path}")
            return
        actual = sha256(path)
        if actual != digest:
            failures.append(f"MISMATCH {label}: {path.name} expected {digest[:12]} got {actual[:12]}")

    code_manifests = [
        ("panel_v1/plan.json", "code"),
        ("panel_v1/scores/design.json", "code"),
        ("panel_v1/mesh/design.json", "code"),
        ("bridge_v1/design.json", "code"),
        ("matching_v1/design.json", "code"),
        ("refinement_v1/design.json", "code"),
    ]
    for rel, field in code_manifests:
        mpath = FP / rel
        if not mpath.is_file():
            failures.append(f"MISSING manifest {rel}")
            continue
        doc = read_json(mpath)
        for mod, digest in doc.get(field, {}).items():
            expect(f"{rel}:{mod}", PKG / f"{mod}.py", digest)

    # Extras & previous scripts referenced in score/bridge designs
    s_doc = read_json(FP / "panel_v1/scores/design.json")
    for fname, digest in s_doc.get("extras", {}).items():
        expect(f"scores/design.json:{fname}", ROOT / "scripts" / fname, digest)

    b_doc = read_json(FP / "bridge_v1/design.json")
    for mod, digest in b_doc.get("previous", {}).items():
        expect(f"bridge/design.json:{mod}", ROOT / "scripts" / f"{mod}.py", digest)

    bs_path = FP / "bridge_v1/scores/design.json"
    if bs_path.is_file():
        bs_doc = read_json(bs_path)
        if "script" in bs_doc:
            expect("bridge/scores/design.json:bridge_score", PKG / "bridge_score.py", bs_doc["script"])

    single_checks = [
        ("kernel_checks.json", "script", "physics.py"),
        ("projection_checks.json", "script", "fast.py"),
        ("mesh_check.json", "script", "mesh.py"),
        ("anchor_checks.json", "code", "anchors.py"),
        ("assignment_checks.json", "code", "assignment.py"),
        ("gaussian_checks.json", "script", "gaussian_force.py"),
        ("shear_checks.json", "code", "shear_step.py"),
    ]
    for rel, field, fname in single_checks:
        mpath = FP / rel
        if mpath.is_file():
            doc = read_json(mpath)
            if field in doc and isinstance(doc[field], str):
                expect(f"{rel}:{fname}", PKG / fname, doc[field])

    tp_path = FP / "time_pilot.json"
    if tp_path.is_file():
        tp_doc = read_json(tp_path)
        for mod, digest in tp_doc.get("files", {}).items():
            expect(f"time_pilot.json:{mod}", PKG / f"{mod}.py", digest)
        if "scores" in tp_doc:
            expect("time_pilot.json:time_pilot.csv", FP / "time_pilot.csv", tp_doc["scores"])

    for folder in ("conditional_v1", "virial_v2"):
        dpath = FP / folder / "done.json"
        if dpath.is_file():
            doc = read_json(dpath)
            for fname, digest in doc.get("files", {}).items():
                expect(f"{folder}/done.json:{fname}", FP / folder / fname, digest)

    if failures:
        print(f"LOCK CHECK FAILED ({len(failures)} / {checked}):", file=sys.stderr)
        for line in failures:
            print(" ", line, file=sys.stderr)
        return 1
    print(f"LOCK CHECK OK: {checked} locked hashes verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
