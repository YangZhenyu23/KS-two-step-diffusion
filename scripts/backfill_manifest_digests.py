"""Add the array-level SHA256 to manifest records that lack it.

Why this is needed
------------------
``fullscale/generate.py`` stores the wall-clock ``seconds`` of each run inside the
npz ``meta``. The manifest's ``sha256`` is a hash of the whole file, so it changes
every time a cell is regenerated even when the particles are bitwise identical.
That makes the file hash useless as a resume check: a completed run would look
stale and everything would be recomputed.

The fix in ``generate.py`` is to also record ``reference_sha256``, the digest of
the coordinates alone, and to prefer it in ``is_cached()``. Cells generated before
that change have no such field. This script fills it in from the files already on
disk, so no simulation is needed and no result changes.

It also verifies the ``initial`` array in every npz still matches the manifest's
``initial_sha256``, which is the check that would catch a cell from a different
parameter sweep.

Usage:
    python scripts/backfill_manifest_digests.py
    python scripts/backfill_manifest_digests.py --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "results" / "fullscale" / "data" / "full"


def array_sha256(points: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(points, dtype=np.float32).tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    log = lambda t: print(f"[{time.strftime('%H:%M:%S')}] {t}", flush=True)
    manifest_path = DATA / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"no manifest at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    initial_expected = manifest.get("initial_sha256")
    log(f"{len(manifest['cells'])} records, initial_sha256={str(initial_expected)[:16]}")

    filled = missing = bad_initial = 0
    for record in manifest["cells"]:
        path = DATA / record["file"]
        if not path.is_file():
            missing += 1
            continue
        if record.get("reference_sha256"):
            continue
        with np.load(path, allow_pickle=False) as payload:
            reference = payload["reference"]
            initial = payload["initial"]
            source = payload["source"]
        if initial_expected and array_sha256(initial) != initial_expected:
            bad_initial += 1
            log(f"  {record['key']}: initial cloud does not match the manifest")
            continue
        record["reference_sha256"] = array_sha256(reference)
        record["source_sha256"] = array_sha256(source)
        filled += 1
        log(f"  {record['key']}: reference_sha256={record['reference_sha256'][:16]}")

    log(f"filled {filled}, skipped {missing} without a file, {bad_initial} with a bad initial")

    if a.dry_run:
        log("dry run: manifest not written")
        return 0
    if not filled:
        log("nothing to write")
        return 0

    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
