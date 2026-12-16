"""Pull and SHA256-verify Round 6 results into results/fullscale/round6_v1/.

Run in an interactive terminal:

    python scripts/pull_round6.py --port 42095

OpenSSH prompts for the password on the console; Python never reads or stores credentials.
All files in round6_finished.json are SHA256-verified on raw bytes first. Any pretty-printed
JSON >= 5 MB (such as canonical_projections.json) is archived raw in gitignored
cloud-archive/round6_v1/ and stored losslessly in compact JSON (< 5 MB) under
results/fullscale/round6_v1/.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/fullscale/round6_v1"
RAW_ARCHIVE = ROOT / "cloud-archive/round6_v1"
MAX_GIT_BYTES = 5_000_000
REMOTE_DIR = (
    "/root/ks-work/KS-two-step-diffusion/"
    "results/fullscale/sensitivity_experiment/p5_extrapolation_v1/round6_v1"
)
EXPECTED_FILES = (
    "plan.json",
    "training_moments.csv",
    "canonical_projections.json",
    "multifidelity/summary.json",
    "multifidelity/detail.csv",
    "attractive/training.json",
    "attractive/summary.json",
    "attractive/detail.csv",
)
REMOTE_SCRIPT = f"""
set -eu
cd "{REMOTE_DIR}"
test -f round6_finished.json
tar -czf - round6_finished.json {' '.join(EXPECTED_FILES)}
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_and_extract(
    archive_bytes: bytes,
    dest: Path = DEST,
    raw_archive: Path | None = RAW_ARCHIVE,
) -> dict:
    """Validate member paths and SHA256 hashes, keeping tracked files < 5 MB."""
    allowed = {"round6_finished.json", *EXPECTED_FILES}
    extracted: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as bundle:
        for member in bundle.getmembers():
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            if name not in allowed:
                raise ValueError(f"unexpected archive member: {member.name}")
            handle = bundle.extractfile(member)
            if handle is None:
                raise ValueError(f"unreadable archive member: {name}")
            extracted[name] = handle.read()

    missing = allowed - set(extracted)
    if missing:
        raise ValueError(f"missing Round 6 files: {sorted(missing)}")

    done = json.loads(extracted["round6_finished.json"].decode("utf8"))
    if not done.get("complete"):
        raise ValueError("round6_finished.json reports complete != true")
    files = done.get("files", {})
    if set(files) != set(EXPECTED_FILES):
        raise ValueError(f"unexpected file manifest in round6_finished.json: {sorted(files)}")
    for rel, expected_hash in files.items():
        actual_hash = sha256_bytes(extracted[rel])
        if actual_hash != expected_hash:
            raise ValueError(f"SHA256 mismatch for {rel}: {actual_hash} != {expected_hash}")

    if raw_archive is not None:
        for rel, raw in sorted(extracted.items()):
            raw_path = raw_archive / rel
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(raw)

    for rel, raw in sorted(extracted.items()):
        if len(raw) < MAX_GIT_BYTES:
            out_path = dest / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(raw)
        elif rel.endswith(".json"):
            parsed = json.loads(raw.decode("utf8"))
            compact = (json.dumps(parsed, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf8")
            if len(compact) >= MAX_GIT_BYTES:
                raise ValueError(f"compacted {rel} still >= 5 MB ({len(compact)} bytes)")
            compact_name = rel[:-5] + "_compact.json"
            out_path = dest / compact_name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(compact)
        else:
            raise ValueError(f"{rel} exceeds 5 MB repository limit ({len(raw)} bytes)")
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="root@xj-member.bitahub.com")
    parser.add_argument("--port", type=int, default=42095)
    args = parser.parse_args()

    env = os.environ.copy()
    env.pop("SSH_ASKPASS", None)
    env["SSH_ASKPASS_REQUIRE"] = "never"
    print(f"Connecting to {args.host}:{args.port} (StrictHostKeyChecking=yes)...", flush=True)
    print("Enter the Bitahub SSH password if OpenSSH prompts (input is hidden).", flush=True)
    cmd = [
        "ssh", "-T",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "ConnectTimeout=20",
        "-p", str(args.port),
        args.host,
        REMOTE_SCRIPT,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, env=env)
    if proc.returncode != 0:
        raise SystemExit(f"KS_ROUND6_PULL_FAILED: SSH exited with code {proc.returncode}")
    done = verify_and_extract(proc.stdout, DEST, RAW_ARCHIVE)
    print(f"KS_ROUND6_PULL_OK: verified {len(EXPECTED_FILES)} files in {DEST}", flush=True)
    print("Protocol:", done["protocol"], flush=True)
    print("Decision:", json.dumps(done["decision"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
