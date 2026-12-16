"""Stream the Bitahub results tree into cloud-archive/.

Run in an interactive terminal:

    python scripts/pull_cloud_archive.py

OpenSSH asks for the password on this console. Python never reads it.
The archive is local only; cloud-archive/ is gitignored.
"""
import os
import subprocess
import tarfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "root@xj-member.bitahub.com"
DEST_ROOT = ROOT / "cloud-archive"
REMOTE = r"""
set -eu
cd /root/ks-work/KS-two-step-diffusion
test -d results
bytes=$(du -sb results | awk '{print $1}')
echo "KS_BYTES $bytes" >&2
mkdir -p /tmp/ks-pull-meta
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  hostname
  git rev-parse HEAD
  git status -sb
  git log -1 --oneline
  nvidia-smi || true
  du -sh results results/fullscale results/fullscale/sensitivity_experiment || true
  find results -type d \( -name '*_v1' -o -name 'round*' \) | sort
} > /tmp/ks-pull-meta/manifest.txt
echo "KS_TAR_BEGIN" >&2
tar -czf - -C /root/ks-work/KS-two-step-diffusion results -C /tmp ks-pull-meta
echo "KS_TAR_END" >&2
"""


def main():
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = DEST_ROOT / f"bitahub-{stamp}"
    dest.mkdir(parents=True)
    archive = dest / "bitahub-results.tar.gz"
    env = os.environ.copy()
    env.pop("SSH_ASKPASS", None)
    env["SSH_ASKPASS_REQUIRE"] = "never"
    print(f"Saving to {dest}", flush=True)
    print("Enter the current Bitahub password if OpenSSH asks. Input is hidden.", flush=True)
    command = ["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=20",
               "-p", "42087", HOST, REMOTE]
    received = 0
    with archive.open("wb") as stream:
        with subprocess.Popen(command, stdout=subprocess.PIPE, env=env) as session:
            assert session.stdout is not None
            while True:
                chunk = session.stdout.read(1024 * 1024)
                if not chunk:
                    break
                stream.write(chunk)
                received += len(chunk)
                print(f"\rreceived {received / 2**20:.1f} MiB", end="", flush=True)
        print(flush=True)
        if session.returncode:
            raise SystemExit(f"KS_PULL_FAILED: SSH exit {session.returncode}; archive kept at {archive}")
    print(f"Extracting {archive} ({received / 2**20:.1f} MiB)", flush=True)
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(dest)
    print(f"KS_PULL_OK: {dest}", flush=True)


if __name__ == "__main__":
    main()
