"""Sample independent particle clouds from the five fixed local digit references."""
import argparse
from pathlib import Path
import json
import numpy as np

from mnist_particles import make_fixed_dataset

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT / "mnist_data")
    p.add_argument("--train-particles", type=int, default=8192)
    p.add_argument("--test-particles", type=int, default=4096)
    p.add_argument("--threshold", type=float, default=0.15)
    p.add_argument("--jitter-pixels", type=float, default=0.45)
    p.add_argument("--seed", type=int, default=88)
    args = p.parse_args()
    if args.output_dir.exists():
        p.error("Output directory already exists; choose a new directory.")
    data = make_fixed_dataset(train_particles=args.train_particles, test_particles=args.test_particles,
                              seed=args.seed, threshold=args.threshold, jitter_pixels=args.jitter_pixels)
    args.output_dir.mkdir(parents=True)
    np.savez_compressed(args.output_dir / "particles.npz", **data)
    metadata = json.loads(str(data["metadata_json"]))
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), squeeze=False)
    for col, label in enumerate(data['labels']):
        axes[0, col].imshow(data['images'][col], cmap='gray', vmin=0, vmax=255)
        axes[0, col].set_title(f'CLS:{label}')
        points = data['train_particles'][col, :2048]
        axes[1, col].scatter(points[:, 0], points[:, 1], s=1, color='black', linewidths=0)
        axes[1, col].set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal')
    for row, title in enumerate(('Fixed reference', 'Target particles')):
        axes[row, 0].text(-0.12, 0.5, title, rotation=90, va='center', ha='center',
                          transform=axes[row, 0].transAxes)
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(args.output_dir / 'targets_01.png', dpi=150)
    plt.close(fig)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
