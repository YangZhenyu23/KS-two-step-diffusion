"""The four final evaluation figures."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from .common import key

COLORS = {"reference": "#64748b", "mf": "#2563eb", "dp": "#e11d48"}
LABELS = {"reference": "Reference", "mf": "MeanFlow", "dp": "Two-step"}
METHODS = tuple(COLORS)


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_metrics(cfg, summary, run, figdir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, train in zip(axes, (True, False)):
        for name in METHODS:
            rows = sorted((r for r in summary if r["method"] == name and
                           (r["split"] == "train") == train), key=lambda r: r["a"])
            label = "Reference self-distance" if name == "reference" else LABELS[name]
            ax.errorbar([r["a"] for r in rows], [r["w2_mean"] for r in rows], lw=1,
                        yerr=[r["w2_sampling_sd"] or 0 for r in rows], color=COLORS[name], label=label)
            for row in rows:
                marker = "^" if row["split"] == "extrapolation" else "o"
                ax.scatter(row["a"], row["w2_mean"], marker=marker, color=COLORS[name], s=25)
        ax.axvspan(min(cfg.train_a), max(cfg.train_a), color="gray", alpha=.07)
        ax.set(title="Seen training parameters" if train else "Held-out: ○ interpolation, △ extrapolation",
               xlabel="Potential strength a", ylabel="Raw histogram W2")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, figdir / "distribution_errors.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    av = sorted({row["a"] for row in summary})
    truth = [json.loads((run / "data" / f"truth_{key(a)}.json").read_text())["rates"][0] for a in av]
    truth_label = "Finite-volume reference"
    if cfg.case == "ou":
        truth_label = "Exact killed OU" if cfg.kill else "Exact λ₁=a"
    ax.plot(av, truth, "k-", lw=2, label=truth_label)
    for name in METHODS:
        rows = sorted((r for r in summary if r["method"] == name), key=lambda r: r["a"])
        ax.errorbar([r["a"] for r in rows], [r["rate_mean"] for r in rows],
                    yerr=[r["rate_sampling_sd"] or 0 for r in rows], marker=".", lw=1,
                    label=LABELS[name], color=COLORS[name])
    quantity = "Principal killing rate" if cfg.kill else "Nonzero spectral gap"
    ax.set(xlabel="Potential strength a", ylabel=quantity, title=f"{cfg.case} · {quantity}")
    ax.axvspan(min(cfg.train_a), max(cfg.train_a), color="gray", alpha=.07)
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    save(fig, figdir / "eigenvalues.png")


def plot_particles(cfg, maps, limit, figdir):
    columns = ["source", *METHODS]
    for group in tqdm(("train", "test"), desc="Rendering particle figures", unit="fig"):
        conditions = [(s, a) for s, a in cfg.conditions(False) if (s == "train") == (group == "train")]
        fig, axes = plt.subplots(len(conditions), len(columns), squeeze=False, layout="constrained",
                                 figsize=(3 * len(columns) + .7, 2.8 * len(conditions)))
        for row, (split, a) in zip(axes, conditions):
            panels = maps[split, a]
            vmax = max(h.max() for h, _ in panels.values())
            for col, (ax, name) in enumerate(zip(row, columns)):
                h, outside = panels[name]
                mesh = ax.imshow(h, extent=(-limit, limit, -limit, limit), origin="lower",
                                 cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest",
                                 aspect="equal")
                title = LABELS.get(name, "Source N(0,I₂)")
                ax.set_title(f"{title} · outside {outside:.2%}", fontsize=9)
                ax.set_xlabel("x")
                if col == 0:
                    ax.set_ylabel(f"{split}\na={a:.4g}\ny")
            fig.colorbar(mesh, ax=row.tolist(), shrink=.75, pad=.015, label="Density")
        fig.suptitle(f"{cfg.case} · {group} · seed {cfg.seed}")
        save(fig, figdir / f"particles_{group}.png")
