"""Rebuild JCP artwork, numeric table rows and the fixed-shape audit. No checkpoints."""
from hashlib import sha256
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/fullscale"
OUT = ROOT / "docs/jcp"
FIG = OUT / "figures"
REGIONS = ["interpolation", "sigma_extrap", "mu_extrap", "corner"]
NAMES = ["Interior", "Shear only", "Diffusion only", "Joint"]
BLUE, RED, INK, GOLD = "#006DA6", "#BD470D", "#253749", "#EBBB55"
mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "mathtext.fontset": "dejavusans", "font.size": 9,
                     "axes.linewidth": .65, "axes.spines.right": False,
                     "axes.spines.top": False, "xtick.major.size": 3,
                     "ytick.major.size": 3, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.frameon": False, "axes.titlesize": 9, "text.color": INK})
sources = {}


def load(name):
    path = DATA / name
    sources[name] = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return pd.read_csv(path) if name.endswith(".csv") else json.loads(path.read_text(encoding="utf8"))


def save(fig, number):
    fig.savefig(FIG / f"fig{number:02}.pdf", bbox_inches="tight", pad_inches=.035, dpi=600,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def projections():
    p = load("jcp/pilot_histograms.json")
    widths = [np.ptp(p["edges"][k]) for k in [0, 0, 1]]
    fig, axes = plt.subplots(4, 3, figsize=(7.1, 6.7), width_ratios=widths)
    fig.subplots_adjust(wspace=.32, hspace=.12, bottom=.145, left=.16, right=.99, top=.95)
    for j, (x, y) in enumerate([(0, 1), (0, 2), (1, 2)]):
        u, v = (np.array(p["edges"][k]) for k in (x, y))
        counts = np.array([row[j] for row in p["counts"]])
        assert np.all(counts.sum((1, 2)) == p["n"])
        z = counts / (p["n"] * np.outer(np.diff(u), np.diff(v)))
        axes[0, j].set_title(f"({chr(97+j)})  " + "xyz"[x] + "–" + "xyz"[y])
        for i, ax in enumerate(axes[:, j]):
            # Rasterize only the flat cell colors; a vector mesh shows white seams
            # in several PDF viewers. Axes, tick labels and lettering stay vector.
            im = ax.pcolormesh(u, v, z[i].T, cmap="viridis", vmin=0, vmax=z.max(),
                               rasterized=True, antialiased=False)
            ax.set_aspect("equal", adjustable="box")
            ax.set_anchor("S")
            ax.set_xticks([0, 1, 2, 3, 4] if x == 0 else [-1, 0, 1])
            ax.tick_params(labelbottom=i == 3, pad=2)
            ax.set_ylabel("xyz"[y], rotation=0, labelpad=5)
            if j == 0:
                ax.text(-.32, .5, p["rows"][i].replace("Calibrated ", "Calibrated\n"),
                        ha="right", va="center", transform=ax.transAxes)
            if i == 3:
                ax.set_xlabel("xyz"[x], labelpad=1)
        box = axes[-1, j].get_position()
        cb = fig.colorbar(im, cax=fig.add_axes([box.x0, .035, box.width, .017]),
                          orientation="horizontal")
        cb.ax.tick_params(pad=1)
    save(fig, 1)


def sweeps(df):
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.25), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=.11, hspace=.29, top=.8)
    for i, (ax, (mu, part)) in enumerate(zip(axes.flat, df.groupby("mu"))):
        ax.axvspan(150, 225, color="#EDF1F5")
        ax.axvline(150, color="#738090", lw=.7, ls=":")
        for arm, label, col, line in [("direct", "MF (1)", INK, "o-"),
                                      ("calibrated", "Calibrated MF (1)", RED, "s--"),
                                      ("calibrated_two", "Calibrated MF (2)", BLUE, "^-.")]:
            d = part[part.model == arm].groupby(["sigma", "seed"]).w2.mean().unstack()
            ax.plot(d.index, d.mean(axis=1), line, c=col, ms=4.2, mfc="white",
                    mew=1, lw=1.25, label=label)
        ax.set_title(f"({chr(97+i)})  $\\mu={mu:g}$", loc="left", pad=3)
        ax.set(xticks=[35, 85, 135, 185, 215], xlim=(25, 225))
        ax.grid(axis="y", lw=.4, alpha=.5)
        if i % 3 == 0:
            ax.set_ylabel(r"$W_{2,16}$")
        if i >= 3:
            ax.set_xlabel(r"Shear $\sigma$")
    upper = df[df.model.isin(["direct", "calibrated", "calibrated_two"])].groupby(
        ["model", "sigma", "mu"]).w2.mean().max()
    axes[0, 0].set_ylim(0, upper*1.08)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3)
    save(fig, 2)


def maps(df):
    p = df.pivot_table(index=["mu", "sigma"], columns="model", values="w2")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.28), sharey=True)
    fig.subplots_adjust(wspace=.12, bottom=.325, left=.08, right=.99)
    for ax, arm, title in zip(axes, ["center_only", "radius_only", "calibrated"],
                              ["(a) Centroid", "(b) Radius", "(c) Both"]):
        gain = (100*(1-p[arm]/p.direct)).unstack()
        im = ax.imshow(gain, origin="lower", norm=TwoSlopeNorm(0, -15, 50), cmap="RdBu")
        ax.set_xticks(range(6), gain.columns.astype(int), rotation=45)
        ax.set_yticks(range(6), [f"{x:g}" for x in gain.index])
        ax.axvline(2.5, lw=.95, color=INK)
        ax.axhline(2.5, lw=.95, color=INK)
        ax.set_title(title)
        for (i, j), value in np.ndenumerate(gain.to_numpy()):
            ax.text(j, i, f"{value:.0f}" if abs(value) >= .5 else "0", fontsize=7.6,
                    ha="center", va="center", color="white" if value < -9 or value > 30 else INK)
    axes[0].set_ylabel(r"Diffusivity $\mu$")
    fig.colorbar(im, cax=fig.add_axes([.24, .081, .58, .042]), orientation="horizontal",
                 ticks=[-15, -10, -5, 0, 10, 20, 30, 40, 50])
    fig.text(.53, .166, r"Shear $\sigma$", ha="center")
    fig.text(.22, .087, r"Gain (%)", ha="right")
    save(fig, 3)


def sensitivity(d):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.1, 2.75))
    fig.subplots_adjust(wspace=.14, left=.21, top=.73)
    stats = []
    for ax, reg, name in zip(axes, REGIONS[1::2], ["(a) Shear only", "(b) Joint"]):
        ax.axvline(0, color=INK, lw=.8)
        for y, (dt, metric) in enumerate([("fine", "particle"), ("fine", "hist16"),
                                         ("coarse", "particle"), ("coarse", "hist16")]):
            z = d[(d.region == reg) & (d.dt == dt) & (d.metric == metric)]
            s = z.groupby("seed")[["direct", "calibrated"]].mean()
            gains = 100*(1-s.calibrated/s.direct)
            pooled = 100*(1-s.calibrated.mean()/s.direct.mean())
            stats.append(dict(region=reg, dt=dt, metric=metric, gain_pct=pooled,
                              seed_pct=gains.to_dict()))
            ax.hlines(y, -12, 48, color="#D9DEE4", lw=.65)
            for k, (seed, val) in enumerate(gains.items()):
                ax.plot(val, y+.16*(k-1), ["o", "s", "^"][k], color=BLUE, mfc="white",
                        ms=5, label=str(seed) if y == 0 else None)
            ax.plot(pooled, y, "D", ms=5, c=RED, label="Pooled" if y == 0 else None)
        ax.set_title(name, loc="left")
        ax.set(xlim=(-13, 50), ylim=(-.45, 3.45), xlabel="Error reduction (%)")
        ax.set_yticks(range(4), ["Fine, particles", "Fine, bins", "Coarse, particles", "Coarse, bins"])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4)
    save(fig, 4)
    return stats


def oracle(d):
    p = d[d.metric == "particle"].copy()
    assert len(p) == 648
    p["gap"] = p.calibrated**2-p.optimal**2
    p["scale"] = (p.predicted_radius-p.optimal_radius)**2
    residual = float((p.gap-p.center_sq-p.scale).abs().max())
    assert residual < 1e-8
    idx = [(reg, dt) for reg in REGIONS[1::2] for dt in ["coarse", "fine"]]
    a = p.groupby(["region", "dt"]).mean(numeric_only=True).loc[idx].copy()
    a["centroid_fraction"] = a.center_sq/a.gap
    a["total_fraction"] = a.center_sq/p.assign(sq=p.calibrated**2).groupby(["region", "dt"]).sq.mean()
    fig, (l, r) = plt.subplots(1, 2, figsize=(7.15, 2.95), sharey=True)
    fig.subplots_adjust(wspace=.22, top=.73)
    y = np.array([3.3, 2.3, 1, 0])
    l.hlines(y, a.optimal, a.direct, lw=1, color="#95A4AD")
    for k, lab, code, color, dy in [("direct", "MF", "o", INK, .11),
                                    ("calibrated", "Calibrated", "s", RED, 0),
                                    ("optimal", "Optimum", "^", BLUE, -.11)]:
        l.plot(a[k], y+dy, code, color=color, label=lab, ms=5)
    l.set_yticks(y, ["Shear, coarse", "Shear, fine", "Joint, coarse", "Joint, fine"])
    l.set(xlim=(.12, .31), ylim=(-.55, 3.85), xlabel=r"Mean particle $W_2$")
    l.set_title("(a) Fixed-shape comparison", loc="left")
    r.barh(y, a.center_sq, height=.5, color=BLUE, label="Centroid")
    r.barh(y, a.scale, left=a.center_sq, height=.5, color=GOLD, hatch="///",
           edgecolor="#755927", linewidth=.35, label="Radius")
    for j, v in zip(y, a.centroid_fraction):
        r.text(.046, j, f"{v:.1%}", va="center", fontsize=8)
    r.set(xlim=(0, .059), xticks=[0, .01, .02, .03, .04], xlabel=r"Mean excess squared $W_2$")
    r.set_title("(b) Gap to the optimum", loc="left")
    for ax in [l, r]:
        ax.axhline(1.65, lw=.6, color="#BCC6CB")
        ax.grid(axis="x", alpha=.26)
        ax.set_axisbelow(True)
    handles = [ax.get_legend_handles_labels() for ax in (l, r)]
    fig.legend(handles[0][0]+handles[1][0], handles[0][1]+handles[1][1],
               loc="upper center", ncol=5, columnspacing=1.15, handletextpad=.5)
    save(fig, 5)
    cols = ["direct", "calibrated", "optimal", "gap", "center_sq", "scale",
            "centroid_fraction", "total_fraction"]
    return dict(max_abs_residual=residual, means=a[cols].reset_index().to_dict("records"))


def exploratory():
    far = load("overnight_v1/s4_boundary.json")["calibrated_vs_direct"]
    transfer = load("overnight_v1/s4_transfer.json")
    fig, (l, r) = plt.subplots(1, 2, figsize=(7.1, 2.65))
    fig.subplots_adjust(wspace=.49, left=.16, right=.97, top=.72, bottom=.21)
    for ax, group, keys, labels, name, xmax in [
            (l, far, ["far_mu_low", "far_mu_high", "far_sigma"],
             ["Low diffusion", "High diffusion", "High shear"], "(a) Far extrapolation", .76),
            (r, transfer["scaled_r0_vs_direct"], ["r0_0.7", "r0_1.3"],
             ["$R_0=0.7$", "$R_0=1.3$"], "(b) Initial radius", 1.16)]:
        y = np.arange(len(keys))[::-1]
        raw, fixed = [[group[k][a] for k in keys] for a in ("baseline", "candidate")]
        ax.hlines(y, fixed, raw, lw=1, color="#8696A5")
        ax.plot(raw, y, "o", c=INK, ms=5, label="MF")
        ax.plot(fixed, y, "s", c=RED, ms=5, label="Calibrated MF")
        ax.set_yticks(y, labels)
        ax.set(xlim=(0, xmax), ylim=(-.54, len(y)-.46), xlabel=r"Mean $W_{2,16}$")
        ax.grid(axis="x", alpha=.32)
        ax.set_title(name, loc="left")
    r.plot([transfer["fixed_r0_vs_direct"][k]["candidate"] for k in ("r0_0.7", "r0_1.3")],
           [1.13, .13], "^", color=BLUE, mfc="white", ms=5.5, label="Calibration at $R_0=1$")
    fig.legend(*r.get_legend_handles_labels(), ncol=3, loc="upper center")
    save(fig, 6)


def tables(d):
    plan = load("round2_v1/plan.json")
    train = plan["training"]
    assert len(set(train)) == 45 and set(train) == set(load("round2_v1/calibration.json")["physics"]["cells"])
    codes = ["".join(sorted(k[-1] for k in train if k.startswith(f"s{i:02}_"))) for i in range(15)]
    assert all(codes) and sum(map(len, codes)) == 45
    (OUT/"training.tex").write_text(r"\texttt{"+", ".join(codes)+"}\n", encoding="ascii")
    ablation = load("round3_v1/t2_summary.json")
    rows = []
    for k in ["log_abs", "log_res", "phys_abs", "calibrated", "log_abs_fixed", "log_res_fixed"]:
        col = "Log" if k.startswith("log") else "Physical"
        center = "Physical" if k.endswith("fixed") else col
        response = r"$\log r$" if "abs" in k else r"$\log(r/b)$"
        if k == "log_abs_fixed":
            rows.append(r"\midrule")
        vals = [ablation[reg]["models"][k]["w2"] for reg in REGIONS[1:]+["external"]]
        rows.append(f"{center} & {col} & {response} & "+" & ".join(f"{v:.5f}" for v in vals)+r" \\")
    (OUT/"basis.tex").write_text("\n".join(rows)+"\n", encoding="ascii")
    rows = []
    for name, region in zip(NAMES+["All exterior"], REGIONS+[None]):
        s = d[d.region == region] if region else d[d.region != REGIONS[0]]
        a = s.groupby("model").w2.mean()
        vals = [a[k] for k in ["direct", "center_only", "radius_only", "calibrated"]]
        gain = 100*(1-a.calibrated/a.direct)
        rows.append(name+" & "+" & ".join(f"{v:.5f}" for v in vals)+f" & {gain:.2f}"+r" \\")
    (OUT/"regional.tex").write_text("\n".join(rows)+"\n", encoding="ascii")
    timings = load("round2_v1/r3_latency.json")["seeds"]
    e = d[(d.seed <= 90) & (d.region != REGIONS[0])].pivot_table(
        index="seed", columns="model", values="w2")
    rows = []
    for name, k in zip(["MF", "Calibrated MF", "MF twice", "Calibrated MF twice",
                        "MF + DP", "MF + DP, calibrated", "MF + unit DP, rescaled"],
                       ["direct", "calibrated", "direct_two", "calibrated_two",
                        "direct_dp", "dp_then_calibrated", "unit_dp_renorm"]):
        ms, mem = [np.mean([s[k][f] for s in timings.values()]) for f in ("median_ms", "extra_mib")]
        rows.append(f"{name} & {1 if k in ('direct','calibrated') else 2} & "
                    f"{e[k].mean():.5f} & {ms:.2f} & {mem:.1f}"+r" \\")
    (OUT/"budget.tex").write_text("\n".join(rows)+"\n", encoding="ascii")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = load("round2_v1/factorial36/detail.csv")
    s = load("round3_v1/t34/detail.csv")
    assert len(d) == 3384 and not d.duplicated(["key", "rep", "seed", "model"]).any()
    assert len(s) == 864 and not s.duplicated(["key", "rep", "seed", "dt", "metric", "draw"]).any()
    assert d.groupby("model").size().value_counts().to_dict() == {360: 7, 216: 4}
    for df, names in [(d, ["w2"]), (s, ["direct", "calibrated"])]:
        assert np.isfinite(df[names]).all().all()
    pooled = d.groupby(["region", "model"]).w2.mean().unstack()
    g = 1-pooled.calibrated/pooled.direct
    delta = pooled.direct-pooled.calibrated
    contrast = [v.sigma_extrap-v.corner for v in (g, delta)]
    check = load("round2_v1/round2_finished.json")["regional"]["pooled"]
    np.testing.assert_allclose(contrast, check, atol=1e-12, rtol=0)
    projections()
    sweeps(d)
    maps(d)
    tables(d)
    exploratory()
    audit = dict(contrast=contrast, sensitivity=sensitivity(s), oracle=oracle(s),
                 sha256_lf=sources)
    (DATA/"jcp/audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n",
                                      encoding="utf8")
    print("Verified", len(d), "primary scores;", len(s), "sensitivity rows.", audit["oracle"])


if __name__ == "__main__":
    main()
