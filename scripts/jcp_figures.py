"""Rebuild JCP artwork, numeric table rows and the fixed-shape audit. No checkpoints."""
from hashlib import sha256
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/fullscale"
OUT = ROOT / "docs/jcp"
FIG = OUT / "figures"
REGIONS = ["interpolation", "sigma_extrap", "mu_extrap", "corner"]
NAMES = ["Interior", "Shear only", "Diffusion only", "Joint"]
BLUE, RED, INK, GOLD = "#176491", "#B54116", "#1D2630", "#EDC677"
mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "STIXGeneral",
                     "mathtext.fontset": "stix", "font.size": 10,
                     "axes.linewidth": .55, "axes.spines.right": False,
                     "axes.spines.top": False, "xtick.major.size": 3,
                     "ytick.major.size": 3, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "xtick.major.width": .55, "ytick.major.width": .55,
                     "legend.frameon": False, "axes.titlesize": 10, "text.color": INK})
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
    assert (p["sigma"], p["mu"]) == (200, 1)
    # One column per method, one row per projection. The two x projections
    # share abscissae. Equal physical aspect ratios are retained in all planes.
    fig = plt.figure(figsize=(7.15, 5.5))
    lefts = [.092, .302, .512, .722]
    for i, (left, name) in enumerate(zip(lefts, p["rows"])):
        cx = left + .097
        fig.text(cx, .972, "IPM reference" if i == 0 else name,
                 ha="center", fontsize=10, weight="bold")
        fig.text(cx, .936, r"$W_{2,16}=%.4f$" % p["scores"][i]["w2"],
                 ha="center", fontsize=9)
    peak = max(np.max(h) for row in p["counts"] for h in row)/(p["n"]*.05**2)
    for edge in p["edges"]:
        np.testing.assert_allclose(np.diff(edge), .05)
    vmax = np.ceil(peak*10)/10
    for j, (x, y) in enumerate([(0, 1), (0, 2), (1, 2)]):
        u, v = (np.array(p["edges"][k]) for k in (x, y))
        counts = np.array([row[j] for row in p["counts"]])
        assert np.all(counts.sum((1, 2)) == p["n"])
        z = counts / (p["n"] * np.outer(np.diff(u), np.diff(v)))
        bottom = [.750, .576, .355][j]
        fig.text(.036, bottom+.082, ["(a)  $x$–$y$", "(b)  $x$–$z$", "(c)  $y$–$z$"][j],
                 rotation=90, ha="center", va="center")
        for i, left in enumerate(lefts):
            ax = fig.add_axes([left, bottom, .194, .168])
            # Rasterize only the flat cell colors; a vector mesh shows white seams
            # in several PDF viewers. Axes, tick labels and lettering stay vector.
            im = ax.pcolormesh(u, v, z[i].T, cmap="magma_r", vmin=0, vmax=vmax,
                               rasterized=True, antialiased=False)
            ax.set_aspect("equal")
            ax.set_xticks([1, 2, 3, 4, 5] if x == 0 else [-1, 0, 1])
            ax.set_yticks([-1, 0, 1])
            ax.tick_params(labelbottom=j != 0, labelleft=i == 0, pad=1.5, length=2, direction="in")
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(.45)
    cb = fig.colorbar(im, cax=fig.add_axes([.936, .381, .012, .512]),
                      ticks=np.arange(0, vmax+.01, .1))
    cb.set_label("Projected density", labelpad=3)
    for k, (x, tag) in enumerate([(.092, "(d)  Axial"), (.56, "(e)  Transverse")]):
        ax = fig.add_axes([x, .067, .356, .155])
        edges = np.array(p["edges"][k])
        for row, color, ls, lw in [(0, INK, "-", .9), (1, BLUE, "--", 1.3), (3, RED, "-.", 1.3)]:
            mass = np.array(p["counts"][row][0]).sum(axis=1-k)/p["n"]
            ax.plot((edges[:-1]+edges[1:])/2, mass/np.diff(edges), ls, lw=lw,
                    color=color, label="IPM reference" if row == 0 else p["rows"][row])
        ax.set_xlabel(["$x$", "$y$"][k], labelpad=0)
        ax.set_ylabel(r"$p(x)$" if k == 0 else r"$p(y)$", labelpad=1)
        ax.text(.02, .96, tag, va="top", transform=ax.transAxes, fontsize=9)
        ax.set_ylim(bottom=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .235), ncol=3, fontsize=9)
    save(fig, 1)


def sweeps(df):
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 3.82), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=.13, hspace=.30, top=.81, bottom=.14, left=.085, right=.985)
    for i, (ax, (mu, part)) in enumerate(zip(axes.flat, df.groupby("mu"))):
        ax.axvspan(150, 225, color="#F1F3F5")
        ax.axvline(150, color="#738090", lw=.7, ls=":")
        for arm, label, col, line in [("direct", "MF", INK, "o-"),
                                      ("direct_two", "MF twice", "#518673", "x:"),
                                      ("calibrated", "Calibrated MF", RED, "s--"),
                                      ("calibrated_two", "Calibrated MF twice", BLUE, "^-.")]:
            d = part[part.model == arm].groupby(["sigma", "seed"]).w2.mean().unstack()
            if arm in ("direct", "calibrated"):
                avg, sd = d.mean(axis=1), d.std(axis=1)
                ax.fill_between(d.index.to_numpy(), (avg-sd).to_numpy(), (avg+sd).to_numpy(),
                                color=col, alpha=.15, linewidth=0)
            ax.plot(d.index, d.mean(axis=1), line, c=col, ms=3.8, mfc="white",
                    mew=.9, lw=1.12, label=label)
        ax.set_title(f"({chr(97+i)})  $\\mu={mu:g}$", loc="left", pad=3)
        ax.set(xticks=[35, 85, 135, 185, 215], xlim=(25, 225))
        ax.grid(axis="y", lw=.4, alpha=.35)
        if i % 3 == 0:
            ax.set_ylabel(r"$W_{2,16}$")
        if i >= 3:
            ax.set_xlabel(r"Shear $\sigma$", labelpad=1)
    by_seed = df[df.model.isin(["direct", "direct_two", "calibrated", "calibrated_two"])].groupby(
        ["model", "sigma", "mu", "seed"]).w2.mean().unstack()
    axes[0, 0].set_ylim(0, (by_seed.mean(axis=1)+by_seed.std(axis=1)).max()*1.05)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4,
               fontsize=9, columnspacing=1.4)
    save(fig, 2)


def maps(df):
    p = df.pivot_table(index=["mu", "sigma"], columns="model", values="w2")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.02), sharey=True)
    fig.subplots_adjust(wspace=.11, bottom=.281, left=.085, right=.995, top=.904)
    for ax, arm, title in zip(axes, ["center_only", "radius_only", "calibrated"],
                              ["(a) Centroid", "(b) Radius", "(c) Both"]):
        gain = (100*(1-p[arm]/p.direct)).unstack()
        assert gain.abs().max().max() <= 50
        im = ax.imshow(gain, origin="lower", vmin=-50, vmax=50, cmap="RdBu", interpolation="none")
        ax.set_xticks(range(6), gain.columns.astype(int))
        ax.set_yticks(range(6), [f"{x:g}" for x in gain.index])
        ax.tick_params(length=0, pad=3)
        ax.axvline(2.5, lw=.75, color=INK)
        ax.axhline(2.5, lw=.75, color=INK)
        ax.set_title(title, loc="left", pad=4)
        for (i, j), value in np.ndenumerate(gain.to_numpy()):
            label = f"{value:.0f}" if abs(value) >= 1 else f"{value:.1f}"
            ax.text(j, i, label.replace("-", "−") if abs(value) >= .05 else "0", fontsize=8.6,
                    ha="center", va="center", color="white" if abs(value) > 29 else INK)
    axes[0].set_ylabel(r"Diffusivity $\mu$")
    fig.colorbar(im, cax=fig.add_axes([.24, .081, .58, .042]), orientation="horizontal",
                 ticks=[-50, -25, 0, 25, 50])
    fig.text(.53, .164, r"Shear $\sigma$", ha="center")
    fig.text(.22, .087, r"Gain (%)", ha="right")
    save(fig, 3)


def refinement(d):
    """Check the logged 16-step aggregates without inventing seed-level scores."""
    run = load("round4_v1/quarter_particle_pooled.json")
    assert run["scope"] == "paired.quarter_particle.pooled"
    assert (run["reference_steps"], run["dt"], run["completed_cases"]) == (16, .00125, 36)
    assert run["protocol"] == "69adadb221a9135d0444db9da397864476f62ae3feeaea24362fcd6eec686a5f"
    zones = REGIONS[1::2]
    levels = {}
    for dt in ("coarse", "fine", "quarter"):
        group = {}
        for reg in zones:
            if dt == "quarter":
                obs = run["pooled"][reg]
                raw, cal = obs["baseline"], obs["candidate"]
            else:
                part = d[(d.metric == "particle") & (d.dt == dt) & (d.region == reg)]
                assert len(part) == 162 and part.key.nunique() == 9
                raw, cal = part.direct.mean(), part.calibrated.mean()
            group[reg] = dict(baseline=raw, candidate=cal)
        group["combined"] = {k:np.mean([group[z][k] for z in zones]) for k in ("baseline", "candidate")}
        for pair in group.values():
            raw, cal = pair["baseline"], pair["candidate"]
            assert raw > 0 and cal >= 0
            pair.update(gain=1-cal/raw, delta=raw-cal)
        group["D"] = group["sigma_extrap"]["gain"]-group["corner"]["gain"]
        group["absolute"] = group["sigma_extrap"]["delta"]-group["corner"]["delta"]
        levels[dt] = group
    for k, value in levels["quarter"].items():
        logged = run["pooled"][k]
        if isinstance(value, dict):
            logged, value = [logged[f] for f in value], list(value.values())
        np.testing.assert_allclose(value, logged, rtol=0, atol=1e-12)
    # At a fixed prediction, |mean W(P,F) - mean W(P,Q)| <= mean W(F,Q).
    bounds = {reg:max(abs(levels["quarter"][reg][k]-levels["fine"][reg][k])
                      for k in ("baseline", "candidate")) for reg in zones}
    return dict(particle=levels, mean_reference_w2_lower_bound_8_to_16=bounds)


def sensitivity(d, pooled16):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.15, 2.96))
    fig.subplots_adjust(wspace=.13, left=.17, top=.755, bottom=.176, right=.90)
    rows = [("coarse", "hist16", 4), ("fine", "hist16", 8),
            ("coarse", "particle", 4), ("fine", "particle", 8), ("quarter", "particle", 16)]
    stats = []
    for ax, reg, name in zip(axes, REGIONS[1::2], ["(a) Shear only", "(b) Joint"]):
        ax.axhspan(-.5, 2.5, color="#F1F5F8")
        ax.axvline(0, color=INK, lw=.8)
        ax.text(.99, 1.04, "Pooled", ha="right", transform=ax.transAxes, fontsize=9)
        if reg == "corner":
            ax.text(1.07, 1.04, "$D$ (pp)", transform=ax.transAxes, fontsize=9)
        for i, (dt, metric, _) in enumerate(rows):
            y = 4-i
            if dt == "quarter":
                pooled = 100*pooled16[reg]["gain"]
                gains = None
            else:
                z = d[(d.region == reg) & (d.dt == dt) & (d.metric == metric)]
                s = z.groupby("seed")[["direct", "calibrated"]].mean()
                gains = (100*(1-s.calibrated/s.direct)).to_dict()
                pooled = 100*(1-s.calibrated.mean()/s.direct.mean())
            stats.append(dict(region=reg, dt=dt, metric=metric, gain_pct=pooled, seed_pct=gains))
            ax.hlines(y, -12, 43, color="#D9DEE4", lw=.65)
            for k, (seed, val) in enumerate((gains or {}).items()):
                ax.plot(val, y+(-.33, .11, .33)[k], ["o", "s", "^"][k], color=BLUE, mfc="white",
                        ms=4.5, label=f"Seed {seed}" if i == 0 else None)
            ax.plot(pooled, y-.11 if gains else y, "D", ms=4.5, c=RED,
                    label="Pooled" if i == 0 else None)
            ax.text(.99, y, f"{pooled:.2f}%", transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=9, color=RED)
            if reg == "corner":
                ax.text(1.21, y, f"{stats[i]['gain_pct']-pooled:.2f}", ha="right",
                        transform=ax.get_yaxis_transform(), va="center", fontsize=9)
        ax.set_title(name, loc="left")
        ax.set(xlim=(-13, 64), xticks=range(-10, 41, 10), ylim=(-.5, 4.5), xlabel="Error reduction (%)")
        ax.set_yticks(range(4, -1, -1), [f"{steps} steps, "+(r"$W_{2,16}$" if m == "hist16"
                                         else r"particle $W_2$") for _, m, steps in rows])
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
    np.testing.assert_allclose(p.true_moments**2-p.optimal**2,
                               p.ref_radius**2*p.unit_shape**4/4, atol=1e-12, rtol=0)
    errors = np.sqrt(p.pivot(index=["region", "key", "rep", "seed", "draw"],
                             columns="dt", values="center_sq"))
    assert errors.shape == (324, 2) and np.isfinite(errors).all().all()
    bound = (errors.fine-errors.coarse).pow(2).groupby("region").mean().pow(.5)
    increased = (errors.fine > errors.coarse).groupby("region").sum()
    joint = p[(p.region == "corner") & (p.dt == "fine")]
    share = joint.groupby("mu").center_sq.sum()/joint.center_sq.sum()
    idx = [(reg, dt) for reg in REGIONS[1::2] for dt in ["coarse", "fine"]]
    a = p.groupby(["region", "dt"]).mean(numeric_only=True).loc[idx].copy()
    a["centroid_fraction"] = a.center_sq/a.gap
    a["total_fraction"] = a.center_sq/p.assign(sq=p.calibrated**2).groupby(["region", "dt"]).sq.mean()
    fig, (l, r) = plt.subplots(1, 2, figsize=(7.2, 3.13), sharey=True)
    fig.subplots_adjust(wspace=.18, top=.71, left=.14, right=.99, bottom=.16)
    y = np.array([3.3, 2.3, 1, 0])
    l.hlines(y, a.optimal, a.direct, lw=1, color="#95A4AD")
    for k, lab, code, color, dy in [("direct", "MF", "o", INK, .20),
                                    ("calibrated", "Calibrated", "s", RED, 0),
                                    ("true_moments", "True moments", "x", "#27816A", .11),
                                    ("optimal", "Optimum", "^", BLUE, -.16)]:
        l.plot(a[k], y+dy, code, color=color, label=lab, ms=5)
    l.set_yticks(y, ["Shear, 4 steps", "Shear, 8 steps", "Joint, 4 steps", "Joint, 8 steps"])
    l.set(xlim=(.12, .31), xticks=[.15,.20,.25,.30], ylim=(-.55, 3.85), xlabel=r"Mean particle $W_2$")
    l.set_title("(a) Fixed-shape comparison", loc="left")
    for i, x, align in [(1, .306, "right"), (3, .123, "left")]:
        row = a.iloc[i]
        fraction = (row.direct-row.calibrated)/(row.direct-row.optimal)
        l.text(x, y[i], f"{fraction:.1%} recovered", fontsize=8.8, ha=align, va="center")
    r.barh(y, a.center_sq, height=.5, color=BLUE, label="Centroid")
    r.barh(y, a.scale, left=a.center_sq, height=.5, color=GOLD, hatch="///",
           edgecolor="#755927", linewidth=.35, label="Radius")
    for j, v, gap in zip(y, a.centroid_fraction, a.gap):
        r.text(gap+.001, j, f"{gap:.4f}\n({v:.1%})", va="center", fontsize=8.8)
    r.set(xlim=(0, .058), xticks=[0, .01, .02, .03, .04, .05], xlabel=r"Mean excess squared $W_2$")
    r.set_title("(b) Gap to the optimum", loc="left")
    for ax in [l, r]:
        ax.axhline(1.65, lw=.6, color="#BCC6CB")
        ax.grid(axis="x", alpha=.26)
        ax.set_axisbelow(True)
    handles = [ax.get_legend_handles_labels() for ax in (l, r)]
    fig.legend(handles[0][0]+handles[1][0], handles[0][1]+handles[1][1],
               loc="upper center", ncol=3, columnspacing=1.15, handletextpad=.5)
    save(fig, 5)
    cols = ["direct", "calibrated", "true_moments", "optimal", "gap", "center_sq", "scale",
            "centroid_fraction", "total_fraction"]
    return dict(max_abs_residual=residual, means=a[cols].reset_index().to_dict("records"),
                rms_centroid_shift_lower_bound=bound.to_dict(), increases=increased.to_dict(),
                fine_joint_centroid_share_by_mu=share.to_dict())


def exploratory():
    far = load("overnight_v1/s4_boundary.json")["calibrated_vs_direct"]
    transfer = load("overnight_v1/s4_transfer.json")
    fig, (l, r) = plt.subplots(1, 2, figsize=(7.1, 2.68))
    fig.subplots_adjust(wspace=.5, left=.15, right=.98, top=.71, bottom=.21)
    for ax, group, keys, labels, name, xmax in [
            (l, far, ["far_mu_low", "far_mu_high", "far_sigma"],
             ["Low diff. (3)", "High diff. (9)", "High shear (4)"], "(a) Far extrapolation", .76),
            (r, transfer["scaled_r0_vs_direct"], ["r0_0.7", "r0_1.3"],
             ["$R_0=0.7$ (4)", "$R_0=1.3$ (4)"], "(b) Initial radius", 1.16)]:
        y = np.arange(len(keys))[::-1]
        raw, fixed = [[group[k][a] for k in keys] for a in ("baseline", "candidate")]
        ax.hlines(y, fixed, raw, lw=1, color="#8696A5")
        ax.plot(raw, y, "o", c=INK, ms=5, label="MF")
        ax.plot(fixed, y, "s", c=RED, ms=5, label="Calibrated MF")
        for yi, key in zip(y, keys):
            delta = np.array(group[key]["paired_deltas"])
            np.testing.assert_allclose(delta.mean(), group[key]["baseline"]-group[key]["candidate"])
            ax.text(.03, yi-.32, f"$\\Delta$: {delta.min():.3f} to {delta.max():.3f}",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=8.5)
        ax.set_yticks(y, labels)
        ax.set(xlim=(0, xmax), ylim=(-.54, len(y)-.46), xlabel=r"Mean $W_{2,16}$")
        ax.grid(axis="x", alpha=.32)
        ax.set_title(name, loc="left")
    r.plot([transfer["fixed_r0_vs_direct"][k]["candidate"] for k in ("r0_0.7", "r0_1.3")],
           [1.13, .13], "^", color=BLUE, mfc="white", ms=5.5, label="Calibration at $R_0=1$")
    fig.legend(*r.get_legend_handles_labels(), ncol=3, loc="upper center")
    save(fig, 6)


def seed_scores(df):
    cells = df.groupby(["seed", "key", "model"]).w2.mean().unstack()
    assert not cells.isna().any().any()
    return cells.groupby("seed").mean()


def conditioning_controls(raw):
    """Audit logged paired summaries; no reconstruction of missing case scores."""
    run = load("round5_v1/logged_scores.json")
    assert run["complete"] and run["trained"] == 9 and run["seeds"] == [88, 89, 90]
    assert run["protocol"] == "695defbf62a977b628e197e5e90df9ea65d9c9ee2ed2ddedb4366713f0817625"
    audit = run["round4_audit"]
    old = load("round4_v1/quarter_particle_pooled.json")
    assert audit["protocol"] == old["protocol"]
    pooled = old["pooled"]
    checks = audit["pooled_then_reps"]
    assert len(checks) == 3
    np.testing.assert_allclose([checks[0]["shear"], checks[0]["joint"], checks[0]["D"]],
                               [pooled["sigma_extrap"]["gain"], pooled["corner"]["gain"], pooled["D"]],
                               rtol=0, atol=1e-12)
    for item in checks:
        assert abs(item["shear"] - item["joint"] - item["D"]) < 1e-12
    assert audit["positive"] == all(x["shear"] > 0 and x["D"] > 0 for x in checks)

    # Coordinate moments, unlike histogram scores, do not depend on the other
    # methods included in the grid. Check shared predictions against T2.
    labels = {"log10": "MF", "sigma_mask": r"Masked $\mu$", "full": "Full fit",
              "no_cross": "Neither", "linear_cross": r"$S\eta$ only",
              "quadratic_cross": r"$S^2\eta$ only", "factor_cross": "Products",
              "factor_separate": "Squares"}
    rows, results = [], {}
    for stage, zone, count in [("information", "all", 1), ("moments", "external", 4),
                               ("encoding", "external", 3)]:
        block = run[stage]
        assert block["zone"] == zone and len(block["contrasts"]) == count
        models = block["models"]
        subset = raw[raw.seed.isin(run["seeds"])]
        if zone == "external":
            subset = subset[subset.region != "interpolation"]
        for arm, previous in [("log10", "direct"), ("full", "calibrated")]:
            if arm in models:
                old_rows = subset[subset.model == previous]
                assert len(old_rows) == 3*2*(36 if zone == "all" else 27)
                rms = np.sqrt(old_rows[["center_sq", "radius_sq"]].mean())
                np.testing.assert_allclose(rms, [models[arm]["center"], models[arm]["radius"]],
                                           rtol=0, atol=1e-12)
        if rows:
            rows.append(r"\midrule")
        for name, data in block["contrasts"].items():
            candidate, baseline = name.split("_vs_")
            a, b = models[candidate]["mean"], models[baseline]["mean"]
            seeds, reps = np.array(data["seed_deltas"]), np.array(data["rep_deltas"])
            assert seeds.shape == (3,) and reps.shape == (2,) and b > 0 and a > 0
            gain, delta, spread = 1-a/b, b-a, 2*seeds.std(ddof=1)/np.sqrt(3)
            np.testing.assert_allclose([gain, delta, delta, spread],
                                       [data["gain"], seeds.mean(), reps.mean(), data["paired_2se"]],
                                       rtol=0, atol=1e-12)
            passed = bool(delta > spread and min(seeds) > 0 and min(reps) > 0)
            assert passed == data["consistent"]
            results[name] = dict(delta=delta, gain=gain, paired_2se=spread, consistent=passed)
            rows.append(f"{labels[baseline]} & {labels[candidate]} & {b:.5f} & {a:.5f} & "
                        f"${100*gain:+.2f}$ & ${delta:+.5f}$ & {spread:.5f} & "
                        f"{sum(seeds>0)}/3 & {sum(reps>0)}/2"+r" \\")
    decision = dict(information=results["log10_vs_sigma_mask"]["consistent"],
                    moments=results["full_vs_no_cross"]["consistent"],
                    encoding=all(results["factor_cross_vs_"+k]["consistent"]
                                 for k in ("factor_separate", "log10")))
    assert decision == run["decision"]
    (OUT/"conditioning.tex").write_text("\n".join(rows)+"\n", encoding="ascii")
    return dict(scope="logged contrasts; shared coordinate RMSE checked against T2",
                contrasts=results, decision=decision)


def tables(d):
    plan = load("round2_v1/plan.json")
    train = plan["training"]
    spec = load("round2_v1/calibration.json")["physics"]
    assert len(set(train)) == 45 and set(train) == set(spec["cells"])
    coeff = np.array(spec["coefficients"])
    assert coeff.shape == (6, 4)
    rows = [f"${feature}$ & "+" & ".join(f"${v:.6f}$" for v in row)+r" \\"
            for feature, row in zip(["1", "S", "S^2", r"\eta", r"S\eta", r"S^2\eta"], coeff)]
    (OUT/"coefficients.tex").write_text("\n".join(rows)+"\n", encoding="ascii")
    codes = ["".join(sorted(k[-1] for k in train if k.startswith(f"s{i:02}_"))) for i in range(15)]
    assert all(codes) and sum(map(len, codes)) == 45
    (OUT/"training.tex").write_text(r"\texttt{"+", ".join(codes)+"}\n", encoding="ascii")
    ablation = load("round3_v1/t2_summary.json")
    raw = load("round3_v1/t2/detail.csv")
    assert len(raw) == 2520 and not raw.duplicated(["key", "rep", "seed", "model"]).any()
    ext = seed_scores(raw[raw.region != "interpolation"])
    rows = []
    for k in ["log_abs", "log_res", "phys_abs", "calibrated", "log_abs_fixed", "log_res_fixed"]:
        col = "Log" if k.startswith("log") else "Physical"
        center = "Physical" if k.endswith("fixed") else col
        response = r"$\log r$" if "abs" in k else r"$\log(r/b)$"
        if k == "log_abs_fixed":
            rows.append(r"\midrule")
        vals = [ablation[reg]["models"][k]["w2"] for reg in REGIONS[1:]+["external"]]
        np.testing.assert_allclose(ext[k].mean(), vals[-1], atol=1e-12, rtol=0)
        rows.append(f"{center} & {col} & {response} & "+" & ".join(f"{v:.5f}" for v in vals)
                    +f" & {ext[k].std():.5f} & {(ext[k]<ext.direct).sum()}/5"+r" \\")
    (OUT/"basis.tex").write_text("\n".join(rows)+"\n", encoding="ascii")
    rows = []
    for name, region in zip(NAMES+["All exterior"], REGIONS+[None]):
        s = d[d.region == region] if region else d[d.region != REGIONS[0]]
        scores = seed_scores(s[s.model.isin(["direct", "center_only", "radius_only", "calibrated"])])
        a = scores.mean()
        vals = [a[k] for k in ["direct", "center_only", "radius_only", "calibrated"]]
        gain = 100*(1-a.calibrated/a.direct)
        diff = scores.direct-scores.calibrated
        rows.append(name+" & "+" & ".join(f"{v:.5f}" for v in vals)
                    +f" & {gain:.2f} & {2*diff.sem():.5f} & {(diff>0).sum()}/5"+r" \\")
    (OUT/"regional.tex").write_text("\n".join(rows)+"\n", encoding="ascii")
    timings = load("round2_v1/r3_latency.json")["seeds"]
    e = seed_scores(d[(d.seed <= 90) & (d.region != REGIONS[0])])
    rows = []
    for name, k in zip(["MF", "Calibrated MF", "MF twice", "Calibrated MF twice",
                        "MF + DP", "MF + DP, calibrated", "MF + unit DP, rescaled"],
                       ["direct", "calibrated", "direct_two", "calibrated_two",
                        "direct_dp", "dp_then_calibrated", "unit_dp_renorm"]):
        ms, mem = [np.mean([s[k][f] for s in timings.values()]) for f in ("median_ms", "extra_mib")]
        rows.append(f"{name} & {1 if k in ('direct','calibrated') else 2} & "
                    f"{e[k].mean():.5f} & {e[k].std():.5f} & {ms:.2f} & {mem:.1f}"+r" \\")
    (OUT/"budget.tex").write_text("\n".join(rows)+"\n", encoding="ascii")
    refs = load("overnight_v1/s4_physical_references.json")
    rows = [name+" & "+" & ".join(f"{refs[k+'_region_mean'][reg]:.5f}" for reg in REGIONS)+r" \\"
            for name, k in [("Independent draws", "floor"), ("Coupled steps", "halfstep")]]
    (OUT/"referencescale.tex").write_text("\n".join(rows)+"\n", encoding="ascii")
    pair = d[d.model.isin(["direct", "calibrated"])]
    subset = pair[(pair.seed <= 90) & pair.region.isin(REGIONS[1::2])]
    same_edges = subset.groupby(["region", "model"]).w2.mean().unstack()
    per_seed = pair.groupby(["sigma", "mu", "seed", "model"]).w2.mean().unstack()
    sd = per_seed.groupby(["sigma", "mu"]).std()
    ratio = (sd.direct/sd.calibrated).loc[215]
    means = pair[pair.region != "interpolation"].groupby(["key", "model"]).w2.mean().unstack()
    return dict(conditioning=conditioning_controls(raw),
                sd_reductions=int((sd.direct>sd.calibrated).sum()), sd_ratio_215=ratio.to_dict(),
                three_seed_primary_edges_pct=(100*(1-same_edges.calibrated/same_edges.direct)).to_dict(),
                exterior_p90=means.quantile(.9, interpolation="linear").to_dict(),
                eta_one_log_radius=(coeff[:3, 3]+coeff[3:, 3]).tolist())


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
    diagnostics = tables(d)
    exploratory()
    paired = refinement(s)
    audit = dict(contrast=contrast, sensitivity=sensitivity(s, paired["particle"]["quarter"]),
                 refinement=paired, oracle=oracle(s), diagnostics=diagnostics, sha256_lf=sources)
    (DATA/"jcp/audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n",
                                      encoding="utf8")
    print("Verified", len(d), "primary scores;", len(s), "sensitivity rows.", audit["oracle"])


if __name__ == "__main__":
    main()
