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
    cp = load("round6_v1/canonical_projections_compact.json")
    r31, r35 = cp["r2_31"], cp["r2_35"]
    assert (r31["sigma"], r31["mu"]) == (215.0, 1.15)
    assert (r35["sigma"], r35["mu"]) == (215.0, 14.2)

    fig = plt.figure(figsize=(7.2, 5.25))
    cols = [0, 1, 3, 4]
    headers = ["16-step IPM", "MF", r"Calibrated ($B_4$)", r"Calibrated ($B_{16}$)"]
    lefts = [.082, .290, .498, .706]
    width = .196
    for left, title in zip(lefts, headers):
        fig.text(left + width / 2, .968, title, ha="center", fontsize=9.8, weight="bold")

    case_specs = [
        (r31, .742, .174, (-0.15, 5.35), (-1.45, 1.45), [0, 1, 2, 3, 4, 5], [-1, 0, 1],
         r"(a)  Shear only $(\sigma,\mu)=(215,\,1.15)$"),
        (r35, .474, .198, (-1.55, 6.05), (-2.45, 2.45), [-1, 1, 3, 5], [-2, 0, 2],
         r"(b)  Joint corner $(\sigma,\mu)=(215,\,14.2)$"),
    ]
    for rec, bottom, height, xlim, ylim, xticks, yticks, row_label in case_specs:
        u, v = np.array(rec["edges"][0]), np.array(rec["edges"][1])
        np.testing.assert_allclose(np.diff(u), .05, atol=1e-5)
        np.testing.assert_allclose(np.diff(v), .05, atol=1e-5)
        area = rec["n"] * np.outer(np.diff(u), np.diff(v))
        mats = [np.array(rec["counts"][idx][0]) / area for idx in cols]
        for idx in cols:
            assert int(np.sum(rec["counts"][idx][0])) == rec["n"]
        peak = max(float(m.max()) for m in mats)
        vmax = .50 if peak > .42 else .40
        fig.text(.082, bottom + height + .018, row_label, ha="left", va="bottom",
                 fontsize=9.3, weight="bold")
        for col_i, (left, idx, z) in enumerate(zip(lefts, cols, mats)):
            ax = fig.add_axes([left, bottom, width, height])
            im = ax.pcolormesh(u, v, z.T, cmap="magma_r", vmin=0, vmax=vmax,
                               rasterized=True, antialiased=False)
            ax.set_aspect("equal")
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xticks(xticks)
            ax.set_yticks(yticks)
            ax.tick_params(labelleft=(col_i == 0), pad=1.8, length=2.2, direction="in", labelsize=8.4)
            if col_i == 0:
                ax.set_ylabel("$y$", labelpad=1)
            ax.set_xlabel("$x$", labelpad=0, fontsize=8.6)
            w2_val = rec["scores"][idx]["w2_vs_16step"]
            badge = "ref." if idx == 0 else rf"$W_{{2,16}}={w2_val:.4f}$"
            ax.text(.97, .93, badge, transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.0, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=.78))
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(.45)
        cax = fig.add_axes([.916, bottom + .012, .012, height - .024])
        cb_ticks = [0, .25, .50] if vmax == .50 else [0, .20, .40]
        cb = fig.colorbar(im, cax=cax, ticks=cb_ticks, format="%.2f")
        cb.ax.tick_params(labelsize=8.0, length=2, pad=1.5)
        cb.set_label(r"$p(x,y)$", labelpad=2, fontsize=8.6)

    marg_specs = [
        (r31, .082, (-0.15, 5.35), r"(c)  Axial marginal, $(215,\,1.15)$"),
        (r35, .544, (-1.55, 6.05), r"(d)  Axial marginal, $(215,\,14.2)$"),
    ]
    curves = [
        ("16-step IPM", 0, INK, "-", 1.25),
        ("4-step IPM", "coarse", "#7A8694", ":", 1.25),
        ("MF", 1, "#27816A", "--", 1.2),
        (r"Calibrated ($B_4$)", 3, RED, "-.", 1.25),
        (r"Calibrated ($B_{16}$)", 4, BLUE, "-", 1.2),
    ]
    for k, (rec, left, xlim, title) in enumerate(marg_specs):
        ax = fig.add_axes([left, .074, .392, .225])
        edges = np.array(rec["edges"][0])
        centers = .5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)
        for label, src, color, ls, lw in curves:
            if src == "coarse":
                mass = np.array(rec["coarse_reference"]["axial_counts"]) / rec["n"]
            else:
                mass = np.array(rec["counts"][src][0]).sum(axis=1) / rec["n"]
            ax.plot(centers, mass / widths, ls, lw=lw, color=color, label=label)
        ax.set_xlim(*xlim)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("$x$", labelpad=1)
        if k == 0:
            ax.set_ylabel(r"$p(x)$", labelpad=2)
        ax.set_title(title, loc="left", fontsize=9.2, pad=3)
        ax.grid(axis="y", lw=.35, alpha=.3)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .342), ncol=5, fontsize=8.5, columnspacing=1.1, handlelength=1.9)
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


def check_archive_hashes(folder, finished_name):
    done = load(f"{folder}/{finished_name}")
    assert done["complete"]
    for rel, expected in done["files"].items():
        path = DATA / folder / rel
        if path.is_file():
            raw = path.read_bytes()
            assert sha256(raw).hexdigest() == expected, (folder, rel)
        elif rel.endswith(".json"):
            compact_rel = f"{folder}/{rel[:-5]}_compact.json"
            parsed = load(compact_rel)
            reconstructed = json.dumps(parsed, indent=2).encode("utf8")
            assert sha256(reconstructed).hexdigest() == expected, (folder, rel)
        else:
            raise FileNotFoundError(path)
    return done


def refinement(r4_df, r3_df):
    """Verify full 4/8/16-step case records, signed reference shifts and force-sign control."""
    done = check_archive_hashes("round4_v1", "round4_finished.json")
    assert done["protocol"] == "69adadb221a9135d0444db9da397864476f62ae3feeaea24362fcd6eec686a5f"
    summary = load("round4_v1/summary.json")
    refs = load("round4_v1/references.csv")
    signs = load("round4_v1/sign.csv")
    pairs = load("round4_v1/pair_check.json")
    logged = load("round4_v1/quarter_particle_pooled.json")
    assert len(r4_df) == 1296 and len(refs) == 36 and len(signs) == 4 and len(pairs) == 10

    # Confirm 4- and 8-step particle draws in round4 match round3 bit-for-bit.
    key_cols = ["key", "rep", "seed", "dt", "draw"]
    p3 = r3_df[r3_df.metric == "particle"].set_index(key_cols).sort_index()
    p4 = r4_df[(r4_df.metric == "particle") & r4_df.dt.isin(["coarse", "fine"])].set_index(key_cols).sort_index()
    assert p3.index.equals(p4.index)
    for col in ["direct", "calibrated", "true_moments", "optimal", "center_sq", "radius_sq", "shape_sq"]:
        np.testing.assert_allclose(p4[col].to_numpy(), p3[col].to_numpy(), rtol=0, atol=1e-12)

    zones = REGIONS[1::2]
    out = {}
    for metric in ("particle", "hist16"):
        levels = {}
        for dt in ("coarse", "fine", "quarter"):
            group = {}
            sub = r4_df[(r4_df.metric == metric) & (r4_df.dt == dt)]
            expected_n = (162 if metric == "particle" else 54)
            for reg in zones:
                part = sub[sub.region == reg]
                assert len(part) == expected_n and part.key.nunique() == 9
                group[reg] = dict(baseline=float(part.direct.mean()),
                                  candidate=float(part.calibrated.mean()))
            group["combined"] = {k: float(np.mean([group[z][k] for z in zones]))
                                 for k in ("baseline", "candidate")}
            for pair in group.values():
                raw, cal = pair["baseline"], pair["candidate"]
                assert raw > 0 and cal >= 0
                pair.update(gain=float(1-cal/raw), delta=float(raw-cal))
            group["D"] = float(group["sigma_extrap"]["gain"] - group["corner"]["gain"])
            group["absolute"] = float(group["sigma_extrap"]["delta"] - group["corner"]["delta"])
            ref_pooled = summary["paired"][f"{dt}_{metric}"]["pooled"]
            for k, val in group.items():
                target = ref_pooled[k]
                if isinstance(val, dict):
                    np.testing.assert_allclose(list(val.values()), [target[f] for f in val],
                                               rtol=0, atol=1e-12)
                else:
                    np.testing.assert_allclose(val, target, rtol=0, atol=1e-12)
            levels[dt] = group
        out[metric] = levels

    for k, val in out["particle"]["quarter"].items():
        target = logged["pooled"][k]
        if isinstance(val, dict):
            np.testing.assert_allclose(list(val.values()), [target[f] for f in val], rtol=0, atol=1e-12)
        else:
            np.testing.assert_allclose(val, target, rtol=0, atol=1e-12)

    # Every refined trajectory shifts the terminal axial centroid upstream (dx < 0).
    assert (refs.cf_dx < 0).all() and (refs.fq_dx < 0).all()
    ref_shifts = {}
    for reg in zones:
        part = refs[refs.region == reg]
        hpart = r4_df[(r4_df.region == reg) & (r4_df.metric == "hist16")]
        entry = {col: float(part[col].mean())
                 for col in ("cf_dx", "fq_dx", "cf_coupled_rms", "fq_coupled_rms",
                             "cf_hist16", "fq_hist16", "coarse_mean_f", "fine_mean_f", "quarter_mean_f")}
        for dt in ("coarse", "fine", "quarter"):
            dsub = hpart[hpart.dt == dt]
            entry[f"{dt}_direct_dx"] = float(dsub.direct_dx.mean())
            entry[f"{dt}_calibrated_dx"] = float(dsub.calibrated_dx.mean())
        for k, v in entry.items():
            np.testing.assert_allclose(v, summary["reference"][reg][k], rtol=0, atol=1e-12)
        ref_shifts[reg] = entry

    sign_summary = {}
    for (sigma, mu), part in signs.groupby(["sigma", "mu"]):
        assert len(part) == 2
        sign_summary[f"{int(sigma)}_{mu:g}"] = {
            "region": str(part.region.iloc[0]),
            "benchmark_r": float(part.benchmark_r.mean()),
            "attractive_r": float(part.reversed_r.mean()),
            "attractive_minus_benchmark_x": float(part.reversed_minus_benchmark_x.mean()),
            "hist16": float(part.hist16.mean()),
        }
    out["reference_shifts"] = ref_shifts
    out["upstream_dx_cases"] = {"cf": int((refs.cf_dx < 0).sum()), "fq": int((refs.fq_dx < 0).sum())}
    out["attractive_sign_control"] = sign_summary
    return out


def sensitivity(r4_df):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.15, 3.38))
    fig.subplots_adjust(wspace=.13, left=.175, top=.775, bottom=.16, right=.90)
    rows = [("coarse", "hist16", 4), ("fine", "hist16", 8), ("quarter", "hist16", 16),
            ("coarse", "particle", 4), ("fine", "particle", 8), ("quarter", "particle", 16)]
    stats = []
    n_rows = len(rows)
    for ax, reg, name in zip(axes, REGIONS[1::2], ["(a) Shear only", "(b) Joint"]):
        ax.axhspan(-.5, 2.5, color="#F1F5F8")
        ax.axvline(0, color=INK, lw=.8)
        ax.text(.99, 1.035, "Pooled", ha="right", transform=ax.transAxes, fontsize=9)
        if reg == "corner":
            ax.text(1.07, 1.035, "$D$ (pp)", transform=ax.transAxes, fontsize=9)
        for i, (dt, metric, _) in enumerate(rows):
            y = n_rows - 1 - i
            z = r4_df[(r4_df.region == reg) & (r4_df.dt == dt) & (r4_df.metric == metric)]
            s = z.groupby("seed")[["direct", "calibrated"]].mean()
            assert list(s.index) == [88, 89, 90]
            gains = {str(k): float(v) for k, v in (100*(1-s.calibrated/s.direct)).items()}
            pooled = float(100*(1-s.calibrated.mean()/s.direct.mean()))
            stats.append(dict(region=reg, dt=dt, metric=metric, gain_pct=pooled, seed_pct=gains))
            ax.hlines(y, -14, 43, color="#D9DEE4", lw=.65)
            for k, (seed, val) in enumerate(gains.items()):
                ax.plot(val, y+(-.31, .11, .31)[k], ["o", "s", "^"][k], color=BLUE, mfc="white",
                        ms=4.4, label=f"Seed {seed}" if i == 0 else None)
            ax.plot(pooled, y-.11, "D", ms=4.5, c=RED, label="Pooled" if i == 0 else None)
            ax.text(.99, y, f"{pooled:.2f}%", transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=8.8, color=RED)
            if reg == "corner":
                ax.text(1.21, y, f"{stats[i]['gain_pct']-pooled:.2f}", ha="right",
                        transform=ax.get_yaxis_transform(), va="center", fontsize=8.8)
        ax.set_title(name, loc="left")
        ax.set(xlim=(-15, 65), xticks=range(-10, 41, 10), ylim=(-.55, n_rows-.45),
               xlabel="Error reduction (%)")
        ax.set_yticks(range(n_rows-1, -1, -1),
                      [f"{steps} steps, "+(r"$W_{2,16}$" if m == "hist16" else r"particle $W_2$")
                       for _, m, steps in rows])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4)
    save(fig, 4)
    return stats


def oracle(r4_df):
    p = r4_df[r4_df.metric == "particle"].copy()
    assert len(p) == 972
    p["gap"] = p.calibrated**2 - p.optimal**2
    p["scale"] = (p.predicted_radius - p.optimal_radius)**2
    residual = float((p.gap - p.center_sq - p.scale).abs().max())
    assert residual < 1e-8
    np.testing.assert_allclose(p.true_moments**2 - p.optimal**2,
                               p.ref_radius**2 * p.unit_shape**4 / 4, atol=1e-12, rtol=0)
    errors = np.sqrt(p.pivot(index=["region", "key", "rep", "seed", "draw"],
                             columns="dt", values="center_sq"))
    assert errors.shape == (324, 3) and np.isfinite(errors).all().all()
    inc_cf = (errors.fine > errors.coarse).groupby("region").sum()
    inc_fq = (errors.quarter > errors.fine).groupby("region").sum()
    joint16 = p[(p.region == "corner") & (p.dt == "quarter")]
    share16 = joint16.groupby("mu").center_sq.sum() / joint16.center_sq.sum()
    joint8 = p[(p.region == "corner") & (p.dt == "fine")]
    share8 = joint8.groupby("mu").center_sq.sum() / joint8.center_sq.sum()
    idx = [(reg, dt) for reg in REGIONS[1::2] for dt in ["coarse", "fine", "quarter"]]
    a = p.groupby(["region", "dt"]).mean(numeric_only=True).loc[idx].copy()
    a["centroid_fraction"] = a.center_sq / a.gap
    a["total_fraction"] = a.center_sq / p.assign(sq=p.calibrated**2).groupby(["region", "dt"]).sq.mean()
    a["recovered_fraction"] = (a.direct - a.calibrated) / (a.direct - a.optimal)

    fig, (l, r) = plt.subplots(1, 2, figsize=(7.2, 3.62), sharey=True)
    fig.subplots_adjust(wspace=.17, top=.74, left=.145, right=.99, bottom=.145)
    y = np.array([5.3, 4.3, 3.3, 2.0, 1.0, 0.0])
    l.hlines(y, a.optimal, a.direct, lw=1, color="#95A4AD")
    for k, lab, code, color, dy in [("direct", "MF", "o", INK, .20),
                                    ("calibrated", "Calibrated", "s", RED, 0),
                                    ("true_moments", "True moments", "x", "#27816A", .11),
                                    ("optimal", "Optimum", "^", BLUE, -.16)]:
        l.plot(a[k], y+dy, code, color=color, label=lab, ms=4.8)
    l.set_yticks(y, ["Shear, 4 steps", "Shear, 8 steps", "Shear, 16 steps",
                     "Joint, 4 steps", "Joint, 8 steps", "Joint, 16 steps"])
    l.set(xlim=(.12, .32), xticks=[.15, .20, .25, .30], ylim=(-.55, 5.85),
          xlabel=r"Mean particle $W_2$")
    l.set_title("(a) Fixed-shape comparison", loc="left")
    for i, x, align in [(2, .314, "right"), (4, .124, "left"), (5, .124, "left")]:
        val = 100 * a.recovered_fraction.iloc[i]
        txt = f"{val:.1f}% recovered".replace("-", "−")
        l.text(x, y[i], txt, fontsize=8.5, ha=align, va="center")
    r.barh(y, a.center_sq, height=.52, color=BLUE, label="Centroid")
    r.barh(y, a.scale, left=a.center_sq, height=.52, color=GOLD, hatch="///",
           edgecolor="#755927", linewidth=.35, label="Radius")
    for yj, v, gap in zip(y, a.centroid_fraction, a.gap):
        r.text(gap+.0012, yj, f"{gap:.4f} ({v:.1%})", va="center", fontsize=8.4)
    r.set(xlim=(0, .084), xticks=[0, .02, .04, .06, .08], xlabel=r"Mean excess squared $W_2$")
    r.set_title("(b) Gap to the optimum", loc="left")
    for ax in [l, r]:
        ax.axhline(2.65, lw=.6, color="#BCC6CB")
        ax.grid(axis="x", alpha=.26)
        ax.set_axisbelow(True)
    handles = [ax.get_legend_handles_labels() for ax in (l, r)]
    fig.legend(handles[0][0]+handles[1][0], handles[0][1]+handles[1][1],
               loc="upper center", ncol=3, columnspacing=1.15, handletextpad=.5)
    save(fig, 5)
    cols = ["direct", "calibrated", "true_moments", "optimal", "gap", "center_sq", "scale",
            "centroid_fraction", "total_fraction", "recovered_fraction"]
    return dict(max_abs_residual=residual, rows=len(p),
                means=a[cols].reset_index().to_dict("records"),
                increases_4_to_8=inc_cf.to_dict(), increases_8_to_16=inc_fq.to_dict(),
                fine_joint_centroid_share_by_mu=share8.to_dict(),
                quarter_joint_centroid_share_by_mu=share16.to_dict())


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


def ridge_ols_sensitivity(cal_doc, design_df):
    """Exact change in predicted moments on the 36 conditions if ridge penalty -> 0."""
    sigmas = [float(v) for v in range(10, 201, 10)]
    mus = [0.1, 0.158489319246, 0.251188643151, 0.398107170553, 0.63095734448,
           1.0, 1.584893192461, 2.511886431509, 3.981071705535, 10.0]

    def phys_feat(s, m):
        b2 = 0.6 + 0.12 * m
        sh = 0.02 * s
        eta = 0.12 * m / b2
        return np.array([1.0, sh, sh*sh, eta, sh*eta, sh*sh*eta]), float(np.sqrt(b2))

    def log_feat(s, m):
        u, v = np.log10(s), np.log10(m)
        return np.array([1.0, u, v, u*u, u*v, v*v])

    coords = []
    for key in cal_doc["physics"]["cells"]:
        si, mj = int(key[1:3]), int(key[5:7])
        coords.append((sigmas[si], mus[mj]))
    j_mat = np.diag([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    phi = np.array([phys_feat(s, m)[0] for s, m in coords])
    x_log = np.array([log_feat(s, m) for s, m in coords])
    b_phys = np.array(cal_doc["physics"]["coefficients"])
    b_log = np.array(cal_doc["log_ridge"])
    b_phys_ols = np.linalg.solve(phi.T @ phi, (phi.T @ phi + 1e-3 * j_mat) @ b_phys)
    b_log_ols = np.linalg.solve(x_log.T @ x_log, (x_log.T @ x_log + 1e-3 * j_mat) @ b_log)

    pairs = sorted({(float(r.sigma), float(r.mu))
                    for r in design_df[["sigma", "mu"]].drop_duplicates().itertuples()})
    assert len(pairs) == 36
    dc_p, dr_p, dc_l, dr_l = [], [], [], []
    for s, m in pairs:
        f, b0 = phys_feat(s, m)
        y1, y0 = f @ b_phys, f @ b_phys_ols
        dc_p.append(float(np.linalg.norm(y1[:3] - y0[:3])))
        dr_p.append(float(abs(b0 * np.exp(y1[3]) - b0 * np.exp(y0[3]))))
        xl = log_feat(s, m)
        l1, l0 = xl @ b_log, xl @ b_log_ols
        dc_l.append(float(np.linalg.norm(l1[:3] - l0[:3])))
        dr_l.append(float(abs(np.exp(l1[3]) - np.exp(l0[3]))))
    return {
        "physical_ols_max_dc": max(dc_p),
        "physical_ols_max_dr": max(dr_p),
        "log_ols_max_dc": max(dc_l),
        "log_ols_max_dr": max(dr_l),
    }


def conditioning_controls(raw):
    """Recompute all Round 5 paired controls from the 2,160 archived case records."""
    done = check_archive_hashes("round5_v1", "round5_finished.json")
    assert done["protocol"] == "695defbf62a977b628e197e5e90df9ea65d9c9ee2ed2ddedb4366713f0817625"
    run = load("round5_v1/logged_scores.json")
    assert run["protocol"] == done["protocol"]
    r4_audit = load("round5_v1/round4_audit.json")
    assert r4_audit == run["round4_audit"]

    labels = {"log10": "MF", "sigma_mask": r"Masked $\mu$", "full": "Full fit",
              "no_cross": "Neither", "linear_cross": r"$S\eta$ only",
              "quadratic_cross": r"$S^2\eta$ only", "factor_cross": "Products",
              "factor_separate": "Squares"}
    spec = [
        ("information", "all", 432, [("log10", "sigma_mask")]),
        ("moments", "external", 1080, [("full", "no_cross"), ("full", "linear_cross"),
                                       ("full", "quadratic_cross"), ("full", "log10")]),
        ("encoding", "external", 648, [("factor_cross", "factor_separate"),
                                       ("factor_cross", "log10"), ("factor_separate", "log10")]),
    ]
    rows, results, regional_moments = [], {}, {}
    for stage, zone, expected_len, pairs in spec:
        df = load(f"round5_v1/{stage}/detail.csv")
        summary = load(f"round5_v1/{stage}/summary.json")
        assert len(df) == expected_len and not df.duplicated(["key", "rep", "seed", "model"]).any()
        assert set(df.seed.unique()) == {88, 89, 90}

        sub = df if zone == "all" else df[df.region != "interpolation"]
        t2_sub = raw[raw.seed.isin([88, 89, 90])]
        if zone == "external":
            t2_sub = t2_sub[t2_sub.region != "interpolation"]
        for arm, previous in [("log10", "direct"), ("full", "calibrated")]:
            if arm in set(df.model.unique()):
                part = sub[sub.model == arm]
                old_rows = t2_sub[t2_sub.model == previous]
                assert len(part) == len(old_rows)
                rms = np.sqrt(part[["center_sq", "radius_sq"]].mean())
                old_rms = np.sqrt(old_rows[["center_sq", "radius_sq"]].mean())
                np.testing.assert_allclose(rms, old_rms, rtol=0, atol=1e-12)
                np.testing.assert_allclose(rms, [run[stage]["models"][arm]["center"],
                                                 run[stage]["models"][arm]["radius"]],
                                           rtol=0, atol=1e-12)

        if rows:
            rows.append(r"\midrule")
        for candidate, baseline in pairs:
            name = f"{candidate}_vs_{baseline}"
            mat = sub[sub.model.isin([baseline, candidate])].groupby(
                ["seed", "rep", "model"]).w2.mean().unstack()
            b_mat = mat[baseline].unstack()
            a_mat = mat[candidate].unstack()
            assert b_mat.shape == (3, 2) and a_mat.shape == (3, 2)
            b, a = float(b_mat.to_numpy().mean()), float(a_mat.to_numpy().mean())
            diff = (b_mat - a_mat).to_numpy()
            seeds, reps = diff.mean(axis=1), diff.mean(axis=0)
            gain = float(1 - a / b)
            delta = float(b - a)
            spread = float(2 * seeds.std(ddof=1) / np.sqrt(3))
            passed = bool(delta > spread and seeds.min() > 0 and reps.min() > 0)

            ref_stat = summary[name][zone]
            logged_stat = run[stage]["contrasts"][name]
            np.testing.assert_allclose(
                [b, a, gain, spread, *seeds, *reps],
                [ref_stat["baseline"], ref_stat["candidate"], ref_stat["gain"],
                 ref_stat["paired_2se"], *ref_stat["seed_deltas"], *ref_stat["rep_deltas"]],
                rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                [gain, spread, *seeds, *reps],
                [logged_stat["gain"], logged_stat["paired_2se"],
                 *logged_stat["seed_deltas"], *logged_stat["rep_deltas"]],
                rtol=0, atol=1e-12)
            assert passed == ref_stat["consistent"] == logged_stat["consistent"]
            results[name] = dict(baseline=b, candidate=a, delta=delta, gain=gain,
                                 paired_2se=spread, consistent=passed)
            rows.append(f"{labels[baseline]} & {labels[candidate]} & {b:.5f} & {a:.5f} & "
                        f"${100*gain:+.2f}$ & ${delta:+.5f}$ & {spread:.5f} & "
                        f"{int((seeds>0).sum())}/3 & {int((reps>0).sum())}/2"+r" \\")
            if stage == "moments" and name == "full_vs_quadratic_cross":
                regional_moments[name] = {
                    reg: {k: float(summary[name][reg][k]) for k in ("baseline", "candidate", "gain")}
                    for reg in REGIONS
                }

    decision = dict(information=results["log10_vs_sigma_mask"]["consistent"],
                    moments=results["full_vs_no_cross"]["consistent"],
                    encoding=all(results["factor_cross_vs_"+k]["consistent"]
                                 for k in ("factor_separate", "log10")))
    assert decision == done["supported"] == run["decision"]
    (OUT/"conditioning.tex").write_text("\n".join(rows)+"\n", encoding="ascii")
    return dict(scope="recomputed from 2160 archived case records (432 + 1080 + 648) with SHA256 check",
                contrasts=results, regional_quadratic_vs_full=regional_moments, decision=decision)


def round6_controls(r4_df):
    """Verify Round 6 multi-fidelity 16-step refit and 3-seed attractive-KS benchmark."""
    done = check_archive_hashes("round6_v1", "round6_finished.json")
    assert done["protocol"] == "163a0d480f30d206ceda8e77db6a6a5342ec248ef2ac4789e6b34987693e51af"
    tm = load("round6_v1/training_moments.csv")
    assert len(tm) == 45 and (tm.dx_16_minus_4 < 0).all()

    mf_df = load("round6_v1/multifidelity/detail.csv")
    mf_sum = load("round6_v1/multifidelity/summary.json")
    assert len(mf_df) == 1296

    # Cross-check 16-step particle draws against Round 4 bit-for-bit on direct & cal_b4.
    key_cols = ["key", "rep", "seed", "dt", "draw"]
    p4 = r4_df[r4_df.metric == "particle"].set_index(key_cols).sort_index()
    p6 = mf_df[mf_df.metric == "particle"].set_index(key_cols).sort_index()
    assert p4.index.equals(p6.index)
    np.testing.assert_allclose(p6.direct.to_numpy(), p4.direct.to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(p6.cal_b4.to_numpy(), p4.calibrated.to_numpy(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(p6.optimal.to_numpy(), p4.optimal.to_numpy(), rtol=0, atol=1e-12)

    q_part = mf_df[(mf_df.metric == "particle") & (mf_df.dt == "quarter")]
    q_hist = mf_df[(mf_df.metric == "hist16") & (mf_df.dt == "quarter")]
    assert len(q_part) == 324 and len(q_hist) == 108
    for arm in ("cal_b4", "cal_b16", "cal_b16_quad"):
        res = (q_part[f"{arm}_gap"] - q_part[f"{arm}_center_sq"] - q_part[f"{arm}_scale_opt_sq"]).abs().max()
        assert float(res) < 1e-8

    mf_rows = []
    arm_specs = [
        ("direct", "Uncalibrated MF"),
        ("cal_b4", r"4-step fit ($B_4$)"),
        ("cal_b16", r"16-step fit ($B_{16}$)"),
        ("cal_b16_quad", r"16-step $S^2\eta$-only"),
    ]
    orc = mf_sum["oracle_16step"]
    for arm, label in arm_specs:
        if arm == "cal_b16_quad":
            mf_rows.append(r"\midrule")
        sh_h = float(q_hist[q_hist.region == "sigma_extrap"][arm].mean())
        co_h = float(q_hist[q_hist.region == "corner"][arm].mean())
        sh_p = float(q_part[q_part.region == "sigma_extrap"][arm].mean())
        co_p = float(q_part[q_part.region == "corner"][arm].mean())
        if arm == "direct":
            np.testing.assert_allclose([sh_p, co_p], [orc["sigma_extrap"]["direct"], orc["corner"]["direct"]],
                                       rtol=0, atol=1e-12)
            mf_rows.append(f"{label} & {sh_h:.5f} & {co_h:.5f} & {sh_p:.5f} & {co_p:.5f} & --- & --- & $0.0$"+r" \\")
        else:
            co_orc = orc["corner"][arm]
            np.testing.assert_allclose([sh_p, co_p], [orc["sigma_extrap"][arm]["w2"], co_orc["w2"]],
                                       rtol=0, atol=1e-12)
            rec = 100.0 * co_orc["recovered_fraction"]
            mf_rows.append(
                f"{label} & {sh_h:.5f} & {co_h:.5f} & {sh_p:.5f} & {co_p:.5f} & "
                f"{co_orc['center_sq']:.5f} & {co_orc['scale_opt_sq']:.5f} & ${rec:+.1f}$"+r" \\"
            )
    (OUT / "multifidelity.tex").write_text("\n".join(mf_rows) + "\n", encoding="ascii")

    # Verify 3-seed attractive-KS detail CSV against summary JSON.
    att_df = load("round6_v1/attractive/detail.csv")
    att_sum = load("round6_v1/attractive/summary.json")
    assert len(att_df) == 576 and not att_df.duplicated(["key", "rep", "seed", "model"]).any()
    att_rows = []
    for name, region in zip(NAMES + ["All exterior"], REGIONS + [None]):
        sub = att_df[att_df.region == region] if region else att_df[att_df.region != REGIONS[0]]
        by_seed = sub.groupby(["seed", "model"]).w2.mean().unstack()
        assert list(by_seed.index) == [88, 89, 90]
        means = by_seed.mean()
        cols = [means[k] for k in ("direct", "log_ridge", "center_only", "radius_only",
                                   "calibrated", "calibrated_two")]
        diff = by_seed.direct - by_seed.calibrated
        gain = 100.0 * (1.0 - means.calibrated / means.direct)
        two_se = float(2.0 * diff.std(ddof=1) / np.sqrt(3))
        z_key = region if region else "external"
        ref_c = att_sum["contrasts"]["calibrated_vs_direct"][z_key]
        np.testing.assert_allclose(
            [means.direct, means.calibrated, gain / 100.0, two_se],
            [ref_c["baseline"], ref_c["candidate"], ref_c["gain"], ref_c["paired_2se"]],
            rtol=0, atol=1e-12,
        )
        att_rows.append(
            name + " & " + " & ".join(f"{v:.5f}" for v in cols)
            + f" & {gain:.2f} & {two_se:.5f} & {int((diff > 0).sum())}/3" + r" \\"
        )
    (OUT / "attractive.tex").write_text("\n".join(att_rows) + "\n", encoding="ascii")

    return dict(
        protocol=done["protocol"],
        decision=done["decision"],
        training_16_minus_4=dict(
            all_negative_dx=bool((tm.dx_16_minus_4 < 0).all()),
            mean_dx=float(tm.dx_16_minus_4.mean()),
            min_dx=float(tm.dx_16_minus_4.min()),
            mean_dr=float(tm.dr_16_minus_4.mean()),
        ),
        multifidelity_16step=dict(
            particle_b16_vs_direct=mf_sum["contrasts"]["quarter_particle"]["cal_b16_vs_direct"]["pooled"],
            particle_b16_vs_b4_corner=mf_sum["contrasts"]["quarter_particle"]["cal_b16_vs_cal_b4"]["corner_paired"],
            hist16_b16_vs_direct=mf_sum["contrasts"]["quarter_hist16"]["cal_b16_vs_direct"]["pooled"],
            oracle=orc,
            axial_dx_16step=mf_sum["axial_dx"]["quarter"],
        ),
        attractive=dict(
            calibrated_vs_direct_external=att_sum["contrasts"]["calibrated_vs_direct"]["external"],
            calibrated_two_vs_direct_external=att_sum["contrasts"]["calibrated_two_vs_direct"]["external"],
            calibrated_vs_log_ridge_external=att_sum["contrasts"]["calibrated_vs_log_ridge"]["external"],
            regional_D_pooled=att_sum["regional"]["pooled"]["D"],
            regional_D_seed_mean=att_sum["regional"]["mean"],
            regional_D_2se=att_sum["regional"]["paired_2se"],
        ),
    )


def tables(d):
    plan = load("round2_v1/plan.json")
    train = plan["training"]
    cal_doc = load("round2_v1/calibration.json")
    spec = cal_doc["physics"]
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
    cov = load("followup_v1/moments_covariance.json")
    cov_summary = {reg: {k: cov[reg][k] for k in ("baseline", "candidate", "gain", "paired_2se", "wins")}
                   for reg in REGIONS}
    pair = d[d.model.isin(["direct", "calibrated"])]
    subset = pair[(pair.seed <= 90) & pair.region.isin(REGIONS[1::2])]
    same_edges = subset.groupby(["region", "model"]).w2.mean().unstack()
    per_seed = pair.groupby(["sigma", "mu", "seed", "model"]).w2.mean().unstack()
    sd = per_seed.groupby(["sigma", "mu"]).std()
    ratio = (sd.direct/sd.calibrated).loc[215]
    means = pair[pair.region != "interpolation"].groupby(["key", "model"]).w2.mean().unstack()
    return dict(conditioning=conditioning_controls(raw),
                covariance_vs_scalar_155=cov_summary,
                ridge_vs_ols=ridge_ols_sensitivity(cal_doc, d),
                sd_reductions=int((sd.direct>sd.calibrated).sum()), sd_ratio_215=ratio.to_dict(),
                three_seed_primary_edges_pct=(100*(1-same_edges.calibrated/same_edges.direct)).to_dict(),
                exterior_p90=means.quantile(.9, interpolation="linear").to_dict(),
                eta_one_log_radius=(coeff[:3, 3]+coeff[3:, 3]).tolist())


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = load("round2_v1/factorial36/detail.csv")
    s3 = load("round3_v1/t34/detail.csv")
    s4 = load("round4_v1/detail.csv")
    assert len(d) == 3384 and not d.duplicated(["key", "rep", "seed", "model"]).any()
    assert len(s3) == 864 and not s3.duplicated(["key", "rep", "seed", "dt", "metric", "draw"]).any()
    assert len(s4) == 1296 and not s4.duplicated(["key", "rep", "seed", "dt", "metric", "draw"]).any()
    assert d.groupby("model").size().value_counts().to_dict() == {360: 7, 216: 4}
    for df, names in [(d, ["w2"]), (s3, ["direct", "calibrated"]), (s4, ["direct", "calibrated"])]:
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
    paired = refinement(s4, s3)
    r6_audit = round6_controls(s4)
    audit = dict(contrast=contrast, sensitivity=sensitivity(s4),
                 refinement=paired, oracle=oracle(s4), round6=r6_audit,
                 diagnostics=diagnostics, sha256_lf=sources)
    (DATA/"jcp/audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n",
                                      encoding="utf8")
    print("Verified", len(d), "primary scores;", len(s4), "3-step rows; 2160 round5 rows; 1872 round6 rows.")


if __name__ == "__main__":
    main()
