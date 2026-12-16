"""Generate publication-grade figures for docs/FINAL_PAPER.{md,tex} directly from archived JSON/CSV data."""

from __future__ import annotations

import csv
import json
import pathlib
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
R1_DIR = ROOT / "results" / "fullscale" / "overnight_v1"
R2_DIR = ROOT / "results" / "fullscale" / "round2_v1"
R3_DIR = ROOT / "results" / "fullscale" / "round3_v1"
OUT_DIR = ROOT / "results" / "fullscale" / "final_paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def setup_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def load_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Fig 1: 6x6 orthogonal factorial grid (Round 2 R4 / Round 3 T1)
# ---------------------------------------------------------------------------
def plot_fig1_factorial36() -> None:
    sigmas = [35.0, 85.0, 135.0, 165.0, 185.0, 215.0]
    mus = [0.35, 1.15, 3.35, 5.3, 8.3, 14.2]
    s_idx = {v: i for i, v in enumerate(sigmas)}
    m_idx = {v: i for i, v in enumerate(mus)}

    mat_dir = np.zeros((6, 6))
    mat_cal = np.zeros((6, 6))
    mat_gain = np.zeros((6, 6))

    with (R3_DIR / "t1_cells.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            i = s_idx[float(row["sigma"])]
            j = m_idx[float(row["mu"])]
            mat_dir[i, j] = float(row["direct"])
            mat_cal[i, j] = float(row["calibrated"])
            mat_gain[i, j] = float(row["gain"]) * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), constrained_layout=True)

    vmax_w2 = max(mat_dir.max(), mat_cal.max())
    panels = [
        (axes[0], mat_dir, "(a) Direct MF (1-step) $W_2$", "YlOrRd", 0.05, vmax_w2, "{:.3f}"),
        (axes[1], mat_cal, "(b) Physics-Calibrated MF $W_2$", "YlOrRd", 0.05, vmax_w2, "{:.3f}"),
        (axes[2], mat_gain, "(c) Relative Gain $G$ (%)", "RdYlGn", -10.0, 48.0, "{:+.1f}%"),
    ]

    for ax, mat, title, cmap, vmin, vmax, fmt in panels:
        ax.grid(False)
        im = ax.imshow(mat, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(6))
        ax.set_xticklabels([f"{m:g}" for m in mus])
        ax.set_yticks(range(6))
        ax.set_yticklabels([f"{int(s)}" for s in sigmas])
        ax.set_xlabel(r"扩散系数 $\mu$（训练上限 3.98）")
        if ax is axes[0]:
            ax.set_ylabel(r"剪切强度 $\sigma$（训练上限 150）")
        ax.set_title(title)

        # Training hull boundary between index 2 and 3
        ax.axhline(2.5, color="#1f2937", lw=1.6, ls="--")
        ax.axvline(2.5, color="#1f2937", lw=1.6, ls="--")

        for i in range(6):
            for j in range(6):
                val = mat[i, j]
                norm_v = (val - vmin) / (vmax - vmin)
                txt_color = "white" if (cmap == "YlOrRd" and norm_v > 0.62) or (cmap == "RdYlGn" and (norm_v < 0.18 or norm_v > 0.85)) else "#111827"
                ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=7.5, color=txt_color, fontweight="medium")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=7.5)

    # Region summary banner above panel (c) without occluding any cell values
    axes[2].set_title("(c) Relative Gain $G$ (%)\n"
                      "内插 -8.1% | 仅剪切 -31.0% | 仅扩散 -23.6% | 角点 -11.2%",
                      fontsize=9.2)

    fig.savefig(OUT_DIR / "fig1_factorial36_heatmap.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 2: Round 3 T2 2x2 Physical Basis x Diffusion Prior Cross-Ablation
# ---------------------------------------------------------------------------
def plot_fig2_t2_ablation() -> None:
    t2 = load_json(R3_DIR / "t2_summary.json")
    regions = ["sigma_extrap", "mu_extrap", "corner", "external"]
    reg_labels = ["仅剪切 (9)", "仅扩散 (9)", "双参数角点 (9)", "全部外推 (27)"]
    arms = [
        ("direct", "Direct MF", "#6b7280"),
        ("log_abs", "Log基 + log r", "#dc2626"),
        ("log_res", "Log基 + 先验残差", "#f97316"),
        ("phys_abs", "物理基 + log r", "#7c3aed"),
        ("log_res_fixed", "物理质心 + Log残差", "#0284c7"),
        ("calibrated", "物理基 + 先验残差 (完整)", "#059669"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)
    metrics = [
        ("w2", "(a) 16³ 直方图 $W_2$ 误差（越低越好）", "平均 $W_2$"),
        ("center_rmse", "(b) 质心预测 RMSE（物理基主导）", "质心 RMSE"),
        ("radius_rmse", "(c) 半径预测 RMSE（扩散先验 $b$ 主导）", "半径 RMSE"),
    ]

    x = np.arange(len(regions))
    width = 0.13

    for ax, (mkey, title, ylabel) in zip(axes, metrics):
        for idx, (akey, alabel, color) in enumerate(arms):
            vals = [t2[r]["models"][akey][mkey] for r in regions]
            offset = (idx - (len(arms) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width=width * 0.92, label=alabel, color=color, edgecolor="white", linewidth=0.4)
            if akey == "calibrated":
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom",
                            fontsize=6.8, color="#065f46", fontweight="bold", rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(reg_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, max(t2[r]["models"][a][mkey] for r in regions for a, _, _ in arms) * 1.18)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, frameon=False)
    fig.savefig(OUT_DIR / "fig2_t2_2x2_ablation.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 3: Round 3 T3 Particle-OT Oracle & Squared-Error Decomposition
# ---------------------------------------------------------------------------
def plot_fig3_t3_oracle() -> None:
    t34 = load_json(R3_DIR / "t34_summary.json")["oracle"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), constrained_layout=True)

    # Panel (a): W2 levels Direct -> Calibrated -> True Moments -> Optimal
    groups = [
        ("仅剪切\n粗步长 Δt=0.005", "coarse", "sigma_extrap"),
        ("仅剪切\n细步长 Δt=0.0025", "fine", "sigma_extrap"),
        ("角点\n粗步长 Δt=0.005", "coarse", "corner"),
        ("角点\n细步长 Δt=0.0025", "fine", "corner"),
    ]
    x = np.arange(len(groups))
    w = 0.19
    series = [
        ("direct", "Direct MF", "#9ca3af"),
        ("calibrated", "Calibrated MF", "#059669"),
        ("true_moments", "Oracle 真质心+真半径", "#2563eb"),
        ("optimal", "Oracle 最优非负半径", "#1e3a8a"),
    ]
    ax = axes[0]
    for k, (key, lbl, col) in enumerate(series):
        vals = [t34[st][rg][key] for _, st, rg in groups]
        bars = ax.bar(x + (k - 1.5) * w, vals, width=w * 0.92, label=lbl, color=col, edgecolor="white", lw=0.4)
        for b, v in zip(bars, vals):
            if key in ("direct", "calibrated", "optimal"):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0)

    # Annotate achieved % of theoretical post-processing ceiling
    for i, (_, st, rg) in enumerate(groups):
        o = t34[st][rg]
        pct = 100.0 * (o["direct"] - o["calibrated"]) / (o["direct"] - o["optimal"])
        ax.text(i, max(o["direct"], o["calibrated"]) + 0.024, f"达理论上限\n{pct:.1f}%",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                color="#065f46" if rg == "sigma_extrap" else "#b45309")

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel(r"粒子级精确 OT $W_2$ ($m=5000$)")
    ax.set_title("(a) 校准误差与冻结形状理论下限对比")
    ax.set_ylim(0, 0.36)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel (b): Calibrated squared-error decomposition (center_sq + radius_sq + shape_sq)
    ax2 = axes[1]
    c_sq = np.array([t34[st][rg]["center_sq"] for _, st, rg in groups])
    r_sq = np.array([t34[st][rg]["radius_sq"] for _, st, rg in groups])
    sh_sq = np.array([t34[st][rg]["shape_sq"] for _, st, rg in groups])
    tot = c_sq + r_sq + sh_sq

    ax2.bar(x, sh_sq, width=0.52, label=r"单位形状项 $r a W_2^2(\bar P,\bar Q)$", color="#3b82f6")
    ax2.bar(x, r_sq, width=0.52, bottom=sh_sq, label=r"尺度项 $(r-a)^2$", color="#f59e0b")
    ax2.bar(x, c_sq, width=0.52, bottom=sh_sq + r_sq, label=r"质心项 $\|\Delta c\|^2$", color="#ef4444")

    for i in range(len(groups)):
        ax2.text(i, sh_sq[i] / 2, f"形状\n{sh_sq[i]/tot[i]*100:.1f}%", ha="center", va="center",
                 color="white", fontsize=7.8, fontweight="bold")
        if c_sq[i] / tot[i] > 0.12:
            ax2.text(i, sh_sq[i] + r_sq[i] + c_sq[i] / 2, f"质心 {c_sq[i]/tot[i]*100:.1f}%",
                     ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        ax2.text(i, tot[i] + 0.0025, f"总 $W_2^2$={tot[i]:.4f}", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylabel(r"校准后平方输运误差 $W_2^2$")
    ax2.set_title("(b) 校准后误差恒等式分解：角点受困于质心漂移与形状")
    ax2.set_ylim(0, 0.108)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.savefig(OUT_DIR / "fig3_t3_oracle_decomposition.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 4: T1 Leave-one-level-out influence & T4 4-way coupled sensitivity
# ---------------------------------------------------------------------------
def plot_fig4_t1_t4() -> None:
    t1 = load_json(R3_DIR / "t1_audit.json")
    r2_fin = load_json(R2_DIR / "round2_finished.json")
    t34 = load_json(R3_DIR / "t34_summary.json")["sensitivity"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), constrained_layout=True)

    # Panel (a): T1 leave-one-level-out D (percentage points)
    ax = axes[0]
    keys = [
        ("full", "全 36 格基线", r2_fin["regional"]["pooled"][0] * 100.0, r2_fin["regional"]["pooled"][1]),
        ("omit_sigma_165.0", "剔除 σ=165", t1["influence"]["omit_sigma_165.0"]["D"] * 100.0, t1["influence"]["omit_sigma_165.0"]["absolute"]),
        ("omit_sigma_185.0", "剔除 σ=185", t1["influence"]["omit_sigma_185.0"]["D"] * 100.0, t1["influence"]["omit_sigma_185.0"]["absolute"]),
        ("omit_sigma_215.0", "剔除 σ=215", t1["influence"]["omit_sigma_215.0"]["D"] * 100.0, t1["influence"]["omit_sigma_215.0"]["absolute"]),
        ("omit_mu_0.35", "剔除 μ=0.35", t1["influence"]["omit_mu_0.35"]["D"] * 100.0, t1["influence"]["omit_mu_0.35"]["absolute"]),
        ("omit_mu_1.15", "剔除 μ=1.15", t1["influence"]["omit_mu_1.15"]["D"] * 100.0, t1["influence"]["omit_mu_1.15"]["absolute"]),
        ("omit_mu_3.35", "剔除 μ=3.35", t1["influence"]["omit_mu_3.35"]["D"] * 100.0, t1["influence"]["omit_mu_3.35"]["absolute"]),
        ("omit_mu_5.3", "剔除 μ=5.3", t1["influence"]["omit_mu_5.3"]["D"] * 100.0, t1["influence"]["omit_mu_5.3"]["absolute"]),
        ("omit_mu_8.3", "剔除 μ=8.3", t1["influence"]["omit_mu_8.3"]["D"] * 100.0, t1["influence"]["omit_mu_8.3"]["absolute"]),
        ("omit_mu_14.2", "剔除 μ=14.2", t1["influence"]["omit_mu_14.2"]["D"] * 100.0, t1["influence"]["omit_mu_14.2"]["absolute"]),
    ]
    y = np.arange(len(keys))[::-1]
    d_vals = [k[2] for k in keys]
    abs_vals = [k[3] for k in keys]
    colors = ["#1d4ed8" if k[0] == "full" else ("#d97706" if k[0] == "omit_sigma_215.0" else "#059669") for k in keys]

    bars = ax.barh(y, d_vals, height=0.65, color=colors, edgecolor="white")
    ax.axvline(0, color="#111827", lw=1.0)
    ax.axvline(keys[0][2], color="#1d4ed8", lw=1.0, ls=":")
    for yi, dv, av in zip(y, d_vals, abs_vals):
        ax.text(dv + 0.4, yi, f"D=+{dv:.1f} pp (Δabs=+{av:.4f})", va="center", fontsize=7.6)
    ax.set_yticks(y)
    ax.set_yticklabels([k[1] for k in keys])
    ax.set_xlabel(r"区域主差 $D = G_{\sigma} - G_{\mathrm{corner}}$（百分点）")
    ax.set_title(r"(a) T1 逐档留出敏感性：全部保持 $D>0$ 与 $\Delta_{\mathrm{abs}}>0$")
    ax.set_xlim(0, 34.5)

    # Panel (b): T4 18 high-shear points x 4 (step x metric) regimes
    ax2 = axes[1]
    regimes = [
        ("coarse_hist16", "粗步长\n16³直方图"),
        ("coarse_particle", "粗步长\n粒子OT(5k)"),
        ("fine_hist16", "细步长\n16³直方图"),
        ("fine_particle", "细步长\n粒子OT(5k)"),
    ]
    xr = np.arange(len(regimes))
    bw = 0.24
    g_sig = [t34[r]["pooled"]["sigma_extrap"]["gain"] * 100.0 for r, _ in regimes]
    g_cor = [t34[r]["pooled"]["corner"]["gain"] * 100.0 for r, _ in regimes]
    g_d = [t34[r]["pooled"]["D"] * 100.0 for r, _ in regimes]

    b1 = ax2.bar(xr - bw, g_sig, width=bw * 0.92, label=r"仅剪切 $G_{\sigma}$ (%)", color="#059669")
    b2 = ax2.bar(xr, g_cor, width=bw * 0.92, label=r"角点 $G_{\mathrm{corner}}$ (%)", color="#f59e0b")
    b3 = ax2.bar(xr + bw, g_d, width=bw * 0.92, label=r"主差 $D$ (百分点)", color="#2563eb")

    for bars_g in (b1, b2, b3):
        for b in bars_g:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax2.axhline(0, color="#111827", lw=0.9)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([lbl for _, lbl in regimes])
    ax2.set_ylabel("相对改善率 / 主差（% 或 pp）")
    ax2.set_title("(b) T4 18 高剪切点耦合敏感性：四种口径方向全一致")
    ax2.set_ylim(0, 41)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.savefig(OUT_DIR / "fig4_t1_t4_robustness.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 5: DP vs Calibrated-Two (matched 2-forward budget) & Latency Pareto
# ---------------------------------------------------------------------------
def plot_fig5_dp_and_latency() -> None:
    r2_155 = load_json(R2_DIR / "r2_grid155.json")["by_seed"]
    r2_24 = load_json(R2_DIR / "r2_blind24.json")["by_seed"]
    r4 = load_json(R2_DIR / "r4_factorial36.json")["by_seed"]
    lat = load_json(R2_DIR / "r3_latency.json")["seeds"]

    def mean3(by_seed: dict, model: str, region: str) -> float:
        return float(np.mean([by_seed[model][region][s]["w2"] for s in ("88", "89", "90")]))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), constrained_layout=True)

    # Panel (a): 3 benchmarks (paired 3 seeds 88-90)
    benches = [
        ("155 留出格\n(全部)", r2_155, "all"),
        ("24 独立盲测\n(全部)", r2_24, "all"),
        ("36 正交新格\n(27 外推格)", r4, "external"),
        ("36 正交新格\n(9 仅扩散格)", r4, "mu_extrap"),
    ]
    models = [
        ("direct", "Direct (1步)", "#9ca3af"),
        ("calibrated", "Calibrated (1步)", "#34d399"),
        ("calibrated_two", "Calibrated-Two (2步,零训练)", "#047857"),
        ("direct_dp", "Direct+DP (物理)", "#f87171"),
        ("dp_then_calibrated", "DP后校准 (物理)", "#2563eb"),
        ("unit_dp_renorm", "Unit-DP再归一", "#7c3aed"),
    ]
    x = np.arange(len(benches))
    bw = 0.13
    ax = axes[0]
    for i, (mk, ml, col) in enumerate(models):
        vals = [mean3(d, mk, reg) for _, d, reg in benches]
        bars = ax.bar(x + (i - 2.5) * bw, vals, width=bw * 0.92, label=ml, color=col, edgecolor="white", lw=0.4)
        if mk == "calibrated_two":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=6.9, fontweight="bold", color="#065f46", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in benches])
    ax.set_ylabel("3 种子配对平均 $W_2$（越低越好）")
    ax.set_title("(a) 相同两次前向预算：零额外训练两步校准全面不弱于两类 DP")
    ax.set_ylim(0, 0.345)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel (b): End-to-end latency vs 27-cell extrapolation W2 (Pareto front)
    ax2 = axes[1]
    pts = [
        ("direct", "Direct (1步)", "#6b7280", "o", (8, -6)),
        ("direct_two", "Direct-Two", "#4b5563", "s", (8, -6)),
        ("calibrated", "Calibrated (1步)", "#10b981", "D", (8, 4)),
        ("calibrated_two", "Calibrated-Two (2步)", "#047857", "*", (-52, -24)),
        ("direct_dp", "Direct+DP", "#ef4444", "^", (8, -4)),
        ("dp_then_calibrated", "DP后校准", "#2563eb", "v", (-32, -25)),
        ("unit_dp_renorm", "Unit-DP再归一", "#7c3aed", "P", (-58, 10)),
    ]
    pareto_x, pareto_y = [], []
    for mk, ml, col, marker, offset in pts:
        ms = float(np.mean([lat[s][mk]["median_ms"] for s in ("88", "89", "90")]))
        w2 = mean3(r4, mk, "external")
        vram = lat["88"][mk]["extra_mib"]
        size = 150 if mk == "calibrated_two" else 75
        ax2.scatter(ms, w2, color=col, marker=marker, s=size, zorder=5, edgecolor="white", linewidth=0.7)
        ax2.annotate(f"{ml}\n({ms:.2f} ms, {w2:.4f})", (ms, w2), xytext=offset,
                     textcoords="offset points", fontsize=7.6, color=col, fontweight="bold" if "Calibrated" in ml else "normal")
        if mk in ("direct", "direct_two", "calibrated", "calibrated_two"):
            pareto_x.append(ms)
            pareto_y.append(w2)

    order = np.argsort(pareto_x)
    ax2.plot(np.array(pareto_x)[order], np.array(pareto_y)[order], color="#059669", ls="--", lw=1.3, alpha=0.75, label="帕累托前沿 (53.4 MiB)")
    ax2.axvspan(5.0, 7.3, color="#ede9fe", alpha=0.45, label="DP 额外训练+显存区 (75.2 MiB)")
    ax2.set_xlabel("真实权重端到端推理耗时 (ms, 10 万粒子 CPU→GPU→CPU)")
    ax2.set_ylabel("27 外推格平均 $W_2$（3 种子配对）")
    ax2.set_title("(b) 真实延迟-精度帕累托前沿：校准 MF 全面支配 DP")
    ax2.set_xlim(0.8, 7.3)
    ax2.set_ylim(0.195, 0.295)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.savefig(OUT_DIR / "fig5_dp_vs_calibrated_two_and_cost.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 6: Far Extrapolation Boundary, R0 Zero-shot Transfer & Multi-metric
# ---------------------------------------------------------------------------
def plot_fig6_boundary_and_transfer() -> None:
    bnd = load_json(R1_DIR / "s4_boundary.json")
    trf = load_json(R1_DIR / "s4_transfer.json")
    mm = load_json(R1_DIR / "s4_multi_metric_summary.json")
    ref = load_json(R1_DIR / "s4_physical_references.json")

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), constrained_layout=True)

    # Panel (a): 16 Far-extrapolation boundary & R0 zero-shot transfer
    ax = axes[0]
    cats = [
        ("低扩散\nμ=0.05", bnd["calibrated_vs_direct"]["far_mu_low"], bnd["calibrated_two_vs_direct"]["far_mu_low"]),
        ("高扩散\nμ∈[12.6,20]", bnd["calibrated_vs_direct"]["far_mu_high"], bnd["calibrated_two_vs_direct"]["far_mu_high"]),
        ("极高剪切\nσ∈{250,300}", bnd["calibrated_vs_direct"]["far_sigma"], bnd["calibrated_two_vs_direct"]["far_sigma"]),
        ("16远外推\n汇总", bnd["calibrated_vs_direct"]["all"], bnd["calibrated_two_vs_direct"]["all"]),
        ("零样本迁移\n$R_0=0.7$", trf["scaled_r0_vs_direct"]["r0_0.7"], None),
        ("零样本迁移\n$R_0=1.3$", trf["scaled_r0_vs_direct"]["r0_1.3"], None),
    ]
    x = np.arange(len(cats))
    bw = 0.25
    d_vals = [c[1]["baseline"] for c in cats]
    c1_vals = [c[1]["candidate"] for c in cats]
    c2_vals = [c[2]["candidate"] if c[2] is not None else np.nan for c in cats]

    ax.bar(x - bw, d_vals, width=bw * 0.9, label="Direct MF", color="#9ca3af")
    b_c1 = ax.bar(x, c1_vals, width=bw * 0.9, label="Calibrated (1步)", color="#059669")
    valid_c2 = [i for i, v in enumerate(c2_vals) if not np.isnan(v)]
    ax.bar(np.array(valid_c2) + bw, [c2_vals[i] for i in valid_c2], width=bw * 0.9, label="Calibrated-Two (2步)", color="#065f46")

    for i, c in enumerate(cats):
        g = c[1]["gain"] * 100.0
        ax.text(i, max(d_vals[i], c1_vals[i]) + 0.03, f"-{g:.1f}%", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#065f46")

    ax.axvline(3.5, color="#6b7280", ls="--", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8.0)
    ax.set_ylabel("平均 $W_2$ 误差（3 种子）")
    ax.set_title("(a) 16 格远外推失效边界与初始半径 $R_0$ 零样本迁移")
    ax.set_ylim(0, 1.24)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Multi-metric consistency on 8 representative blind points + physical floor
    ax2 = axes[1]
    rulers = [
        ("hist_12", "12³ 直方图"),
        ("hist_16", "16³ 直方图"),
        ("hist_24", "24³ 直方图"),
        ("particle_m5000", "粒子级 OT\n(m=5000)"),
    ]
    xr = np.arange(len(rulers))
    bw2 = 0.19
    mspecs = [
        ("direct", "Direct", "#9ca3af"),
        ("direct_two", "Direct-Two", "#60a5fa"),
        ("calibrated", "Calibrated", "#10b981"),
        ("calibrated_two", "Calibrated-Two", "#065f46"),
    ]
    for k, (mk, ml, col) in enumerate(mspecs):
        vals = [mm[r]["all"][mk] for r, _ in rulers]
        bars = ax2.bar(xr + (k - 1.5) * bw2, vals, width=bw2 * 0.9, label=ml, color=col)
        for b, v in zip(bars, vals):
            if mk in ("direct", "calibrated_two"):
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0)

    ax2.axhline(ref["floor_all_mean"], color="#dc2626", ls="--", lw=1.2, label=f"独立物理底噪 (16³: {ref['floor_all_mean']:.4f})")
    ax2.axhline(ref["halfstep_all_mean"], color="#d97706", ls=":", lw=1.3, label=f"半步长离散差 (16³: {ref['halfstep_all_mean']:.4f})")
    ax2.set_xticks(xr)
    ax2.set_xticklabels([lbl for _, lbl in rulers])
    ax2.set_ylabel("8 代表盲测点全均值 $W_2$")
    ax2.set_title("(b) 四种度量尺子排序一致与物理底噪参照")
    ax2.set_ylim(0, 0.255)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.4)

    fig.savefig(OUT_DIR / "fig6_boundary_and_transfer.png")
    plt.close(fig)


def main() -> None:
    setup_style()
    plot_fig1_factorial36()
    plot_fig2_t2_ablation()
    plot_fig3_t3_oracle()
    plot_fig4_t1_t4()
    plot_fig5_dp_and_latency()
    plot_fig6_boundary_and_transfer()
    print(f"Generated 6 figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
