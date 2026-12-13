# 两步扩散：按物理参数生成粒子分布

香港大学人工智能硕士课程 ARIN7600 的小组项目。用神经网络代替粒子交互模拟：给定物理参数，一次前向生成终态粒子云，再用一个小的修正器把云拉近参考分布。

上游方法来自 Shen 等（2026）的两步扩散，以及 Wang 等（2024）的 DeepParticle。本仓库保存复现、双参数扩展、KPP，以及 Fokker–Planck 与手写数字实验的代码、指标和说明。粒子云不入库。

上游快照：[fire-lit-band/MF-DeepParticle](https://github.com/fire-lit-band/MF-DeepParticle)（只读副本在 `upstream/`）

---

## 方法

粒子交互直接解 Keller–Segel 时，相互作用是 \(O(N^2)\)。一张 10 万粒子的参考云大约要 85 秒，参数一变就要重算。

DeepParticle 把「初始云 + 物理参数 → 终态云」学成网络，推理不再调用粒子求解器。两步扩散在此之上用 MeanFlow 做一步生成：

\[
x_{\mathrm{gen}} = x_0 - u_\theta(x_0,\ r{=}0,\ t{=}1,\ \mathrm{cond})
\]

一次前向得到整团粒子。DeepParticle 修正器是可选的第二步，多一次前向，用来补局部误差。分布用 16 箱直方图上的二次 Wasserstein 距离 \(W_2\) 评价。不同实验的分箱、粒子数和训练预算不同，数字不能横比。

动机和约束写在 [`docs/PROJECT_RATIONALE.md`](docs/PROJECT_RATIONALE.md)。

---

## 仓库里有四块工作

| 部分 | 位置 | 内容 |
|---|---|---|
| Keller–Segel 3D 复现与 \((\sigma,\mu)\) | `upstream/`、`twoparam/`、`fullscale/`、`results/` | 单参数对齐上游指标；双参数在 \(20\times 10\) 网格上训练并留出评测 |
| KPP 2D / 3D | `kpp_ks/` | 不变测度、前沿速度、MeanFlow 与修正器。入口见 [`kpp_ks/README.md`](kpp_ks/README.md) |
| Fokker–Planck 与手写数字 | `fp_and_digit/` | 二维平衡态 / 准平稳分布，以及 MNIST 笔画粒子。各有自己的 README |
| 口头报告 | `final/` | 结构在 [`final/结构.md`](final/结构.md)。三份个人稿各自独立 |

`scripts/` 是分析与训练脚本，彼此按模块名导入，所以放在同一目录。`docs/` 是协议、理论和实验记录。`personal/` 是个人笔记，不参与代码和终稿数字。

---

## 主要结果

充分训练后的对照以 [`docs/OPTIMAL_BASELINE.md`](docs/OPTIMAL_BASELINE.md) 为准。每格 32,000 次更新，143 个留出格，10 万粒子，16 箱直方图 \(W_2\)，噪声底 0.0644。

| 对比 | 结果 |
|---|---|
| 单参数（只条件于 \(\sigma\)） | 平均 \(W_2\) **0.1992** |
| 双参数 \((\sigma,\mu)\) | 平均 \(W_2\) **0.1228**，相对低 **38.4%**，121/143 格更好 |
| \(\mu=10\) | 0.3698 → 0.1529，相对低 **58.7%**。增益与 \(\lvert\log_{10}\mu\rvert\) 的相关为 0.611 |
| 训练预算 | 每格 2,000 → 32,000 次，测试 \(W_2\) 从 0.1675 降到 0.1207；128,000 次回弹到 0.1261 |
| 加宽网络、Fourier 编码、用 \(W_2\) 覆盖代价选点 | 都没有再往下走。覆盖代价与误差相关 **−0.715** |

27.1% 是每格只训 2,000 次的旧基线。主结果用 38.4%。0.1207 来自预算扫描，0.1228 来自 143 格留出对比，两套评测。

![双参数与单参数](results/fullscale/analysis/fullscale_summary.png)

拉丁超立方相对随机抽样：参数层更不容易被抽空，4 次重复的误差差约 0.89 个标准误，没有精度上的可分辨优势。按「每格更新数」对齐预算；按总步数对齐时，双参数每格看到的更新更少。

### 单参数复现（对齐上游仓库，不是对齐论文表格）

在 RTX 4060 Laptop 上跑完上游 `ks3d`：数据、训练、10 万粒子精确直方图最优传输、两步 MeanFlow、计时、出图。上游源码未改。

| 层面 | 结论 |
|---|---|
| 流程 | 六阶段完成，合计 34 分 13 秒 |
| 相对上游历史指标 | 180 行最大绝对偏差 **0.0066**，平均 0.0011，最大相对偏差 3.6% |
| 两步 MeanFlow | 20 行最大绝对偏差 0.0021，18/20 个 \(\sigma\) 优于一步 |
| 相对论文表格的绝对数值 | 曲线形状相关，量级对不上。原因尚未确定，不能写成复现了论文表格 |

| 方法 | 本次 | 上游历史 |
|---|---:|---:|
| MeanFlow（1 步） | 0.3545 | 0.3545 |
| DeepParticle | 0.4564 | 0.4565 |
| MeanFlow + DeepParticle | 0.1902 | 0.1902 |

![KS3D 复现曲线](results/ks3d/analysis/curves.png)

论证见 [`docs/PAPER_COMPARISON.md`](docs/PAPER_COMPARISON.md)，命令和分阶段耗时见 [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md)。

KPP 的可引用标量：二维、\(\sigma=2^{-4.5}\) 时，长时参考前沿速度 0.7842，MeanFlow 热启动在 \(T=128\) 为 0.7841。三维投影上 MeanFlow 的平均 \(W_2\) 为 0.1293。细节在 `kpp_ks/`。

---

## 目录

```
.
├── upstream/MF-DeepParticle/   # 上游源码快照，只读
├── twoparam/                   # 双参数 pilot 的代码
├── fullscale/                  # 200 格全量实验的代码（python -m fullscale.cli）
├── results/
│   ├── ks3d/                   # 单参数指标、图、manifest
│   ├── twoparam/               # pilot 的设计、指标、连续性图
│   ├── fullscale/              # 全量指标与分析图（粒子云只在本机）
│   ├── figures/                # 分布投影图
│   └── report_figures/         # 报告用图
├── kpp_ks/                     # KPP 2D/3D 与 KS 基础训练
├── fp_and_digit/               # Fokker–Planck 与 MNIST 粒子
├── final/                      # 口头报告：结构稿、三份个人稿、Beamer
├── docs/                       # 协议、理论、实验记录
├── scripts/                    # 分析脚本（同一目录，互相导入）
├── personal/                   # 个人笔记
└── CHANGELOG.md
```

粒子云（`*.npz`、`*.npy`）、`repro_ks3d/`、`original papers/`、虚拟环境不入库。指标、图和带 SHA256 的 `manifest.json` 在 `results/`。本机若要重做粒子云，单参数按 [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md)，双参数用 `python -m fullscale.cli data`。

---

## 怎么跑

Python 3.10+、CUDA，以及与当时实验一致的 PyTorch：

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r upstream/MF-DeepParticle/paper_reproduction/requirements.txt
```

单参数复现的六条命令、耗时和对比方式在 [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md)。对比上游历史值：

```powershell
python results/ks3d/analyze.py --run repro_ks3d --out repro_ks3d/analysis
```

双参数全量入口是 `python -m fullscale.cli`（设计、生成数据、训练、评测）。论文规模的数据生成大约数小时。KPP 从 `kpp_ks/` 跑，见该目录的 README。Fokker–Planck 从 `fp_and_digit/fokker_planck/` 跑。

本地改完后推到 GitHub：

```powershell
.\scripts\sync.ps1 -Message "文档: 写清改了什么"
```

每次改动在 `CHANGELOG.md` 的 `[Unreleased]` 登记。提交信息用中文，并以 `新增:`、`变更:`、`修复:`、`移除:`、`复现:` 或 `文档:` 开头。

---

## 文档（按题目）

**复现与度量**

| 文档 | 内容 |
|---|---|
| [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) | 单参数复现：命令、耗时、逐 \(\sigma\) 数值 |
| [`docs/PAPER_COMPARISON.md`](docs/PAPER_COMPARISON.md) | 与论文表格的差异 |
| [`docs/UPSTREAM_ANALYSIS.md`](docs/UPSTREAM_ANALYSIS.md) | 上游代码审计 |
| [`docs/METRIC_CORRECTION.md`](docs/METRIC_CORRECTION.md) | 直方图 \(W_2\) 的口径修正 |
| [`docs/NOISE_FLOOR_ANALYSIS.md`](docs/NOISE_FLOOR_ANALYSIS.md) | 噪声底从哪里来 |
| [`docs/NOISE_FLOOR_THEORY.md`](docs/NOISE_FLOOR_THEORY.md) | 噪声底的理论估计 |
| [`docs/W2_FLOOR_LITERATURE_AND_METHODS.md`](docs/W2_FLOOR_LITERATURE_AND_METHODS.md) | 抽样造成的 \(W_2\) 下限：文献、实测和评测上怎么处理 |

**双参数、预算与否定实验**

| 文档 | 内容 |
|---|---|
| [`docs/OPTIMAL_BASELINE.md`](docs/OPTIMAL_BASELINE.md) | 充分训练的主结果：+38.4% |
| [`docs/ONE_VS_TWO_PARAM.md`](docs/ONE_VS_TWO_PARAM.md) | 单参数对双参数的对照协议 |
| [`docs/FULLSCALE_REPORT.md`](docs/FULLSCALE_REPORT.md) | 200 格协议；其中 27.1% 是欠训练基线 |
| [`docs/TWO_PARAM_REPORT.md`](docs/TWO_PARAM_REPORT.md) | 为什么第二个参数是 \(\mu\)，以及 pilot |
| [`docs/BUDGET_SWEEP.md`](docs/BUDGET_SWEEP.md) | 每格更新数：32,000 最优 |
| [`docs/SAMPLE_EFFICIENCY.md`](docs/SAMPLE_EFFICIENCY.md) | 数据量、学习曲线、拉丁超立方对随机 |
| [`docs/DESIGN_CRITERION.md`](docs/DESIGN_CRITERION.md) | 覆盖准则、加宽、Fourier：三条都无效 |
| [`docs/LR_SCHEDULE.md`](docs/LR_SCHEDULE.md) | 学习率日程 |
| [`docs/EXPERIMENTS_E1_E9.md`](docs/EXPERIMENTS_E1_E9.md) | 九项补充实验 |

**方程、连续性与理论**

| 文档 | 内容 |
|---|---|
| [`docs/THEORY.md`](docs/THEORY.md) | 理论全文。\(\sigma\) 与 \(\mu\) 对位移尺度都是 Lipschitz |
| [`docs/CONTINUITY.md`](docs/CONTINUITY.md) | 连续性证明 |
| [`docs/CONTINUITY_ARGUMENT.md`](docs/CONTINUITY_ARGUMENT.md) | 直觉与证明骨架 |
| [`docs/CONTINUITY_EVIDENCE.md`](docs/CONTINUITY_EVIDENCE.md) | 五项数值检验 |
| [`docs/KS_physical_parameters.md`](docs/KS_physical_parameters.md) | 三个位移尺度 |
| [`docs/KS_equation_and_two_parameter_design.md`](docs/KS_equation_and_two_parameter_design.md) | 条件化设计 |
| [`docs/PROJECT_RATIONALE.md`](docs/PROJECT_RATIONALE.md) | 问题从哪来，哪些改动不能做 |

**笔记与技术说明**

| 文档 | 内容 |
|---|---|
| [`docs/TECHNICAL_NOTE.md`](docs/TECHNICAL_NOTE.md) | 技术笔记（Markdown） |
| [`docs/TECHNICAL_NOTE.pdf`](docs/TECHNICAL_NOTE.pdf) | 同一份的 PDF |
| [`docs/TECHNICAL_NOTE.tex`](docs/TECHNICAL_NOTE.tex) | PDF 的源文件 |
| [`docs/EXPLAINER.md`](docs/EXPLAINER.md) | 面向阅读的说明 |
| [`docs/PAPER_DRAFT.md`](docs/PAPER_DRAFT.md) | 文稿草稿 |
| [`docs/QA_LOG.md`](docs/QA_LOG.md) | 问答记录 |
| [`docs/HARRY_REQUIREMENTS.md`](docs/HARRY_REQUIREMENTS.md) | 需求拆解 |
| [`docs/HARRY_EXPERIMENTS.md`](docs/HARRY_EXPERIMENTS.md) | 对应的实验记录 |
| [`docs/求职项目材料-两步扩散.md`](docs/求职项目材料-两步扩散.md) | 给履历库的材料，不是简历正文 |

---

## 引用

```bibtex
@article{shen2026twostep,
  title  = {Two-Step Diffusion: Fast Sampling and Reliable Prediction for
            3D Keller--Segel and KPP Equations in Fluid Flows},
  author = {Shen and Wang and Xin and Zhang},
  year   = {2026},
  note   = {arXiv:2601.20024v1}
}

@article{wang2024deepparticle,
  title  = {A DeepParticle method for learning and generating aggregation
            patterns in multi-dimensional Keller--Segel chemotaxis systems},
  author = {Wang and Hu and Lin and Zhang},
  year   = {2024}
}
```

`upstream/` 是上游源码快照，未改，版权归原作者。上游仓库未附 LICENSE。本仓库的复现记录、实验代码和文档可引用。
