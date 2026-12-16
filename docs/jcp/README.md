# JCP 英文研究稿｜交接与复核

[英文 PDF](manuscript.pdf) · [LaTeX 主文件](manuscript.tex) · [逐式复核](MATH_REVIEW.md) · [可独立编译的源码包](jcp-source.zip) · [Highlights](highlights.txt) · [投稿信草稿](cover-letter.txt)

目标期刊按 *Journal of Computational Physics*（JCP）标准整编。当前版本已完整接入并本地 SHA256 核验了从云端取回的第四轮（1,296 条三档配对记录、36 条有符号参考位移与 4 条反号力对照）、第五轮（2,160 条逐点控制记录）、第六轮（1,296 条十六步多保真重拟合记录、45 条十六步训练矩位移、冻结确认权重双工况投影与 576 条经典吸引型 KS 三种子记录）及三种子协方差各向异性校准负对照，并根据同行评审意见完成了全稿学术语言重构与实验证据闭环。

## 本次审稿修订与第六轮全量数据闭环摘要

1. **第四、五、六轮原始明细全部入库并逐条 SHA256 核验**：
   - `results/fullscale/round4_v1/` 包含 `detail.csv`（1,296 行）、`references.csv`（36 行有符号参考统计）、`sign.csv`（4 行反号力 16 步重放）与 `summary.json`。
   - `results/fullscale/round5_v1/` 包含 `information`（432 行）、`moments`（1,080 行）、`encoding`（648 行）三套 `detail.csv` 与 `summary.json`。
   - `results/fullscale/round6_v1/`（协议 `163a0d48...`，2.81 小时单卡完成）包含 `training_moments.csv`（45 个训练格 4 vs. 16 步矩）、`canonical_projections_compact.json`（无损紧凑 JSON，还原后与 `round6_finished.json` SHA256 逐位一致）、`multifidelity/{detail.csv,summary.json}`（1,296 行）及 `attractive/{training.json,detail.csv,summary.json}`（576 行）。
   - `scripts/jcp_figures.py` 对上述全部文件执行 SHA256 校验，并直接从逐点记录重算全部 6 幅矢量 PDF 图与 9 张表（含新增 `multifidelity.tex` 与 `attractive.tex`）。

2. **图表全面升级（图 1 替换为冻结确认权重双极值工况，图 4/5 完整覆盖三档步长）**：
   - **图 1（`fig01.pdf`）**：彻底替换早期非冻结 `(200,1)` pilot 图，直接采用主实验冻结的 seed 88 权重并排展示两个 $\sigma=215$ 确认集代表点——（a,c）仅剪切外推 $(215,1.15)$ 与（b,d）双外推极值 $(215,14.2)$，同时叠加 16 步与 4 步耦合 IPM 参考的一维轴向边际 $p(x)$，直观呈现仅剪切校准的精准对齐、细步长参考质心的上游回退、$B_4$ 的下游过冲以及 $B_{16}$ 多保真重拟合的上游拉回。
   - **图 4（`fig04.pdf`）与图 5（`fig05.pdf`）**：完整覆盖 4/8/16 三档步长共边直方图与全部 972 条粒子级固定形状分解，每行均含完整分种子散点与合并菱形。

3. **同行评审四大质疑全部实证闭环**：
   - **多保真十六步矩重拟合解耦标签偏差与基截断（§5.6，表 8）**：保持 4 步 MeanFlow 神经网络完全冻结（零重训），仅用 45 个 16 步训练云重拟合 24 参数回归 $B_{16}$（45/45 训练质心全部上游负移），将 16 步双外推质心平方误差削减 **47.2%**（$0.05000\to 0.02639$），在粒子 $W_2$ 上较 $B_4$ 显著降低 **9.64%**（$0.30463\to 0.27527$，$\Delta=+0.02936 > 2\mathrm{SE}=0.00186$，3/3 种子与 2/2 重复全胜），使双外推相对未校准 MF 由 $-2.10\%$ **恢复为 $+7.74\%$ 正收益**（共边直方图 $\wh$ 收益由 $+2.47\%$ 跃升至 **$+12.86\%$**，3/3 种子全胜），同时事后 $S^2\eta$ 诊断式将残余质心平方误差再减半至 $0.01429$（粒子收益 $+14.84\%$），实现“47.2% 粗标签分裂偏差 + 52.8% 多项式外推截断”的精确两分归因。
   - **经典远场吸引型 KS 三种子重训基准（§5.9，表 9）**：在 $\chi=-16\pi$（正则核外向内趋化吸引）下重新生成 45 个训练云与 32 套四区平衡测试云并训练三种子 MeanFlow，物理回归自动学出向内聚集特征（零扩散剪切斜率升至 $0.71049 > 0.69288$，半径残差截距翻负至 $-0.08345$）；外推一步校准降误差 **15.17%**（$0.36868\to 0.31275$，3/3 种子全胜，胜等容量对数岭回归 **19.96%**），两步中点校准降 **20.02%**（仅剪切降 **36.34%**，区域差 $D=34.38$ 个百分点）。
   - **精确耦合有符号位移（§5.5，式 (22)）、协方差各向异性负对照（§3.2、附录 B）与无惩罚 OLS 不变性（§5.2）** 全部定量入文，并深度重构全文学术语言节奏。

## 重建命令

在仓库根目录执行（无需 GPU、原始粒子云或模型权重）：

```powershell
python scripts/jcp_figures.py
python scripts/jcp_build.py
```

`jcp_build.py` 将 8 份 TeX 与 6 幅独立矢量 PDF 图打包至 `jcp-source.zip`，在干净临时目录三遍 `pdflatex` 编译，强制检查零 `Overfull` / 未定义引用 / LaTeX Warning、字体全嵌入、摘要词数（$\le 250$ 词）与 Highlights 长度（$\le 85$ 字符），输出 `manuscript.pdf` 与 `projection-preview.png`。

## 第六轮补充实验（可选冲刺升级：`--round6`）

为在投稿或审稿回复阶段彻底闭环“16 步训练矩多保真重拟合（$B_{16}$）”、“冻结确认权重双工况投影图”以及“经典远场吸引型 KS（$\chi\mapsto-\chi$）三种子独立验证”，已编写完整的第六轮云端自动实验脚本 `scripts/cloud_round6.py`、轻量拉取与 SHA256 校验脚本 `scripts/pull_round6.py` 及本地测试 `scripts/test_round6.py`（详见[研究计划顶部第六轮章节](../RESEARCH_PLAN.md)）。云端跑完并确认主机指纹后执行 `python scripts/pull_round6.py --port 42087` 即可将 9 份轻量 JSON/CSV 结果拉入 `results/fullscale/round6_v1/`。

## 作者提交前最终核对项

- 确认全部共同作者姓名、顺序、单位英文地址与唯一通讯作者邮箱（取消 `manuscript.tex` 中 `\address`、`CRediT`、`Competing interest` 与 AI 人工终审责任句的注释并按实填写）。
- 逐条核对参考文献卷期、DOI 与 arXiv 编号；将 `results/fullscale` 指标包存入 Zenodo 获取永久数据 DOI 并填入 `Data and code availability`。
