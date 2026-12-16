# JCP 英文研究稿｜交接与复核

[英文 PDF](manuscript.pdf) · [LaTeX 主文件](manuscript.tex) · [可独立编译的源码包](jcp-source.zip) · [Highlights](highlights.txt) · [投稿信草稿](cover-letter.txt)

目标期刊按研究计划中的 *Journal of Computational Physics* 处理。当前是供作者审核的完整英文研究稿，未向期刊提交。保留[原中文综合报告](../FINAL_PAPER.md)作为历史版本；两版不是逐句对应译本，数字和解释有差异时请先核对下列分组及原始记录。

## 论文与研究计划如何对应

- 引言及第 4 节：先解释为何提出区域假设。15 个中等外推点的旧检验只有 9.35%，没有达到 20% 目标。这是[计划日志](../RESEARCH_PLAN.md)中的历史汇总，没有用 36 点中的 27 个外推点重新判定。155 格筛选、24 点探索、36 点新设计互不合并。
- 第 2–3 节：按模拟代码写明先剪切、再在新位置求力、最后加噪声。区分 MF 重用两次与 MF 后另训 DP。推导固定单位形状、允许平移和各向同性缩放时的最优半径及平方误差差额。最优解需要参考分布，不能用于预测。
- 第 5 节：R4/R5 检验、T1 逐档剔除、T2 特征与半径目标交叉对照、T3/T4 高剪切的步长和度量敏感性、三种子同预算计时。T2 与 T3/T4 重用了确认数据；各轮的共同箱边随参评方法变化，不跨轮相减。主比较的合并差是 19.81 个百分点，先求每个训练种子的差再平均是 19.10 个百分点。
- 第 6 节与附录：保留 P1–P3 输入对照、宽度 112、远外推、改变初始球半径和早期 8 点反例。155 格改用第二轮同箱边重评（0.13978 → 0.11218），不混用旧箱边。不能由无符号平方误差推断轴向过冲；两种步长不够证明收敛。没有把加宽网络当作同参数量对照，也没有声称 DP 一定更差。
- 新增事后分析：648 个经验子样本分别计算校准距离平方减去最优距离平方，核对其等于质心误差平方加半径相对最优值的误差平方。最大绝对残差约 3.49×10⁻⁹。细步长双外推区的 90.9% 是质心项占**可由平移和缩放进一步消除的差额**，41.6% 才是占**校准总平方误差**。没有改实验分数、重训模型或新增模拟。

## 图件依据与数据

1. [Shen 等，Two-Step Diffusion，图 2–3](https://arxiv.org/html/2601.20024)：以参数扫描和同工况三平面投影为参照。原仓库只读脚本 `upstream/MF-DeepParticle/paper_reproduction/ks.py::_projections` 使用 NumPy/Matplotlib，具体规则见[投影说明](../PROJECTION_FIGURES.md)。能核实的是这篇论文及其代码，未把近似题名的其他预印本当作第二项独立工作。
2. [Wang 等，JCP 464 (2022)，图 3–4](https://webapps.math.uci.edu/~jxin/deep_particle_JCP_2022.pdf)：同尺度参考/预测分布和参数误差对照。[Zhang 等，JCP (2026)，图 2–6](https://webapps.math.uci.edu/~jxin/BDP_JCP_2026.pdf)：同一流场下按方法并排比较。此处画的是投影边缘密度，不是切面。没有复用论文内图像。
3. 图 1 采用 `(σ,μ)=(160,1)`、10 万粒子、箱宽 0.05、相同空间纵横比、逐列共用线性色标。原始 NPZ 的 `seconds` 不同；在内存中改回清单计时后容器 SHA256 与清单完全一致，脚本另校验坐标哈希。本地早期模型与确认模型的文件哈希不同，故只作独立示例。分箱计数和哈希见 [pilot_histograms.json](../../results/fullscale/jcp/pilot_histograms.json)。密度色块以 600 dpi 嵌入 PDF，坐标文字保留矢量，避免 PDF 阅读器显示白色网缝。
4. 图 2–3 和表 1、3 来自 [36 点明细](../../results/fullscale/round2_v1/factorial36/detail.csv)、[延迟记录](../../results/fullscale/round2_v1/r3_latency.json)；表 2 来自 [T2 汇总](../../results/fullscale/round3_v1/t2_summary.json)。图 4–5 来自 [T3/T4 明细](../../results/fullscale/round3_v1/t34/detail.csv)；图 6 来自 [远外推](../../results/fullscale/overnight_v1/s4_boundary.json)和[半径迁移](../../results/fullscale/overnight_v1/s4_transfer.json)。[分析审计](../../results/fullscale/jcp/audit.json)记录分母、残差、分种子结果及输入文件规范化换行后的 SHA256。

## 重建

在仓库根目录执行以下命令。实测 Python 3.11.13、NumPy 2.0.0、pandas 2.3.3、Matplotlib 3.10.6、PyMuPDF 1.26.4、TeX Live 2025（含 `elsarticle`）。仅从统计数据出图不需要 GPU、模型或原始数组。

```powershell
python scripts/jcp_figures.py
python scripts/jcp_build.py
```

第一步重算图表、训练索引和审计记录。第二步将 5 份 TeX、6 张独立 PDF 图打包到 `jcp-source.zip`，解压到干净临时目录，双遍编译，检查未解引用、溢出、字体嵌入、摘要及 Highlights，生成 `manuscript.pdf` 和 `projection-preview.png`。若只改论文或作者信息，只运行第二步即可。源码包以 `manuscript.tex` 为入口，不含中文交接文档、投稿信或亮点。不要手改自动生成的 `basis.tex`、`regional.tex`、`budget.tex` 和 `training.tex`。

只有需要从本地早期权重和粒子云重新生成图 1 分箱计数时，才在上述两步前运行 `.\.venv-gpu\Scripts\python.exe scripts/jcp_projection.py`。它在 CPU 上推理，依赖未发布的本地原始文件。完整模拟和训练的入口见[研究计划](../RESEARCH_PLAN.md)和[冻结清单](../../results/fullscale/round2_v1/plan.json)。

## 作者提交前需完成

根据 [JCP Guide for Authors](https://www.sciencedirect.com/journal/journal-of-computational-physics/publish/guide-for-authors) 再核对投稿系统当前要求：

- 确认作者姓名及顺序、各单位英文全称和邮政地址、唯一通讯作者和邮箱。暂沿用原稿 Zhenyu Yang，未替任何人确认作者资格。同步更新投稿信签名和联系方式。
- 逐人确认 CRediT 贡献、基金项目及编号、致谢、利益冲突和独家投稿状态。用期刊要求的声明工具生成相应 Word 文件。未擅自填“无资助”或“无利益冲突”。
- 核实代码仓库可访问性；按 Option C 将可共享研究数据存入合适的数据存储库，在文中链接并引用。若无法共享，陈述真实原因。当前 GitHub 地址不是已核实的永久公开数据 DOI；原始粒子云和完整权重不在源码包内。
- 作者逐项审核正文、引用、数据与图件。文末和图注已经说明 AI 辅助写作和绘图代码的用途；完成实际审核后再补期刊要求的审核及责任声明。若研究方法本身另用了 AI，按实际情况补足方法披露。
- 更新作者信息后重建，检查投稿系统编译的 PDF，再分项提交正文、图件、Highlights 和声明。不要把本说明或预览 PNG 当作正式图件。
