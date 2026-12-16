# JCP 英文研究稿｜交接与复核

[英文 PDF](manuscript.pdf) · [LaTeX 主文件](manuscript.tex) · [逐式复核](MATH_REVIEW.md) · [可独立编译的源码包](jcp-source.zip) · [Highlights](highlights.txt) · [投稿信草稿](cover-letter.txt)

目标期刊按 *Journal of Computational Physics*（JCP）标准整编。当前版本已完整接入并本地 SHA256 核验了从云端取回的第四轮（1,296 条三档配对记录、36 条有符号参考位移与 4 条反号力对照）、第五轮（2,160 条逐点控制记录）及三种子协方差各向异性校准负对照，并根据同行评审意见完成了全稿改进与第六轮多保真/吸引核补充实验设计（`--round6`）。

## 本次审稿修订与全量数据闭环摘要

1. **第四轮与第五轮原始明细全部入库并逐条核验**：
   - `results/fullscale/round4_v1/` 现包含完整的 `round4_finished.json`、`plan.json`、`pair_check.json`、`detail.csv`（1,296 行）、`references.csv`（36 行有符号参考统计）、`sign.csv`（4 行反号力 16 步重放）与 `summary.json`。
   - `results/fullscale/round5_v1/` 现包含完整的 `round5_finished.json`、`plan.json`、`training.json`、`round4_audit.json` 以及 `information`（432 行）、`moments`（1,080 行）、`encoding`（648 行）三套 `detail.csv` 与 `summary.json`。
   - `results/fullscale/followup_v1/moments_covariance.json` 已归档三种子（88–90）155 格协方差各向异性校准负对照。
   - `scripts/jcp_figures.py` 对上述全部文件执行原始字节 SHA256 校验，并直接从逐点 `detail.csv` 重算图表与 `docs/jcp/conditioning.tex`，零手工摘录依赖。

2. **图表升级（图 4 与图 5 完整覆盖 4 / 8 / 16 三档步长）**：
   - **图 4（`fig04.pdf`）**：升级为完整 6 行——统一三档共边 $16^3$ 直方图 $\wh$（4、8、16 步）与 5,000 粒子精确 OT $W_2$（4、8、16 步），**每一行均完整绘出 Seed 88、89、90 三个空心符号与合并红菱形**（消除原先 16 步缺少分种子散点的不对称）。
   - **图 5（`fig05.pdf`）**：扩展至全部 **972 条**（4、8、16 步）固定单位形状分解。直观呈现双外推区在 16 步时恢复率降至 $-7.9\%$：半径偏差 $(a_{\rm cal}-a_*)^2$ 随步长加密单调缩小（$0.00544 \to 0.00382 \to 0.00310$），而质心平方误差单调放大（$0.01908 \to 0.03810 \to 0.05000$），在 16 步时占固定形状可校准差额的 **94.2%**、占总平方误差的 **48.9%**。

3. **针对审稿人四大核心质疑的正文修订**：
   - **正面量化“远场排斥 vs. 经典远场吸引”核符号差异（§2.2）**：纳入 16 步同路径反号力（$\chi\mapsto-\chi$）实测对照：在 $(185,1.15)$ 与 $(185,8.3)$ 上，切换为远场吸引使终态 RMS 半径分别从 $1.1378\to 1.0461$、$1.5019\to 1.4506$ 收缩，且因向内吸引延长了粒子在高斯快流核内的停留时间，轴向质心分别前移 $+0.0993$ 与 $+0.0608$（两终态分布间 $\wh=0.2325$ 与 $0.2259$）。
   - **用精确有符号位移与快流核暴露度替代反三角不等式猜测（§5.5，式 (22)）**：由耦合布朗增量总和守恒直接导出 $c_{F,x}-c_{C,x}=\sigma T(\bar f_F-\bar f_C)$。36/36 套高剪切模拟一致显示步长减半使横向扩散更早把粒子推出快流核，$\bar f_\tau$ 单调下降（双外推均值 $0.58767 \to 0.57215 \to 0.56461$），参考轴向质心呈一阶分裂阶上游回退（$-0.05846$ 与 $-0.02838$），从而使四步标签拟合的回归正向过冲从 $+0.10912$ 放大至 $+0.16758$（8 步）与 $+0.19596$（16 步）。
   - **补入协方差各向异性校准负对照与无惩罚 OLS 敏感性检验（§3.2、§5.2、附录 B）**：定量报告三种子协方差校准在仅剪切外推 3/3 恶化（$-3.41\%$）、角点无改善（$-0.27\%$）；验证将 $\lambda=10^{-3}$ 置零（OLS）在全部 36 点上对物理基预测质心/半径最大改变仅 $0.00500$ / $0.00122$，排除正则化不对称伪影；补充 $S^2\eta$ 简化式仅在角点区占优的区域分解（§5.7）。
   - **消除推理区间符号歧义、改进学术段落节奏与 Highlights（§1–§6）**：明确 $0\le s<t\le 1$ 反向区间记号 $(0,1)$ 与 $(1/2,1)\to(0,1/2)$；重写首条含明确物理对象与方法背景的 5 条 Highlights（每条 $\le 82$ 字符）；打磨全文段落衔接，保留严谨边界声明。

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
