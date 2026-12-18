# 随机批作用力投影与时间积分实验计划（KS / JCP）

> 整理日期：2026-12-18（基于 [HANDOFF.md](../HANDOFF.md) 及 `.research/` 交接元数据、`scripts/ks_projection/` 锁定代码与 `results/fullscale/force_projection/` 实时设计清单）。  
> **交付边界**：本阶段**只交付严谨、可复核的实验结果、审计证据与大致论文框架**；保留现有 JCP 稿件（`docs/jcp/manuscript.tex` 等）与投稿材料，不改写正文，保留所有反例与不利结果，不承诺录用。

---

## 一、研究背景与为何转向（已确认证据）

在前期 10 万粒子双参数 MeanFlow 验证（`results/fullscale/verification_v1/`）中，得到两项决定性核验结论：

1. **解析质心修正有效，但无法宣称跨力方向无损迁移**：联合外推区 6 个参数点、5 种子上，正向 `A16` 相比 `B16` 的粒子 $W_2$ 降幅从 16 步的 **14.68%** 变为 32 步的 **16.69%**；但正向模型直接反向迁移（`zero`）的 `A4` 为 **0.23718**，仅重拟合矩（`refit`）为 **0.21648**，无法宣称跨符号无损泛化。
2. **无相互作用强对照 `free32` 击败校准后的 MeanFlow**（[free_control/regional.csv](../results/fullscale/verification_v1/free_control/regional.csv)）：在同 3 种子、32 步参考、联合外推区下：
   - 正向（`plus`）：`free32 raw` = **0.19241**（固定形状下限 `0.18622`），优于 `MF A4` = **0.22472**（`MF raw` = `0.29876`、`MF B4` = `0.30893`、`MF B16` = `0.27817`）；
   - 反向（`minus`）：`free32 raw` = **0.19150**（固定形状下限 `0.18131`），优于 `MF A4` = **0.22561**（`MF raw` = `0.30622`、`MF B4` = `0.30842`、`MF B16` = `0.28449`）；
   - 仅剪切区（`shear`）：`free32 A4` 同样为 **0.13036**（`plus`）/ **0.12295**（`minus`），显著优于 `MF A4`（`0.15160` / `0.15184`）。

因此，**训练神经网络的必要性在现有基准上缺乏支持**。研究主线转向**随机批作用力投影（Random-Batch Force Projection）**：将当前粒子云上的随机批相互作用力 $B$ 投影到低维经验函数空间 $P$ 上（纯投影 $PB$ 或带残差保留 $PB + \alpha(I-P)B$），在已知相互作用力方向的前提下大幅压缩每步计算成本与随机批方差（不将其冒充为学习模型的零样本泛化）。

---

## 二、核心待证问题（对应 `.research/open_questions.md`）

| 编号 | 核心问题 | 对应实验模块 |
| :--- | :--- | :--- |
| **Q1** | 固定主方法 `p8d8` 在独立参数网格上面对高批量随机批法（`RBM128/256/512`）与粒子网格法（`CIC/Cubic PM`），是否仍有误差与实测延迟优势？ | `panel_v1`、`matching_v1`、`timing_v1` |
| **Q2** | 破坏轴对称、增大时间步数 $K$ 或减小平滑尺度 $\delta$ 后，投影舍弃的确定性残差力 $(I-P)F$ 是否造成持续偏差？补回残差（`guard`/`horizon`/`local`、三维笛卡尔基 `c5/c7`）的代价与效果如何？ | `panel_v1` 压力子面板、`refinement_v1`、`timing_v1` |
| **Q3** | 独立噪声下的 5,000 点精确 $W_2$ 能否分辨同噪声下的改进？用近似代理替换 `ref32` 参考会改变哪些方法排名？ | `bridge_v1`（`bridge_score`） |
| **Q4** | 探索中的布朗桥剪切积分（`bridge`）与高斯卷积核（`HeatMesh`）的改善，能否在**相同力调用数、相同随机数预算与实际独占耗时**下成立？非高斯/倾斜流场边界如何？ | `time_pilot`、`time_budget_v1`、`timing_v1` |

---

## 三、完整实验矩阵与当前状态

### 阶段 0：已完成的前置数学核验与探索性试验

所有前置代码均已生成 SHA256 自检记录，位置在 `results/fullscale/force_projection/`：

- **核函数与算子自检**：`kernel_checks.json`（误差 $\sim 2.2\times 10^{-16}$）、`projection_checks.json`（幂等/等变/正交误差 $\le 3.4\times 10^{-12}$）、`mesh_check.json`（误差 $\sim 1.1\times 10^{-15}$）、`anchor_checks.json`（误差 $\le 6.7\times 10^{-16}$）、`assignment_checks.json`（50 组稠密核验）、`bound_checks.json`（条件方差、Young 递推界、$\alpha$ 保护项与核 Lipschitz 界数值检验）。
- **条件方差恒等式穷举核验（`conditional_v1`）**：已完成，1,536 行，精确穷举哈希已锁定，蒙特卡洛最大 $|z| = 2.40$。
- **三维球初态维里期望核验（`virial_v2`）**：已完成，`order_check = 3.55e-15`，最大 $|z| = 1.90$。
- **开发探索性先导（不并入主确认样本）**：
  - `mesh_pilot.csv`（128 行）：验证了孤立加倍网格 FFT 三次粒子网格 `cubic32`（`path ≈ 4.9–5.4×10⁻⁴`）与 `cubic64`（`≈ 1.0×10⁻⁴`）的极高精度。
  - `adaptive_pilot.csv`（150 行）：确认固定轴对称 `p8d8` 在 `lobes + tilted`（双峰 + 倾斜流场）有明显反例（`path = 0.03708`，劣于 `rbm8 = 0.02221` 与 `rbm128 = 0.00517`），而无约束白化三维基 `p32cart7` 降至 `0.00204`。
  - `shear_checks.json` / `gaussian_checks.json` / `time_pilot.csv`（460 行，4 案例均值，GPU 争用下耗时暂不作速度结论）：初步显示含 Lévy 面积 $A$ 的布朗桥剪切积分 `bridge` 即使在**等随机数预算**下也有大幅下降（如 $K=4$、4 次力调用、每粒子 24 个正态随机数的 `exact bridge` `path = 0.005722`，优于 $K=8$、8 次力调用、24 个随机数的 `exact half` `0.034907` 与 `exact bridge0` `0.034447`，且优于 $K=4$、8 次力调用、24 个随机数的 `exact sra1` `0.011043`）；但在 $K=64$ 高步数下 `cubic32 bridge`（`0.000545`）优于 `c7m32 bridge`（`0.000898`）、`p8d8 bridge`（`0.001974`）与 `rbm128 bridge`（`0.002463`），暴露了低秩投影的偏差底噪。

---

### 阶段 1：四大已锁定主实验（正在运行 / 等待完成，**禁止修改锁定代码或重复启动**）

> 符号约定：$g = \chi / (16\pi)$ 乘以 $K(z) = 4 z (r^2 - \delta^2) / [r(r^2+\delta^2)^2]$（$K(0)=0$），$g=+1$ 为远场外推，$g=-1$ 为远场内聚，**正负方向严格分报，绝不合并**。

#### 模块 A：独立参数面板 `panel_v1`（216 案例，总参考模拟 480 次）
- **独立主网格 `main`（96 案例）**：与历史上所有训练/测试网格**严格无交集**，$\sigma \in \{96, 174, 228\} \times \mu \in \{0.43, 2.72, 6.6, 14.7\}$ 共 12 参数点 $\times$ 8 独立路径，$N = 65{,}536$，32 步，$T = 0.02$，$\delta = 0.1$，3D KS 核，高斯剪切，球初态。探测点 cell 4、11 的前 4 条路径额外做嵌套布朗桥 $(32, 64, 128)$ 步参考；cell 1、10 的前 4 条路径额外做 $(32, 64)$ 步参考。
- **锁定主比较（唯一主候选）**：`p8d8`（组大小 $m=8$，加权轴对称阶 8，秩 $\le 50$，经验中心化，无正则） vs. `rbm8` 与 `rbm128`（正负方向分报，共 4 个主端点，每个 96 个路径簇）。
- **主指标**：同初始、同布朗噪声、同粒子编号的终点 RMS 距离 `path`（采用**均值之比** $1 - \bar{e}_{\text{cand}} / \bar{e}_{\text{ctrl}}$，而非比值之均值）。
- **补充对照臂**：`free`、`rbm32/256/512`、`p8d4`、`p2d8`、`p32d8`、`cart3`、`cv8`、`scalar8`、`tangent`（固定 4 步正向切向响应）；以及独立粒子网格对照 `mesh_panel`（208 个 3D 案例，`main` 跑 `cic32/64` 与 `cubic16/24/32/48/64`，次要 3D 面板跑 `cubic24/32/64`；2D `planar` 8 案例跳过网格）。
- **11 个次要压力与外部泛化子面板（120 案例，独立估计量，不并入主样本）**：
  - `size`（24）：$N \in \{4096, 16384, 131072\}$（2 点 $\times$ 4 路径）
  - 单因子扰动（各 8 案例，$N=32{,}768$）：`double`（$g=\pm 2$）、`narrow`（$\delta=0.025$）、`broad`（$\delta=0.2$）、`long`（$T=0.06$，64 步）、`gauss`（高斯初态）、`lorentz`（洛伦兹剪切）、`plummer`（Plummer 核）、`planar`（2D 对数核）、`broken`（双峰初态 + 倾斜剪切，**预期反例面板**）
  - `external`（24，$N=32{,}768$）：Plummer 核 + 高斯初态 + 洛伦兹剪切（4 点 $\times$ 6 路径）

#### 模块 B：10 万粒子历史桥接 `bridge_v1`（回顾性迁移，非新留出集）
- 覆盖 `verification_v1` 的 24 个归档案例 $\times$ 2 符号（$N = 100{,}000$，32 步），含 192 个预测云（1 共享路径 + 3 独立布朗路径，**已于 01:59 全部生成 `192/192 DONE`**）。因 $100{,}000$ 不能被 128 整除，近邻对照使用 `rbm125`。
- 评分任务 `bridge_score 3`（432 个文件，共 8,040 次精确 POT 网络单纯形 OT 求解）：
  - **独立噪声 5,000 点精确 $W_2$**：`p8d8`, `p32d8`, `rbm8`, `rbm125`, `tangent`, `cubic32`, `cubic64`, `free` 与历史 3 种子 `MF/B4/A4/B16/A16/A4K32/A16K32` 同台对比 `ref32`（每组 3 次抽样与 3 个种子在路径内先平均，不作伪重复）。
  - **参考替换敏感性（`proxy`）**：同路径下将 `ref32` 依次替换为 `p8d8/rbm8/rbm125/cubic32/cubic64`，检查历史方法排名是否翻转及与同编号 RMS 上界的关系。

#### 模块 C：整云精确 3D 最优传输 `matching_v1`（288 文件，2,160 条求解记录）
- 在**相同布朗噪声与初态**下，用稀疏指派 + 4D KD 树精确最近列定价（无近似 $\varepsilon$，平方代价绝对间隙 $\le 10^{-15}$，最大约化代价缺陷 $\le 2\times 10^{-13}$）计算整云等权经验 $W_2$ 并存档完整置换与对偶势供反向复核：
  - `panel`（240 文件）：`main` 96 案例 $\times$ 2 符号在 32 步（9 方法：含探索性白化三维基 `c5m32`, `c7m32`）+ 嵌套细步长子集（4 方法：`p8d8`, `p32d8`, `rbm128`, `rbm512`）。
  - `archive`（48 文件）：历史 24 案例 $\times$ 2 符号，$N=100{,}000$（5 方法）。

#### 模块 D：固定 $N$ 嵌套时间细化 `refinement_v1`（52 文件 = 26 案例 $\times$ 2 符号）
- 检验固定 $N$、高步数下纯投影偏差与残差权重（`guard`、独立先导 `horizon` 审计 `a8audit/c7audit`、`local`、以及无方差全量力投影诊断 `a8full/c7full`）的数值一致性与偏差：
  - 核心 3 面板（各 6 路径，$N=2048$，步数 $8 \to 1024$，14 方法）：`round`（高斯球）、`broken`（双峰倾斜）、`smooth`（ABC 流 + Plummer 核，$\delta=0.2$）。
  - 尾部 2 面板（各 4 路径，$N=512$，步数 $8 \to 4096$，5 方法）：`tail_round`、`tail_broken`。

---

### 阶段 2：收尾审计、独占计时与 Q4 探索（由本轮补齐脚本并按序自动执行）

1. **四套独立完整性审计与制表**（输出至 `results/fullscale/force_projection/tables/`）：
   - `refinement_report.py`（**新增**）→ `refinement_audit.json` + 汇总/对比/收敛阶 CSV（`refine1` 完成后立即跑）。
   - `bridge_report.py` → `bridge_audit.json` + CSV（`bridgeot1` 完成后立即跑）。
   - `panel_report.py` → `panel_audit.json` + CSV（`panelrefs1`、`panelscore1`、`meshtest1` 全部完成后跑）。
   - `matching_report.py` → `matching_audit.json` + 反向约化代价复核 CSV（`matching1` 完成后跑）。
2. **GPU 空闲后独占计时 `timing.py`（新增）**：
   - 自动检测无其他 `ks_projection` 进程后才运行；使用预热 + CUDA Event 同步测量，排除一次 NVRTC 编译开销，并单独拆分纯计算耗时与 RNG 生成耗时：
     - **空间力方法延迟表**（$N \in \{4096, 16384, 32768, 65536, 131072\}$，$K=32$）：覆盖全部主对照、粒子网格（`cic32/64`, `cubic16..64`）、三维笛卡尔基（`c5m32`, `c7m32`）、残差审计（`a8guard`, `a8audit`, `c7audit`）与全粒子精确 `exact`。
     - **时间积分格式延迟表**（$N \in \{4096, 65536\}$，$K \in \{4, 8, 16, 32, 64\}$）：`split`, `half`, `heun`, `shift`, `sra1`, `bridge0`, `bridge` 与 `exact/p8d8/c7m32/rbm128/cubic32` 组合，记录力调用次数与每粒子正态随机数个数。
3. **Q4 等预算时间积分与高斯卷积核核验 `time_budget_study.py`（新增，GPU 空闲后执行）**：
   - 采用独立于 `time_pilot.csv` 的新路径（$N=4096$，4 参数 $\times$ 2 路径 $\times$ 2 符号 = 16 条轨迹），以 $K=512$ `exact sra1` 为参考（同步校核 $K=256$ 收敛差）。
   - 在**等步数 $K$、等力调用数 $C$、等随机数预算 $R$**（`bridge/shift/sra1` 每步 6 正态 vs. `split/half/heun/bridge0` 每步 3 正态）三条公平轴上对照全部格式，并加入 `gaussian_force.HeatMesh`（高斯卷积核，$\ell = \sqrt{\mu h / 3}$ 对应三维布朗桥平均方差）与标准 `cubic32` 对照，以及 `tilted`/`lorentz` 非高斯流场边界说明。
4. **最终交付（待全部审计完成后）**：
   - 综合 4 套审计 + 独占计时 + Q4 探索，诚实评估 `p8d8` vs. `c7m32` vs. `cubic32/64` vs. `RBM` 与 `bridge` 时间积分的真实帕累托前沿，**保留所有反例**，输出一份 JCP 论文大致框架与可溯源证据索引（不改动 `docs/jcp/manuscript.tex`）。

---

## 四、统计口径与不可逾越的纪律

1. **指标严格隔离**：以下四类距离**绝不混用或直接等价**：(a) 同噪声同编号终点 RMS `path`；(b) 整云同噪声精确 3D $W_2$（`matching_v1`）；(c) 独立噪声 5,000 点精确 $W_2$（`bridge_v1`）；(d) 32 方向投影一维 $W_2$ 加权均方根 `paired`/`cross`。
2. **禁止伪重复**：不将粒子数、投影方向数、正负力方向、重复抽样次数（`draws=3`）或神经网络种子数当作独立样本；区间估计仅作固定网格下的描述性不确定度（`paired_statistics.py` 分层簇自助法）。
3. **绝对禁止修改已锁定代码**：`panel_v1/plan.json`、`panel_v1/scores/design.json`、`panel_v1/mesh/design.json`、`bridge_v1/design.json`、`matching_v1/design.json`、`refinement_v1/design.json` 中记录了 `scripts/ks_projection/` 全部既有核心模块的 SHA256，改动任一字节都会导致后续审计断言失败。
4. **大文件与同步**：`*.npz`、`*.npy`、`*.log`、`*.tmp` 已在 `.gitignore` 排除；实验运行期间切勿盲目 `git add -A`，待全部收口并核查单文件 $< 5\text{ MB}$ 后再按 `CHANGELOG.md` + `scripts/sync.ps1` 同步。
