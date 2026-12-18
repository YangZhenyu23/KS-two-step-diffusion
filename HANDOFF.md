# KS / JCP 交接速读（移交 GPT 接续）

更新于 2026-12-18 12:56 中国时间。本页为交接唯一入口，先在仓库根目录执行下方两条只读校验命令，再按需查阅 [完整框架与证据索引](docs/FORCE_PROJECTION_FRAMEWORK.md)。无需通读旧对话或大体积二进制文件。

```powershell
.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.check_locks
.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.status --detail
```

---

## 一、当前状态总览（全部实验与审计已完成）

- **进程与锁状态**：0 个后台运行进程；**54/54 项锁定脚本与设计清单 SHA256 全部通过**（`check_locks` 零改动）；既有 JCP 稿件 `docs/jcp/manuscript.tex` 及投稿材料**原样保留、未修改**。
- **已完成并审计的 6 大实验包**（详见 [实验矩阵](.research/experiment_matrix.yml) 与 [运行日志](.research/run_log.md)）：
  1. `panel_v1`（216 参考云 / 208 锁定 3D 评分 + 8 二维 `planar` 附加 / 208 网格评分）：锁定 `panel_report 148`（退出码 0）与全量 216 工况独立 CPU 审计 [panel_audit_extended.json](results/fullscale/force_projection/tables/panel_audit_extended.json) 通过（480 条参考轨迹、8,336 次层次边界检验最大违例 `0.0`）。
  2. `matching_v1`（288 任务、2,160 条 65k/100k 整云精确 3D $W_2$ 证书）：[matching_audit.json](results/fullscale/force_projection/tables/matching_audit.json) 通过（149,829,120 点次反向 KD-tree 检验，最大反向对偶间隙 `4.88e-19`）。
  3. `bridge_v1`（192 云、432 文件、8,040 次 5,000 粒子精确 POT）：[bridge_audit.json](results/fullscale/force_projection/tables/bridge_audit.json) 通过（最大对偶间隙 `6.33e-13`，目标误差 `8.05e-16`）。
  4. `refinement_v1`（52 工况、4,896 云、$K \in [32, 4096]$）：[refinement_audit.json](results/fullscale/force_projection/tables/refinement_audit.json) 通过（9,792 次边界检验，指标/相邻差重算误差 `0.0`，最大质心不平衡 `1.42e-14`）。
  5. `timing_v1`（独占空载 RTX 4060 Laptop GPU 计时，空闲 5%、12 W 起测）：[timing_spatial.csv](results/fullscale/force_projection/timing_v1/timing_spatial.csv)（270 行，$N=4\text{k}\text{–}131\text{k}$）与 [timing_temporal.csv](results/fullscale/force_projection/timing_v1/timing_temporal.csv)（308 行，分列计算与 GPU RNG 耗时）。
  6. `time_budget_v1`（Q4 新独立种子 `7950xxxx`/`7960xxxx`，等步/等力调用/等 RNG 预算 + `HeatMesh` + 非高斯反例）：[time_budget_v1/audit.json](results/fullscale/force_projection/time_budget_v1/audit.json)（高斯剪切 2,880 行 + 非高斯反例 160 行，512 步参考收敛 `max_adj_rms = 8.77e-5`）。

> **必须知悉的上游锁定代码缺陷（已无损处理，未篡改任何锁）**：锁定 `score.py` 在 `v148`（二维 `planar`, $z=0$）触发 `AssertionError`（`NaN`），根因是锁定 `field.general_geometry` 在 `z=0` 构造三维 Chebyshev 基且 `reg=0` 导致 `cart3` 的 Gram 矩阵奇异。因此 `status` 中 `score` 显示 `208/216 CHECK` 属正常预期：全部 **208/208 三维工况**已由未修改的锁定 `score.evaluate` 补完并记入 `panel_v1/scores_3d_done.json`；8 个二维 `planar` 工况单列于 `panel_v1/planar_addendum/`（含 9 项有效锁定臂 + 满秩二维诊断 `cart3_2d`），切勿强行修改锁定 `field.py`/`score.py` 或伪造 `scores_done.json`。

---

## 二、Q1–Q4 已审计核心结论（严格分离指标与 $g=\pm 1$）

> 严格禁止混用四类指标：① 同噪声同编号终端 RMS `path`；② 整云 65k/100k 精确 3D $W_2$（`matching_v1`）；③ 独立噪声 5,000 粒子抽样精确 $W_2$（`bridge_v1`）；④ 32 方向投影 1D $W_2$ `paired`/`cross` 与轴向 1D $W_2$ `axial`。严格禁止合并 $g=+1$ 与 $g=-1$。

1. **Q1 空间帕累托前沿（`panel_v1` + `matching_v1` + `timing_v1`）**：
   - **4 项预注册主终点**（`main`, $N=65,536, K=32$, 96 簇/符号）均达成：`p8d8` 相对 `rbm8` 降 `path` **`+96.97%`**（$g=+1$: `0.000411` vs `0.013590`）与 **`+96.84%`**（$g=-1$: `0.000429` vs `0.013590`），相对 `rbm128` 降 **`+87.09%`** 与 **`+86.55%`**；整云精确 3D $W_2$ 中高精度求解器同索引配对已有 98%–100% 精确最优（`w2 = path`）。
   - **关键反转——粒子-网格在 3D 大规模全面压制力投影**：独占空载计时下（$N=65,536, K=32$, `exact` = 48,845.8 ms），孤立双倍网格三次样条 FFT 粒子-网格 `cubic32`（**55.9 ms**, `0.000396/0.000437`）快于 `p8d8`（**93.0 ms**）；`cubic48`（**123.6 ms**, `0.000105/0.000112`）精度高 3.9× 且在 $N=131,072$ 反超速度（148.5 ms vs 174.9 ms）；**`cubic64`（247.7 ms, `0.000071/0.000075`）在全部 11 个三维面板第一**，并在破坏轴对称的 `broken` 工况保持 `0.00053/0.00072`，而 `p8d8` 崩坏至 `0.03652/0.04076`（劣于 `rbm8`）。`c7m32`（652.3 ms @ 65k）慢于 `cubic64` 2.6× 且误差高 4.5×。`p8d8` 仅在轴对称小 $N$（4k）、二维无网格 `planar`，以及相对粗网格 `cubic32` 的长时拉伸（`long`）与轴向低阶矩占优。
2. **Q2 时间加密交叉与自适应权（`refinement_v1` + `panel_refinement`）**：
   - 纯投影在 $K \to \infty$ 卡死在确定性零方差偏置平台（`round` $K=1024$: `p8d8 = 0.00268/0.00288`，被无偏 `rbm128 = 0.00061` 反超）；单步权 `a8local` 仍停滞；视野加权 `a8audit` 恢复 $O(K^{-1/2})$ 并于 $K=4096$ 追平 `rbm32`，但行探针 $D$ 含 $\|P(B_0-F)\|^2$ 正向偏置致 `c7audit` 在 $K=32$ 逊于纯 `c7m32`/`c7guard`，且独占耗时（`a8audit` 254.7 ms、`c7audit` 1,340.5 ms @ 65k）慢于 `cubic64`。
3. **Q3 历史桥接与时空误差主次（`bridge_v1` + `panel_refinement`）**：
   - `bridge_v1`（独立噪声 5k $W_2$）中全部相互作用求解器（`rbm8` 至 `cubic64`）紧贴独立真解下界 `other`（`plus/shear: 0.12758–0.12761` vs `0.12722`；`plus/joint: 0.18887–0.18888` vs `0.18878`；`minus/shear: 0.12050–0.12081` vs `0.12025`；`minus/joint: 0.18457–0.18467` vs `0.18442`），远胜 `free`、`free32_A4` 与 MeanFlow（`0.151–0.309`）；同时证实 5k 抽样噪声底淹没 200× 以上真实整云误差差，用 `p8d8` 替代精确参考云对历史 MeanFlow 排序偏移 $\le 5.1\times 10^{-5}$（0 次翻转）。
   - `panel_refinement`（$N=65,536$，以 128 步为基准）揭示：32 步精确全对求解器的**算子分裂时间误差高达 `0.018674 / 0.018011`**，是 `p8d8` 空间误差的 **45 倍**、`cubic64` 的 **260 倍**——强剪切-扩散时间离散才是 $K=32$ 基准的首要瓶颈。
4. **Q4 布朗桥剪切积分与高斯卷积（`time_budget_v1` + `timing_temporal`）**：
   - 高斯剪切下，基于 Lévy 面积 $A$ 的单阶段条件期望 `bridge` 在**等步、等力调用、等正态随机数三重预算**下全面领先：等 RNG $R=96$ 时，`cubic32 + bridge`（$K=16, C=16$, `0.00130/0.00133`, 含 GPU RNG 约 34.8 ms）比 `cubic32 + split`（$K=32, C=32$, `0.01910/0.01811`, 58.3 ms）降误 **14.7×** 且快 **1.68×**；$N=65,536, K=32$ 下 `bridge` 相对 `split` 仅增 **+15%** 墙钟开销（`sra1` +99%）。
   - 粒子对条件方差高斯卷积 `heat32_pair_za`（$\ell = \sqrt{4\mu h/15}$）在全部 $K=4\text{–}64$ 将 `|dx|` 稳定减半且粗步微胜 `exact`，但对总 `path` 提升温和（$K \ge 16$ 加密至 `heat48` 收益更大）。
   - **明确反例与边界**：① 细步 $K=32$ 下两阶段 `sra1` 的 `|dx|`（`9.7e-6`）小于单阶段滞后力 `bridge`（`1.5e-4`）；② 非高斯剪切（`tilted + lobes`, `lorentz + ball`）下解析高斯桥公式不直接适用，通用 1.5 阶 `sra1` 全面胜出（如 `tilted` $K=16$: `0.00387/0.00399` vs 等调用 `shift` $K=32$ 的 `0.00835/0.00750`）。

---

## 三、已同步至 GitHub 与仅存本地的文件边界

- **已推送分支**：`origin/research/paper-floor-and-design`（含全部代码、文档、`.research/`、全部 4 组实验审计 JSON 与汇总/原始 CSV、独占计时 CSV、Q4 CSV 及旧验证/配对结果，总未压缩约 63 MB，无任何超 20 MB 文件或凭据）。
- **仅存本机（`.gitignore` 排除，不入库）**：`*.npz`、`*.npy` 粒子云缓存、`*.log` 日志、`cloud-archive/` 与本地 `.venv-gpu/`。所有审计表与代码已完整在库，任何缺失的 `.npz` 均可通过锁定清单与随机种子完整复现。

---

## 四、交由 GPT 接续的后续工作建议

1. **最终主线拍板与正文构思**：审阅 [FORCE_PROJECTION_FRAMEWORK.md](docs/FORCE_PROJECTION_FRAMEWORK.md) 第四节推荐的 JCP 主线（**“时空误差分解 + 孤立三次样条粒子-网格与布朗桥/SRA1 剪切-扩散协同积分 + 守恒力投影偏置-方差与度量边界诊断”**），与用户确认是否按此框架推进，切忌将 `p8d8` 单独包装为通用 3D 主求解器，务必完整保留全部 10 条反例与既有文献边界（RBM、Hockney–Eastwood 孤立 FFT PM、Gelbrich 下界、Foster–dos Reis–Strange SRA1/shifted Euler）。
2. **可选补强实验（若审稿防御需要）**：
   - 在 $N=65,536$ 主面板子集上做 **时空联合端到端验证**（`cubic48/64 + bridge` vs `cubic48/64 + split` vs `exact K=128/256`），直接闭合 Q1 与 Q4 的大规模联立误差-墙钟曲线；
   - 视需要补充 `cubic48` 在 `broken`/`long`/`narrow` 面板的单项数值（目前 `cubic32` 与 `cubic64` 已全覆盖，`cubic48` 已覆盖 `main` 与 `timing_v1`）。
3. **图表与论文交付**：基于已审计 CSV（`results/fullscale/force_projection/{tables,timing_v1,time_budget_v1}/`）编写自动化出图/制表脚本；若开始撰写新稿，先与用户确认是新建独立手稿目录还是修订旧稿（当前未修改 `docs/jcp/manuscript.tex`）。
4. **字段与历史决策检索**：字段口径查 [数据字典](.research/data_dictionary.yml)，转向原因查 [决策](.research/decisions.md)，执行计划与重启清单查 [计划](docs/FORCE_PROJECTION_PLAN.md) 与 [运行清单](.research/RESUME.md)。
