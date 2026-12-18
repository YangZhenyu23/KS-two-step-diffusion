# 问题闭环与移交 GPT 待决事项

## 已由审计数据回答的 Q1–Q4（详见 `docs/FORCE_PROJECTION_FRAMEWORK.md`）

1. **Q1（已答）**：`p8d8` 虽在 `main` 压倒性击败 `rbm8/128/512`（4 项主终点全过），但在独占 GPU 计时与全 11 组 3D 面板上，孤立双倍网格三次样条 FFT 粒子-网格（`cubic32/48/64`）在大规模（$N \ge 32,768$）全面压制 `p8d8` 与 `c7m32`，且在破缺对称（`broken`）稳健。证据：`tables/panel_{means,contrasts}.csv`, `tables/matching_means.csv`, `timing_v1/timing_spatial.csv`。
2. **Q2（已答）**：破缺对称（`broken`）使 `p8d8` 立即失效（`0.0365/0.0408`），时间步加密使纯投影卡死在零方差偏置平台并被无偏 RBM 反超；视野加权 `a8audit` 可恢复 $O(K^{-1/2})$，但行探针正偏置令 `c7audit` 在中等 $K$ 退化且延迟慢于 `cubic64`。证据：`tables/refinement_{means,contrasts,rates}.csv`, `timing_v1/timing_spatial.csv`。
3. **Q3（已答）**：独立噪声 5,000 粒子 $W_2$ 抽样底完全淹没 `rbm8` 至 `cubic64` 间 >200× 的真实整云误差差；用 `p8d8` 替代精确参考云对历史 MeanFlow 排序最大偏移 $\le 5.1\times 10^{-5}$（0 次翻转）。同时 `panel_refinement` 证实 $K=32$ 分裂时间误差（`0.0187`）远超空间误差。证据：`tables/bridge_{means,replacement,ranks}.csv`, `tables/panel_refinement.csv`。
4. **Q4（已答）**：高斯剪切下 `bridge` 在等步、等力调用、等正态随机数三重预算与独占耗时（+15%）下全面优于 `split`/`half`/`heun`/`shift`/`sra1`/`bridge0`；`HeatMesh`（$\ell = \sqrt{4\mu h/15}$）稳定减半 `|dx|` 但总 `path` 收益温和；非高斯剪切（`tilted`, `lorentz`）必须切回 `sra1`，细步 `|dx|` 亦以 `sra1` 更低。证据：`time_budget_v1/summary_by_{steps,calls,rng}.csv`, `time_budget_v1/nongauss_summary.csv`, `timing_v1/timing_temporal.csv`。

## 留给 GPT 与用户确认的后续待决项

1. 是否正式采纳“时空误差分解 + 孤立三次样条粒子-网格与布朗桥/SRA1 协同积分 + 守恒力投影边界诊断”作为新 JCP 稿主线。
2. 是否需要在 $N=65,536$ 规模补跑一组端到端时空联合测试（`cubic48/64 + bridge` vs `cubic48/64 + split` 对标细步 `exact`），以直接闭合大规模时空误差-墙钟帕累托图。
3. 新稿撰写路径（新建独立目录 vs 修订旧稿）及自动化出图/制表脚本落地。
