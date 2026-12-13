# W2 底噪：文献进度与本仓库的实测

> 回答一个具体问题：**用蒙特卡洛算 W2 时，抽样随机性会给 W2 一个下限。这件事有没有人研究过？研究到哪一步？我们还能做什么？**
>
> 结论先说：**这个方向有成熟的统计文献，但没有人针对粒子型 PDE 替代模型做过**。文献解决的是「偏差」，没有解决「速率」；而 d=3 的渐近常数至今没有解析值，所以底噪**必须测、不能算**。本仓库在已有云上补了六项实测，其中三项改变了现有文档的说法。

---

## 1. 文献：这个问题的正式名字

它不是「蒙特卡洛误差」，统计上叫 **plug-in 估计量的有限样本偏差**（finite-sample bias），近年来在生成模型评测里被叫作 **resolution floor**（分辨率下限）。同一件事的三种叫法：

| 叫法 | 出现场景 |
|---|---|
| finite-sample bias of the plug-in W2 | 统计/最优传输文献 |
| resolution floor / noise floor | 生成模型评测文献 |
| 底噪（本仓库） | `NOISE_FLOOR_ANALYSIS.md` |

核心事实一句话：$W_2(\hat\mu_n,\hat\nu_n)$ 是**有偏**估计，$E\,W_2^2 \ge W_2^2(\mu,\nu)$，等号只在 $n\to\infty$ 取到；即使 $\mu=\nu$，$W_2(\hat\mu_n,\hat\mu_n')>0$。所以「完美模型的分数不是 0」。

### 1.1 三条互相独立的进展线

**(A) 速率：底噪以多快的速度趋于 0**

这里必须先分清两个**不同**的量，文献的速率也完全不同：

| 量 | 含义 | $d=3,\ p=2$ 的速率 |
|---|---|---|
| 单样本 $E\,W_2^2(\hat\mu_n,\mu)$ | 经验测度到真分布 | $n^{-1/2}$（因 $p>d/2$） |
| **两样本 $E\,W_2^2(\hat\mu_n,\hat\nu_n)$** | **两个经验测度之间**，即本题的底噪 | $n^{-2/3}$ |

**两样本那一行才是底噪**。它的依据不是 Fournier–Guillin，而是欧氏匹配理论：

| 文献 | 结论 |
|---|---|
| Ajtai–Komlós–Tusnády (1984) | $d=2$ 时二分匹配代价 $\sim\log n$ |
| Ambrosio–Stra–Trevisan (2019) | $d=2$ 的渐近常数 $1/(2\pi)$ |
| **Goldman–Trevisan (2021)** | $d\ge3$、任意 $p\ge1$：$n^{p/d}E\,W_p^p(\hat\mu_n,\hat\nu_n)\to f^{\rm bi}_\infty(p,d)\in(0,\infty)$ |
| Weed–Bach (2019) | 单样本速率在极小极大意义下已最优 |

代入 $p=2,d=3$：$E\,W_2^2\asymp n^{-2/3}$，即

$$
E\big[W_2(\hat\mu_n,\hat\nu_n)\big]\ \asymp\ n^{-1/3},
\qquad\text{底噪减半需要 }n\text{ 增大 }8\text{ 倍。}
$$

**这个 8 倍是对的**，本仓库的实测也支持（§2.1 拟合指数 −0.29 ~ −0.32，对应 9–11 倍）。但现文档**引用路径错了**：

`NOISE_FLOOR_THEORY.md` §2.2 正确抄下了 Fournier–Guillin 的三分支公式，然后代入 $d=3$ 取 $N^{-2/d}=N^{-2/3}$。这一步不成立——$N^{-p/d}$ 那一支要求 $p<d/2$，而 $p=2>1.5$，$p=2$ 落在第一支 $N^{-1/2}$。那个 $N^{-1/2}$ 是**单样本**的界，本来就不是底噪该用的量。

正确写法：**底噪是两样本匹配量，速率 $n^{-1/3}$ 来自 Goldman–Trevisan / AKT，不是 Fournier–Guillin。** 结论不变，出处必须换。

顺带一个容易踩的坑：$n^{-1/3}$（两样本）比 $n^{-1/4}$（单样本经三角不等式给出的 $W_2$ 上界）**衰减更快**，这不违反三角不等式——三角不等式只给上界，匹配定理给的是下界匹配的真速率。两者不矛盾，但引哪一个必须说清楚。

**(B) 偏差：怎么把底噪从报告值里扣掉**

| 文献 | 做法 | 状态 |
|---|---|---|
| **Papp & Sherlock, arXiv:2203.11627** | 中心化：$U=W_2^2(\bar\mu_n,\nu_n)-W_2^2(\bar\mu_n,\mu_n)$，$L=[W_2(\cdot)-W_2(\cdot)]^2_\pm$ | **最贴近本题的一篇**。2022 首发，2025-04 更新，据作者 2025 学位论文仍在审稿，未见正式期刊版 |
| Genevay et al. (2019)、Feydy et al. (2019) | Sinkhorn divergence 减去自距离项，使 $S_\varepsilon(\beta,\beta)=0$ | 已发表，但测的是 $W_\varepsilon$ 不是 $W_2$ |
| Nietert–Goldfeld–Shao (ICML 2021) | 高斯平滑 $W_p^{(\sigma)}$，经验速率 $n^{-1/2}$，**与维数无关** | 已发表，代价是测的是平滑后的分布 |
| Ramdas–García Trillos–Cuturi (2017) | 把 W2 放进两样本检验框架，用置换检验代替绝对值 | 已发表，是「不要比绝对值」这一建议的来源 |

Papp & Sherlock 的严格结论值得原样记住：

> $U$ 的误差是 $O(n^{-2/d})$，$L$ 以**恰好** $n^{-1/d}$ 的速率逼近 $W_2$（$d\ge5$）。

意思是：**中心化把偏差去掉了，但速率没变**。$n=10^5$、$d=3$ 时 $n^{-1/3}\approx0.046$ 依然在。所以文献的现状是「**能去偏，不能提高分辨率**」。

**(C) 常数：能不能不测、直接算？**

不能。$d=3$ 时二分匹配的渐近常数至今**没有解析表达式**，只有数值估计（Boutet de Monvel & Martin 1998 给出非平方代价的 $\beta_{\rm MBM}^{E}(3)=0.7080\pm0.0002$；平方代价的常数连高精度数值都少见）。一般密度还要乘 $\int f^{1-2/d}$。

**结论：底噪只能实测**。任何「按公式算一个底噪」的做法在 $d=3$ 都没有依据。这一点本仓库的做法是对的。

### 1.2 最新的应用端进展（2026）

| 工作 | 结论 | 可信度 |
|---|---|---|
| **How Many Samples Does a Generative Evaluation Need?**（Zenodo, 2026-12-05） | 提出 floor law、精确置换检验、可检测位移闭式、样本量设计规则。发现：用 2n 真实样本重划分冒充「新样本」时，在名义 5% 水平下最多 **30.5%** 的试验被误判为「不同」 | 预印本，0 引用，未审稿 |
| **PopFloor**（ICLR 2027 投稿） | 单细胞扰动基准里，**收缩到均值的预测会赢过真实样本**；复现的 CPA 在最大筛选中 88.7–92.6% 的扰动上**低于底噪** | 预印本平台，未审稿 |
| **Sample-Optimal Estimation of FID**（arXiv:2610.07114） | 高斯情形下 FID 的偏差是 $\Theta(d^2/n)$；用 U-statistics 式去偏（RTD）可达 $O(d/\varepsilon^2)$ 样本复杂度，且**证明最优** | 预印本，但结论严格、可验证 |

这三条合起来的实践含义只有一句话：**绝对 W2 只能用来报「水平」，不能用来排名次；排名要用配对统计量。**

### 1.3 「有没有人研究过我们这个问题」

- 研究过**一般现象**：有，就是上面 (A)(B)(C)。
- 研究过**同类应用**：有，单细胞（PopFloor）、高能物理（Larkoski 等 2023 明确指出 W2 的估计量有偏，MMD 与 FGD∞ 近似无偏，并建议保留 1-D 边缘 W2）、FID（2026）。
- 研究过**粒子型 PDE 替代模型的 W2 底噪**：**没有找到**。TRIE（2026）用 W2 评随机 PDE 替代模型，但只用它做统计量，没有讨论底噪；FD-Bench 只做协议统一。

**所以这个方向有一个空位：把「分辨率下限 + 配对设计」这套已经被单细胞和 FID 社区验证的方法，落到粒子型 PDE 替代模型上。** 门槛不高，但需要把「条件底噪」和「独立底噪」分开——见 §2.2，这是本仓库已经踩到的坑。

---

## 2. 本仓库的实测

除 §2.7 的第二项（跨进程复现）需要 GPU，其余全部在 CPU 上用 POT 精确 OT 完成，不占 GPU，也不影响正在跑的数据生成。产物在 `results/fullscale/{floor_rate,centered_estimator,ruler_compare,paired_compare,dispersion,reproducibility_sim}/`。§2.2 是 §2.1 的副产品，没有单独脚本。

### 2.1 底噪随样本量的真实速率（`floor_rate_check.py`）

做法：取已存云，从里面抽两批互不相交的 $m$ 个粒子，算 $W_2$。这就是「同一分布两次独立有限抽样」的定义，不需要任何模拟。

| $\sigma,\mu$ | $m{=}500$ | $1000$ | $2000$ | $3000$ | $4000$ | 拟合指数 |
|---:|---:|---:|---:|---:|---:|---:|
| 10, 0.1 | 0.1843 | 0.1552 | 0.1200 | 0.1077 | 0.0951 | **−0.319** |
| 10, 10 | 0.3624 | 0.3086 | 0.2472 | 0.2181 | 0.1978 | **−0.294** |

**三条结论：**

1. 实测指数 −0.29 ~ −0.32，与两样本匹配速率 $n^{-1/3}$（减半需 8×）**吻合**，对应实测的 9–11 倍。所以「加粒子 8 倍才减半」这个数字是**对的**，但它应该引 Goldman–Trevisan / AKT 的匹配定理，而不是 Fournier–Guillin 的 $p<d/2$ 分支（见 §1.1）。`NOISE_FLOOR_THEORY.md` §2.2 的引用路径需要换。
2. **高斯矩部分单独测**（用同一批点拟高斯再抽）指数是 **−0.502**，即 $W_2^2\sim n^{-1}$，与高斯参数速率的理论值**完全一致**。这条是测量管线正确性的自检：如果抽样代码有偏，这条不会这么干净。
3. 高斯矩只占底噪平方的 **5–8%**。**底噪几乎全部来自一、二阶矩以外的高阶结构**，不是「均值协方差没估准」。这直接排除了一类改进方案：把云拟成高斯、用闭式 W2 代替——那会丢掉 92–95% 的真实差异。

### 2.2 两个底噪不能混：条件底噪 vs 独立底噪

现有 `particle_floor_full.json` 里的底噪是用**同一初始云、同一粒子索引**比较的（`reference[idx]` vs `replicate[idx]`），两次模拟共享 $X_0$。本节的抽样底噪则**故意抹掉了这个对应关系**。

| $\sigma,\mu$ | 已存底噪（配对索引、同 $X_0$） | 非配对重抽底噪 | 比值 |
|---:|---:|---:|---:|
| 10, 0.1 | 0.0897 | 0.1077 | **1.20×** |
| 10, 10 | 0.2162 | 0.2181 | 1.01× |

低 $\sigma$ 处差 20%。两者都对，但回答不同的问题：

- $F_{\rm cond}$：同一 $X_0$、不同布朗路径 → **模型真正要打败的量**（模型是 $X_0$ 的确定性函数）。
- $F_{\rm indep}$：$X_0$ 与路径都重抽 → **「再跑一次物理」会得到的分数**。

`floor_anatomy.py` 的注释已经提出过这个疑问，但仓库报告的粒子级底噪用的是 $F_{\rm cond}$。**建议**：主表用 $F_{\rm cond}$（对模型公平），同时报 $F_{\rm indep}$ 作为「物理重复性」的参照，并在图注里写清是哪一个。

### 2.3 中心化估计量在这批云上有效（`centered_estimator_check.py`）

用 Papp & Sherlock 的 $U=W_2^2(\text{ref}_2,\text{model})-W_2^2(\text{ref}_2,\text{ref}_1)$（平方单位），同时给一个**已知完美预测器**做对照：拿参考云的另一个独立子样本当「模型」。

$m=2000$、5 次不相交抽取：

| 单元 | 模型 $U$ | 完美模型 $U$（对照） | $U/\text{sd}_{\rm null}$ |
|---|---:|---:|---:|
| 10, 0.1 | $+0.00029 \pm 0.00087$ | $+0.00082 \pm 0.00040$ | **0.7** |
| 10, 10 | $+0.00458 \pm 0.00098$ | $+0.00023 \pm 0.00315$ | **1.5** |

**这是本次最有价值的结果，也是比现有 1.04 更硬的说法：**

- 在 $m=2000$ 上，两个参数点的模型 $U$ 都**落在完美预测器对照的散布之内**（0.7 和 1.5 个标准差）。也就是说，**在这个样本量下，模型与完美预测器统计上不可区分**。
- 现文档 `METRIC_CORRECTION.md` §4.2 用的 $1/\sqrt2\approx0.71$ 是**启发式**，作者自己也标注了「严格上只能说比值落在 $[0.7,1]$」。上面的对照把这一步换成了**可测的经验零分布**，不必再依赖启发式。

**必须写清的限定**：$m=2000$ 时 $U$ 的标准差本身就有 $4\times10^{-4}\sim4\times10^{-3}$，所以「不可区分」是**在 $m=2000$ 的分辨力下**不可区分，不等于「误差恰为 0」。这也正是 §1.1(B) 说的「去偏不提高速率」。

### 2.4 配对比较白拿 50 倍方差（`paired_comparison_demo.py`）

同一个参考抽签下比较双参数与单参数，差值是 $W_2^2(\text{ref},\text{two})-W_2^2(\text{ref},\text{one})$，底噪在两项里是同一个数，**相减即抵消**。

$m=2000$、6 次抽取：

| 单元 | 配对差的 sd | 非配对差的 sd | 方差比 |
|---|---:|---:|---:|
| 10, 0.1 | 0.0002 | 0.0017 | **98×** |
| 10, 0.1585 | 0.0006 | 0.0016 | **7.5×** |

均值几乎不变（单元一 −0.0089 对 −0.0088；单元二 −0.0076 对 −0.0089，后者在噪声内），**方差降一到两个数量级**。同样的模拟次数，配对设计能分辨的差异小一个量级。这是 §1.2 那条实践建议在本仓库数据上的直接验证，且**零额外成本**。

### 2.5 换尺子：只有 sliced 真正降低了底噪占比（`ruler_floor_compare.py`）

同一批云、同一 $m=2000$、同一次索引抽取，只换度量。`floor%` = 上报的平方距离里底噪占的比例。

| 度量 | 10, 0.1 `floor%` | 10, 10 `floor%` | 单次耗时 |
|---|---:|---:|---:|
| 精确粒子 W2 | 104.5% | 94.9% | 0.7–2.7 s |
| 高斯平滑 $h=0.1\cdot$尺度 | 88.0% | 93.9% | 0.8–2.8 s |
| 高斯平滑 $h=0.3\cdot$尺度 | 99.0% | 96.9% | 0.7–2.5 s |
| 去偏 Sinkhorn $\varepsilon=0.02\cdot$尺度² | 101.1% | 89.2% | 13–36 s |
| 去偏 Sinkhorn $\varepsilon=0.1\cdot$尺度² | 95.7% | 90.8% | 5–22 s |
| **sliced W2（512 方向）** | **54.7%** | **43.6%** | **0.13–0.16 s** |

**结论与预期相反，值得记下来：**

- **高斯平滑没有降低底噪占比**。Nietert 等人的 $n^{-1/2}$ 是「$\sigma$ 固定、$n\to\infty$」的渐近速率；在 $m=2000$ 这个常数主导的区间，平滑反而把真实差异一起抹掉了（$h$ 越大，plug-in 与底噪同步上升）。
- **去偏 Sinkhorn 也没有**，而且慢 5–20 倍。原因是它去的是**熵偏差**，而这里的底噪是**抽样**造成的，不是熵正则造成的。
- **sliced 明显更干净**，且便宜 5–20 倍。但它测的是**不同的量**（$W_2$ 的下界，只对投影方向敏感）。所以它可以当**筛查/高样本量诊断**，不能直接替主表。

### 2.6 模型在 $\mu=10$ 处偏窄 7%（`dispersion_check.py`）

PopFloor 警告的「收缩预测会被底噪奖励」在本题是否成立，可以直接测。

| 单元 | $\mathrm{tr}\,\Sigma_{\rm model}/\mathrm{tr}\,\Sigma_{\rm ref}$ | 同口径零假设（参考云对半） |
|---|---:|---:|
| 10, 0.1 | 0.990 | 0.993 |
| 10, 10 | **0.930** | 1.005 |

$\mu=10$ 处模型云的总方差比参考低 **7%**，远超零假设的 0.5%。**这部分是对模型的利好偏差**：越窄越容易贴近参考云的「骨架」，$W_2$ 会偏低。

这条不影响双参数 vs 单参数的方向（两者用的是同一个模型族），但**影响「已达物理极限」这句话的强度**——在 $\mu=10$ 处，至少有一部分优势来自欠扩散，而不是来自更好的分布匹配。建议把 `trace ratio` 作为固定报告项。

### 2.7 同种子重跑逐位复现，但文件 sha256 每次都会变（`simulation_reproducibility_check.py`）

底噪的定义依赖「独立抽样」。如果「重跑同一格」其实是逐位复现，那它**不能**当底噪的复制；如果它是独立抽样，那 `noise_seed` 就没控制住任何东西。两种情形都必须查清。

$n=20000$、$(\sigma,\mu)=(10,10)$、同一 `noise_seed`：

| 检验 | 结果 |
|---|---|
| 同一进程内连跑两次 | 数组**逐位相同**，$\max\lvert\Delta\rvert = 0$ |
| 两次运行之间的 $W_2$ | **0.00000** |
| 与「不同种子」一次运行之间的 $W_2$ | 0.24019 |
| **两个独立进程各跑一次** | sha256 **完全相同**（`0d17113376786c9d…`） |

**结论一：仿真逐位确定，跨进程也是。** 同种子重跑得到的是副本，不是新样本。所以底噪复制**必须**换 `noise_seed`（或换初值云）。`NOISE_FLOOR_ANALYSIS.md` §3.3 用独立初值和独立噪声种子的做法是对的；若图省事用同种子重跑，底噪会被测成 0。

**结论二（重要）：这次重生成的 48 格应等于丢失前的原始云。** 逐位确定性意味着「同一初值云 + 同一 `noise_seed` + 同一 torch 与设备 → 同一数组」。清单里 `initial_sha256` 与每格的 `noise_seed` 都保留着，本轮重跑用的正是这两个值。所以在环境不变的前提下，之前基于原始云计算并已入库的指标（`particle_metric/`、`optimal_budget_ablation/`、`floor_anatomy/` 等）**无需重算**。

必须写清的限定：这条**没有**被直接验证，因为旧数组已随那次误删丢失，无从逐位对比。它依赖的假设是「torch 版本、GPU 型号、驱动未变」。实测环境是 torch 2.8.0+cu129；若换机或升级，该假设失效，应重算全部指标。

**结论三：清单里的文件 sha256 不能用来判断复现性。** 直接检验（取一个已存 npz，只改 `meta` 里的 `seconds` 再重新序列化）：

| 序列化输入 | sha256 是否相同 |
|---|---|
| 同一份 meta，连做两次 | **相同** |
| 只把 `seconds` 加 1.0 | **不同** |

原因在 `fullscale/generate.py`：`meta` 里写了墙上时钟 `seconds: round(seconds, 4)`，而清单的 sha 是对**整个 npz 文件**算的。于是数组逐位不变、文件每次不同。本轮 48 格文件 sha 与旧清单不同，**既不能推断云变了，也不能推断云没变**。

**建议**：清单里另存一个**只对数组算的** sha（如 `sha256(reference.astype(np.float32).tobytes())`，外加 `initial` 与 `source`），与文件 sha 并列。文件 sha 查传输损坏，数组 sha 查复现性。改动只有几行，但它决定以后还能不能回答「这一格重跑过没有」。

**本轮已改**（`fullscale/generate.py`）：

- 新增 `array_sha256()`，只对坐标算 digest；
- 清单记录新增 `reference_sha256`；
- 断点续跑改用 `is_cached()`：有 `reference_sha256` 就比对数组，没有则退回「文件大小 + 文件 sha」的旧逻辑，所以旧清单仍然可用。

改了之后，重跑同一格不会因为墙上时钟变化而被判定为「内容不一致」，也就不会陷入「每次都重算」的循环。三项自测（旧记录、带数组 digest 的记录、被篡改的 digest）分别返回 真 / 真 / 假。

**一个环境事实**：本轮数据生成第一次跑到 38/200 时因 `CUDA error: unknown error` 中断，之后从第 38 格续跑成功。这说明中断本身不影响已完成格；但它也说明**同一份代码在不同时刻可能得到不同的硬件状态**，所以「逐位复现」这条结论应理解为「在相同 torch 版本、相同 GPU、相同驱动下成立」，跨环境仍应重算。


---

## 3. 建议的改进方案（按性价比排序）

| # | 方案 | 预期收益 | 成本 | 是否已经有证据 |
|---|---|---|---|---|
| 1 | **排名一律用配对统计量**，绝对值只报水平 | 方差降 7–98×，免费 | 改评测脚本，无重跑 | ✅ §2.4 |
| 2 | **把底噪报成「测得的下限 + 完美预测器对照」**，替掉 $1/\sqrt2$ 启发式 | 结论从「比值 1.04」升级为「与完美预测器不可区分」 | 已有脚本 | ✅ §2.3 |
| 3 | **区分 $F_{\rm cond}$ / $F_{\rm indep}$**，主表用前者、附注报后者 | 低 $\sigma$ 处修正 20% | 改文档与一张表 | ✅ §2.2 |
| 4 | **固定报告 dispersion ratio**（痕迹/方差比） | 识别欠扩散带来的利好偏差 | 几行代码 | ✅ §2.6 |
| 5 | **sliced W2 作高样本量筛查**（$m=10^4$ 级别） | 便宜 5–20×，底噪占比降到 ~45% | 加一列诊断 | ✅ §2.5 |
| 6 | **置换检验**判断「模型是否可与参考区分」 | 给出 $p$ 值，不依赖底噪估计 | 中等，需实现 | 文献有（§1.1B），本仓库未做 |
| 7 | **加粒子数** $N$ | 底噪减半需 $N$ 增大 8×（$n^{-1/3}$），内存与时间平方级增长 | 极贵 | 不建议单独做 |
| 8 | **改度量到高斯平滑 / Sinkhorn** | 理论上 $n^{-1/2}$，无维数灾难 | 便宜但慢 | ❌ §2.5 实测未改善 |
| 9 | **清单另存数组级 sha256**，与文件 sha 分开 | 才能用 sha 验证「重跑得到同一个云」 | 几行代码 | ✅ §2.7 |

**要放弃的三条**（本来很有吸引力）：

- **「拟高斯 + 闭式 W2」**：丢掉 92–95% 的真实差异（§2.1）。
- **「加箱数」**：已由 `METRIC_CORRECTION.md` 证明 94% 底噪是量化伪影，加箱只改伪影不改物理。
- **「靠理论公式算底噪」**：$d=3$ 的常数无解析值（§1.1C）。

**一个不能省的前提**：任何底噪复制都必须换 `noise_seed`。仿真同种子逐位复现（§2.7），拿同种子重跑当复制会把底噪测成 0。另外，`fullscale/generate.py` 目前把墙上时钟写进 npz 的 `meta`，所以清单里的文件 sha256 **每次重跑都会变**，不能用它判断复现性。

### 3.1 如果要写成论文的一节

建议结构：

1. 把 plug-in W2 报成 $(\widehat{W_2},\ U,\ \text{null\ distribution})$ 三元组，而不是一个数；
2. 排名用配对差值 + 置换检验；
3. 用 dispersion ratio 排除欠扩散；
4. 明确声明 $m$，并说明绝对值跨 $m$ 不可比（`SUBSAMPLE_SCALING.md` 已量化 1.45 倍）；
5. 引用 Papp & Sherlock 而不是 Fournier–Guillin 来支持「偏差可去、速率不可去」。

这样这一节就有独立的方法学贡献：**把分辨率下限 + 配对设计 + 欠扩散诊断这套方法，第一次落到粒子型 PDE 替代模型上**。

---

## 4. 需要改的现有文档

| 文件 | 问题 | 建议 |
|---|---|---|
| `NOISE_FLOOR_THEORY.md` §2.2–2.3 | 抄下 Fournier–Guillin 三分支后代入 $d=3$ 取 $N^{-2/d}$，但 $p=2>d/2=1.5$ 不在该分支；且底噪是**两样本**量，本来就不该用单样本界 | 换成两样本匹配定理（AKT / Ambrosio–Stra–Trevisan / Goldman–Trevisan），$E\,W_2^2\asymp n^{-2/3}$。速率数字不变，出处要换 |
| `NOISE_FLOOR_ANALYSIS.md` §2.3 | 同上引用路径；「8 倍减半」结论正确但依据写错 | 保留 8×，改引匹配定理；可补 §2.1 的实测指数 −0.29~−0.32 作支持 |
| `METRIC_CORRECTION.md` §4.2 | 用 $1/\sqrt2$ 启发式说明比值下限，作者已注明只是启发式 | 保留启发式，补上完美预测器对照（§2.3）作为经验版本 |
| `results/fullscale/particle_metric/*.json` 的说明 | 未声明底噪是 $F_{\rm cond}$（配对索引、共享 $X_0$） | 标注口径，并附 $F_{\rm indep}$（低 $\sigma$ 处高 1.20×） |

数字一律以本文件的 §2 为准，跨 $m$ 的绝对值不可比。

---

## 5. 复现

```powershell
# 底噪随 m 的速率 + 高斯矩分解（约 3 分钟）
.\.venv-analysis\Scripts\python.exe scripts\floor_rate_check.py

# 中心化估计量与完美预测器对照（约 2 分钟）
.\.venv-analysis\Scripts\python.exe scripts\centered_estimator_check.py --subsample 2000 --draws 5

# 配对 vs 非配对（约 3 分钟）
.\.venv-analysis\Scripts\python.exe scripts\paired_comparison_demo.py --subsample 2000 --draws 6 --max-cells 2

# 四种尺子的底噪占比（约 11 分钟，Sinkhorn 慢）
.\.venv-analysis\Scripts\python.exe scripts\ruler_floor_compare.py --subsample 2000 --draws 3

# 欠扩散诊断（约 30 秒）
.\.venv-analysis\Scripts\python.exe scripts\dispersion_check.py
```

全部只用 CPU 与已存云，不训练、不模拟、不占 GPU。

---

## 6. 参考文献

- Fournier, N., Guillin, A. *On the rate of convergence in Wasserstein distance of the empirical measure.* PTRF **162** (2015).
- Fournier, N. *Convergence of the empirical measure in expected Wasserstein distance: non-asymptotic explicit bounds in $\mathbb{R}^d$.* arXiv:2209.00923 (2023). — 分支条件与显式常数
- Weed, J., Bach, F. *Sharp asymptotic and finite-sample rates of convergence of empirical measures in Wasserstein distance.* Bernoulli **25** (2019).
- Ambrosio, L., Stra, F., Trevisan, D. *A PDE approach to a 2-dimensional matching problem.* PTRF (2019).
- Goldman, M., Trevisan, D. *Convergence of asymptotic costs for random Euclidean matching problems.* Probab. Math. Phys. **2** (2021). — $d\ge3$ 极限存在
- Boutet de Monvel, J., Martin, O. C. *Comparing mean field and Euclidean matching problems.* Eur. Phys. J. B **6** (1998). — $d=3$ 常数只有数值
- **Papp, T. P., Sherlock, C. *Centered plug-in estimation of Wasserstein distances.* arXiv:2203.11627.** — 中心化 $U/L$
- Genevay, A., Chizat, L., Bach, F., Cuturi, M., Peyré, G. *Sample complexity of Sinkhorn divergences.* AISTATS (2019).
- Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S., Trouvé, A., Peyré, G. *Interpolating between optimal transport and MMD using Sinkhorn divergences.* AISTATS (2019).
- Nietert, S., Goldfeld, Z., Shao, S. *Smooth $p$-Wasserstein distance: structure, empirical approximation, and statistical applications.* ICML (2021).
- Ramdas, A., García Trillos, N., Cuturi, M. *On Wasserstein two-sample testing and related families of nonparametric tests.* Entropy **19** (2017).
- Chen, Z., Li, J., Tian, K., Zhu, Y. *Sample-optimal estimation of the Fréchet Inception Distance.* arXiv:2610.07114 (2026).
- *How Many Samples Does a Generative Evaluation Need? Resolution Floors, Exact Tests and the Design of Wasserstein Comparisons.* Zenodo 24861929 (2026-12-05, 预印本).
- *PopFloor: Split-half diagnostics for finite-sample Wasserstein bias in single-cell perturbation benchmarks.* (预印本, 2026).
- Larkoski, A. J., Melnitchouk, A., et al. *Evaluating generative models in high energy physics.* PRD **107** (2023). — W2 有偏、MMD/FGD∞ 近似无偏
- TRIE: *An evaluation framework for stochastic PDE surrogates.* arXiv:2607.00196 (2026). — 用 W2 评替代模型但不讨论底噪
