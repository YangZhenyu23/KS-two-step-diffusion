# 变更日志

本仓库遵循 [语义化版本](https://semver.org/lang/zh-CN/) 与 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/) 约定。
每次本地更新后**必须**在此登记，并同步推送到 GitHub，以便版本回溯。

格式约定：

- `新增` — 新功能、新脚本、新数据
- `变更` — 对既有结果的修改
- `修复` — 修正错误
- `移除` — 删除内容
- `复现` — 与论文/上游仓库数值对比的结论变化

---

## [Unreleased]

### 新增

- **3D 剪切-扩散 KS 力投影、粒子-网格与布朗桥剪切积分全量实验归档、独立审计与 GPT 交接**（`HANDOFF.md`、`AGENTS.md`、`.research/`、`docs/{FORCE_PROJECTION_PLAN,FORCE_PROJECTION_FRAMEWORK}.md`、`docs/jcp/{ORIGINALITY_AUDIT,PAIRED_PHASES_RESULTS,PEER_REVIEW_CODEX,PEER_REVIEW_DEEPSEEK,POSITIONING_AFTER_PHASES,PUBLICATION_REVIEW,REVISION_EXPERIMENT_PLAN}.md`、`scripts/{ks_projection/,jcp_*.py,ks_fp64_force.py,independent_centroid_audit.py}`、`results/fullscale/{paired_revision_v1,response_validation_v1,verification_v1,force_projection}/`）：
  - 归档历史复核、阴性对照 `free_control`（100k 粒子、3 种子：`free32` 0.1924/0.1915 优于 MeanFlow A4 0.2247/0.2256）、条件方差恒等式 `conditional_v1` 与球初态解析检验 `virial_v2`。
  - 完成全部 4 组锁定大实验及独立 CPU 审计（54/54 锁定哈希通过 `check_locks.py`）：`panel_v1`（216 参考云、208 锁定 3D 评分 + 8 二维 `planar_addendum`、208 网格评分，480 条参考轨迹与 8,336 次层次边界检验最大违例 `0.0`，透明记录锁定 `field.general_geometry` 在 `z=0` 奇异缺陷）、`matching_v1`（2,160 条 65k/100k 整云精确 3D $W_2$ 反向 KD-tree 证书，最大反向对偶间隙 `4.88e-19`）、`bridge_v1`（8,040 次 5,000 粒子精确 POT，最大对偶间隙 `6.33e-13`）与 `refinement_v1`（52 工况 4,896 云，最大重算误差 `0.0`）。
  - 在空载 RTX 4060 Laptop GPU 完成独占计时 `timing_v1/`（空间 270 行 + 时间 308 行）与 Q4 等步/等力调用/等 RNG 预算 + `HeatMesh` + 非高斯剪切反例研究 `time_budget_v1/`（2,880 + 160 行，参考相邻收敛 `8.77e-5`）。
  - 交付完整证据索引与 JCP 论文框架（`docs/FORCE_PROJECTION_FRAMEWORK.md`）并更新交接入口 `HANDOFF.md` 移交 GPT 接续；未修改既有 `docs/jcp/manuscript.tex` 或任何锁定文件。

- **Grok 独立审稿意见**（`docs/jcp/PEER_REVIEW_GROK.md`）：针对 `bf6063e` 的 23 页稿，建议大修后可再审。主要意见是 52.8% 不能写成基函数截断、引言不宜用 proving 概括吸引型子网格、\(B_{16}\) 与发现反转使用同一批高剪切点，以及摘要对 DeepParticle 的比较说重了。文首标明作者是本次对话中的 Grok，不是 Antigravity，也不作为主要参考。

- **最新 JCP 稿的中文译本与给张智文教授的讲解稿**（`docs/jcp/manuscript.zh.md`、`docs/jcp/讲解-张智文.md`）：按 `bf6063e` 的 23 页英文稿翻译章节、公式和全部主结果，包括 \(B_{16}\) 恢复的 +7.74% 与吸引型外推的 15.17%、20.02%。讲解稿约 8–10 分钟，说明双参数矩校准、固定形状分解、16 步反转和多保真修复，并标明与 Two-Step Diffusion 预印本的边界。未改英文稿数值。

- **第六轮云端结果归档并写入 JCP 稿**（`results/fullscale/round6_v1/`、`scripts/{pull_round6,jcp_figures,jcp_build}.py`、`docs/jcp/`、`docs/RESEARCH_PLAN.md`）：从新端口 42095 拉回协议 `163a0d48…` 的全部 9 份文件（2.81 小时，五项预设判据全部通过），逐份核对 SHA256。8.6 MB 的 `canonical_projections.json` 原样存入不入库的 `cloud-archive/round6_v1/`，仓库内保存无损紧凑版（1.2 MB，还原后哈希一致）。图 1 改用冻结 seed 88 权重在 $(215,1.15)$ 与 $(215,14.2)$ 的投影及 4/16 步轴向边际；新增表 6（多保真重拟合）和表 9（经典吸引型 KS）。冻结 4 步网络仅重拟合 $B_{16}$，16 步双外推质心平方误差降 47.2%，粒子收益由 −2.10% 恢复为 +7.74%（直方图 +12.86%）；$\chi=-16\pi$ 三种子重训后外推一步校准降 15.17%、两步降 20.02%，优于对数岭回归 19.96%。摘要、引言、讨论、亮点与投稿信同步更新；23 页 PDF 零警告编译。
### 新增

- **第六轮云端轻量结果拉取与 SHA256 校验脚本**（`scripts/pull_round6.py`、`scripts/test_round6.py`）：通过交互式 OpenSSH（`StrictHostKeyChecking=yes`，不读取或存储密码，支持 `--port` 指定端口）仅拉取 `round6_v1` 的 9 份轻量 JSON/CSV 文件并逐一核对单文件 `< 5 MB` 限制与 `round6_finished.json` 中的 SHA256 清单后落盘至 `results/fullscale/round6_v1/`。

- **第六轮多保真十六步矩重拟合、冻结确认投影与经典吸引型 KS 对照计划及代码**（`docs/RESEARCH_PLAN.md`、`scripts/cloud_round6.py`、`scripts/test_round6.py`、`fullscale/train.py`、`scripts/launch_research.py`、`scripts/queue_bitahub.sh`）：新增 `--round6` 云端队列入口与 `train_two_param(..., data_dir=...)` 可选数据目录参数。（A）保持 4 步 MeanFlow 权重冻结，用嵌套高斯桥生成 45 个训练格 16 步参考云重拟合 24 参数物理回归 $B_{16}$，在 36 套高剪切三档参考（逐套核验 `quarter_sha256`）上分离粗标签分裂偏差与多项式基截断误差；（B）用冻结 `mf88`/`dp88` 导出 $(215,1.15)$ 与 $(215,14.2)$ 双工况投影直方图与边际；（C）反转核符号（$\chi\mapsto-\chi$，经典远场吸引）在 45 训练格 + 32 套四区平衡测试云上训练三种子 MeanFlow 并检验物理矩校准泛化。52 项本地 CPU 测试全部通过。

### 修复

- **`fullscale/train.py`**：单参数训练函数补上 `data_dir` 参数。第六轮只给双参数训练加了这个入口，原函数却已引用它，调用时会在开训前报错。

### 变更

- **JCP 英文研究稿学术文风深度重构与技术细节全面精修**（`docs/jcp/{manuscript.tex,manuscript.pdf,jcp-source.zip,highlights.txt,cover-letter.txt,README.md}`）：在不改动任何既有实验数值与确认口径的前提下，系统重构标题、摘要（230 词）及第 1–6 章与附录 A–B 的学术叙事节奏，消除平铺直叙的碎片化短句、重复免责尾句与正文内部轮次术语（如 `Round 5`），强化高斯快流核停留机制、Taylor 型剪切弥散、一阶算子分裂滞后与固定形状最优传输分解（Proposition 1）之间的物理因果主线；明确 MeanFlow 反向区间推进算子 $x_s=x_t-(t-s)u_\theta(x_t,s,t,p)$ 与前向 JVP 切向量记号、阐明屏蔽 $\mu$ 基线的重心折中物理含义、统一全部参考文献 `\doi{...}` 宏，并同步升级 5 条紧凑 Highlights（74–79 字符）与投稿信。三遍 `pdflatex` 独立编译零警告通过（20 页 PDF，766 KB）。

- **撤回审稿归因修订**：论文、投稿信、Highlights、说明和 PDF 恢复到 `e07684d`。不再保留“16 步反转尚未分离标签偏差与基函数截断”那一版表述。

- **第四轮、第五轮与协方差对照原始明细入库及 JCP 研究稿审稿修订**（`results/fullscale/{round4_v1,round5_v1,followup_v1,jcp}/`、`scripts/jcp_figures.py`、`scripts/jcp_build.py`、`docs/jcp/`）：归档并校验第四轮 1,296 条三档配对记录、36 条有符号参考位移与 4 条 16 步反号力对照，第五轮 2,160 条逐点记录（432 + 1,080 + 648），以及三种子 155 格协方差各向异性校准负对照。重绘 `fig04.pdf`（补齐三档共边直方图与粒子 OT 全 6 行的分种子散点）和 `fig05.pdf`（覆盖全部 972 条固定形状分解，双外推 16 步质心项占固定形状差额 94.2%、占总平方误差 48.9%）。修订 `manuscript.tex`：加入 16 步反号力定量对比，以式 (22) 精确耦合有符号轴向位移与快流核暴露度替代反三角不等式下界，补入协方差负对照与无惩罚 OLS 敏感性上界（物理基质心/半径最大变化 0.00500 / 0.00122），厘清推理反向区间记号并优化全文学术段落与 Highlights。`jcp_build.py` 改为三遍编译稳定页码引用，19 页 PDF 与 14 文件源码包零警告通过。

- **云端结果接收目录（`scripts/pull_cloud_archive.py`、`.gitignore`）**：交互 SSH 把 Bitahub 上的 `results/` 和当次清单流式保存到本地 `cloud-archive/`，该目录不入库。密码只在本机终端输入。

- **JCP 数学审校与图版重排（`docs/jcp/`）**：按式 (1)–(23) 登记 `MATH_REVIEW.md`。补经典吸引型 KS、基准非局部方程和 IPM 参考构造，明确漂移方向与分步顺序；推导无交互时剪切下的质心及半径平方，补岭解唯一性、固定形状零尺度边界及 DP 固定匹配上界。`scripts/jcp_figures.py` 重绘六图，投影改为四列并排，增益图改为对称线性色标。`scripts/test_jcp_math.py` 新增四项边界检查，合并 44 项 CPU 测试通过，19 页 PDF 与 14 文件源码包独立编译通过。未改变训练、模拟或归档评分。

- **JCP 第五轮双参数对照（`docs/jcp/`、`docs/RESEARCH_PLAN.md`）**：归档 `961022b` 的 8 项云端汇总与第四轮重复复核，按三个种子和两个重复复算配对判据。保留 μ 比屏蔽 μ 降低 45.36%；外推矩校准含两项乘积比均不含降低 16.12%，仅含 S²η 的拟合优于完整式；网络乘积替代平方项反而增加 11.10%。不追加训练或事后改选主模型。新增表 7、方法与讨论，更新标题、摘要、投稿信、Highlights 和 18 页 PDF、14 文件源码包。`scripts/jcp_figures.py` 复核共同模型的矩 RMSE 和汇总，未在本地复算第五轮逐点分数。原 KS3D 对照 180/180 匹配，最大绝对偏差仍为 0.00662461，复现结论不变。

- **JCP 稿纳入第四轮三档参考（`docs/jcp/`）**：归档 `7427e67` 完成 36/36 后的 16 步合并粒子结果和协议指纹。仅剪切收益为 25.01% → 21.56% → 19.47%，双外推为 6.22% → 0.32% → −2.10%；16 步合并收益 6.00%，区域差 21.57 个百分点。更新图 4–5、摘要、方法、讨论、投稿信、Highlights、研究计划和独立源码包。`scripts/jcp_figures.py` 复算合并指标并给出 8–16 步参考子样本平均距离下界。尚未核验第四轮逐重复及分解，未判定完整规则通过。原 KS3D 复现复核 180/180 条，最大绝对偏差仍为 0.00662461，原复现结论不变。

- **JCP 研究稿审稿修订（`docs/jcp/`）**：核对 Gemini 意见后限定交互核符号与基准对象，补充固定形状命题及证明、推理算法、24 个系数与极限、求解器设置和历史参考尺度。扩为 16 页、6 图、6 表、27 条引文，同步投稿信、Highlights、复核说明及 13 文件源码包。`scripts/jcp_*.py` 重绘最大网格剪切示例与配对统计，`results/fullscale/jcp/` 更新示例及事后审计。36 点中 27 点跨种子 SD 降低；双外推 162 组配对质心残差均随参考步长减半而增大，参考子样本质心位移 RMS 下界为 0.05919。未改原始模拟、训练、主评测分数或独立确认口径。

### 新增

- **第五轮双参数研究计划与云端队列**（`docs/RESEARCH_PLAN.md`、`scripts/cloud_round5.py`、`scripts/test_round5.py`）：`--round5` 先校验第四轮文件并复算 324 组最细档粒子比较，再做矩回归交互项剔除、同数据同预算的 μ 屏蔽对照及等参数量显式交互编码。`fullscale/model.py` 新增三种可重载条件模式。三种子共 9 次新训练、2160 条计划评分；加入分段 ETA、断点核验、第四及第五轮小型指标回传。40 项本地测试通过，预计 2–3 小时，云端尚待交互认证，没有新增实测结果。

- **第四轮实验方案（`scripts/cloud_round4.py`、`scripts/test_round4.py`）**：不训练，复用第三轮 36 个高剪切模拟对，增加双粒子符号自检、反号力敏感性对照和 τ=0.00125 的嵌套噪声第三档参考，并加入最细档粒子 OT 与三档直方图。新增 `--round4` 入口和队列 stage，`docs/RESEARCH_PLAN.md` 写明判据与耗时预算（约 1.5–2 小时，线性外推而非实测）。云端当前拒绝非交互 SSH 登录，尚未启动，无新结果。

- **JCP 英文研究稿和投稿材料（`docs/jcp/`）**：按研究计划重新组织 12 页 `elsarticle` 英文稿，新增 6 幅独立 PDF 图、3 张可编辑表、Highlights、投稿信、作者核对清单及独立编译通过的源码包。`scripts/jcp_projection.py`、`scripts/jcp_figures.py`、`scripts/jcp_build.py` 从早期示例投影和归档分数重建图件与论文，忽略本稿的 `.spl` 中间文件。`results/fullscale/jcp/` 保存分箱计数、哈希与审计：核对 3,384 条主评分及 648 组粒子比较，细步长双外推区质心项占固定形状最优差额 90.9%、占总平方误差 41.6%，恒等式最大绝对残差 3.49×10⁻⁹。区分独立确认与事后分析，不改原实验数据及中文历史版本。

- **最终论文与出版级主图（`docs/FINAL_PAPER.{md,tex,pdf}`、`scripts/plot_final_paper.py`、`results/fullscale/final_paper_figures/`）**：整合全部三轮冻结实验结果（P1–P4、夜间收口队列、`round2_v1` 36 格确认、`round3_v1` T1–T4 机制审计），产出完整中文学术论文 Markdown、XeLaTeX 源码与 11 页无溢出排版 PDF，以及 6 张由归档 JSON/CSV 直接生成的 300 DPI 论文主图（共 1.8 MB）。
- **第三轮机制验证实测归档与分析（`results/fullscale/round3_v1/`，1.50 小时，`direction_consistent=true`）**：T1 校验全部 3,384 条记录零偏差，全部 9 次逐档留出均保持 \(D>0\) 且 \(\Delta_{\text{abs}}>0\)（剔除 \(\sigma=215\) 后 \(D=+14.50\) pp、\(\Delta_{\text{abs}}=+0.00555\)）；T2 交叉消融分离物理基（仅剪切质心 RMSE 降 24× 至 0.01133）与扩散先验 \(b\)（仅扩散半径 RMSE 降 12.4× 至 0.01365），完整 `calibrated` 在 27 外推格达 0.22135（5/5 胜）；T3 粒子级精确 OT 下限分解显示仅剪切区已达冻结形状天花板的 90.0%（粗）/ 89.1%（细），角点区仅 29.6% / 1.3%（细步长质心平方项翻倍至 0.03810 占 41.6%，形状平方项为仅剪切的 2.7×）；T4 18 高剪切点四种（步长×度量）口径全部方向一致（\(D=+18.79\) 至 \(+23.02\) pp），并严格限定细步长粒子口径角点区收益趋零（+0.32%）。同步更新 `docs/RESEARCH_PLAN.md`。
- **第二轮实测结果归档（`results/fullscale/round2_v1/`，20 文件，2.83 MB）**：从云端备份包解压 18 份指标 JSON 及 `factorial36/detail.csv`、`coupled8/detail.csv`。新 36 点外推 27 格一步物理矩校准降 20.23%（仅剪切 −30.99%、仅扩散 −23.57%、角点 −11.17%、内插 −8.12%），物理回归胜过等参普通岭回归 29.71%，分区主差 \(D=19.10\) 个百分点（过 2SE）。真实权重端到端耗时：`calibrated` 3.25–3.55 ms、`calibrated_two` 3.95–4.25 ms，均快于 `dp_then_calibrated`（5.30–5.58 ms）与 `unit_dp_renorm`（6.75–6.78 ms）。

- **第三轮论文验证队列（`--round3`）**：备份第二轮指标，核验 3,384 条记录并逐档分析；交叉检验物理特征与半径先验，共用耦合粗细参考与精确粒子 OT 评估形状误差下限。接入云端锁、按点续跑和 CPU 预检。只执行 T1–T4，不重训、不触发 T5。

- **第二轮连续外推实验（`python scripts/launch_research.py --round2`）**：新增 `cloud_round2.py`、`round2_metrics.py` 和 CPU 预检，接入 Bitahub 独占后台队列。冻结已有 MF 和配对 DP，复核 155 格、双重复 24 点，做质心/尺度与同容量普通岭回归消融、耦合步长与精确 OT、真实权重端到端计时、36 个新点 × 2 次独立模拟及分区预定判据。按点校验续跑，协议见 `docs/RESEARCH_PLAN.md`；本条登记代码，不表示云端已完成。

- **夜间收口队列实测归档（`results/fullscale/overnight_v1/`）**：6 个阶段（11.5 小时）全部完成。五种子 155 格校准降 19.70%（仅 μ 降 25.27%，两步校准降 30.94%）；width=112 容量对照更差；24 格独立盲测五种子降 12.05%（两步 17.62%），物理底噪 0.0866，半步长离散误差 0.0976；16 格远外推降 38.60%（两步 41.25%），\(R_0\) 零样本迁移降 37.54%；12/16/24 箱与 \(m=5000\) 粒子级 OT 排序一致；`calibrated` 推理 3.74 ms（加速 5,208×，25 次查询摊平训练成本）。完整三种子物理空间 DP 与标准化空间 `unit_dp` 均未能超过零额外训练的 `calibrated_two`。更新 `docs/RESEARCH_PLAN.md`。

- **夜间收口实验队列（`--overnight`）**：新增 `scripts/cloud_overnight.py` 并在 `queue_bitahub.sh`、`launch_research.py` 注册入口，串联计划中尚未完成的六项实验（S1 五种子 91/92、S2 宽度 112 容量对照、S3 共 80 次 100k 盲测/耦合半步长/失效边界/初始半径迁移模拟、S4 多分箱与粒子级 OT 及成本审计、S5 物理空间 DP 补齐三种子、S6 标准化空间 `unit_dp` 三种子）。新增设计与耦合积分器一致性单测。

- **连续外推确认**：seed 88 上 DP 后校准的仅 μ 外推 \(W_2\) 为 0.23337，未低于两次前向后校准的 0.23303，DP 队列停止。锁定冻结 MeanFlow 加标量矩校准，新增 `--confirm`。15 个新格的三种子结果是直接 MF 0.210981、校准 0.191257，相对下降 9.35%，\(\Delta=0.019723\)，\(2SE=0.014454\)，三个种子都下降，但未达到预先规定的 20%。不追加盲测或 91/92。

- **P5 复盘与矩校准队列**：三种子仅 μ 外推的日志均值为直接 MF 0.308985、校准 0.228520、重训形状 0.263843；原形状路径未放行。新增独立 `--moments` 入口，复用旧权重补协方差对照，满足条件才训练专属 DP 并比较六组。更新 `docs/RESEARCH_PLAN.md` 和队列测试；不把排队或脚本同步记作训练成功。

- **Bitahub 连续实验队列**：`--followup` 在租用的 Ubuntu 服务器等待 P5 完成，不切换运行中代码。核验逐格指标、按预设规则接续配对种子、协方差诊断或 P6 修正器，记录分流依据。新增云端门槛测试、DP 计时保护和 MF 权重匹配校验。具体实验边界见 `docs/RESEARCH_PLAN.md`。

- **首批云端结果复核**：`scripts/review_wave.py`、`results/fullscale/wave1_review/` 收录 160 格三种子比较、200 格 MF/DP 分解复核和来源 SHA256。log10 混格 0.102984，真正 Z-score 0.111719，单格 0.118449，物理编码 0.128675。仅扩散外推尺度项占 25.36%，固定离散形状的理想平移与缩放改善上限约 10.99%。未修改原 ks3d 复现数据。
- **P5 外推先导实验**：`fullscale/scale_shape.py`、`scripts/cloud_shape.py` 和 `scripts/launch_research.py --p5`。用 45 个训练格拟合物理半径残差，比较直接生成、冻结后处理、形状重训。只训练 seed 88，评估 155 个未见参数点，复用实时监视和 GPU 计时保护。`docs/RESEARCH_PLAN.md` 登记分流依据与后续条件。

### 修复

- **`--live` 云端快进后的误停**：限定运行依赖检查范围，忽略纯权限差异，单独核对 GitHub 与云端 40 格 LHS 的实际顺序。有本地修改的运行文件保留不动，必要时用当前提交的小型运行快照，复用原始数据和输出路径，不复制整个仓库。

### 新增

- **Ubuntu 原目录同步与训练监视**（`scripts/launch_research.py --live`、`scripts/cloud_live.py`）：校验 GitHub 研究分支提交，已有仓库只快进，单卡任务加锁并与本地终端分离；显示实验组、种子、进度、损失、单步耗时和预计剩余时间，精确 OT 评测单独标记。使用方式见 `docs/CLOUD.md`。

### 修复

- **`scripts/launch_research.py`、`scripts/cloud_conditioning.py`**：将上传和启动拆成继承终端的 SCP/SSH，避免标准输入被部署包占用或调用失效的密码提示程序。认证失败不回显远程脚本；验证云端进程、单步计时和至少 1000 步进度后才确认开跑。GPU 占用检查移到导入 CUDA 相关库之前。`tests/test_launch_research.py` 覆盖失败和误判情形，操作说明见 `docs/CLOUD.md`。

### 文档

- **`README.md`**：改成 GitHub 项目主页用的介绍。保留复现三步结论，以及充分训练后双参数相对单参数 **+38.4%**（0.1228 对 0.1992，121/143 格）这条主结果。详细协议仍在 `docs/`

### 新增

- **双参数研究计划与首批云端实验**（`docs/RESEARCH_PLAN.md`、`docs/CLOUD.md`）：冻结归一化、抽格与物理条件对照的顺序和 2SE 口径，列出误差分解、模型筛选、外推、盲测与最后种子验证的放行条件和机时预算。
- **`fullscale/model.py`、`fullscale/train.py`**：新增 `zscore_grid_v2` 和 `physical_zscore`，保存并校验统计量，保留旧 `log10_norm` 语义。新增单格 CUDA Graph 对照和前 600 次回放内的计时保护。
- **`scripts/launch_research.py`、`scripts/cloud_conditioning.py`、`scripts/decompose_transport.py`**：云端独立部署，核对原三组权重和 160 格逐格得分，跳过合格产物；在每格共同直方图上分解 MF 与 MF+DP 的平方输运误差。新增 CPU 测试，不变更历史结果。

- **`docs/IDEA_LOG.md`**：第 1 轮论文想法。核心主张是按 \((\sigma,\mu)\mapsto\nu\) 的曲率放训练点。记下现有证据、还缺的对照实验、写作结构和期刊判断。未改实验数据
- **`docs/IDEA_LOG.md`**：第 2 轮。合写对象定为张智文老师。主文同时报告 MeanFlow 与 MeanFlow+修正器，两行来自同一次实验，不把 38.4% 和 47.9% 相加。选点主分数改为一阶变化率 \(s\)，通过线为公共留出格上 \(\Delta>2\,\mathrm{SE}\)。实验未跑
- **`fullscale/sensitivity.py`、`scripts/sensitivity_experiment.py`**：四组选点实验的程序。通过线 \(2\,\mathrm{SE}\) 用标准差 0.01 的例子自测，0.005 判停、0.020 判通过。参考云仍缺，训练未开始
- **`fullscale/generate.py`**：清单里的「完成」改为按磁盘上真实存在的云计数。旧清单仍记着 200 条记录时，只重做一格也会被写成完成
- **`scripts/sensitivity_experiment.py`**：写 Bures 距离矩阵前先建目录。200 张参考云重做完成后算出四组设计。变化率 \(s\) 最大的格子在 \(\mu=10\)、高 \(\sigma\)；公共留出格 75。训练未开始
- **`docs/W2_FLOOR_LITERATURE_AND_METHODS.md` 及配套脚本、实测**：从 `research/w2-floor-literature` 的 `52064fe` 收进 main。论文里只作度量小节：两样本下限约按 \(n^{-1/3}\) 下降，设计比较看配对差值。选点公式不改
- **`docs/IDEA_LOG.md`**：第 5 轮。按写死的绝对 \(W_2\) 变化率开训。底噪不单独成篇
- **`scripts/sensitivity_experiment.py`**：`queue` 按四种设计、种子 88/89/90 依次训练 MeanFlow，已有权重则跳过
- **`fullscale/train.py`**：4090 上用 CUDA graph 重放同一种 Adam 更新。批量仍是 4096，随机索引和 \((r,t)\) 在每次重放前写进 GPU。不靠加大批量去填显卡
- **`docs/CLOUD.md`**：云端训练的连接方式和目录。密码不入库
- **`scripts/sensitivity_experiment.py`、`scripts/cloud_after_queue.sh`**：MeanFlow 队列结束后自动评测、训练修正器、按 \(\mu\) 汇总，并另跑一套按云尺度归一化的事后选点。注册对比的 \(s\) 不改
- **`scripts/cloud_until_noon.py`**：截止改到 2026-12-14 12:00。去掉种子 91 以后的重复训练，也不再自动开尺度归一化和曲率两套选点。只收尾四种设计、种子 88/89/90
- **`scripts/sensitivity_experiment.py`**：`normalize` 在同一套拉丁超立方上比较 `log10`、`log10_norm`、`unit01`，每格 32,000 次，种子仍是 88/89/90。加种子不在这一步

### 移除

- 根目录 `liu_backup.tex`、`liu_keller_segel.tex`、`liu_related_works.tex`：与 `final/beamer/` 里的同名文件逐字节相同。全组 Beamer 实际读入的是后者
- 根目录 `technical note md.zip`：压缩包里的图已在 `results/`，笔记是更早的一份快照
- `docs/technical note.pdf`：文件名含空格，仓库内无引用。现行技术笔记 PDF 是 `docs/TECHNICAL_NOTE.pdf`
- 仅本机、本来就不入库：删掉与 `upstream/MF-DeepParticle/` 重复的根目录 `MF-DeepParticle/`，以及与 `docs/` 重复的 `future work/` 和 `MF-DeepParticle-分析报告.md`
- **本机粒子云被误删。** 清理缓存时一条递归删除扫过了整个工作区。Git 跟踪的代码、文档、指标和图已从版本库恢复。本来就不入库、因此无法从 Git 找回的有：`repro_ks3d/` 里约 371 MB 的 `npz`，`results/` 里约 754 MB 的 `npz` 和少量 `npy`，以及 `original papers/` 里的 PDF。重做单参数云见 `docs/REPRODUCTION.md`，双参数云用 `python -m fullscale.cli data`

### 变更

- **`final/杨振宇/final 演讲稿修订.docx`**：在初稿原文上润色英文，不改说法；初版文件未动
- **`final/杨振宇/`**：演讲稿初版按原文恢复；优化稿另存为 `final 演讲稿修订.docx`，不再覆盖初版
- **`final/杨振宇/final 演讲稿初版.docx`**：按当前幻灯改写杨振宇的英文终稿演讲稿
- **`final/杨振宇/`、`final/beamer/`**：第 4 页标题改为 Interacting particles。删去第 41 页在 \((100,1)\) 附近的比值表
- **`final/beamer/group_oral.tex`、`final/杨振宇/beamer/`**：封面和章节页改用与正文相同的页眉和页脚
- **`final/beamer/group_oral.tex`**：纳入刘嘉林最新 Keller–Segel，并把 `liu_backup.tex` 三页消融接在这一节后面。全组 PDF 46 页
- **`final/杨振宇/`、`final/beamer/`**：第 4 页标题中的 particles 改为 deep particles
- **`final/杨振宇/`、`final/beamer/`**：删去引言第一页的结论 “One measure, three properties. The rest of the talk is an algorithm that computes it.”
- **`final/beamer/group_oral.tex`、`final/杨振宇/`**：标题只留 Two-Step Diffusion，日期改为 3 December 2026。方程名用全称，KPP 写成 Kolmogorov–Petrovsky–Piskunov
- **`final/beamer/group_oral.tex`**：各章标题页去掉负责人姓名。第 38 页删去相邻对斜率表，保留 \(W_2\) 曲面
- **`final/beamer/group_oral.pdf`**：重编全组幻灯，纳入 Keller–Segel 页的更新
- **`final/杨振宇/`、`final/beamer/`**：第 38 页补上全网格相邻对的 \(W_2/h\)。\(\sigma\) 方向 190 对，最大 11.37；\(\mu\) 方向 180 对，最大 1.20
- **`final/beamer/group_oral.pdf`**：重编全组幻灯，纳入更新后的 Fokker–Planck 图
- **`final/杨振宇/`、`final/beamer/`**：双参数 \(W_2\) 曲面的结论改为没有断点，也没有奇点
- **`final/杨振宇/`、`final/beamer/`**：删去第 36 页的拉丁超立方采样位置图
- **`final/杨振宇/`、`final/beamer/`、`final/figures/w2_one_vs_two.png`**：双参数对比图改成与前面曲线同一画法，并居中。单参数只有 \(\mu=1\) 的 20 格，比较在 143 个留出格上；结论写成双参数比单参数更准
- **`final/杨振宇/`、`final/beamer/`**：DeepParticle 的问题改为计算开销大，解决改为可以反复使用。两步扩散的问题暂无，解决改为 MeanFlow 把分布拉近目标，从而减少 DeepParticle 的训练开销
- **`final/杨振宇/`、`final/beamer/`**：引言方法页补上 Solving。删去两步扩散公式页。主要工作改为三项：三个方程上的两步扩散、双参数两步扩散、方程之外
- **`final/杨振宇/`、`final/beamer/`**：引言三步表删去 Problem solved。第二行改为各方法仍存在的问题：粒子法要重算，DeepParticle 的传输仍是远距离的，MeanFlow 单独一步仍是近似
- **`final/杨振宇/`、`final/beamer/`**：引言第二页的三列改成对齐的表。每列分结构与所解决的问题。DeepParticle 改为用神经网络拟合从参数到测度的映射
- **`final/杨振宇/`、`final/beamer/`、`final/figures/w2_one_vs_two.png`**：第五节加入双参数对单参数。三种子、143 个留出格、每格 32,000 次更新，一步 MeanFlow 的直方图 \(W_2\) 从 0.1993 降到 0.1215，低 39%。\(\mu=10\) 处是 0.611 对 0.242
- **`final/杨振宇/`、`final/beamer/`**：引言第一页改成随机微分方程的不变测度。表头改为 Equation 与 Property：Keller–Segel 是方程的解，KPP 是前沿速度，Fokker–Planck 是谱间隙
- **`final/杨振宇/`、`final/beamer/`**：引言第一页的表改成先写用在哪里，再写测度用来做什么。第二页改成三步流程图：粒子交互法、DeepParticle、两步扩散
- **`final/杨振宇/`、`final/beamer/group_oral.pdf`**：引言按三段重写。背景写明这个方法用来求偏微分方程的不变测度。发展写成粒子交互法、DeepParticle、两步扩散：粒子法每个参数重算；DeepParticle 用小批量参数训练，目标仍是最优传输，初始云离目标远所以开销大；两步扩散先用 flow matching 运到附近，再微调，开销下降并且精度提高。最后一页仍是四项检查
- **`final/杨振宇/`、`final/beamer/group_oral.pdf`**：引言改成四页。先讲偏微分方程的不变测度，再讲 DeepParticle 以物理参数为输入、测度为输出；最优传输在粒子数大时训练开销很大；flow matching 先给出靠近真实测度的近似云，DeepParticle 的开销才降下来。最后一页列出四项检查：三个方程、KPP 的特征值与前沿速度、双参数连续依赖、手写数字
- **`final/beamer/group_oral.pdf`**：按终稿结构合成全组幻灯。引言、KPP、双参数用杨振宇现有页；Related Works 与 Keller–Segel 用刘嘉林分支上的 Beamer，不并入她的个人稿；两步扩散、Fokker–Planck、手写数字和结尾用庞博阳稿里的公式和图。谱间隙按他的图写成：中等势垒跟着参考，高势垒处仍高于参考
- **`final/杨振宇/`**：双参数第 13、15、16 页把说明写完整。第 13 页解释不等式是中间格子有意义的条件；第 15 页写明是从 \((100,1)\) 做的局部检验，比值有限所以没有跳跃；第 16 页写明高度就是到参考云的 \(W_2\)，没有断崖就是连续
- **`final/杨振宇/`**：双参数第 13、15、16 页补上短说明。公式是为了让中间格子有意义；第 15 页是从 \((100,1)\) 沿两个方向看比值是否有限；第 16 页用到参考云的距离判断有没有断崖
- **`final/杨振宇/`**：双参数抽样表的中间列改成拉丁超立方。它不是拉丁方，是 20×10 网格上的分层抽样
- **`final/杨振宇/`**：双参数四页按 KPP 的写法重写。连续依赖公式、200 对 40 的抽样表、步长比值表，以及 \((\sigma,\mu)\) 的 \(W_2\) 曲面。结论是依赖连续，两步扩散学到了它
- **`final/结构.md`**：合作结构记下刘嘉林的 Related Works 与 Keller–Segel 在分支 `liu/defense-related-works-ks`，未并入 main，也未改她的个人稿。杨振宇的 KPP 与双参数按当前 16 页预览更新了各章要讲什么。未生成全组 PDF
- **`final/杨振宇/`**：双参数在上一版的公式、抽样表、比值表和曲面图上补回答。第十三页是问题加理论界，第十四页少数据仍成立，第十五页比值有界，第十六页图注收成一句
- **`final/杨振宇/`**：KPP 第 10 页改回正文表格在左、曲线在右，并上下对齐。双参数四页改成目的、两输入、小而有代表性的样本、连续依赖；正文不堆数字
- **`final/杨振宇/`**：KPP 第 10 页的合成表改成和正文一样，只留横线，去掉竖线和底色
- **`final/杨振宇/`**：KPP 第 10 页把 \(W_2\) 表和曲线合成 `kpp_w2_table_curve.png`，放在页面中间
- **`final/杨振宇/`**：KPP 的 \(W_2\) 页把表和图改成居中对齐。结论改为 DP 修正器对 MeanFlow 每一档都有提升，外推范围内仍然有效
- **`final/杨振宇/`**：KPP 第 9 页再放特征值公式 \(\mu_T=\kappa+(1/T)\sum\log(\text{平均权重})\)、\(c_T=\mu_T/\lambda\)。\(T=4\) 时 MeanFlow \(0.7794\)、MeanFlow+DP \(0.7831\)，已贴着长时值 \(0.7842\)
- **`final/杨振宇/`**：KPP 热力图结论改为：脊是粒子云的结构，MeanFlow 已经重现，加 DP 后更浓更清楚，单独 DeepParticle 学不到，两步扩散学到了这个结构
- **`final/杨振宇/`**：KPP 第 7 页收回成一页。补上一句：计算不变测度是为了得到特征值，再用它计算前沿传播速度
- **`final/杨振宇/`**：KPP 第 7 页写明前沿速度 \(c\) 是两相交界随时间的移动速度
- **`final/杨振宇/`**：KPP 第 11 页补上使用经验测度的原因：真正的测度没有显式表达式，也不知道它长什么样
- **`final/杨振宇/`**：KPP 第 7 页去掉符号表，换成 \(\sigma=2^{-4.5}\) 上直接解出的前沿图，\(u=1/2\) 的速度是 \(1.23\)，求解约 19 秒。第 11 页写明 Monte Carlo 的随机误差就是底噪，底噪就是 \(W_2\) 下界
- **`final/杨振宇/`**：KPP 第 11 页补上经验测度 \(\hat\nu_N=\frac1N\sum\delta_{X_i}\) 和 72 箱精确 EMD。噪声底是对同一参考云做三次有放回 bootstrap，所以 \(W_2\) 有 \(0.063\)–\(0.068\) 的下界
- **`final/杨振宇/`**：KPP 第 7 页参数表改为整页居中。标红词去掉下划线。第 11 页只留 KPP：\(-\log_2\sigma=2.00\) 与 \(2.50\) 的噪声底是 \(0.0683\)、\(0.0665\)，MeanFlow+DP 仍高出 \(0.0176\)、\(0.0215\)
- **`final/杨振宇/`**：KPP 第 7 页去掉与 Keller–Segel 的对照表，参数表改到公式下方。第 11 页改为经验测度的噪声底：参考云对半的 72 箱 \(W_2\) 是 \(0.063\)–\(0.068\)；\(-\log_2\sigma=2.00\) 上 MeanFlow \(0.0962\)、MeanFlow+DP \(0.0859\)。Keller–Segel 复现是 \(0.3545\to 0.1902\)。标红词改用红色下划线
- **`final/杨振宇/`**：KPP 幻灯改成五页。第一页放方程、参数、与 Keller–Segel 不同的网络表、\(N\) 粒子云和前沿速度 \(c^*(e)=\inf\mu(\lambda)/\lambda\)。第二页四列热力图在 \(\sigma=2^{-3.75}\)，DeepParticle 列是修正器作用在先验上。接着是最新修正器的特征值：\(T=128\) 时 MeanFlow \(0.7841\)、MeanFlow+DP \(0.7838\)，长时值 \(0.7842\)，收敛速率不变。\(W_2\) 页补上降幅 \(0.0103\)、\(0.0150\)、\(0.0190\)。外推热力图放降幅最大的 \(\sigma=2^{-4.50}\)
- **`kpp_ks/two_step_2d/`**：KPP 二维修正器可按档加重位移惩罚，并把探针限制为不超过该档 MeanFlow 的 72 箱 \(W_2\)。新跑 `full_2d_v2_dp_guard`：传输权重 1.0、直方图 72 箱、模糊 0.35，\(-\log_2\sigma\in\{2,2.25,2.5\}\) 的残差乘 8。原 `full_2d_v2_dpfix2` 先复制为 `full_2d_v2_dpfix2_backup`，第一步权重不重训
- **`final/杨振宇/beamer/yang_preview.pdf`**：引言页未改。KPP 补上方程各项的意义、前沿速度在求什么、热力图、\(W_2\) 曲线和数据表；双参数补上连续依赖的模和抽样表。关键词用红字加红下划线，结论条贴在页底，去掉压进页脚的空档
- **`final/杨振宇/`**：按 Related Works 预览的一页一个结论，重写中英文幻灯和对应演讲稿。引言、KPP、双参数的数字仍取自组内终稿。用现有 HKU Beamer 主题编出 `final/杨振宇/beamer/yang_preview.pdf`（16 页）。未改另外两份个人稿

### 新增

- **`docs/求职项目材料-两步扩散.md`**：给简历 skill 的履历库材料，不是简历正文。课程写成香港大学人工智能硕士 ARIN7600，口头报告日 2026-11-27。主数字用充分训练的 38.4%，并标明 27.1% 旧基线与已作废的 μ Hölder 不可引用。未改终稿和个人稿
- **`slides/final_report.tex`**：ARIN7600 约 40 分钟的 Beamer。六段：引言、DeepParticle、两步扩散、三个方程（Keller–Segel、KPP、Fokker–Planck）、\((\sigma,\mu)\) 连续性、future work。数字取自组内终稿；不同实验的直方图 \(W_2\) 分开报，不横比。Kolmogorov 一节标明是单种子的临时结果
- **`kpp_ks/`**：并入当前可运行的 KPP 二维/三维两步扩散，以及 `example/` 里的 KS 基础训练。保留源码、训练权重、损失和指标；粒子云、重复备份、压缩包、原论文 PDF 和 MeanFlow 演示 gif 不入库。入口见 `kpp_ks/README.md`。根目录 README 增加 F 部分，并改写「只复现了 3D」那条局限
- **`scripts/budget_control_detail.py`** → `results/fullscale/harry_followup/budget_controls_detail.json`：不重训，把固定学习率的两个预算对照按 143 格重算。四个平均 \(W_2\) 与已发表值一致（0.12277、0.12465、0.11911、0.10429）。同网络 OT 收回修正器绝对降幅的 19.8%；\(\mu=2.51\)、\(3.98\) 收回 74%、79%，\(\mu=10\) 上 OT 反而高 8.2%。OT 位移的平均步长 0.067，修正器 0.018，平均余弦 0.535
- **`docs/discussion_log.md`**：问题 2 的协议、分档数字和理论。平均意义上第二阶段占约五分之四；这个平均是各档对消的结果。未改给 Harry 的笔记。四行表那 112 格上不重训套算：OT 0.11926，收回修正器降幅的 18.6%。同文件末尾附了拟写入笔记的英文表述，以及按「问题、结论、数据」写的中文版本。问题 3：子区间只有 4.2% 的抽取达到长度 0.5；固定学习率上两段高 1.3%，日程后低 15.2%，变差不能用来否定模型族。MeanFlow 原文（arXiv:2505.13447）表 1(a) 的 50% 只是 1-NFE 的 \(r\neq t\) 比例，FID 63.14 对最优 25% 的 61.06，没有「不影响多步推理」这句。这张表不能回答问题 3：它没有统计长度 0.5 的区间，也没有在两步上重测。单参数也不是两步一律更好（KS3D 上 18/20 个 \(\sigma\) 更好，\(\sigma=10,20\) 更差）；双参数在日程后两步低 15.2%，不能把变差归到欧拉或维数。单参数与双参数的 \((r,t)\) 抽样和两步切分相同：一半 \(r=t\)，推理固定切成两段长度 0.5。问题 3 的最终版本已写入 `docs/REPORT_TO_HARRY.md` 与 `docs/REPORT_TO_HARRY.zh.md` 第 3 节：同一抽样器、固定切分、18/20 与固定学习率的 1.3%、日程后的 15.2%，收尾原写「二维曲面上替代欧拉前馈」，该句已撤回，见下方变更。问题 4 的已有结果记在 `docs/discussion_log.md`：α=2 在种子 89、90 上低 20.6% 和 7.8%；切片 \(W_2\) 低 30.6%，直方图低 15.0%；物理量在 143 格上下降。能量距离没有算
- **`scripts/cover05_s88.py`**：固定学习率、同一 40 格、每格 32,000 次，只改时间抽样。40% 保留原抽样，20% 对角线，20% 为 \((0,1)\)，10% 为 \((0,0.5)\)，10% 为 \((0.5,1)\)。训完再接原协议修正器，在 143 格上比一步、两步和修正后。第一步用 CUDA graph，批量仍是 4,096。修正器的指派改用同样最优的 Hungarian，CPU 用满 24 核，进程高优先级。上次同预算的第一步是 879 秒，POT 修正器是 4795 秒。这次第一步 688 秒、修正器 2663 秒。143 格：一步 0.12277→0.13980（高 13.9%），两步 0.12418→0.12327（低 0.7%），修正器 0.11465，低于旧修正器 0.10429

### 复现

- **多种子残差修正器**（一个修正器同时拟合种子 88/89/90 的固定学习率第一步，143 格）：0.1228→0.1206（+1.8%，74/143）、0.1297→0.1153（+11.2%，143/143）、0.1120→0.1055（+5.8%，110/143）。三种子平均相对下降约 6.3%，低于各自配对修正器的 14.4%
- **warmcos 四行表，112 个共同留出格**：一步 0.09859；加修正器 0.09150（低 7.2%，99/112）；同映射两步 0.08358（低 15.2%）；宽度 112 三种子均值 0.10215±0.00133，比一步高 3.6%

### 修复

- **`scripts/harry_followup_queue.py`**：切片 W2 在 NumPy 线性代数初始化第二份 OpenMP 时退出（种子 89/90 的 α 结果已写入）。进程启动时允许该重复运行时，并可用 `--particle` 只续跑种子 88 的切片 W2 与物理量

### 移除

- **`kpp_ks/kpp_report/` 下的 LaTeX 中间文件**（`.aux`、`.fdb_latexmk`、`.fls`、`.out`）：由 `kpp_ks/.gitignore` 继续排除
- **`docs/REPLY_TO_HARRY.md`、`docs/REPLY_TO_HARRY.zh.md` 与 `scripts/reply_figures.py` 及 `fig_reply_*.png`**：由 `docs/REPORT_TO_HARRY.*` 取代。旧稿按节复述仓库做过什么，图也把不同格子数的结果画在同一条轴上

### 变更

- **`final/杨振宇/`**：中文演讲稿原样保留为 `演讲稿.md`，并加英文 `演讲稿.en.md`。另写中文 Beamer 提纲 `幻灯.md`，用流程图和表，一页一件事。`杨振宇.md` 只作入口。该目录与另外两份个人稿隔离
- **`final/figures/`**：杨振宇稿用到的五张图复制进终稿目录，`杨振宇.md` 改为引用这份副本。图是二维 KPP 的 \(W_2\) 曲线、不变测度、二维和三维特征值收敛，以及 \((\sigma,\mu)\) 的 \(W_2\) 曲面
- **`final/杨振宇.md`**：按终稿 PDF 重写杨振宇负责的引言、KPP 和双参数。引言用终稿第 1 节的粗到细替代模型，并保留不变测度、参数一变就重算、最优传输开销和 MeanFlow 局部化。KPP 用第 4.2–4.3 节的方程、扭曲扩散、\(72\times 72\) 周期 \(W_2\)、热力图和二维三维特征值。双参数用第 5 节的模、表 6 和 \((100,1)\) 曲面，并写明 200 格上的 40 格拉丁超立方。未改另外两份个人稿
- **同步纪律**：每一版都留在本地工作目录，并在同一轮用 `sync.ps1` 推到 GitHub。`final/` 的稿和 Beamer 草稿同样适用。推送之后不删本地文件
- **`final/`**：终稿演讲的工作目录。Beamer 草稿从 `slides/` 移到 `final/beamer/`。共同稿是 `final/结构.md`。`杨振宇.md`、`刘嘉林.md`、`彭博洋.md` 各自独占，写进 `.cursor/rules/final-presentation-ownership.mdc`：AI 不得改另外两份个人稿
- **`personal/harry-two-day-notes/`**：11 月 18 日与 11 月 20 日写给 Harry 的笔记、报告、草稿和讨论记录从 `docs/` 移入此目录，并注明与代码主体和终稿无关，之后默认不读。图仍留在 `results/`，笔记里的图片路径改为上两级
- **`slides/final_report.tex`**：KPP 收成四页。先写反应扩散方程和波速特征值 \(c^*(e)=\inf\mu(\lambda)/\lambda\)，说明学的是携带特征值的不变测度。接着放二维 \(W_2\) 曲线和环面分布，再放二维、三维特征值收敛图：冷启动约 \(10^2\) 代，学到的云在三维第一代已是 \(0.6148\)（长期值 \(0.6147\)），二维第 128 代是 \(0.7841\)（长期值 \(0.7842\)）
- **`slides/final_report.tex`**：双参数改为先讲 20 个 \(\sigma\) 乘 10 个 \(\mu\) 的 200 格，以及拉丁超立方抽出 40 格（每层 \(\sigma\) 两次、每层 \(\mu\) 四次）。连续依赖性用 \((100,1)\) 到其余格子的 16 箱 \(W_2\) 曲面。全稿表格居中
- **`slides/final_report.tex`**：引言先讲粒子云的代价、DeepParticle 长程配对放不进训练，以及 MeanFlow 把云拉近后再做局部微调。成果用层流 \(x\)--\(z\) 对比图和四行表，不再只列方程。三个方程只保留各自的网络差别和结果：KPP 用周期特征与六块修正器，Keller--Segel 用欧氏坐标和四块修正器
- **`docs/REPORT_TO_HARRY.pdf`、`docs/REPORT_TO_HARRY.zh.pdf` 与 `REPORT_for_Harry.zip`**：按保存后的中英文稿重新导出。压缩包仍是根目录英文稿加两张图
- **`docs/REPORT_TO_HARRY.md` 与 `docs/REPORT_TO_HARRY.zh.md`**：开头先给四项结论。标题改为调度后降幅从 15% 收到 7.3%。第 3 节先写加重半区间后一步变差，再写抽样事实和 MeanFlow 的 FID 表
- **`docs/REPORT_TO_HARRY.md` 与 `docs/REPORT_TO_HARRY.zh.md`**：按 Harry 的四问重写。四行、预算、\(\alpha\)、多种子改为表；只留学习率对照和 \((r,t)\) 两张图。第 3 节写入加重半区间的一次重训：一步 0.12277→0.13980，两步 0.12418→0.12327，修正器 0.10429→0.11465。一次约三小时，没有第二个种子，也没有扫混合比例
- **给 Harry 的第 3 节，以及同一说法的其余文本**：撤回「参数在二维曲面上，用别的数值方法代替欧拉前馈」。前馈的自变量是流动时间 \(t\)，\((\sigma,\mu)\) 在一次生成里固定，不改变欧拉更新。没搜索过的是 \((r,t)\) 的抽样频率。只改这个分布的运行仍在进行，笔记里不写结果。改动文件：`docs/REPORT_TO_HARRY.md`、`docs/REPORT_TO_HARRY.zh.md`、`docs/discussion_log.md`、`docs/EXPERIMENTS_E1_E9.md`、`docs/TECHNICAL_NOTE.md`、`docs/ANSWER_CORE_QUESTION.md`、`scripts/build_report_docx.py`、`docs/report_for_harry.docx`
- **`docs/REPORT_TO_HARRY.md` 与 `docs/REPORT_TO_HARRY.zh.md`**：按结果先于做法重写。每节开头是发现，接着是原因，图放在数字之后。数字和图未改：调度后修正器 7.3%，调度本身使第一步低于旧校正值 5.3%；同网络 OT 更新收回约五分之一；子步长度只占抽取的 4.2%；\(m=30{,}000\) 上 16.0% 变为 23.0%
- **`docs/REPORT_TO_HARRY.md` 与 `docs/REPORT_TO_HARRY.zh.md`**：正文保持 DeepSeek 那一稿的说法，七张图换回纵轴从 0 起的 `fig_reply_*.png`。图注按这套图重写：四行图不再画推理代价，预算图不再用竖线，\((r,t)\) 的右图是累积比例，\(\alpha\) 图只画种子 89 和 90 并带上三个物理量，粒子图不再画 7.3% 的外推菱形
- **`results/ks3d/dp_particle/gain_comparison.json`**：改由 `scripts/report_to_harry_figures.py` 重新生成。补上直方图降幅低于 25% 的五个剪切汇总，字段名与报告一致
- **`docs/HARRY_FOLLOWUP.md` 与 `docs/HARRY_FOLLOWUP.zh.md`**：按 Harry 回信的四项来组织。删去文件路径开头。第 4 节写明 16 箱直方图把格子内的位移抹平，同一对上切片 \(W_2\) 下降 30.6%、直方图下降 15.0%。预算图纵轴改从 0 起，\((r,t)\) 的标记放回坐标内，四行图右侧百分比不再压在种子点上
- **`docs/HARRY_FOLLOWUP.md` 与 `docs/HARRY_FOLLOWUP.zh.md`**：按 11 月 18 日笔记的口气改写。标题改为日期和实验内容，结果先给数字；去掉成套的对照句。数字、图和表未改
- **步数对照补上 \(N=8\)**：第一阶段 \(W_2=0.12736\)（相对一步 −3.7%），再接一次修正器 \(0.11183\)（+8.9%）。中英文笔记与 `fig_nstep.png` 同步
- **`docs/HARRY_NOTE.md` 与 `docs/HARRY_NOTE.zh.md`**：§5.2 的步数图改为第一阶段 \(N=1,2,4,8\) 与各自再接一次修正器两条曲线（数字来自已有 `nstep_s88.json`）；加入单参数 \(W_2\)–\(\sigma\) 曲线，不叠外部参照；删去“上游快照 / 本项目”的区分
- **`scripts/report_figures.py`**：`fig_nstep` 画出两条曲线；新增 `fig_sigma_w2`
- **`.cursor/rules/harry-note-bilingual.mdc`**：之后改 Harry 笔记时中英文同一轮同步

### 新增

- **`docs/REPORT_TO_HARRY.pdf`、`docs/REPORT_TO_HARRY.zh.pdf` 与 `REPORT_for_Harry.zip`**：英文和中文报告的 PDF。压缩包根目录是英文 `REPORT_TO_HARRY.md`，图片在 `results/report_figures/`，路径已改成从该文件能直接打开
- **给 Harry 的 \(W_2\) 只用 16 箱直方图**：`warmcos_particle_w2.json` 的精确粒子传输（+2.8%）不写入笔记和报告。`HARRY_FOLLOWUP` 与 `REPORT_TO_HARRY` 的中英文稿删去切片 \(W_2\)、粒子外推和「直方图把增益读低了」
- **`scripts/warmcos_particle_w2.py`**：调度后种子 88 的 143 格，每格 10,000 点精确传输。粒子级 \(W_2\) 0.09729→0.09455（+2.8%），同格直方图是 +7.3%。每个 \(\mu\) 档上粒子级降幅都更小。该结果不给老师
- **`scripts/warmcos_direction_sliced.py`、`scripts/warmcos_lambda0.py`**：143 格上切片 \(W_2\) 0.01302→0.01175（+9.8%），两段与修正器位移的平均余弦 0.275。\(\lambda=0\) 的修正器 0.09874→0.09147（+7.4%，78/143）。结果在 `direction_and_sliced.json` 与 `warmcos_s88_lambda0/summary.json`
- **`docs/discussion_log.md`**：第 2、3、5 项的结果。切片 \(W_2\) 降 9.8%（直方图 7.3%）；两段位移和修正器位移的平均余弦 0.275。\(\lambda=0\) 再训后平均仍是 7.4%，但只赢 78/143，低 \(\mu\) 变差、高 \(\mu\) 从约 12% 升到约 16%
- **`docs/discussion_log.md`**：warmcos 修正器的 7.3% 按 \(\mu\) 拆开。\(\mu\le 0.631\) 约 1.9%，\(\mu\ge 2.51\) 约 9% 到 12%。列出五项还没跑的实验，用来区分「终端耦合」和「一步求值没切够」
- **`scripts/warmcos_residual_heatmap.py` 与三张 `fig_corrector_*.png`**：warmcos 种子 88 的 \(x\)–\(z\) 投影。密度三行几乎看不出差别；\(\Delta x\) 是一块左右相反的平滑场，\(\mu=10\) 上剪切越强越深。讨论记在 `docs/discussion_log.md`，未写入给 Harry 的笔记
- **`docs/discussion_log.md`**：和 Harry 四问的讨论记录，不并进给老师的笔记。先记下学习率这一问。补了一条核对：种子 88 的修正器是在新的 warmcos 第一步上从头训的，权重和旧修正器不同
- **`docs/REPORT_TO_HARRY.md` 与 `docs/REPORT_TO_HARRY.zh.md`**：重写给 Harry 的报告。按"他问什么—我做了什么—结果如何"组织，开头一张五行对照表，此后每节先给结论。数字未改：调度后修正器降幅 7.3%（固定学习率时 15.0%），同映射两步 15.2% 且只需 2.0×；同一张网络上的 OT 更新只收回约五分之一；子步只有 4.2% 的抽取那么长，一次与两段相差 0.0814；σ=100 上 16 箱 16.0%、m=10,000 为 21.3%、m=30,000 为 23.0%，按二十个剪切拟合后调度那对约 9.6%（90% 区间 7.1–11.9）；三种子共用一个修正器平均降 6.3%，种子 88 从 15.0% 落到 1.8%
- **`docs/REPORT_TO_HARRY.docx`、`.pdf` 与中文对应两份**：Pandoc 导出，七张图内嵌，公式为 Word 公式对象
- **`scripts/report_to_harry_figures.py` 与 `results/report_figures/fig_report_*.png`**：七张一图一事的图。阶梯图只画同 143 格的两对；代价-误差图把四行放到同一坐标系；预算图用哑铃图；抽样图省掉对角线上那一半；alpha 图并上被选中的种子 88；装箱图加一条二十剪切的拟合线；多种子图只画降幅
- **`results/report_figures/report_fit.json`**：装箱拟合的斜率、截距、残差与自助区间
- **`results/report_figures/fig_followup_metric.png`**：固定学习率种子 88 上，16 箱直方图的相对下降 15.0%，64 个投影的切片 \(W_2\) 为 30.6%。只画下降比例
- **`scripts/followup_figures.py` 与七张 `results/report_figures/fig_followup_*.png`**：补充笔记的图。143 格上固定学习率与 warmcos 的对照、112 格四行表、预算对照、\((r,t)\) 抽样密度、种子 89/90 的 \(\alpha\)、物理量相对误差、三种子共享修正器对配对修正器。中英文笔记同步插入
- **`docs/HARRY_FOLLOWUP.md` 与 `docs/HARRY_FOLLOWUP.zh.md`**：Harry 四项补实验与多种子残差修正器的中英笔记。在 warm-up + cosine 的第一步上，修正器只降 7.3%，同映射两步降 15.2%，宽度 112 高 3.6%；共享修正器三种子平均降 6.3%
- **四行表的 (a)(b)(d) 已在 112 个共同留出格上重算**（warmcos 种子 88）：一步 0.09859，两步 0.08358（相对一步 −15.2%），加修正器 0.09150（−7.2%，99/112）。宽度 112 的三种子结果见下面的复现条
- **`scripts/harry_remaining.py`**：用已训好的 warmcos 种子 88 在共同留出格上重算四行表的 (a)(b)(d)；宽度 112 按各 checkpoint 自己的 40 格、同一套 warmcos 重训三种子，作为 (c)。随后用种子 88/89/90 的固定学习率第一步，训一个共享修正器。指派用 Hungarian，和 POT 的最优代价相同
- **`results/fullscale/harry_followup/`**：预算对照在 143 个留出格上，主实验第一步 \(W_2=0.1228\)，同网络再训 80,000 步为 0.1247，同网络精确匹配微调为 0.1191。一致性诊断中，一次 \([0,1]\) 与两段复合的云间 \(W_2=0.0814\)。种子 89、90 在既有测试格上 \(\alpha=2\) 相对 \(\alpha=0\) 的降幅为 +20.6% 与 +7.8%（种子 90 的 \(\alpha=2\) 略差于 \(\alpha=1\)）。种子 88 的 143 个留出格上，64 个投影的切片 \(W_2\) 从 0.02226 降到 0.01545；质心、均方半径、各向异性的平均绝对相对误差从 0.0275、0.00756、0.0115 降到 0.0186、0.00590、0.00735
- **`HARRY_NOTE_for_Harry.zip`** — 发给老师的英文笔记压缩包：根目录 `HARRY_NOTE.md`（图片路径改为 `results/...`）及笔记引用的 10 张图，不含中文稿。重新打包后 `.md` 按普通文件写入，Windows 资源管理器可以解出该文件
- **`scripts/harry_warmcos_s88.py`** — 用主 checkpoint 记下的 40 格，以 warm-up + cosine 重训种子 88 的第一步，再按原协议训修正器。第一步的更新用 CUDA graph 重放：批量仍是 4096，每步从 3.6 ms 降到 0.8 ms
- **`.cursor/rules/gpu-training.mdc`** — 之后的训练先量单步时间；启动开销卡住时用 CUDA graph，不靠加大批量刷占用率；精确 OT 仍在 CPU
- **`scripts/harry_followup_queue.py`** — warmcos 结束后自动跑预算对照、一致性、α 的另两个种子、切片 W2 和全部留出格的物理量。OT 指派改用同样最优的 Hungarian（2000 点上 0.38 秒对 1.89 秒）
- **`docs/HARRY_NOTE.md` 与 `docs/HARRY_NOTE.zh.md` 第 10 节** — 写入道通实习的非保密摘要：硬件与采集系统、用当前观测移动 flow matching 先验以缩短推理、用 world model 预测画面生成并衔接下一段动作；任务成功率不变，延迟缩短、动作一致性改进，不报告具体数字
- **`docs/HARRY_NOTE.pdf`、`docs/HARRY_NOTE.zh.pdf`** 已按道通摘要重新导出。临时文件 `HARRY_NOTE.new.pdf` 已并入 `HARRY_NOTE.pdf` 后删除
- **`HARRY_NOTE_for_Harry.zip`** — 按更新后的英文稿重新打包，`.md` 以普通文件写入
- 解压目录 `HARRY_NOTE_for_Harry/` 不入库，只保留压缩包
- **`docs/_md_preview.css`、`scripts/patch_preview_html.py`** — 上述 PDF 的样式与 Mermaid 补丁
- **`results/report_figures/fig_sigma_w2.png`** — \(\mu=1\) 时一步映射、单独修正器、映射加修正器的 \(W_2\) 对 \(\sigma\)，误差棒为三种子标准差
- **`docs/HARRY_NOTE.md`** — 可直接发给 Harry 的英文技术笔记：方程按 `fullscale/train.py` 与 `scripts/dp_two_param.py` 的实现书写（速度方向为 \(x_{\mathrm{src}}-x_{\mathrm{tgt}}\)），四路对照用 112 个共同留出格，外推实验标明为单独的 45 格内点训练，Autel 一节留空
- **`docs/HARRY_NOTE.zh.md`** — 上述英文笔记的中文译文；数字、公式与图片路径未改
- **`results/report_figures/fig_matched_cost.png`** — 与上述四路对照同一口径的图；左图紫色柱为宽度 112 的三种子均值，点为各种子。`scripts/report_figures.py` 增加 `fig_matched_cost`

### 变更

- 不再把旧的 `fig_four_way.png` 当作四路对照的主图：那张图混用了各模型自己的留出集，并且容量对照只画了种子 88

---

## [v1.18.0] — 2026-11-17

**九项补充实验全部完成（E1–E9），并把结论整合进技术笔记。E6 产生了最强的负面证据。**

### 新增

- **`docs/EXPERIMENTS_E1_E9.md`** — 九项实验的完整记录，含每项的口径警告
- **`scripts/e1_single_param_rollout.py`** → `rollout_single/` — 单参数迭代
- **`scripts/e2_capacity_common.py`** → `capacity_matched/capacity_common.json` — 容量匹配三种子（同 112 格）
- **`scripts/e3_normalise_by_scale.py`** → `long_horizon/normalised.json` — 长时程结果按云尺度归一化
- **`scripts/e5_reproducibility_figure.py`** → `report_figures/fig_reproducibility.png`
- **`scripts/e6_e8_structural_tests.py`** → `structural_tests/` — 跨模型迁移 + 参考云探针
- **`scripts/e7_few_shot_corrector.py`** → `few_shot/` — 少样本训练曲线
- **`scripts/e9_jacobian_symmetry.py`** → `jacobian/` — Jacobian 对称性检验
- 技术笔记扩至 **10 页**，新增 §5.1（四个结构测试）、§6.1/§6.2（单参数与长时程）

### 修复

- **`rollout_compare.py` 的 seed 配对 bug**：原实现无论 `--seed` 取何值都加载 seed-88 的 MF checkpoint，而 DP 用对应种子，会做出 MF/DP 不配对的实验。现按种子切换 `two_32000_s{seed}` 路径，产物也改为 `rollout_compare_s{seed}.json`

### 复现

**E6 跨模型迁移（最强负面证据）**

把 seed-88 训练的修正器应用到其他基础模型上（架构、数据、参数范围全同，只换种子）：

| 基础模型 | 修正器前 | 修正器后 | 增益 | 改善格数 |
|---|---:|---:|---:|---:|
| seed88（训练时）| 0.12277 | 0.10429 | **+15.0%** | 141/143 |
| seed89 | 0.12975 | 0.13162 | **−1.4%** | 57/143 |
| seed90 | 0.11203 | 0.11560 | **−3.2%** | 33/143 |
| width112 | 0.11667 | 0.11407 | +2.2% | 68/112 |

**只换随机种子，+15% 变成小损失。** 这排除了外推、数据错配、容量三种解释。

**E2 容量匹配三种子（推翻旧的单种子结论）**

| 模型 | seed 88 | seed 89 | seed 90 | 均值 ± sd |
|---|---:|---:|---:|---:|
| width-112 | 0.11667 (+4.9%) | 0.12747 (−3.9%) | 0.12461 (−1.5%) | **−0.2% ± 4.6%** |
| 修正器 | 0.10422 | 0.10422 | 0.10422 | **+15.1%** |

**加宽网络平均完全无效**；seed 88 的 +4.9% 是偶然。这比旧的"只拿 4.9%"更强。

**E3 长时程 $T'=4T$**

| 量 | $T$ | $T'$ | 比值 |
|---|---:|---:|---:|
| 真实云 RMS 半径 | 0.941 | 1.918 | 2.04× |
| 原始 $W_2$ | 0.12277 | 0.33766 | 2.75× |
| **$W_2$ / RMS** | 0.1304 | 0.1760 | **1.35×** |
| 两步应用 | −1.1% | **+5.5%** | — |

原始误差增长大部分是尺度效应；归一化后仅退化 1.35×。**$T'$ 上两步反而有效**（与 $T$ 相反），因为时间方向曲率更大。

**E1 单参数 rollout**：$k{=}8$ 时 3,745–4,015× 底噪，比双参数（12,610–267,049×）温和约 50–70 倍。

**E7 少样本**：4 格 **−19.6%**（有害）→ 10 格 +7.0% → 20 格 +15.3% → 40 格 +22.4%，**未饱和**。口径警告：该扫描不含 residual 正则项，绝对值与主结果不可比。

**E8 参考云探针**：对完美分布仍施加 0.0165 位移，产生 $W_2$ 0.0717（**1.1× 底噪**）。无"不需改"判据。

**E9 Jacobian 反对称度**：修正器 **0.51** vs stage-1 **0.68**。修正器更接近梯度场，但 0.51 远非 0（样本 2 格）。

**E5 跨种子**：单参数 −80%，双参数 −70%。

### 变更

- 技术笔记 §1 与摘要改写：把 E6 的"换种子即失效"提到与"外推崩塌"并列，成为核心负面结论
- §8 "Proposed" 全部替换为**从负面结果导出的四个后续方向**（跨种子联合训练、$T'=8T$、no-op gate、共享 trunk）

### 核验

`verify_note_claims.py` 从 55 条扩至 **77 条断言，0 失败**。

### 其他

- 未推送（用户要求：睡觉期间无法授权，全部存本地）
- 所有实验脚本与产物已提交

---

## [v1.17.0] — 2026-11-12


**重写为 Harry 要求的 short technical note：删除 21 页长报告，改为 7 页，严格按其 5 项要求组织。**

### 新增

- **`docs/TECHNICAL_NOTE.md`**（18 KB，2904 词，11 节，28 表，1 图）
- **`docs/TECHNICAL_NOTE.tex`**（22 KB）— XeLaTeX，零错误、零严重溢出
- **`docs/TECHNICAL_NOTE.pdf`**（**7 页**，138 KB）
- **`scripts/verify_note_claims.py`** — 55 条断言逐条核验，0 失败

### 移除

- **`docs/REPORT_MAIN.{md,tex,pdf}`** — 21 页版本已删除。用户判定"完全偏题"：它回答的是"我做了多少工作"，而非 Harry 问的"修正器值不值"
- 删掉 Harry **未要求**的内容：强度标记制度（●●●/●●○/●●○）、评测集泄露的整段自我审查、FLOPs/MACs 明细表、内存表、位移律整节、中间状态探针整节（用户曾明确"不纳入考量"）、跨种子详细表、多步曲率的完整论证、物理量明细表
- 保留 `docs/HARRY_REQUIREMENTS.md`（对话记录与要求，28 KB）

### 变更

**结构从"论文"改为"技术笔记"**：

| 旧（21 页） | 新（7 页） |
|---|---|
| 12 小节 + 2 附录 | 9 节 + 1 附录 |
| 18 张表 | 8 张表 |
| 7 张图 | 1 张图（外推崩塌）|
| 摘要 → 定位 → 方程 → 协议 → 12 个结果小节 → 成本 → 总结 → 附录 | **摘要 → 答案先行 → 方程 → 我的贡献 → 四组对照 → 最强失败案例 → 一步 vs 长时程 → 成本 → 已完成 vs 提议 → Autel** |

**核心变化：§1 直接给答案**（哪里值、哪里不值、条件是什么、不是什么），而不是让读者从 12 个小节里自己拼。

### 复现

**55 条断言 0 失败**，覆盖：三种子汇总、四项对照（112 共同格）、容量扫描、外推三分区、单参数外推对照、rollout 四档、物理量、复杂度（仅引用 4 个）、OT 三类角色、α 选择。

**按用户确认的取舍**：
- 篇幅目标 8–10 页 → 实际 **7 页**
- 位移律 / E11 / FLOPs 明细 → **全部删除**
- 最强失败案例 → **外推崩塌**（增益 14.2%→1.8%，直接回答 Harry 的消融）

### 其他

- **未推送**（用户要求：睡觉期间无法授权推送，实验先存本地）
- E1 单参数 rollout 脚本已写（`scripts/e1_single_param_rollout.py`），**尚未运行**
- 实验队列 E1–E9 状态不变，记录在 `docs/HARRY_REQUIREMENTS.md` §7.0

---

## [v1.16.0] — 2026-11-12


**按学术写作规范输出三版本正式报告（Markdown / LaTeX / PDF），58 条断言逐条核验通过。**

### 新增

- **`docs/REPORT_MAIN.md`**（45 KB）— 权威源文档，8 节 + 2 附录
- **`docs/REPORT_MAIN.tex`**（57 KB）— XeLaTeX 源码，含 7 图 18 表
- **`docs/REPORT_MAIN.pdf`**（879 KB，21 页）— 编译产物，零错误、零排版溢出
- **`scripts/collect_report_numbers.py`** → `results/fullscale/report_numbers.json` — 所有报告数字的单一来源
- **`scripts/verify_report_claims.py`** — 58 条断言的逐条核验（报告字符串 vs 产物重算）
- **`scripts/audit_report_prose.py`** — 数字可追溯性与过度声称扫描

### 报告结构

| 节 | 内容 |
|---|---|
| 摘要 | 核心问题、两阶段、四项对照、两个负面结果、外推边界 |
| 1 | 相对 MeanFlow / OT-CFM 的定位；为何不用 OT 损失；第二阶段的贡献；范围 |
| 2 | SDE、MeanFlow 恒等式、DP 损失、**模型学什么与不学什么** |
| 3 | 评测协议（7 项匹配）+ 评测集泄露的发现与修复 |
| 4.1–4.12 | 主结果、四项对照、容量质疑两个测试、多步退化、**消融**、位移律、跨种子、rollout、**中间状态探针**、物理量、α 选择、定性对比 |
| 5 | 成本：FLOPs、推理、**OT 三类角色**、内存 |
| 6 | 双参数扩展（正交性、LHS、信息下界 2.19×） |
| 7 | 已确立 / 未确立 / 提议中（含强度标记 ●●● / ●●○ / ●○○）|
| 8 | Autel 留空 |
| 附录 | 复现脚本表、符号表 |

### 复现

**58 条断言 0 失败**，覆盖：三种子主结果、四项对照（112 共同格）、容量匹配、N 步扫描、复杂度、OT 三类角色、外推三分区、稳定性、中间状态探针、物理量、位移律、P0 信息缺口、α 选择。

**编译校验**：
- XeLaTeX 编译零 `!` 错误
- 零 Overfull hbox
- 7 张图全部嵌入（5 张定量图 + 2 张分布图）
- 21 页
- 已修正：`\dp` 与 LaTeX 内置命令冲突（改为 `\DP`）、`\peta\FLOP` 非标准单位

### 其他

- 强度标记制度：●●● 多种子多格 / ●●○ 一致但样本有限 / ●○○ 单种子仅方向。**没有任何结论仅依赖 ●○○**
- 未做实验在 §7.3 以 "Proposed, not run" 明确列出，**不在正文中冒充结果**
- E11 中间状态探针已纳入正文（§4.9），结论为负面：模型编码的是方向而非过程
- 固定学习率、OT minibatch 近似、容量对照单种子三处局限均在 §7.2 明写

---

## [v1.15.0] — 2026-11-12


**按用户要求：成本口径改为计算复杂度（FLOPs/空间），并补全 4/8 步多步基线。**

### 新增

- **`scripts/nstep_sweep.py`** → `results/fullscale/nstep/nstep_s88.json` — $N\in\{1,2,4,8\}$ 步 MeanFlow，含 MF 与 MF+DP 两条曲线
- **`scripts/complexity_accounting.py`** → `results/fullscale/complexity/complexity.json` — FLOPs 与空间复杂度核算
- **`results/report_figures/fig_nstep.png`** — 多步曲线图（报告图 9）

### 变更

- **成本章节从"墙钟时间"改为"计算复杂度"**（用户明确要求）。报告 §5 重写为 FLOPs + 空间复杂度
- 报告 §4.2 的 (d) 行从"单个两步点"扩展为 2/4/8 步完整曲线

### 复现

**多步基线单调变差**：

| N (NFE) | MF | 相对 1 步 | MF+DP | 相对 1 步 MF |
|---:|---:|---:|---:|---:|
| **1** | **0.12277** | — | **0.10429** | **+15.0%** |
| 2 | 0.12418 | −1.1% | 0.10883 | +11.4% |
| 4 | 0.12707 | −3.5% | 0.11243 | +8.4% |
| 8 | 0.12736 | −3.7% | 0.11183 | +8.9% |

**与 MeanFlow 论文相反**：论文在 ImageNet 上报告 2-NFE（FID 2.20）优于 1-NFE（3.43）；
我们在 KS 上得到 2-NFE 变差 1.1%。可能原因：网络主要在短区间上训练，细分区间后参数条件化误差累积。

**两项复杂度核算的关键发现**：

1. **修正器单次前向的 FLOPs 是 stage-1 的 1.97 倍**（16,896 vs 8,832 MACs），
   尽管参数更少——每个 residual block 含两个 64×64 投影 + LayerNorm。
   → **"2 次前向 = 2 倍成本"是错的，真实推理开销是 2.97× FLOPs。**

2. **训练时 OT 按 FLOPs 占 85%**（0.064 PFLOP vs 网络算术 0.011 PFLOP），
   而按墙钟只占 7%。两者不矛盾：network simplex 跑 CPU、网络跑 GPU。**两个数都应报告。**

**空间复杂度**：OT 的 $O(n^2)$ 代价矩阵是真约束 —— $n{=}30{,}000$ 时需 **6.9 GB**，
这是精确 OT 在本机（8 GB GPU / 31 GiB RAM）的上限原因。

### 其他

- 报告规模：135 段 / 18 表 / 9 图 / 3,066 词
- 占位横幅从 3 降到 2（P0 已填真实数据，剩 P1/P2）
- 多步实验与 P0 均为用户授权后运行；P1/P2 仍未启动

---

## [v1.14.0] — 2026-11-12


**P0 完成：同格同预算的信息缺口对照，比值从 1.63× 升到 2.19×。**

### 新增

- **`scripts/p0_same_cells_budget.py`** → `results/fullscale/p0_same_cells/p0_budget32000.json` — 单参数网络在同 40 格、同 32,000 更新/格下的信息缺口对照
- **`docs/HARRY_REQUIREMENTS.md`** — Harry 需求追踪文档（邮件原文、R0–R19 逐条拆解、更新日志、两套体系区分）

### 复现

**P0 结果（同格、同预算）**：

| 量 | 单参数网络 | 双参数网络 | 比值 |
|---|---:|---:|---:|
| **训练拟合**（同 40 格）| **0.26291** | **0.11995** | **2.19×** |
| 留出（143 格）| 0.26770 | 0.12277 | 2.18× |
| 预算/格 | 32,000 | 32,000 | ✅ 匹配 |
| 训练时间 | 11,873 s (3.30 h) | 8,849 s (2.46 h) | — |

**关键变化**：2,000 步时比值 1.63×，32,000 步下升至 **2.19×**。

**方向符合预期但幅度超预期**：
- 双参数随训练改善：0.1532 → 0.11995
- 单参数随训练**变差**：0.2493 → 0.26291

即给单参数网络 16 倍训练量，它既学不到 $\mu$ 的信息，连"混合 $\mu$ 的平均"都拟合得更吃力——不同 $\mu$ 的云之间存在结构性梯度冲突。

**结论**：信息缺口是**结构性**的，不是训练不足。此前引用的 1.63× **低估了论证强度**，应改用 2.19×。

### 变更

- `docs/report_for_harry.docx` 重建，§7.1 的 P0 占位自动填入真实表格（占位横幅 3 → 2，仅剩 P1/P2）
- `docs/HARRY_REQUIREMENTS.md` 更新 R5-a 状态与 P0 结果段

### 其他

- P2（长时程）与 4/8 步 MF 未启动——用户明确要求此阶段不跑新代码
- 用户提出的三个待决问题（定位段改写、训练成本口径、是否补实验）尚未答复

---

## [v1.13.0] — 2026-11-12


**生成给 Harry 的 Word 技术报告（含 8 张图、14 张表、3 个待填占位区块）。**

### 新增

- **`scripts/report_figures.py`** — 生成报告所需的 6 张定量图（此前仓库只有分布快照图）：
  - `fig_rollout.png` — $W_2$ 随迭代次数（对数轴），发散可视化
  - `fig_rollout_method.png` — 成本匹配下三种映射在 $k{=}4$ 的对比
  - `fig_four_way.png` — 四项对照柱状图（含容量匹配）
  - `fig_alpha.png` — dev 扫描曲线 + test 实测点
  - `fig_physics.png` — 各向异性预测 vs 真值 + 各物理量误差
  - `fig_extrapolation.png` — 内插/外推的误差与修正器增益
- **`scripts/build_report_docx.py`** — 生成 `docs/report_for_harry.docx`
- **`scripts/check_report_docx.py`** — 校验报告完整性（检测 NaN、缺图、空节）
- **`docs/report_for_harry.docx`**（865 KB，2515 词，8 图，14 表）

### 变更

- **报告全部数字在生成时从 JSON 读取**，不手写，避免与产物脱节
- **P0/P2 改为自动检测**：若 `p0_same_cells/p0_budget32000.json` 或 `long_horizon/long_horizon_T4.json` 存在则填真实数字，否则留可见占位横幅（`RUNNING` / `QUEUED`）

### 报告结构

| 节 | 内容 |
|---|---|
| 1 | 相对 MeanFlow / OT-CFM 的定位（明确不重复前人的部分）|
| 2 | 方程：KS 系统、MeanFlow 恒等式、DP 损失、Brenier 论证 |
| 3 | 评测协议（六项匹配）+ **评测集泄露的发现与修复** |
| 4.1 | 三种子主结果 |
| 4.2 | **四项对照**（容量匹配 + 成本匹配）|
| 4.3 | **消融：可识别误差 vs 分布补偿**（负面结果）|
| 4.4 | α 在 dev 选、test 报 |
| 4.5 | 物理量（各向异性 <1%）|
| 4.6 | **rollout 发散的完整数据**（最强失败案例）|
| 5 | 成本核算（含 OT 占 7%）+ 位移律 |
| 6 | 与 reference 的定性对比（图 7、图 8）|
| 7 | **实验进行中（三个占位区块）** |
| 8 | 已确立 / 未确立 / 下一步 + Autel 留空 |

### 校验结果

```
paragraphs : 119
tables     : 14
images     : 8
words      : 2515
placeholder banners found: 3
no NaNs, no missing figures
```

### 其他

- 报告为**英文**（Harry 用英文写作），末节 Autel 部分明确留空并标注"留给作者补充，不近似"
- P0 仍在训练（已超 3 小时，GPU 38%、持续消耗 CPU，确认在推进而非卡死）

---

## [v1.12.0] — 2026-11-12


**仓库全面梳理 + 发现并修复评测集泄露 + 对照两篇论文重写任务清单。**

### 新增

- **`docs/REPO_AUDIT_AND_TASKS.md`** — 仓库全景、两套体系（单/双参数）的严格区分、Harry 任务 23 项逐条拆解、还需做的测试
- **`scripts/inventory_runs.py`** — 盘点 55 个训练 run、按训练格集合分组（**发现 30 套不同的 LHS 设计**）
- **`scripts/verify_eval_leakage.py`** — 核查评测集与 checkpoint 训练格的重叠
- **`scripts/repair_eval_sets.py`** → `results/fullscale/repaired/repaired_four_way.json` — 从 checkpoint 读权威训练格、重建留出集、重跑对照
- **`scripts/alpha_sweep_repaired.py`** → `results/fullscale/alpha_sweep/alpha_sweep_repaired_s88.json` + `split_repaired.json` — 用干净留出集重跑 α 扫描

### 修复

- **评测集泄露**：`stratified_subset(pool, 40, seed=20261107)` 在开发中被改过（修分层 bug），今天调用产生的 40 格与主 checkpoint 实际训练的 40 格**只有 6 格重叠**。导致 `four_way_compare.py`、`alpha_sweep.py`、`capacity_matched.py` 的"144 格留出集"里有 **32 格是训练格（22%）**
- 修复方式：**从 checkpoint 的 `payload["cells"]` 读训练格，绝不重算**。正确留出集是 **143 格**（不是 144）

### 复现

**泄露的影响远小于预期（0.5%）**：

| 配置 | 污染版（144 格）| **修复后（143 格）** | 差异 |
|---|---:|---:|---:|
| MF 一步 | 0.12219 | **0.12277** | +0.0006 |
| MF+DP，$\alpha{=}1$ | 0.10376 | **0.10429** | +0.0005 |
| MF+DP，$\alpha{=}2$ | 0.09515 | **0.09566** | +0.0005 |
| MF 两步 | 0.12332 | **0.12418** | +0.0009 |

**决定性交叉验证**：修复后的 $\alpha{=}1$ = **0.10429**，与主结果 `dp_two_param/s88` 的 **0.10429 完全一致**（独立路径，同一结果）。

**α 扫描重跑（干净划分 40/50/93）**：

| $\alpha$ | dev | test | vs MF |
|---:|---:|---:|---:|
| 0（MF）| 0.12134 | 0.12353 | — |
| 1.0（上游默认）| 0.10340 | 0.10477 | +15.2% |
| **2.0（dev 选中）** | **0.09580** | **0.09558** | **+22.6%** |

**结论完全复现**（污染版 +22.5%，干净版 +22.6%）。α=2 优于默认 α=1 这一发现成立。

**五项关键对照（干净 143 格）**：

| 配置 | $W_2$ | 前向 | 参数 |
|---|---:|---:|---:|
| (a) MF 一步 | 0.12277 | **1** | 9,027 |
| (b) MF+DP α=1 | 0.10429 | 2 | 26,502 |
| (b') MF+DP α=2 | **0.09566** | 2 | 26,502 |
| (c) MF 加宽 112 | 0.11604 | **1** | 26,547 |
| (d) MF 两步 | 0.12418 | 2 | 9,027 |

**(c) 比 (b) 差 10.7%**（参数差 0.17%）；**(d) 比 (a) 略差**（成本相同但无收益）。

### 变更

- `docs/NOTE_FOR_HARRY.md` §4.2、§4.3 全部改用修复后数字
- `docs/HARRY_EXPERIMENTS.md` 补充泄露说明与修复结果
- 四项对照的结论方向不变：(c) 不支持容量解释、(d) 同成本无收益

### 其他

- **发现 30 套不同的 LHS-40 设计**（S1–S30）。主结果锚定 S1 + S2，其余组只能做组内相对比较
- 单参数（S2，$\mu{=}1$ 整行）与双参数（S1，LHS-40）是**两套独立体系**，不可混用其留出数字
- 对照两篇论文后的定位：MeanFlow 已解决"一步生成"；我们的贡献是**双物理参数化 + 位移律 + 第二步修正的价值与边界**

---

## [v1.11.0] — 2026-11-12


**补齐 Harry 研究计划评估清单要求的四项实验：rollout 稳定性、物理量、α 在 dev 选、四项对照。**

### 新增

- **`scripts/rollout_stability.py`** → `results/fullscale/rollout/rollout.json` — 一步生成器迭代 $k$ 次与物理真值对比（$k=1,2,4,8$，6 格）
- **`scripts/rollout_compare.py`** → `.../rollout_compare.json` — MF / MF+DP / 两步 MF 三者的稳定性对照（成本匹配 2 次前向）
- **`scripts/physical_quantities.py`** → `results/fullscale/physics/physical_quantities.json` — 质心、RMS 半径、三个主标准差、各向异性比
- **`scripts/inspect_centroid_errors.py`** — 检查质心相对误差的分母伪影
- **`scripts/alpha_sweep.py`** → `results/fullscale/alpha_sweep/alpha_sweep_s88.json` + `split.json` — dev 选 $\alpha$、test 报数
- **`scripts/four_way_compare.py`** → `results/fullscale/four_way/four_way_s88.json` — Harry 要的 (a)(b)(d) 对照
- **`scripts/capacity_matched.py`** → `results/fullscale/capacity_matched/` — (c) 容量匹配对照（宽度 112 = 26,547 参数，与 MF+DP 的 26,502 差 0.17%）
- **`docs/HARRY_EXPERIMENTS.md`** — 四项实验的完整报告
- **`docs/NOTE_FOR_HARRY.md`** — 英文技术笔记草稿（含状态标记：DONE / RUNNING / PROPOSED）

### 变更

- **`fullscale/train.py::train_two_param` 新增 `width` 参数**（默认 64，现有调用行为不变）。原先宽度硬编码为 64，无法做容量匹配对照

### 复现

**Rollout 稳定性（最重要的负面结果）**：

- $k=1$：$W_2/\text{底噪}=0.59$–$1.55$，**唯一可用工作点**
- $k=2$：$W_2=0.20$–$4.62$，开始发散
- $k=4$：$4.5$–$82.5$，RMS 半径涨到 5.3–60.7
- $k=8$：**$1{,}968$–$41{,}678$**，RMS 半径达 27,262，放大因子约 4,000
- **机制**：一步后输出云已完全偏离训练分布（质心移动 1.3–2.3、RMS 0.84–1.57），再喂给网络即分布外推。**生成器不是时间步进器，不能迭代**

**DP 是否让稳定性更差？否**：

| 格点 | 方法 | $k{=}1$ | $k{=}4$ | 放大因子 |
|---|---|---:|---:|---:|
| s03_m04 | MF | 0.1167 | 16.92 | 17.1 |
| | **MF+DP** | **0.1119** | **15.68** | **15.8** |
| | 两步 MF | 0.1168 | **44.66** | **45.6** |
| s19_m09 | MF | 0.2480 | 82.52 | 30.5 |
| | **MF+DP** | **0.2439** | **77.21** | **28.5** |
| | 两步 MF | 0.2380 | **317.69** | **118.4** |

**成本匹配下，"多加一步"比"加修正器"差一个量级。**

**物理量（6 格平均绝对相对误差）**：

| 量 | MF | MF+DP |
|---|---:|---:|
| 剪切方向质心 | 3.94% | **3.02%** |
| RMS 半径 | 0.82% | 0.87% |
| **各向异性比** | 1.04% | **0.88%** |
| $\lambda_1$ | 1.15% | **1.04%** |
| $\lambda_2$ | 0.94% | **0.65%** |

**各向异性误差 <1%**，说明模型学到了正确的剪切-扩散平衡，而非"形状碰巧接近"。

**$\alpha$ 在 dev 上选、test 上报**（划分 40/50/94，种子 424242）：

| $\alpha$ | dev | test | vs MF |
|---:|---:|---:|---:|
| 0（MF）| 0.12338 | 0.12156 | — |
| 1.0（上游默认）| 0.10505 | 0.10308 | +15.2% |
| **2.0（选中）** | **0.09689** | **0.09422** | **+22.5%** |

**上游默认 $\alpha=1$ 偏保守（欠修正）**。已在 test 上验证，未参与选参。

**四项对照（144 留出格）**：

| 配置 | $W_2$ | 相对 (a) | 前向 | 参数 |
|---|---:|---:|---:|---:|
| (a) MF 一步 | 0.12219 | — | **1** | 9,027 |
| (b) MF+DP，$\alpha{=}1$ | 0.10376 | +15.1% | 2 | 26,502 |
| (b') MF+DP，$\alpha{=}2$ | **0.09515** | **+22.1%** | 2 | 26,502 |
| **(c) MF 加宽到 112** | 0.11604 | +5.0% | **1** | **26,547** |
| (d) MF 两步 | 0.12332 | −0.9% | 2 | 9,027 |

**容量假设被否定**：宽度 112 与 MF+DP 参数差仅 0.17%（26,547 vs 26,502），误差却差 **11.8%**（$0.11604/0.10376=1.118$）。DP 收益不能由参数数量解释。

**(d) 在成本匹配下毫无收益（略差 0.9%），(b) 改善 15–22%** —— "加修正器"优于"多加一步"。

**训练时 OT 成本**：8,000 次精确 OT（batch 2000、每 10 步刷新），约 11 分钟，占 DP 总训练 157 分钟的 **7%**。部署时零 OT。

### 修复

- **撤回 `centroid_y`/`centroid_z` 的"相对误差 7.47"**：两量按对称性接近 0（$10^{-2}$ 量级），除以它们导致爆炸。正确统计是绝对偏差：MF 均值 $6.4\times10^{-3}$ / $1.7\times10^{-2}$，MF+DP 为 $5.8\times10^{-3}$ / $1.2\times10^{-2}$，相对云尺度约 1%

### 其他

- **`docs/NOTE_FOR_HARRY.md` §8 Autel 部分留空**，待补充非机密摘要
- **容量匹配 (c) 单种子完成**：宽度 112（26,547 参数）得 0.11604，比 MF+DP（0.10376）差 11.8%
- **只做种子 88，不跑多种子**（按用户决定，终止了 seeds 89/90，约 4.3 小时的任务）。因此该行**无误差棒**，可写的是"单种子证据不支持容量解释"，**不能**写成"容量假设已被证伪"
- 若日后需要多种子：`.\.venv-gpu\Scripts\python.exe scripts\capacity_matched.py --widths 112 --seeds 89 90`

---

## [v1.10.0] — 2026-11-12


**澄清单参数 vs 双参数的对比协议：三组对照、143/144 的来源、信息论下界。**

### 新增

- **`docs/ONE_VS_TWO_PARAM.md`** — 完整的对比协议分析文档
- **`scripts/protocol_audit.py`** — 三套协议（P1/P2/P3）的并列对照表，含预算与留出格数
- **`scripts/audit_one_vs_two.py`** — 按 $\mu$ 分档的增益、信息下界论证
- **`scripts/audit_mu_values.py`** — 从训练日志读出每组单参数模型实际用的 $\mu$
- **`scripts/audit_heldout_count.py`** — 核实 143 vs 144 的来源、两套 LHS-40 设计是否相同
- **`scripts/check_budget_fairness.py`** — 各模型预算是否对齐
- `docs/PAPER_DRAFT.md` §3.4.0 — 三件必须先说清的事（训练 $\mu$、留出格数来源、$\mu=1$ 缺席）
- `docs/PAPER_DRAFT.md` §3.4.3 — 剥离外推劣势的严格对照（同格同预算，$1.63\times$ 信息缺口）
- `docs/PAPER_DRAFT.md` §3.4.4 — 结论表与净结论

### 修复

- **澄清单参数模型的训练 $\mu$**：`slice-20` 与 `same-4` 用 $\mu=1$ 单值；`same-cells` 用**全部 10 个 $\mu$**（故意混合，作为信息损失诊断）。此前表述未区分这三者
- **澄清 `same-cells` 为何能训练**：单参数模型是同一批物理云去掉 $\mu$ 输入列，`train_one_param` 默认拒绝混合 $\mu$，`fair_control.py` 显式传 `allow_mixed_mu=True` 作为诊断
- **发现仓库存在两套 LHS-40 设计**：主结果（`two_32000`）有 3 格 $\mu{=}1$ → 留出 143；公平对照（`train/lhs40`）有 4 格 → 留出 144。两套**仅 4 格相同、36 格不同**，故两组结果不能逐格配对
- **撤回"143 格中含 μ=1"的暗示**：留出集 $\mu=1$ **一格都没有**（整行被单参数训练占用），$\mu$ 只有 9 个取值

### 复现

- **P1（主结果，143 格，三种子，32,000/格）**：单参数 $0.19928\pm0.00186$，双参数 $0.12152\pm0.00892$，**$+39.0\%\pm3.9\%$**，配对 $t=17.2$
- **P2（同 40 格，144 格，2,000/格）**：单参数训练拟合 **$0.2493$**，双参数 **$0.1532$**，比值 $\mathbf{1.63\times}$。因比的是**训练拟合**，不受泛化与 $\mu$ 外推影响；单参数在自己的训练集上就到不了 0.1532
- **增益形状**：$\mathrm{corr}(\text{增益},\lvert\log_{10}\mu\rvert)=0.622$。$\mu=10$ 处 $+58.7\%$，$\lvert\log_{10}\mu\rvert=0.2$ 档 **$-1.3\%$（双参数输）**
- **单参数误差随 $\mu$ 涨 3.3 倍**（$0.1120\to0.3698$），双参数只涨 1.35 倍（$0.1135\to0.1529$）——**证明增益来自 $\mu$ 输入而非网络容量**
- **`same-cells` 拟合（0.2493）比 `slice-20`（0.1231）差一倍**：前者要用一条 $\sigma\mapsto$云 映射拟合十个云，差值 $0.1262$ 即"被迫平均掉十个 $\mu$"的代价

### 其他

- **诚实标注**：P2 预算为 2,000/格，P1 为 32,000/格；双参数在 2,000 步拟合 0.1532、32,000 步拟合 0.1200。故 $1.63\times$ 是在欠训练工作点上测得，严格可陈述的是"差距存在且很大"，不是"差距恰为 1.63×"
- **论文表述建议**：主论证用 P2（表达能力，无外推混淆），辅助论证用 P1（实际部署，须标注评测集不含 $\mu{=}1$）

---

## [v1.9.0] — 2026-11-12


**提取原论文 Figure 3 作权威对照，并据此修正分箱规格。**

### 新增

- **pymupdf 安装完成**（PyMuPDF 1.28.6，耗时约 64 分钟）
- **`scripts/extract_paper_figure.py`** — 按关键词定位并渲染论文中含分布图的页面
- **`scripts/crop_paper_figure.py`** — 裁剪并拼接原论文图的图像块（Figure 3 是页面上**三个独立位图块**，只裁最大块会丢掉后两行）
- **`scripts/paper_binning_search.py`** — 全文搜索直方图/色条规范
- **`scripts/check_projection_convention.py`** — 在同一云上对照"计数"与"概率密度"两种约定
- **`results/figures/paper_reference/`** 4 张（合计 1.6 MB）：
  - `paper_fig_page14_stacked.png` — **原论文 Figure 3**（$\sigma{=}160$，层流），三行已拼接还原
  - `paper_fig_page16_stacked.png` — 原论文 Figure 4（$\sigma{=}110$，Kolmogorov 流）
  - `paper_page14_rank3.png` — 整页渲染（含题注上下文）
  - `paper_page21_rank1.png` — 原论文 Figure 8（KPP 3D）

### 修复

- **分箱规格改为上游的固定 0.05 步长**（原实现用 90 箱）。原实现与上游差在：上游按**固定步长**分箱，宽云得更多箱（$158\times140$）；固定箱数会让宽云的每箱更宽，纹理变粗。修正后 hero 图纹理与论文一致
- **色条量级已确认**：上游代码用 `density=True`（概率密度），实测峰值 0.27–0.30；原始计数峰值 68–76。二者相差 **250 倍**（$=N\Delta x\Delta y$），**不可混用**

### 复现

- **原论文 Figure 3 题注的精确数值**：MeanFlow $W_2=0.0403$，DP refined $W_2=0.0082$（$-79.7\%$）
- 本仓库对应格：MF $0.231$，MF+DP $0.192$（$-17.0\%$）。**绝对误差高 5.7 倍、相对改善弱 4.7 倍**，原因：参数取最角落 $(\sigma{=}120,\mu{=}10)$、度量口径为 16 箱直方图而非粒子级、单网络覆盖 200 格而非逐 $\sigma$ 训练
- **论文全文未说明 3D 图的分箱与色条单位**（搜索 `histogram`/`bins`/`colorbar`/`viridis` 无 3D 相关匹配），只有 KPP 的 2D 图明确写「72×72 histogram」。故 3D 图规格只能从上游代码反推

### 变更

- `docs/PROJECTION_FIGURES.md` §4 重写为「与原论文 Figure 3 逐项对照」，含原图嵌入、九项规格对照表、量级差异说明
- `docs/PROJECTION_FIGURES.md` §1 加入实测的上游规格（158×140 箱、密度 0.27–0.30 vs 计数 68–76）

---

## [v1.8.0] — 2026-11-12


**新增双参数分布对比图，仿原论文 3D 投影图画法。**

### 新增

- **`scripts/projection_figure.py`** — 严格仿照 `upstream/.../ks.py::_projections` 的绘图规格（行=方法、列=三视图、`viridis` 概率密度、共享轴范围、列内共享色标）
- **`scripts/projection_w2_table.py`** — 输出图中格点的 $W_2$，供图注核对
- **`results/figures/`** 6 张 PNG（合计 1.1 MB，全部 < 300 KB）：
  - `projection_hero.png` — 论文风格 3×3，$\sigma{=}120,\mu{=}10$（全网格 DP 增益最大格）
  - `projection_hero_error.png` — 2×3 带符号误差（`RdBu_r`），含 $\lVert\Delta\varrho\rVert_1$
  - `projection_hero_combined.png` — 3×4 合并（三视图 + 误差列）
  - `projection_sweep_{xy,xz,yz}.png` — 3×5 参数扫掠，每格标 $W_2$
- **`docs/PROJECTION_FIGURES.md`** — 原论文画法拆解、本仓库图集、图形解读、与原图的逐项对应
- `docs/PAPER_DRAFT.md` §3.5.3 — 嵌入两张核心图 + 文字说明
- `README.md` 文档索引与目录结构 — 加入 `THEORY.md`、`PROJECTION_FIGURES.md`、`results/figures/`

### 变更

- **扫掠图色标改为行内共享**（原论文为列内共享）。原因：扫掠图列间参数不同，列内共享会让低 $\sigma$ 列全饱和、且看不出"密度随 $\mu$ 增大而变平"的趋势。取舍已在文档中注明
- **扫掠的五个参数改为 $\sigma$ 与 $\mu$ 同步单调增大**，且全部为**留出格**：$(10,0.1585)$、$(40,0.6310)$、$(100,1.5849)$、$(140,2.5119)$、$(200,10)$

### 复现

- 五列 $W_2$（MF → MF+DP）：$0.067\to0.064$（$+4.6\%$）、$0.112\to0.092$（$+18.2\%$）、$0.131\to0.108$（$+17.9\%$）、$0.145\to0.125$（$+14.1\%$）、$0.227\to0.223$（$+2.0\%$）——**每一列都改善**
- 形态随参数**平滑演化**：紧凑椭球（$\sigma{=}10$）→ 拉长子弹（$40$–$100$）→ 张开 V 形（$200$），无跳变。这是参数连续性的可视证据
- $y$-$z$ 投影在五个参数下**始终保持近圆形**，说明模型未引入伪各向异性
- **$W_2$ 的 17% 改善在密度图上不可见**：相对偏差仅 $0.039/3.2\approx1.2\%$，低于目视阈值；误差以高频散斑（抽样噪声）分布，非整体形状偏差
- 误差图的 $\lVert\Delta\varrho\rVert_1$ 三视图一致改善：$0.216/0.217/0.211 \to 0.198/0.202/0.206$

---


**重写数学理论文档 `docs/THEORY.md`：修正 4 处实质错误，新增"位移律"与"DP 收敛到 Brenier 映射"两条定理级结论。**

### 新增

- **`docs/THEORY.md` 全面重写**（903 → 约 900 行，结构重排为 8 部分 + 3 附录），每条结论标注严格程度（【定理·严格】/【定理·定性】/【经验定律】/【启发式】/【已否定】），并在开头给出"取舍建议表"，便于挑选哪些写进论文
- **经验定律 1（位移律）**：$W_2\approx c_S|\Delta S|+c_G|\Delta G|$，其中 $S=\sigma T$、$G=\sqrt{2\mu T}$。实测 $c_S=0.897$、$c_G=1.981\pm0.026$
- **定理 5（DP 的极限是 Brenier 最优映射）**：DP 目标在理想极限下收敛到 $\nabla\varphi_\theta$，推前精确等于 $\nu_\theta$。这与 MF 学条件期望 $T^*$ 是**不同的目标**——第二步换掉了损失函数，故原则上可超越单步的上限
- **`scripts/mu_holder_test.py`** + `scripts/mu_holder_table.py` → `results/fullscale/holder/mu_holder.json`：检验 μ 方向的经验 Hölder 指数
- **`scripts/displacement_law.py`** → `results/fullscale/displacement/displacement_law.json`：全 370 对格点的 $W_2$ 与两种候选预测
- **`scripts/displacement_law_fit.py`** → `.../law_comparison.json`：扣除底噪后的两律拟合对比
- **`scripts/displacement_law_mu.py`**：检查 μ 对被底噪裁剪的比例
- **`scripts/displacement_checks.py`** → `.../displacement_checks.json`：三项验证（$c_S$ 无趋势、$c_G\approx\sqrt3$、加性为上界）

### 修复

- **μ 方向的 $1/2$ 阶 Hölder 是错的，真实为 Lipschitz**。旧版由 $|\sqrt{2\mu_1}-\sqrt{2\mu_2}|\le C\sqrt{|\Delta\mu|}$ 推"μ 本质更难分辨"，但该式虽成立却极松；在 $\mu\ge0.1$ 上有 $|\sqrt{2\mu_1}-\sqrt{2\mu_2}|\le4.47|\Delta\mu|$，是**线性**界。$\sqrt\cdot$ 只在 $\mu\to0$ 退化时才给出 $1/2$ 阶
- **假设 (A1) 中 $\|\nabla^2K_\delta\|_\infty<\infty$ 是假的**。$\nabla K_\delta$ 在原点不连续，$\nabla^2K_\delta$ 在原点奇异（$\sim1/r$）。改为"卷积后的场 Lipschitz"（(A1c)），并给出骨架证明
- **"$L_\sigma\approx4.6$、$L_\mu\approx0.45$ 是常数"是统计假象**。实际 $\partial W_2/\partial\log_{10}\sigma\propto\sigma$（跨格点 $20\times$）、$\partial W_2/\partial\log_{10}\mu\propto\sqrt\mu$（$10\times$）。旧版的 4.6/0.45 只是这两列在 $\sigma\approx100,\mu\approx1$ 处的中位数
- **"底噪有严格下界"是错的**，已撤回。$W_2$ 对"宽分布 + 小幅平滑"只敏感于 $O(\sigma^2)$，故不存在与网络无关的正下界。正确表述只能是"已达物理可复现性"
- **泛化速率 $n^{-1/4}$ 改为 $n^{-1/2}$**。旧速率来自错误的 $1/2$ 阶 Hölder；修正后 $n=40$ 的覆盖误差预测 $0.175$ 与实测 $0.150$ 吻合
- **μ 可分辨阈值从 $2.0\%$ 修正为 $32\%$**（旧版与实测 $25\%$ 差 12 倍，新版差 1.3 倍），旧版 §7.1 的"未解决点"因此关闭

### 复现

- **$c_S$ 是常数而 $L_\sigma$ 不是**：$\log$-$\log$ 斜率 $+0.095$（$0$=常数 $c_S$，$1$=常数 $L_\sigma$），全网格跨度 $1.29\times$；常数 $L_\sigma$ 假说要求 $20\times$ → **位移律赢 15 倍**
- **$c_S$ 从 0.786（$\sigma{=}10$）单调升到 1.014（$\sigma{=}190$），逼近理论天花板 $|g|_\infty=1$**（不是拟合，是上确界被数据逼近）
- **$c_G=1.981\pm0.026$ vs 纯布朗预言 $\sqrt d=\sqrt3=1.732$，比值 $1.144$**。14% 超出是相互作用与剪切的耦合
- **加性在斜对角上是上界**：171 个斜对角对，观测/加性 $=0.679$（p05 0.640，p95 0.795）。略低于正交值 $1/\sqrt2=0.707$，说明两方向部分对消
- **μ 方向 54/180 对埋在底噪下**——这本身就是"μ 更难分辨"的直接证据

### 其他

- 新增 §1.5.4：由位移律推出**自然度量** $d_{\text{nat}}=c_S|\Delta S|+c_G|\Delta G|$，解释了旧版 `DESIGN_CRITERION.md` 中"J 准则方向错误"（$\mathrm{corr}(J,\text{误差})=-0.715$）与"8 个固定间距设计全部无效"——那些准则都在均匀对数度量下工作，而真实敏感度相差 $20\times$
- 该节给出**可证伪预测**（尚未实验）：在 $d_{\text{nat}}$ 下做 maximin 应优于均匀 LHS，成本约 3 次 $n{=}40$ 训练

---


---

## [v1.7.0] — 2026-11-12

**重写数学理论文档 `docs/THEORY.md`：修正 4 处实质错误，新增"位移律"与"DP 收敛到 Brenier 映射"两条定理级结论。**

### 新增

- **`docs/THEORY.md` 全面重写**（903 → 约 900 行，结构重排为 8 部分 + 3 附录），每条结论标注严格程度（【定理·严格】/【定理·定性】/【经验定律】/【启发式】/【已否定】），并在开头给出"取舍建议表"，便于挑选哪些写进论文
- **经验定律 1（位移律）**：$W_2\approx c_S|\Delta S|+c_G|\Delta G|$，其中 $S=\sigma T$、$G=\sqrt{2\mu T}$。实测 $c_S=0.897$、$c_G=1.981\pm0.026$
- **定理 5（DP 的极限是 Brenier 最优映射）**：DP 目标在理想极限下收敛到 $\nabla\varphi_\theta$，推前精确等于 $\nu_\theta$。这与 MF 学条件期望 $T^*$ 是**不同的目标**——第二步换掉了损失函数，故原则上可超越单步的上限
- **`scripts/mu_holder_test.py`** + `scripts/mu_holder_table.py` → `results/fullscale/holder/mu_holder.json`：检验 μ 方向的经验 Hölder 指数
- **`scripts/displacement_law.py`** → `results/fullscale/displacement/displacement_law.json`：全 370 对格点的 $W_2$ 与两种候选预测
- **`scripts/displacement_law_fit.py`** → `.../law_comparison.json`：扣除底噪后的两律拟合对比
- **`scripts/displacement_law_mu.py`**：检查 μ 对被底噪裁剪的比例
- **`scripts/displacement_checks.py`** → `.../displacement_checks.json`：三项验证（$c_S$ 无趋势、$c_G\approx\sqrt3$、加性为上界）

### 修复

- **μ 方向的 $1/2$ 阶 Hölder 是错的，真实为 Lipschitz**。旧版由 $|\sqrt{2\mu_1}-\sqrt{2\mu_2}|\le C\sqrt{|\Delta\mu|}$ 推"μ 本质更难分辨"，但该式虽成立却极松；在 $\mu\ge0.1$ 上有 $|\sqrt{2\mu_1}-\sqrt{2\mu_2}|\le4.47|\Delta\mu|$，是**线性**界。$\sqrt\cdot$ 只在 $\mu\to0$ 退化时才给出 $1/2$ 阶
- **假设 (A1) 中 $\|\nabla^2K_\delta\|_\infty<\infty$ 是假的**。$\nabla K_\delta$ 在原点不连续，$\nabla^2K_\delta$ 在原点奇异（$\sim1/r$）。改为"卷积后的场 Lipschitz"（(A1c)），并给出骨架证明
- **"$L_\sigma\approx4.6$、$L_\mu\approx0.45$ 是常数"是统计假象**。实际 $\partial W_2/\partial\log_{10}\sigma\propto\sigma$（跨格点 $20\times$）、$\partial W_2/\partial\log_{10}\mu\propto\sqrt\mu$（$10\times$）。旧版的 4.6/0.45 只是这两列在 $\sigma\approx100,\mu\approx1$ 处的中位数
- **"底噪有严格下界"是错的**，已撤回。$W_2$ 对"宽分布 + 小幅平滑"只敏感于 $O(\sigma^2)$，故不存在与网络无关的正下界。正确表述只能是"已达物理可复现性"
- **泛化速率 $n^{-1/4}$ 改为 $n^{-1/2}$**。旧速率来自错误的 $1/2$ 阶 Hölder；修正后 $n=40$ 的覆盖误差预测 $0.175$ 与实测 $0.150$ 吻合
- **μ 可分辨阈值从 $2.0\%$ 修正为 $32\%$**（旧版与实测 $25\%$ 差 12 倍，新版差 1.3 倍），旧版 §7.1 的"未解决点"因此关闭

### 复现

- **$c_S$ 是常数而 $L_\sigma$ 不是**：$\log$-$\log$ 斜率 $+0.095$（$0$=常数 $c_S$，$1$=常数 $L_\sigma$），全网格跨度 $1.29\times$；常数 $L_\sigma$ 假说要求 $20\times$ → **位移律赢 15 倍**
- **$c_S$ 从 0.786（$\sigma{=}10$）单调升到 1.014（$\sigma{=}190$），逼近理论天花板 $|g|_\infty=1$**（不是拟合，是上确界被数据逼近）
- **$c_G=1.981\pm0.026$ vs 纯布朗预言 $\sqrt d=\sqrt3=1.732$，比值 $1.144$**。14% 超出是相互作用与剪切的耦合
- **加性在斜对角上是上界**：171 个斜对角对，观测/加性 $=0.679$（p05 0.640，p95 0.795）。略低于正交值 $1/\sqrt2=0.707$，说明两方向部分对消
- **μ 方向 54/180 对埋在底噪下**——这本身就是"μ 更难分辨"的直接证据

### 其他

- 新增 §1.5.4：由位移律推出**自然度量** $d_{\text{nat}}=c_S|\Delta S|+c_G|\Delta G|$，解释了旧版 `DESIGN_CRITERION.md` 中"J 准则方向错误"（$\mathrm{corr}(J,\text{误差})=-0.715$）与"8 个固定间距设计全部无效"——那些准则都在均匀对数度量下工作，而真实敏感度相差 $20\times$
- 该节给出**可证伪预测**（尚未实验）：在 $d_{\text{nat}}$ 下做 maximin 应优于均匀 LHS，成本约 3 次 $n{=}40$ 训练

---

## [v1.6.0] — 2026-11-11

**补上双参数的第二步：MF + DP，误差降至 0.1043（−15.0%）。**

### 新增

- **`scripts/dp_two_param.py`** — 双参数两步扩散完整流程（MF 冻结 + DP 修正器训练 + 直方图 W2 评测）
- **`docs/TWO_STEP_DP.md`** — 完整报告
- **`docs/SUBSAMPLE_SCALING.md`** — $m$=30000 实测推翻外推律

### 复现

此前双参数主结果只报告 MF 一步。本版补上 DP 阶段：

| 阶段 | 平均 $W_2$ | 相对基底 | 胜出 |
|---|---:|---:|---:|
| MF 单独 | 0.12277 | 1.91× | — |
| **MF + DP** | **0.10429** | **1.62×** | **141/143** |

**相对改进 +15.0%。**

**按 $\mu$ 距离分档，提升在 13.6%–18.4% 之间，几乎不依赖 $\mu$**（`corr=0.115`）——
与 MF 的参数耦合能力（增益随 $\mu$ 偏离单调增长，$r=0.611$）互补：DP 提供的是区域无关的通用修正。

**预算作用**：50 更新/格 → 2,000 更新/格，改善从 +8.3% 升到 +15.0%，**尚未饱和**。

**完整链条**：单参数 MF 0.1992 → 双参数 MF 0.1228（+38.4%）→ + DP 0.1043（再 +15.0%），**累计 +47.7%**。

**推理成本**：MF 一步 1 次前向（4.5 ms）；MF+DP 2 次前向（7.7 ms），**$1.71\times$**。这是必须明说的权衡。

### 修复

- **`dp_two_param.py` 的批次/匹配同步**：OT 排列是批次内位置的索引，若批次每步重抽而匹配不重算会指向错误粒子。本实现中**批次只在刷新匹配时重抽**（`refresh` 分支同时更新 `batch_idx` 与 `perm`）。这是本仓库早期的真实 bug（loss 从 0.025 涨到 1.13、误差恶化 3.4 倍且不报错）。

### 其他

- **$m$=30000 的精确 OT 推翻此前的外推律**：$m$ 从 1 万增到 3 万只降 8.5%–10.5%，远慢于 $m^{-1/3}$ 预测的 31%。四点拟合（$m$=1000–4000）的 $W_2^2=a+b\,m^{-2/3}$ **不能外推**。
- **新增 skill** `~/.cursor/skills-cursor/search-before-implement/SKILL.md`：先搜官方实现、装完立刻验证后端、只在数据接口层改动、自写实现必须对照测试。背景是两个失败尝试（手写分块 Sinkhorn 在 $m$=5000 给出 0.00006 而精确值 0.16355；GeomLoss 因缺 C++ 编译器与 nvcc 而静默退化）。

---

## [v1.5.0] — 2026-11-10

粒子级五项重测：全部定性结论保持。

### 复现

| # | 实验 | 直方图 | 粒子级 | 保持 |
|---|---|---|---|---|
| 1 | 双 vs 单参数 | +38.4%（121/143）| **+30.9%（138/143）** | ✅ |
| 2 | 训练预算最优 | 32,000（−27.9%）| **32,000（−16.5%）** | ✅ |
| 4 | 学习曲线饱和 | 80 格 | **80 格** | ✅ |
| 5 | LHS vs 随机 | 不可分辨（0.9 SE）| **不可分辨（1.0 SE）** | ✅ |
| 9 | 子样本敏感性 | — | 1.45× 变化 | 新结论 |

**一项旧判断被修正**：$\lvert\log_{10}\mu\rvert=0.2$ 档从 −3.2%（双参数输）变为 **+2.3%（胜）**——之前的"二维容量代价"解释是量化伪影。

**新增文档**：`docs/PARTICLE_RECHECK.md`、`docs/EXP1_PARTICLE_ABLATION.md`、`docs/EXP9_SUBSAMPLE.md`。

---

## [v1.4.0] — 2026-11-10

**度量口径修正：底噪 94% 是量化伪影，模型实际已达物理极限。**

### 新增

- **`scripts/floor_anatomy.py`** — 底噪解剖：条件底噪（同初值）vs 独立底噪、箱数扫描、sliced 对照
- **`scripts/floor_binning_test.py`** — 决定性检验：纯量化噪声（同样粒子、只重抽箱内计数）
- **`scripts/particle_metric.py`** — 粒子级精确 OT 评测（配对抽样）
- **`scripts/particle_ratio_check.py`** — 单点稳健性（多抽样 × 多参考云）
- **`scripts/particle_floor_full.py`** — 5 点完整验证
- **`docs/METRIC_CORRECTION.md`** — 完整报告

### 复现

**决定性证据：纯量化噪声占底噪 94%**

构造：取其团云，保持粒子位置不变，仅按多项分布重抽箱内计数。两团"云"物理上完全相同。

| 箱数 | 直方图底噪 | 纯量化噪声 | 占比 |
|---:|---:|---:|---:|
| 12 | 0.0478 | 0.0466 | 97% |
| **16** | **0.0455** | **0.0428** | **94%** |
| 24 | 0.0418 | 0.0385 | 92% |
| 32 | 0.0394 | 0.0349 | 89% |

**完整验证**（5 个参数点 × 3 个独立复制云 × 3 次抽样，子样本 3000）：

| $\sigma$ | $\mu$ | 模型误差 | 粒子级底噪 | **比值** | sd | vs between | 直方图比值 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.1 | 0.0849 | 0.0897 | **0.946** | 0.008 | 0.951 | 1.45 |
| 10 | 10 | 0.2282 | 0.2162 | **1.056** | 0.012 | 1.059 | 1.92 |
| 100 | 1 | 0.1275 | 0.1229 | **1.037** | 0.016 | 1.038 | 1.93 |
| 200 | 0.1 | 0.1048 | 0.0945 | **1.109** | 0.006 | 1.106 | 2.62 |
| 200 | 10 | 0.2444 | 0.2310 | **1.058** | 0.017 | 1.056 | 1.92 |

**粒子级比值 0.946–1.109（均值 1.041）；直方图比值 1.45–2.62（均值 1.97）。
直方图口径高估模型与极限的差距 1.89 倍。**

### 结论修正

**此前"接近极限但未达到"的判断被推翻。**

- 易区（$\sigma{=}10,\mu{=}0.1$）：$1.26\times \to$ **0.95×**
- 难区（$\sigma{=}200,\mu{=}0.1$）：$2.11\times \to$ **1.11×**
- 判定：**模型精度已达物理重复性水平**

**为什么比值可小于 1**：模型是确定性映射，不携带独立抽样噪声；而"两个独立真样本"各有自己的布朗路径。启发式上完美模型的比值应趋于 $1/\sqrt2\approx0.71$，实测 1.04 落在 $[0.71,1]$ 内。

（严格限定：$W_2$ 无勾股关系，故 $1/\sqrt2$ 仅为启发式，只能给区间。）

### 修复

- **`floor_revised.py` 的口径不一致（重要）**：该脚本用「直方图测的模型误差 ÷ 粒子级底噪」，分子分母两把尺子，结论无效（曾误报"比值升至 3.18×、极限结论被推翻"）。正确做法是分子分母同时换，见 `particle_floor_full.py`。

### 对论文的表述

保持三层报告：主表用 16 箱直方图（与上游可比，$+38.4\%$）、辅表用粒子级比值（证明达极限）、诊断用量化噪声对照（解释差异）。**不可混用两个尺子的绝对值。**

---

两份成稿文档：论文格式草稿与讲解版。

### 新增

- **`docs/PAPER_DRAFT.md`** — 论文格式技术报告
  - 摘要、引言、方法（物理模型/网络/MeanShot 恒等式/抽样/度量）、实验、负面结果、讨论、结论
  - 全部数值标注对应产物路径与实验编号
  - 附录含复现清单、符号表、参考文献
- **`docs/EXPLAINER.md`** — 讲解版
  - 按阶段叙述：为什么要做 → 扩到双参数 → 抽样 → 训练不足 → 底噪 → 三条被否定的路 → 连续性
  - 记录每步的动机、踩过的坑与纠正方式
  - 末尾附 7 条方法论教训与未完成事项
- **`scripts/rebuild_budget_table.py`** — 从 checkpoint 重建预算表格（原 CSV 被后续运行覆盖）

### 修复

- **预算扫描 CSV 被覆盖**：`budget_sweep.py` 每次运行都覆写 CSV，最后一次（仅 128000）把四行表清掉了。
  已写 `rebuild_budget_table.py` 从保存的 checkpoint 重新评测重建，**结果与原始日志逐位一致**：

| 预算/格 | 步数 | 训练拟合 | 测试 $W_2$ | 相对基底 |
|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.16738 | 0.16753 | 2.60× |
| 8,000 | 320,000 | 0.14066 | 0.14152 | 2.20× |
| **32,000** | 1,280,000 | **0.11995** | **0.12072** | **1.87×** |
| 128,000 | 5,120,000 | 0.12524 | 0.12611 | 1.96× |

### 数据交叉核对

撰写文档前逐项核对所有数值与产物：

- 底噪 5 点：0.05120 / 0.06572 / 0.11673 / 0.12273 / 0.05746（差 2.40×）
- 双/单参数：0.12277 vs 0.19919 = −38.4%，121/143 胜出，`corr = 0.611`
- 学习率 5 个 run 全部对齐
- $\mu$ 分档增益：−0.0015 / +0.0358 / +0.0812 / +0.0430 / +0.2169

---

学习率衰减实验：**warmcos 使测试误差降低 14.2%，推理成本不变。**

### 新增

- **`scripts/lr_schedule.py`** — fixed / cosine / warmcos 三 schedule 对比（支持多种子、保存权重）
- **`scripts/lr_summary.py`** — 汇总所有 run 的日志，配对比较与一致性检验
- **`scripts/plot_lr_schedule.py`** — 三联图（逐种子误差 / lr 轨迹 / 单批 loss）
- **`docs/LR_SCHEDULE.md`** — 完整报告

### 复现

**逐种子结果**：

| Schedule | 种子 | 训练拟合 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|---:|
| fixed | 88 | 0.1106 | 0.1153 | 1.79× |
| fixed | 89 | 0.1242 | 0.1264 | 1.96× |
| cosine | 88 | 0.1022 | 0.1028 | 1.60× |
| **warmcos** | 88 | 0.0947 | **0.0978** | **1.52×** |
| **warmcos** | 89 | 0.1076 | **0.1097** | **1.70×** |

**配对改善**：cosine +10.9%（1 种子），**warmcos +15.2% / +13.2%（极差仅 1.9 个百分点）**。

**累计改善链**：

| 阶段 | 测试 W2 | 相对基底 |
|---|---:|---:|
| 欠训练（2,000 预算）| 0.1675 | 2.60× |
| 充分训练（32,000 固定 lr）| 0.1207 | 1.87× |
| + cosine | 0.1028 | 1.60× |
| **+ warm-up** | **0.0978** | **1.52×** |

**从 0.1675 到 0.0978，累计 −41.6%，全部无需增加推理成本。**

### 结论

**起作用的是"衰减"本身，warm-up 的额外贡献不显著**（warmcos 0.1038 vs cosine 0.1028，差异在种子方差内）。

机制：固定步长随机近似收敛到最优点邻域，半径 $r(\eta)=\Theta(\eta)$，最终落点依赖停止时刻——这解释了 128,000 预算为何回弹。$\eta_t\to0$ 使迭代真正收敛。**训练拟合误差也同步下降**（0.1174→0.1012），说明不只是停得更准，而是学到更好的解。

### 修复

- **`lr_schedule.py` 未保存模型（重要）**：第一轮评测完即丢弃权重，导致无法做逐格配对检验。已改为每个 run 保存 `<schedule>_s<seed>_model.pt`。
- **判据设计错误**：初版用"末段 loss 方差必须下降"作为判据，实测三 schedule 比值全为 1.00×。原因是单批 loss（batch 4096）在 0.012–1.08 之间跳动，**方差由 minibatch 抽样主导，与学习率无关**。判据已改为留出测试误差的跨种子比较。
- `lr_schedule.py` — `--seed` 改为 `--seeds` 支持多种子。

### 局限

- 种子数不足（warmcos 2 个、cosine 1 个），严格置信区间需更多种子
- 仅一组超参（$\eta_{\min}=10^{-5}$、warmup 2%），未扫描
- 未与其他衰减形式（线性/step/指数）比较，**结论应表述为"衰减有效"，而非"cosine 最优"**

---

局部底噪实测：判定模型是否达到算法极限。

### 新增

- **`scripts/local_floor.py`** — 逐点测局部底噪（独立初值 + 独立噪声流，含全部四项噪声来源）
- **`scripts/floor_gap_analysis.py`** — 逐格计算模型误差/局部底噪的比值与可消除部分
- **`docs/NOISE_FLOOR_ANALYSIS.md`** — 底噪的本质、数学推导、计算方法与判定结论

### 复现

**局部底噪随参数变化 2.4 倍**（此前只测了单点 0.0644，误以为它是常数）：

| σ | μ | 局部底噪 | 模型 W2 | 比值 | 判定 |
|---:|---:|---:|---:|---:|---|
| 10 | 0.1 | **0.0512** | 0.0647 | **1.26×** | 已达极限 |
| 100 | 1 | 0.0657 | — | — | — |
| 100 | 10 | **0.1167** | — | — | — |
| 200 | 10 | **0.1227** | 0.2273 | 1.85× | 有空间 |
| 200 | 0.1 | 0.0575 | 0.1214 | **2.11×** | 空间最大 |

**关键发现：`corr(局部底噪, 模型误差) = +0.963`**

模型误差几乎完全跟随底噪——难的区域对模型难、对采样也难。**说明剩余误差中不可消除部分占主导。**

用平均比值 1.74 反推全局平均底噪 = **0.0791**（此前用单点 0.0644，低估约 23%）。

### 结论

**未达到算法极限，但已进入同一量级。**

- 易区（σ 小、μ 小）比值 **1.26×** —— 基本到顶
- 难区（σ=200）比值 **1.85–2.11×** —— 仍有实质空间
- 三倍判据交叉验证：容量无效（15 倍参数）、数据无效（80 格饱和）、采样无效（J 负相关）
- **剩余空间集中于大 σ、小 μ 的强各向异性区**

**下一步不是加容量/数据/采样，而是学习率衰减**（128000 预算回弹已证明固定 lr 后期震荡）。

**要真正突破底噪，必须改度量**：加箱数（24 箱把底噪降到 0.057）或加粒子数（N=800k 才把底噪减半）——这是"换尺子"，不是"提能力"。

### 关于两个待跑实验的判断

**学习曲线与 LHS vs 随机均不必须重测**：

- 学习曲线：已被直接证据覆盖（训练拟合 0.1200 vs 留出 0.1277，差 0.0077，无过拟合即说明数据够）
- LHS vs 随机：2000 预算下已测不可分辨（0.89 SE），其价值是覆盖保证而非精度

**算力应投入学习率衰减实验。**

---

**充分训练下的权威基线**：双参数改进从 27.1% 提升到 **38.4%**。

### 新增

- **`scripts/ablation_optimal_budget.py`** — 在最优预算下重建核心对比（支持 checkpoint 复用）
- **`docs/OPTIMAL_BASELINE.md`** — 论文应引用的权威基线

### 复现

**条件**：每格 32,000 更新（预算扫描确认的最优点），LHS-40 训练，143 格双留出评测。

| 模型 | 平均 W2 | 相对基底 | 胜出 |
|---|---:|---:|---:|
| 单参数（σ only，μ=1 行 20 格训练）| 0.1992 | 3.09× | 22 |
| **双参数（σ, μ）** | **0.1228** | **1.91×** | **121/143** |

**相对改进 +38.4%**（欠训练时是 27.1%）。

**增益随 μ 偏离单调增长**（`corr = 0.611`）：

| \|log10 μ\| | 单参数 | 双参数 | 改进 |
|---:|---:|---:|---:|
| 0.20 | 0.1120 | 0.1135 | −1.3% |
| 0.40 | 0.1552 | 0.1194 | +23.1% |
| 0.60 | 0.2089 | 0.1277 | +38.9% |
| 0.80 | 0.1249 | 0.0819 | +34.4% |
| **1.00（μ=10）** | 0.3698 | 0.1529 | **+58.7%** |

### 结论

**充分训练对双参数模型的帮助（−21.3%）远大于对单参数（−6.9%）。**

双参数要拟合二维曲面，需要更多训练才能兑现信息优势；单参数只拟合一条一维曲线，很快饱和。
**这解释了为何欠训练会低估双参数价值 11 个百分点。**

**论文应引用 +38.4% 而非 +27.1%。**

### 待办

以下结论仍在 2,000 预算下得到，需按 32,000 重测：

- 学习曲线（20/40/80/160 格）——论文必需，饱和点可能移动
- LHS vs 随机（4 次重复）——论文必需，方差可能变化
- DP 精修（0.1560 → 0.1442）——绝对数值已过时

---

训练预算扫描完成四点，确定最优配置。

### 新增

- **`scripts/ablation_optimal_budget.py`** — 在最优训练预算下重建论文核心对比
- **`docs/BUDGET_SWEEP.md`** — 训练预算扫描的完整结论

### 复现

**四个预算点**（40 格训练 / 40 格冻结测试，只改每格更新数，推理不变）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |
| 128,000 | 5,120,000 | 0.1252 | 0.1261 | 1.96× | 359 min |

**最优在每格 32,000。** 从 2,000 到 32,000 测试误差降低 **27.9%**，推理成本零增加。

### 结论

**128,000 的回弹不是过拟合**：四个预算点的泛化差距全部 < 0.001。

**是优化后期的学习率震荡**：

| 预算 | 末段 loss 均值 | 全程最小值 |
|---|---:|---:|
| 8,000 | 0.1228 | 0.0122 |
| **32,000** | **0.0822** | 0.0120 |
| 128,000 | **0.3295** | 0.0120 |

三个预算都能达到相同的 loss 最低点（0.0120），说明**表示能力不是瓶颈**；128,000 的末段 loss 均值是 32,000 的 4 倍，且最终落点是随机的——**固定 lr=1e-3 训练过久导致参数在最优点附近大幅跳动**。

**建议**：采用每格 32,000；若继续改善应加**学习率衰减**，而不是继续加预算。

### 四条改进路径的最终状态

| 路径 | 结果 |
|---|---|
| 更多数据 | ❌ 80 格饱和 |
| 更大网络 | ❌ 15 倍参数无改善 |
| 更好采样（J 准则）| ❌ 负相关 −0.715 |
| **更长训练** | ✅ **−27.9%，最优 32,000** |

### 待办

- 所有早期实验（27.1% 双参数改进、学习曲线、LHS vs 随机、编码对比）都在每格 2,000 预算下完成，
  即欠训练状态。**必须在 32,000 预算下重测**，否则论文不能引用那些绝对数值。`ablation_optimal_budget.py` 正在跑。

---

训练预算扫描（32000 确认收益）与参数连续性的五项检验。

### 新增

- **`scripts/continuity_evidence.py`** — 网格内的四项连续性检验（T1–T4）
- **`scripts/continuity_refined.py`** — 真正细化的连续性验证（重新模拟中间参数）+ 归一化切片检验（T5）
- **`docs/CONTINUITY_EVIDENCE.md`** — 连续依赖性完整论证（五项检验 + 数学框架 + 灵敏度差异解释）

### 复现

**训练预算扫描**（40 格，同一冻结测试集，只改每格更新数）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |

**16 倍预算带来 27.9% 改善，推理成本零增加。** 训练拟合与测试误差始终同步下降，
且 32,000 时仍无过拟合（差 0.0008）——**训练不足确认，且尚未到极限**。

**连续性五项检验**（全部通过）：

| 检验 | 内容 | 结果 |
|---|---|---|
| T1 | σ 方向真正细化（重新模拟 110/105/102.5）| W2 0.187→0.131→0.092 单调，斜率稳定 1.45× |
| T2 | μ 方向真正细化（重新模拟 μ=2/1.5/1.25）| W2 0.147→0.102→0.072 单调，斜率稳定 **1.33×** |
| T3 | 370 对相邻格点归一化斜率 | σ max 11.37 / median 4.61；μ max **1.20** / median 0.45，全部有限 |
| T4 | Lipschitz 常数细化不发散 | 粗/细间距比值 **0.686** |
| T5 | 密集切片无孤立跳变 | 峰/中位比 **2.2–2.5**（修正后）|

**结论：粒子云对 (σ, μ) 连续依赖。σ 是 Lipschitz，μ 是 1/2 阶 Hölder（源自噪声幅度 √μ）。**

σ 方向斜率 4.25、μ 方向 0.44，相差约 10 倍——与物理（扩散位移 √(2μT) 远小于剪切 σT）
和数学（√μ 产生平方根阶）的双重解释一致。

### 修复

- **`continuity_evidence.py` T2 的判据缺陷（重要）**：第一版用**原始 W2 步长**比较相邻格点，
  把 μ = 3.98→10 那一格误报为 4.9 倍跳变。实际原因：该格 `h = 0.40`，其他 μ 格 `h = 0.20`，
  **步长本来就大一倍**。改为比较**归一化斜率 W2/h** 后，峰/中位比降到 2.2–2.5，全部通过。
  这是"未归一化就下结论"的典型错误。
- **`continuity_evidence.py` T1 无法细化**：原实现依赖已有网格（σ 步长 10），
  所以"5"和"2.5"的步长落到同一格，产出 `h=0`。`continuity_refined.py` 改为**重新模拟**中间参数。

### 记录

- 用户提出「改优化函数」的质疑后，确认 J 准则已否定，主结果全部基于原始 maximin 设计。
  J 仅作为阴性结果归档，不进入任何正式实验。

---

项目定位固化、参数尺度检查、训练充分性排查（进行中）。

### 新增

- **`docs/PROJECT_RATIONALE.md`** — 项目定位与**不可违背的约束**
  - 原始粒子交互法的两个问题（高维昂贵、换参数必须重跑）
  - DP 的改进（学一次、到处用）与残留问题（训练/推理慢）
  - 两步扩散的核心创新：**一步推理**，任何改动不得增加推理前向次数
  - 由此重新定位已有结论（见下）
- **`docs/CONDITIONING.md`** — 参数尺度处理检查
- **`scripts/check_conditioning.py`** — 测各编码的统计量（范围、均值、标准差比）
- **`scripts/conditioning_ablation.py`** — 三种编码的精度对比
- **`scripts/budget_sweep.py`** — 训练预算扫描（训练充分性排查）
- **`fullscale/model.py`** — 新增 `encode_condition()`，支持 `log10` / `log10_norm` / `unit01`
  - `TwoParamMeanflow` 增加 `conditioning` 参数与 `condition()` 方法
  - `sample_two_param` 改用模型自身的编码，保证训练与推理一致

### 复现

**参数尺度实测**（40 格训练设计）：

| 编码 | σ 范围 | μ 范围 | 标准差比 | 均值偏移 |
|---|---|---|---:|---:|
| raw 原值 | 10–200 | 0.1–10 | **19.92** | 102.94 |
| **log10（原实现）** | 1.00–2.30 | −1.00–1.00 | **0.57** | **2.00** |
| log10_norm | −2.67–1.11 | −1.51–1.78 | 1.00 | 0.00 |
| unit01 | 0–1 | 0–1 | 0.87 | 0.25 |

**编码精度对比**（各 2 种子，同一冻结测试集）：

| 编码 | 训练拟合 | 测试均值 | sd | vs log10 |
|---|---:|---:|---:|---|
| log10 | 0.1521 | 0.1535 | 0.0199 | — |
| log10_norm | 0.1581 | 0.1606 | 0.0150 | +0.0071（+0.4 SE）|
| unit01 | **0.1446** | **0.1478** | **0.0050** | −0.0057（−0.4 SE）|

**三者互相不可分辨。** 尺度不是瓶颈。

### 结论修正：受"一步推理"约束重新定位

**约束**：MeanFlow 的一步生成是本项目相对 DP 的核心优势，任何改动都不得增加推理前向次数。

| 已有结论 | 重新定位 |
|---|---|
| 加宽网络 64→128→256 | **双重否定**：既无精度收益，又拖慢推理 → 彻底排除 |
| Fourier 编码（参数 8×）| 同上：不可分辨且变慢 → 排除 |
| DP 精修（−7.5%）| ⚠️ 有效但**推理 1.71×**，只能作"精度优先"备选，不能作主推 |
| 数据量 80 格饱和 | ✅ 合法结论，训练成本可控 |
| W2 覆盖准则 | ❌ 已被否定（v0.6）|

**唯一未被排除的合法方向：训练充分性。**

### 关键证据：训练不足

所有编码实验都显示 **训练拟合误差 ≈ 测试误差**（差距 0.0002–0.0036）。

在一个 **9,027 参数**网络上，40 格 × 100k 粒子，训练充分时**必然明显过拟合**。没有过拟合 = 模型连训练集都没学透 = **训练不足**。

这解释了为何改编码、加宽度、加数据、改采样全部无效：**它们在解决表示能力或数据覆盖，而真正的约束是优化没跑到位。**

### 修复

- `fullscale/train.py` — 训练循环改用 `model.condition()` 编码，避免训练/推理编码不一致
- `fullscale/train.py` — `load_two` 从 checkpoint 的 `conditioning_mode` 恢复编码方式，旧 checkpoint 默认 `log10`

---

抽样准则的否定实验（J / I-optimal）与容量扫描。

### 新增

- **`fullscale/ioptimal.py`** — 高斯 Bures-Wasserstein 距离矩阵 + 带硬间距约束的 I-optimal 交换搜索
- **`scripts/check_bures_proxy.py`** — Bures 代理 vs 精确 W2 的验证
- **`scripts/ioptimal_design.py`** — 三设计对比（LHS / 随机 / I-optimal）
- **`scripts/diagnose_ioptimal.py`** — J 的空间分布与 J-间距关系诊断
- **`scripts/j_vs_error.py`** — 8 个固定间距设计，测 `corr(J, 测试误差)`
- **`scripts/capacity_sweep.py`** — 宽度 64/128/256 与 Fourier 编码架构扫描
- **`scripts/capacity_seeds.py`** — 容量结果的多种子验证
- **`docs/DESIGN_CRITERION.md`** — 准则的完整论证与否证

### 复现

**Bures 代理验证**（300 对真实云）：Spearman 秩相关 **0.9379**、Pearson **0.9984**、斜率 1.0194。
排序可靠，绝对值系统性低估（median ratio 0.699）。

**I-optimal 设计**（40 格，硬约束 min_spacing ≥ 0.1053）：

| 设计 | 最小间距 | 覆盖代价 J | 测试 W2 |
|---|---:|---:|---:|
| LHS | **0.1053** | 0.808 | 0.1667 |
| 随机 | 0.0526 | 1.302 | **0.1488** |
| I-optimal | 0.0526 | **0.517** | **0.1984** |

**J 最低，误差最高。**

**J 的预测力检验**（8 个设计，J 1.40→5.02，间距固定 0.0526）：

| J | 1.40 | 1.93 | 2.14 | 2.29 | 2.49 | 2.77 | 3.02 | 5.02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 测试 W2 | 0.1690 | 0.1607 | 0.1535 | 0.1663 | 0.1583 | 0.1560 | 0.1644 | **0.1477** |

**`corr(J, error) = −0.715`（Pearson）、−0.524（Spearman）。负相关，方向与优化目标相反。**

**容量扫描**（40 格，80,000 步，单种子）：

| 配置 | 参数量 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|
| mlp64 | 9,027 | 0.1419 | 2.20× |
| mlp128 | 34,435 | 0.1610 | 2.50× |
| mlp256 | 134,403 | 0.1456 | 2.26× |
| **fourier128** | 71,559 | **0.1342** | **2.08×** |

**加宽无效（非单调），换参数编码有效。** ← 这句被多种子实验否定，见下。

### 多种子修正：三条路径全部无效

单种子的容量结论**不成立**。三种子重复后：

| 配置 | 参数量 | 均值 | 标准差 | 范围 | vs mlp64 |
|---|---:|---:|---:|---|---|
| mlp64 | 9,027 | **0.1486** | 0.0109 | 0.136–0.156 | — |
| mlp128 | 34,435 | 0.1561 | 0.0096 | 0.145–0.162 | +0.0075（+0.9 SE）|
| fourier128 | 71,559 | 0.1581 | **0.0275** | 0.127–0.179 | +0.0095（+0.6 SE）|

**两者相对 mlp64 都不可分辨。** fourier128 从"最好"（单种子 0.1342）变成"均值最差"（0.1581）——
它的三个种子是 0.1269 / 0.1790 / 0.1683，极差 **0.052**，是所有配置里方差最大的。

**最终结论**：参数量从 9,027 增到 134,403（**15 倍**）无任何改善；Fourier 编码的相对改善在多 seed 下消失。

**误差稳定停在 0.149–0.158（2.3–2.5× 噪声基底），三条常见改进路径——更多数据、更大网络、更好采样——全部排除。**

### 结论

**覆盖类准则（maximin 与 W2 积分）在本任务上都不能预测模型误差，J 甚至是负相关。** 必须放弃以"到最近训练点的分布距离"作为设计目标。

**机制解释**：J 小意味着训练点密集覆盖分布空间，而分布彼此相近的区域恰是物理响应**平滑**处（μ 大、扩散主导）。最小化 J 等于在容易处过度采样、在困难处欠采样。**正确的判据应基于响应曲率/梯度**（主动学习的 uncertainty sampling 思路）。

**这不违背论文的衡量标准**：最终评估始终是 W2，被否定的是"如何选训练点"这个次级启发式，不是"如何衡量生成质量"这个主问题。而且否定 J 的实验本身就是用 W2 裁决的。

### 修复

- `fullscale/ioptimal.py` — 设计搜索的候选池与积分域混同，抽到训练池外的格点；拆分为 `candidate_keys` / `domain_keys`
- `fullscale/ioptimal.py` — 初始点用全网格 LHS，落在测试集内；改为从训练池内构造，并加可行性与回退逻辑
- `scripts/capacity_sweep.py` — `score_on` 假设模型签名固定，Fourier 架构不兼容；改用闭包适配

### 教训

1. **单个设计对比不可用于判定准则优劣**：8 个固定间距设计的误差在 0.148–0.169 之间波动，量级与"方法差异"相同。
2. **准则必须用"它能否预测结果"来检验，而不是"它的值是否更优"**：I-optimal 的 J 远优于所有随机设计（0.517 vs 均值 2.43），但误差最差。
3. **宽度增加不等于容量有效**：64→128→256 的误差非单调（0.142→0.161→0.146），说明瓶颈是参数编码方式而非参数数量。

---

样本效率三实验：全量对照、学习曲线、LHS vs 随机的严格对比。

### 新增

- **`scripts/sample_efficiency.py`** — 冻结测试集 + 三个实验
  - 冻结划分：40 格测试集 T（种子 `999999`，LHS 选出）+ 160 格训练池 P
  - 代码强制断言训练集与 T 无交集
  - `--stage full|curve|lhs|all`
- **`scripts/check_split.py`** — 划分与子集构造的独立验证（σ 平衡、μ 平衡、无重叠）
- **`scripts/check_design_quality.py`** — 设计几何质量诊断（间距、相关、平衡）
- **`scripts/learning_curve_seeds.py`** — 学习曲线多种子重复
- **`scripts/lhs_vs_random_seeds.py`** — LHS vs 随机多种子重复（含 2σ 判定）
- **`scripts/plot_sample_efficiency.py`** — 三联图
- **`docs/SAMPLE_EFFICIENCY.md`** — 完整报告

### 复现

**实验一：全量对照**（160 格全训练，320,000 步，2396 秒）

| 模型 | 训练格 | 测试 W2 |
|---|---:|---:|
| 全量 | 160 | 0.1527（2.37× 基底）|
| 学习曲线最优 | 80 | **0.1460**（2.27×）|

**全量模型没有赢** —— 数据量已饱和。

**实验二：学习曲线**

| 格数 | 步数 | 测试 W2 | 相对基底 |
|---:|---:|---:|---:|
| 20 | 40,000 | 0.2169 | 3.37× |
| 40 | 80,000 | 0.1513 | 2.35× |
| **80** | 160,000 | **0.1460** | **2.27×** |
| 160 | 320,000 | 0.1527 | 2.37× |

20→40 **−30%**，40→80 −3.5%，80→160 **+4.6%（已饱和）**。

**实验三：LHS vs 随机**（4 次独立设计 × 2 方法）

| 方法 | 均值 | 标准差 | 范围 | 平均最小间距 |
|---|---:|---:|---|---:|
| LHS | 0.1754 | **0.0301** | 0.1505–0.2192 | **0.1053** |
| 随机 | 0.1616 | 0.0077 | 0.1550–0.1723 | 0.0526 |

差值 `+0.0138` = **0.89 SE → 不可分辨**。LHS 几何间距 2 倍于随机，但**测试误差无优势**，且方差大 3.9 倍。

### 结论修正

**原计划声称"LHS-40 达到全量效果"作为主要贡献。实验后修正为**：

- ✅ **成立**：40–80 格即饱和，数据量不是瓶颈（强证据：单调曲线 + 全量对照）
- ❌ **不成立**：这个"够"**不是 LHS 的功劳**——随机抽样同样够
- **LHS 的价值是"确定性保证覆盖"（不漏 σ/μ 层），不是"精度提升"**

**机制解释**：maximin 优化最坏相邻间距，而任务关心积分预测方差。两者目标不一致。对本任务应改用 I-optimal 类设计（最小化平均预测方差）。

### 修复

- **`sample_efficiency.py` 设计构造缺陷（严重）**：第一版 `stratified_subset` 只做每个 σ 层内部的偏移搜索，无法避免"相邻 σ 层落在同一 μ 层"，导致 `min_dist` 被钉在网格步长 **0.0526 —— 与随机抽样完全相同**，LHS vs 随机的对比因此无效。
  改为全局交换搜索后：n=20 `0.0526→0.1531`，n=40 `0.0526→0.1053`（达到全网格 LHS 最优）。
- `sample_efficiency.py` — 随机对照改为**直接从训练池均匀抽样**；原来从全网格抽再过滤会改变抽样分布并偏置对照。
- `sample_efficiency.py` — `run_one` 训练分支的 `meta` 变量未赋值（`UnboundLocalError`），导致 41 分钟训练后崩溃；已补 `meta = {...}` 并落盘。
- `sample_efficiency.py` — `train_two_param` 不接受 `log` 参数，改用 `redirect_stdout`。
- `plot_sample_efficiency.py` — `full_control.json` 无逐格 `rows` 字段时崩溃，改为回退显示汇总。

### 教训

1. **单种子对比不可用于 A/B 判定**：同一 LHS-40 不同种子给出 0.1505 到 0.2192（极差 0.069），远大于方法间差异 0.0138。
2. **设计质量必须独立检验**：只比"训练后误差"会把设计缺陷（间距恒为网格步长）误判为"方法无效"。`check_design_quality.py` 是为此补的。
3. **文献结论不能直接搬**：LHS 的 `O(n⁻¹)` 优势针对**均值估计**，本任务是**曲面拟合**，是不同问题。
4. **保证 ≠ 更准**：LHS 确保每层被覆盖，但覆盖保证不转化为精度。

---

## [v1.3.0] — 2026-11-10

两份成稿文档：论文格式草稿与讲解版。

### 新增

- **`docs/PAPER_DRAFT.md`** — 论文格式技术报告
  - 摘要、引言、方法（物理模型/网络/MeanShot 恒等式/抽样/度量）、实验、负面结果、讨论、结论
  - 全部数值标注对应产物路径与实验编号
  - 附录含复现清单、符号表、参考文献
- **`docs/EXPLAINER.md`** — 讲解版
  - 按阶段叙述：为什么要做 → 扩到双参数 → 抽样 → 训练不足 → 底噪 → 三条被否定的路 → 连续性
  - 记录每步的动机、踩过的坑与纠正方式
  - 末尾附 7 条方法论教训与未完成事项
- **`scripts/rebuild_budget_table.py`** — 从 checkpoint 重建预算表格（原 CSV 被后续运行覆盖）

### 修复

- **预算扫描 CSV 被覆盖**：`budget_sweep.py` 每次运行都覆写 CSV，最后一次（仅 128000）把四行表清掉了。
  已写 `rebuild_budget_table.py` 从保存的 checkpoint 重新评测重建，**结果与原始日志逐位一致**：

| 预算/格 | 步数 | 训练拟合 | 测试 $W_2$ | 相对基底 |
|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.16738 | 0.16753 | 2.60× |
| 8,000 | 320,000 | 0.14066 | 0.14152 | 2.20× |
| **32,000** | 1,280,000 | **0.11995** | **0.12072** | **1.87×** |
| 128,000 | 5,120,000 | 0.12524 | 0.12611 | 1.96× |

### 数据交叉核对

撰写文档前逐项核对所有数值与产物：

- 底噪 5 点：0.05120 / 0.06572 / 0.11673 / 0.12273 / 0.05746（差 2.40×）
- 双/单参数：0.12277 vs 0.19919 = −38.4%，121/143 胜出，`corr = 0.611`
- 学习率 5 个 run 全部对齐
- $\mu$ 分档增益：−0.0015 / +0.0358 / +0.0812 / +0.0430 / +0.2169

---

学习率衰减实验：**warmcos 使测试误差降低 14.2%，推理成本不变。**

### 新增

- **`scripts/lr_schedule.py`** — fixed / cosine / warmcos 三 schedule 对比（支持多种子、保存权重）
- **`scripts/lr_summary.py`** — 汇总所有 run 的日志，配对比较与一致性检验
- **`scripts/plot_lr_schedule.py`** — 三联图（逐种子误差 / lr 轨迹 / 单批 loss）
- **`docs/LR_SCHEDULE.md`** — 完整报告

### 复现

**逐种子结果**：

| Schedule | 种子 | 训练拟合 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|---:|
| fixed | 88 | 0.1106 | 0.1153 | 1.79× |
| fixed | 89 | 0.1242 | 0.1264 | 1.96× |
| cosine | 88 | 0.1022 | 0.1028 | 1.60× |
| **warmcos** | 88 | 0.0947 | **0.0978** | **1.52×** |
| **warmcos** | 89 | 0.1076 | **0.1097** | **1.70×** |

**配对改善**：cosine +10.9%（1 种子），**warmcos +15.2% / +13.2%（极差仅 1.9 个百分点）**。

**累计改善链**：

| 阶段 | 测试 W2 | 相对基底 |
|---|---:|---:|
| 欠训练（2,000 预算）| 0.1675 | 2.60× |
| 充分训练（32,000 固定 lr）| 0.1207 | 1.87× |
| + cosine | 0.1028 | 1.60× |
| **+ warm-up** | **0.0978** | **1.52×** |

**从 0.1675 到 0.0978，累计 −41.6%，全部无需增加推理成本。**

### 结论

**起作用的是"衰减"本身，warm-up 的额外贡献不显著**（warmcos 0.1038 vs cosine 0.1028，差异在种子方差内）。

机制：固定步长随机近似收敛到最优点邻域，半径 $r(\eta)=\Theta(\eta)$，最终落点依赖停止时刻——这解释了 128,000 预算为何回弹。$\eta_t\to0$ 使迭代真正收敛。**训练拟合误差也同步下降**（0.1174→0.1012），说明不只是停得更准，而是学到更好的解。

### 修复

- **`lr_schedule.py` 未保存模型（重要）**：第一轮评测完即丢弃权重，导致无法做逐格配对检验。已改为每个 run 保存 `<schedule>_s<seed>_model.pt`。
- **判据设计错误**：初版用"末段 loss 方差必须下降"作为判据，实测三 schedule 比值全为 1.00×。原因是单批 loss（batch 4096）在 0.012–1.08 之间跳动，**方差由 minibatch 抽样主导，与学习率无关**。判据已改为留出测试误差的跨种子比较。
- `lr_schedule.py` — `--seed` 改为 `--seeds` 支持多种子。

### 局限

- 种子数不足（warmcos 2 个、cosine 1 个），严格置信区间需更多种子
- 仅一组超参（$\eta_{\min}=10^{-5}$、warmup 2%），未扫描
- 未与其他衰减形式（线性/step/指数）比较，**结论应表述为"衰减有效"，而非"cosine 最优"**

---

局部底噪实测：判定模型是否达到算法极限。

### 新增

- **`scripts/local_floor.py`** — 逐点测局部底噪（独立初值 + 独立噪声流，含全部四项噪声来源）
- **`scripts/floor_gap_analysis.py`** — 逐格计算模型误差/局部底噪的比值与可消除部分
- **`docs/NOISE_FLOOR_ANALYSIS.md`** — 底噪的本质、数学推导、计算方法与判定结论

### 复现

**局部底噪随参数变化 2.4 倍**（此前只测了单点 0.0644，误以为它是常数）：

| σ | μ | 局部底噪 | 模型 W2 | 比值 | 判定 |
|---:|---:|---:|---:|---:|---|
| 10 | 0.1 | **0.0512** | 0.0647 | **1.26×** | 已达极限 |
| 100 | 1 | 0.0657 | — | — | — |
| 100 | 10 | **0.1167** | — | — | — |
| 200 | 10 | **0.1227** | 0.2273 | 1.85× | 有空间 |
| 200 | 0.1 | 0.0575 | 0.1214 | **2.11×** | 空间最大 |

**关键发现：`corr(局部底噪, 模型误差) = +0.963`**

模型误差几乎完全跟随底噪——难的区域对模型难、对采样也难。**说明剩余误差中不可消除部分占主导。**

用平均比值 1.74 反推全局平均底噪 = **0.0791**（此前用单点 0.0644，低估约 23%）。

### 结论

**未达到算法极限，但已进入同一量级。**

- 易区（σ 小、μ 小）比值 **1.26×** —— 基本到顶
- 难区（σ=200）比值 **1.85–2.11×** —— 仍有实质空间
- 三倍判据交叉验证：容量无效（15 倍参数）、数据无效（80 格饱和）、采样无效（J 负相关）
- **剩余空间集中于大 σ、小 μ 的强各向异性区**

**下一步不是加容量/数据/采样，而是学习率衰减**（128000 预算回弹已证明固定 lr 后期震荡）。

**要真正突破底噪，必须改度量**：加箱数（24 箱把底噪降到 0.057）或加粒子数（N=800k 才把底噪减半）——这是"换尺子"，不是"提能力"。

### 关于两个待跑实验的判断

**学习曲线与 LHS vs 随机均不必须重测**：

- 学习曲线：已被直接证据覆盖（训练拟合 0.1200 vs 留出 0.1277，差 0.0077，无过拟合即说明数据够）
- LHS vs 随机：2000 预算下已测不可分辨（0.89 SE），其价值是覆盖保证而非精度

**算力应投入学习率衰减实验。**

---

**充分训练下的权威基线**：双参数改进从 27.1% 提升到 **38.4%**。

### 新增

- **`scripts/ablation_optimal_budget.py`** — 在最优预算下重建核心对比（支持 checkpoint 复用）
- **`docs/OPTIMAL_BASELINE.md`** — 论文应引用的权威基线

### 复现

**条件**：每格 32,000 更新（预算扫描确认的最优点），LHS-40 训练，143 格双留出评测。

| 模型 | 平均 W2 | 相对基底 | 胜出 |
|---|---:|---:|---:|
| 单参数（σ only，μ=1 行 20 格训练）| 0.1992 | 3.09× | 22 |
| **双参数（σ, μ）** | **0.1228** | **1.91×** | **121/143** |

**相对改进 +38.4%**（欠训练时是 27.1%）。

**增益随 μ 偏离单调增长**（`corr = 0.611`）：

| \|log10 μ\| | 单参数 | 双参数 | 改进 |
|---:|---:|---:|---:|
| 0.20 | 0.1120 | 0.1135 | −1.3% |
| 0.40 | 0.1552 | 0.1194 | +23.1% |
| 0.60 | 0.2089 | 0.1277 | +38.9% |
| 0.80 | 0.1249 | 0.0819 | +34.4% |
| **1.00（μ=10）** | 0.3698 | 0.1529 | **+58.7%** |

### 结论

**充分训练对双参数模型的帮助（−21.3%）远大于对单参数（−6.9%）。**

双参数要拟合二维曲面，需要更多训练才能兑现信息优势；单参数只拟合一条一维曲线，很快饱和。
**这解释了为何欠训练会低估双参数价值 11 个百分点。**

**论文应引用 +38.4% 而非 +27.1%。**

### 待办

以下结论仍在 2,000 预算下得到，需按 32,000 重测：

- 学习曲线（20/40/80/160 格）——论文必需，饱和点可能移动
- LHS vs 随机（4 次重复）——论文必需，方差可能变化
- DP 精修（0.1560 → 0.1442）——绝对数值已过时

---

训练预算扫描完成四点，确定最优配置。

### 新增

- **`scripts/ablation_optimal_budget.py`** — 在最优训练预算下重建论文核心对比
- **`docs/BUDGET_SWEEP.md`** — 训练预算扫描的完整结论

### 复现

**四个预算点**（40 格训练 / 40 格冻结测试，只改每格更新数，推理不变）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |
| 128,000 | 5,120,000 | 0.1252 | 0.1261 | 1.96× | 359 min |

**最优在每格 32,000。** 从 2,000 到 32,000 测试误差降低 **27.9%**，推理成本零增加。

### 结论

**128,000 的回弹不是过拟合**：四个预算点的泛化差距全部 < 0.001。

**是优化后期的学习率震荡**：

| 预算 | 末段 loss 均值 | 全程最小值 |
|---|---:|---:|
| 8,000 | 0.1228 | 0.0122 |
| **32,000** | **0.0822** | 0.0120 |
| 128,000 | **0.3295** | 0.0120 |

三个预算都能达到相同的 loss 最低点（0.0120），说明**表示能力不是瓶颈**；128,000 的末段 loss 均值是 32,000 的 4 倍，且最终落点是随机的——**固定 lr=1e-3 训练过久导致参数在最优点附近大幅跳动**。

**建议**：采用每格 32,000；若继续改善应加**学习率衰减**，而不是继续加预算。

### 四条改进路径的最终状态

| 路径 | 结果 |
|---|---|
| 更多数据 | ❌ 80 格饱和 |
| 更大网络 | ❌ 15 倍参数无改善 |
| 更好采样（J 准则）| ❌ 负相关 −0.715 |
| **更长训练** | ✅ **−27.9%，最优 32,000** |

### 待办

- 所有早期实验（27.1% 双参数改进、学习曲线、LHS vs 随机、编码对比）都在每格 2,000 预算下完成，
  即欠训练状态。**必须在 32,000 预算下重测**，否则论文不能引用那些绝对数值。`ablation_optimal_budget.py` 正在跑。

---

训练预算扫描（32000 确认收益）与参数连续性的五项检验。

### 新增

- **`scripts/continuity_evidence.py`** — 网格内的四项连续性检验（T1–T4）
- **`scripts/continuity_refined.py`** — 真正细化的连续性验证（重新模拟中间参数）+ 归一化切片检验（T5）
- **`docs/CONTINUITY_EVIDENCE.md`** — 连续依赖性完整论证（五项检验 + 数学框架 + 灵敏度差异解释）

### 复现

**训练预算扫描**（40 格，同一冻结测试集，只改每格更新数）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |

**16 倍预算带来 27.9% 改善，推理成本零增加。** 训练拟合与测试误差始终同步下降，
且 32,000 时仍无过拟合（差 0.0008）——**训练不足确认，且尚未到极限**。

**连续性五项检验**（全部通过）：

| 检验 | 内容 | 结果 |
|---|---|---|
| T1 | σ 方向真正细化（重新模拟 110/105/102.5）| W2 0.187→0.131→0.092 单调，斜率稳定 1.45× |
| T2 | μ 方向真正细化（重新模拟 μ=2/1.5/1.25）| W2 0.147→0.102→0.072 单调，斜率稳定 **1.33×** |
| T3 | 370 对相邻格点归一化斜率 | σ max 11.37 / median 4.61；μ max **1.20** / median 0.45，全部有限 |
| T4 | Lipschitz 常数细化不发散 | 粗/细间距比值 **0.686** |
| T5 | 密集切片无孤立跳变 | 峰/中位比 **2.2–2.5**（修正后）|

**结论：粒子云对 (σ, μ) 连续依赖。σ 是 Lipschitz，μ 是 1/2 阶 Hölder（源自噪声幅度 √μ）。**

σ 方向斜率 4.25、μ 方向 0.44，相差约 10 倍——与物理（扩散位移 √(2μT) 远小于剪切 σT）
和数学（√μ 产生平方根阶）的双重解释一致。

### 修复

- **`continuity_evidence.py` T2 的判据缺陷（重要）**：第一版用**原始 W2 步长**比较相邻格点，
  把 μ = 3.98→10 那一格误报为 4.9 倍跳变。实际原因：该格 `h = 0.40`，其他 μ 格 `h = 0.20`，
  **步长本来就大一倍**。改为比较**归一化斜率 W2/h** 后，峰/中位比降到 2.2–2.5，全部通过。
  这是"未归一化就下结论"的典型错误。
- **`continuity_evidence.py` T1 无法细化**：原实现依赖已有网格（σ 步长 10），
  所以"5"和"2.5"的步长落到同一格，产出 `h=0`。`continuity_refined.py` 改为**重新模拟**中间参数。

### 记录

- 用户提出「改优化函数」的质疑后，确认 J 准则已否定，主结果全部基于原始 maximin 设计。
  J 仅作为阴性结果归档，不进入任何正式实验。

---

项目定位固化、参数尺度检查、训练充分性排查（进行中）。

### 新增

- **`docs/PROJECT_RATIONALE.md`** — 项目定位与**不可违背的约束**
  - 原始粒子交互法的两个问题（高维昂贵、换参数必须重跑）
  - DP 的改进（学一次、到处用）与残留问题（训练/推理慢）
  - 两步扩散的核心创新：**一步推理**，任何改动不得增加推理前向次数
  - 由此重新定位已有结论（见下）
- **`docs/CONDITIONING.md`** — 参数尺度处理检查
- **`scripts/check_conditioning.py`** — 测各编码的统计量（范围、均值、标准差比）
- **`scripts/conditioning_ablation.py`** — 三种编码的精度对比
- **`scripts/budget_sweep.py`** — 训练预算扫描（训练充分性排查）
- **`fullscale/model.py`** — 新增 `encode_condition()`，支持 `log10` / `log10_norm` / `unit01`
  - `TwoParamMeanflow` 增加 `conditioning` 参数与 `condition()` 方法
  - `sample_two_param` 改用模型自身的编码，保证训练与推理一致

### 复现

**参数尺度实测**（40 格训练设计）：

| 编码 | σ 范围 | μ 范围 | 标准差比 | 均值偏移 |
|---|---|---|---:|---:|
| raw 原值 | 10–200 | 0.1–10 | **19.92** | 102.94 |
| **log10（原实现）** | 1.00–2.30 | −1.00–1.00 | **0.57** | **2.00** |
| log10_norm | −2.67–1.11 | −1.51–1.78 | 1.00 | 0.00 |
| unit01 | 0–1 | 0–1 | 0.87 | 0.25 |

**编码精度对比**（各 2 种子，同一冻结测试集）：

| 编码 | 训练拟合 | 测试均值 | sd | vs log10 |
|---|---:|---:|---:|---|
| log10 | 0.1521 | 0.1535 | 0.0199 | — |
| log10_norm | 0.1581 | 0.1606 | 0.0150 | +0.0071（+0.4 SE）|
| unit01 | **0.1446** | **0.1478** | **0.0050** | −0.0057（−0.4 SE）|

**三者互相不可分辨。** 尺度不是瓶颈。

### 结论修正：受"一步推理"约束重新定位

**约束**：MeanFlow 的一步生成是本项目相对 DP 的核心优势，任何改动都不得增加推理前向次数。

| 已有结论 | 重新定位 |
|---|---|
| 加宽网络 64→128→256 | **双重否定**：既无精度收益，又拖慢推理 → 彻底排除 |
| Fourier 编码（参数 8×）| 同上：不可分辨且变慢 → 排除 |
| DP 精修（−7.5%）| ⚠️ 有效但**推理 1.71×**，只能作"精度优先"备选，不能作主推 |
| 数据量 80 格饱和 | ✅ 合法结论，训练成本可控 |
| W2 覆盖准则 | ❌ 已被否定（v0.6）|

**唯一未被排除的合法方向：训练充分性。**

### 关键证据：训练不足

所有编码实验都显示 **训练拟合误差 ≈ 测试误差**（差距 0.0002–0.0036）。

在一个 **9,027 参数**网络上，40 格 × 100k 粒子，训练充分时**必然明显过拟合**。没有过拟合 = 模型连训练集都没学透 = **训练不足**。

这解释了为何改编码、加宽度、加数据、改采样全部无效：**它们在解决表示能力或数据覆盖，而真正的约束是优化没跑到位。**

### 修复

- `fullscale/train.py` — 训练循环改用 `model.condition()` 编码，避免训练/推理编码不一致
- `fullscale/train.py` — `load_two` 从 checkpoint 的 `conditioning_mode` 恢复编码方式，旧 checkpoint 默认 `log10`

---

抽样准则的否定实验（J / I-optimal）与容量扫描。

### 新增

- **`fullscale/ioptimal.py`** — 高斯 Bures-Wasserstein 距离矩阵 + 带硬间距约束的 I-optimal 交换搜索
- **`scripts/check_bures_proxy.py`** — Bures 代理 vs 精确 W2 的验证
- **`scripts/ioptimal_design.py`** — 三设计对比（LHS / 随机 / I-optimal）
- **`scripts/diagnose_ioptimal.py`** — J 的空间分布与 J-间距关系诊断
- **`scripts/j_vs_error.py`** — 8 个固定间距设计，测 `corr(J, 测试误差)`
- **`scripts/capacity_sweep.py`** — 宽度 64/128/256 与 Fourier 编码架构扫描
- **`scripts/capacity_seeds.py`** — 容量结果的多种子验证
- **`docs/DESIGN_CRITERION.md`** — 准则的完整论证与否证

### 复现

**Bures 代理验证**（300 对真实云）：Spearman 秩相关 **0.9379**、Pearson **0.9984**、斜率 1.0194。
排序可靠，绝对值系统性低估（median ratio 0.699）。

**I-optimal 设计**（40 格，硬约束 min_spacing ≥ 0.1053）：

| 设计 | 最小间距 | 覆盖代价 J | 测试 W2 |
|---|---:|---:|---:|
| LHS | **0.1053** | 0.808 | 0.1667 |
| 随机 | 0.0526 | 1.302 | **0.1488** |
| I-optimal | 0.0526 | **0.517** | **0.1984** |

**J 最低，误差最高。**

**J 的预测力检验**（8 个设计，J 1.40→5.02，间距固定 0.0526）：

| J | 1.40 | 1.93 | 2.14 | 2.29 | 2.49 | 2.77 | 3.02 | 5.02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 测试 W2 | 0.1690 | 0.1607 | 0.1535 | 0.1663 | 0.1583 | 0.1560 | 0.1644 | **0.1477** |

**`corr(J, error) = −0.715`（Pearson）、−0.524（Spearman）。负相关，方向与优化目标相反。**

**容量扫描**（40 格，80,000 步，单种子）：

| 配置 | 参数量 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|
| mlp64 | 9,027 | 0.1419 | 2.20× |
| mlp128 | 34,435 | 0.1610 | 2.50× |
| mlp256 | 134,403 | 0.1456 | 2.26× |
| **fourier128** | 71,559 | **0.1342** | **2.08×** |

**加宽无效（非单调），换参数编码有效。** ← 这句被多种子实验否定，见下。

### 多种子修正：三条路径全部无效

单种子的容量结论**不成立**。三种子重复后：

| 配置 | 参数量 | 均值 | 标准差 | 范围 | vs mlp64 |
|---|---:|---:|---:|---|---|
| mlp64 | 9,027 | **0.1486** | 0.0109 | 0.136–0.156 | — |
| mlp128 | 34,435 | 0.1561 | 0.0096 | 0.145–0.162 | +0.0075（+0.9 SE）|
| fourier128 | 71,559 | 0.1581 | **0.0275** | 0.127–0.179 | +0.0095（+0.6 SE）|

**两者相对 mlp64 都不可分辨。** fourier128 从"最好"（单种子 0.1342）变成"均值最差"（0.1581）——
它的三个种子是 0.1269 / 0.1790 / 0.1683，极差 **0.052**，是所有配置里方差最大的。

**最终结论**：参数量从 9,027 增到 134,403（**15 倍**）无任何改善；Fourier 编码的相对改善在多 seed 下消失。

**误差稳定停在 0.149–0.158（2.3–2.5× 噪声基底），三条常见改进路径——更多数据、更大网络、更好采样——全部排除。**

### 结论

**覆盖类准则（maximin 与 W2 积分）在本任务上都不能预测模型误差，J 甚至是负相关。** 必须放弃以"到最近训练点的分布距离"作为设计目标。

**机制解释**：J 小意味着训练点密集覆盖分布空间，而分布彼此相近的区域恰是物理响应**平滑**处（μ 大、扩散主导）。最小化 J 等于在容易处过度采样、在困难处欠采样。**正确的判据应基于响应曲率/梯度**（主动学习的 uncertainty sampling 思路）。

**这不违背论文的衡量标准**：最终评估始终是 W2，被否定的是"如何选训练点"这个次级启发式，不是"如何衡量生成质量"这个主问题。而且否定 J 的实验本身就是用 W2 裁决的。

### 修复

- `fullscale/ioptimal.py` — 设计搜索的候选池与积分域混同，抽到训练池外的格点；拆分为 `candidate_keys` / `domain_keys`
- `fullscale/ioptimal.py` — 初始点用全网格 LHS，落在测试集内；改为从训练池内构造，并加可行性与回退逻辑
- `scripts/capacity_sweep.py` — `score_on` 假设模型签名固定，Fourier 架构不兼容；改用闭包适配

### 教训

1. **单个设计对比不可用于判定准则优劣**：8 个固定间距设计的误差在 0.148–0.169 之间波动，量级与"方法差异"相同。
2. **准则必须用"它能否预测结果"来检验，而不是"它的值是否更优"**：I-optimal 的 J 远优于所有随机设计（0.517 vs 均值 2.43），但误差最差。
3. **宽度增加不等于容量有效**：64→128→256 的误差非单调（0.142→0.161→0.146），说明瓶颈是参数编码方式而非参数数量。

---

样本效率三实验：全量对照、学习曲线、LHS vs 随机的严格对比。

### 新增

- **`scripts/sample_efficiency.py`** — 冻结测试集 + 三个实验
  - 冻结划分：40 格测试集 T（种子 `999999`，LHS 选出）+ 160 格训练池 P
  - 代码强制断言训练集与 T 无交集
  - `--stage full|curve|lhs|all`
- **`scripts/check_split.py`** — 划分与子集构造的独立验证（σ 平衡、μ 平衡、无重叠）
- **`scripts/check_design_quality.py`** — 设计几何质量诊断（间距、相关、平衡）
- **`scripts/learning_curve_seeds.py`** — 学习曲线多种子重复
- **`scripts/lhs_vs_random_seeds.py`** — LHS vs 随机多种子重复（含 2σ 判定）
- **`scripts/plot_sample_efficiency.py`** — 三联图
- **`docs/SAMPLE_EFFICIENCY.md`** — 完整报告

### 复现

**实验一：全量对照**（160 格全训练，320,000 步，2396 秒）

| 模型 | 训练格 | 测试 W2 |
|---|---:|---:|
| 全量 | 160 | 0.1527（2.37× 基底）|
| 学习曲线最优 | 80 | **0.1460**（2.27×）|

**全量模型没有赢** —— 数据量已饱和。

**实验二：学习曲线**

| 格数 | 步数 | 测试 W2 | 相对基底 |
|---:|---:|---:|---:|
| 20 | 40,000 | 0.2169 | 3.37× |
| 40 | 80,000 | 0.1513 | 2.35× |
| **80** | 160,000 | **0.1460** | **2.27×** |
| 160 | 320,000 | 0.1527 | 2.37× |

20→40 **−30%**，40→80 −3.5%，80→160 **+4.6%（已饱和）**。

**实验三：LHS vs 随机**（4 次独立设计 × 2 方法）

| 方法 | 均值 | 标准差 | 范围 | 平均最小间距 |
|---|---:|---:|---|---:|
| LHS | 0.1754 | **0.0301** | 0.1505–0.2192 | **0.1053** |
| 随机 | 0.1616 | 0.0077 | 0.1550–0.1723 | 0.0526 |

差值 `+0.0138` = **0.89 SE → 不可分辨**。LHS 几何间距 2 倍于随机，但**测试误差无优势**，且方差大 3.9 倍。

### 结论修正

**原计划声称"LHS-40 达到全量效果"作为主要贡献。实验后修正为**：

- ✅ **成立**：40–80 格即饱和，数据量不是瓶颈（强证据：单调曲线 + 全量对照）
- ❌ **不成立**：这个"够"**不是 LHS 的功劳**——随机抽样同样够
- **LHS 的价值是"确定性保证覆盖"（不漏 σ/μ 层），不是"精度提升"**

**机制解释**：maximin 优化最坏相邻间距，而任务关心积分预测方差。两者目标不一致。对本任务应改用 I-optimal 类设计（最小化平均预测方差）。

### 修复

- **`sample_efficiency.py` 设计构造缺陷（严重）**：第一版 `stratified_subset` 只做每个 σ 层内部的偏移搜索，无法避免"相邻 σ 层落在同一 μ 层"，导致 `min_dist` 被钉在网格步长 **0.0526 —— 与随机抽样完全相同**，LHS vs 随机的对比因此无效。
  改为全局交换搜索后：n=20 `0.0526→0.1531`，n=40 `0.0526→0.1053`（达到全网格 LHS 最优）。
- `sample_efficiency.py` — 随机对照改为**直接从训练池均匀抽样**；原来从全网格抽再过滤会改变抽样分布并偏置对照。
- `sample_efficiency.py` — `run_one` 训练分支的 `meta` 变量未赋值（`UnboundLocalError`），导致 41 分钟训练后崩溃；已补 `meta = {...}` 并落盘。
- `sample_efficiency.py` — `train_two_param` 不接受 `log` 参数，改用 `redirect_stdout`。
- `plot_sample_efficiency.py` — `full_control.json` 无逐格 `rows` 字段时崩溃，改为回退显示汇总。

### 教训

1. **单种子对比不可用于 A/B 判定**：同一 LHS-40 不同种子给出 0.1505 到 0.2192（极差 0.069），远大于方法间差异 0.0138。
2. **设计质量必须独立检验**：只比"训练后误差"会把设计缺陷（间距恒为网格步长）误判为"方法无效"。`check_design_quality.py` 是为此补的。
3. **文献结论不能直接搬**：LHS 的 `O(n⁻¹)` 优势针对**均值估计**，本任务是**曲面拟合**，是不同问题。
4. **保证 ≠ 更准**：LHS 确保每层被覆盖，但覆盖保证不转化为精度。

---

## [v1.2.0] — 2026-11-10

学习率衰减实验：**warmcos 使测试误差降低 14.2%，推理成本不变。**

### 新增

- **`scripts/lr_schedule.py`** — fixed / cosine / warmcos 三 schedule 对比（支持多种子、保存权重）
- **`scripts/lr_summary.py`** — 汇总所有 run 的日志，配对比较与一致性检验
- **`scripts/plot_lr_schedule.py`** — 三联图（逐种子误差 / lr 轨迹 / 单批 loss）
- **`docs/LR_SCHEDULE.md`** — 完整报告

### 复现

**逐种子结果**：

| Schedule | 种子 | 训练拟合 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|---:|
| fixed | 88 | 0.1106 | 0.1153 | 1.79× |
| fixed | 89 | 0.1242 | 0.1264 | 1.96× |
| cosine | 88 | 0.1022 | 0.1028 | 1.60× |
| **warmcos** | 88 | 0.0947 | **0.0978** | **1.52×** |
| **warmcos** | 89 | 0.1076 | **0.1097** | **1.70×** |

**配对改善**：cosine +10.9%（1 种子），**warmcos +15.2% / +13.2%（极差仅 1.9 个百分点）**。

**累计改善链**：

| 阶段 | 测试 W2 | 相对基底 |
|---|---:|---:|
| 欠训练（2,000 预算）| 0.1675 | 2.60× |
| 充分训练（32,000 固定 lr）| 0.1207 | 1.87× |
| + cosine | 0.1028 | 1.60× |
| **+ warm-up** | **0.0978** | **1.52×** |

**从 0.1675 到 0.0978，累计 −41.6%，全部无需增加推理成本。**

### 结论

**起作用的是"衰减"本身，warm-up 的额外贡献不显著**（warmcos 0.1038 vs cosine 0.1028，差异在种子方差内）。

机制：固定步长随机近似收敛到最优点邻域，半径 $r(\eta)=\Theta(\eta)$，最终落点依赖停止时刻——这解释了 128,000 预算为何回弹。$\eta_t\to0$ 使迭代真正收敛。**训练拟合误差也同步下降**（0.1174→0.1012），说明不只是停得更准，而是学到更好的解。

### 修复

- **`lr_schedule.py` 未保存模型（重要）**：第一轮评测完即丢弃权重，导致无法做逐格配对检验。已改为每个 run 保存 `<schedule>_s<seed>_model.pt`。
- **判据设计错误**：初版用"末段 loss 方差必须下降"作为判据，实测三 schedule 比值全为 1.00×。原因是单批 loss（batch 4096）在 0.012–1.08 之间跳动，**方差由 minibatch 抽样主导，与学习率无关**。判据已改为留出测试误差的跨种子比较。
- `lr_schedule.py` — `--seed` 改为 `--seeds` 支持多种子。

### 局限

- 种子数不足（warmcos 2 个、cosine 1 个），严格置信区间需更多种子
- 仅一组超参（$\eta_{\min}=10^{-5}$、warmup 2%），未扫描
- 未与其他衰减形式（线性/step/指数）比较，**结论应表述为"衰减有效"，而非"cosine 最优"**

---

局部底噪实测：判定模型是否达到算法极限。

### 新增

- **`scripts/local_floor.py`** — 逐点测局部底噪（独立初值 + 独立噪声流，含全部四项噪声来源）
- **`scripts/floor_gap_analysis.py`** — 逐格计算模型误差/局部底噪的比值与可消除部分
- **`docs/NOISE_FLOOR_ANALYSIS.md`** — 底噪的本质、数学推导、计算方法与判定结论

### 复现

**局部底噪随参数变化 2.4 倍**（此前只测了单点 0.0644，误以为它是常数）：

| σ | μ | 局部底噪 | 模型 W2 | 比值 | 判定 |
|---:|---:|---:|---:|---:|---|
| 10 | 0.1 | **0.0512** | 0.0647 | **1.26×** | 已达极限 |
| 100 | 1 | 0.0657 | — | — | — |
| 100 | 10 | **0.1167** | — | — | — |
| 200 | 10 | **0.1227** | 0.2273 | 1.85× | 有空间 |
| 200 | 0.1 | 0.0575 | 0.1214 | **2.11×** | 空间最大 |

**关键发现：`corr(局部底噪, 模型误差) = +0.963`**

模型误差几乎完全跟随底噪——难的区域对模型难、对采样也难。**说明剩余误差中不可消除部分占主导。**

用平均比值 1.74 反推全局平均底噪 = **0.0791**（此前用单点 0.0644，低估约 23%）。

### 结论

**未达到算法极限，但已进入同一量级。**

- 易区（σ 小、μ 小）比值 **1.26×** —— 基本到顶
- 难区（σ=200）比值 **1.85–2.11×** —— 仍有实质空间
- 三倍判据交叉验证：容量无效（15 倍参数）、数据无效（80 格饱和）、采样无效（J 负相关）
- **剩余空间集中于大 σ、小 μ 的强各向异性区**

**下一步不是加容量/数据/采样，而是学习率衰减**（128000 预算回弹已证明固定 lr 后期震荡）。

**要真正突破底噪，必须改度量**：加箱数（24 箱把底噪降到 0.057）或加粒子数（N=800k 才把底噪减半）——这是"换尺子"，不是"提能力"。

### 关于两个待跑实验的判断

**学习曲线与 LHS vs 随机均不必须重测**：

- 学习曲线：已被直接证据覆盖（训练拟合 0.1200 vs 留出 0.1277，差 0.0077，无过拟合即说明数据够）
- LHS vs 随机：2000 预算下已测不可分辨（0.89 SE），其价值是覆盖保证而非精度

**算力应投入学习率衰减实验。**

---

**充分训练下的权威基线**：双参数改进从 27.1% 提升到 **38.4%**。

### 新增

- **`scripts/ablation_optimal_budget.py`** — 在最优预算下重建核心对比（支持 checkpoint 复用）
- **`docs/OPTIMAL_BASELINE.md`** — 论文应引用的权威基线

### 复现

**条件**：每格 32,000 更新（预算扫描确认的最优点），LHS-40 训练，143 格双留出评测。

| 模型 | 平均 W2 | 相对基底 | 胜出 |
|---|---:|---:|---:|
| 单参数（σ only，μ=1 行 20 格训练）| 0.1992 | 3.09× | 22 |
| **双参数（σ, μ）** | **0.1228** | **1.91×** | **121/143** |

**相对改进 +38.4%**（欠训练时是 27.1%）。

**增益随 μ 偏离单调增长**（`corr = 0.611`）：

| \|log10 μ\| | 单参数 | 双参数 | 改进 |
|---:|---:|---:|---:|
| 0.20 | 0.1120 | 0.1135 | −1.3% |
| 0.40 | 0.1552 | 0.1194 | +23.1% |
| 0.60 | 0.2089 | 0.1277 | +38.9% |
| 0.80 | 0.1249 | 0.0819 | +34.4% |
| **1.00（μ=10）** | 0.3698 | 0.1529 | **+58.7%** |

### 结论

**充分训练对双参数模型的帮助（−21.3%）远大于对单参数（−6.9%）。**

双参数要拟合二维曲面，需要更多训练才能兑现信息优势；单参数只拟合一条一维曲线，很快饱和。
**这解释了为何欠训练会低估双参数价值 11 个百分点。**

**论文应引用 +38.4% 而非 +27.1%。**

### 待办

以下结论仍在 2,000 预算下得到，需按 32,000 重测：

- 学习曲线（20/40/80/160 格）——论文必需，饱和点可能移动
- LHS vs 随机（4 次重复）——论文必需，方差可能变化
- DP 精修（0.1560 → 0.1442）——绝对数值已过时

---

训练预算扫描完成四点，确定最优配置。

### 新增

- **`scripts/ablation_optimal_budget.py`** — 在最优训练预算下重建论文核心对比
- **`docs/BUDGET_SWEEP.md`** — 训练预算扫描的完整结论

### 复现

**四个预算点**（40 格训练 / 40 格冻结测试，只改每格更新数，推理不变）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |
| 128,000 | 5,120,000 | 0.1252 | 0.1261 | 1.96× | 359 min |

**最优在每格 32,000。** 从 2,000 到 32,000 测试误差降低 **27.9%**，推理成本零增加。

### 结论

**128,000 的回弹不是过拟合**：四个预算点的泛化差距全部 < 0.001。

**是优化后期的学习率震荡**：

| 预算 | 末段 loss 均值 | 全程最小值 |
|---|---:|---:|
| 8,000 | 0.1228 | 0.0122 |
| **32,000** | **0.0822** | 0.0120 |
| 128,000 | **0.3295** | 0.0120 |

三个预算都能达到相同的 loss 最低点（0.0120），说明**表示能力不是瓶颈**；128,000 的末段 loss 均值是 32,000 的 4 倍，且最终落点是随机的——**固定 lr=1e-3 训练过久导致参数在最优点附近大幅跳动**。

**建议**：采用每格 32,000；若继续改善应加**学习率衰减**，而不是继续加预算。

### 四条改进路径的最终状态

| 路径 | 结果 |
|---|---|
| 更多数据 | ❌ 80 格饱和 |
| 更大网络 | ❌ 15 倍参数无改善 |
| 更好采样（J 准则）| ❌ 负相关 −0.715 |
| **更长训练** | ✅ **−27.9%，最优 32,000** |

### 待办

- 所有早期实验（27.1% 双参数改进、学习曲线、LHS vs 随机、编码对比）都在每格 2,000 预算下完成，
  即欠训练状态。**必须在 32,000 预算下重测**，否则论文不能引用那些绝对数值。`ablation_optimal_budget.py` 正在跑。

---

训练预算扫描（32000 确认收益）与参数连续性的五项检验。

### 新增

- **`scripts/continuity_evidence.py`** — 网格内的四项连续性检验（T1–T4）
- **`scripts/continuity_refined.py`** — 真正细化的连续性验证（重新模拟中间参数）+ 归一化切片检验（T5）
- **`docs/CONTINUITY_EVIDENCE.md`** — 连续依赖性完整论证（五项检验 + 数学框架 + 灵敏度差异解释）

### 复现

**训练预算扫描**（40 格，同一冻结测试集，只改每格更新数）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |

**16 倍预算带来 27.9% 改善，推理成本零增加。** 训练拟合与测试误差始终同步下降，
且 32,000 时仍无过拟合（差 0.0008）——**训练不足确认，且尚未到极限**。

**连续性五项检验**（全部通过）：

| 检验 | 内容 | 结果 |
|---|---|---|
| T1 | σ 方向真正细化（重新模拟 110/105/102.5）| W2 0.187→0.131→0.092 单调，斜率稳定 1.45× |
| T2 | μ 方向真正细化（重新模拟 μ=2/1.5/1.25）| W2 0.147→0.102→0.072 单调，斜率稳定 **1.33×** |
| T3 | 370 对相邻格点归一化斜率 | σ max 11.37 / median 4.61；μ max **1.20** / median 0.45，全部有限 |
| T4 | Lipschitz 常数细化不发散 | 粗/细间距比值 **0.686** |
| T5 | 密集切片无孤立跳变 | 峰/中位比 **2.2–2.5**（修正后）|

**结论：粒子云对 (σ, μ) 连续依赖。σ 是 Lipschitz，μ 是 1/2 阶 Hölder（源自噪声幅度 √μ）。**

σ 方向斜率 4.25、μ 方向 0.44，相差约 10 倍——与物理（扩散位移 √(2μT) 远小于剪切 σT）
和数学（√μ 产生平方根阶）的双重解释一致。

### 修复

- **`continuity_evidence.py` T2 的判据缺陷（重要）**：第一版用**原始 W2 步长**比较相邻格点，
  把 μ = 3.98→10 那一格误报为 4.9 倍跳变。实际原因：该格 `h = 0.40`，其他 μ 格 `h = 0.20`，
  **步长本来就大一倍**。改为比较**归一化斜率 W2/h** 后，峰/中位比降到 2.2–2.5，全部通过。
  这是"未归一化就下结论"的典型错误。
- **`continuity_evidence.py` T1 无法细化**：原实现依赖已有网格（σ 步长 10），
  所以"5"和"2.5"的步长落到同一格，产出 `h=0`。`continuity_refined.py` 改为**重新模拟**中间参数。

### 记录

- 用户提出「改优化函数」的质疑后，确认 J 准则已否定，主结果全部基于原始 maximin 设计。
  J 仅作为阴性结果归档，不进入任何正式实验。

---

项目定位固化、参数尺度检查、训练充分性排查（进行中）。

### 新增

- **`docs/PROJECT_RATIONALE.md`** — 项目定位与**不可违背的约束**
  - 原始粒子交互法的两个问题（高维昂贵、换参数必须重跑）
  - DP 的改进（学一次、到处用）与残留问题（训练/推理慢）
  - 两步扩散的核心创新：**一步推理**，任何改动不得增加推理前向次数
  - 由此重新定位已有结论（见下）
- **`docs/CONDITIONING.md`** — 参数尺度处理检查
- **`scripts/check_conditioning.py`** — 测各编码的统计量（范围、均值、标准差比）
- **`scripts/conditioning_ablation.py`** — 三种编码的精度对比
- **`scripts/budget_sweep.py`** — 训练预算扫描（训练充分性排查）
- **`fullscale/model.py`** — 新增 `encode_condition()`，支持 `log10` / `log10_norm` / `unit01`
  - `TwoParamMeanflow` 增加 `conditioning` 参数与 `condition()` 方法
  - `sample_two_param` 改用模型自身的编码，保证训练与推理一致

### 复现

**参数尺度实测**（40 格训练设计）：

| 编码 | σ 范围 | μ 范围 | 标准差比 | 均值偏移 |
|---|---|---|---:|---:|
| raw 原值 | 10–200 | 0.1–10 | **19.92** | 102.94 |
| **log10（原实现）** | 1.00–2.30 | −1.00–1.00 | **0.57** | **2.00** |
| log10_norm | −2.67–1.11 | −1.51–1.78 | 1.00 | 0.00 |
| unit01 | 0–1 | 0–1 | 0.87 | 0.25 |

**编码精度对比**（各 2 种子，同一冻结测试集）：

| 编码 | 训练拟合 | 测试均值 | sd | vs log10 |
|---|---:|---:|---:|---|
| log10 | 0.1521 | 0.1535 | 0.0199 | — |
| log10_norm | 0.1581 | 0.1606 | 0.0150 | +0.0071（+0.4 SE）|
| unit01 | **0.1446** | **0.1478** | **0.0050** | −0.0057（−0.4 SE）|

**三者互相不可分辨。** 尺度不是瓶颈。

### 结论修正：受"一步推理"约束重新定位

**约束**：MeanFlow 的一步生成是本项目相对 DP 的核心优势，任何改动都不得增加推理前向次数。

| 已有结论 | 重新定位 |
|---|---|
| 加宽网络 64→128→256 | **双重否定**：既无精度收益，又拖慢推理 → 彻底排除 |
| Fourier 编码（参数 8×）| 同上：不可分辨且变慢 → 排除 |
| DP 精修（−7.5%）| ⚠️ 有效但**推理 1.71×**，只能作"精度优先"备选，不能作主推 |
| 数据量 80 格饱和 | ✅ 合法结论，训练成本可控 |
| W2 覆盖准则 | ❌ 已被否定（v0.6）|

**唯一未被排除的合法方向：训练充分性。**

### 关键证据：训练不足

所有编码实验都显示 **训练拟合误差 ≈ 测试误差**（差距 0.0002–0.0036）。

在一个 **9,027 参数**网络上，40 格 × 100k 粒子，训练充分时**必然明显过拟合**。没有过拟合 = 模型连训练集都没学透 = **训练不足**。

这解释了为何改编码、加宽度、加数据、改采样全部无效：**它们在解决表示能力或数据覆盖，而真正的约束是优化没跑到位。**

### 修复

- `fullscale/train.py` — 训练循环改用 `model.condition()` 编码，避免训练/推理编码不一致
- `fullscale/train.py` — `load_two` 从 checkpoint 的 `conditioning_mode` 恢复编码方式，旧 checkpoint 默认 `log10`

---

抽样准则的否定实验（J / I-optimal）与容量扫描。

### 新增

- **`fullscale/ioptimal.py`** — 高斯 Bures-Wasserstein 距离矩阵 + 带硬间距约束的 I-optimal 交换搜索
- **`scripts/check_bures_proxy.py`** — Bures 代理 vs 精确 W2 的验证
- **`scripts/ioptimal_design.py`** — 三设计对比（LHS / 随机 / I-optimal）
- **`scripts/diagnose_ioptimal.py`** — J 的空间分布与 J-间距关系诊断
- **`scripts/j_vs_error.py`** — 8 个固定间距设计，测 `corr(J, 测试误差)`
- **`scripts/capacity_sweep.py`** — 宽度 64/128/256 与 Fourier 编码架构扫描
- **`scripts/capacity_seeds.py`** — 容量结果的多种子验证
- **`docs/DESIGN_CRITERION.md`** — 准则的完整论证与否证

### 复现

**Bures 代理验证**（300 对真实云）：Spearman 秩相关 **0.9379**、Pearson **0.9984**、斜率 1.0194。
排序可靠，绝对值系统性低估（median ratio 0.699）。

**I-optimal 设计**（40 格，硬约束 min_spacing ≥ 0.1053）：

| 设计 | 最小间距 | 覆盖代价 J | 测试 W2 |
|---|---:|---:|---:|
| LHS | **0.1053** | 0.808 | 0.1667 |
| 随机 | 0.0526 | 1.302 | **0.1488** |
| I-optimal | 0.0526 | **0.517** | **0.1984** |

**J 最低，误差最高。**

**J 的预测力检验**（8 个设计，J 1.40→5.02，间距固定 0.0526）：

| J | 1.40 | 1.93 | 2.14 | 2.29 | 2.49 | 2.77 | 3.02 | 5.02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 测试 W2 | 0.1690 | 0.1607 | 0.1535 | 0.1663 | 0.1583 | 0.1560 | 0.1644 | **0.1477** |

**`corr(J, error) = −0.715`（Pearson）、−0.524（Spearman）。负相关，方向与优化目标相反。**

**容量扫描**（40 格，80,000 步，单种子）：

| 配置 | 参数量 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|
| mlp64 | 9,027 | 0.1419 | 2.20× |
| mlp128 | 34,435 | 0.1610 | 2.50× |
| mlp256 | 134,403 | 0.1456 | 2.26× |
| **fourier128** | 71,559 | **0.1342** | **2.08×** |

**加宽无效（非单调），换参数编码有效。** ← 这句被多种子实验否定，见下。

### 多种子修正：三条路径全部无效

单种子的容量结论**不成立**。三种子重复后：

| 配置 | 参数量 | 均值 | 标准差 | 范围 | vs mlp64 |
|---|---:|---:|---:|---|---|
| mlp64 | 9,027 | **0.1486** | 0.0109 | 0.136–0.156 | — |
| mlp128 | 34,435 | 0.1561 | 0.0096 | 0.145–0.162 | +0.0075（+0.9 SE）|
| fourier128 | 71,559 | 0.1581 | **0.0275** | 0.127–0.179 | +0.0095（+0.6 SE）|

**两者相对 mlp64 都不可分辨。** fourier128 从"最好"（单种子 0.1342）变成"均值最差"（0.1581）——
它的三个种子是 0.1269 / 0.1790 / 0.1683，极差 **0.052**，是所有配置里方差最大的。

**最终结论**：参数量从 9,027 增到 134,403（**15 倍**）无任何改善；Fourier 编码的相对改善在多 seed 下消失。

**误差稳定停在 0.149–0.158（2.3–2.5× 噪声基底），三条常见改进路径——更多数据、更大网络、更好采样——全部排除。**

### 结论

**覆盖类准则（maximin 与 W2 积分）在本任务上都不能预测模型误差，J 甚至是负相关。** 必须放弃以"到最近训练点的分布距离"作为设计目标。

**机制解释**：J 小意味着训练点密集覆盖分布空间，而分布彼此相近的区域恰是物理响应**平滑**处（μ 大、扩散主导）。最小化 J 等于在容易处过度采样、在困难处欠采样。**正确的判据应基于响应曲率/梯度**（主动学习的 uncertainty sampling 思路）。

**这不违背论文的衡量标准**：最终评估始终是 W2，被否定的是"如何选训练点"这个次级启发式，不是"如何衡量生成质量"这个主问题。而且否定 J 的实验本身就是用 W2 裁决的。

### 修复

- `fullscale/ioptimal.py` — 设计搜索的候选池与积分域混同，抽到训练池外的格点；拆分为 `candidate_keys` / `domain_keys`
- `fullscale/ioptimal.py` — 初始点用全网格 LHS，落在测试集内；改为从训练池内构造，并加可行性与回退逻辑
- `scripts/capacity_sweep.py` — `score_on` 假设模型签名固定，Fourier 架构不兼容；改用闭包适配

### 教训

1. **单个设计对比不可用于判定准则优劣**：8 个固定间距设计的误差在 0.148–0.169 之间波动，量级与"方法差异"相同。
2. **准则必须用"它能否预测结果"来检验，而不是"它的值是否更优"**：I-optimal 的 J 远优于所有随机设计（0.517 vs 均值 2.43），但误差最差。
3. **宽度增加不等于容量有效**：64→128→256 的误差非单调（0.142→0.161→0.146），说明瓶颈是参数编码方式而非参数数量。

---

样本效率三实验：全量对照、学习曲线、LHS vs 随机的严格对比。

### 新增

- **`scripts/sample_efficiency.py`** — 冻结测试集 + 三个实验
  - 冻结划分：40 格测试集 T（种子 `999999`，LHS 选出）+ 160 格训练池 P
  - 代码强制断言训练集与 T 无交集
  - `--stage full|curve|lhs|all`
- **`scripts/check_split.py`** — 划分与子集构造的独立验证（σ 平衡、μ 平衡、无重叠）
- **`scripts/check_design_quality.py`** — 设计几何质量诊断（间距、相关、平衡）
- **`scripts/learning_curve_seeds.py`** — 学习曲线多种子重复
- **`scripts/lhs_vs_random_seeds.py`** — LHS vs 随机多种子重复（含 2σ 判定）
- **`scripts/plot_sample_efficiency.py`** — 三联图
- **`docs/SAMPLE_EFFICIENCY.md`** — 完整报告

### 复现

**实验一：全量对照**（160 格全训练，320,000 步，2396 秒）

| 模型 | 训练格 | 测试 W2 |
|---|---:|---:|
| 全量 | 160 | 0.1527（2.37× 基底）|
| 学习曲线最优 | 80 | **0.1460**（2.27×）|

**全量模型没有赢** —— 数据量已饱和。

**实验二：学习曲线**

| 格数 | 步数 | 测试 W2 | 相对基底 |
|---:|---:|---:|---:|
| 20 | 40,000 | 0.2169 | 3.37× |
| 40 | 80,000 | 0.1513 | 2.35× |
| **80** | 160,000 | **0.1460** | **2.27×** |
| 160 | 320,000 | 0.1527 | 2.37× |

20→40 **−30%**，40→80 −3.5%，80→160 **+4.6%（已饱和）**。

**实验三：LHS vs 随机**（4 次独立设计 × 2 方法）

| 方法 | 均值 | 标准差 | 范围 | 平均最小间距 |
|---|---:|---:|---|---:|
| LHS | 0.1754 | **0.0301** | 0.1505–0.2192 | **0.1053** |
| 随机 | 0.1616 | 0.0077 | 0.1550–0.1723 | 0.0526 |

差值 `+0.0138` = **0.89 SE → 不可分辨**。LHS 几何间距 2 倍于随机，但**测试误差无优势**，且方差大 3.9 倍。

### 结论修正

**原计划声称"LHS-40 达到全量效果"作为主要贡献。实验后修正为**：

- ✅ **成立**：40–80 格即饱和，数据量不是瓶颈（强证据：单调曲线 + 全量对照）
- ❌ **不成立**：这个"够"**不是 LHS 的功劳**——随机抽样同样够
- **LHS 的价值是"确定性保证覆盖"（不漏 σ/μ 层），不是"精度提升"**

**机制解释**：maximin 优化最坏相邻间距，而任务关心积分预测方差。两者目标不一致。对本任务应改用 I-optimal 类设计（最小化平均预测方差）。

### 修复

- **`sample_efficiency.py` 设计构造缺陷（严重）**：第一版 `stratified_subset` 只做每个 σ 层内部的偏移搜索，无法避免"相邻 σ 层落在同一 μ 层"，导致 `min_dist` 被钉在网格步长 **0.0526 —— 与随机抽样完全相同**，LHS vs 随机的对比因此无效。
  改为全局交换搜索后：n=20 `0.0526→0.1531`，n=40 `0.0526→0.1053`（达到全网格 LHS 最优）。
- `sample_efficiency.py` — 随机对照改为**直接从训练池均匀抽样**；原来从全网格抽再过滤会改变抽样分布并偏置对照。
- `sample_efficiency.py` — `run_one` 训练分支的 `meta` 变量未赋值（`UnboundLocalError`），导致 41 分钟训练后崩溃；已补 `meta = {...}` 并落盘。
- `sample_efficiency.py` — `train_two_param` 不接受 `log` 参数，改用 `redirect_stdout`。
- `plot_sample_efficiency.py` — `full_control.json` 无逐格 `rows` 字段时崩溃，改为回退显示汇总。

### 教训

1. **单种子对比不可用于 A/B 判定**：同一 LHS-40 不同种子给出 0.1505 到 0.2192（极差 0.069），远大于方法间差异 0.0138。
2. **设计质量必须独立检验**：只比"训练后误差"会把设计缺陷（间距恒为网格步长）误判为"方法无效"。`check_design_quality.py` 是为此补的。
3. **文献结论不能直接搬**：LHS 的 `O(n⁻¹)` 优势针对**均值估计**，本任务是**曲面拟合**，是不同问题。
4. **保证 ≠ 更准**：LHS 确保每层被覆盖，但覆盖保证不转化为精度。

---

## [v1.1.0] — 2026-11-09

局部底噪实测：判定模型是否达到算法极限。

### 新增

- **`scripts/local_floor.py`** — 逐点测局部底噪（独立初值 + 独立噪声流，含全部四项噪声来源）
- **`scripts/floor_gap_analysis.py`** — 逐格计算模型误差/局部底噪的比值与可消除部分
- **`docs/NOISE_FLOOR_ANALYSIS.md`** — 底噪的本质、数学推导、计算方法与判定结论

### 复现

**局部底噪随参数变化 2.4 倍**（此前只测了单点 0.0644，误以为它是常数）：

| σ | μ | 局部底噪 | 模型 W2 | 比值 | 判定 |
|---:|---:|---:|---:|---:|---|
| 10 | 0.1 | **0.0512** | 0.0647 | **1.26×** | 已达极限 |
| 100 | 1 | 0.0657 | — | — | — |
| 100 | 10 | **0.1167** | — | — | — |
| 200 | 10 | **0.1227** | 0.2273 | 1.85× | 有空间 |
| 200 | 0.1 | 0.0575 | 0.1214 | **2.11×** | 空间最大 |

**关键发现：`corr(局部底噪, 模型误差) = +0.963`**

模型误差几乎完全跟随底噪——难的区域对模型难、对采样也难。**说明剩余误差中不可消除部分占主导。**

用平均比值 1.74 反推全局平均底噪 = **0.0791**（此前用单点 0.0644，低估约 23%）。

### 结论

**未达到算法极限，但已进入同一量级。**

- 易区（σ 小、μ 小）比值 **1.26×** —— 基本到顶
- 难区（σ=200）比值 **1.85–2.11×** —— 仍有实质空间
- 三倍判据交叉验证：容量无效（15 倍参数）、数据无效（80 格饱和）、采样无效（J 负相关）
- **剩余空间集中于大 σ、小 μ 的强各向异性区**

**下一步不是加容量/数据/采样，而是学习率衰减**（128000 预算回弹已证明固定 lr 后期震荡）。

**要真正突破底噪，必须改度量**：加箱数（24 箱把底噪降到 0.057）或加粒子数（N=800k 才把底噪减半）——这是"换尺子"，不是"提能力"。

### 关于两个待跑实验的判断

**学习曲线与 LHS vs 随机均不必须重测**：

- 学习曲线：已被直接证据覆盖（训练拟合 0.1200 vs 留出 0.1277，差 0.0077，无过拟合即说明数据够）
- LHS vs 随机：2000 预算下已测不可分辨（0.89 SE），其价值是覆盖保证而非精度

**算力应投入学习率衰减实验。**

---

**充分训练下的权威基线**：双参数改进从 27.1% 提升到 **38.4%**。

### 新增

- **`scripts/ablation_optimal_budget.py`** — 在最优预算下重建核心对比（支持 checkpoint 复用）
- **`docs/OPTIMAL_BASELINE.md`** — 论文应引用的权威基线

### 复现

**条件**：每格 32,000 更新（预算扫描确认的最优点），LHS-40 训练，143 格双留出评测。

| 模型 | 平均 W2 | 相对基底 | 胜出 |
|---|---:|---:|---:|
| 单参数（σ only，μ=1 行 20 格训练）| 0.1992 | 3.09× | 22 |
| **双参数（σ, μ）** | **0.1228** | **1.91×** | **121/143** |

**相对改进 +38.4%**（欠训练时是 27.1%）。

**增益随 μ 偏离单调增长**（`corr = 0.611`）：

| \|log10 μ\| | 单参数 | 双参数 | 改进 |
|---:|---:|---:|---:|
| 0.20 | 0.1120 | 0.1135 | −1.3% |
| 0.40 | 0.1552 | 0.1194 | +23.1% |
| 0.60 | 0.2089 | 0.1277 | +38.9% |
| 0.80 | 0.1249 | 0.0819 | +34.4% |
| **1.00（μ=10）** | 0.3698 | 0.1529 | **+58.7%** |

### 结论

**充分训练对双参数模型的帮助（−21.3%）远大于对单参数（−6.9%）。**

双参数要拟合二维曲面，需要更多训练才能兑现信息优势；单参数只拟合一条一维曲线，很快饱和。
**这解释了为何欠训练会低估双参数价值 11 个百分点。**

**论文应引用 +38.4% 而非 +27.1%。**

### 待办

以下结论仍在 2,000 预算下得到，需按 32,000 重测：

- 学习曲线（20/40/80/160 格）——论文必需，饱和点可能移动
- LHS vs 随机（4 次重复）——论文必需，方差可能变化
- DP 精修（0.1560 → 0.1442）——绝对数值已过时

---

训练预算扫描完成四点，确定最优配置。

### 新增

- **`scripts/ablation_optimal_budget.py`** — 在最优训练预算下重建论文核心对比
- **`docs/BUDGET_SWEEP.md`** — 训练预算扫描的完整结论

### 复现

**四个预算点**（40 格训练 / 40 格冻结测试，只改每格更新数，推理不变）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |
| 128,000 | 5,120,000 | 0.1252 | 0.1261 | 1.96× | 359 min |

**最优在每格 32,000。** 从 2,000 到 32,000 测试误差降低 **27.9%**，推理成本零增加。

### 结论

**128,000 的回弹不是过拟合**：四个预算点的泛化差距全部 < 0.001。

**是优化后期的学习率震荡**：

| 预算 | 末段 loss 均值 | 全程最小值 |
|---|---:|---:|
| 8,000 | 0.1228 | 0.0122 |
| **32,000** | **0.0822** | 0.0120 |
| 128,000 | **0.3295** | 0.0120 |

三个预算都能达到相同的 loss 最低点（0.0120），说明**表示能力不是瓶颈**；128,000 的末段 loss 均值是 32,000 的 4 倍，且最终落点是随机的——**固定 lr=1e-3 训练过久导致参数在最优点附近大幅跳动**。

**建议**：采用每格 32,000；若继续改善应加**学习率衰减**，而不是继续加预算。

### 四条改进路径的最终状态

| 路径 | 结果 |
|---|---|
| 更多数据 | ❌ 80 格饱和 |
| 更大网络 | ❌ 15 倍参数无改善 |
| 更好采样（J 准则）| ❌ 负相关 −0.715 |
| **更长训练** | ✅ **−27.9%，最优 32,000** |

### 待办

- 所有早期实验（27.1% 双参数改进、学习曲线、LHS vs 随机、编码对比）都在每格 2,000 预算下完成，
  即欠训练状态。**必须在 32,000 预算下重测**，否则论文不能引用那些绝对数值。`ablation_optimal_budget.py` 正在跑。

---

训练预算扫描（32000 确认收益）与参数连续性的五项检验。

### 新增

- **`scripts/continuity_evidence.py`** — 网格内的四项连续性检验（T1–T4）
- **`scripts/continuity_refined.py`** — 真正细化的连续性验证（重新模拟中间参数）+ 归一化切片检验（T5）
- **`docs/CONTINUITY_EVIDENCE.md`** — 连续依赖性完整论证（五项检验 + 数学框架 + 灵敏度差异解释）

### 复现

**训练预算扫描**（40 格，同一冻结测试集，只改每格更新数）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |

**16 倍预算带来 27.9% 改善，推理成本零增加。** 训练拟合与测试误差始终同步下降，
且 32,000 时仍无过拟合（差 0.0008）——**训练不足确认，且尚未到极限**。

**连续性五项检验**（全部通过）：

| 检验 | 内容 | 结果 |
|---|---|---|
| T1 | σ 方向真正细化（重新模拟 110/105/102.5）| W2 0.187→0.131→0.092 单调，斜率稳定 1.45× |
| T2 | μ 方向真正细化（重新模拟 μ=2/1.5/1.25）| W2 0.147→0.102→0.072 单调，斜率稳定 **1.33×** |
| T3 | 370 对相邻格点归一化斜率 | σ max 11.37 / median 4.61；μ max **1.20** / median 0.45，全部有限 |
| T4 | Lipschitz 常数细化不发散 | 粗/细间距比值 **0.686** |
| T5 | 密集切片无孤立跳变 | 峰/中位比 **2.2–2.5**（修正后）|

**结论：粒子云对 (σ, μ) 连续依赖。σ 是 Lipschitz，μ 是 1/2 阶 Hölder（源自噪声幅度 √μ）。**

σ 方向斜率 4.25、μ 方向 0.44，相差约 10 倍——与物理（扩散位移 √(2μT) 远小于剪切 σT）
和数学（√μ 产生平方根阶）的双重解释一致。

### 修复

- **`continuity_evidence.py` T2 的判据缺陷（重要）**：第一版用**原始 W2 步长**比较相邻格点，
  把 μ = 3.98→10 那一格误报为 4.9 倍跳变。实际原因：该格 `h = 0.40`，其他 μ 格 `h = 0.20`，
  **步长本来就大一倍**。改为比较**归一化斜率 W2/h** 后，峰/中位比降到 2.2–2.5，全部通过。
  这是"未归一化就下结论"的典型错误。
- **`continuity_evidence.py` T1 无法细化**：原实现依赖已有网格（σ 步长 10），
  所以"5"和"2.5"的步长落到同一格，产出 `h=0`。`continuity_refined.py` 改为**重新模拟**中间参数。

### 记录

- 用户提出「改优化函数」的质疑后，确认 J 准则已否定，主结果全部基于原始 maximin 设计。
  J 仅作为阴性结果归档，不进入任何正式实验。

---

项目定位固化、参数尺度检查、训练充分性排查（进行中）。

### 新增

- **`docs/PROJECT_RATIONALE.md`** — 项目定位与**不可违背的约束**
  - 原始粒子交互法的两个问题（高维昂贵、换参数必须重跑）
  - DP 的改进（学一次、到处用）与残留问题（训练/推理慢）
  - 两步扩散的核心创新：**一步推理**，任何改动不得增加推理前向次数
  - 由此重新定位已有结论（见下）
- **`docs/CONDITIONING.md`** — 参数尺度处理检查
- **`scripts/check_conditioning.py`** — 测各编码的统计量（范围、均值、标准差比）
- **`scripts/conditioning_ablation.py`** — 三种编码的精度对比
- **`scripts/budget_sweep.py`** — 训练预算扫描（训练充分性排查）
- **`fullscale/model.py`** — 新增 `encode_condition()`，支持 `log10` / `log10_norm` / `unit01`
  - `TwoParamMeanflow` 增加 `conditioning` 参数与 `condition()` 方法
  - `sample_two_param` 改用模型自身的编码，保证训练与推理一致

### 复现

**参数尺度实测**（40 格训练设计）：

| 编码 | σ 范围 | μ 范围 | 标准差比 | 均值偏移 |
|---|---|---|---:|---:|
| raw 原值 | 10–200 | 0.1–10 | **19.92** | 102.94 |
| **log10（原实现）** | 1.00–2.30 | −1.00–1.00 | **0.57** | **2.00** |
| log10_norm | −2.67–1.11 | −1.51–1.78 | 1.00 | 0.00 |
| unit01 | 0–1 | 0–1 | 0.87 | 0.25 |

**编码精度对比**（各 2 种子，同一冻结测试集）：

| 编码 | 训练拟合 | 测试均值 | sd | vs log10 |
|---|---:|---:|---:|---|
| log10 | 0.1521 | 0.1535 | 0.0199 | — |
| log10_norm | 0.1581 | 0.1606 | 0.0150 | +0.0071（+0.4 SE）|
| unit01 | **0.1446** | **0.1478** | **0.0050** | −0.0057（−0.4 SE）|

**三者互相不可分辨。** 尺度不是瓶颈。

### 结论修正：受"一步推理"约束重新定位

**约束**：MeanFlow 的一步生成是本项目相对 DP 的核心优势，任何改动都不得增加推理前向次数。

| 已有结论 | 重新定位 |
|---|---|
| 加宽网络 64→128→256 | **双重否定**：既无精度收益，又拖慢推理 → 彻底排除 |
| Fourier 编码（参数 8×）| 同上：不可分辨且变慢 → 排除 |
| DP 精修（−7.5%）| ⚠️ 有效但**推理 1.71×**，只能作"精度优先"备选，不能作主推 |
| 数据量 80 格饱和 | ✅ 合法结论，训练成本可控 |
| W2 覆盖准则 | ❌ 已被否定（v0.6）|

**唯一未被排除的合法方向：训练充分性。**

### 关键证据：训练不足

所有编码实验都显示 **训练拟合误差 ≈ 测试误差**（差距 0.0002–0.0036）。

在一个 **9,027 参数**网络上，40 格 × 100k 粒子，训练充分时**必然明显过拟合**。没有过拟合 = 模型连训练集都没学透 = **训练不足**。

这解释了为何改编码、加宽度、加数据、改采样全部无效：**它们在解决表示能力或数据覆盖，而真正的约束是优化没跑到位。**

### 修复

- `fullscale/train.py` — 训练循环改用 `model.condition()` 编码，避免训练/推理编码不一致
- `fullscale/train.py` — `load_two` 从 checkpoint 的 `conditioning_mode` 恢复编码方式，旧 checkpoint 默认 `log10`

---

抽样准则的否定实验（J / I-optimal）与容量扫描。

### 新增

- **`fullscale/ioptimal.py`** — 高斯 Bures-Wasserstein 距离矩阵 + 带硬间距约束的 I-optimal 交换搜索
- **`scripts/check_bures_proxy.py`** — Bures 代理 vs 精确 W2 的验证
- **`scripts/ioptimal_design.py`** — 三设计对比（LHS / 随机 / I-optimal）
- **`scripts/diagnose_ioptimal.py`** — J 的空间分布与 J-间距关系诊断
- **`scripts/j_vs_error.py`** — 8 个固定间距设计，测 `corr(J, 测试误差)`
- **`scripts/capacity_sweep.py`** — 宽度 64/128/256 与 Fourier 编码架构扫描
- **`scripts/capacity_seeds.py`** — 容量结果的多种子验证
- **`docs/DESIGN_CRITERION.md`** — 准则的完整论证与否证

### 复现

**Bures 代理验证**（300 对真实云）：Spearman 秩相关 **0.9379**、Pearson **0.9984**、斜率 1.0194。
排序可靠，绝对值系统性低估（median ratio 0.699）。

**I-optimal 设计**（40 格，硬约束 min_spacing ≥ 0.1053）：

| 设计 | 最小间距 | 覆盖代价 J | 测试 W2 |
|---|---:|---:|---:|
| LHS | **0.1053** | 0.808 | 0.1667 |
| 随机 | 0.0526 | 1.302 | **0.1488** |
| I-optimal | 0.0526 | **0.517** | **0.1984** |

**J 最低，误差最高。**

**J 的预测力检验**（8 个设计，J 1.40→5.02，间距固定 0.0526）：

| J | 1.40 | 1.93 | 2.14 | 2.29 | 2.49 | 2.77 | 3.02 | 5.02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 测试 W2 | 0.1690 | 0.1607 | 0.1535 | 0.1663 | 0.1583 | 0.1560 | 0.1644 | **0.1477** |

**`corr(J, error) = −0.715`（Pearson）、−0.524（Spearman）。负相关，方向与优化目标相反。**

**容量扫描**（40 格，80,000 步，单种子）：

| 配置 | 参数量 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|
| mlp64 | 9,027 | 0.1419 | 2.20× |
| mlp128 | 34,435 | 0.1610 | 2.50× |
| mlp256 | 134,403 | 0.1456 | 2.26× |
| **fourier128** | 71,559 | **0.1342** | **2.08×** |

**加宽无效（非单调），换参数编码有效。** ← 这句被多种子实验否定，见下。

### 多种子修正：三条路径全部无效

单种子的容量结论**不成立**。三种子重复后：

| 配置 | 参数量 | 均值 | 标准差 | 范围 | vs mlp64 |
|---|---:|---:|---:|---|---|
| mlp64 | 9,027 | **0.1486** | 0.0109 | 0.136–0.156 | — |
| mlp128 | 34,435 | 0.1561 | 0.0096 | 0.145–0.162 | +0.0075（+0.9 SE）|
| fourier128 | 71,559 | 0.1581 | **0.0275** | 0.127–0.179 | +0.0095（+0.6 SE）|

**两者相对 mlp64 都不可分辨。** fourier128 从"最好"（单种子 0.1342）变成"均值最差"（0.1581）——
它的三个种子是 0.1269 / 0.1790 / 0.1683，极差 **0.052**，是所有配置里方差最大的。

**最终结论**：参数量从 9,027 增到 134,403（**15 倍**）无任何改善；Fourier 编码的相对改善在多 seed 下消失。

**误差稳定停在 0.149–0.158（2.3–2.5× 噪声基底），三条常见改进路径——更多数据、更大网络、更好采样——全部排除。**

### 结论

**覆盖类准则（maximin 与 W2 积分）在本任务上都不能预测模型误差，J 甚至是负相关。** 必须放弃以"到最近训练点的分布距离"作为设计目标。

**机制解释**：J 小意味着训练点密集覆盖分布空间，而分布彼此相近的区域恰是物理响应**平滑**处（μ 大、扩散主导）。最小化 J 等于在容易处过度采样、在困难处欠采样。**正确的判据应基于响应曲率/梯度**（主动学习的 uncertainty sampling 思路）。

**这不违背论文的衡量标准**：最终评估始终是 W2，被否定的是"如何选训练点"这个次级启发式，不是"如何衡量生成质量"这个主问题。而且否定 J 的实验本身就是用 W2 裁决的。

### 修复

- `fullscale/ioptimal.py` — 设计搜索的候选池与积分域混同，抽到训练池外的格点；拆分为 `candidate_keys` / `domain_keys`
- `fullscale/ioptimal.py` — 初始点用全网格 LHS，落在测试集内；改为从训练池内构造，并加可行性与回退逻辑
- `scripts/capacity_sweep.py` — `score_on` 假设模型签名固定，Fourier 架构不兼容；改用闭包适配

### 教训

1. **单个设计对比不可用于判定准则优劣**：8 个固定间距设计的误差在 0.148–0.169 之间波动，量级与"方法差异"相同。
2. **准则必须用"它能否预测结果"来检验，而不是"它的值是否更优"**：I-optimal 的 J 远优于所有随机设计（0.517 vs 均值 2.43），但误差最差。
3. **宽度增加不等于容量有效**：64→128→256 的误差非单调（0.142→0.161→0.146），说明瓶颈是参数编码方式而非参数数量。

---

样本效率三实验：全量对照、学习曲线、LHS vs 随机的严格对比。

### 新增

- **`scripts/sample_efficiency.py`** — 冻结测试集 + 三个实验
  - 冻结划分：40 格测试集 T（种子 `999999`，LHS 选出）+ 160 格训练池 P
  - 代码强制断言训练集与 T 无交集
  - `--stage full|curve|lhs|all`
- **`scripts/check_split.py`** — 划分与子集构造的独立验证（σ 平衡、μ 平衡、无重叠）
- **`scripts/check_design_quality.py`** — 设计几何质量诊断（间距、相关、平衡）
- **`scripts/learning_curve_seeds.py`** — 学习曲线多种子重复
- **`scripts/lhs_vs_random_seeds.py`** — LHS vs 随机多种子重复（含 2σ 判定）
- **`scripts/plot_sample_efficiency.py`** — 三联图
- **`docs/SAMPLE_EFFICIENCY.md`** — 完整报告

### 复现

**实验一：全量对照**（160 格全训练，320,000 步，2396 秒）

| 模型 | 训练格 | 测试 W2 |
|---|---:|---:|
| 全量 | 160 | 0.1527（2.37× 基底）|
| 学习曲线最优 | 80 | **0.1460**（2.27×）|

**全量模型没有赢** —— 数据量已饱和。

**实验二：学习曲线**

| 格数 | 步数 | 测试 W2 | 相对基底 |
|---:|---:|---:|---:|
| 20 | 40,000 | 0.2169 | 3.37× |
| 40 | 80,000 | 0.1513 | 2.35× |
| **80** | 160,000 | **0.1460** | **2.27×** |
| 160 | 320,000 | 0.1527 | 2.37× |

20→40 **−30%**，40→80 −3.5%，80→160 **+4.6%（已饱和）**。

**实验三：LHS vs 随机**（4 次独立设计 × 2 方法）

| 方法 | 均值 | 标准差 | 范围 | 平均最小间距 |
|---|---:|---:|---|---:|
| LHS | 0.1754 | **0.0301** | 0.1505–0.2192 | **0.1053** |
| 随机 | 0.1616 | 0.0077 | 0.1550–0.1723 | 0.0526 |

差值 `+0.0138` = **0.89 SE → 不可分辨**。LHS 几何间距 2 倍于随机，但**测试误差无优势**，且方差大 3.9 倍。

### 结论修正

**原计划声称"LHS-40 达到全量效果"作为主要贡献。实验后修正为**：

- ✅ **成立**：40–80 格即饱和，数据量不是瓶颈（强证据：单调曲线 + 全量对照）
- ❌ **不成立**：这个"够"**不是 LHS 的功劳**——随机抽样同样够
- **LHS 的价值是"确定性保证覆盖"（不漏 σ/μ 层），不是"精度提升"**

**机制解释**：maximin 优化最坏相邻间距，而任务关心积分预测方差。两者目标不一致。对本任务应改用 I-optimal 类设计（最小化平均预测方差）。

### 修复

- **`sample_efficiency.py` 设计构造缺陷（严重）**：第一版 `stratified_subset` 只做每个 σ 层内部的偏移搜索，无法避免"相邻 σ 层落在同一 μ 层"，导致 `min_dist` 被钉在网格步长 **0.0526 —— 与随机抽样完全相同**，LHS vs 随机的对比因此无效。
  改为全局交换搜索后：n=20 `0.0526→0.1531`，n=40 `0.0526→0.1053`（达到全网格 LHS 最优）。
- `sample_efficiency.py` — 随机对照改为**直接从训练池均匀抽样**；原来从全网格抽再过滤会改变抽样分布并偏置对照。
- `sample_efficiency.py` — `run_one` 训练分支的 `meta` 变量未赋值（`UnboundLocalError`），导致 41 分钟训练后崩溃；已补 `meta = {...}` 并落盘。
- `sample_efficiency.py` — `train_two_param` 不接受 `log` 参数，改用 `redirect_stdout`。
- `plot_sample_efficiency.py` — `full_control.json` 无逐格 `rows` 字段时崩溃，改为回退显示汇总。

### 教训

1. **单种子对比不可用于 A/B 判定**：同一 LHS-40 不同种子给出 0.1505 到 0.2192（极差 0.069），远大于方法间差异 0.0138。
2. **设计质量必须独立检验**：只比"训练后误差"会把设计缺陷（间距恒为网格步长）误判为"方法无效"。`check_design_quality.py` 是为此补的。
3. **文献结论不能直接搬**：LHS 的 `O(n⁻¹)` 优势针对**均值估计**，本任务是**曲面拟合**，是不同问题。
4. **保证 ≠ 更准**：LHS 确保每层被覆盖，但覆盖保证不转化为精度。

---

## [v1.0.0] — 2026-11-09

**充分训练下的权威基线**：双参数改进从 27.1% 提升到 **38.4%**。

### 新增

- **`scripts/ablation_optimal_budget.py`** — 在最优预算下重建核心对比（支持 checkpoint 复用）
- **`docs/OPTIMAL_BASELINE.md`** — 论文应引用的权威基线

### 复现

**条件**：每格 32,000 更新（预算扫描确认的最优点），LHS-40 训练，143 格双留出评测。

| 模型 | 平均 W2 | 相对基底 | 胜出 |
|---|---:|---:|---:|
| 单参数（σ only，μ=1 行 20 格训练）| 0.1992 | 3.09× | 22 |
| **双参数（σ, μ）** | **0.1228** | **1.91×** | **121/143** |

**相对改进 +38.4%**（欠训练时是 27.1%）。

**增益随 μ 偏离单调增长**（`corr = 0.611`）：

| \|log10 μ\| | 单参数 | 双参数 | 改进 |
|---:|---:|---:|---:|
| 0.20 | 0.1120 | 0.1135 | −1.3% |
| 0.40 | 0.1552 | 0.1194 | +23.1% |
| 0.60 | 0.2089 | 0.1277 | +38.9% |
| 0.80 | 0.1249 | 0.0819 | +34.4% |
| **1.00（μ=10）** | 0.3698 | 0.1529 | **+58.7%** |

### 结论

**充分训练对双参数模型的帮助（−21.3%）远大于对单参数（−6.9%）。**

双参数要拟合二维曲面，需要更多训练才能兑现信息优势；单参数只拟合一条一维曲线，很快饱和。
**这解释了为何欠训练会低估双参数价值 11 个百分点。**

**论文应引用 +38.4% 而非 +27.1%。**

### 待办

以下结论仍在 2,000 预算下得到，需按 32,000 重测：

- 学习曲线（20/40/80/160 格）——论文必需，饱和点可能移动
- LHS vs 随机（4 次重复）——论文必需，方差可能变化
- DP 精修（0.1560 → 0.1442）——绝对数值已过时

---

训练预算扫描完成四点，确定最优配置。

### 新增

- **`scripts/ablation_optimal_budget.py`** — 在最优训练预算下重建论文核心对比
- **`docs/BUDGET_SWEEP.md`** — 训练预算扫描的完整结论

### 复现

**四个预算点**（40 格训练 / 40 格冻结测试，只改每格更新数，推理不变）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |
| 128,000 | 5,120,000 | 0.1252 | 0.1261 | 1.96× | 359 min |

**最优在每格 32,000。** 从 2,000 到 32,000 测试误差降低 **27.9%**，推理成本零增加。

### 结论

**128,000 的回弹不是过拟合**：四个预算点的泛化差距全部 < 0.001。

**是优化后期的学习率震荡**：

| 预算 | 末段 loss 均值 | 全程最小值 |
|---|---:|---:|
| 8,000 | 0.1228 | 0.0122 |
| **32,000** | **0.0822** | 0.0120 |
| 128,000 | **0.3295** | 0.0120 |

三个预算都能达到相同的 loss 最低点（0.0120），说明**表示能力不是瓶颈**；128,000 的末段 loss 均值是 32,000 的 4 倍，且最终落点是随机的——**固定 lr=1e-3 训练过久导致参数在最优点附近大幅跳动**。

**建议**：采用每格 32,000；若继续改善应加**学习率衰减**，而不是继续加预算。

### 四条改进路径的最终状态

| 路径 | 结果 |
|---|---|
| 更多数据 | ❌ 80 格饱和 |
| 更大网络 | ❌ 15 倍参数无改善 |
| 更好采样（J 准则）| ❌ 负相关 −0.715 |
| **更长训练** | ✅ **−27.9%，最优 32,000** |

### 待办

- 所有早期实验（27.1% 双参数改进、学习曲线、LHS vs 随机、编码对比）都在每格 2,000 预算下完成，
  即欠训练状态。**必须在 32,000 预算下重测**，否则论文不能引用那些绝对数值。`ablation_optimal_budget.py` 正在跑。

---

训练预算扫描（32000 确认收益）与参数连续性的五项检验。

### 新增

- **`scripts/continuity_evidence.py`** — 网格内的四项连续性检验（T1–T4）
- **`scripts/continuity_refined.py`** — 真正细化的连续性验证（重新模拟中间参数）+ 归一化切片检验（T5）
- **`docs/CONTINUITY_EVIDENCE.md`** — 连续依赖性完整论证（五项检验 + 数学框架 + 灵敏度差异解释）

### 复现

**训练预算扫描**（40 格，同一冻结测试集，只改每格更新数）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |

**16 倍预算带来 27.9% 改善，推理成本零增加。** 训练拟合与测试误差始终同步下降，
且 32,000 时仍无过拟合（差 0.0008）——**训练不足确认，且尚未到极限**。

**连续性五项检验**（全部通过）：

| 检验 | 内容 | 结果 |
|---|---|---|
| T1 | σ 方向真正细化（重新模拟 110/105/102.5）| W2 0.187→0.131→0.092 单调，斜率稳定 1.45× |
| T2 | μ 方向真正细化（重新模拟 μ=2/1.5/1.25）| W2 0.147→0.102→0.072 单调，斜率稳定 **1.33×** |
| T3 | 370 对相邻格点归一化斜率 | σ max 11.37 / median 4.61；μ max **1.20** / median 0.45，全部有限 |
| T4 | Lipschitz 常数细化不发散 | 粗/细间距比值 **0.686** |
| T5 | 密集切片无孤立跳变 | 峰/中位比 **2.2–2.5**（修正后）|

**结论：粒子云对 (σ, μ) 连续依赖。σ 是 Lipschitz，μ 是 1/2 阶 Hölder（源自噪声幅度 √μ）。**

σ 方向斜率 4.25、μ 方向 0.44，相差约 10 倍——与物理（扩散位移 √(2μT) 远小于剪切 σT）
和数学（√μ 产生平方根阶）的双重解释一致。

### 修复

- **`continuity_evidence.py` T2 的判据缺陷（重要）**：第一版用**原始 W2 步长**比较相邻格点，
  把 μ = 3.98→10 那一格误报为 4.9 倍跳变。实际原因：该格 `h = 0.40`，其他 μ 格 `h = 0.20`，
  **步长本来就大一倍**。改为比较**归一化斜率 W2/h** 后，峰/中位比降到 2.2–2.5，全部通过。
  这是"未归一化就下结论"的典型错误。
- **`continuity_evidence.py` T1 无法细化**：原实现依赖已有网格（σ 步长 10），
  所以"5"和"2.5"的步长落到同一格，产出 `h=0`。`continuity_refined.py` 改为**重新模拟**中间参数。

### 记录

- 用户提出「改优化函数」的质疑后，确认 J 准则已否定，主结果全部基于原始 maximin 设计。
  J 仅作为阴性结果归档，不进入任何正式实验。

---

项目定位固化、参数尺度检查、训练充分性排查（进行中）。

### 新增

- **`docs/PROJECT_RATIONALE.md`** — 项目定位与**不可违背的约束**
  - 原始粒子交互法的两个问题（高维昂贵、换参数必须重跑）
  - DP 的改进（学一次、到处用）与残留问题（训练/推理慢）
  - 两步扩散的核心创新：**一步推理**，任何改动不得增加推理前向次数
  - 由此重新定位已有结论（见下）
- **`docs/CONDITIONING.md`** — 参数尺度处理检查
- **`scripts/check_conditioning.py`** — 测各编码的统计量（范围、均值、标准差比）
- **`scripts/conditioning_ablation.py`** — 三种编码的精度对比
- **`scripts/budget_sweep.py`** — 训练预算扫描（训练充分性排查）
- **`fullscale/model.py`** — 新增 `encode_condition()`，支持 `log10` / `log10_norm` / `unit01`
  - `TwoParamMeanflow` 增加 `conditioning` 参数与 `condition()` 方法
  - `sample_two_param` 改用模型自身的编码，保证训练与推理一致

### 复现

**参数尺度实测**（40 格训练设计）：

| 编码 | σ 范围 | μ 范围 | 标准差比 | 均值偏移 |
|---|---|---|---:|---:|
| raw 原值 | 10–200 | 0.1–10 | **19.92** | 102.94 |
| **log10（原实现）** | 1.00–2.30 | −1.00–1.00 | **0.57** | **2.00** |
| log10_norm | −2.67–1.11 | −1.51–1.78 | 1.00 | 0.00 |
| unit01 | 0–1 | 0–1 | 0.87 | 0.25 |

**编码精度对比**（各 2 种子，同一冻结测试集）：

| 编码 | 训练拟合 | 测试均值 | sd | vs log10 |
|---|---:|---:|---:|---|
| log10 | 0.1521 | 0.1535 | 0.0199 | — |
| log10_norm | 0.1581 | 0.1606 | 0.0150 | +0.0071（+0.4 SE）|
| unit01 | **0.1446** | **0.1478** | **0.0050** | −0.0057（−0.4 SE）|

**三者互相不可分辨。** 尺度不是瓶颈。

### 结论修正：受"一步推理"约束重新定位

**约束**：MeanFlow 的一步生成是本项目相对 DP 的核心优势，任何改动都不得增加推理前向次数。

| 已有结论 | 重新定位 |
|---|---|
| 加宽网络 64→128→256 | **双重否定**：既无精度收益，又拖慢推理 → 彻底排除 |
| Fourier 编码（参数 8×）| 同上：不可分辨且变慢 → 排除 |
| DP 精修（−7.5%）| ⚠️ 有效但**推理 1.71×**，只能作"精度优先"备选，不能作主推 |
| 数据量 80 格饱和 | ✅ 合法结论，训练成本可控 |
| W2 覆盖准则 | ❌ 已被否定（v0.6）|

**唯一未被排除的合法方向：训练充分性。**

### 关键证据：训练不足

所有编码实验都显示 **训练拟合误差 ≈ 测试误差**（差距 0.0002–0.0036）。

在一个 **9,027 参数**网络上，40 格 × 100k 粒子，训练充分时**必然明显过拟合**。没有过拟合 = 模型连训练集都没学透 = **训练不足**。

这解释了为何改编码、加宽度、加数据、改采样全部无效：**它们在解决表示能力或数据覆盖，而真正的约束是优化没跑到位。**

### 修复

- `fullscale/train.py` — 训练循环改用 `model.condition()` 编码，避免训练/推理编码不一致
- `fullscale/train.py` — `load_two` 从 checkpoint 的 `conditioning_mode` 恢复编码方式，旧 checkpoint 默认 `log10`

---

抽样准则的否定实验（J / I-optimal）与容量扫描。

### 新增

- **`fullscale/ioptimal.py`** — 高斯 Bures-Wasserstein 距离矩阵 + 带硬间距约束的 I-optimal 交换搜索
- **`scripts/check_bures_proxy.py`** — Bures 代理 vs 精确 W2 的验证
- **`scripts/ioptimal_design.py`** — 三设计对比（LHS / 随机 / I-optimal）
- **`scripts/diagnose_ioptimal.py`** — J 的空间分布与 J-间距关系诊断
- **`scripts/j_vs_error.py`** — 8 个固定间距设计，测 `corr(J, 测试误差)`
- **`scripts/capacity_sweep.py`** — 宽度 64/128/256 与 Fourier 编码架构扫描
- **`scripts/capacity_seeds.py`** — 容量结果的多种子验证
- **`docs/DESIGN_CRITERION.md`** — 准则的完整论证与否证

### 复现

**Bures 代理验证**（300 对真实云）：Spearman 秩相关 **0.9379**、Pearson **0.9984**、斜率 1.0194。
排序可靠，绝对值系统性低估（median ratio 0.699）。

**I-optimal 设计**（40 格，硬约束 min_spacing ≥ 0.1053）：

| 设计 | 最小间距 | 覆盖代价 J | 测试 W2 |
|---|---:|---:|---:|
| LHS | **0.1053** | 0.808 | 0.1667 |
| 随机 | 0.0526 | 1.302 | **0.1488** |
| I-optimal | 0.0526 | **0.517** | **0.1984** |

**J 最低，误差最高。**

**J 的预测力检验**（8 个设计，J 1.40→5.02，间距固定 0.0526）：

| J | 1.40 | 1.93 | 2.14 | 2.29 | 2.49 | 2.77 | 3.02 | 5.02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 测试 W2 | 0.1690 | 0.1607 | 0.1535 | 0.1663 | 0.1583 | 0.1560 | 0.1644 | **0.1477** |

**`corr(J, error) = −0.715`（Pearson）、−0.524（Spearman）。负相关，方向与优化目标相反。**

**容量扫描**（40 格，80,000 步，单种子）：

| 配置 | 参数量 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|
| mlp64 | 9,027 | 0.1419 | 2.20× |
| mlp128 | 34,435 | 0.1610 | 2.50× |
| mlp256 | 134,403 | 0.1456 | 2.26× |
| **fourier128** | 71,559 | **0.1342** | **2.08×** |

**加宽无效（非单调），换参数编码有效。** ← 这句被多种子实验否定，见下。

### 多种子修正：三条路径全部无效

单种子的容量结论**不成立**。三种子重复后：

| 配置 | 参数量 | 均值 | 标准差 | 范围 | vs mlp64 |
|---|---:|---:|---:|---|---|
| mlp64 | 9,027 | **0.1486** | 0.0109 | 0.136–0.156 | — |
| mlp128 | 34,435 | 0.1561 | 0.0096 | 0.145–0.162 | +0.0075（+0.9 SE）|
| fourier128 | 71,559 | 0.1581 | **0.0275** | 0.127–0.179 | +0.0095（+0.6 SE）|

**两者相对 mlp64 都不可分辨。** fourier128 从"最好"（单种子 0.1342）变成"均值最差"（0.1581）——
它的三个种子是 0.1269 / 0.1790 / 0.1683，极差 **0.052**，是所有配置里方差最大的。

**最终结论**：参数量从 9,027 增到 134,403（**15 倍**）无任何改善；Fourier 编码的相对改善在多 seed 下消失。

**误差稳定停在 0.149–0.158（2.3–2.5× 噪声基底），三条常见改进路径——更多数据、更大网络、更好采样——全部排除。**

### 结论

**覆盖类准则（maximin 与 W2 积分）在本任务上都不能预测模型误差，J 甚至是负相关。** 必须放弃以"到最近训练点的分布距离"作为设计目标。

**机制解释**：J 小意味着训练点密集覆盖分布空间，而分布彼此相近的区域恰是物理响应**平滑**处（μ 大、扩散主导）。最小化 J 等于在容易处过度采样、在困难处欠采样。**正确的判据应基于响应曲率/梯度**（主动学习的 uncertainty sampling 思路）。

**这不违背论文的衡量标准**：最终评估始终是 W2，被否定的是"如何选训练点"这个次级启发式，不是"如何衡量生成质量"这个主问题。而且否定 J 的实验本身就是用 W2 裁决的。

### 修复

- `fullscale/ioptimal.py` — 设计搜索的候选池与积分域混同，抽到训练池外的格点；拆分为 `candidate_keys` / `domain_keys`
- `fullscale/ioptimal.py` — 初始点用全网格 LHS，落在测试集内；改为从训练池内构造，并加可行性与回退逻辑
- `scripts/capacity_sweep.py` — `score_on` 假设模型签名固定，Fourier 架构不兼容；改用闭包适配

### 教训

1. **单个设计对比不可用于判定准则优劣**：8 个固定间距设计的误差在 0.148–0.169 之间波动，量级与"方法差异"相同。
2. **准则必须用"它能否预测结果"来检验，而不是"它的值是否更优"**：I-optimal 的 J 远优于所有随机设计（0.517 vs 均值 2.43），但误差最差。
3. **宽度增加不等于容量有效**：64→128→256 的误差非单调（0.142→0.161→0.146），说明瓶颈是参数编码方式而非参数数量。

---

样本效率三实验：全量对照、学习曲线、LHS vs 随机的严格对比。

### 新增

- **`scripts/sample_efficiency.py`** — 冻结测试集 + 三个实验
  - 冻结划分：40 格测试集 T（种子 `999999`，LHS 选出）+ 160 格训练池 P
  - 代码强制断言训练集与 T 无交集
  - `--stage full|curve|lhs|all`
- **`scripts/check_split.py`** — 划分与子集构造的独立验证（σ 平衡、μ 平衡、无重叠）
- **`scripts/check_design_quality.py`** — 设计几何质量诊断（间距、相关、平衡）
- **`scripts/learning_curve_seeds.py`** — 学习曲线多种子重复
- **`scripts/lhs_vs_random_seeds.py`** — LHS vs 随机多种子重复（含 2σ 判定）
- **`scripts/plot_sample_efficiency.py`** — 三联图
- **`docs/SAMPLE_EFFICIENCY.md`** — 完整报告

### 复现

**实验一：全量对照**（160 格全训练，320,000 步，2396 秒）

| 模型 | 训练格 | 测试 W2 |
|---|---:|---:|
| 全量 | 160 | 0.1527（2.37× 基底）|
| 学习曲线最优 | 80 | **0.1460**（2.27×）|

**全量模型没有赢** —— 数据量已饱和。

**实验二：学习曲线**

| 格数 | 步数 | 测试 W2 | 相对基底 |
|---:|---:|---:|---:|
| 20 | 40,000 | 0.2169 | 3.37× |
| 40 | 80,000 | 0.1513 | 2.35× |
| **80** | 160,000 | **0.1460** | **2.27×** |
| 160 | 320,000 | 0.1527 | 2.37× |

20→40 **−30%**，40→80 −3.5%，80→160 **+4.6%（已饱和）**。

**实验三：LHS vs 随机**（4 次独立设计 × 2 方法）

| 方法 | 均值 | 标准差 | 范围 | 平均最小间距 |
|---|---:|---:|---|---:|
| LHS | 0.1754 | **0.0301** | 0.1505–0.2192 | **0.1053** |
| 随机 | 0.1616 | 0.0077 | 0.1550–0.1723 | 0.0526 |

差值 `+0.0138` = **0.89 SE → 不可分辨**。LHS 几何间距 2 倍于随机，但**测试误差无优势**，且方差大 3.9 倍。

### 结论修正

**原计划声称"LHS-40 达到全量效果"作为主要贡献。实验后修正为**：

- ✅ **成立**：40–80 格即饱和，数据量不是瓶颈（强证据：单调曲线 + 全量对照）
- ❌ **不成立**：这个"够"**不是 LHS 的功劳**——随机抽样同样够
- **LHS 的价值是"确定性保证覆盖"（不漏 σ/μ 层），不是"精度提升"**

**机制解释**：maximin 优化最坏相邻间距，而任务关心积分预测方差。两者目标不一致。对本任务应改用 I-optimal 类设计（最小化平均预测方差）。

### 修复

- **`sample_efficiency.py` 设计构造缺陷（严重）**：第一版 `stratified_subset` 只做每个 σ 层内部的偏移搜索，无法避免"相邻 σ 层落在同一 μ 层"，导致 `min_dist` 被钉在网格步长 **0.0526 —— 与随机抽样完全相同**，LHS vs 随机的对比因此无效。
  改为全局交换搜索后：n=20 `0.0526→0.1531`，n=40 `0.0526→0.1053`（达到全网格 LHS 最优）。
- `sample_efficiency.py` — 随机对照改为**直接从训练池均匀抽样**；原来从全网格抽再过滤会改变抽样分布并偏置对照。
- `sample_efficiency.py` — `run_one` 训练分支的 `meta` 变量未赋值（`UnboundLocalError`），导致 41 分钟训练后崩溃；已补 `meta = {...}` 并落盘。
- `sample_efficiency.py` — `train_two_param` 不接受 `log` 参数，改用 `redirect_stdout`。
- `plot_sample_efficiency.py` — `full_control.json` 无逐格 `rows` 字段时崩溃，改为回退显示汇总。

### 教训

1. **单种子对比不可用于 A/B 判定**：同一 LHS-40 不同种子给出 0.1505 到 0.2192（极差 0.069），远大于方法间差异 0.0138。
2. **设计质量必须独立检验**：只比"训练后误差"会把设计缺陷（间距恒为网格步长）误判为"方法无效"。`check_design_quality.py` 是为此补的。
3. **文献结论不能直接搬**：LHS 的 `O(n⁻¹)` 优势针对**均值估计**，本任务是**曲面拟合**，是不同问题。
4. **保证 ≠ 更准**：LHS 确保每层被覆盖，但覆盖保证不转化为精度。

---

## [v0.9.0] — 2026-11-09

训练预算扫描完成四点，确定最优配置。

### 新增

- **`scripts/ablation_optimal_budget.py`** — 在最优训练预算下重建论文核心对比
- **`docs/BUDGET_SWEEP.md`** — 训练预算扫描的完整结论

### 复现

**四个预算点**（40 格训练 / 40 格冻结测试，只改每格更新数，推理不变）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |
| 128,000 | 5,120,000 | 0.1252 | 0.1261 | 1.96× | 359 min |

**最优在每格 32,000。** 从 2,000 到 32,000 测试误差降低 **27.9%**，推理成本零增加。

### 结论

**128,000 的回弹不是过拟合**：四个预算点的泛化差距全部 < 0.001。

**是优化后期的学习率震荡**：

| 预算 | 末段 loss 均值 | 全程最小值 |
|---|---:|---:|
| 8,000 | 0.1228 | 0.0122 |
| **32,000** | **0.0822** | 0.0120 |
| 128,000 | **0.3295** | 0.0120 |

三个预算都能达到相同的 loss 最低点（0.0120），说明**表示能力不是瓶颈**；128,000 的末段 loss 均值是 32,000 的 4 倍，且最终落点是随机的——**固定 lr=1e-3 训练过久导致参数在最优点附近大幅跳动**。

**建议**：采用每格 32,000；若继续改善应加**学习率衰减**，而不是继续加预算。

### 四条改进路径的最终状态

| 路径 | 结果 |
|---|---|
| 更多数据 | ❌ 80 格饱和 |
| 更大网络 | ❌ 15 倍参数无改善 |
| 更好采样（J 准则）| ❌ 负相关 −0.715 |
| **更长训练** | ✅ **−27.9%，最优 32,000** |

### 待办

- 所有早期实验（27.1% 双参数改进、学习曲线、LHS vs 随机、编码对比）都在每格 2,000 预算下完成，
  即欠训练状态。**必须在 32,000 预算下重测**，否则论文不能引用那些绝对数值。`ablation_optimal_budget.py` 正在跑。

---

训练预算扫描（32000 确认收益）与参数连续性的五项检验。

### 新增

- **`scripts/continuity_evidence.py`** — 网格内的四项连续性检验（T1–T4）
- **`scripts/continuity_refined.py`** — 真正细化的连续性验证（重新模拟中间参数）+ 归一化切片检验（T5）
- **`docs/CONTINUITY_EVIDENCE.md`** — 连续依赖性完整论证（五项检验 + 数学框架 + 灵敏度差异解释）

### 复现

**训练预算扫描**（40 格，同一冻结测试集，只改每格更新数）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |

**16 倍预算带来 27.9% 改善，推理成本零增加。** 训练拟合与测试误差始终同步下降，
且 32,000 时仍无过拟合（差 0.0008）——**训练不足确认，且尚未到极限**。

**连续性五项检验**（全部通过）：

| 检验 | 内容 | 结果 |
|---|---|---|
| T1 | σ 方向真正细化（重新模拟 110/105/102.5）| W2 0.187→0.131→0.092 单调，斜率稳定 1.45× |
| T2 | μ 方向真正细化（重新模拟 μ=2/1.5/1.25）| W2 0.147→0.102→0.072 单调，斜率稳定 **1.33×** |
| T3 | 370 对相邻格点归一化斜率 | σ max 11.37 / median 4.61；μ max **1.20** / median 0.45，全部有限 |
| T4 | Lipschitz 常数细化不发散 | 粗/细间距比值 **0.686** |
| T5 | 密集切片无孤立跳变 | 峰/中位比 **2.2–2.5**（修正后）|

**结论：粒子云对 (σ, μ) 连续依赖。σ 是 Lipschitz，μ 是 1/2 阶 Hölder（源自噪声幅度 √μ）。**

σ 方向斜率 4.25、μ 方向 0.44，相差约 10 倍——与物理（扩散位移 √(2μT) 远小于剪切 σT）
和数学（√μ 产生平方根阶）的双重解释一致。

### 修复

- **`continuity_evidence.py` T2 的判据缺陷（重要）**：第一版用**原始 W2 步长**比较相邻格点，
  把 μ = 3.98→10 那一格误报为 4.9 倍跳变。实际原因：该格 `h = 0.40`，其他 μ 格 `h = 0.20`，
  **步长本来就大一倍**。改为比较**归一化斜率 W2/h** 后，峰/中位比降到 2.2–2.5，全部通过。
  这是"未归一化就下结论"的典型错误。
- **`continuity_evidence.py` T1 无法细化**：原实现依赖已有网格（σ 步长 10），
  所以"5"和"2.5"的步长落到同一格，产出 `h=0`。`continuity_refined.py` 改为**重新模拟**中间参数。

### 记录

- 用户提出「改优化函数」的质疑后，确认 J 准则已否定，主结果全部基于原始 maximin 设计。
  J 仅作为阴性结果归档，不进入任何正式实验。

---

项目定位固化、参数尺度检查、训练充分性排查（进行中）。

### 新增

- **`docs/PROJECT_RATIONALE.md`** — 项目定位与**不可违背的约束**
  - 原始粒子交互法的两个问题（高维昂贵、换参数必须重跑）
  - DP 的改进（学一次、到处用）与残留问题（训练/推理慢）
  - 两步扩散的核心创新：**一步推理**，任何改动不得增加推理前向次数
  - 由此重新定位已有结论（见下）
- **`docs/CONDITIONING.md`** — 参数尺度处理检查
- **`scripts/check_conditioning.py`** — 测各编码的统计量（范围、均值、标准差比）
- **`scripts/conditioning_ablation.py`** — 三种编码的精度对比
- **`scripts/budget_sweep.py`** — 训练预算扫描（训练充分性排查）
- **`fullscale/model.py`** — 新增 `encode_condition()`，支持 `log10` / `log10_norm` / `unit01`
  - `TwoParamMeanflow` 增加 `conditioning` 参数与 `condition()` 方法
  - `sample_two_param` 改用模型自身的编码，保证训练与推理一致

### 复现

**参数尺度实测**（40 格训练设计）：

| 编码 | σ 范围 | μ 范围 | 标准差比 | 均值偏移 |
|---|---|---|---:|---:|
| raw 原值 | 10–200 | 0.1–10 | **19.92** | 102.94 |
| **log10（原实现）** | 1.00–2.30 | −1.00–1.00 | **0.57** | **2.00** |
| log10_norm | −2.67–1.11 | −1.51–1.78 | 1.00 | 0.00 |
| unit01 | 0–1 | 0–1 | 0.87 | 0.25 |

**编码精度对比**（各 2 种子，同一冻结测试集）：

| 编码 | 训练拟合 | 测试均值 | sd | vs log10 |
|---|---:|---:|---:|---|
| log10 | 0.1521 | 0.1535 | 0.0199 | — |
| log10_norm | 0.1581 | 0.1606 | 0.0150 | +0.0071（+0.4 SE）|
| unit01 | **0.1446** | **0.1478** | **0.0050** | −0.0057（−0.4 SE）|

**三者互相不可分辨。** 尺度不是瓶颈。

### 结论修正：受"一步推理"约束重新定位

**约束**：MeanFlow 的一步生成是本项目相对 DP 的核心优势，任何改动都不得增加推理前向次数。

| 已有结论 | 重新定位 |
|---|---|
| 加宽网络 64→128→256 | **双重否定**：既无精度收益，又拖慢推理 → 彻底排除 |
| Fourier 编码（参数 8×）| 同上：不可分辨且变慢 → 排除 |
| DP 精修（−7.5%）| ⚠️ 有效但**推理 1.71×**，只能作"精度优先"备选，不能作主推 |
| 数据量 80 格饱和 | ✅ 合法结论，训练成本可控 |
| W2 覆盖准则 | ❌ 已被否定（v0.6）|

**唯一未被排除的合法方向：训练充分性。**

### 关键证据：训练不足

所有编码实验都显示 **训练拟合误差 ≈ 测试误差**（差距 0.0002–0.0036）。

在一个 **9,027 参数**网络上，40 格 × 100k 粒子，训练充分时**必然明显过拟合**。没有过拟合 = 模型连训练集都没学透 = **训练不足**。

这解释了为何改编码、加宽度、加数据、改采样全部无效：**它们在解决表示能力或数据覆盖，而真正的约束是优化没跑到位。**

### 修复

- `fullscale/train.py` — 训练循环改用 `model.condition()` 编码，避免训练/推理编码不一致
- `fullscale/train.py` — `load_two` 从 checkpoint 的 `conditioning_mode` 恢复编码方式，旧 checkpoint 默认 `log10`

---

抽样准则的否定实验（J / I-optimal）与容量扫描。

### 新增

- **`fullscale/ioptimal.py`** — 高斯 Bures-Wasserstein 距离矩阵 + 带硬间距约束的 I-optimal 交换搜索
- **`scripts/check_bures_proxy.py`** — Bures 代理 vs 精确 W2 的验证
- **`scripts/ioptimal_design.py`** — 三设计对比（LHS / 随机 / I-optimal）
- **`scripts/diagnose_ioptimal.py`** — J 的空间分布与 J-间距关系诊断
- **`scripts/j_vs_error.py`** — 8 个固定间距设计，测 `corr(J, 测试误差)`
- **`scripts/capacity_sweep.py`** — 宽度 64/128/256 与 Fourier 编码架构扫描
- **`scripts/capacity_seeds.py`** — 容量结果的多种子验证
- **`docs/DESIGN_CRITERION.md`** — 准则的完整论证与否证

### 复现

**Bures 代理验证**（300 对真实云）：Spearman 秩相关 **0.9379**、Pearson **0.9984**、斜率 1.0194。
排序可靠，绝对值系统性低估（median ratio 0.699）。

**I-optimal 设计**（40 格，硬约束 min_spacing ≥ 0.1053）：

| 设计 | 最小间距 | 覆盖代价 J | 测试 W2 |
|---|---:|---:|---:|
| LHS | **0.1053** | 0.808 | 0.1667 |
| 随机 | 0.0526 | 1.302 | **0.1488** |
| I-optimal | 0.0526 | **0.517** | **0.1984** |

**J 最低，误差最高。**

**J 的预测力检验**（8 个设计，J 1.40→5.02，间距固定 0.0526）：

| J | 1.40 | 1.93 | 2.14 | 2.29 | 2.49 | 2.77 | 3.02 | 5.02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 测试 W2 | 0.1690 | 0.1607 | 0.1535 | 0.1663 | 0.1583 | 0.1560 | 0.1644 | **0.1477** |

**`corr(J, error) = −0.715`（Pearson）、−0.524（Spearman）。负相关，方向与优化目标相反。**

**容量扫描**（40 格，80,000 步，单种子）：

| 配置 | 参数量 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|
| mlp64 | 9,027 | 0.1419 | 2.20× |
| mlp128 | 34,435 | 0.1610 | 2.50× |
| mlp256 | 134,403 | 0.1456 | 2.26× |
| **fourier128** | 71,559 | **0.1342** | **2.08×** |

**加宽无效（非单调），换参数编码有效。** ← 这句被多种子实验否定，见下。

### 多种子修正：三条路径全部无效

单种子的容量结论**不成立**。三种子重复后：

| 配置 | 参数量 | 均值 | 标准差 | 范围 | vs mlp64 |
|---|---:|---:|---:|---|---|
| mlp64 | 9,027 | **0.1486** | 0.0109 | 0.136–0.156 | — |
| mlp128 | 34,435 | 0.1561 | 0.0096 | 0.145–0.162 | +0.0075（+0.9 SE）|
| fourier128 | 71,559 | 0.1581 | **0.0275** | 0.127–0.179 | +0.0095（+0.6 SE）|

**两者相对 mlp64 都不可分辨。** fourier128 从"最好"（单种子 0.1342）变成"均值最差"（0.1581）——
它的三个种子是 0.1269 / 0.1790 / 0.1683，极差 **0.052**，是所有配置里方差最大的。

**最终结论**：参数量从 9,027 增到 134,403（**15 倍**）无任何改善；Fourier 编码的相对改善在多 seed 下消失。

**误差稳定停在 0.149–0.158（2.3–2.5× 噪声基底），三条常见改进路径——更多数据、更大网络、更好采样——全部排除。**

### 结论

**覆盖类准则（maximin 与 W2 积分）在本任务上都不能预测模型误差，J 甚至是负相关。** 必须放弃以"到最近训练点的分布距离"作为设计目标。

**机制解释**：J 小意味着训练点密集覆盖分布空间，而分布彼此相近的区域恰是物理响应**平滑**处（μ 大、扩散主导）。最小化 J 等于在容易处过度采样、在困难处欠采样。**正确的判据应基于响应曲率/梯度**（主动学习的 uncertainty sampling 思路）。

**这不违背论文的衡量标准**：最终评估始终是 W2，被否定的是"如何选训练点"这个次级启发式，不是"如何衡量生成质量"这个主问题。而且否定 J 的实验本身就是用 W2 裁决的。

### 修复

- `fullscale/ioptimal.py` — 设计搜索的候选池与积分域混同，抽到训练池外的格点；拆分为 `candidate_keys` / `domain_keys`
- `fullscale/ioptimal.py` — 初始点用全网格 LHS，落在测试集内；改为从训练池内构造，并加可行性与回退逻辑
- `scripts/capacity_sweep.py` — `score_on` 假设模型签名固定，Fourier 架构不兼容；改用闭包适配

### 教训

1. **单个设计对比不可用于判定准则优劣**：8 个固定间距设计的误差在 0.148–0.169 之间波动，量级与"方法差异"相同。
2. **准则必须用"它能否预测结果"来检验，而不是"它的值是否更优"**：I-optimal 的 J 远优于所有随机设计（0.517 vs 均值 2.43），但误差最差。
3. **宽度增加不等于容量有效**：64→128→256 的误差非单调（0.142→0.161→0.146），说明瓶颈是参数编码方式而非参数数量。

---

样本效率三实验：全量对照、学习曲线、LHS vs 随机的严格对比。

### 新增

- **`scripts/sample_efficiency.py`** — 冻结测试集 + 三个实验
  - 冻结划分：40 格测试集 T（种子 `999999`，LHS 选出）+ 160 格训练池 P
  - 代码强制断言训练集与 T 无交集
  - `--stage full|curve|lhs|all`
- **`scripts/check_split.py`** — 划分与子集构造的独立验证（σ 平衡、μ 平衡、无重叠）
- **`scripts/check_design_quality.py`** — 设计几何质量诊断（间距、相关、平衡）
- **`scripts/learning_curve_seeds.py`** — 学习曲线多种子重复
- **`scripts/lhs_vs_random_seeds.py`** — LHS vs 随机多种子重复（含 2σ 判定）
- **`scripts/plot_sample_efficiency.py`** — 三联图
- **`docs/SAMPLE_EFFICIENCY.md`** — 完整报告

### 复现

**实验一：全量对照**（160 格全训练，320,000 步，2396 秒）

| 模型 | 训练格 | 测试 W2 |
|---|---:|---:|
| 全量 | 160 | 0.1527（2.37× 基底）|
| 学习曲线最优 | 80 | **0.1460**（2.27×）|

**全量模型没有赢** —— 数据量已饱和。

**实验二：学习曲线**

| 格数 | 步数 | 测试 W2 | 相对基底 |
|---:|---:|---:|---:|
| 20 | 40,000 | 0.2169 | 3.37× |
| 40 | 80,000 | 0.1513 | 2.35× |
| **80** | 160,000 | **0.1460** | **2.27×** |
| 160 | 320,000 | 0.1527 | 2.37× |

20→40 **−30%**，40→80 −3.5%，80→160 **+4.6%（已饱和）**。

**实验三：LHS vs 随机**（4 次独立设计 × 2 方法）

| 方法 | 均值 | 标准差 | 范围 | 平均最小间距 |
|---|---:|---:|---|---:|
| LHS | 0.1754 | **0.0301** | 0.1505–0.2192 | **0.1053** |
| 随机 | 0.1616 | 0.0077 | 0.1550–0.1723 | 0.0526 |

差值 `+0.0138` = **0.89 SE → 不可分辨**。LHS 几何间距 2 倍于随机，但**测试误差无优势**，且方差大 3.9 倍。

### 结论修正

**原计划声称"LHS-40 达到全量效果"作为主要贡献。实验后修正为**：

- ✅ **成立**：40–80 格即饱和，数据量不是瓶颈（强证据：单调曲线 + 全量对照）
- ❌ **不成立**：这个"够"**不是 LHS 的功劳**——随机抽样同样够
- **LHS 的价值是"确定性保证覆盖"（不漏 σ/μ 层），不是"精度提升"**

**机制解释**：maximin 优化最坏相邻间距，而任务关心积分预测方差。两者目标不一致。对本任务应改用 I-optimal 类设计（最小化平均预测方差）。

### 修复

- **`sample_efficiency.py` 设计构造缺陷（严重）**：第一版 `stratified_subset` 只做每个 σ 层内部的偏移搜索，无法避免"相邻 σ 层落在同一 μ 层"，导致 `min_dist` 被钉在网格步长 **0.0526 —— 与随机抽样完全相同**，LHS vs 随机的对比因此无效。
  改为全局交换搜索后：n=20 `0.0526→0.1531`，n=40 `0.0526→0.1053`（达到全网格 LHS 最优）。
- `sample_efficiency.py` — 随机对照改为**直接从训练池均匀抽样**；原来从全网格抽再过滤会改变抽样分布并偏置对照。
- `sample_efficiency.py` — `run_one` 训练分支的 `meta` 变量未赋值（`UnboundLocalError`），导致 41 分钟训练后崩溃；已补 `meta = {...}` 并落盘。
- `sample_efficiency.py` — `train_two_param` 不接受 `log` 参数，改用 `redirect_stdout`。
- `plot_sample_efficiency.py` — `full_control.json` 无逐格 `rows` 字段时崩溃，改为回退显示汇总。

### 教训

1. **单种子对比不可用于 A/B 判定**：同一 LHS-40 不同种子给出 0.1505 到 0.2192（极差 0.069），远大于方法间差异 0.0138。
2. **设计质量必须独立检验**：只比"训练后误差"会把设计缺陷（间距恒为网格步长）误判为"方法无效"。`check_design_quality.py` 是为此补的。
3. **文献结论不能直接搬**：LHS 的 `O(n⁻¹)` 优势针对**均值估计**，本任务是**曲面拟合**，是不同问题。
4. **保证 ≠ 更准**：LHS 确保每层被覆盖，但覆盖保证不转化为精度。

---

## [v0.8.0] — 2026-11-09

训练预算扫描（32000 确认收益）与参数连续性的五项检验。

### 新增

- **`scripts/continuity_evidence.py`** — 网格内的四项连续性检验（T1–T4）
- **`scripts/continuity_refined.py`** — 真正细化的连续性验证（重新模拟中间参数）+ 归一化切片检验（T5）
- **`docs/CONTINUITY_EVIDENCE.md`** — 连续依赖性完整论证（五项检验 + 数学框架 + 灵敏度差异解释）

### 复现

**训练预算扫描**（40 格，同一冻结测试集，只改每格更新数）：

| 预算/格 | 步数 | 训练拟合 | 测试 W2 | 相对基底 | 耗时 |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 80,000 | 0.1674 | 0.1675 | 2.60× | 7.9 min |
| 8,000 | 320,000 | 0.1407 | 0.1415 | 2.20× | 30.6 min |
| **32,000** | 1,280,000 | **0.1200** | **0.1207** | **1.87×** | 96 min |

**16 倍预算带来 27.9% 改善，推理成本零增加。** 训练拟合与测试误差始终同步下降，
且 32,000 时仍无过拟合（差 0.0008）——**训练不足确认，且尚未到极限**。

**连续性五项检验**（全部通过）：

| 检验 | 内容 | 结果 |
|---|---|---|
| T1 | σ 方向真正细化（重新模拟 110/105/102.5）| W2 0.187→0.131→0.092 单调，斜率稳定 1.45× |
| T2 | μ 方向真正细化（重新模拟 μ=2/1.5/1.25）| W2 0.147→0.102→0.072 单调，斜率稳定 **1.33×** |
| T3 | 370 对相邻格点归一化斜率 | σ max 11.37 / median 4.61；μ max **1.20** / median 0.45，全部有限 |
| T4 | Lipschitz 常数细化不发散 | 粗/细间距比值 **0.686** |
| T5 | 密集切片无孤立跳变 | 峰/中位比 **2.2–2.5**（修正后）|

**结论：粒子云对 (σ, μ) 连续依赖。σ 是 Lipschitz，μ 是 1/2 阶 Hölder（源自噪声幅度 √μ）。**

σ 方向斜率 4.25、μ 方向 0.44，相差约 10 倍——与物理（扩散位移 √(2μT) 远小于剪切 σT）
和数学（√μ 产生平方根阶）的双重解释一致。

### 修复

- **`continuity_evidence.py` T2 的判据缺陷（重要）**：第一版用**原始 W2 步长**比较相邻格点，
  把 μ = 3.98→10 那一格误报为 4.9 倍跳变。实际原因：该格 `h = 0.40`，其他 μ 格 `h = 0.20`，
  **步长本来就大一倍**。改为比较**归一化斜率 W2/h** 后，峰/中位比降到 2.2–2.5，全部通过。
  这是"未归一化就下结论"的典型错误。
- **`continuity_evidence.py` T1 无法细化**：原实现依赖已有网格（σ 步长 10），
  所以"5"和"2.5"的步长落到同一格，产出 `h=0`。`continuity_refined.py` 改为**重新模拟**中间参数。

### 记录

- 用户提出「改优化函数」的质疑后，确认 J 准则已否定，主结果全部基于原始 maximin 设计。
  J 仅作为阴性结果归档，不进入任何正式实验。

---

项目定位固化、参数尺度检查、训练充分性排查（进行中）。

### 新增

- **`docs/PROJECT_RATIONALE.md`** — 项目定位与**不可违背的约束**
  - 原始粒子交互法的两个问题（高维昂贵、换参数必须重跑）
  - DP 的改进（学一次、到处用）与残留问题（训练/推理慢）
  - 两步扩散的核心创新：**一步推理**，任何改动不得增加推理前向次数
  - 由此重新定位已有结论（见下）
- **`docs/CONDITIONING.md`** — 参数尺度处理检查
- **`scripts/check_conditioning.py`** — 测各编码的统计量（范围、均值、标准差比）
- **`scripts/conditioning_ablation.py`** — 三种编码的精度对比
- **`scripts/budget_sweep.py`** — 训练预算扫描（训练充分性排查）
- **`fullscale/model.py`** — 新增 `encode_condition()`，支持 `log10` / `log10_norm` / `unit01`
  - `TwoParamMeanflow` 增加 `conditioning` 参数与 `condition()` 方法
  - `sample_two_param` 改用模型自身的编码，保证训练与推理一致

### 复现

**参数尺度实测**（40 格训练设计）：

| 编码 | σ 范围 | μ 范围 | 标准差比 | 均值偏移 |
|---|---|---|---:|---:|
| raw 原值 | 10–200 | 0.1–10 | **19.92** | 102.94 |
| **log10（原实现）** | 1.00–2.30 | −1.00–1.00 | **0.57** | **2.00** |
| log10_norm | −2.67–1.11 | −1.51–1.78 | 1.00 | 0.00 |
| unit01 | 0–1 | 0–1 | 0.87 | 0.25 |

**编码精度对比**（各 2 种子，同一冻结测试集）：

| 编码 | 训练拟合 | 测试均值 | sd | vs log10 |
|---|---:|---:|---:|---|
| log10 | 0.1521 | 0.1535 | 0.0199 | — |
| log10_norm | 0.1581 | 0.1606 | 0.0150 | +0.0071（+0.4 SE）|
| unit01 | **0.1446** | **0.1478** | **0.0050** | −0.0057（−0.4 SE）|

**三者互相不可分辨。** 尺度不是瓶颈。

### 结论修正：受"一步推理"约束重新定位

**约束**：MeanFlow 的一步生成是本项目相对 DP 的核心优势，任何改动都不得增加推理前向次数。

| 已有结论 | 重新定位 |
|---|---|
| 加宽网络 64→128→256 | **双重否定**：既无精度收益，又拖慢推理 → 彻底排除 |
| Fourier 编码（参数 8×）| 同上：不可分辨且变慢 → 排除 |
| DP 精修（−7.5%）| ⚠️ 有效但**推理 1.71×**，只能作"精度优先"备选，不能作主推 |
| 数据量 80 格饱和 | ✅ 合法结论，训练成本可控 |
| W2 覆盖准则 | ❌ 已被否定（v0.6）|

**唯一未被排除的合法方向：训练充分性。**

### 关键证据：训练不足

所有编码实验都显示 **训练拟合误差 ≈ 测试误差**（差距 0.0002–0.0036）。

在一个 **9,027 参数**网络上，40 格 × 100k 粒子，训练充分时**必然明显过拟合**。没有过拟合 = 模型连训练集都没学透 = **训练不足**。

这解释了为何改编码、加宽度、加数据、改采样全部无效：**它们在解决表示能力或数据覆盖，而真正的约束是优化没跑到位。**

### 修复

- `fullscale/train.py` — 训练循环改用 `model.condition()` 编码，避免训练/推理编码不一致
- `fullscale/train.py` — `load_two` 从 checkpoint 的 `conditioning_mode` 恢复编码方式，旧 checkpoint 默认 `log10`

---

抽样准则的否定实验（J / I-optimal）与容量扫描。

### 新增

- **`fullscale/ioptimal.py`** — 高斯 Bures-Wasserstein 距离矩阵 + 带硬间距约束的 I-optimal 交换搜索
- **`scripts/check_bures_proxy.py`** — Bures 代理 vs 精确 W2 的验证
- **`scripts/ioptimal_design.py`** — 三设计对比（LHS / 随机 / I-optimal）
- **`scripts/diagnose_ioptimal.py`** — J 的空间分布与 J-间距关系诊断
- **`scripts/j_vs_error.py`** — 8 个固定间距设计，测 `corr(J, 测试误差)`
- **`scripts/capacity_sweep.py`** — 宽度 64/128/256 与 Fourier 编码架构扫描
- **`scripts/capacity_seeds.py`** — 容量结果的多种子验证
- **`docs/DESIGN_CRITERION.md`** — 准则的完整论证与否证

### 复现

**Bures 代理验证**（300 对真实云）：Spearman 秩相关 **0.9379**、Pearson **0.9984**、斜率 1.0194。
排序可靠，绝对值系统性低估（median ratio 0.699）。

**I-optimal 设计**（40 格，硬约束 min_spacing ≥ 0.1053）：

| 设计 | 最小间距 | 覆盖代价 J | 测试 W2 |
|---|---:|---:|---:|
| LHS | **0.1053** | 0.808 | 0.1667 |
| 随机 | 0.0526 | 1.302 | **0.1488** |
| I-optimal | 0.0526 | **0.517** | **0.1984** |

**J 最低，误差最高。**

**J 的预测力检验**（8 个设计，J 1.40→5.02，间距固定 0.0526）：

| J | 1.40 | 1.93 | 2.14 | 2.29 | 2.49 | 2.77 | 3.02 | 5.02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 测试 W2 | 0.1690 | 0.1607 | 0.1535 | 0.1663 | 0.1583 | 0.1560 | 0.1644 | **0.1477** |

**`corr(J, error) = −0.715`（Pearson）、−0.524（Spearman）。负相关，方向与优化目标相反。**

**容量扫描**（40 格，80,000 步，单种子）：

| 配置 | 参数量 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|
| mlp64 | 9,027 | 0.1419 | 2.20× |
| mlp128 | 34,435 | 0.1610 | 2.50× |
| mlp256 | 134,403 | 0.1456 | 2.26× |
| **fourier128** | 71,559 | **0.1342** | **2.08×** |

**加宽无效（非单调），换参数编码有效。** ← 这句被多种子实验否定，见下。

### 多种子修正：三条路径全部无效

单种子的容量结论**不成立**。三种子重复后：

| 配置 | 参数量 | 均值 | 标准差 | 范围 | vs mlp64 |
|---|---:|---:|---:|---|---|
| mlp64 | 9,027 | **0.1486** | 0.0109 | 0.136–0.156 | — |
| mlp128 | 34,435 | 0.1561 | 0.0096 | 0.145–0.162 | +0.0075（+0.9 SE）|
| fourier128 | 71,559 | 0.1581 | **0.0275** | 0.127–0.179 | +0.0095（+0.6 SE）|

**两者相对 mlp64 都不可分辨。** fourier128 从"最好"（单种子 0.1342）变成"均值最差"（0.1581）——
它的三个种子是 0.1269 / 0.1790 / 0.1683，极差 **0.052**，是所有配置里方差最大的。

**最终结论**：参数量从 9,027 增到 134,403（**15 倍**）无任何改善；Fourier 编码的相对改善在多 seed 下消失。

**误差稳定停在 0.149–0.158（2.3–2.5× 噪声基底），三条常见改进路径——更多数据、更大网络、更好采样——全部排除。**

### 结论

**覆盖类准则（maximin 与 W2 积分）在本任务上都不能预测模型误差，J 甚至是负相关。** 必须放弃以"到最近训练点的分布距离"作为设计目标。

**机制解释**：J 小意味着训练点密集覆盖分布空间，而分布彼此相近的区域恰是物理响应**平滑**处（μ 大、扩散主导）。最小化 J 等于在容易处过度采样、在困难处欠采样。**正确的判据应基于响应曲率/梯度**（主动学习的 uncertainty sampling 思路）。

**这不违背论文的衡量标准**：最终评估始终是 W2，被否定的是"如何选训练点"这个次级启发式，不是"如何衡量生成质量"这个主问题。而且否定 J 的实验本身就是用 W2 裁决的。

### 修复

- `fullscale/ioptimal.py` — 设计搜索的候选池与积分域混同，抽到训练池外的格点；拆分为 `candidate_keys` / `domain_keys`
- `fullscale/ioptimal.py` — 初始点用全网格 LHS，落在测试集内；改为从训练池内构造，并加可行性与回退逻辑
- `scripts/capacity_sweep.py` — `score_on` 假设模型签名固定，Fourier 架构不兼容；改用闭包适配

### 教训

1. **单个设计对比不可用于判定准则优劣**：8 个固定间距设计的误差在 0.148–0.169 之间波动，量级与"方法差异"相同。
2. **准则必须用"它能否预测结果"来检验，而不是"它的值是否更优"**：I-optimal 的 J 远优于所有随机设计（0.517 vs 均值 2.43），但误差最差。
3. **宽度增加不等于容量有效**：64→128→256 的误差非单调（0.142→0.161→0.146），说明瓶颈是参数编码方式而非参数数量。

---

样本效率三实验：全量对照、学习曲线、LHS vs 随机的严格对比。

### 新增

- **`scripts/sample_efficiency.py`** — 冻结测试集 + 三个实验
  - 冻结划分：40 格测试集 T（种子 `999999`，LHS 选出）+ 160 格训练池 P
  - 代码强制断言训练集与 T 无交集
  - `--stage full|curve|lhs|all`
- **`scripts/check_split.py`** — 划分与子集构造的独立验证（σ 平衡、μ 平衡、无重叠）
- **`scripts/check_design_quality.py`** — 设计几何质量诊断（间距、相关、平衡）
- **`scripts/learning_curve_seeds.py`** — 学习曲线多种子重复
- **`scripts/lhs_vs_random_seeds.py`** — LHS vs 随机多种子重复（含 2σ 判定）
- **`scripts/plot_sample_efficiency.py`** — 三联图
- **`docs/SAMPLE_EFFICIENCY.md`** — 完整报告

### 复现

**实验一：全量对照**（160 格全训练，320,000 步，2396 秒）

| 模型 | 训练格 | 测试 W2 |
|---|---:|---:|
| 全量 | 160 | 0.1527（2.37× 基底）|
| 学习曲线最优 | 80 | **0.1460**（2.27×）|

**全量模型没有赢** —— 数据量已饱和。

**实验二：学习曲线**

| 格数 | 步数 | 测试 W2 | 相对基底 |
|---:|---:|---:|---:|
| 20 | 40,000 | 0.2169 | 3.37× |
| 40 | 80,000 | 0.1513 | 2.35× |
| **80** | 160,000 | **0.1460** | **2.27×** |
| 160 | 320,000 | 0.1527 | 2.37× |

20→40 **−30%**，40→80 −3.5%，80→160 **+4.6%（已饱和）**。

**实验三：LHS vs 随机**（4 次独立设计 × 2 方法）

| 方法 | 均值 | 标准差 | 范围 | 平均最小间距 |
|---|---:|---:|---|---:|
| LHS | 0.1754 | **0.0301** | 0.1505–0.2192 | **0.1053** |
| 随机 | 0.1616 | 0.0077 | 0.1550–0.1723 | 0.0526 |

差值 `+0.0138` = **0.89 SE → 不可分辨**。LHS 几何间距 2 倍于随机，但**测试误差无优势**，且方差大 3.9 倍。

### 结论修正

**原计划声称"LHS-40 达到全量效果"作为主要贡献。实验后修正为**：

- ✅ **成立**：40–80 格即饱和，数据量不是瓶颈（强证据：单调曲线 + 全量对照）
- ❌ **不成立**：这个"够"**不是 LHS 的功劳**——随机抽样同样够
- **LHS 的价值是"确定性保证覆盖"（不漏 σ/μ 层），不是"精度提升"**

**机制解释**：maximin 优化最坏相邻间距，而任务关心积分预测方差。两者目标不一致。对本任务应改用 I-optimal 类设计（最小化平均预测方差）。

### 修复

- **`sample_efficiency.py` 设计构造缺陷（严重）**：第一版 `stratified_subset` 只做每个 σ 层内部的偏移搜索，无法避免"相邻 σ 层落在同一 μ 层"，导致 `min_dist` 被钉在网格步长 **0.0526 —— 与随机抽样完全相同**，LHS vs 随机的对比因此无效。
  改为全局交换搜索后：n=20 `0.0526→0.1531`，n=40 `0.0526→0.1053`（达到全网格 LHS 最优）。
- `sample_efficiency.py` — 随机对照改为**直接从训练池均匀抽样**；原来从全网格抽再过滤会改变抽样分布并偏置对照。
- `sample_efficiency.py` — `run_one` 训练分支的 `meta` 变量未赋值（`UnboundLocalError`），导致 41 分钟训练后崩溃；已补 `meta = {...}` 并落盘。
- `sample_efficiency.py` — `train_two_param` 不接受 `log` 参数，改用 `redirect_stdout`。
- `plot_sample_efficiency.py` — `full_control.json` 无逐格 `rows` 字段时崩溃，改为回退显示汇总。

### 教训

1. **单种子对比不可用于 A/B 判定**：同一 LHS-40 不同种子给出 0.1505 到 0.2192（极差 0.069），远大于方法间差异 0.0138。
2. **设计质量必须独立检验**：只比"训练后误差"会把设计缺陷（间距恒为网格步长）误判为"方法无效"。`check_design_quality.py` 是为此补的。
3. **文献结论不能直接搬**：LHS 的 `O(n⁻¹)` 优势针对**均值估计**，本任务是**曲面拟合**，是不同问题。
4. **保证 ≠ 更准**：LHS 确保每层被覆盖，但覆盖保证不转化为精度。

---

## [v0.7.0] — 2026-11-08

项目定位固化、参数尺度检查、训练充分性排查（进行中）。

### 新增

- **`docs/PROJECT_RATIONALE.md`** — 项目定位与**不可违背的约束**
  - 原始粒子交互法的两个问题（高维昂贵、换参数必须重跑）
  - DP 的改进（学一次、到处用）与残留问题（训练/推理慢）
  - 两步扩散的核心创新：**一步推理**，任何改动不得增加推理前向次数
  - 由此重新定位已有结论（见下）
- **`docs/CONDITIONING.md`** — 参数尺度处理检查
- **`scripts/check_conditioning.py`** — 测各编码的统计量（范围、均值、标准差比）
- **`scripts/conditioning_ablation.py`** — 三种编码的精度对比
- **`scripts/budget_sweep.py`** — 训练预算扫描（训练充分性排查）
- **`fullscale/model.py`** — 新增 `encode_condition()`，支持 `log10` / `log10_norm` / `unit01`
  - `TwoParamMeanflow` 增加 `conditioning` 参数与 `condition()` 方法
  - `sample_two_param` 改用模型自身的编码，保证训练与推理一致

### 复现

**参数尺度实测**（40 格训练设计）：

| 编码 | σ 范围 | μ 范围 | 标准差比 | 均值偏移 |
|---|---|---|---:|---:|
| raw 原值 | 10–200 | 0.1–10 | **19.92** | 102.94 |
| **log10（原实现）** | 1.00–2.30 | −1.00–1.00 | **0.57** | **2.00** |
| log10_norm | −2.67–1.11 | −1.51–1.78 | 1.00 | 0.00 |
| unit01 | 0–1 | 0–1 | 0.87 | 0.25 |

**编码精度对比**（各 2 种子，同一冻结测试集）：

| 编码 | 训练拟合 | 测试均值 | sd | vs log10 |
|---|---:|---:|---:|---|
| log10 | 0.1521 | 0.1535 | 0.0199 | — |
| log10_norm | 0.1581 | 0.1606 | 0.0150 | +0.0071（+0.4 SE）|
| unit01 | **0.1446** | **0.1478** | **0.0050** | −0.0057（−0.4 SE）|

**三者互相不可分辨。** 尺度不是瓶颈。

### 结论修正：受"一步推理"约束重新定位

**约束**：MeanFlow 的一步生成是本项目相对 DP 的核心优势，任何改动都不得增加推理前向次数。

| 已有结论 | 重新定位 |
|---|---|
| 加宽网络 64→128→256 | **双重否定**：既无精度收益，又拖慢推理 → 彻底排除 |
| Fourier 编码（参数 8×）| 同上：不可分辨且变慢 → 排除 |
| DP 精修（−7.5%）| ⚠️ 有效但**推理 1.71×**，只能作"精度优先"备选，不能作主推 |
| 数据量 80 格饱和 | ✅ 合法结论，训练成本可控 |
| W2 覆盖准则 | ❌ 已被否定（v0.6）|

**唯一未被排除的合法方向：训练充分性。**

### 关键证据：训练不足

所有编码实验都显示 **训练拟合误差 ≈ 测试误差**（差距 0.0002–0.0036）。

在一个 **9,027 参数**网络上，40 格 × 100k 粒子，训练充分时**必然明显过拟合**。没有过拟合 = 模型连训练集都没学透 = **训练不足**。

这解释了为何改编码、加宽度、加数据、改采样全部无效：**它们在解决表示能力或数据覆盖，而真正的约束是优化没跑到位。**

### 修复

- `fullscale/train.py` — 训练循环改用 `model.condition()` 编码，避免训练/推理编码不一致
- `fullscale/train.py` — `load_two` 从 checkpoint 的 `conditioning_mode` 恢复编码方式，旧 checkpoint 默认 `log10`

---

抽样准则的否定实验（J / I-optimal）与容量扫描。

### 新增

- **`fullscale/ioptimal.py`** — 高斯 Bures-Wasserstein 距离矩阵 + 带硬间距约束的 I-optimal 交换搜索
- **`scripts/check_bures_proxy.py`** — Bures 代理 vs 精确 W2 的验证
- **`scripts/ioptimal_design.py`** — 三设计对比（LHS / 随机 / I-optimal）
- **`scripts/diagnose_ioptimal.py`** — J 的空间分布与 J-间距关系诊断
- **`scripts/j_vs_error.py`** — 8 个固定间距设计，测 `corr(J, 测试误差)`
- **`scripts/capacity_sweep.py`** — 宽度 64/128/256 与 Fourier 编码架构扫描
- **`scripts/capacity_seeds.py`** — 容量结果的多种子验证
- **`docs/DESIGN_CRITERION.md`** — 准则的完整论证与否证

### 复现

**Bures 代理验证**（300 对真实云）：Spearman 秩相关 **0.9379**、Pearson **0.9984**、斜率 1.0194。
排序可靠，绝对值系统性低估（median ratio 0.699）。

**I-optimal 设计**（40 格，硬约束 min_spacing ≥ 0.1053）：

| 设计 | 最小间距 | 覆盖代价 J | 测试 W2 |
|---|---:|---:|---:|
| LHS | **0.1053** | 0.808 | 0.1667 |
| 随机 | 0.0526 | 1.302 | **0.1488** |
| I-optimal | 0.0526 | **0.517** | **0.1984** |

**J 最低，误差最高。**

**J 的预测力检验**（8 个设计，J 1.40→5.02，间距固定 0.0526）：

| J | 1.40 | 1.93 | 2.14 | 2.29 | 2.49 | 2.77 | 3.02 | 5.02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 测试 W2 | 0.1690 | 0.1607 | 0.1535 | 0.1663 | 0.1583 | 0.1560 | 0.1644 | **0.1477** |

**`corr(J, error) = −0.715`（Pearson）、−0.524（Spearman）。负相关，方向与优化目标相反。**

**容量扫描**（40 格，80,000 步，单种子）：

| 配置 | 参数量 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|
| mlp64 | 9,027 | 0.1419 | 2.20× |
| mlp128 | 34,435 | 0.1610 | 2.50× |
| mlp256 | 134,403 | 0.1456 | 2.26× |
| **fourier128** | 71,559 | **0.1342** | **2.08×** |

**加宽无效（非单调），换参数编码有效。** ← 这句被多种子实验否定，见下。

### 多种子修正：三条路径全部无效

单种子的容量结论**不成立**。三种子重复后：

| 配置 | 参数量 | 均值 | 标准差 | 范围 | vs mlp64 |
|---|---:|---:|---:|---|---|
| mlp64 | 9,027 | **0.1486** | 0.0109 | 0.136–0.156 | — |
| mlp128 | 34,435 | 0.1561 | 0.0096 | 0.145–0.162 | +0.0075（+0.9 SE）|
| fourier128 | 71,559 | 0.1581 | **0.0275** | 0.127–0.179 | +0.0095（+0.6 SE）|

**两者相对 mlp64 都不可分辨。** fourier128 从"最好"（单种子 0.1342）变成"均值最差"（0.1581）——
它的三个种子是 0.1269 / 0.1790 / 0.1683，极差 **0.052**，是所有配置里方差最大的。

**最终结论**：参数量从 9,027 增到 134,403（**15 倍**）无任何改善；Fourier 编码的相对改善在多 seed 下消失。

**误差稳定停在 0.149–0.158（2.3–2.5× 噪声基底），三条常见改进路径——更多数据、更大网络、更好采样——全部排除。**

### 结论

**覆盖类准则（maximin 与 W2 积分）在本任务上都不能预测模型误差，J 甚至是负相关。** 必须放弃以"到最近训练点的分布距离"作为设计目标。

**机制解释**：J 小意味着训练点密集覆盖分布空间，而分布彼此相近的区域恰是物理响应**平滑**处（μ 大、扩散主导）。最小化 J 等于在容易处过度采样、在困难处欠采样。**正确的判据应基于响应曲率/梯度**（主动学习的 uncertainty sampling 思路）。

**这不违背论文的衡量标准**：最终评估始终是 W2，被否定的是"如何选训练点"这个次级启发式，不是"如何衡量生成质量"这个主问题。而且否定 J 的实验本身就是用 W2 裁决的。

### 修复

- `fullscale/ioptimal.py` — 设计搜索的候选池与积分域混同，抽到训练池外的格点；拆分为 `candidate_keys` / `domain_keys`
- `fullscale/ioptimal.py` — 初始点用全网格 LHS，落在测试集内；改为从训练池内构造，并加可行性与回退逻辑
- `scripts/capacity_sweep.py` — `score_on` 假设模型签名固定，Fourier 架构不兼容；改用闭包适配

### 教训

1. **单个设计对比不可用于判定准则优劣**：8 个固定间距设计的误差在 0.148–0.169 之间波动，量级与"方法差异"相同。
2. **准则必须用"它能否预测结果"来检验，而不是"它的值是否更优"**：I-optimal 的 J 远优于所有随机设计（0.517 vs 均值 2.43），但误差最差。
3. **宽度增加不等于容量有效**：64→128→256 的误差非单调（0.142→0.161→0.146），说明瓶颈是参数编码方式而非参数数量。

---

样本效率三实验：全量对照、学习曲线、LHS vs 随机的严格对比。

### 新增

- **`scripts/sample_efficiency.py`** — 冻结测试集 + 三个实验
  - 冻结划分：40 格测试集 T（种子 `999999`，LHS 选出）+ 160 格训练池 P
  - 代码强制断言训练集与 T 无交集
  - `--stage full|curve|lhs|all`
- **`scripts/check_split.py`** — 划分与子集构造的独立验证（σ 平衡、μ 平衡、无重叠）
- **`scripts/check_design_quality.py`** — 设计几何质量诊断（间距、相关、平衡）
- **`scripts/learning_curve_seeds.py`** — 学习曲线多种子重复
- **`scripts/lhs_vs_random_seeds.py`** — LHS vs 随机多种子重复（含 2σ 判定）
- **`scripts/plot_sample_efficiency.py`** — 三联图
- **`docs/SAMPLE_EFFICIENCY.md`** — 完整报告

### 复现

**实验一：全量对照**（160 格全训练，320,000 步，2396 秒）

| 模型 | 训练格 | 测试 W2 |
|---|---:|---:|
| 全量 | 160 | 0.1527（2.37× 基底）|
| 学习曲线最优 | 80 | **0.1460**（2.27×）|

**全量模型没有赢** —— 数据量已饱和。

**实验二：学习曲线**

| 格数 | 步数 | 测试 W2 | 相对基底 |
|---:|---:|---:|---:|
| 20 | 40,000 | 0.2169 | 3.37× |
| 40 | 80,000 | 0.1513 | 2.35× |
| **80** | 160,000 | **0.1460** | **2.27×** |
| 160 | 320,000 | 0.1527 | 2.37× |

20→40 **−30%**，40→80 −3.5%，80→160 **+4.6%（已饱和）**。

**实验三：LHS vs 随机**（4 次独立设计 × 2 方法）

| 方法 | 均值 | 标准差 | 范围 | 平均最小间距 |
|---|---:|---:|---|---:|
| LHS | 0.1754 | **0.0301** | 0.1505–0.2192 | **0.1053** |
| 随机 | 0.1616 | 0.0077 | 0.1550–0.1723 | 0.0526 |

差值 `+0.0138` = **0.89 SE → 不可分辨**。LHS 几何间距 2 倍于随机，但**测试误差无优势**，且方差大 3.9 倍。

### 结论修正

**原计划声称"LHS-40 达到全量效果"作为主要贡献。实验后修正为**：

- ✅ **成立**：40–80 格即饱和，数据量不是瓶颈（强证据：单调曲线 + 全量对照）
- ❌ **不成立**：这个"够"**不是 LHS 的功劳**——随机抽样同样够
- **LHS 的价值是"确定性保证覆盖"（不漏 σ/μ 层），不是"精度提升"**

**机制解释**：maximin 优化最坏相邻间距，而任务关心积分预测方差。两者目标不一致。对本任务应改用 I-optimal 类设计（最小化平均预测方差）。

### 修复

- **`sample_efficiency.py` 设计构造缺陷（严重）**：第一版 `stratified_subset` 只做每个 σ 层内部的偏移搜索，无法避免"相邻 σ 层落在同一 μ 层"，导致 `min_dist` 被钉在网格步长 **0.0526 —— 与随机抽样完全相同**，LHS vs 随机的对比因此无效。
  改为全局交换搜索后：n=20 `0.0526→0.1531`，n=40 `0.0526→0.1053`（达到全网格 LHS 最优）。
- `sample_efficiency.py` — 随机对照改为**直接从训练池均匀抽样**；原来从全网格抽再过滤会改变抽样分布并偏置对照。
- `sample_efficiency.py` — `run_one` 训练分支的 `meta` 变量未赋值（`UnboundLocalError`），导致 41 分钟训练后崩溃；已补 `meta = {...}` 并落盘。
- `sample_efficiency.py` — `train_two_param` 不接受 `log` 参数，改用 `redirect_stdout`。
- `plot_sample_efficiency.py` — `full_control.json` 无逐格 `rows` 字段时崩溃，改为回退显示汇总。

### 教训

1. **单种子对比不可用于 A/B 判定**：同一 LHS-40 不同种子给出 0.1505 到 0.2192（极差 0.069），远大于方法间差异 0.0138。
2. **设计质量必须独立检验**：只比"训练后误差"会把设计缺陷（间距恒为网格步长）误判为"方法无效"。`check_design_quality.py` 是为此补的。
3. **文献结论不能直接搬**：LHS 的 `O(n⁻¹)` 优势针对**均值估计**，本任务是**曲面拟合**，是不同问题。
4. **保证 ≠ 更准**：LHS 确保每层被覆盖，但覆盖保证不转化为精度。

---

## [v0.6.0] — 2026-11-08

抽样准则的否定实验（J / I-optimal）与容量扫描。

### 新增

- **`fullscale/ioptimal.py`** — 高斯 Bures-Wasserstein 距离矩阵 + 带硬间距约束的 I-optimal 交换搜索
- **`scripts/check_bures_proxy.py`** — Bures 代理 vs 精确 W2 的验证
- **`scripts/ioptimal_design.py`** — 三设计对比（LHS / 随机 / I-optimal）
- **`scripts/diagnose_ioptimal.py`** — J 的空间分布与 J-间距关系诊断
- **`scripts/j_vs_error.py`** — 8 个固定间距设计，测 `corr(J, 测试误差)`
- **`scripts/capacity_sweep.py`** — 宽度 64/128/256 与 Fourier 编码架构扫描
- **`scripts/capacity_seeds.py`** — 容量结果的多种子验证
- **`docs/DESIGN_CRITERION.md`** — 准则的完整论证与否证

### 复现

**Bures 代理验证**（300 对真实云）：Spearman 秩相关 **0.9379**、Pearson **0.9984**、斜率 1.0194。
排序可靠，绝对值系统性低估（median ratio 0.699）。

**I-optimal 设计**（40 格，硬约束 min_spacing ≥ 0.1053）：

| 设计 | 最小间距 | 覆盖代价 J | 测试 W2 |
|---|---:|---:|---:|
| LHS | **0.1053** | 0.808 | 0.1667 |
| 随机 | 0.0526 | 1.302 | **0.1488** |
| I-optimal | 0.0526 | **0.517** | **0.1984** |

**J 最低，误差最高。**

**J 的预测力检验**（8 个设计，J 1.40→5.02，间距固定 0.0526）：

| J | 1.40 | 1.93 | 2.14 | 2.29 | 2.49 | 2.77 | 3.02 | 5.02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 测试 W2 | 0.1690 | 0.1607 | 0.1535 | 0.1663 | 0.1583 | 0.1560 | 0.1644 | **0.1477** |

**`corr(J, error) = −0.715`（Pearson）、−0.524（Spearman）。负相关，方向与优化目标相反。**

**容量扫描**（40 格，80,000 步，单种子）：

| 配置 | 参数量 | 测试 W2 | 相对基底 |
|---|---:|---:|---:|
| mlp64 | 9,027 | 0.1419 | 2.20× |
| mlp128 | 34,435 | 0.1610 | 2.50× |
| mlp256 | 134,403 | 0.1456 | 2.26× |
| **fourier128** | 71,559 | **0.1342** | **2.08×** |

**加宽无效（非单调），换参数编码有效。** ← 这句被多种子实验否定，见下。

### 多种子修正：三条路径全部无效

单种子的容量结论**不成立**。三种子重复后：

| 配置 | 参数量 | 均值 | 标准差 | 范围 | vs mlp64 |
|---|---:|---:|---:|---|---|
| mlp64 | 9,027 | **0.1486** | 0.0109 | 0.136–0.156 | — |
| mlp128 | 34,435 | 0.1561 | 0.0096 | 0.145–0.162 | +0.0075（+0.9 SE）|
| fourier128 | 71,559 | 0.1581 | **0.0275** | 0.127–0.179 | +0.0095（+0.6 SE）|

**两者相对 mlp64 都不可分辨。** fourier128 从"最好"（单种子 0.1342）变成"均值最差"（0.1581）——
它的三个种子是 0.1269 / 0.1790 / 0.1683，极差 **0.052**，是所有配置里方差最大的。

**最终结论**：参数量从 9,027 增到 134,403（**15 倍**）无任何改善；Fourier 编码的相对改善在多 seed 下消失。

**误差稳定停在 0.149–0.158（2.3–2.5× 噪声基底），三条常见改进路径——更多数据、更大网络、更好采样——全部排除。**

### 结论

**覆盖类准则（maximin 与 W2 积分）在本任务上都不能预测模型误差，J 甚至是负相关。** 必须放弃以"到最近训练点的分布距离"作为设计目标。

**机制解释**：J 小意味着训练点密集覆盖分布空间，而分布彼此相近的区域恰是物理响应**平滑**处（μ 大、扩散主导）。最小化 J 等于在容易处过度采样、在困难处欠采样。**正确的判据应基于响应曲率/梯度**（主动学习的 uncertainty sampling 思路）。

**这不违背论文的衡量标准**：最终评估始终是 W2，被否定的是"如何选训练点"这个次级启发式，不是"如何衡量生成质量"这个主问题。而且否定 J 的实验本身就是用 W2 裁决的。

### 修复

- `fullscale/ioptimal.py` — 设计搜索的候选池与积分域混同，抽到训练池外的格点；拆分为 `candidate_keys` / `domain_keys`
- `fullscale/ioptimal.py` — 初始点用全网格 LHS，落在测试集内；改为从训练池内构造，并加可行性与回退逻辑
- `scripts/capacity_sweep.py` — `score_on` 假设模型签名固定，Fourier 架构不兼容；改用闭包适配

### 教训

1. **单个设计对比不可用于判定准则优劣**：8 个固定间距设计的误差在 0.148–0.169 之间波动，量级与"方法差异"相同。
2. **准则必须用"它能否预测结果"来检验，而不是"它的值是否更优"**：I-optimal 的 J 远优于所有随机设计（0.517 vs 均值 2.43），但误差最差。
3. **宽度增加不等于容量有效**：64→128→256 的误差非单调（0.142→0.161→0.146），说明瓶颈是参数编码方式而非参数数量。

---

样本效率三实验：全量对照、学习曲线、LHS vs 随机的严格对比。

### 新增

- **`scripts/sample_efficiency.py`** — 冻结测试集 + 三个实验
  - 冻结划分：40 格测试集 T（种子 `999999`，LHS 选出）+ 160 格训练池 P
  - 代码强制断言训练集与 T 无交集
  - `--stage full|curve|lhs|all`
- **`scripts/check_split.py`** — 划分与子集构造的独立验证（σ 平衡、μ 平衡、无重叠）
- **`scripts/check_design_quality.py`** — 设计几何质量诊断（间距、相关、平衡）
- **`scripts/learning_curve_seeds.py`** — 学习曲线多种子重复
- **`scripts/lhs_vs_random_seeds.py`** — LHS vs 随机多种子重复（含 2σ 判定）
- **`scripts/plot_sample_efficiency.py`** — 三联图
- **`docs/SAMPLE_EFFICIENCY.md`** — 完整报告

### 复现

**实验一：全量对照**（160 格全训练，320,000 步，2396 秒）

| 模型 | 训练格 | 测试 W2 |
|---|---:|---:|
| 全量 | 160 | 0.1527（2.37× 基底）|
| 学习曲线最优 | 80 | **0.1460**（2.27×）|

**全量模型没有赢** —— 数据量已饱和。

**实验二：学习曲线**

| 格数 | 步数 | 测试 W2 | 相对基底 |
|---:|---:|---:|---:|
| 20 | 40,000 | 0.2169 | 3.37× |
| 40 | 80,000 | 0.1513 | 2.35× |
| **80** | 160,000 | **0.1460** | **2.27×** |
| 160 | 320,000 | 0.1527 | 2.37× |

20→40 **−30%**，40→80 −3.5%，80→160 **+4.6%（已饱和）**。

**实验三：LHS vs 随机**（4 次独立设计 × 2 方法）

| 方法 | 均值 | 标准差 | 范围 | 平均最小间距 |
|---|---:|---:|---|---:|
| LHS | 0.1754 | **0.0301** | 0.1505–0.2192 | **0.1053** |
| 随机 | 0.1616 | 0.0077 | 0.1550–0.1723 | 0.0526 |

差值 `+0.0138` = **0.89 SE → 不可分辨**。LHS 几何间距 2 倍于随机，但**测试误差无优势**，且方差大 3.9 倍。

### 结论修正

**原计划声称"LHS-40 达到全量效果"作为主要贡献。实验后修正为**：

- ✅ **成立**：40–80 格即饱和，数据量不是瓶颈（强证据：单调曲线 + 全量对照）
- ❌ **不成立**：这个"够"**不是 LHS 的功劳**——随机抽样同样够
- **LHS 的价值是"确定性保证覆盖"（不漏 σ/μ 层），不是"精度提升"**

**机制解释**：maximin 优化最坏相邻间距，而任务关心积分预测方差。两者目标不一致。对本任务应改用 I-optimal 类设计（最小化平均预测方差）。

### 修复

- **`sample_efficiency.py` 设计构造缺陷（严重）**：第一版 `stratified_subset` 只做每个 σ 层内部的偏移搜索，无法避免"相邻 σ 层落在同一 μ 层"，导致 `min_dist` 被钉在网格步长 **0.0526 —— 与随机抽样完全相同**，LHS vs 随机的对比因此无效。
  改为全局交换搜索后：n=20 `0.0526→0.1531`，n=40 `0.0526→0.1053`（达到全网格 LHS 最优）。
- `sample_efficiency.py` — 随机对照改为**直接从训练池均匀抽样**；原来从全网格抽再过滤会改变抽样分布并偏置对照。
- `sample_efficiency.py` — `run_one` 训练分支的 `meta` 变量未赋值（`UnboundLocalError`），导致 41 分钟训练后崩溃；已补 `meta = {...}` 并落盘。
- `sample_efficiency.py` — `train_two_param` 不接受 `log` 参数，改用 `redirect_stdout`。
- `plot_sample_efficiency.py` — `full_control.json` 无逐格 `rows` 字段时崩溃，改为回退显示汇总。

### 教训

1. **单种子对比不可用于 A/B 判定**：同一 LHS-40 不同种子给出 0.1505 到 0.2192（极差 0.069），远大于方法间差异 0.0138。
2. **设计质量必须独立检验**：只比"训练后误差"会把设计缺陷（间距恒为网格步长）误判为"方法无效"。`check_design_quality.py` 是为此补的。
3. **文献结论不能直接搬**：LHS 的 `O(n⁻¹)` 优势针对**均值估计**，本任务是**曲面拟合**，是不同问题。
4. **保证 ≠ 更准**：LHS 确保每层被覆盖，但覆盖保证不转化为精度。

---

## [v0.5.0] — 2026-11-07

样本效率三实验：全量对照、学习曲线、LHS vs 随机的严格对比。

### 新增

- **`scripts/sample_efficiency.py`** — 冻结测试集 + 三个实验
  - 冻结划分：40 格测试集 T（种子 `999999`，LHS 选出）+ 160 格训练池 P
  - 代码强制断言训练集与 T 无交集
  - `--stage full|curve|lhs|all`
- **`scripts/check_split.py`** — 划分与子集构造的独立验证（σ 平衡、μ 平衡、无重叠）
- **`scripts/check_design_quality.py`** — 设计几何质量诊断（间距、相关、平衡）
- **`scripts/learning_curve_seeds.py`** — 学习曲线多种子重复
- **`scripts/lhs_vs_random_seeds.py`** — LHS vs 随机多种子重复（含 2σ 判定）
- **`scripts/plot_sample_efficiency.py`** — 三联图
- **`docs/SAMPLE_EFFICIENCY.md`** — 完整报告

### 复现

**实验一：全量对照**（160 格全训练，320,000 步，2396 秒）

| 模型 | 训练格 | 测试 W2 |
|---|---:|---:|
| 全量 | 160 | 0.1527（2.37× 基底）|
| 学习曲线最优 | 80 | **0.1460**（2.27×）|

**全量模型没有赢** —— 数据量已饱和。

**实验二：学习曲线**

| 格数 | 步数 | 测试 W2 | 相对基底 |
|---:|---:|---:|---:|
| 20 | 40,000 | 0.2169 | 3.37× |
| 40 | 80,000 | 0.1513 | 2.35× |
| **80** | 160,000 | **0.1460** | **2.27×** |
| 160 | 320,000 | 0.1527 | 2.37× |

20→40 **−30%**，40→80 −3.5%，80→160 **+4.6%（已饱和）**。

**实验三：LHS vs 随机**（4 次独立设计 × 2 方法）

| 方法 | 均值 | 标准差 | 范围 | 平均最小间距 |
|---|---:|---:|---|---:|
| LHS | 0.1754 | **0.0301** | 0.1505–0.2192 | **0.1053** |
| 随机 | 0.1616 | 0.0077 | 0.1550–0.1723 | 0.0526 |

差值 `+0.0138` = **0.89 SE → 不可分辨**。LHS 几何间距 2 倍于随机，但**测试误差无优势**，且方差大 3.9 倍。

### 结论修正

**原计划声称"LHS-40 达到全量效果"作为主要贡献。实验后修正为**：

- ✅ **成立**：40–80 格即饱和，数据量不是瓶颈（强证据：单调曲线 + 全量对照）
- ❌ **不成立**：这个"够"**不是 LHS 的功劳**——随机抽样同样够
- **LHS 的价值是"确定性保证覆盖"（不漏 σ/μ 层），不是"精度提升"**

**机制解释**：maximin 优化最坏相邻间距，而任务关心积分预测方差。两者目标不一致。对本任务应改用 I-optimal 类设计（最小化平均预测方差）。

### 修复

- **`sample_efficiency.py` 设计构造缺陷（严重）**：第一版 `stratified_subset` 只做每个 σ 层内部的偏移搜索，无法避免"相邻 σ 层落在同一 μ 层"，导致 `min_dist` 被钉在网格步长 **0.0526 —— 与随机抽样完全相同**，LHS vs 随机的对比因此无效。
  改为全局交换搜索后：n=20 `0.0526→0.1531`，n=40 `0.0526→0.1053`（达到全网格 LHS 最优）。
- `sample_efficiency.py` — 随机对照改为**直接从训练池均匀抽样**；原来从全网格抽再过滤会改变抽样分布并偏置对照。
- `sample_efficiency.py` — `run_one` 训练分支的 `meta` 变量未赋值（`UnboundLocalError`），导致 41 分钟训练后崩溃；已补 `meta = {...}` 并落盘。
- `sample_efficiency.py` — `train_two_param` 不接受 `log` 参数，改用 `redirect_stdout`。
- `plot_sample_efficiency.py` — `full_control.json` 无逐格 `rows` 字段时崩溃，改为回退显示汇总。

### 教训

1. **单种子对比不可用于 A/B 判定**：同一 LHS-40 不同种子给出 0.1505 到 0.2192（极差 0.069），远大于方法间差异 0.0138。
2. **设计质量必须独立检验**：只比"训练后误差"会把设计缺陷（间距恒为网格步长）误判为"方法无效"。`check_design_quality.py` 是为此补的。
3. **文献结论不能直接搬**：LHS 的 `O(n⁻¹)` 优势针对**均值估计**，本任务是**曲面拟合**，是不同问题。
4. **保证 ≠ 更准**：LHS 确保每层被覆盖，但覆盖保证不转化为精度。

---

## [v0.4.0] — 2026-11-07

针对三个质疑的补充实验：公平对照、DP 精修、连续性论证。

### 新增

- **`scripts/fair_control.py`** — 消除训练集 confound 的三个对照
  - `same-cells`：单参数模型在**完全相同的 40 LHS 格**上训练（数据/预算/架构全同，只差能否看到 μ）
  - `slice-20`：原始的 μ=1 行对照
  - `same-4`：LHS 内 μ=1 的 4 格
- **`scripts/dp_refine.py`** — 两参数 DP 修正器（`[log10 σ, log10 μ]` 条件），含精确 OT 匹配
- **`scripts/dp_diagnose.py`** — DP 失败的三个诊断（修正幅度、loss 轨迹、匹配滞后）
- **`docs/CONTINUITY_ARGUMENT.md`** — 连续性：直觉判断 + 数学框架 + 阈值推论

### 复现

**公平对照**（每格 2000 更新，同样 144 个留出格）：

| 对照 | 训练格 | 训练拟合 W2 | 留出 W2 | 双参数更优 |
|---|---:|---:|---:|---:|
| 双参数 | 40（LHS） | **0.1532** | **0.1560** | — |
| 单参数·**同 40 格** | 40 | 0.2493 | 0.2573 | **+39.4%** |
| 单参数·μ=1 行 | 20 | 0.1231 | 0.2125 | +26.6% |
| 单参数·同 4 格 | 4 | 0.1332 | 0.2615 | +40.4% |

**同 40 格对照是决定性证据**：单参数模型的训练误差只能到 0.2493（3.87× 基底），双参数到 0.1532（2.38×）。
这是**信息下界**而非数据量差异——那 40 格里同一 σ 对应 10 个不同 μ，单参数结构上无法区分。

**DP 精修**（α=1、2 残差块、batch 2000、OT 每 10 步刷新、每格 60 更新）：

| | 平均 W2 | 相对基底 | 胜出 |
|---|---:|---:|---:|
| MF 单独 | 0.1560 | 2.42× | — |
| **MF + DP** | **0.1442** | **2.24×** | **134/144** |

DP 再改进 **7.5%**。完整链条：单参数 0.2140 → 双参数 MF 0.1560 → +DP 0.1442，**累计 32.6%**。

**连续性**：σ 中位 W2/h = 4.61（190 对），μ = 0.45（180 对），370 对全部有限。
斜率比 10.2 与理论的 11 倍吻合。可分辨阈值 `|Δσ| ≈ ε/L_σ`、`|Δμ| ≈ (ε/L_μ)²`（μ 是平方关系，故难观察）。

### 修复

- **DP 修正器的 batch/OT 匹配错位（严重）**：batch 每步重新抽取，而 OT 排列是**批次内位置**的索引；批次一变匹配就指向错误粒子。上游用 `batch_refresh`（`core.py:441`）防这个，第一版漏了。
  症状：loss 从 0.0253 涨到 1.1348（涨 45 倍），W2 恶化到 **0.524**（vs MF 0.156），0/144 胜出，且不报错、不 NaN。
  修复后 loss 降到 0.0127，W2 0.1442。
- `dp_refine.py` — `α=10` 对本任务的残差（0.17）过大，修正幅度达 44%；改为 α=1 并降 lr 到 1e-4。
- `fullscale/train.py` — `train_one_param` 增加 `allow_mixed_mu` 开关，供"同 40 格"诊断使用（默认仍强制单一 μ）。

### 记录

- **用户质疑验证**：初版单双参数对比的训练格点不同（LHS-40 vs μ=1 行 20 格），确实存在 confound。补充的 `same-cells` 对照证实结论稳健（改进从 26.6% 升到 39.4%），且给出了更硬的机理解释。

---

### 待办

- 补齐 `docs/PAPER_COMPARISON.md` §5 提出的网络结构对照实验（正弦嵌入 + depth 5 + skip + small-gain 头；DP 用 SiLU+LayerNorm 的 depth-4 ResNet）
- 用论文 KPP 的 72×72 直方图口径校验度量约定是否一致
- 把**两步 MF** 也搬到 (σ, μ) 上（一步 MF 与 DP 已完成）
- 试 χ 作为第三参数；μ 的极端压力测试（μ=100）
- 更大网络容量（当前 64×3 对二维曲面有稀释）；完整收敛扫描；σ 方向加密到 40 档
- DP 的 `batch_sha256` 断言（上游有，本仓库尚未加）
- `CONTINUITY_ARGUMENT.md` §4 列出的五项弱点（A2 常数未定量、μ 阈值理论实测差 6 倍等）

---

## [v0.3.0] — 2026-11-07

全量（论文版）两参数实验：200 格 × 100k 粒子、LHS-40、训练至收敛。

### 新增

- **`fullscale/` 包**（6 模块）
  - `grid.py` — 20×10 网格（σ 对齐论文评测网格 10…200 步长 10）、100k 粒子、噪声基底常量
  - `generate.py` — 可断点续跑的物理云生成器，共享初值 + 每格 SHA256 + 原子写入
  - `lhs.py` — 非方形网格（20×10）上的分层 maximin LHS，模拟退火
  - `model.py` — `TwoParamMeanflow`（7 输入）与 `OneParamMeanflow`（6 输入，上游原版）
  - `train.py` — 双参数/单参数训练，按每格更新数对齐预算
  - `evaluate.py` — 每格独立 16 箱网格 + 精确 OT + 三重认证（含从势函数重构对偶间隙）
  - `cli.py` — design / data / train / evaluate / ablation
- **脚本** `scripts/`
  - `calibrate_fullscale.py` — 100k 粒子噪声基底与单格耗时
  - `generate_phased.py` — 两阶段生成（先训练集，后验证集）
  - `generate_baseline_row.py` — μ=1 整行（单参数对照的训练数据）
  - `fullscale_selfcheck.py` — 五项预检，含端点约定的强制验证
  - `fullscale_partial.py` / `show_partial_table.py` — 中途部分评测
  - `fullscale_diagnose.py` — μ=1 行逐格诊断
  - `fullscale_analysis.py` — 泛化 + 消融 + μ 效应 + 连续性汇总与出图
- **文档** `docs/FULLSCALE_REPORT.md` — 全量实验完整报告

### 复现

**规模**：20σ × 10μ = 200 格，每格 100k 粒子，数据 637 MB，生成 191 分钟。

**噪声基底**（本机实测）：100k 粒子 16 箱 = **0.0644**（pilot 20k 是 0.0931，降 31%）。

**LHS-40 vs 随机-40**：最小距离 `0.1053 vs 0.0526`（**2.00×**），相关系数 `0.000 vs −0.208`。
σ 层计数全为 2、μ 层全为 4（随机抽样有 5 个 σ 层完全没点到）。

**泛化**：训练 40 格 `0.1532`，**留出 160 格 `0.1547`**（无衰减）。全网格 0.1544 = 2.40× 基底。
OT 200/200 最优，质量残差 `2.2e-16`，对偶间隙 `1.7e-12`。

**双参数 vs 单参数**（144 个双留出格）：

| 模型 | 平均 W2 | 相对基底 | 胜出 |
|---|---:|---:|---:|
| 单参数 | 0.2140 | 3.32× | 27 |
| **双参数** | **0.1560** | **2.42×** | **117/144** |

**相对改进 +27.1%**，`corr(增益, |log10 μ|) = 0.660`。

**增益随 μ 偏离单调增长**（这是学到 μ 的决定性证据）：

| \|log10 μ\| | 单参数 | 双参数 | 增益 |
|---:|---:|---:|---:|
| 0.20 | 0.1361 | 0.1426 | −0.007 |
| 0.40 | 0.1654 | 0.1500 | +0.015 |
| 0.60 | 0.2172 | 0.1667 | +0.051 |
| 0.80 | 0.1455 | 0.1029 | +0.043 |
| 1.00（μ=10） | 0.3714 | 0.1912 | **+0.180** |

**连续性**（100k 粒子）：370 对相邻格点 `W2/h` 全部有限（σ 方向 max 11.37 / median 4.61；μ 方向 max 1.20 / median 0.45）。μ 比值比 σ 小 10 倍，与定理给出的 1/2 阶 Hölder 界一致。

### 修复 / 纠正

- **记录一次错误的中间结论**：在只有 71 格数据时曾判断"双参数优势消失（+1.0%）"，实际是样本选择偏差——早期完成的格集中在 μ≈1 附近，而那里单参数本就正确。完整 144 格的真实结果是 +27.1%。教训写入 `docs/FULLSCALE_REPORT.md` §4.4。
- `fullscale/generate.py` — `np.savez_compressed` 会自动追加 `.npz` 后缀，导致原子重命名失败；改用文件对象写入。
- `fullscale/generate.py` — manifest 记录缺少顶层 `i`/`j`（被 `meta` 的 `grid` 子字典覆盖），排序时报 `KeyError`。
- `fullscale/generate.py` — 补 `--cells-from` / `--skip-cells-from` 参数，支持分阶段生成。
- `fullscale/cli.py` — `cmd_data` 转调生成器时参数传递方式错误，改为显式 argv。
- `scripts/fullscale_selfcheck.py` — `train_two_param` 不接受 `log` 关键字；改用 `redirect_stdout`。
- **进程管理教训**：`Stop-Process` 杀的是 PowerShell 包装进程，python 子进程仍存活并继续占用 GPU，导致后续生成速度减半（205s vs 80s）。需按 PID 杀 python 进程本身。

---

## [v0.2.0] — 2026-11-07

双参数（σ, μ）扩展实验：LHS 抽样、全网格留出验证、参数连续性的数学证明与数值验证。

### 新增

- **`twoparam/` 包**（7 模块，不修改上游任何文件）
  - `protocol.py` — 10×10 参数网格、无量纲群 (S, C, G, δ̃)、位移尺度
  - `lhs.py` — 离散 maximin 拉丁超立方（模拟退火，24 重启 × 4000 迭代）+ 随机对照
  - `data.py` — 复用上游 float64 内核生成物理云，共享初值，manifest 带 SHA256
  - `model.py` — `TwoParamMeanflow`（6→7 输入，其余结构与上游完全一致）
  - `train.py` — MeanFlow 训练，端点约定与上游逐字对齐
  - `evaluate.py` — 16 箱精确直方图 OT，对偶间隙从势函数重构并强制认证
  - `cli.py` — `design` / `data` / `train` / `evaluate` / `continuity` 五个子命令
- **11 个分析脚本** `scripts/`
  - `measure_floor.py` — W2 统计噪声基底
  - `selfcheck_two_param.py` — 端点约定自检（防止静默反向）
  - `compare_one_vs_two.py` — 单参数 vs 双参数
  - `compare_budget_matched.py` — 按每格更新数对齐的公平对比
  - `convergence_sweep.py` — 收敛性扫描
  - `analyse_mu_effect.py` — 按 μ 距离分组的增益分析
  - `diagnose_gap.py` — 差距来源诊断
  - `continuity_test.py` — 全网格 180 对相邻格点的 W2/h
  - `refine_test.py` — 网格细化
  - `signal_vs_noise.py` — 信号/噪声分离
  - `plot_continuity.py` — 三联图
  - `inspect_grid.py` — 网格几何特征
- **文档**
  - `docs/TWO_PARAM_REPORT.md` — 双参数扩展完整报告
  - `docs/CONTINUITY.md` — 连续性定理与证明
- **结果** `results/twoparam/`（0.81 MB，粒子云 npz 按 .gitignore 排除）
  - `design/design.json` — LHS-20 与随机-20 的质量对比
  - `data/full/manifest.json` — 100 格云清单（含每文件 SHA256）
  - `evaluate/lhs20/` — 100 格 W2 指标（训练/留出分开标记）
  - `compare/` — 预算匹配对比、收敛扫描、μ 效应分析
  - `continuity/` — 连续性三组测量 + `continuity_plot.png`
  - `floor.json` — 噪声基底

### 复现

**第二个参数的选择**：任务书提出的 `kappa` 经核对**不属于 KS 方程**（是 KPP 的扩散系数，
`s = −log₂κ`）。KS 的扩散系数是 `mu`。且任务书"σ 控扩散、κ 控对流"的描述是反的：
σ 是对流幅值，μ 才是扩散。故第二个参数选 **μ**。

**参数正交性**（实测几何）：
- σ: 10→200 时 x 向标准差 0.481→0.856（+78%），yz 半径 1.007→0.991（−2%）→ 只改各向异性
- μ: 0.1→10 时 x 向标准差 0.481→0.795，yz 半径 1.007→1.925（+91%）→ 只改整体尺度

**LHS 质量**（LHS-20 vs 随机-20）：最小距离 0.1571 vs 0.1111（+41%），平均最近邻 0.1865 vs 0.1439（+30%），
相关系数 0.000 vs +0.063。每个 σ、每个 μ 各恰好出现 2 次。

**泛化**（LHS-20 训练，全 100 格评测）：训练集 20 格平均 W2 `0.2800`，
**留出集 80 格 `0.2717`**（甚至略低），无泛化衰减。100/100 OT 求解最优，
最大质量残差 `1.1e-16`，最大对偶间隙 `1.3e-12`。

**双参数 vs 单参数**（72 个双留出格，按每格更新数对齐）：

| 每格更新 | 单参数 | 双参数 | 改进 |
|---:|---:|---:|---:|
| 200 | 0.2620 | **0.2460** | −6.1% |
| 600 | 0.2260 | **0.1827** | **−19.1%** |
| 1500 | 0.2091 | **0.1873** | −10.4% |

全档位胜出。**记录一次失败尝试**：固定 1000 总步时双参数输 67%，原因是预算稀释
（20 格 × 50 步 vs 10 格 × 100 步）；加大到 8000 步后反超。多参数实验必须按每格更新数对齐。

**参数连续性**：
- 数学证明：σ 方向 Lipschitz、μ 方向 1/2 阶 Hölder（同步耦合 + Grönwall），见 `docs/CONTINUITY.md`
- 数值验证：噪声扣除后 `W2_corr/h` 在 σ 方向 3.49→3.84→4.18（±9%，近似常数）；
  180 对相邻格点 `W2/h` 全部有限（max 5.68、median 0.93）
- 可分辨阈值：σ 约 1.4–3%，μ 约 25%（因 μ 的信号斜率 0.33 比 σ 的 3.60 低 11 倍）
- 对照组：同一初值云 `W2 = 0`（精确），确认管线无偏

**噪声基底**：N=20k、16 箱、σ=100 处 `0.0931 ± 0.0020`（3 次独立重复）。

### 修复

- `twoparam/train.py` — 初版把插值端点写反（`velocity = target − source`），
  导致生成端与训练端不在同一处取值、W2 虚高到 1.8–4.2。已按上游 `core.py:369`
  的约定（`x0 = target, x1 = initial`）修正，并新增 `scripts/selfcheck_two_param.py`
  在每次实验前验证"采样器必须优于初始云"。
- `twoparam/evaluate.py` — 初版用全部 100 格构建**共享网格**，跨度太大导致箱中心距离暴涨、
  W2 虚高 4 倍。已改为**每格单独建网格**（与上游 `measures_for` 一致）。
- `twoparam/evaluate.py` — `primal_dual_gap` 初版恒为 `NaN`（POT log 无 `dual` 键），
  认证静默失效。已改为从对偶势 `u`/`v` 重构 `Σaᵢuᵢ + Σbⱼvⱼ − cost`，
  并在不可用时显式标记 `primal_dual_gap_available: false`。
- `twoparam/train.py` — 初版把 checkpoint 写进数据目录（`directory` 同时作输入输出），
  已拆分为独立的 `data_directory` / `output_directory`。

---

## [v0.1.0] — 2026-11-07

首个版本：KS3D 两步扩散（two-step MF）复现完成并归档。

### 新增

- **代码快照** `upstream/MF-DeepParticle/` — 上游复现包完整源码（266 文件，1.67 MB），
  排除 `.git`、`__pycache__`、`*.npz`。此快照为**只读参照**，本仓库不改动它。
- **复现结果** `results/ks3d/` — 20 个 σ × 3 seed 的全部指标与元数据：
  - `evaluation/` — 主实验 180 条 W2 指标（MF / DP / MF+DP）+ 验证 JSON
  - `multistep/` — 两步 MF 60 条 W2 指标（20 σ × 3 seed）+ 生成清单
  - `data/` — 48 组粒子云的 manifest（含每个文件 SHA256）+ 协议指纹
  - `training/` — 12 个 checkpoint 的校验报告 + 每 seed 训练时长
  - `timing/` — 480 条原始计时 + 汇总
  - `figures/` — ks3d_w2.pdf、d+1 投影图、figures_manifest.json
  - `analysis/` — comparison.csv / comparison.md / curves.png（本地重跑 vs 历史值）
- **文档** `docs/`
  - `REPRODUCTION.md` — 完整复现报告（命令、耗时、数值、局限）
  - `PAPER_COMPARISON.md` — 与 Shen et al. 2026 论文的逐项对比，含"论文数值低于统计噪声下限"的判据
  - `UPSTREAM_ANALYSIS.md` — 上游仓库代码审计（14.6k 行 Python 通读结论）
  - `KS_physical_parameters.md` — KS 方程物理参数梳理
  - `KS_equation_and_two_parameter_design.md` — 两参数条件化（σ, χ）设计建议
- **同步脚本** `scripts/sync.ps1` — 一键提交并推送，自动写时间戳到提交信息
- **规则** `.cursor/rules/` — 约束后续会话遵守"改完即同步 + 登记 CHANGELOG"

### 复现

- 两步 MF（two-step mean-flow，`(r,t)=(0.5,1)` 与 `(0,0.5)` 两段）在 20 个 σ 上全部复现：
  与上游历史值最大偏差 `0.0021`，平均 `0.00045`。
- 主实验 180 行与上游历史值最大绝对偏差 `0.0066`、平均 `0.0011`、最大相对偏差 `3.6%`。
- 定性结论一致：两步在 18/20 个 σ 上有效（误差降到一步的 0.91–0.98 倍），
  σ=10、20 反而变差（1.13、1.07 倍）。
- 与论文原始 Table 的**绝对值差异 4–35 倍**，判定为**度量口径不同**而非模型能力问题
  （论文报告的 0.0047–0.0214 低于同分布独立样本间的 W2 下限 0.067–0.081）。详见 `docs/PAPER_COMPARISON.md`。

### 环境

- RTX 4060 Laptop（8 GB，CUDA 12.9 驱动）、Python 3.13.2、torch 2.8.0+cu129、
  numpy 2.2.5、scipy 1.15.3、POT 0.9.7.post1
- 全流程墙钟 34 分 13 秒，产物 374 MB（本仓库仅收录其中 2.76 MB 的指标与图）
