# 运行与接续清单（`.research/RESUME.md`）

> 补建于 2026-12-18 02:35 +08:00（补齐 `HANDOFF.md` 与 `project_manifest.yml` 引用的缺失入口）。  
> 完整实验设计说明见 [docs/FORCE_PROJECTION_PLAN.md](../docs/FORCE_PROJECTION_PLAN.md)。

## 1. 只读状态查询（每次接手必先执行）

```powershell
.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.status --detail
```

- `RUN`：进程在跑，**禁止重复启动**。
- `DONE`：完成标记已写入且文件数匹配，但仍需运行对应 `*_report.py` 审计。
- `CHECK`：完成标记缺失且无进程，先查看对应 `results/fullscale/force_projection/<stem>.err.log` 与 `.log` 尾部再按表 2 重启（所有脚本均支持按已核验文件断点续跑）。
- `DUPLICATE`：重复进程，立即停掉较新的那个。

## 2. 七个锁定后台作业清单

所有作业均使用 `guarded(...)`（Windows 文件锁 + 阻止系统休眠 `SetThreadExecutionState`），日志根目录 `results/fullscale/force_projection/`：

| 作业名 | 日志前缀 | 完成标记 | 目标数 | 依赖 | 重启命令（仅 `CHECK` 时） |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `panel refs` | `panelrefs1` | `panel_v1/refs_done.json` | 216 | 无 | `.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.panel refs` |
| `score` | `panelscore1` | `panel_v1/scores_done.json` | 216 | 逐个等待 `panel refs` | `.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.score` |
| `mesh_panel` | `meshtest1` | `panel_v1/mesh_done.json` | 208 | 逐个等待 `panel refs` | `.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.mesh_panel` |
| `bridge` | `bridge1` | `bridge_v1/clouds_done.json` | 192 | 无（**已 DONE**） | `.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.bridge` |
| `bridge_score 3` | `bridgeot1` | `bridge_v1/scores_done.json` | 432 | `bridge` | `.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.bridge_score 3` |
| `full_transport` | `matching1` | `matching_v1/done.json` | 288 | `bridge` + `panel refs`/`score`/`mesh_panel` | `.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.full_transport` |
| `refinement` | `refine1` | `refinement_v1/done.json` | 52 | 无 | `.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.refinement` |

> **磁盘参考**：2026-12-18 02:34 时 C 盘剩余 `125.54 GB`，`force_projection/` 已占 `4.22 GB`，全量落盘预计 `12–16 GB`，空间充裕。  
> **硬件耗时参考（RTX 4060 Laptop GPU）**：`panel refs` 独占速度约 50.5 s / 单符号 65k-32步，争用下约 91 s；全量预计完成顺序：`refinement`（~04:45）→ `bridge_score 3`（~05:45）→ `panel refs` + `score` + `mesh_panel` + `full_transport`（~08:00–09:00）。

## 3. 四套独立完整性审计（`DONE` 后按序执行）

支持在末尾加整数 `limit`（如 `2`）做只读部分结构核验；不加参数执行全量审计并写入 `results/fullscale/force_projection/tables/`：

```powershell
# 1) refinement 完成后（纯 CPU）
.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.refinement_report

# 2) bridge_score 3 完成后（纯 CPU）
.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.bridge_report

# 3) panel refs + score + mesh_panel 全部完成后（纯 CPU）
.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.panel_report

# 4) full_transport 完成后（纯 CPU，反向 KD 树约化代价复核）
.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.matching_report
```

## 4. GPU 完全空闲后执行（独占计时与 Q4 探索）

确认 `status` 中 7 项全部 `DONE` 且 `nvidia-smi` 无其他计算进程后执行：

```powershell
# 1) 锁定代码哈希核验
.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.check_locks

# 2) 独占 GPU 延迟与显存基准（内置进程冲突保护，写入 timing_v1/）
.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.timing

# 3) Q4 等力调用/等随机数/高斯卷积核对照（写入 time_budget_v1/）
.\.venv-gpu\Scripts\python.exe -B -m scripts.ks_projection.time_budget_study
```

## 5. 锁定代码清单（严禁修改）

以下文件受各 `plan.json` / `design.json` / `*_checks.json` 的 SHA256 锁定，**只读勿改**：  
`physics.py`, `field.py`, `fast.py`, `panel.py`, `controls.py`, `metrics.py`, `score.py`, `mesh.py`, `mesh_panel.py`, `bridge.py`, `bridge_score.py`, `adaptive.py`, `anchors.py`, `assignment.py`, `full_transport.py`, `refinement.py`, `shear_step.py`, `time_pilot.py`, `gaussian_force.py`, `bounds.py`, `risk.py`, `virial.py`, `pilot.py`。
