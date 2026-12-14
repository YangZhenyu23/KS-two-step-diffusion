# 云端训练

训练只在租用的 RTX 4090 上跑。笔记本不再开训练。

代码以 GitHub 分支 `research/paper-floor-and-design` 为准。机器上的副本在 `/root/ks-work/KS-two-step-diffusion`，解释器用 `/opt/conda/bin/python`（PyTorch 2.11，CUDA 12.8）。

连接：

```text
ssh -p 42087 root@xj-member.bitahub.com
```

密码不写进仓库。粒子云在机器上的 `results/fullscale/data/full/`，不进 Git。

## 双参数研究第一批

首选 `python scripts/launch_research.py --live`。本机只比对 GitHub 分支的提交号并打开 SSH 监视终端。Ubuntu 复用 `/root/ks-work/KS-two-step-diffusion`，只有目录不存在才克隆；只允许快进到核准的同一提交。已有非 Git 目录、无法快进或 LHS 训练格与提交不一致时保留现场并停止。若运行依赖本身有未提交修改，`KS_ISOLATED` 仅提取已提交的必要运行文件到临时目录，原项目、数据、权重和日志均保留在原处。

同一时刻只允许一个云端队列。`KS_SYNCED` 说明版本一致，`KS_PENDING` 说明正在预检，`KS_RUNNING` 显示已记录的回放步数、损失、毫秒数和本次模型预计剩余时间。`KS_SCORE` 期间 CPU 求精确 OT，显卡可以暂时空闲。关闭监视终端不会停止后台任务；在已登录的 Ubuntu 终端执行 `cd /root/ks-work/KS-two-step-diffusion && /opt/conda/bin/python -u scripts/cloud_live.py --watch` 可从本轮日志重新浏览进度。日志位于 `results/fullscale/sensitivity_experiment/live-wave.log`。修改代码先在本地经 `sync.ps1` 提交推送，再同步到云端；有任务在跑时只监视，不切换其代码。

### 备用：手动传包

见[研究计划与通过条件](RESEARCH_PLAN.md)。在本地交互终端执行 `python scripts/launch_research.py --launch`，由 OpenSSH 提示认证；去掉 `--launch` 只检查当前提交的打包结果。脚本向独立部署目录发送 Git HEAD 的必要模块和冻结外推权重，不发送本地训练数据。

上传由 SCP 完成，再用 SSH 启动，使用密码时通常要在终端输入两次，输入不回显。不要通过管道传密码。`KS_UPLOAD_FAILED` 表示没有尝试启动，`KS_PENDING` 仅表示已生成日志路径。只有 `KS_RUNNING` 同时显示进程号、至少第 1000 步和实测毫秒数，才确认已开跑；`KS_COMPLETE` 表示队列已结束。

`KS_UNCONFIRMED` 或 `KS_NOT_VERIFIED` 时先查看输出指明的 `wave.log`，不要直接重复启动。旧归一化对照不齐、GPU 有其他进程、数据缺失或基准超时都会中止。查看原因后按相同入口续跑，已经完成并通过协议检查的模型不重训。
