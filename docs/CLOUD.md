# 云端训练

训练只在租用的 RTX 4090 上跑。笔记本不再开训练。

代码以 GitHub 分支 `research/paper-floor-and-design` 为准。机器上的副本在 `/root/ks-work/KS-two-step-diffusion`，解释器用 `/opt/conda/bin/python`（PyTorch 2.11，CUDA 12.8）。

连接：

```text
ssh -p 42087 root@xj-member.bitahub.com
```

密码不写进仓库。粒子云在机器上的 `results/fullscale/data/full/`，不进 Git。

## 双参数研究第一批

见[研究计划与通过条件](RESEARCH_PLAN.md)。在本地交互终端执行 `python scripts/launch_research.py --launch`，由 OpenSSH 提示认证；去掉 `--launch` 只检查当前提交的打包结果。脚本向独立部署目录发送 Git HEAD 的必要模块和冻结外推权重，不发送本地训练数据。

收到 PID 后查看输出指明的 `wave.log`；预检通过并出现 `probe` 才表示已开始训练。旧归一化对照不齐、GPU 有其他进程、数据缺失或基准超时都会中止。查看原因后按相同入口续跑，已经完成并通过协议检查的模型不重训。
