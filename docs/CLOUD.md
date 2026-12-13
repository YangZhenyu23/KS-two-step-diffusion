# 云端训练

训练只在租用的 RTX 4090 上跑。笔记本不再开训练。

代码以 GitHub 分支 `research/paper-floor-and-design` 为准。机器上的副本在 `/root/ks-work/KS-two-step-diffusion`，解释器用 `/opt/conda/bin/python`（PyTorch 2.11，CUDA 12.8）。

连接：

```text
ssh -p 42087 root@xj-member.bitahub.com
```

密码不写进仓库。粒子云在机器上的 `results/fullscale/data/full/`，不进 Git。
