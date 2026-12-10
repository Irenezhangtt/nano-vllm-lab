# 第零课：确定在哪里运行

## 只用当前 Mac 能做到什么

Mac 可以写完整项目代码，也可以运行 Python 调度、块管理、哈希/引用计数测试、CPU 注意力参考、FP8 量化误差实验、HTTP 服务等。它不能在本机执行和验收这个项目的 NVIDIA CUDA 路径。

| 工作 | 当前 Mac | 有兼容 NVIDIA 显卡的 ROG + WSL2/Linux |
| --- | --- | --- |
| 学习代码、编辑、Git、CPU 单元测试 | 可以 | 可以 |
| 连续批处理/Prefix Cache 的状态与生命周期验证 | 可以 | 可以 |
| 小模型 CPU 正确性对照 | 可以，耗时取决于模型规模 | 可以 |
| Apple GPU 模型推理 | 需要另写 MPS/Metal 适配 | 不适用 |
| 原版 nano-vLLM GPU 推理 | 当前代码不是 Mac 后端 | 需要确认 GPU、驱动与依赖 |
| CUDA Graph、NVIDIA Triton 内核 | 不可本地验收 | 满足条件后可以 |
| FP8 NVIDIA 内核的吞吐/显存实验 | 不可本地验收 | 需要进一步确认型号与内核支持 |
| 图片中的 RTX 4060 性能复现 | 不可 | 显卡和实验条件一致后才能比较 |

Apple 的统一内存大小不能直接当作 NVIDIA 显存来比较。MPS 是 Apple GPU 后端，不会把 CUDA 程序转换成 Metal 程序。Mac 上的 Docker 也不会提供一块不存在的 NVIDIA GPU。

## 现在只检查 ROG，不先改系统

已收到 RTX 4060、Driver 555.97、CUDA 显示 12.5；显存和 WSL 状态尚待检查。下一步见 [第二课](02-rog-wsl-check.md)。

在 ROG 的 Windows PowerShell 运行：

```powershell
nvidia-smi
```

记录显卡完整名称（包括 Laptop GPU）、显存、驱动版本。如果找不到命令，在“任务管理器 → 性能 → GPU”查看名称，不能仅根据 ROG 品牌推断型号。没有结果不等于没有 NVIDIA 显卡，也可能是驱动或 PATH 问题。

确认型号后，再按实际情况安装/检查 WSL2。Windows PowerShell 和 WSL Ubuntu 是两个终端环境，后续教程会逐条标明命令应在哪一个运行。WSL2 的 CUDA 使用 Windows NVIDIA 驱动；不要在 WSL 里安装 Linux 显示驱动。

我们会记录以下信息后再决定 PyTorch/CUDA/Triton/FlashAttention 的具体版本：GPU 型号与计算能力、显存、Windows 版本、WSL 版本、驱动、Python、PyTorch CUDA runtime、`nvcc`（需要源码编译时）。`nvidia-smi` 显示的 CUDA Version 不能单独证明 PyTorch 已正确安装。

## 建议工作方式

先在 Mac 完成 CPU 课程；确认 ROG 环境后，把同一版本的源码同步到 ROG，在 WSL2 中测试。也可以以后从 Mac 通过 SSH 操作 ROG，这样日常使用的仍是 Mac，但实际 GPU 计算由 ROG 执行。当前尚未配置远程连接。

参考：[PyTorch MPS](https://docs.pytorch.org/docs/2.15/notes/mps.html)、[Triton 支持平台](https://github.com/triton-lang/triton#compatibility)、[NVIDIA WSL 官方指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)。
