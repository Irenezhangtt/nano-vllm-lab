# 第二课（环境部分）：确认 ROG 的 WSL2 与 GPU 通路

已收到用户提供的信息：NVIDIA GeForce RTX 4060 Laptop GPU，显存 8188 MiB，NVIDIA-SMI/Driver 555.97，界面显示 CUDA Version 12.5。WSL 最初未安装；用户最新返回 `Ubuntu / Running / VERSION 2`，已完成安装。当前实际发行版注册名称是 `Ubuntu`，接下来执行 `wsl -d Ubuntu` 并检查第 4 节；不要为了名称不同而重装发行版。Ubuntu 实际版本、Python 和 WSL 内 GPU 可见性尚未确认。记录见 [硬件信息](hardware-user-reported.json)。这些是用户提供的结果，不代表本机已远程连接或完成 GPU 测试。

本课只检查环境，并按情况建立 WSL2。暂时不安装 nano-vLLM 全部依赖，不需要为本课更新驱动。

## 1. 区分三种版本

| 名称 | 如何查看 | 代表什么 |
| --- | --- | --- |
| NVIDIA 驱动支持的 CUDA 版本 | `nvidia-smi` | 驱动能力信息，不是 Toolkit 安装记录 |
| PyTorch 自带 CUDA runtime | `python -c 'import torch; print(torch.version.cuda)'` | 当前 torch wheel 使用的运行库版本 |
| CUDA Toolkit 编译器 | `nvcc --version` | 本机用于编译 CUDA 扩展的工具链版本 |

本项目计划先以 PyTorch 2.6.0/cu124 作为 GPU 环境候选组合；官方提供该 wheel。它可以在支持它的较新驱动上运行，不要求 `nvidia-smi` 的显示数字与 wheel 后缀完全相同。其余依赖、Triton JIT、FlashAttention 编译和真实 kernel 仍需逐项测试，所以暂时不把候选组合称为已验证。

后续若需要编译 FlashAttention，单有 torch wheel 不代表已有 `nvcc`。我们会在确认 Ubuntu、Python 和 torch 之后，再安装匹配的编译工具链。

## 2. 在 ROG 的 Windows PowerShell 运行三条命令

这些命令不在 Mac 终端运行，也不在 Ubuntu 终端运行：

```powershell
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
wsl --status
wsl --list --verbose
```

第一条给出显卡完整名称、显存和驱动。后两条确认是否装了 WSL、是否有 Linux 发行版，以及发行版对应 WSL 1 还是 2。

示意结果（不是用户实际配置）：

```text
NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 555.97

  NAME            STATE           VERSION
* Ubuntu-22.04    Stopped         2
```

`Stopped` 只表示发行版暂时没启动，不是错误。`VERSION=2` 才是我们需要的 WSL2；显示 `1` 时需要后续转换。显存总量以实测输出为准，不预先填成 8 GiB。

如果任何命令报错，把原始报错留下，不根据猜测继续卸载或重装已有环境。

## 3. 根据结果选择分支

### 已有 Ubuntu，且 VERSION=2

沿用现有发行版，不另装第二个。假设列表实际名称为 `Ubuntu-22.04`，在 PowerShell 启动：

```powershell
wsl -d Ubuntu-22.04
```

如果你的列表名称是 `Ubuntu` 或其他名称，请使用列表中的完整名称。进入后提示符通常变为 Linux 用户名与主机名；执行下一节。

### 没有 WSL 或没有 Linux 发行版

当前 ROG 已确认属于此分支。在开始菜单搜索 PowerShell，选择“以管理员身份运行”，安装指定发行版：

```powershell
wsl --install -d Ubuntu-22.04
```

按系统提示重启，首次启动 Ubuntu 时创建 Linux 用户名和密码。终端输入密码时没有星号和字符回显是正常行为。这个用户密码与 Windows 登录密码是两回事。

### 已有发行版但 VERSION=1

先保留现有数据并确认发行版名称，再按官方步骤备份与转换；不在不知道发行版名称/数据情况时直接运行转换命令。

## 4. 在 Ubuntu 终端里检查 GPU

现在才是在 WSL 的 Ubuntu 内运行：

```bash
cat /etc/os-release
uname -m
nvidia-smi
python3 --version
```

验收条件：系统为 Linux Ubuntu，架构通常为 x86_64，Ubuntu 内的 `nvidia-smi` 也能看到 RTX 4060。记录 Python 版本；上游 nano-vLLM 支持 3.10–3.12，发现 3.13/3.14 时需要单独创建兼容环境，不替换系统 Python。

WSL 的 GPU 来自 Windows NVIDIA 驱动映射。不要在 Ubuntu 内安装 NVIDIA Linux 显示驱动、`cuda-drivers` 或 `nvidia-open` 来解决问题；先检查 Windows 驱动、WSL2 和内核。需要 Toolkit 时再单独处理开发工具链。

## 5. 本课完成后下一步

把 Windows 三条命令与 Ubuntu 检查结果保存下来。通过后，我们才进行：项目放进 Linux 文件系统 → Python 虚拟环境 → 指定 CUDA PyTorch → 矩阵运算测试 → Triton 最小 kernel → FlashAttention → Qwen3 基线。

本课没有跑模型、没有测吞吐，也没有验证 FP8 内核。

参考：[Microsoft WSL 命令](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)、[NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)、[CUDA 兼容说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)、[官方 PyTorch 版本与 cu124 安装选项](https://docs.pytorch.org/get-started/previous-versions/)。
