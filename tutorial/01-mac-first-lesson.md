# 第一课：在 Mac 上运行原版缓存和调度

本课目标不是启动大模型，而是亲手看到：一个请求如何拿到物理块、第二个请求如何共享缓存、引用计数如何变化、原版调度先选择谁。使用真正的 nano-vLLM 源码，不需要 NVIDIA GPU，也不下载模型。

## 1. 进入正确目录

打开 Mac 的终端，复制：

```bash
cd /Users/edgerunner-/Documents/ChatGPT/chuwa_hw/Coding/nano-vllm-lab
pwd
git rev-parse HEAD
```

第一条输出应以 `Coding/nano-vllm-lab` 结尾。第二条应是：

```text
bb823b3e06983d71485a8e1f23715ebd87d98ef8
```

这是固定上游版本；之后上游更新不会改变本课的基线。旁边的 `llm-serving-engine` 是之前的独立实现，本课不在那个目录操作。

## 2. 检查 Python

```bash
python3.12 --version
```

原仓库支持 Python 3.10–3.12。当前 Mac 的系统 `python3` 曾显示为 3.9，所以不要直接假定它能使用。当前电脑已有 Homebrew Python 3.12；如果短命令找不到，可运行：

```bash
/opt/homebrew/bin/python3.12 --version
```

如果两个都不存在，停在这里，把错误发给我，不要在系统 Python 上继续安装依赖。

## 3. 建立本课自己的虚拟环境

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -c 'import sys; print(sys.executable)'
```

最后输出应以 `nano-vllm-lab/.venv/bin/python` 结尾。虚拟环境用来隔离项目依赖，不会把 Mac 变成 CUDA 设备。新开一个终端后，需要重新执行 `cd` 和 `source .venv/bin/activate`。

## 4. 只安装本课的 CPU 依赖

```bash
python -m pip install -r requirements-cpu.txt
```

本课暂时不要运行 `pip install -e .`。上游完整安装包含 Linux/NVIDIA 所需的 Triton、FlashAttention；在 Mac 上安装这些并不是本课任务。`requirements-cpu.txt` 安装 NumPy、xxhash、pytest、Transformers，控制面练习不需要模型推理后端。

本课唯一的上游源码改动位于 `nanovllm/__init__.py`：将 `LLM` 改为延迟导入。以前 `import nanovllm` 会立即加载整个 GPU 引擎；现在导入 Sequence/BlockManager 不会触发 CUDA 依赖。实际访问 `LLM` 时仍然加载原 GPU 引擎，因此这个修改没有实现 CPU 模型推理。

可检查具体差异：

```bash
git diff -- nanovllm/__init__.py
```

## 5. 检查环境

```bash
python tools/doctor.py --output results/mac-environment.json
```

本课最重要的字段：

```text
python_supported_by_upstream: true
cpu_lessons_ready: true
cuda_available: false
```

`cuda_available: false` 在当前 Mac 上是正常结果。没有安装 torch 时，`mps_available` 也不会代表实际 Apple GPU 可用性；安装了 torch 时，MPS 检测结果也不影响本课。脚本不安装依赖、不下载模型，只生成本机诊断。

## 6. 运行缓存生命周期练习

```bash
python tools/trace_blocks.py
```

应看到这些关键结果：

```text
initial: free=8, used=[]
A: cached_tokens=0, block_table=[0, 1]
B: cached_tokens=256, block_table=[0, 2]
shared first block ref_count=2
after releasing B: free=8, used=[]
PASS: metadata lifecycle checked; no KV tensors or GPU kernels were executed.
```

按顺序理解：

1. 最初有 8 个空物理块，每块 256 tokens。
2. A 有 512-token Prompt，需要 2 块，得到 `[0, 1]`。
3. 练习模拟 A 已成功完成 Prefill，登记完整块的哈希。这里只改变元数据，没有真的计算 K/V。
4. B 和 A 共享前 448 tokens，但页大小为 256。只有第一块完整相同，所以 B 复用块 0，尾部使用自己的块 2。
5. 块 0 同时被 A/B 使用，引用计数为 2。A 结束后，B 仍在使用它，不能回收。
6. B 也结束后，全部 8 块变成可分配状态；其中可能仍保留可复用缓存，不等于数据被清零。

这个例子说明：`448 shared tokens` 和 `448 cached tokens` 不是一回事。想复现原图的 448-token 命中，需要适配更小的页；原版配置要求页大小为 256 的倍数，后续课程会处理后端约束。

## 7. 运行原版逻辑测试

```bash
python -m pytest -q tests_cpu
```

应全部通过。测试覆盖：CPU 导入不加载 GPU 引擎、块边界、448 共享前缀实际仅命中 256、共享引用保护、父链哈希、容量检查无副作用、原版 Prefill 优先、部分 Prefill 不生成输出 token。

最后两个测试尤其重要：我们先证明原版的行为，之后才能证明 Decode 优先调度确实改变了什么。

## 8. 亲手做一个小实验

打开 `tools/trace_blocks.py`，只修改这一行：

```python
manager = BlockManager(8, 256)
```

将 `8` 改成 `12`，同时把末尾 `assert len(manager.free_block_ids) == 8` 改成 `12`，重新运行。观察空块数量变化，而 A/B 的共享关系保持一致。完成后手动改回原值。

暂时不要改 `256`：Sequence 还有自己的 `block_size`，只改 Manager 会造成两个模块对逻辑页的理解不一致。这是后续改变页大小时要一起解决的问题。

## 本课验收

能解释以下三句话，并且测试通过，就可以进入下一课：

- `block_table=[0, 2]` 表示逻辑顺序中的两块数据存放在物理块 0 和 2，不要求物理连续。
- `ref_count=2` 表示两个请求还在使用同一个物理块。
- 原版调度器有新的 Prefill 可执行时，会先选择 Prefill；我们将来要改的是这个策略，而不是从零发明 Chunked Prefill。

常见错误：`No module named xxhash` → 检查虚拟环境并重新运行第 4 步；`No module named nanovllm` → 检查是否在本目录；`No module named flash_attn` → 不要运行原版 `example.py` 或导入 LLM，本课只执行上述控制面命令。
