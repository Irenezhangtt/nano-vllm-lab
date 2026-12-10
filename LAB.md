# 基于 nano-vLLM 的逐步实现实验室

本目录是 nano-vLLM 原始仓库的实际 checkout，保留原 MIT LICENSE。锁定基线为 `bb823b3e06983d71485a8e1f23715ebd87d98ef8`，与旁边的 `llm-serving-engine` 独立实现区分。原 README 保留，不把原作者的功能算成我们的新增优化。

当前只完成第一课的教学准备：LLM 延迟导入、原版缓存/调度 CPU 测试、硬件诊断和缓存生命周期练习。GPU 优化尚未移植到本目录。逐项状态见 [BASELINE.json](tutorial/BASELINE.json)。

1. [硬件选择：Mac 与 ROG 的分工](tutorial/00-hardware.md)
2. [第一课：在 Mac 上读懂并运行原版 KV 缓存](tutorial/01-mac-first-lesson.md)
3. [第二课：检查 ROG 显存、WSL2 和 GPU 通路](tutorial/02-rog-wsl-check.md)
4. [完整优化路线与每关验收标准](tutorial/ROADMAP.md)

每一关都按“解释目标 → 阅读具体源码 → 修改文件 → 编写正确性检查 → 执行命令 → 分析结果”推进。先确认正确，再测性能；每次只增加一个优化开关。图片中的数字是对照目标，不写入我们的测试结果。

## RTX 4060 项目验收

实验环境为 WSL2、RTX 4060 Laptop GPU、Qwen3-0.6B。上游起点为
`bb823b3e06983d71485a8e1f23715ebd87d98ef8`。

### 实现与验证

- Prefix Cache 沿用上游父哈希链和整页共享，增加空闲页回收优先级。优先覆盖不可复用的页，缓存命中后刷新可复用页的淘汰顺序。
- Decode 优先的混合调度先回放 Decode CUDA Graph，再执行 Eager Prefill。Static 1024 限制每轮 Prefill 的总 token 数。
- 自定义 Triton 分页 GQA Decode 支持在线 Softmax，已验证 CUDA Graph 回放时可读取更新后的页表和上下文长度。
- FP8 E4M3 KV 按 token、按 KV 头分别量化 K 和 V，Decode 在内核中反量化。HTTP/SSE 已验证两条请求能进入同一轮混合调度。
- 额外实现可选的 Decode 页预留，在 Prefill 准入时计入后续 Decode 的页需求。

### 本机实测

| 对照 | 结果 |
|---|---|
| 1024 MiB KV 预算，BF16 → FP8 | 36 → 70 页，容量从 9,216 → 17,920 token 位置，约 1.94× |
| 2048-token 请求第一次 Decode 扩页，BF16 → FP8 | 无抢占同轮执行从 4 → 7 条 |
| 固定 4 条长请求，BF16 → FP8 | Decode 吞吐 367.17 → 388.87 tok/s（+5.9%），整批输出吞吐 118.80 → 120.77 tok/s（+1.7%） |
| 128 条请求同时到达，Graph Full → Graph + Static 1024 | TPOT P95 −73.3%，TTFT P99 +5.6%，输出吞吐 −2.1% |
| 8 条长请求，开启 KV 页预留 | 抢占 1 → 0，新算 Prefill 16,641 → 16,384，整批完成 807.21 → 773.50 ms，第 8 条首 token 晚 12.74 ms |

混合调度使用同一代码树中的上游式调度路径作基准。KV 页预留使用
Prefill 优先路径复现扩页冲突。FP8 数值对照只覆盖两条固定输入的
14 次 Decode，其中 13 次 argmax 相同，有一次打破了 BF16 的并列最高分。

### 本地复跑

先准备项目的 `.venv`，并把 Qwen3-0.6B 放在 `~/huggingface/Qwen3-0.6B`。
在项目目录运行以下命令。GPU 实验和 HTTP 服务依次启动。

```bash
.venv/bin/python -m pytest -q tests_cpu
PYTHONPATH=. .venv/bin/python tools/bench_kv_dtype.py bf16
PYTHONPATH=. .venv/bin/python tools/bench_kv_dtype.py fp8_e4m3
PYTHONPATH=. .venv/bin/python tools/bench_scheduler.py mixed --requests 128
PYTHONPATH=. .venv/bin/python tools/bench_scheduler.py reserve
.venv/bin/python serve.py
```

HTTP 服务默认不启用 Decode 页预留。要开启，用
`.venv/bin/python serve.py --reserve-decode-pages` 启动。
