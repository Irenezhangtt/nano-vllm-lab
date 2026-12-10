# Nano-vLLM Lab

[English](README.md) · **简体中文**

**面向 8 GiB 单卡的 Qwen3-0.6B 推理实验。** 基于 nano-vLLM，在 RTX 4060 Laptop GPU 与 WSL2 上实现并验证了 Decode 优先混合调度、CUDA Graph 下的 Triton 分页 GQA、FP8 KV Cache 和并发 HTTP/SSE。

| **1.94× KV 容量** | **TPOT P95 降低 73.3%** | **抢占 1 → 0** |
| :---: | :---: | :---: |
| 相同 1 GiB KV 预算，9,216 → 17,920 个 token 位置 | 128 条请求同时到达，Static 1024 对比 Prefill 优先 | 8 条 2,048-token 请求，开启可选页预留 |

## 实现与验证

上游已经提供前缀哈希、分页 KV、连续批处理和 CUDA Graph。本项目在这些基础上实现以下改动。

| 改动 | 实现 | 验证 |
| --- | --- | --- |
| Decode 优先混合调度 | Decode 先占用预算，Prefill 每轮合计最多 1,024 个 token。两组在一轮内串行执行。 | 真实混合轮先回放 Decode Graph，再执行 1,024-token Eager Prefill。 |
| 自定义分页 GQA Decode | Triton 内核根据块表读取 KV，用 FP32 累加完成在线 Softmax。 | 同一个 Graph 正确回放更新后的页表。Qwen3 跨页生成时，与 FlashAttention 对照的 3 步最高分候选一致。 |
| FP8 E4M3 KV | 按 token、按 KV 头分别量化 K 和 V，保存 FP32 scale。Decode 在内核里还原正在读取的数据块。 | 真实模型通过 FP8 前缀复用、分段 Prefill 和 Graph Decode。 |
| 基于LRU的前缀页回收 | 优先覆盖不可复用的空闲页。被再次命中的前缀在释放时刷新淘汰顺序。 | CPU 回归测试确认最近复用的前缀在发生淘汰时被保留。 |
| 可选 Decode 页预留 | Prefill 准入时计入已接纳请求后续可能需要的 KV 页。 | 扩页冲突用例里第 8 条先排队，8 条最终都完成，抢占从 1 次降到 0 次。 |
| 并发 HTTP/SSE | 单推理循环管理 GPU，HTTP 线程提交请求并发送流式快照。 | 两条 SSE 流均完成，服务端记录同轮 Decode 1 个 token、Prefill 737 个 token。 |

## 一轮混合调度

```mermaid
flowchart LR
    A["HTTP 请求"] --> Q["单引擎队列"]
    Q --> S["Decode 优先调度"]
    S --> D["1. Decode · CUDA Graph"]
    D --> P["2. Prefill · Eager · ≤1,024 token"]
    S --> T["KV 块表"]
    T --> D
    T --> P
    D --> K["FP8 KV 页与缩放系数"]
    P --> K
    D --> W["写回输出 token"]
    P --> W
    W --> C["SSE snapshot / done"]
```

命中前缀时，请求共享物理页。Decode 用块表读 KV，Prefill 只取当前批次需要的缓存位置。两个 GPU 执行组在同一轮内先后运行。

## RTX 4060 实测

### KV 容量与速度

**KV 专用预算固定为 1,024 MiB，FP8 计入缩放系数。**

```text
BF16      ██████████            9,216 token 位置 · 36 页
FP8 E4M3  ███████████████████  17,920 token 位置 · 70 页
```

- 2,048-token 提示词用例中，首次 Decode 扩页时，同轮无抢占执行的请求从 **4 条增至 7 条**。
- 固定 4 条请求，每条输入 2,048 token、生成 16 token，Decode 吞吐从 **367.17 增至 388.87 tok/s（+5.9%）**。整批输出吞吐从 **118.80 增至 120.77 tok/s（+1.7%）**。

### 混合调度与尾延迟

**续写延迟 TPOT P95（毫秒，越低越好；每个方块约 5 ms）**

```text
 32  Graph Full          ███████████████████████       116.27
     Graph + Static 1024 ████████                      41.31

 64  Graph Full          ████████████████████████████  139.91
     Graph + Static 1024 ████████                      39.89

128  Graph Full          ████████████████████████████  138.87
     Graph + Static 1024 ███████                       37.14
```

每档请求同时提交，长短提示词各半，分别为 128 和 2,048 token，每条生成 16 token。128 条请求时：

| 指标 | Graph Full | Graph + Static 1024 | 变化 |
| --- | ---: | ---: | ---: |
| TTFT P99 ↓ | 9,758.41 ms | 10,303.96 ms | +5.6% |
| TPOT P95 ↓ | 138.87 ms | **37.14 ms** | **−73.3%** |
| 输出吞吐 ↑ | 198.11 tok/s | 193.98 tok/s | −2.1% |

TTFT 是请求到达后到首 token 的时间。TPOT 是每条请求生成首 token 后的平均出 token 时间，表中取请求间的第 95 百分位。Decode 优先改善了续写间隔，同时增加了最慢一批请求的首 token 等待。

### 页预留与抢占

```mermaid
flowchart LR
    A["8 条 × 2,048 token · 70 页"] --> B["关闭 · 8 条先做 Prefill"]
    B --> C["首轮 Decode 需 72 页 · 抢占 1 条"]
    A --> D["开启 · 先接纳 7 条"]
    D --> E["第 8 条等待释放页 · 抢占 0 条"]
```

| 指标 | 关闭预留 | 开启预留 |
| --- | ---: | ---: |
| 抢占次数 | 1 | **0** |
| 新算 Prefill token | 16,641 | **16,384** |
| 全部完成 | 807.21 ms | **773.50 ms** |
| 第 8 条首 token | **751.30 ms** | 764.04 ms |

以上是单卡本地引擎实测。Graph Full 是同一代码树保留的上游式调度路径。页预留用 Prefill 优先路径复现扩页冲突。FP8 数值检查覆盖两条固定输入的 14 次 Decode，其中 13 次最高分候选一致，另一次打破了 BF16 的并列最高分。更广泛的回答质量仍待评估。

## 本地复跑

已测试环境为 WSL2、Python 3.12、PyTorch 2.6.0/cu124、Triton 3.2.0、FlashAttention 2.7.4.post1。模型及分词器放在 `~/huggingface/Qwen3-0.6B`。详见 [LAB.md](LAB.md) 和 [WSL 环境笔记](tutorial/02-rog-wsl-check.md)。

```bash
.venv/bin/python -m pytest -q tests_cpu
PYTHONPATH=. .venv/bin/python tools/bench_kv_dtype.py bf16
PYTHONPATH=. .venv/bin/python tools/bench_kv_dtype.py fp8_e4m3
PYTHONPATH=. .venv/bin/python tools/bench_scheduler.py mixed --requests 128
PYTHONPATH=. .venv/bin/python tools/bench_scheduler.py reserve
```

用 `.venv/bin/python serve.py` 启动本地服务，再在另一个终端发送请求：

```bash
curl -N -sS http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"用一句话解释 KV Cache。","max_tokens":32,"stream":true}'
```

服务发送包含累计文本的 `snapshot`，最后发送 `done`。启动时可加 `--kv-dtype bf16` 对照 BF16，或加 `--reserve-decode-pages` 开启页预留。

## Docker 与 Kubernetes 部署验证

Nano-vLLM 负责推理，Qwen3-0.6B 提供模型权重，Kubernetes 负责调度容器并提供服务入口。模型权重独立于镜像，以只读方式挂载。FP8 优化应用于 KV Cache。

```mermaid
flowchart LR
    C["本地客户端 · 端口 18080"] --> F["kubectl port-forward"]
    F --> S["ClusterIP Service · 端口 8000"]
    S --> P["Minikube Pod · nano-vLLM"]
    W["Qwen3-0.6B · 只读权重"] --> P
    G["RTX 4060 · nvidia.com/gpu: 1"] --> P
```

| 验证项 | 实测结果 |
| --- | --- |
| Docker GPU 容器 | 容器识别到 RTX 4060，推理服务的 `/health` 返回 HTTP 200。 |
| Kubernetes GPU 分配 | 请求 1 张 GPU 的 Minikube 测试 Pod 成功完成，并识别到 RTX 4060。 |
| Kubernetes 服务与实际推理 | 单副本 Deployment 成功就绪。通过端口转发访问 Service，收到 SSE 快照，最终返回 `done` 和 `output_tokens: 24`。 |

镜像入口脚本让 Triton 的链接器能在 WSL2 环境中找到 NVIDIA 驱动库。Minikube 使用导入节点的本地镜像 `nano-vllm-lab:k8s`，并从节点的 `/mnt/nanovllm-model` 挂载权重。本次 Kubernetes 实验验证了端到端推理链路。上面的性能数据来自本地推理引擎基准。

## 上游与许可

基于 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 的 `bb823b3e06983d71485a8e1f23715ebd87d98ef8` 提交，采用 [MIT 许可](LICENSE)。
