# Nano-vLLM Lab

**English** · [简体中文](README.zh-CN.md)

**A single-GPU inference engine for Qwen3-0.6B, extended from nano-vLLM and tested on an RTX 4060 Laptop GPU (8 GiB) under WSL2.** This project adds decode-first scheduling, a graph-safe Triton paged GQA kernel, FP8 KV caching, and a concurrent HTTP/SSE service.

| **1.94× KV capacity** | **−73.3% p95 TPOT** | **1 → 0 preemptions** |
| :---: | :---: | :---: |
| 9,216 → 17,920 token slots at a 1 GiB KV budget | Static 1024 vs. Prefill-first scheduling, 128 simultaneous arrivals | Optional page reservation, eight 2,048-token requests |

## What this project adds

The upstream baseline already provides prefix hashing, paged KV allocation, continuous batching, and CUDA Graph support. The changes below build on those mechanisms.

| Change | What was implemented | Verified on the RTX 4060 |
| --- | --- | --- |
| **Decode-first scheduling** | Decode takes the budget first. Static 1024 caps the total Prefill work per round at 1,024 tokens. Decode and Prefill run in separate, ordered groups. | A running request replayed its Decode Graph before a new request ran a 1,024-token Eager Prefill. |
| **Paged GQA Decode** | A Triton kernel reads physical pages through the block table and computes online softmax with FP32 accumulation. | A single CUDA Graph replayed updated page tables and context lengths. Qwen3 generated across a page boundary, with the same top-scoring token as FlashAttention at all three checked Decode steps. |
| **FP8 E4M3 KV** | K and V are quantized on the GPU with separate FP32 scales per token and KV head. Decode dequantizes only the tiles it reads. | Qwen3 completed prefix reuse, chunked Prefill, and Graph Decode with an FP8 cache. |
| **LRU-based Prefix-page eviction** | Reclaim uncacheable pages before reusable prefixes. A reused prefix moves to the newest position on release. | A CPU regression test verifies that a reused prefix survives the next eviction. |
| **Decode page reservation** | An optional admission check accounts for pages that accepted requests may need later in Decode. | In the controlled page-boundary workload, the eighth request waited before Prefill and all eight completed without preemption. |
| **Concurrent HTTP/SSE** | One engine loop owns scheduling. HTTP threads submit requests and stream snapshots. | Two HTTP streams completed, with one shared round logged as `MIXED \| Decode 1 \| Prefill 737`. |

## How a mixed round runs

```mermaid
flowchart LR
    A["HTTP requests"] --> Q["Single engine queue"]
    Q --> S["Decode-first scheduler"]
    S --> D["1. Decode · CUDA Graph"]
    D --> P["2. Prefill · Eager · ≤1,024 tokens"]
    S --> T["KV block tables"]
    T --> D
    T --> P
    D --> K["FP8 KV pages + per-head scales"]
    P --> K
    D --> W["Token write-back"]
    P --> W
    W --> C["SSE snapshot / done"]
```

The two GPU groups run serially within a mixed round. A prefix hit shares an existing physical page. Decode reads that page through the block table, while Prefill gathers only the pages needed for its current batch.

## Measured results

**KV capacity, same 1,024 MiB budget** · Scale storage is included.

```text
BF16       ██████████             9,216 token slots  · 36 pages
FP8 E4M3   ███████████████████   17,920 token slots  · 70 pages
```

With 2,048-token prompts, the number of requests that could enter the first Decode step together without preemption rose from **4 to 7**. With a fixed four-request batch, FP8 Decode throughput rose from **367.17 to 388.87 tok/s (+5.9%)**. Whole-batch output throughput rose from **118.80 to 120.77 tok/s (+1.7%)**. That benchmark used 2,048 input tokens and 16 output tokens per request.

**Mixed scheduling across three load levels** · TPOT P95 in milliseconds, lower is better. Each block represents approximately 5 ms.

```text
 32  Graph Full          ███████████████████████       116.27
     Graph + Static 1024 ████████                      41.31

 64  Graph Full          ████████████████████████████  139.91
     Graph + Static 1024 ████████                      39.89

128  Graph Full          ████████████████████████████  138.87
     Graph + Static 1024 ███████                       37.14
```

Short and long prompts were evenly split at 128 and 2,048 tokens. Each request generated 16 tokens. At 128 simultaneous arrivals:

| Metric | Graph Full | Graph + Static 1024 | Change |
| --- | ---: | ---: | ---: |
| TTFT P99 ↓ | 9,758.41 ms | 10,303.96 ms | +5.6% |
| TPOT P95 ↓ | 138.87 ms | **37.14 ms** | **−73.3%** |
| Output throughput ↑ | 198.11 tok/s | 193.98 tok/s | −2.1% |

**TTFT** measures time to the first token. **TPOT** is each request’s average time per output token after the first, summarized here at the 95th percentile. Decode priority reduced generation gaps once requests started, at the cost of a longer wait for the slowest requests to start.

**Optional page reservation, eight 2,048-token requests** · Measured on the Prefill-first path to reproduce the page-boundary conflict.

```mermaid
flowchart LR
    A["8 requests × 2,048 tokens · 70 pages"] --> B["Off · all 8 start Prefill"]
    B --> C["First Decode needs 72 pages · 1 preemption"]
    A --> D["On · admit 7 requests first"]
    D --> E["Eighth waits for pages · 0 preemptions"]
```

| Metric | Off | On |
| --- | ---: | ---: |
| Preemptions | 1 | **0** |
| Prefill token positions computed | 16,641 | **16,384** |
| Time for all eight to finish | 807.21 ms | **773.50 ms** |
| Eighth request’s first token | **751.30 ms** | 764.04 ms |

These are local engine measurements on one GPU. Graph Full is the upstream-style scheduling path in this code tree. The FP8 numerical check covered 14 fixed-input Decode steps across two prompts: 13 argmax results matched, and the remaining step broke a BF16 tie. Broader output-quality evaluation remains open.

## Reproduce locally

Use WSL2 with an NVIDIA GPU, a Python 3.12 virtual environment, CUDA-enabled PyTorch, Triton, and FlashAttention. The tested environment used PyTorch 2.6.0/cu124, Triton 3.2.0, and FlashAttention 2.7.4.post1. Put the Qwen3-0.6B weights and tokenizer in `~/huggingface/Qwen3-0.6B`. See [LAB.md](LAB.md) for the validation record and the [environment notes](tutorial/02-rog-wsl-check.md).

```bash
.venv/bin/python -m pytest -q tests_cpu
PYTHONPATH=. .venv/bin/python tools/bench_kv_dtype.py bf16
PYTHONPATH=. .venv/bin/python tools/bench_kv_dtype.py fp8_e4m3
PYTHONPATH=. .venv/bin/python tools/bench_scheduler.py mixed --requests 128
PYTHONPATH=. .venv/bin/python tools/bench_scheduler.py reserve
```

Start the local service with `.venv/bin/python serve.py`. In a second terminal:

```bash
curl -N -sS http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain why a KV cache helps decoding.","max_tokens":32,"stream":true}'
```

The stream emits `snapshot` events followed by `done`. Each snapshot contains the text generated so far. Use `--kv-dtype bf16` to compare with BF16 or `--reserve-decode-pages` to enable admission-time page reservation.

## Docker and Kubernetes validation

Nano-vLLM runs inference, Qwen3-0.6B supplies the model weights, and Kubernetes schedules and exposes the inference container. The model weights are mounted read-only separately from the image. The FP8 optimization applies to the KV cache.

```mermaid
flowchart LR
    C["Local client · port 18080"] --> F["kubectl port-forward"]
    F --> S["ClusterIP Service · port 8000"]
    S --> P["Minikube Pod · nano-vLLM"]
    W["Qwen3-0.6B · read-only weights"] --> P
    G["RTX 4060 · nvidia.com/gpu: 1"] --> P
```

| Check | Observed result |
| --- | --- |
| Docker GPU container | RTX 4060 detected. The inference service returned HTTP 200 from `/health`. |
| Kubernetes GPU allocation | A Minikube smoke-test Pod requesting one GPU completed and reported the RTX 4060. |
| Kubernetes service and inference | The single-replica Deployment rolled out. A request through the Service via port-forward streamed SSE snapshots and ended with `done` and `output_tokens: 24`. |

The image entrypoint makes the NVIDIA driver library available to Triton's linker under WSL2. The Minikube deployment used the locally imported `nano-vllm-lab:k8s` image and weights staged in the node at `/mnt/nanovllm-model`. The Kubernetes run was an end-to-end smoke test. The performance numbers above came from local engine benchmarks.

## Upstream and license

Based on [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) at `bb823b3e06983d71485a8e1f23715ebd87d98ef8`. Distributed under the [MIT license](LICENSE).
