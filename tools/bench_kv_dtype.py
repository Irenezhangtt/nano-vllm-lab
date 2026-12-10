import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from nanovllm import LLM, SamplingParams

mode = sys.argv[1]
llm = LLM(
    str(Path.home() / "huggingface" / "Qwen3-0.6B"),
    tensor_parallel_size=1, enforce_eager=False,
    max_model_len=2304, max_num_batched_tokens=2048, max_num_seqs=8,
    gpu_memory_utilization=0.65, kv_cache_budget_mib=1024,
    decode_backend="triton_paged", kv_cache_dtype=mode,
)
scheduler = llm.scheduler
params = SamplingParams(max_tokens=16, ignore_eos=True)
prompts = [[1000 + i] * 2048 for i in range(4)]

def measure():
    assert llm.is_finished()
    scheduler.block_manager.hash_to_block_id.clear()
    torch.cuda.synchronize()

    start = perf_counter()
    for prompt in prompts:
        llm.add_request(prompt, params)

    prefill_tokens = 0
    while scheduler.waiting:
        _, count = llm.step()
        assert count > 0, "预期所有请求都能完成 Prefill"
        prefill_tokens += count
    torch.cuda.synchronize()
    prefill_end = perf_counter()

    decode_tokens = 0
    completed = []
    while not llm.is_finished():
        outputs, count = llm.step()
        assert count == -4, "预期每轮四条请求一起 Decode，无重算"
        decode_tokens -= count
        completed.extend(outputs)
    torch.cuda.synchronize()
    end = perf_counter()

    assert prefill_tokens == 4 * 2048
    assert decode_tokens == 4 * 15
    assert len(completed) == 4 and all(len(ids) == 16 for _, ids in completed)
    return (
        (prefill_end - start) * 1000,
        (end - prefill_end) * 1000 / 15,
        decode_tokens / (end - prefill_end),
        64 / (end - start),
    )

measure()  # 预热，不计入结果。
rows = [measure() for _ in range(5)]
prefill_ms, decode_step_ms, decode_rate, total_rate = map(median, zip(*rows))
print(
    f"{mode} | 全部完成 Prefill {prefill_ms:.2f} ms | "
    f"平均 Decode 步 {decode_step_ms:.2f} ms | "
    f"Decode 吞吐 {decode_rate:.2f} tok/s | 整批输出吞吐 {total_rate:.2f} tok/s"
)
