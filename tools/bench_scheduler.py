import argparse
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from nanovllm import LLM, SamplingParams


def make_engine(experiment):
    cache_options = {}
    if experiment == "reserve":
        cache_options = {
            "decode_backend": "triton_paged",
            "kv_cache_dtype": "fp8_e4m3",
            "kv_cache_budget_mib": 1024,
        }
    return LLM(
        str(Path.home() / "huggingface" / "Qwen3-0.6B"),
        tensor_parallel_size=1,
        enforce_eager=False,
        max_model_len=2304,
        max_num_batched_tokens=2048,
        max_num_seqs=8,
        gpu_memory_utilization=0.65 if experiment == "reserve" else 0.70,
        **cache_options,
    )


def percentile(values, fraction):
    return sorted(values)[ceil(len(values) * fraction) - 1]


def measure(engine, lengths, max_tokens, *, mixed=False, limit=None, reserve=False):
    scheduler = engine.scheduler
    assert engine.is_finished()
    scheduler.block_manager.hash_to_block_id.clear()
    scheduler.mixed_prefill_token_limit = limit
    scheduler.reserve_decode_pages = reserve

    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    prompts = [[1000 + i] * length for i, length in enumerate(lengths)]
    requests, timestamps = [], {}
    preemptions = 0
    prefill_tokens = 0
    original_postprocess = scheduler.postprocess
    original_preempt = scheduler.preempt

    def record_tokens(seqs, token_ids, is_prefill):
        before = [seq.num_completion_tokens for seq in seqs]
        original_postprocess(seqs, token_ids, is_prefill)
        now = perf_counter()
        for seq, previous in zip(seqs, before):
            if seq.num_completion_tokens > previous:
                timestamps[seq.seq_id].append(now)

    def record_preempt(seq):
        nonlocal preemptions
        preemptions += 1
        original_preempt(seq)

    torch.cuda.synchronize()
    start = perf_counter()
    scheduler.postprocess = record_tokens
    scheduler.preempt = record_preempt
    try:
        for prompt in prompts:
            engine.add_request(prompt, params)
            seq = scheduler.waiting[-1]
            requests.append(seq)
            timestamps[seq.seq_id] = []

        while not engine.is_finished():
            if mixed:
                _, _, count = engine.step_mixed()
            else:
                _, count = engine.step()
            prefill_tokens += max(count, 0)

        torch.cuda.synchronize()
        duration = perf_counter() - start
    finally:
        scheduler.postprocess = original_postprocess
        scheduler.preempt = original_preempt

    outputs = [timestamps[seq.seq_id] for seq in requests]
    assert all(len(times) == max_tokens for times in outputs)
    if max_tokens == 2:
        return preemptions, prefill_tokens, (outputs[-1][0] - start) * 1000, duration * 1000

    ttft = [(times[0] - start) * 1000 for times in outputs]
    tpot = [(times[-1] - times[0]) * 1000 / (max_tokens - 1) for times in outputs]
    return (
        percentile(ttft, 0.99),
        percentile(ttft[::2], 0.99),
        percentile(ttft[1::2], 0.99),
        percentile(tpot, 0.95),
        len(lengths) * max_tokens / duration,
    )


def compare(cases, repeats, header):
    samples = {name: [] for name, _ in cases}
    for name, run in cases:
        print(f"预热 | {name}", flush=True)
        run()

    for trial in range(repeats):
        for offset in range(len(cases)):
            name, run = cases[(trial + offset) % len(cases)]
            print(f"测量 {trial + 1}/{repeats} | {name}", flush=True)
            samples[name].append(run())

    print(header)
    for name, rows in samples.items():
        values = map(median, zip(*rows))
        print(f"{name} | " + " | ".join(f"{value:.2f}" for value in values))


def main():
    parser = argparse.ArgumentParser(description="Qwen3 调度策略对照")
    parser.add_argument("experiment", choices=("mixed", "reserve"))
    parser.add_argument("--requests", type=int, choices=(32, 64, 128), default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    engine = make_engine(args.experiment)
    if args.experiment == "mixed":
        lengths = [128, 2048] * (args.requests // 2)
        compare(
            [
                ("Graph Full", lambda: measure(engine, lengths, 16)),
                ("Graph + Mixed", lambda: measure(engine, lengths, 16, mixed=True)),
                ("Graph + Static 1024", lambda: measure(engine, lengths, 16, mixed=True, limit=1024)),
            ],
            args.repeats,
            "策略 | 总 TTFT P99 | 短 TTFT P99 | 长 TTFT P99 | TPOT P95 | 输出 tok/s",
        )
    else:
        assert len(engine.scheduler.block_manager.blocks) == 70
        lengths = [2048] * 8
        compare(
            [
                ("预留关闭", lambda: measure(engine, lengths, 2)),
                ("预留开启", lambda: measure(engine, lengths, 2, reserve=True)),
            ],
            args.repeats,
            "策略 | 抢占次数 | 新算 Prefill token | 第 8 条 TTFT ms | 全部完成 ms",
        )


if __name__ == "__main__":
    main()
