"""Exercise the actual upstream BlockManager on CPU; no model/GPU needed."""

import sys
from pathlib import Path

# Make direct `python tools/trace_blocks.py` work before editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def snapshot(label, manager):
    print(f"{label}: free={len(manager.free_block_ids)}, used={sorted(manager.used_block_ids)}")


def main():
    manager = BlockManager(8, 256)
    params = SamplingParams(temperature=1.0, max_tokens=4)
    first = Sequence([11] * 448 + [22] * 64, params)
    second = Sequence([11] * 448 + [33] * 64, params)
    snapshot("initial", manager)
    count = manager.can_allocate(first)
    manager.allocate(first, count)
    print(f"A: cached_tokens={first.num_cached_tokens}, block_table={first.block_table}")
    # Simulate successful Prefill. This is metadata, not model execution.
    first.num_scheduled_tokens = 512
    manager.hash_blocks(first)
    first.num_cached_tokens = 512
    first.num_scheduled_tokens = 0
    snapshot("after A prefill", manager)
    count = manager.can_allocate(second)
    manager.allocate(second, count)
    print(f"B: cached_tokens={second.num_cached_tokens}, block_table={second.block_table}")
    print(f"shared first block ref_count={manager.blocks[first.block_table[0]].ref_count}")
    assert second.num_cached_tokens == 256
    assert first.block_table[0] == second.block_table[0]
    manager.deallocate(first)
    snapshot("after releasing A", manager)
    manager.deallocate(second)
    snapshot("after releasing B", manager)
    assert len(manager.free_block_ids) == 8
    print("PASS: metadata lifecycle checked; no KV tensors or GPU kernels were executed.")
    print("448 shared tokens yield only 256 reusable tokens with the original 256-token page.")


if __name__ == "__main__":
    main()
