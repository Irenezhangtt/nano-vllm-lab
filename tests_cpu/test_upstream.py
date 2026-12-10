from types import SimpleNamespace

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


def seq(tokens):
    return Sequence(tokens, SamplingParams(temperature=1.0, max_tokens=4))


def publish(manager, request):
    request.num_scheduled_tokens = request.num_tokens - request.num_cached_tokens
    manager.hash_blocks(request)
    request.num_cached_tokens += request.num_scheduled_tokens
    request.num_scheduled_tokens = 0


def test_cpu_import_does_not_load_gpu_engine():
    import sys
    assert "nanovllm.engine.model_runner" not in sys.modules
    assert "flash_attn" not in sys.modules


def test_sequence_block_geometry():
    request = seq([1] * 513)
    assert request.num_blocks == 3
    assert request.last_block_num_tokens == 1
    assert len(request.block(0)) == 256
    assert len(request.block(2)) == 1


def test_original_page_size_cannot_reuse_exactly_448_tokens():
    manager = BlockManager(8, 256)
    a = seq([11] * 448 + [22] * 64)
    manager.allocate(a, manager.can_allocate(a))
    publish(manager, a)
    b = seq([11] * 448 + [33] * 64)
    manager.allocate(b, manager.can_allocate(b))
    assert b.num_cached_tokens == 256
    assert a.block_table[0] == b.block_table[0]
    assert manager.blocks[a.block_table[0]].ref_count == 2


def test_release_preserves_live_shared_block():
    manager = BlockManager(8, 256)
    a, b = seq([11] * 512), seq([11] * 512)
    manager.allocate(a, manager.can_allocate(a))
    publish(manager, a)
    manager.allocate(b, manager.can_allocate(b))
    shared = b.block_table[0]
    manager.deallocate(a)
    assert manager.blocks[shared].ref_count == 1
    assert shared in manager.used_block_ids
    manager.deallocate(b)
    assert manager.blocks[shared].ref_count == 0
    assert len(manager.free_block_ids) == 8


def test_parent_hash_changes_when_context_changes():
    first = BlockManager.compute_hash([1] * 256)
    second = BlockManager.compute_hash([2] * 256)
    assert BlockManager.compute_hash([3] * 256, first) != BlockManager.compute_hash([3] * 256, second)


def test_capacity_failure_is_read_only():
    manager = BlockManager(1, 256)
    a = seq([1] * 256)
    manager.allocate(a, manager.can_allocate(a))
    before = list(manager.free_block_ids), set(manager.used_block_ids)
    assert manager.can_allocate(seq([2] * 256)) == -1
    assert before == (list(manager.free_block_ids), set(manager.used_block_ids))


def test_new_prefill_is_selected_before_existing_decode_in_upstream():
    config = SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=256, eos=999,
                             kvcache_block_size=256, num_kvcache_blocks=16)
    scheduler = Scheduler(config)
    a = seq([1] * 256)
    scheduler.add(a)
    chosen, prefill = scheduler.schedule()
    assert prefill and chosen == [a]
    scheduler.postprocess(chosen, [7], prefill)
    assert a.status is SequenceStatus.RUNNING
    b = seq([2] * 512)
    scheduler.add(b)
    chosen, prefill = scheduler.schedule()
    assert prefill and chosen == [b]
    assert b.num_scheduled_tokens == 256
    assert a.num_scheduled_tokens == 0
    assert a.num_completion_tokens == 1


def test_partial_prefill_produces_no_token():
    config = SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=256, eos=999,
                             kvcache_block_size=256, num_kvcache_blocks=16)
    scheduler = Scheduler(config)
    request = seq([1] * 512)
    scheduler.add(request)
    chosen, prefill = scheduler.schedule()
    scheduler.postprocess(chosen, [7], prefill)
    assert request.num_cached_tokens == 256
    assert request.num_completion_tokens == 0
    assert request.status is SequenceStatus.WAITING
    chosen, prefill = scheduler.schedule()
    scheduler.postprocess(chosen, [8], prefill)
    assert request.num_cached_tokens == 512
    assert request.num_completion_tokens == 1
    assert request.last_token == 8
