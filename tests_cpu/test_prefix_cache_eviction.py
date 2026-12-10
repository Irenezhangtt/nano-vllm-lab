from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def test_reused_prefix_survives_next_eviction():
    manager = BlockManager(3, 256)
    params = SamplingParams(max_tokens=4)

    def allocate(tokens):
        seq = Sequence(tokens, params)
        cached_blocks = manager.can_allocate(seq)
        assert cached_blocks >= 0
        manager.allocate(seq, cached_blocks)
        return seq

    a_tokens = [11] * 256
    b_tokens = [22] * 256
    a = allocate(a_tokens)
    b = allocate(b_tokens)
    for seq in (a, b):
        seq.num_scheduled_tokens = 256
        manager.hash_blocks(seq)  # 模拟完整 Prefill 后登记缓存。

    a_id, b_id = a.block_table[0], b.block_table[0]
    a_hash = manager.compute_hash(a_tokens)
    b_hash = manager.compute_hash(b_tokens)
    manager.deallocate(a)
    manager.deallocate(b)

    # C 命中 A 的完整前缀，另占一个没填满的尾页。
    c = allocate(a_tokens + [33])
    assert c.num_cached_tokens == 256
    assert c.block_table[0] == a_id
    tail_id = c.block_table[1]
    manager.deallocate(c)

    # 新请求先拿走不可复用的尾页。
    first = allocate([44] * 17)
    assert first.block_table == [tail_id]

    # 再分配就必须淘汰一个前缀。A 刚被 C 使用过，所以保留 A。
    second = allocate([55] * 17)
    assert second.block_table == [b_id]
    assert b_hash not in manager.hash_to_block_id
    assert manager.hash_to_block_id[a_hash] == a_id
