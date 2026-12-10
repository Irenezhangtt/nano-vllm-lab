import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode(
    Q, K, V, Pages, Lengths, Out, KScales, VScales,
    q_batch_stride, q_head_stride, page_row_stride,
    HEADS: tl.constexpr, KV_HEADS: tl.constexpr,
    DIM: tl.constexpr, PAGE_SIZE: tl.constexpr,
    SCALE: tl.constexpr, TILE: tl.constexpr, PAD_DIM: tl.constexpr,
    USE_FP8: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // (HEADS // KV_HEADS)
    length = tl.load(Lengths + row)

    d = tl.arange(0, PAD_DIM)
    q = tl.load(
        Q + row * q_batch_stride + head * q_head_stride + d,
        mask=d < DIM, other=0,
    ).to(tl.float32)

    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0.0, tl.float32)
    weighted = tl.full((PAD_DIM,), 0.0, tl.float32)

    for start in range(0, length, TILE):
        positions = start + tl.arange(0, TILE)
        valid = positions < length
        pages = tl.load(
            Pages + row * page_row_stride + positions // PAGE_SIZE,
            mask=valid, other=0,
        )
        slots = pages * PAGE_SIZE + positions % PAGE_SIZE
        offsets = (slots[:, None] * KV_HEADS + kv_head) * DIM + d[None, :]
        mask = valid[:, None] & (d[None, :] < DIM)

        key_data = tl.load(K + offsets, mask=mask, other=0)
        value_data = tl.load(V + offsets, mask=mask, other=0)
        if USE_FP8:
            key_data = key_data.to(tl.float8e4nv, bitcast=True)
            value_data = value_data.to(tl.float8e4nv, bitcast=True)
        keys = key_data.to(tl.float32)
        values = value_data.to(tl.float32)
        if USE_FP8:
            scale_offsets = slots * KV_HEADS + kv_head
            key_scale = tl.load(KScales + scale_offsets, mask=valid, other=0)
            value_scale = tl.load(VScales + scale_offsets, mask=valid, other=0)
            keys = keys * key_scale[:, None]
            values = values * value_scale[:, None]
        scores = tl.sum(keys * q[None, :], axis=1) * SCALE
        scores = tl.where(valid, scores, -float("inf"))

        new_maximum = tl.maximum(maximum, tl.max(scores, axis=0))
        correction = tl.exp(maximum - new_maximum)
        weights = tl.exp(scores - new_maximum)
        denominator = denominator * correction + tl.sum(weights, axis=0)
        weighted = weighted * correction + tl.sum(weights[:, None] * values, axis=0)
        maximum = new_maximum

    result = weighted / tl.where(denominator > 0, denominator, 1.0)
    tl.store(Out + (row * HEADS + head) * DIM + d, result, mask=d < DIM)


def paged_decode(
    q, k_cache, v_cache, block_table, context_lens, scale,
    *, k_scales=None, v_scales=None,
):
    """One query token per sequence. Unused rows have context length zero."""
    batch, heads, dim = q.shape
    _, page_size, kv_heads, cache_dim = k_cache.shape
    assert cache_dim == dim and heads % kv_heads == 0
    assert q.stride(-1) == 1 and block_table.stride(-1) == 1
    assert k_cache.is_contiguous() and v_cache.is_contiguous()
    assert context_lens.is_contiguous()

    assert k_cache.shape == v_cache.shape and k_cache.dtype == v_cache.dtype
    use_fp8 = k_cache.dtype == torch.float8_e4m3fn
    if use_fp8:
        assert k_scales is not None and v_scales is not None
        assert k_scales.shape == v_scales.shape == k_cache.shape[:-1]
        assert k_scales.dtype == v_scales.dtype == torch.float32
        assert k_scales.is_contiguous() and v_scales.is_contiguous()
    else:
        assert k_scales is None and v_scales is None
        # The BF16 specialization never reads these pointers.
        k_scales, v_scales = k_cache, v_cache

    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if use_fp8:
        k_cache = k_cache.view(torch.uint8)
        v_cache = v_cache.view(torch.uint8)
    _paged_decode[(batch, heads)](
        q, k_cache, v_cache, block_table, context_lens, out, k_scales, v_scales,
        q.stride(0), q.stride(1), block_table.stride(0),
        heads, kv_heads, dim, page_size, scale, 32, triton.next_power_of_2(dim),
        use_fp8, num_warps=4,
    )
    return out
