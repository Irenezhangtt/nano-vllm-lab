import torch
import triton
import triton.language as tl


@triton.jit
def _store_fp8(
    Source, Slots, Cache, Scales,
    token_stride, head_stride,
    HEADS: tl.constexpr, DIM: tl.constexpr, PAD_DIM: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(Slots + token)

    # Graph 补齐批次时，-1 表示这个位置无需写入。
    if slot >= 0:
        d = tl.arange(0, PAD_DIM)
        source_offset = token * token_stride + head * head_stride + d
        x = tl.load(Source + source_offset, mask=d < DIM, other=0).to(tl.float32)

        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.where(amax > 0, tl.div_rn(amax, 448.0), 1.0)
        scaled = tl.minimum(tl.maximum(tl.div_rn(x, scale), -448.0), 448.0)

        vector_id = slot * HEADS + head
        # PTX packs two FP8 results. Duplicate the input, then keep one byte.
        packed = tl.inline_asm_elementwise(
            asm="{ .reg .b16 pair; "
                "cvt.rn.satfinite.e4m3x2.f32 pair, $1, $1; "
                "cvt.u32.u16 $0, pair; }",
            constraints="=r,f",
            args=[scaled],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        quantized = packed.to(tl.uint8)
        tl.store(Cache + vector_id * DIM + d, quantized, mask=d < DIM)
        tl.store(Scales + vector_id, scale)


def store_fp8(values, slots, cache, scales):
    """Write [tokens, kv_heads, head_dim] into a paged FP8 cache."""
    tokens, heads, dim = values.shape
    assert values.stride(-1) == 1
    assert slots.numel() == tokens and slots.is_contiguous()
    assert cache.dtype == torch.float8_e4m3fn and cache.is_contiguous()
    assert cache.shape[-2:] == (heads, dim)
    assert scales.shape == cache.shape[:-1]
    assert scales.dtype == torch.float32 and scales.is_contiguous()
    _store_fp8[(tokens, heads)](
        values, slots, cache.view(torch.uint8), scales,
        values.stride(0), values.stride(1),
        heads, dim, triton.next_power_of_2(dim),
        num_warps=4,
    )
