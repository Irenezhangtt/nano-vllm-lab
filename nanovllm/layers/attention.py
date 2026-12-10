import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.layers.fp8_cache import store_fp8
from nanovllm.layers.paged_decode import paged_decode
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


def gather_fp8_prefill(cache, scales, slots, dtype):
    heads, dim = cache.shape[-2:]
    # Gather bytes first. Only convert the slots needed by this batch.
    packed = cache.view(torch.uint8).view(-1, heads, dim).index_select(0, slots)
    factors = scales.view(-1, heads).index_select(0, slots)
    return (packed.view(torch.float8_e4m3fn).float() * factors[..., None]).to(dtype)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.decode_backend = "flash_attn"
        self.k_cache = self.v_cache = torch.tensor([])
        self.k_scales = self.v_scales = None

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            if self.k_scales is None:
                store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
            else:
                store_fp8(k, context.slot_mapping, k_cache, self.k_scales)
                store_fp8(v, context.slot_mapping, v_cache, self.v_scales)
        if context.is_prefill:
            if context.prefill_cache_slots is not None:
                slots = context.prefill_cache_slots
                k = gather_fp8_prefill(k_cache, self.k_scales, slots, q.dtype)
                v = gather_fp8_prefill(v_cache, self.v_scales, slots, q.dtype)
            elif context.block_tables is not None:
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        elif self.decode_backend == "triton_paged":
            o = paged_decode(
                q, k_cache, v_cache, context.block_tables,
                context.context_lens, self.scale,
                k_scales=self.k_scales, v_scales=self.v_scales,
            ).unsqueeze(1)
        else:    # decode with FlashAttention
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o
