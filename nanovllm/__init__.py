from nanovllm.sampling_params import SamplingParams

__all__ = ["LLM", "SamplingParams"]


def __getattr__(name):
    # CPU lessons may import Sequence/BlockManager without loading CUDA,
    # NCCL, Triton and FlashAttention. LLM itself remains the GPU engine.
    if name == "LLM":
        from nanovllm.llm import LLM
        globals()[name] = LLM
        return LLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
