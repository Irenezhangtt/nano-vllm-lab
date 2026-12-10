from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.mixed_prefill_token_limit = getattr(config, "mixed_prefill_token_limit", None)
        if self.mixed_prefill_token_limit is not None and self.mixed_prefill_token_limit <= 0:
            raise ValueError("mixed_prefill_token_limit must be positive")
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.reserve_decode_pages = getattr(config, "reserve_decode_pages", False)
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def _future_pages(self, seq: Sequence, allocated_pages: int) -> int:
        # The last sampled token is returned without being fed back into the model.
        max_kv_tokens = seq.num_prompt_tokens + seq.max_tokens - 1
        max_pages = (max_kv_tokens + self.block_size - 1) // self.block_size
        return max(0, max_pages - allocated_pages)

    def add(self, seq: Sequence):
        if self.reserve_decode_pages and self._future_pages(seq, 0) > len(self.block_manager.blocks):
            raise ValueError("Request cannot fit in the KV pool at max_tokens")
        self.waiting.append(seq)

    def schedule(self, *, decode_first: bool = False) -> tuple[list[Sequence], bool]:
        if decode_first and self.running:
            scheduled_seqs = self._schedule_decode()
            if scheduled_seqs:
                return scheduled_seqs, False

        scheduled_seqs = self._schedule_prefill()
        if scheduled_seqs:
            return scheduled_seqs, True

        scheduled_seqs = self._schedule_decode()
        assert scheduled_seqs
        return scheduled_seqs, False

    def schedule_mixed(self) -> tuple[list[Sequence], list[Sequence]]:
        decode_limit = min(self.max_num_seqs, self.max_num_batched_tokens)
        decode_seqs = self._schedule_decode(max_seqs=decode_limit)
        # 每条 Decode 请求在本轮占用一个 token。
        prefill_budget = self.max_num_batched_tokens - len(decode_seqs)
        if self.mixed_prefill_token_limit is not None:
            prefill_budget = min(prefill_budget, self.mixed_prefill_token_limit)
        prefill_seqs = self._schedule_prefill(
            max_seqs=self.max_num_seqs - len(decode_seqs),
            max_tokens=prefill_budget,
        )
        return decode_seqs, prefill_seqs

    def _schedule_prefill(
        self, *, max_seqs: int | None = None, max_tokens: int | None = None
    ) -> list[Sequence]:
        if max_seqs is None:
            max_seqs = self.max_num_seqs
        if max_tokens is None:
            max_tokens = self.max_num_batched_tokens
        scheduled_seqs = []
        num_batched_tokens = 0

        reserved_pages = 0
        if self.reserve_decode_pages:
            reserved_pages = sum(
                self._future_pages(seq, len(seq.block_table))
                for queue in (self.running, self.waiting)
                for seq in queue
                if seq.block_table
            )

        # prefill
        while self.waiting and len(scheduled_seqs) < max_seqs:
            seq = self.waiting[0]
            remaining = max_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                future_pages = self._future_pages(seq, seq.num_blocks) if self.reserve_decode_pages else 0
                num_cached_blocks = self.block_manager.can_allocate(
                    seq, reserved_pages=reserved_pages + future_pages,
                )
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
                reserved_pages += future_pages
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)
        return scheduled_seqs

    def _schedule_decode(self, *, max_seqs: int | None = None) -> list[Sequence]:
        if max_seqs is None:
            max_seqs = self.max_num_seqs
        scheduled_seqs = []
        while self.running and len(scheduled_seqs) < max_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
