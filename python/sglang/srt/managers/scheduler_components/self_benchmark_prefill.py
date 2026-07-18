from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.mem_cache.common import alloc_for_extend, release_kv_cache
from sglang.srt.model_executor.forward_batch_info import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler


logger = logging.getLogger(__name__)


class SyntheticPrefillCacheBuilder:
    """Place synthetic prefix KV in the radix cache without a model forward."""

    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler

    def seed(self, reqs: list[Req], context_lengths: list[int]) -> int:
        if len(reqs) != len(context_lengths):
            raise ValueError("context_lengths must match reqs")
        if not reqs:
            return 0

        try:
            self._allocate(reqs, context_lengths)
            for req, context_length in zip(reqs, context_lengths):
                req.kv_committed_len = context_length
                req.kv_allocated_len = context_length
                req.already_computed = context_length
                release_kv_cache(req, self.scheduler.tree_cache, is_insert=True)
        except Exception:
            self._cleanup(reqs)
            raise
        return len(reqs)

    def _allocate(self, reqs: list[Req], context_lengths: list[int]) -> None:
        batch = ScheduleBatch.init_new(
            reqs=reqs,
            req_to_token_pool=self.scheduler.req_to_token_pool,
            token_to_kv_pool_allocator=self.scheduler.token_to_kv_pool_allocator,
            tree_cache=self.scheduler.tree_cache,
            model_config=self.scheduler.model_config,
            enable_overlap=self.scheduler.enable_overlap,
            spec_algorithm=self.scheduler.spec_algorithm,
            dllm_config=self.scheduler.dllm_config,
        )
        if getattr(self.scheduler, "enable_hisparse", False):
            batch.hisparse_coordinator = self.scheduler.hisparse_coordinator

        batch_size = len(reqs)
        total_context_tokens = sum(context_lengths)
        batch.forward_mode = ForwardMode.EXTEND
        batch.prefix_lens = [0] * batch_size
        batch.extend_lens = list(context_lengths)
        batch.extend_num_tokens = total_context_tokens
        root_node = getattr(batch.tree_cache, "root_node", None)
        if root_node is not None:
            for req in reqs:
                req.last_node = root_node
                req.last_host_node = root_node
                req.best_match_node = root_node
        batch.seq_lens_cpu = torch.tensor(context_lengths, dtype=torch.int64)
        batch.seq_lens = batch.seq_lens_cpu.to(batch.device, non_blocking=True)
        batch.orig_seq_lens = torch.tensor(
            context_lengths, dtype=torch.int32, device=batch.device
        )
        batch.seq_lens_sum = total_context_tokens
        (
            batch.out_cache_loc,
            batch.req_pool_indices,
            batch.req_pool_indices_cpu,
        ) = alloc_for_extend(batch)

        for req in reqs:
            req.synthetic_benchmark_kv_placed = True

    def _cleanup(self, reqs: list[Req]) -> None:
        for req in reqs:
            if req.req_pool_idx is None:
                continue
            try:
                if getattr(req, "synthetic_benchmark_kv_placed", False):
                    release_kv_cache(req, self.scheduler.tree_cache, is_insert=False)
                else:
                    self.scheduler.req_to_token_pool.free(req)
            except Exception:
                logger.exception("Failed to clean up synthetic prefill KV")
