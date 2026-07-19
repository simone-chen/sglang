from __future__ import annotations

import json
import logging
import os
import tempfile
import time
import uuid
from array import array
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Optional

import msgspec

from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.scheduler_components.self_benchmark_decode import (
    SyntheticDecodeBatchBuilder,
)
from sglang.srt.managers.scheduler_components.self_benchmark_prefill import (
    SyntheticPrefillCacheBuilder,
)
from sglang.srt.managers.scheduler_components.self_benchmark_samplers import (
    AttentionProfilePrefillSampler,
    BenchmarkPoint,
    BenchmarkSampler,
    CudaGraphDecodeSampler,
    CudaGraphPrefillSampler,
    _balanced_partition,
)
from sglang.srt.managers.utils import validate_input_length
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.sampling.sampling_params import SamplingParams

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.observability.forward_pass_metrics import ForwardPassMetrics
    from sglang.srt.server_args import ServerArgs


logger = logging.getLogger(__name__)

SELF_BENCHMARK_REQ_PREFIX = "__sgl_bench_"
SELF_BENCHMARK_DUMMY_TOKEN_ID = 0


@dataclass
class SelfBenchmarkConfig:
    mode: str
    prefill_sampler: BenchmarkSampler
    decode_sampler: BenchmarkSampler
    warmup_iterations: int = 5
    output_path: str = "/tmp/benchmark_results.json"


@dataclass
class BenchmarkPointResult:
    point: BenchmarkPoint
    fpms: list = field(default_factory=list)


@dataclass
class SkippedBenchmarkPoint:
    point: BenchmarkPoint
    reason: str


class BenchmarkPhase(Enum):
    WARMUP = "warmup"
    SWEEP = "sweep"
    DONE = "done"


class SelfBenchmark:
    """Scheduler-local self benchmark.

    The benchmark is constructed on every scheduler rank, and FPM is forced on
    for all ranks during the sweep (see metrics_reporter._init_fpm). Before a
    point advances, every rank reports its phase, grid index, and outcome over
    the CPU world group. This keeps a fast rank from launching the next model
    collective while peers are still releasing the previous point's KV cache,
    and turns rank-local skip/completion divergence into a clear error.
    """

    MAX_AXIS_SAMPLES = 1024

    @classmethod
    def create_if_enabled(cls, scheduler: Scheduler) -> Optional[SelfBenchmark]:
        """Validate runtime compatibility and create an enabled benchmark."""
        if scheduler.server_args.benchmark_mode is None:
            return None

        if scheduler.ps.pp_size > 1:
            raise ValueError(
                "--benchmark-mode is not supported with pipeline parallelism"
            )
        if scheduler.enable_pdmux:
            raise ValueError("--benchmark-mode is not supported with PD multiplexing")
        if scheduler.enable_overlap_mlx:
            raise ValueError("--benchmark-mode is not supported with MLX overlap")
        if scheduler.dllm_config is not None:
            raise ValueError("--benchmark-mode is not supported with diffusion LLMs")
        if hasattr(scheduler.token_to_kv_pool_allocator, "c4_attn_allocator"):
            raise ValueError(
                "--benchmark-mode is not supported with DeepSeek V4 on NPU"
            )
        if not scheduler.is_generation:
            # Non-generation (embedding/reward) models would leak synthetic
            # prefill outputs to the tokenizer (suppress_output is only honored
            # on the generation streaming path).
            raise ValueError("--benchmark-mode is only supported for generative models")
        if not scheduler.spec_algorithm.is_none():
            # The synthetic decode path is incompatible with speculative
            # decoding, and the synthetic prefill path is not guarded for it.
            raise ValueError(
                "--benchmark-mode is not supported with speculative decoding"
            )
        if scheduler.model_config.is_encoder_decoder:
            raise ValueError(
                "--benchmark-mode is not supported with encoder-decoder models"
            )
        if scheduler.model_config.is_multimodal:
            # Synthetic requests carry no multimodal inputs.
            raise ValueError("--benchmark-mode is not supported with multimodal models")
        if scheduler.enable_lora:
            raise ValueError("--benchmark-mode is not supported with LoRA")
        if scheduler.server_args.load_format == "dummy":
            # Dummy weights produce meaningless benchmark results.
            raise ValueError(
                "--benchmark-mode is not supported with dummy weights "
                "(--load-format dummy)"
            )

        return cls(scheduler)

    @classmethod
    def validate_args(cls, server_args: ServerArgs) -> None:
        """Validate self-benchmark-specific server arguments."""
        if server_args.benchmark_mode is None:
            return

        # Large values can exhaust host memory before the event loop starts.
        for name in (
            "benchmark_cuda_graph_prefill_max_new_token_samples",
            "benchmark_cuda_graph_prefill_max_kv_read_token_samples",
            "benchmark_cuda_graph_prefill_max_batch_size_samples",
            "benchmark_cuda_graph_decode_max_kv_read_token_samples",
            "benchmark_cuda_graph_decode_max_batch_size_samples",
        ):
            value = getattr(server_args, name)
            flag = f"--{name.replace('_', '-')}"
            if value < 1:
                raise ValueError(f"{flag} must be >= 1 when --benchmark-mode is set.")
            if value > cls.MAX_AXIS_SAMPLES:
                raise ValueError(
                    f"{flag} must be <= {cls.MAX_AXIS_SAMPLES} "
                    "when --benchmark-mode is set."
                )

        for name in (
            "benchmark_attention_profile_sample_ratio",
            "benchmark_attention_profile_halton_ratio",
        ):
            value = getattr(server_args, name)
            flag = f"--{name.replace('_', '-')}"
            if not 0 < value <= 1:
                raise ValueError(
                    f"{flag} must be > 0 and <= 1 when --benchmark-mode is set."
                )

        if server_args.benchmark_warmup_iterations < 0:
            raise ValueError(
                "--benchmark-warmup-iterations must be >= 0 when "
                "--benchmark-mode is set."
            )

    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler
        self._decode_batch_builder = SyntheticDecodeBatchBuilder(scheduler)
        self._prefill_cache_builder = SyntheticPrefillCacheBuilder(scheduler)
        self.config = SelfBenchmarkConfig(
            mode=scheduler.server_args.benchmark_mode,
            prefill_sampler=self._create_prefill_sampler(scheduler),
            decode_sampler=self._create_decode_sampler(scheduler),
            warmup_iterations=scheduler.server_args.benchmark_warmup_iterations,
            output_path=scheduler.server_args.benchmark_output_path,
        )
        self.phase = BenchmarkPhase.WARMUP
        self._grid: list[BenchmarkPoint] = []
        self._results: list[BenchmarkPointResult] = []
        self._skipped_points: list[SkippedBenchmarkPoint] = []
        self._current: Optional[BenchmarkPointResult] = None
        self._active_reqs: list[Req] = []
        self._seq = 0
        self._warmup_remaining = max(0, self.config.warmup_iterations)
        self._grid_index = 0
        # Keep output writing keyed to whether THIS rank is a real FPM rank, not
        # to the (possibly benchmark-forced) enable_fpm flag. Otherwise every TP
        # rank forced into FPM for the sweep would write a redundant JSON file.
        # _fpm_is_real_rank is set in metrics_reporter._init_fpm; fall back to
        # enable_fpm for fake schedulers in tests that don't set it.
        self._write_results = bool(
            getattr(
                scheduler,
                "_fpm_is_real_rank",
                getattr(scheduler, "enable_fpm", False),
            )
        )
        # Original per-rank enable_fpm, restored when the sweep finishes so a
        # benchmark-forced rank stops publishing afterwards.
        self._restore_enable_fpm = bool(getattr(scheduler, "enable_fpm", False)) and (
            not bool(getattr(scheduler, "_fpm_benchmark_forced", False))
        )
        self._run_id = self._make_run_id()
        self._identity = self._build_output_identity()
        self._output_path = self._rank_output_path(self.config.output_path)
        if self._write_results:
            self._invalidate_output()
        self._build_grid()
        if self._warmup_remaining == 0:
            self.phase = BenchmarkPhase.SWEEP
        logger.info("Self-benchmark enabled: %s", self.config)

    @property
    def active(self) -> bool:
        return self.phase != BenchmarkPhase.DONE

    def maybe_schedule_next(self) -> None:
        if not self.active:
            return

        # Synthetic requests are owned by normal scheduler/result processing after
        # injection. Record a completed current point as soon as its tracked
        # requests finish, but do not inject more work or advertise readiness
        # until all scheduler-owned state drains.
        if self._current is not None:
            # Disaggregated prefill can mark a synthetic request finished after
            # observe_forward_pass() has already checked it. Re-check here so a
            # point completed by post-forward transfer processing can advance.
            if self._current_point_finished():
                self._save_current_point()
            else:
                return
        if self._has_inflight_work():
            return

        if self.phase == BenchmarkPhase.WARMUP:
            if self._inject_warmup() == 0:
                self._complete_warmup()
            return

        if self._grid_index >= len(self._grid):
            self._finish()
            return

        point = self._grid[self._grid_index]
        extra_keys = None
        if point.point_type == "prefill" and point.prefill_kv_read_tokens > 0:
            extra_keys, failure_reason = self._inject_prefill_seed(point)
            if extra_keys is None:
                logger.warning("Skipping benchmark point with no valid seed: %s", point)
                self._skip_grid_point(point, failure_reason or "seed_injection_failed")
                return

        self._current = BenchmarkPointResult(point=point)
        self._active_reqs = []
        if point.point_type == "prefill":
            injected = self._inject_prefill(point=point, extra_keys=extra_keys)
        else:
            injected = self._inject_synthetic_decode(
                total_kv_read_tokens=point.decode_kv_read_tokens,
                batch_size=point.num_decode_requests,
            )

        if injected == 0:
            logger.warning("Skipping benchmark point with no valid requests: %s", point)
            self._skip_grid_point(point, "request_injection_failed")

    def observe_forward_pass(
        self, batch: ScheduleBatch, fpm: Optional[ForwardPassMetrics]
    ) -> None:
        if not self.active:
            return
        if getattr(batch.forward_mode, "is_prebuilt", lambda: False)():
            return

        point_type = self._scheduled_point_type(batch, fpm)
        if point_type is None:
            return

        if self.phase == BenchmarkPhase.WARMUP:
            self._warmup_remaining -= 1
            if self._warmup_remaining <= 0:
                self._complete_warmup()
            return

        if self._current is None:
            return

        current_type = self._current.point.point_type
        if current_type == "prefill" and point_type == "decode":
            if self._current_point_finished():
                self._save_current_point()
            return
        elif point_type != current_type:
            return

        if fpm is not None:
            self._current.fpms.append(msgspec.to_builtins(fpm))
        if not self._current_point_finished():
            return
        self._save_current_point()

    def _current_point_finished(self) -> bool:
        if not self._active_reqs:
            return True
        return all(req.finished() for req in self._active_reqs)

    def _save_current_point(self) -> None:
        if self._current is None:
            return
        if not self._current.fpms:
            point = self._current.point
            logger.warning("Skipping benchmark point with no metrics: %s", point)
            self._skip_grid_point(point, "no_forward_pass_metrics")
            return
        result = self._current
        self._advance_grid_point("completed")
        self._results.append(result)

    def _skip_grid_point(self, point: BenchmarkPoint, reason: str) -> None:
        self._advance_grid_point(f"skipped:{reason}")
        self._skipped_points.append(SkippedBenchmarkPoint(point=point, reason=reason))

    def _advance_grid_point(self, outcome: str) -> None:
        self._synchronize_rank_state(outcome)
        self._current = None
        self._active_reqs = []
        self._grid_index += 1

    def _complete_warmup(self) -> None:
        self._synchronize_rank_state("warmup_complete")
        self.phase = BenchmarkPhase.SWEEP
        self._active_reqs = []

    def _synchronize_rank_state(self, outcome: str) -> None:
        world_group = getattr(self.scheduler, "world_group", None)
        if world_group is None:
            return

        local_state = (self.phase.value, self._grid_index, outcome)
        rank_states = world_group.all_gather_object(local_state)
        if any(rank_state != local_state for rank_state in rank_states):
            raise RuntimeError(
                "Self-benchmark ranks diverged before state transition: "
                f"{rank_states}"
            )

    @staticmethod
    def _create_prefill_sampler(scheduler: Scheduler) -> BenchmarkSampler:
        server_args = scheduler.server_args
        if server_args.benchmark_prefill_sampler == "attention_profile":
            return AttentionProfilePrefillSampler(
                scheduler,
                sample_ratio=server_args.benchmark_attention_profile_sample_ratio,
                halton_ratio=server_args.benchmark_attention_profile_halton_ratio,
            )
        return CudaGraphPrefillSampler(
            scheduler,
            max_new_token_samples=(
                server_args.benchmark_cuda_graph_prefill_max_new_token_samples
            ),
            max_kv_read_token_samples=(
                server_args.benchmark_cuda_graph_prefill_max_kv_read_token_samples
            ),
            max_batch_size_samples=(
                server_args.benchmark_cuda_graph_prefill_max_batch_size_samples
            ),
        )

    @staticmethod
    def _create_decode_sampler(scheduler: Scheduler) -> BenchmarkSampler:
        server_args = scheduler.server_args
        return CudaGraphDecodeSampler(
            scheduler,
            max_kv_read_token_samples=(
                server_args.benchmark_cuda_graph_decode_max_kv_read_token_samples
            ),
            max_batch_size_samples=(
                server_args.benchmark_cuda_graph_decode_max_batch_size_samples
            ),
        )

    def _build_grid(self) -> None:
        mode = self.config.mode
        disaggregation_mode = self.scheduler.disaggregation_mode

        if disaggregation_mode == DisaggregationMode.PREFILL:
            if self._supports_prefill_points() and mode in ("prefill", "agg"):
                self._build_prefill_grid()
            else:
                logger.warning(
                    "Skipping decode self-benchmark grid on disaggregated prefill worker"
                )
            self._log_grid_summary()
            return

        if disaggregation_mode == DisaggregationMode.DECODE:
            if self._supports_decode_points() and mode in ("decode", "agg"):
                self._build_decode_grid()
            else:
                logger.warning(
                    "Skipping prefill self-benchmark grid on disaggregated decode worker"
                )
            self._log_grid_summary()
            return

        if mode in ("prefill", "agg"):
            self._build_prefill_grid()
        if mode in ("decode", "agg"):
            self._build_decode_grid()
        self._log_grid_summary()

    def _log_grid_summary(self) -> None:
        phase_summaries = []
        if self.config.mode in ("prefill", "agg") and self._supports_prefill_points():
            prefill_points = sum(point.point_type == "prefill" for point in self._grid)
            phase_summaries.append(
                f"prefill={prefill_points} via "
                f"{type(self.config.prefill_sampler).__name__}"
            )
        if self.config.mode in ("decode", "agg") and self._supports_decode_points():
            decode_points = sum(point.point_type == "decode" for point in self._grid)
            phase_summaries.append(
                f"decode={decode_points} via "
                f"{type(self.config.decode_sampler).__name__}"
            )
        details = ", ".join(phase_summaries) or "no compatible phases"
        logger.info(
            "Self-benchmark selected %d point(s) to sample (%s)",
            len(self._grid),
            details,
        )

    def _supports_prefill_points(self) -> bool:
        return self.scheduler.disaggregation_mode != DisaggregationMode.DECODE

    def _supports_decode_points(self) -> bool:
        return self.scheduler.disaggregation_mode != DisaggregationMode.PREFILL

    def _build_prefill_grid(self) -> None:
        self._grid.extend(self.config.prefill_sampler.sample())

    def _build_decode_grid(self) -> None:
        self._grid.extend(self.config.decode_sampler.sample())

    def _max_prefill_isl(self) -> int:
        return max(
            0,
            min(
                self._max_valid_input_len(),
                self._max_prefill_forward_tokens(),
                self.scheduler.max_total_num_tokens - 2,
            ),
        )

    def _max_valid_input_len(self) -> int:
        # validate_input_length rejects requests with len >= max_req_input_len.
        return max(0, self.scheduler.max_req_input_len - 1)

    def _max_prefill_forward_tokens(self) -> int:
        # max_total_num_tokens is KV capacity, not transient forward/logits
        # headroom. Keep optional startup benchmarking within the scheduler's
        # normal prefill-forward token budget.
        return max(0, getattr(self.scheduler, "max_prefill_tokens", 0))

    def _max_decode_context_len(self) -> int:
        page_size = max(1, self.scheduler.page_size)
        max_total_budget = self.scheduler.max_total_num_tokens - page_size - 2
        max_total_for_one_decode = (max_total_budget // page_size) * page_size
        max_req_for_one_decode = self.scheduler.max_req_len - 2
        return max(
            0,
            min(
                self._max_valid_input_len(),
                max_req_for_one_decode,
                max_total_for_one_decode,
            ),
        )

    def _max_decode_forward_batch_size(self) -> int:
        """Return the configured decode-forward batch ceiling.

        KV capacity and request slots do not account for transient full-vocabulary
        logits. The decode graph limit is SGLang's existing memory-tuned forward
        ceiling; keeping startup diagnostics within it avoids eager-only batches
        whose logits can exceed the remaining device headroom.
        """
        max_bs = self.scheduler.server_args.cuda_graph_config.decode.max_bs
        if max_bs is None:
            raise RuntimeError(
                "Decode CUDA graph max batch size must be resolved before "
                "self-benchmark initialization"
            )
        return max(1, int(max_bs))

    def _inject_warmup(self) -> int:
        if self._supports_decode_points() and self._should_use_decode_warmup():
            return self._inject_synthetic_decode(
                total_kv_read_tokens=min(256, self._max_decode_context_len()),
                batch_size=1,
            )
        if self._supports_prefill_points() and self.config.mode in ("prefill", "agg"):
            return self._inject_prefill(
                point=BenchmarkPoint(
                    point_type="prefill",
                    num_prefill_requests=1,
                    prefill_new_kv_tokens=min(256, self._max_prefill_isl()),
                )
            )
        return 0

    def _should_use_decode_warmup(self) -> bool:
        return self.config.mode == "decode" or (
            self.config.mode == "agg"
            and self.scheduler.disaggregation_mode == DisaggregationMode.DECODE
        )

    def _inject_prefill(
        self, point: BenchmarkPoint, extra_keys: Optional[list[str]] = None
    ) -> int:
        # Chunked prefill requests need a decode step to reach the normal request
        # finished/release path. The benchmark still records only prefill FPMs.
        try:
            new_lengths = _balanced_partition(
                point.prefill_new_kv_tokens,
                point.num_prefill_requests,
                minimum_units=1,
            )
            read_lengths = self._prefill_kv_read_lengths(point)
        except ValueError:
            return 0
        return self._inject_requests(
            prompt_lens=[
                new_tokens + kv_read_tokens
                for new_tokens, kv_read_tokens in zip(new_lengths, read_lengths)
            ],
            max_tokens=1,
            extra_keys=extra_keys,
            track_active=True,
        )

    def _inject_prefill_seed(
        self, point: BenchmarkPoint
    ) -> tuple[Optional[list[str]], Optional[str]]:
        if point.prefill_kv_read_tokens <= 0:
            return None, "seed_injection_failed"
        try:
            read_lengths = self._prefill_kv_read_lengths(point)
        except ValueError:
            return None, "seed_injection_failed"
        extra_keys = [
            self._seed_extra_key(index) for index in range(point.num_prefill_requests)
        ]
        seed_reqs = [
            self._new_synthetic_req(
                prompt_len=read_length,
                max_tokens=0,
                extra_key=extra_key,
            )
            for read_length, extra_key in zip(read_lengths, extra_keys)
        ]
        for req in seed_reqs:
            req.skip_radix_cache_insert = False
        injected = self._prefill_cache_builder.seed(seed_reqs, read_lengths)
        if injected != point.num_prefill_requests:
            return None, "seed_injection_failed"

        expected_read_lengths = self._prefill_kv_read_lengths(point)
        new_lengths = _balanced_partition(
            point.prefill_new_kv_tokens,
            point.num_prefill_requests,
            minimum_units=1,
        )
        measured_prompt_lengths = [
            new_tokens + kv_read_tokens
            for new_tokens, kv_read_tokens in zip(new_lengths, expected_read_lengths)
        ]
        actual_read_lengths = [
            self._cached_kv_read_tokens(prompt_len, extra_key)
            for prompt_len, extra_key in zip(measured_prompt_lengths, extra_keys)
        ]
        if actual_read_lengths != expected_read_lengths:
            logger.warning(
                "Skipping benchmark point after seed cache validation failed: "
                "point=%s expected_kv_read_tokens=%s actual_kv_read_tokens=%s",
                point,
                expected_read_lengths,
                actual_read_lengths,
            )
            return None, "seed_cache_validation_failed"
        return extra_keys, None

    def _prefill_kv_read_lengths(self, point: BenchmarkPoint) -> list[int]:
        if point.prefill_kv_read_tokens == 0:
            return [0] * point.num_prefill_requests
        return _balanced_partition(
            point.prefill_kv_read_tokens,
            point.num_prefill_requests,
            unit=max(1, self.scheduler.page_size),
            minimum_units=1,
        )

    def _inject_synthetic_decode(
        self, total_kv_read_tokens: int, batch_size: int
    ) -> int:
        if not self._synthetic_decode_supported():
            return 0

        max_context = self._max_decode_context_len()
        if max_context < 1:
            return 0
        batch_size = max(1, batch_size)
        try:
            context_lengths = _balanced_partition(
                total_kv_read_tokens, batch_size, minimum_units=1
            )
        except ValueError:
            return 0
        if any(length > max_context for length in context_lengths):
            return 0

        if not self.scheduler.running_batch.is_empty():
            return 0

        reqs = []
        for context_length in context_lengths:
            req = self._new_synthetic_req(prompt_len=context_length, max_tokens=2)
            self.scheduler.init_req_max_new_tokens(req)
            if req.sampling_params.max_new_tokens < 2:
                logger.warning(
                    "Skipping decode benchmark request after max_new_tokens clamp: "
                    "rid=%s context_length=%d max_new_tokens=%d",
                    req.rid,
                    context_length,
                    req.sampling_params.max_new_tokens,
                )
                return 0
            error_msg = validate_input_length(
                req,
                self.scheduler.max_req_input_len,
                self.scheduler.server_args.allow_auto_truncate,
            )
            if error_msg:
                logger.warning("Skipping invalid benchmark request: %s", error_msg)
                return 0
            req.skip_radix_cache_insert = True
            # Model the normal post-prefill boundary: prefill has produced one
            # output token, but decode has not yet allocated KV for that token.
            req.output_ids.append(SELF_BENCHMARK_DUMMY_TOKEN_ID)
            req.fill_ids = req.origin_input_ids + req.output_ids
            req.kv_committed_len = context_length
            req.kv_allocated_len = context_length
            req.already_computed = context_length
            reqs.append(req)

        if not reqs:
            return 0

        try:
            batch = self._decode_batch_builder.build(reqs, context_lengths)
        except Exception:
            # A rank-local skip would let successful peers publish running_batch
            # and enter model collectives alone. Clean up what we can, then let the
            # scheduler wrapper fail startup and tear down every rank.
            try:
                self._decode_batch_builder.cleanup(reqs)
            except Exception:
                logger.exception("Failed to clean up a synthetic decode batch")
            raise

        self.scheduler.running_batch = batch
        self._active_reqs = reqs
        return len(reqs)

    def _inject_requests(
        self,
        prompt_lens: list[int],
        max_tokens: int,
        extra_keys: Optional[list[Optional[str]]] = None,
        track_active: bool = True,
    ) -> int:
        max_prompt_len = self._max_valid_input_len()
        if max_prompt_len < 1:
            return 0
        if extra_keys is None:
            extra_keys = [None] * len(prompt_lens)
        if len(extra_keys) != len(prompt_lens):
            raise ValueError("extra_keys must match prompt_lens")

        reqs: list[Req] = []
        for prompt_len, extra_key in zip(prompt_lens, extra_keys):
            if prompt_len < 1 or prompt_len > max_prompt_len:
                return 0
            req = self._new_synthetic_req(
                prompt_len=prompt_len,
                max_tokens=max_tokens,
                extra_key=extra_key,
            )
            self.scheduler.init_req_max_new_tokens(req)
            if max_tokens > 0 and req.sampling_params.max_new_tokens < max_tokens:
                logger.warning(
                    "Skipping benchmark request after max_new_tokens clamp: "
                    "rid=%s requested=%d actual=%d",
                    req.rid,
                    max_tokens,
                    req.sampling_params.max_new_tokens,
                )
                return 0
            error_msg = validate_input_length(
                req,
                self.scheduler.max_req_input_len,
                self.scheduler.server_args.allow_auto_truncate,
            )
            if error_msg:
                logger.warning("Skipping invalid benchmark request: %s", error_msg)
                return 0
            # Synthetic requests use FAKE_BOOTSTRAP_HOST to avoid real disagg
            # transfer, which makes Req default to skipping cache insert. Chunked
            # prefill still needs unfinished-request cache bookkeeping so that
            # prefix_indices advance between chunks.
            req.skip_radix_cache_insert = False
            reqs.append(req)

        for req in reqs:
            self.scheduler._add_request_to_queue(req)
            if track_active:
                self._active_reqs.append(req)
        return len(reqs)

    def _new_synthetic_req(
        self, prompt_len: int, max_tokens: int, extra_key: Optional[str] = None
    ) -> Req:
        rid = f"{SELF_BENCHMARK_REQ_PREFIX}{self._seq}"
        self._seq += 1
        req = Req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=array("q", [SELF_BENCHMARK_DUMMY_TOKEN_ID] * prompt_len),
            sampling_params=SamplingParams(
                max_new_tokens=max_tokens,
                stop=[],
                stop_regex=[],
                temperature=0.0,
                ignore_eos=True,
            ),
            return_logprob=False,
            top_logprobs_num=0,
            token_ids_logprob=[],
            stream=False,
            eos_token_ids=self.scheduler.model_config.hf_eos_token_id,
            bootstrap_host=FAKE_BOOTSTRAP_HOST,
            bootstrap_port=self.scheduler.server_args.disaggregation_bootstrap_port,
            bootstrap_room=self._seq,
            disagg_mode=self.scheduler.disaggregation_mode,
            vocab_size=self.scheduler.model_config.vocab_size,
            metrics_collector=None,
            extra_key=extra_key or rid,
        )
        # Synthetic requests bypass Scheduler.handle_generate_request, which
        # disables input logprob computation when return_logprob is false.
        req.logprob_start_len = -1
        req.tokenizer = self.scheduler.tokenizer
        req.suppress_output = True
        return req

    def _cached_kv_read_tokens(self, prompt_len: int, extra_key: str) -> int:
        if envs.SGLANG_RADIX_FORCE_MISS.get():
            return 0
        if getattr(self.scheduler.tree_cache, "disable", True):
            return 0
        token_ids = array("q", [SELF_BENCHMARK_DUMMY_TOKEN_ID] * prompt_len)
        max_prefix_len = max(prompt_len - 1, 0)
        match_result = self.scheduler.tree_cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(
                    token_ids=token_ids[:max_prefix_len],
                    extra_key=extra_key,
                )
            )
        )
        return len(match_result.device_indices)

    def _seed_extra_key(self, request_index: int) -> str:
        return f"{SELF_BENCHMARK_REQ_PREFIX}kv_seed_{self._grid_index}_{request_index}"

    def _synthetic_decode_supported(self) -> bool:
        if not self.scheduler.is_generation:
            return False
        if self.scheduler.model_config.is_encoder_decoder:
            logger.warning(
                "Synthetic decode self-benchmark does not support encoder-decoder models"
            )
            return False
        if not self.scheduler.spec_algorithm.is_none():
            logger.warning(
                "Synthetic decode self-benchmark does not support speculative decoding"
            )
            return False
        return True

    def _has_inflight_work(self) -> bool:
        result_queue = getattr(self.scheduler, "result_queue", None)
        if result_queue:
            return True
        if getattr(self.scheduler, "chunked_req", None) is not None:
            return True
        if getattr(self.scheduler, "waiting_queue", None):
            return True
        # Requests waiting on grammar compilation are not yet in waiting_queue.
        grammar_manager = getattr(self.scheduler, "grammar_manager", None)
        if grammar_manager is not None and getattr(
            grammar_manager, "grammar_queue", None
        ):
            return True
        for queue_name in (
            "disagg_prefill_bootstrap_queue",
            "disagg_prefill_inflight_queue",
            "disagg_decode_prealloc_queue",
            "disagg_decode_transfer_queue",
        ):
            queue_owner = getattr(self.scheduler, queue_name, None)
            if queue_owner is None:
                continue
            if isinstance(queue_owner, list):
                if queue_owner:
                    return True
                continue
            queue = getattr(queue_owner, "queue", None)
            if queue:
                return True
            # The decode prealloc queue also holds retracted and not-yet-resolved
            # requests outside its main `queue`.
            if getattr(queue_owner, "retracted_queue", None):
                return True
            if getattr(queue_owner, "pending_reqs", None):
                return True
        running = getattr(self.scheduler, "running_batch", None)
        if running is not None and not running.is_empty():
            return True
        return False

    def _scheduled_point_type(
        self, batch: ScheduleBatch, fpm: Optional[ForwardPassMetrics]
    ) -> Optional[str]:
        if fpm is not None:
            scheduled = fpm.scheduled_requests
            if scheduled.num_decode_requests > 0:
                return "decode"
            if scheduled.num_prefill_requests > 0:
                return "prefill"
            return None
        if batch.forward_mode.is_decode():
            return "decode"
        if batch.forward_mode.is_extend():
            return "prefill"
        return None

    def _finish(self) -> None:
        if self.phase == BenchmarkPhase.DONE:
            return
        if self._write_results:
            self._write_output()
        self.phase = BenchmarkPhase.DONE
        self._restore_fpm_state()
        on_finish = getattr(self.scheduler, "on_self_benchmark_finished", None)
        if on_finish is not None:
            on_finish()
        logger.info("Self-benchmark completed")

    def _restore_fpm_state(self) -> None:
        """Restore FPM to its prior per-rank state after the sweep.

        FPM was turned on for every rank for the sweep's duration (so each rank
        advances WARMUP->SWEEP->DONE in lockstep). On ranks where FPM was
        benchmark-forced, tear the forced publisher/timer down and disable FPM;
        on the real FPM rank, leave production publishing intact.
        """
        reporter = getattr(self.scheduler, "metrics_reporter", None)
        # Shut down the forced publisher BEFORE flipping enable_fpm: the forced
        # teardown does not depend on enable_fpm, but flipping it first would
        # leave the publisher thread running on benchmark-forced ranks.
        if reporter is not None and hasattr(reporter, "shutdown_benchmark_forced_fpm"):
            reporter.shutdown_benchmark_forced_fpm()
        if hasattr(self.scheduler, "enable_fpm"):
            self.scheduler.enable_fpm = self._restore_enable_fpm

    def _write_output(self) -> None:
        expected_points = len(self._grid)
        completed_points = len(self._results)
        skipped_count = len(self._skipped_points)
        output = {
            "schema_version": 2,
            "scope": "local_diagnostics",
            "status": "complete",
            "valid": completed_points == expected_points and skipped_count == 0,
            "run_id": self._run_id,
            "completed_at_unix": time.time(),
            "identity": self._identity,
            "output_path": self._output_path,
            "config": {
                "mode": self.config.mode,
                "prefill_sampler": type(self.config.prefill_sampler).__name__,
                "decode_sampler": type(self.config.decode_sampler).__name__,
                "warmup_iterations": self.config.warmup_iterations,
                "output_path": self.config.output_path,
            },
            "limits": {
                "max_num_scheduled_tokens": getattr(
                    self.scheduler, "max_prefill_tokens", None
                ),
                "max_num_running_reqs": getattr(
                    self.scheduler, "max_running_requests", None
                ),
                "max_model_len": getattr(self.scheduler, "max_req_len", None),
                "block_size": getattr(self.scheduler, "page_size", None),
                "num_gpu_blocks": getattr(self.scheduler, "max_total_num_tokens", None),
                "max_decode_forward_batch_size": (
                    self._max_decode_forward_batch_size()
                ),
            },
            "coverage": {
                "expected_points": expected_points,
                "completed_points": completed_points,
                "skipped_points": skipped_count,
            },
            "results": [
                {"point": asdict(result.point), "fpms": result.fpms}
                for result in self._results
            ],
            "skipped_points": [
                asdict(skipped_point) for skipped_point in self._skipped_points
            ],
        }
        self._atomic_write_json(self._output_path, output)
        logger.info(
            "Self-benchmark results written to %s (%d/%d point(s), %d skipped)",
            self._output_path,
            completed_points,
            expected_points,
            skipped_count,
        )

    def _invalidate_output(self) -> None:
        output_dir = os.path.dirname(self._output_path) or "."
        os.makedirs(output_dir, exist_ok=True)
        try:
            os.unlink(self._output_path)
        except FileNotFoundError:
            pass
        output = {
            "schema_version": 2,
            "scope": "local_diagnostics",
            "status": "running",
            "valid": False,
            "run_id": self._run_id,
            "started_at_unix": time.time(),
            "identity": self._identity,
            "output_path": self._output_path,
            "message": "Self-benchmark is running; previous results are invalid.",
        }
        self._atomic_write_json(self._output_path, output)

    def _atomic_write_json(self, output_path: str, output: dict) -> None:
        output_dir = os.path.dirname(output_path) or "."
        os.makedirs(output_dir, exist_ok=True)
        basename = os.path.basename(output_path)
        fd, tmp = tempfile.mkstemp(
            prefix=f".{basename}.{os.getpid()}.",
            suffix=".tmp",
            dir=output_dir,
            text=True,
        )
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(output, f, indent=2)
                f.write("\n")
            os.replace(tmp, output_path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _make_run_id(self) -> str:
        return getattr(self.scheduler, "instance_id", None) or uuid.uuid4().hex[:12]

    def _build_output_identity(self) -> dict:
        server_args = self.scheduler.server_args
        ps = self.scheduler.ps
        return {
            "model_path": getattr(server_args, "model_path", None),
            "served_model_name": getattr(server_args, "served_model_name", None),
            "benchmark_mode": self.config.mode,
            "disaggregation_mode": self._role_name(),
            "node_rank": getattr(server_args, "node_rank", None),
            "nnodes": getattr(server_args, "nnodes", None),
            "dp_rank": self._rank_value("dp_rank", default=0),
            "dp_size": getattr(ps, "dp_size", None),
            "tp_rank": self._rank_value("tp_rank", default=0),
            "tp_size": getattr(ps, "tp_size", None),
            "attn_tp_rank": self._rank_value("attn_tp_rank", default=0),
            "attn_tp_size": getattr(ps, "attn_tp_size", None),
            "attn_cp_rank": self._rank_value("attn_cp_rank", default=0),
            "attn_cp_size": getattr(ps, "attn_cp_size", None),
            "pid": os.getpid(),
        }

    def _rank_output_path(self, base_path: str) -> str:
        # The consumer addresses rank files by DP rank only: dp_rank 0 writes the
        # caller-assigned base path, dp_rank N writes the "_dpN" sibling. We keep
        # the filename to exactly that contract and carry the full
        # role/rank/run identity inside the file (see _build_output_identity), so
        # a consumer validates provenance from contents rather than parsing a
        # brittle path suffix. Co-located workers (e.g. disagg prefill/decode)
        # are kept distinct by the caller assigning a unique base path per
        # worker, not by namespacing the filename here.
        dp_rank = self._rank_value("dp_rank", default=0)
        if dp_rank == 0:
            return base_path
        stem, ext = os.path.splitext(base_path)
        return f"{stem}_dp{dp_rank}{ext}"

    def _role_name(self) -> str:
        role = getattr(self.scheduler, "disaggregation_mode", DisaggregationMode.NULL)
        return str(getattr(role, "value", role))

    def _rank_value(self, name: str, *, default: int) -> int:
        value = getattr(self.scheduler.ps, name, default)
        return default if value is None else value
