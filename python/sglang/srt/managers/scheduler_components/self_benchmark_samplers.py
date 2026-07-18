from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

from sglang.srt.model_executor.cuda_graph_config import Backend

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler


# ---------------------------------------------------------------------------
# Point models and sampler interface
# Defines the point schemas and the contract implemented by every sampler.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkPoint:
    """One aggregate forward-pass shape.

    Prefill token counts are sums across ``num_prefill_requests``. Decode KV
    tokens are sums across ``num_decode_requests``. This matches the aggregate
    shape reported by ForwardPassMetrics.
    """

    point_type: str
    num_prefill_requests: int = 0
    prefill_new_kv_tokens: int = 0
    prefill_kv_read_tokens: int = 0
    num_decode_requests: int = 0
    decode_kv_read_tokens: int = 0


@dataclass(frozen=True, order=True)
class PrefillCandidate:
    """One per-request prefill shape before conversion to aggregate totals."""

    batch_size: int
    new_tokens_per_request: int
    kv_read_tokens_per_request: int


class BenchmarkSampler(ABC):
    """Interface for deterministic self-benchmark point generation."""

    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler

    @abstractmethod
    def sample(self) -> list[BenchmarkPoint]:
        """Return feasible points in deterministic execution order."""


# ---------------------------------------------------------------------------
# Shared sampling helpers
# Builds deterministic axes and partitions aggregate token totals across requests.
# ---------------------------------------------------------------------------


def _balanced_partition(
    total: int,
    count: int,
    *,
    unit: int = 1,
    minimum_units: int = 0,
) -> list[int]:
    """Split an exact aggregate as evenly as possible."""
    if count < 1:
        raise ValueError("count must be positive")
    if unit < 1:
        raise ValueError("unit must be positive")
    if total < 0 or total % unit != 0:
        raise ValueError("total must be a non-negative multiple of unit")

    total_units = total // unit
    required_units = count * minimum_units
    if total_units < required_units:
        raise ValueError("total is too small for the requested minimum")

    quotient, remainder = divmod(total_units - required_units, count)
    return [
        (minimum_units + quotient + int(index < remainder)) * unit
        for index in range(count)
    ]


def _powers_of_two_up_to(limit: int) -> list[int]:
    values: list[int] = []
    value = 1
    while value <= limit:
        values.append(value)
        value *= 2
    return values


def _uniformly_limit_axis(
    values: Sequence[int],
    max_samples: int,
    *,
    mandatory: Sequence[int] = (),
) -> list[int]:
    """Limit optional points while always retaining mandatory points.

    Mandatory points do not consume ``max_samples``. This keeps the complete
    eager tail even when the in-graph axis is capped.
    """
    unique = sorted(set(values))
    mandatory_set = set(mandatory) & set(unique)
    optional = [value for value in unique if value not in mandatory_set]
    if len(optional) > max_samples:
        if max_samples == 1:
            optional = [optional[-1]]
        else:
            last_index = len(optional) - 1
            intervals = max_samples - 1
            optional = [
                optional[(sample * last_index + intervals // 2) // intervals]
                for sample in range(max_samples)
            ]
    return sorted(set(optional) | mandatory_set)


def _cudagraph_axis_points(capture_sizes: Sequence[int], limit: int) -> list[int]:
    """Copy Dynamo's ``{C, C+1}`` graph boundaries and geometric eager tail."""
    if limit < 1:
        return []

    configured = sorted({int(size) for size in capture_sizes if int(size) >= 1})
    if not configured:
        return sorted(set(_powers_of_two_up_to(limit) + [limit]))

    points: set[int] = set()
    for capture_size in configured:
        if capture_size > limit:
            continue
        points.add(capture_size)
        if capture_size < limit:
            points.add(capture_size + 1)

    if configured[-1] <= limit:
        value = configured[-1] * 2
        while value < limit:
            points.add(value)
            value *= 2
    points.add(limit)
    return sorted(points)


# ---------------------------------------------------------------------------
# Runtime feasibility helpers
# Turns scheduler limits and CUDA-graph settings into reusable validity checks.
# ---------------------------------------------------------------------------


class _SchedulerLimits:
    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler
        self.page_size = max(1, int(scheduler.page_size))
        self.max_running_requests = max(
            1, int(getattr(scheduler, "max_running_requests", 1))
        )
        self.max_total_tokens = max(
            1, int(getattr(scheduler, "max_total_num_tokens", 1))
        )
        self.max_prefill_tokens = max(
            0, int(getattr(scheduler, "max_prefill_tokens", 0))
        )
        max_req_input_len = int(getattr(scheduler, "max_req_input_len", 1))
        max_req_len = int(getattr(scheduler, "max_req_len", 1))
        self.max_prefill_input_len = max(
            0,
            min(
                max_req_input_len - 1,
                max_req_len - 1,
            ),
        )
        self.max_decode_context_len = max(
            0,
            min(
                max_req_input_len - 1,
                max_req_len - 2,
            ),
        )

    def prefill_feasible(
        self, batch_size: int, new_tokens: int, kv_read_tokens: int
    ) -> bool:
        if (
            batch_size < 1
            or batch_size > self.max_running_requests
            or new_tokens < batch_size
            or new_tokens > self.max_prefill_tokens
            or kv_read_tokens < 0
        ):
            return False
        try:
            new_lengths = _balanced_partition(new_tokens, batch_size, minimum_units=1)
            read_lengths = (
                [0] * batch_size
                if kv_read_tokens == 0
                else _balanced_partition(
                    kv_read_tokens,
                    batch_size,
                    unit=self.page_size,
                    minimum_units=1,
                )
            )
        except ValueError:
            return False

        prompt_lengths = [
            new_length + read_length
            for new_length, read_length in zip(new_lengths, read_lengths)
        ]
        if any(length > self.max_prefill_input_len for length in prompt_lengths):
            return False

        # Include one output-token slot per request. The live injection path is
        # authoritative and may still reject a backend-specific edge case.
        required_tokens = sum(
            _round_up(length + 1, self.page_size) for length in prompt_lengths
        )
        return required_tokens <= self.max_total_tokens

    def decode_feasible(self, batch_size: int, total_kv_read_tokens: int) -> bool:
        if (
            batch_size < 1
            or batch_size > self.max_decode_batch_size
            or total_kv_read_tokens < batch_size
        ):
            return False
        try:
            context_lengths = _balanced_partition(
                total_kv_read_tokens, batch_size, minimum_units=1
            )
        except ValueError:
            return False
        if any(length > self.max_decode_context_len for length in context_lengths):
            return False
        required_tokens = sum(
            _round_up(length, self.page_size) + self.page_size
            for length in context_lengths
        )
        return required_tokens <= self.max_total_tokens

    @property
    def max_decode_batch_size(self) -> int:
        max_bs = self.scheduler.server_args.cuda_graph_config.decode.max_bs
        if max_bs is None:
            raise RuntimeError(
                "Decode CUDA graph max batch size must be resolved before "
                "self-benchmark initialization"
            )
        return min(self.max_running_requests, max(1, int(max_bs)))


def _round_up(value: int, unit: int) -> int:
    return (value + unit - 1) // unit * unit


def _phase_capture_sizes(scheduler: Scheduler, phase: str) -> list[int]:
    phase_config = getattr(scheduler.server_args.cuda_graph_config, phase)
    if getattr(phase_config, "backend", Backend.DISABLED) == Backend.DISABLED:
        return []
    return sorted({int(size) for size in (phase_config.bs or []) if int(size) > 0})


# ---------------------------------------------------------------------------
# CUDA-graph samplers
# Generates feasible prefill and decode points around graph boundaries and eager sizes.
# ---------------------------------------------------------------------------


class CudaGraphPrefillSampler(BenchmarkSampler):
    def __init__(
        self,
        scheduler: Scheduler,
        *,
        max_new_token_samples: int,
        max_kv_read_token_samples: int,
        max_batch_size_samples: int,
    ):
        super().__init__(scheduler)
        self.max_new_token_samples = max_new_token_samples
        self.max_kv_read_token_samples = max_kv_read_token_samples
        self.max_batch_size_samples = max_batch_size_samples
        self.limits = _SchedulerLimits(scheduler)

    def sample(self) -> list[BenchmarkPoint]:
        limit = self.limits.max_prefill_tokens
        if limit < 1:
            return []
        captures = _phase_capture_sizes(self.scheduler, "prefill")
        axis = _cudagraph_axis_points(captures, limit)
        max_capture = max(captures, default=0)
        mandatory = [value for value in axis if value > max_capture]
        new_token_points = _uniformly_limit_axis(
            axis,
            self.max_new_token_samples,
            mandatory=mandatory,
        )

        points: list[BenchmarkPoint] = []
        for new_tokens in new_token_points:
            for batch_size in self._batch_sizes(new_tokens):
                for kv_read_tokens in self._kv_read_points(new_tokens, batch_size):
                    if self.limits.prefill_feasible(
                        batch_size, new_tokens, kv_read_tokens
                    ):
                        points.append(
                            BenchmarkPoint(
                                point_type="prefill",
                                num_prefill_requests=batch_size,
                                prefill_new_kv_tokens=new_tokens,
                                prefill_kv_read_tokens=kv_read_tokens,
                            )
                        )
        return points

    def _batch_sizes(self, new_tokens: int) -> list[int]:
        """Return log-spaced legal presets, retaining both batch endpoints."""
        max_batch = min(
            new_tokens,
            self.limits.max_running_requests,
            self.limits.max_prefill_tokens,
        )
        legal = [
            batch_size
            for batch_size in range(1, max_batch + 1)
            if self.limits.prefill_feasible(batch_size, new_tokens, 0)
        ]
        if not legal:
            return []
        legal_set = set(legal)
        presets = [
            value for value in _powers_of_two_up_to(legal[-1]) if value in legal_set
        ]
        presets.append(legal[-1])
        return _uniformly_limit_axis(presets, self.max_batch_size_samples)

    def _kv_read_points(self, new_tokens: int, batch_size: int) -> list[int]:
        if getattr(self.scheduler.tree_cache, "disable", True):
            return [0]
        max_tokens = self._max_kv_read_tokens(new_tokens, batch_size)
        max_blocks = max_tokens // self.limits.page_size
        if max_blocks < batch_size:
            return [0]
        block_points = [0, batch_size]
        block_points.extend(
            value for value in _powers_of_two_up_to(max_blocks) if value >= batch_size
        )
        block_points.append(max_blocks)
        token_points = [
            blocks * self.limits.page_size for blocks in sorted(set(block_points))
        ]
        return _uniformly_limit_axis(token_points, self.max_kv_read_token_samples)

    def _max_kv_read_tokens(self, new_tokens: int, batch_size: int) -> int:
        try:
            new_lengths = _balanced_partition(new_tokens, batch_size, minimum_units=1)
        except ValueError:
            return 0
        max_blocks = sum(
            max(0, self.limits.max_prefill_input_len - length) // self.limits.page_size
            for length in new_lengths
        )
        low = batch_size
        high = max_blocks
        best = 0
        while low <= high:
            mid = (low + high) // 2
            total = mid * self.limits.page_size
            if self.limits.prefill_feasible(batch_size, new_tokens, total):
                best = total
                low = mid + 1
            else:
                high = mid - 1
        return best


class CudaGraphDecodeSampler(BenchmarkSampler):
    def __init__(
        self,
        scheduler: Scheduler,
        *,
        max_kv_read_token_samples: int,
        max_batch_size_samples: int,
    ):
        super().__init__(scheduler)
        self.max_kv_read_token_samples = max_kv_read_token_samples
        self.max_batch_size_samples = max_batch_size_samples
        self.limits = _SchedulerLimits(scheduler)

    def sample(self) -> list[BenchmarkPoint]:
        feasible_max_batch = self._feasible_max_batch_size()
        if feasible_max_batch < 1:
            return []
        captures = _phase_capture_sizes(self.scheduler, "decode")
        axis = _cudagraph_axis_points(captures, feasible_max_batch)
        max_capture = max(captures, default=0)
        mandatory = [value for value in axis if value > max_capture]
        batch_sizes = _uniformly_limit_axis(
            axis,
            self.max_batch_size_samples,
            mandatory=mandatory,
        )

        points: list[BenchmarkPoint] = []
        for batch_size in batch_sizes:
            kv_read_points = _uniformly_limit_axis(
                self._kv_read_points(batch_size),
                self.max_kv_read_token_samples,
            )
            for total_kv_read_tokens in kv_read_points:
                if self.limits.decode_feasible(batch_size, total_kv_read_tokens):
                    points.append(
                        BenchmarkPoint(
                            point_type="decode",
                            num_decode_requests=batch_size,
                            decode_kv_read_tokens=total_kv_read_tokens,
                        )
                    )
        return points

    def _feasible_max_batch_size(self) -> int:
        return max(
            (
                batch_size
                for batch_size in range(1, self.limits.max_decode_batch_size + 1)
                if self.limits.decode_feasible(batch_size, batch_size)
            ),
            default=0,
        )

    def _kv_read_points(self, batch_size: int) -> list[int]:
        max_tokens = self._max_kv_read_tokens(batch_size)
        if max_tokens < batch_size:
            return []
        points = [batch_size]
        points.extend(
            value for value in _powers_of_two_up_to(max_tokens) if value >= batch_size
        )
        points.append(max_tokens)
        return sorted(set(points))

    def _max_kv_read_tokens(self, batch_size: int) -> int:
        low = batch_size
        high = batch_size * self.limits.max_decode_context_len
        best = 0
        while low <= high:
            mid = (low + high) // 2
            if self.limits.decode_feasible(batch_size, mid):
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        return best


# ---------------------------------------------------------------------------
# Sparsification
# Selects a deterministic 3D subset with anchors, Halton projection, and maximin fill.
# ---------------------------------------------------------------------------


class HaltonMaximinSparsifier:
    """Select 3D shapes with corner anchors, Halton, then maximin fill."""

    HALTON_BASES = (2, 3, 5)

    def __init__(self, *, sample_ratio: float, halton_ratio: float):
        self.sample_ratio = sample_ratio
        self.halton_ratio = halton_ratio

    def sparsify(self, points: Sequence[PrefillCandidate]) -> list[PrefillCandidate]:
        candidates = sorted(set(points))
        if not candidates:
            return []
        coordinates = self._normalized_coordinates(candidates)
        anchors = self._corner_anchors(candidates, coordinates)
        target_count = max(len(anchors), math.ceil(len(candidates) * self.sample_ratio))
        if target_count >= len(candidates):
            return candidates

        remaining = set(candidates) - set(anchors)
        open_slots = target_count - len(anchors)
        halton_count = math.floor(open_slots * self.halton_ratio)
        halton_points = self._halton_selection(remaining, coordinates, halton_count)
        maximin_points = self._maximin_fill(
            anchors + halton_points,
            remaining,
            coordinates,
            target_count,
        )
        return anchors + halton_points + maximin_points

    @staticmethod
    def _normalized_coordinates(
        points: Sequence[PrefillCandidate],
    ) -> dict[PrefillCandidate, tuple[float, float, float]]:
        raw = {
            point: (
                math.log2(point.batch_size),
                math.log2(point.new_tokens_per_request),
                math.log2(point.kv_read_tokens_per_request + 1),
            )
            for point in points
        }
        bounds = [
            (
                min(value[axis] for value in raw.values()),
                max(value[axis] for value in raw.values()),
            )
            for axis in range(3)
        ]

        def normalize(value: float, low: float, high: float) -> float:
            return 0.0 if high == low else (value - low) / (high - low)

        return {
            point: (
                normalize(value[0], *bounds[0]),
                math.sqrt(normalize(value[1], *bounds[1])),
                math.sqrt(normalize(value[2], *bounds[2])),
            )
            for point, value in raw.items()
        }

    @staticmethod
    def _corner_anchors(
        points: Sequence[PrefillCandidate],
        coordinates: dict[PrefillCandidate, tuple[float, float, float]],
    ) -> list[PrefillCandidate]:
        anchors: list[PrefillCandidate] = []
        for corner in product((0.0, 1.0), repeat=3):
            point = min(
                points,
                key=lambda candidate: (
                    math.dist(coordinates[candidate][:3], corner),
                    candidate,
                ),
            )
            if point not in anchors:
                anchors.append(point)
        return anchors

    def _halton_selection(
        self,
        remaining: set[PrefillCandidate],
        coordinates: dict[PrefillCandidate, tuple[float, float, float]],
        count: int,
    ) -> list[PrefillCandidate]:
        selected: list[PrefillCandidate] = []
        index = 1
        while remaining and len(selected) < count:
            target = tuple(self._halton(index, base) for base in self.HALTON_BASES)
            index += 1
            chosen = min(
                remaining,
                key=lambda point: (
                    math.dist(coordinates[point][:3], target),
                    point,
                ),
            )
            selected.append(chosen)
            remaining.remove(chosen)
        return selected

    @staticmethod
    def _maximin_fill(
        selected: list[PrefillCandidate],
        remaining: set[PrefillCandidate],
        coordinates: dict[PrefillCandidate, tuple[float, float, float]],
        target_count: int,
    ) -> list[PrefillCandidate]:
        output: list[PrefillCandidate] = []
        nearest_distances = {
            point: min(
                math.dist(coordinates[point], coordinates[item]) for item in selected
            )
            for point in remaining
        }
        while remaining and len(selected) + len(output) < target_count:
            chosen = max(
                remaining,
                key=lambda point: (
                    nearest_distances[point],
                    -point.batch_size,
                    -point.new_tokens_per_request,
                    -point.kv_read_tokens_per_request,
                ),
            )
            output.append(chosen)
            remaining.remove(chosen)
            for point in remaining:
                nearest_distances[point] = min(
                    nearest_distances[point],
                    math.dist(coordinates[point], coordinates[chosen]),
                )
        return output

    @staticmethod
    def _halton(index: int, base: int) -> float:
        value = 0.0
        fraction = 1.0 / base
        while index:
            value += fraction * (index % base)
            index //= base
            fraction /= base
        return value


# ---------------------------------------------------------------------------
# Attention-profile prefill sampler
# Filters the built-in DSA collection table and emits aggregate prefill points.
# ---------------------------------------------------------------------------


class AttentionProfilePrefillSampler(BenchmarkSampler):
    """Sample prefill collection shapes for DSA attention models.

    This is intentionally limited to DSA models for now. Other attention types
    have different collection policies and should get an explicit mapping before
    this guard is relaxed.
    """

    BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    NEW_TOKENS_PER_REQUEST = (
        1,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
    )
    KV_READ_TOKENS_PER_REQUEST = (
        0,
        1,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
        1536,
        2048,
        3072,
        4096,
        6144,
        8192,
        10000,
        10240,
        12288,
        16384,
        32768,
        65536,
        131072,
        262144,
        524288,
        1000000,
        1048575,
    )
    CONTEXT_MAX_NEW_TOKENS = 131072
    LARGE_SEQUENCE_MIN = 8192
    LARGE_SEQUENCE_MAX_BATCH_SIZE = 8
    MODEL_CONTEXT_CEILINGS = (163840, 202752, 1048576)

    def __init__(
        self,
        scheduler: Scheduler,
        *,
        sample_ratio: float,
        halton_ratio: float,
    ):
        super().__init__(scheduler)
        self.limits = _SchedulerLimits(scheduler)
        self.sparsifier = HaltonMaximinSparsifier(
            sample_ratio=sample_ratio,
            halton_ratio=halton_ratio,
        )

    def sample(self) -> list[BenchmarkPoint]:
        if getattr(self.scheduler.model_config, "index_head_dim", None) is None:
            raise ValueError(
                "--benchmark-prefill-sampler attention_profile currently requires "
                "a DSA model"
            )
        if getattr(self.scheduler.tree_cache, "disable", True):
            raise ValueError(
                "--benchmark-prefill-sampler attention_profile requires prefix "
                "caching; remove --disable-radix-cache"
            )

        candidates = self._candidate_points()
        selected = self.sparsifier.sparsify(candidates)
        return [
            BenchmarkPoint(
                point_type="prefill",
                num_prefill_requests=point.batch_size,
                prefill_new_kv_tokens=(point.batch_size * point.new_tokens_per_request),
                prefill_kv_read_tokens=(
                    point.batch_size * point.kv_read_tokens_per_request
                ),
            )
            for point in selected
        ]

    def _candidate_points(self) -> list[PrefillCandidate]:
        candidates: set[PrefillCandidate] = set()
        base_shapes: list[tuple[int, int]] = []
        for batch_size in self.BATCH_SIZES:
            for new_tokens in self.NEW_TOKENS_PER_REQUEST:
                # SGLang's DSA prefill indexer treats a one-token extension as
                # decode and does not support it as a prefill collection shape.
                if new_tokens <= 1:
                    continue
                if batch_size * new_tokens > self.CONTEXT_MAX_NEW_TOKENS:
                    continue
                if (
                    new_tokens >= self.LARGE_SEQUENCE_MIN
                    and batch_size > self.LARGE_SEQUENCE_MAX_BATCH_SIZE
                ):
                    continue
                base_shapes.append((batch_size, new_tokens))

        for batch_size, new_tokens in base_shapes:
            prefix_points = set(self.KV_READ_TOKENS_PER_REQUEST)
            prefix_points.update(
                ceiling - new_tokens
                for ceiling in self.MODEL_CONTEXT_CEILINGS
                if ceiling <= self.limits.max_prefill_input_len
            )
            for kv_read_tokens in prefix_points:
                if kv_read_tokens < 0:
                    continue
                if kv_read_tokens and kv_read_tokens % self.limits.page_size != 0:
                    continue
                point = PrefillCandidate(
                    batch_size=batch_size,
                    new_tokens_per_request=new_tokens,
                    kv_read_tokens_per_request=kv_read_tokens,
                )
                if self.limits.prefill_feasible(
                    batch_size,
                    batch_size * new_tokens,
                    batch_size * kv_read_tokens,
                ):
                    candidates.add(point)
        return sorted(candidates)
