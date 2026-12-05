"""Block-level prefetch engine with version-pinned refill.

Ownership is per sampler process.  Each process runs one or more prefetch
threads; the consumer (the training runner) pulls blocks in plan order.

Weight-binding policies
-----------------------
``pin`` (default, safe)
    A block's weight version is resolved from its training step at ``claim``
    time and re-resolved from the same pinned spec at refill time.

``live`` (job-global switch, baseline)
    Blocks carry no effective version; the worker asks the job-global epoch
    what weights are current at this moment.  A retry queued behind blocks
    that belong to the new epoch is materialised with the new weights.

Lost payloads
-------------
``drop`` re-queues exactly one block, keyed by its pinned spec.  Retries are
deprioritised behind already-claimed forward work (so a retry never stalls the
pipeline); this is what makes the baseline's leak observable and reproducible.
``fetch_counts`` records how many times each block was materialised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import threading
from typing import Any, Callable

from .weights import SwitchSchedule, WeightSet

PIN = "pin"
LIVE = "live"
BINDING_MODES = (PIN, LIVE)


# ---------------------------------------------------------------------------
# Version binding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockSpec:
    """Static identity of a block, resolved once from its training step."""

    block_id: int
    step: int
    version: int

    @classmethod
    def bind(cls, block_id: int, step: int, schedule: SwitchSchedule) -> "BlockSpec":
        return cls(block_id=block_id, step=step, version=schedule.version_for_step(step))


@dataclass(frozen=True)
class SampleBlock:
    """A materialised unit of sampled payload."""

    spec: BlockSpec
    #: Version of the weights that actually produced this payload.
    fetched_version: int
    samples: tuple[Any, ...]
    fetches: int = 1
    is_refill: bool = False

    @property
    def version(self) -> int:
        """Version the *consumer* must use: the pinned one."""
        return self.spec.version

    @property
    def block_id(self) -> int:
        return self.spec.block_id

    @property
    def version_matches(self) -> bool:
        return self.fetched_version == self.spec.version

    def as_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.spec.block_id,
            "step": self.spec.step,
            "bound_version": self.spec.version,
            "fetched_version": self.fetched_version,
            "fetches": self.fetches,
            "is_refill": self.is_refill,
        }


@dataclass(frozen=True)
class _Failure:
    """Terminal fetch failure for one block; keeps the pinned spec."""

    spec: BlockSpec
    error: Exception


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


@dataclass
class PrefetchConfig:
    #: Max blocks a consumer may have claimed but not taken (buffer capacity).
    depth: int = 2
    binding: str = PIN
    workers: int = 1

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ValueError("depth must be >= 1")
        if self.binding not in BINDING_MODES:
            raise ValueError(f"binding must be one of {BINDING_MODES}")
        if self.workers < 1:
            raise ValueError("workers must be >= 1 (1 keeps fetch order deterministic)")


@dataclass(frozen=True)
class PrefetchMetrics:
    blocks_claimed: int
    blocks_materialized: int
    drops: int
    refills: int
    refill_after_new_epoch: int
    max_outstanding: int
    fetch_counts: dict[int, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "blocks_claimed": self.blocks_claimed,
            "blocks_materialized": self.blocks_materialized,
            "drops": self.drops,
            "refills": self.refills,
            "refill_after_new_epoch": self.refill_after_new_epoch,
            "max_outstanding": self.max_outstanding,
            "fetch_counts": dict(self.fetch_counts),
        }


class BlockPrefetcher:
    """Per-process block owner: a bounded, version-pinned future queue."""

    def __init__(
        self,
        *,
        schedule: SwitchSchedule,
        config: PrefetchConfig,
        process_id: int,
        fetch_fn: Callable[[BlockSpec, WeightSet, bool], tuple[Any, ...]],
        live_version_fn: Callable[[BlockSpec], int] | None = None,
        record: Callable[[SampleBlock], None] | None = None,
    ) -> None:
        if config.binding == LIVE and live_version_fn is None:
            raise ValueError("live binding needs live_version_fn")
        self._schedule = schedule
        self._config = config
        self._process_id = process_id
        self._fetch = fetch_fn
        self._record = record
        self._live_version_fn = live_version_fn

        self._cond = threading.Condition()
        self._forward: list[tuple[int, BlockSpec]] = []  # heap by block_id
        self._retries: list[tuple[int, BlockSpec]] = []  # heap by block_id
        self._ready: dict[int, SampleBlock | _Failure] = {}
        self._threads: list[threading.Thread] = []
        self._stop = False

        self._claimed = 0
        self._materialized = 0
        self._drops = 0
        self._refills = 0
        self._refill_after_new_epoch = 0
        self._fetch_counts: dict[int, int] = {}
        self._max_outstanding = 0
        #: Highest step this process has fetched so far (drives live epoch).
        self.highest_fetched_step = -1

    # -- public API ---------------------------------------------------------

    def start(self) -> "BlockPrefetcher":
        for i in range(self._config.workers):
            t = threading.Thread(
                target=self._worker,
                name=f"prefetch-{self._process_id}-{i}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return self

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        for t in self._threads:
            t.join(timeout=10.0)

    def claim(self, block_id: int, step: int) -> BlockSpec:
        """Reserve a block and pin its version from ``step``.

        ``claim`` may run long after the job-global step advanced; the pinned
        version is still a function of ``step`` alone.
        """
        spec = BlockSpec.bind(block_id, step, self._schedule)
        with self._cond:
            heapq.heappush(self._forward, (block_id, spec))
            self._claimed += 1
            self._note_outstanding()
            self._cond.notify_all()
        return spec

    def take(self, block_id: int) -> SampleBlock:
        """Pop a ready block (blocking until it arrives)."""
        with self._cond:
            while True:
                item = self._ready.pop(block_id, None)
                if isinstance(item, _Failure):
                    raise RuntimeError(
                        f"prefetch of block {block_id} failed: {item.error}"
                    ) from item.error
                if item is not None:
                    return item
                if self._stop:
                    raise RuntimeError("prefetcher stopped before block became ready")
                self._cond.wait(timeout=0.5)

    def drop(self, block: SampleBlock) -> BlockSpec:
        """Refill exactly one block after its payload was lost.

        The retry keeps the block's pinned spec and is queued behind all
        already-claimed forward work.
        """
        with self._cond:
            self._ready.pop(block.block_id, None)
            spec = block.spec
            self._drops += 1
            self._refills += 1
            heapq.heappush(self._retries, (spec.block_id, spec))
            self._note_outstanding()
            self._cond.notify_all()
            return spec

    def metrics(self) -> PrefetchMetrics:
        with self._cond:
            return PrefetchMetrics(
                blocks_claimed=self._claimed,
                blocks_materialized=self._materialized,
                drops=self._drops,
                refills=self._refills,
                refill_after_new_epoch=self._refill_after_new_epoch,
                max_outstanding=self._max_outstanding,
                fetch_counts=dict(self._fetch_counts),
            )

    def __enter__(self) -> "BlockPrefetcher":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # -- internals ---------------------------------------------------------

    def _note_outstanding(self) -> None:
        outstanding = len(self._forward) + len(self._retries) + len(self._ready)
        self._max_outstanding = max(self._max_outstanding, outstanding)

    def _next_spec(self) -> BlockSpec | None:
        if self._forward:
            return heapq.heappop(self._forward)[1]
        if self._retries:
            return heapq.heappop(self._retries)[1]
        return None

    def _worker(self) -> None:
        while True:
            with self._cond:
                while not (self._forward or self._retries) and not self._stop:
                    self._cond.wait(timeout=0.5)
                spec = self._next_spec()
                if spec is None:
                    return
                if self._config.binding == PIN:
                    # Pinned: the only source of truth is the block's own step.
                    version = spec.version
                else:
                    # Baseline: whatever the job-global epoch says *right now*.
                    version = self._live_version_fn(spec)
                weight = self._schedule.weights_for_version(version)
                self.highest_fetched_step = max(self.highest_fetched_step, spec.step)
            try:
                samples = self._fetch(spec, weight, spec.block_id in self._fetch_counts)
            except Exception as exc:  # noqa: BLE001 - surfaced to the consumer
                with self._cond:
                    self._ready[spec.block_id] = _Failure(spec, exc)
                    self._cond.notify_all()
                continue
            with self._cond:
                fetches = self._fetch_counts.get(spec.block_id, 0) + 1
                self._fetch_counts[spec.block_id] = fetches
                block = SampleBlock(
                    spec=spec,
                    fetched_version=version,
                    samples=samples,
                    fetches=fetches,
                    is_refill=fetches > 1,
                )
                if block.is_refill and version != spec.version:
                    # A refill of an old block after the epoch flipped.
                    self._refill_after_new_epoch += 1
                self._ready[block.block_id] = block
                self._materialized += 1
                self._note_outstanding()
                if self._record is not None:
                    self._record(block)
                self._cond.notify_all()
