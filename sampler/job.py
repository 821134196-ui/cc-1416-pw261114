"""Job orchestration: deterministically plan, run on real OS processes, and
return the *actual* per-block deliveries.

Two weight-binding policies run over the same plan, payload generator and
prefetch engine:

``pin`` (batch-bound, safe)
    A block's weight version is resolved from its training step at ``claim``
    time and re-resolved from the same pinned spec at refill time.

``live`` (job-global switch, baseline)
    A block carries no effective version; its worker calls ``live_version`` at
    fetch time.  Blocks still queued when the epoch flips (or refilled after the
    flip) are materialised with new weights.

Each process is one OS process; within it, prefetch runs on background threads.
"""

from __future__ import annotations

from dataclasses import dataclass
import multiprocessing as mp
from typing import Any

from .data import SAMPLE_BYTES, Sample, class_histogram, sample_block
from .prefetch import (
    LIVE,
    PIN,
    BlockPrefetcher,
    BlockSpec,
    PrefetchConfig,
    PrefetchMetrics,
    SampleBlock,
)
from .trainer import Batch, BatchRecord, LinearSoftmax, TrainingLog
from .weights import SwitchSchedule, VERSION_TAG_BYTES, WeightSet

# Mode names live here so the CLI and tests share one vocabulary.
MODES = (PIN, LIVE)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JobConfig:
    num_processes: int = 3
    num_steps: int = 6
    batches_per_step: int = 2
    switch_step: int = 3
    samples_per_block: int = 8
    depth: int = 2
    seed: int = 7
    #: (process, global block id) whose payload is lost once and refilled.
    drop: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.num_processes < 1 or self.num_steps < 1 or self.batches_per_step < 1:
            raise ValueError("job dimensions must be positive")
        if not 0 <= self.switch_step < self.num_steps:
            raise ValueError("switch_step must fall inside the run")
        if self.depth < 1:
            raise ValueError("depth must be >= 1")

    @property
    def blocks_per_process(self) -> int:
        return self.num_steps * self.batches_per_step


def job_block_id(step: int, batch_index: int, process: int, cfg: JobConfig) -> int:
    """Deterministic global id: one round-robin step across processes."""
    local_batch = step * cfg.batches_per_step + batch_index
    return local_batch * cfg.num_processes + process


def job_plan(cfg: JobConfig, schedule: SwitchSchedule) -> tuple[BlockSpec, ...]:
    """Every block of the job in (step, batch, process) order."""
    return tuple(
        BlockSpec.bind(job_block_id(s, b, p, cfg), s, schedule)
        for s in range(cfg.num_steps)
        for b in range(cfg.batches_per_step)
        for p in range(cfg.num_processes)
    )


def process_plan(cfg: JobConfig, schedule: SwitchSchedule, process: int) -> tuple[BlockSpec, ...]:
    return tuple(spec for spec in job_plan(cfg, schedule) if spec.block_id % cfg.num_processes == process)


# ---------------------------------------------------------------------------
# Delivery record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Delivery:
    """A block as one process actually received it."""

    spec: BlockSpec
    fetched_version: int
    fetches: int
    is_refill: bool
    samples: tuple[Sample, ...]

    def as_dict(self, num_classes: int = 2) -> dict[str, Any]:
        return {
            "block_id": self.spec.block_id,
            "step": self.spec.step,
            "bound_version": self.spec.version,
            "fetched_version": self.fetched_version,
            "fetches": self.fetches,
            "is_refill": self.is_refill,
            "class_histogram": class_histogram(self.samples, num_classes),
            "sample_keys": [list(s.key()) for s in self.samples],
        }


# ---------------------------------------------------------------------------
# Per-process execution
# ---------------------------------------------------------------------------


class LiveEpoch:
    """Job-global weight epoch as visible to one worker (baseline mode only).

    Stands in for an epoch broadcast without adding a second data path to the
    comparison.  The epoch is advanced to the new version the first time this
    worker *fetches* a block belonging to step >= switch_step, and after a drop,
    because a refill necessarily happens after the consumer has seen the switch.
    """

    __slots__ = ("version", "schedule", "labels", "switch_step")

    def __init__(self, schedule: SwitchSchedule) -> None:
        self.schedule = schedule
        self.labels = schedule.labels
        self.switch_step = schedule.switch_step
        self.version = self.labels[0]

    def observe_fetch(self, spec: BlockSpec) -> None:
        if spec.step >= self.switch_step:
            self.version = self.labels[1]

    def __call__(self, spec: BlockSpec) -> int:
        return self.version


def run_process(
    process_id: int, cfg: JobConfig, schedule: SwitchSchedule, mode: str
) -> tuple[list[Delivery], PrefetchMetrics]:
    """Run one sampler process: prefetch everything, refill one loss if asked."""
    epoch = LiveEpoch(schedule)
    drop_bid = cfg.drop[1] if cfg.drop and cfg.drop[0] == process_id else None

    def fetch(spec: BlockSpec, weights: WeightSet, is_refill: bool) -> tuple[Sample, ...]:
        if mode == LIVE:
            # This process's prefetch has reached ``spec.step``.  Once that is
            # at/after the switch the epoch broadcast has landed, so later
            # fetches (including retries of older blocks) see the new weights.
            epoch.observe_fetch(spec)
        return sample_block(
            spec, weights, seed=cfg.seed, samples_per_block=cfg.samples_per_block
        )

    specs = process_plan(cfg, schedule, process_id)
    prefetcher = BlockPrefetcher(
        schedule=schedule,
        config=PrefetchConfig(depth=cfg.depth, binding=mode),
        process_id=process_id,
        fetch_fn=fetch,
        live_version_fn=epoch if mode == LIVE else None,
    ).start()

    # Bounded pipeline: keep at most ``depth`` blocks in flight so prefetch
    # memory is measurable and does not grow with the number of steps.
    took: dict[int, SampleBlock] = {}
    claimed = 0
    inflight = 0
    for spec in specs:
        while claimed < len(specs) and inflight < cfg.depth:
            nxt = specs[claimed]
            prefetcher.claim(nxt.block_id, nxt.step)
            claimed += 1
            inflight += 1
        block = prefetcher.take(spec.block_id)
        inflight -= 1
        if drop_bid == spec.block_id:
            # Consumer observed the block, then the payload is lost.
            prefetcher.drop(block)
            block = prefetcher.take(spec.block_id)
        took[spec.block_id] = block

    metrics = prefetcher.metrics()
    prefetcher.stop()

    deliveries = [
        Delivery(
            spec=block.spec,
            fetched_version=block.fetched_version,
            fetches=block.fetches,
            is_refill=block.is_refill,
            samples=block.samples,
        )
        for block in (took[spec.block_id] for spec in specs)
    ]
    return deliveries, metrics


def _run_process_entry(args: tuple[int, JobConfig, SwitchSchedule, str]):
    return run_process(*args)


def run_job(
    cfg: JobConfig, schedule: SwitchSchedule, mode: str
) -> tuple[list[Delivery], list[PrefetchMetrics]]:
    """Execute the job on real OS processes (one per sampler worker)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=cfg.num_processes) as pool:
        results = pool.map(_run_process_entry, [(p, cfg, schedule, mode) for p in range(cfg.num_processes)])
    deliveries = [d for proc_deliveries, _ in results for d in proc_deliveries]
    metrics = [m for _, m in results]
    return deliveries, metrics


# ---------------------------------------------------------------------------
# Training on the actual deliveries
# ---------------------------------------------------------------------------


def deliveries_by_id(deliveries: list[Delivery]) -> dict[int, Delivery]:
    out: dict[int, Delivery] = {}
    for delivery in deliveries:
        if delivery.spec.block_id in out:
            raise ValueError(f"duplicate delivery for block {delivery.spec.block_id}")
        out[delivery.spec.block_id] = delivery
    return out


def train_job(deliveries: list[Delivery], cfg: JobConfig, schedule: SwitchSchedule) -> TrainingLog:
    """Consume the delivered blocks in job order; record the actual run."""
    model = LinearSoftmax()
    log = TrainingLog()
    by_id = deliveries_by_id(deliveries)
    expected = {spec.block_id for spec in job_plan(cfg, schedule)}
    if set(by_id) != expected:
        raise ValueError("deliveries do not cover the job plan exactly")

    for step in range(cfg.num_steps):
        for batch_index in range(cfg.batches_per_step):
            ids = [job_block_id(step, batch_index, p, cfg) for p in range(cfg.num_processes)]
            samples = tuple(s for bid in ids for s in by_id[bid].samples)
            # The batch is bound to the schedule's version for its step -- the
            # same value every block in the batch was pinned to at claim time.
            version = schedule.version_for_step(step)
            loss = model.train(Batch(step=step, block_id=ids[0], version=version, samples=samples))
            log.add(
                BatchRecord(
                    step=step,
                    block_id=ids[0],
                    version=version,
                    sample_keys=tuple(s.key() for s in samples),
                    class_histogram=class_histogram(samples),
                    params_after=model.snapshot(),
                    loss=loss,
                )
            )
    log.final_state = model.state()
    log.final_snapshot = model.snapshot()
    return log


# ---------------------------------------------------------------------------
# Oracle stream (no prefetch, no concurrency, no drop)
# ---------------------------------------------------------------------------


def oracle_job(cfg: JobConfig, schedule: SwitchSchedule) -> TrainingLog:
    """The mathematically intended stream: pinned versions, nothing lost."""
    model = LinearSoftmax()
    log = TrainingLog()
    for step in range(cfg.num_steps):
        for batch_index in range(cfg.batches_per_step):
            ids = [job_block_id(step, batch_index, p, cfg) for p in range(cfg.num_processes)]
            samples = tuple(
                s
                for bid in ids
                for s in sample_block(
                    BlockSpec.bind(bid, step, schedule),
                    schedule.weights_for_step(step),
                    seed=cfg.seed,
                    samples_per_block=cfg.samples_per_block,
                )
            )
            version = schedule.version_for_step(step)
            loss = model.train(Batch(step=step, block_id=ids[0], version=version, samples=samples))
            log.add(
                BatchRecord(
                    step=step,
                    block_id=ids[0],
                    version=version,
                    sample_keys=tuple(s.key() for s in samples),
                    class_histogram=class_histogram(samples),
                    params_after=model.snapshot(),
                    loss=loss,
                )
            )
    log.final_state = model.state()
    log.final_snapshot = model.snapshot()
    return log


# ---------------------------------------------------------------------------
# Buffer overhead accounting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BufferOverhead:
    mode: str
    per_block_payload_bytes: int
    per_block_meta_bytes: int
    max_in_flight_blocks: int
    peak_payload_bytes: int
    peak_meta_bytes: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "per_block_payload_bytes": self.per_block_payload_bytes,
            "per_block_meta_bytes": self.per_block_meta_bytes,
            "max_in_flight_blocks": self.max_in_flight_blocks,
            "peak_payload_bytes": self.peak_payload_bytes,
            "peak_meta_bytes": self.peak_meta_bytes,
            "peak_total_bytes": self.peak_payload_bytes + self.peak_meta_bytes,
        }


def buffer_overhead(cfg: JobConfig, mode: str, metrics: list[PrefetchMetrics]) -> BufferOverhead:
    """Measured buffering cost from the real runs.

    Payload bytes are identical by construction (same plan, same depth).  The
    difference is metadata: pinned blocks persist ``(block_id, step, version)``
    for their whole buffered life, while live blocks store no version at all.
    """
    payload = cfg.samples_per_block * SAMPLE_BYTES
    per_block_meta = 3 * VERSION_TAG_BYTES if mode == PIN else 0
    in_flight = max((m.max_outstanding for m in metrics), default=0)
    return BufferOverhead(
        mode=mode,
        per_block_payload_bytes=payload,
        per_block_meta_bytes=per_block_meta,
        max_in_flight_blocks=in_flight,
        peak_payload_bytes=payload * in_flight,
        peak_meta_bytes=per_block_meta * in_flight,
    )
