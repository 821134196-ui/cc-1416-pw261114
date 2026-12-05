"""Distributed sampler with step-pinned sampling weights.

See ``README.md`` for the design contract and how to run the verification job.
"""

from .weights import SwitchSchedule, WeightSet
from .prefetch import (
    BINDING_MODES,
    LIVE,
    PIN,
    BlockPrefetcher,
    BlockSpec,
    PrefetchConfig,
    PrefetchMetrics,
    SampleBlock,
)
from .data import SAMPLE_BYTES, Sample, class_histogram, sample_block, sample_from_key
from .trainer import Batch, BatchRecord, LinearSoftmax, TrainingLog, replay_from_state
from .job import (
    MODES,
    BufferOverhead,
    Delivery,
    JobConfig,
    buffer_overhead,
    job_block_id,
    job_plan,
    oracle_job,
    process_plan,
    run_job,
    run_process,
    train_job,
)

__all__ = [
    "BINDING_MODES",
    "LIVE",
    "PIN",
    "MODES",
    "Batch",
    "BatchRecord",
    "BlockPrefetcher",
    "BlockSpec",
    "BufferOverhead",
    "Delivery",
    "JobConfig",
    "LinearSoftmax",
    "PrefetchConfig",
    "PrefetchMetrics",
    "SAMPLE_BYTES",
    "Sample",
    "SampleBlock",
    "SwitchSchedule",
    "TrainingLog",
    "WeightSet",
    "buffer_overhead",
    "class_histogram",
    "job_block_id",
    "job_plan",
    "oracle_job",
    "process_plan",
    "replay_from_state",
    "run_job",
    "run_process",
    "sample_block",
    "sample_from_key",
    "train_job",
]
