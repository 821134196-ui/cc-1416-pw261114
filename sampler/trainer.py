"""A tiny linear softmax trainer that consumes exact, version-tagged batches.

Deliberately framework-free (float64, plain Python) so the sampling layer is
what the tests measure.  Every consumed batch is recorded with its sample keys,
class histogram, loss and post-update parameters, which makes the "actual
training record" replayable from a checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .data import Sample


@dataclass(frozen=True)
class Batch:
    """One training batch: the samples *and* the weight version bound to them."""

    step: int
    block_id: int
    version: int
    samples: tuple[Sample, ...]

    def keys(self) -> tuple[tuple[int, int], ...]:
        return tuple(s.key() for s in self.samples)


@dataclass(frozen=True)
class BatchRecord:
    step: int
    block_id: int
    version: int
    sample_keys: tuple[tuple[int, int], ...]
    class_histogram: dict[int, float]
    params_after: tuple[float, ...]
    loss: float

    def as_dict(self) -> dict:
        return {
            "step": self.step,
            "block_id": self.block_id,
            "version": self.version,
            "sample_keys": [list(k) for k in self.sample_keys],
            "class_histogram": dict(self.class_histogram),
            "params_after": list(self.params_after),
            "loss": self.loss,
        }


class LinearSoftmax:
    """Multiclass logistic regression, online SGD, deterministic."""

    def __init__(self, num_classes: int = 2, num_features: int = 3, lr: float = 0.5):
        self.num_classes = num_classes
        self.num_features = num_features
        self.lr = lr
        self.weights = tuple(0.0 for _ in range(num_classes * num_features))
        self.bias = tuple(0.0 for _ in range(num_classes))
        self.step = 0

    # -- state --------------------------------------------------------------

    def state(self) -> dict:
        return {"weights": list(self.weights), "bias": list(self.bias), "step": self.step}

    def load_state(self, state: dict) -> None:
        self.weights = tuple(state["weights"])
        self.bias = tuple(state["bias"])
        self.step = state["step"]

    def load_snapshot(self, snapshot: tuple[float, ...], step: int) -> None:
        """Restore from a ``snapshot()`` tuple (what batch records persist)."""
        k = self.num_classes * self.num_features
        if len(snapshot) != k + self.num_classes:
            raise ValueError(f"snapshot has {len(snapshot)} values, expected {k + self.num_classes}")
        self.weights = tuple(snapshot[:k])
        self.bias = tuple(snapshot[k:])
        self.step = step

    # -- math ---------------------------------------------------------------

    def logits(self, x: tuple[float, ...]) -> list[float]:
        w, f = self.weights, self.num_features
        return [
            self.bias[c] + sum(w[c * f + j] * x[j] for j in range(f))
            for c in range(self.num_classes)
        ]

    def predict(self, x: tuple[float, ...]) -> int:
        return max(range(self.num_classes), key=self.logits(x).__getitem__)

    def train(self, batch: Batch) -> float:
        """One SGD pass over ``batch``; returns mean loss."""
        n = len(batch.samples)
        if n == 0:
            raise ValueError("empty batch")
        loss_sum = 0.0
        grad_w = [0.0] * len(self.weights)
        grad_b = [0.0] * len(self.bias)
        w, f = self.weights, self.num_features
        for sample in batch.samples:
            x = sample.features
            logits = [
                self.bias[c] + sum(w[c * f + j] * x[j] for j in range(f))
                for c in range(self.num_classes)
            ]
            m = max(logits)
            exps = [math.exp(z - m) for z in logits]
            denom = sum(exps)
            loss_sum += -math.log(exps[sample.label] / denom)
            for c in range(self.num_classes):
                diff = exps[c] / denom - (1.0 if c == sample.label else 0.0)
                for j in range(f):
                    grad_w[c * f + j] += diff * x[j]
                grad_b[c] += diff
        scale = self.lr / n
        self.weights = tuple(wv - scale * g for wv, g in zip(self.weights, grad_w))
        self.bias = tuple(b - scale * g for b, g in zip(self.bias, grad_b))
        self.step += 1
        return loss_sum / n

    def snapshot(self) -> tuple[float, ...]:
        return tuple(self.weights) + tuple(self.bias)


@dataclass
class TrainingLog:
    """Ground-truth record produced by an actual training run."""

    batches: list[BatchRecord] = field(default_factory=list)
    final_state: dict = field(default_factory=dict)
    final_snapshot: tuple[float, ...] = ()

    def add(self, record: BatchRecord) -> None:
        self.batches.append(record)

    def versions(self) -> list[int]:
        return [r.version for r in self.batches]

    def order(self) -> list[tuple[int, int]]:
        return [(r.step, r.block_id) for r in self.batches]

    def to_dict(self) -> dict:
        return {
            "batches": [r.as_dict() for r in self.batches],
            "final_state": self.final_state,
            "final_snapshot": list(self.final_snapshot),
        }


def replay_from_state(
    log: TrainingLog, model: LinearSoftmax, *, start: int = 0
) -> TrainingLog:
    """Train from ``model``'s checkpoint over recorded batches from ``start``.

    Recovery contract: the reservoir state after ``start - 1`` steps, fed the
    same recorded sample stream, must reproduce the original parameters exactly.
    """
    from .data import sample_from_key

    out = TrainingLog()
    for record in log.batches[start:]:
        samples = tuple(sample_from_key(k) for k in record.sample_keys)
        loss = model.train(
            Batch(step=record.step, block_id=record.block_id, version=record.version, samples=samples)
        )
        out.add(
            BatchRecord(
                step=record.step,
                block_id=record.block_id,
                version=record.version,
                sample_keys=record.sample_keys,
                class_histogram=record.class_histogram,
                params_after=model.snapshot(),
                loss=loss,
            )
        )
    out.final_state = model.state()
    out.final_snapshot = model.snapshot()
    return out
