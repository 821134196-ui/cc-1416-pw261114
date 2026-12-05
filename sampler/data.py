"""Deterministic synthetic corpus and block materialisation.

Fetch content is a pure function of ``(seed, block_id, weight version)`` within
a run, so refilling a block with its pinned version reproduces it byte-for-byte.

To model the real failure of the live-epoch baseline, a refill starts from a
**fresh RNG stream** (the original payload is gone).  The refilled payload is
then determined by whichever weight set the worker actually used, so a version
leak is visible in the sample distribution rather than merely in the metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random

from .prefetch import BlockSpec
from .weights import WeightSet


@dataclass(frozen=True)
class Sample:
    sample_id: int
    cls: int
    label: int
    features: tuple[float, float, float]

    def key(self) -> tuple[int, int]:
        return (self.cls, self.sample_id)

    def as_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "cls": self.cls,
            "label": self.label,
            "features": list(self.features),
        }


#: On-wire size of one sample (2 int32 + 2 float32 + 1 float32 padding).
SAMPLE_BYTES = 24


def _rng(seed: int, spec: BlockSpec, version: int) -> random.Random:
    # Keyed by the *effective* version: a refill under the pinned version is
    # byte-identical to the lost payload; a refill under a leaked newer version
    # produces a visibly different class distribution.
    token = f"{seed}:{spec.block_id}:{version}".encode()
    digest = hashlib.blake2b(token, digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _make_sample(cls: int, local: int) -> Sample:
    sid = cls * 4096 + local
    x1 = (sid % 97) / 97.0
    x2 = ((sid * 31) % 89) / 89.0
    label = 1 if (sid * 7) % 5 < 2 else 0
    return Sample(sample_id=sid, cls=cls, label=label, features=(x1, x2, 1.0))


def sample_block(
    spec: BlockSpec,
    weights: WeightSet,
    *,
    seed: int,
    samples_per_block: int,
) -> tuple[Sample, ...]:
    """Materialise one block using ``weights`` for class selection."""
    rng = _rng(seed, spec, weights.version)
    norm = weights.normalized
    out = []
    for _ in range(samples_per_block):
        u = rng.random()
        acc = 0.0
        cls = len(norm) - 1
        for i, w in enumerate(norm):
            acc += w
            if u < acc:
                cls = i
                break
        out.append(_make_sample(cls, rng.randrange(4096)))
    return tuple(out)


def sample_from_key(key: tuple[int, int]) -> Sample:
    """Invert ``Sample.key``: keys are (class, sample_id) and fully identify a
    sample, so recovery can rebuild the stream from the training record."""
    cls, sid = key
    local = sid - cls * 4096
    x1 = (sid % 97) / 97.0
    x2 = ((sid * 31) % 89) / 89.0
    label = 1 if (sid * 7) % 5 < 2 else 0
    return Sample(sample_id=sid, cls=cls, label=label, features=(x1, x2, 1.0))


def class_histogram(samples: tuple[Sample, ...], num_classes: int = 2) -> dict[int, float]:
    n = len(samples)
    if n == 0:
        return {}
    counts = {c: 0 for c in range(num_classes)}
    for s in samples:
        counts[s.cls] += 1
    return {c: counts[c] / n for c in counts}
