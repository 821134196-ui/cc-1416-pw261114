"""Immutable sampling weight sets and the step-indexed switch schedule.

A *version* is never inferred from wall-clock sampler state at generation time.
It is resolved from the training step the block belongs to and carried with the
block through drops and refills.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class WeightSet:
    """Sampling weight per sample class, plus a stable version label."""

    version: int
    class_weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.class_weights:
            raise ValueError("class_weights must not be empty")
        if any(not math.isfinite(w) or w <= 0.0 for w in self.class_weights):
            raise ValueError("all class weights must be finite and positive")

    @property
    def normalized(self) -> tuple[float, ...]:
        total = sum(self.class_weights)
        return tuple(w / total for w in self.class_weights)


@dataclass(frozen=True)
class SwitchSchedule:
    """Ordered weight sets with exact training-step switch boundaries.

    Version ``k`` applies to steps ``[switch_steps[k], switch_steps[k+1])``,
    with the last version running to infinity.  The schedule is a pure function
    of the training step, which makes per-batch binding replayable.
    """

    versions: tuple[WeightSet, ...]
    switch_steps: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.versions) != 2:
            raise ValueError("this schedule supports exactly two weight sets")
        if len(self.switch_steps) != 1:
            raise ValueError("expected exactly one switch step")
        if self.switch_steps[0] < 0:
            raise ValueError("switch step must be non-negative")
        if self.versions[0].version == self.versions[1].version:
            raise ValueError("the two weight sets need distinct versions")

    # Convenience constructor used throughout the job configs and tests.
    @classmethod
    def two_way(
        cls,
        *,
        first: WeightSet,
        second: WeightSet,
        switch_step: int,
    ) -> "SwitchSchedule":
        return cls(versions=(first, second), switch_steps=(switch_step,))

    @property
    def switch_step(self) -> int:
        return self.switch_steps[0]

    @property
    def labels(self) -> tuple[int, int]:
        return (self.versions[0].version, self.versions[1].version)

    def version_for_step(self, step: int) -> int:
        """Version id that *must* be used for ``step``, independent of timing."""
        if step < 0:
            raise ValueError("step must be non-negative")
        if step < self.switch_step:
            return self.versions[0].version
        return self.versions[1].version

    def weights_for_step(self, step: int) -> WeightSet:
        return self.versions[0] if step < self.switch_step else self.versions[1]

    def weights_for_version(self, version: int) -> WeightSet:
        for ws in self.versions:
            if ws.version == version:
                return ws
        raise KeyError(f"unknown weight version {version}")


#: Tags are 32-bit ints, so per-block binding costs this many bytes per block
#: for each of (block id, step, version).
VERSION_TAG_BYTES = 4
