"""Run the two-policy comparison job and emit a JSON report.

Usage::

    python3 -m sampler.cli --out artifacts/report.json
    python3 -m sampler.cli --processes 4 --depth 8 --drop-process 0

The report contains the *actual* training record for each policy:
per-batch sample order (``(class, sample_id)`` keys), class histogram, loss,
parameters after each step, final parameters, the recovery check, and the
measured buffering cost.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from .job import (
    LIVE,
    MODES,
    PIN,
    JobConfig,
    buffer_overhead,
    job_block_id,
    oracle_job,
    run_job,
    train_job,
)
from .trainer import LinearSoftmax, replay_from_state
from .weights import SwitchSchedule, WeightSet

# Weight sets used by the demo job: class 0 is the common class before the
# switch, class 1 after it.  Histograms in each batch make the change visible.
FIRST = WeightSet(version=1, class_weights=(0.5, 0.5))
SECOND = WeightSet(version=2, class_weights=(0.9, 0.1))

NUM_CLASSES = 2


def build_schedule(switch_step: int) -> SwitchSchedule:
    return SwitchSchedule.two_way(first=FIRST, second=SECOND, switch_step=switch_step)


def build_config(args: argparse.Namespace) -> JobConfig:
    drop: tuple[int, int] | None = None
    if args.drop_process is not None:
        if not 0 <= args.drop_process < args.processes:
            raise SystemExit("--drop-process must be a valid process index")
        # Default drop target: last block of the last pre-switch step, so the
        # refill is queued after the epoch has flipped for this worker.
        if args.drop_block is not None:
            drop = (args.drop_process, args.drop_block)
        else:
            cfg0 = JobConfig(
                num_processes=args.processes,
                num_steps=args.steps,
                batches_per_step=args.batches,
                switch_step=args.switch_step,
            )
            drop = (
                args.drop_process,
                job_block_id(args.switch_step - 1, args.batches - 1, args.drop_process, cfg0),
            )
    return JobConfig(
        num_processes=args.processes,
        num_steps=args.steps,
        batches_per_step=args.batches,
        switch_step=args.switch_step,
        samples_per_block=args.samples,
        depth=args.depth,
        seed=args.seed,
        drop=drop,
    )


def run_report(cfg: JobConfig, schedule: SwitchSchedule) -> dict[str, Any]:
    results: dict[str, Any] = {
        "config": cfg.__dict__ | {"drop": list(cfg.drop) if cfg.drop else None},
        "schedule": {
            "switch_step": schedule.switch_step,
            "versions": [
                {"version": w.version, "class_weights": list(w.class_weights)}
                for w in schedule.versions
            ],
        },
    }
    oracle = oracle_job(cfg, schedule)
    results["oracle"] = oracle.to_dict()

    for mode in MODES:
        deliveries, metrics = run_job(cfg, schedule, mode)
        log = train_job(deliveries, cfg, schedule)
        deliveries_dict = [d.as_dict(NUM_CLASSES) for d in deliveries]

        # -- recovery: restore a mid-run checkpoint and replay the recorded stream
        checkpoint_index = max(0, min(len(log.batches) - 1, cfg.batches_per_step * cfg.switch_step - 1))
        model = LinearSoftmax()
        model.load_snapshot(log.batches[checkpoint_index].params_after, log.batches[checkpoint_index].step)
        recovered = replay_from_state(log, model, start=checkpoint_index + 1)

        results[mode] = {
            "training": log.to_dict(),
            "deliveries": deliveries_dict,
            "metrics": [m.as_dict() for m in metrics],
            "overhead": buffer_overhead(cfg, mode, metrics).as_dict(),
            "recovery": {
                "checkpoint_batch_index": checkpoint_index,
                "final_snapshot_matches": list(recovered.final_snapshot) == list(log.final_snapshot),
                "final_snapshot": list(recovered.final_snapshot),
            },
            "version_pinning": {
                "leaked_blocks": [
                    {"block_id": d.spec.block_id, "step": d.spec.step, "fetched_version": d.fetched_version}
                    for d in deliveries
                    if d.fetched_version != d.spec.version
                ],
                "refilled_blocks": [
                    {"block_id": d.spec.block_id, "step": d.spec.step, "fetched_version": d.fetched_version}
                    for d in deliveries
                    if d.is_refill
                ],
            },
        }

    # -- cross-policy comparison -------------------------------------------
    pin = results[PIN]
    live = results[LIVE]
    pin_order = [(b["step"], b["block_id"]) for b in pin["training"]["batches"]]
    live_order = [(b["step"], b["block_id"]) for b in live["training"]["batches"]]
    oracle_order = [(b.step, b.block_id) for b in oracle.batches]
    pin_versions = [b["version"] for b in pin["training"]["batches"]]
    live_versions = [b["version"] for b in live["training"]["batches"]]
    oracle_versions = [b.version for b in oracle.batches]

    def _max_abs(a: list[float], b: list[float]) -> float:
        return max(abs(x - y) for x, y in zip(a, b)) if a and b else 0.0

    results["comparison"] = {
        "order_matches_oracle": {
            PIN: pin_order == oracle_order,
            LIVE: live_order == oracle_order,
        },
        "batch_versions_match_oracle": {
            PIN: pin_versions == oracle_versions,
            LIVE: live_versions == oracle_versions,
        },
        "max_abs_final_param_diff_vs_oracle": {
            PIN: _max_abs(list(pin["training"]["final_snapshot"]), list(oracle.final_snapshot)),
            LIVE: _max_abs(list(live["training"]["final_snapshot"]), list(oracle.final_snapshot)),
        },
        "max_abs_final_param_diff_pin_vs_live": _max_abs(
            list(pin["training"]["final_snapshot"]), list(live["training"]["final_snapshot"])
        ),
        "buffer_meta_bytes": {
            PIN: pin["overhead"]["peak_meta_bytes"],
            LIVE: live["overhead"]["peak_meta_bytes"],
        },
        "buffer_total_bytes": {
            PIN: pin["overhead"]["peak_total_bytes"],
            LIVE: live["overhead"]["peak_total_bytes"],
        },
        "post_switch_histogram": {
            mode: _post_switch_histogram(results[mode]["training"]["batches"], schedule.switch_step)
            for mode in MODES
        },
        "oracle_post_switch_histogram": _post_switch_histogram(
            [r.as_dict() for r in oracle.batches], schedule.switch_step
        ),
    }
    return results


def _post_switch_histogram(batches: list[dict], switch_step: int) -> dict[str, float]:
    """Mean class-0 share over batches at or after the switch."""
    after = [b for b in batches if b["step"] >= switch_step]
    if not after:
        return {}
    mean = sum(b["class_histogram"][0] for b in after) / len(after)
    return {"class_0_mean_share": mean, "batches": len(after)}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="artifacts/report.json")
    p.add_argument("--processes", type=int, default=3)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--switch-step", type=int, default=4)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--drop-process",
        type=int,
        default=None,
        help="process that loses one prefetched block (refill exercises pinning)",
    )
    p.add_argument("--drop-block", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cfg = build_config(args)
    schedule = build_schedule(args.switch_step)
    report = run_report(cfg, schedule)

    out = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=False)
        f.write("\n")
    print(f"wrote {out}")
    print(json.dumps(report["comparison"], indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
