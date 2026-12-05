"""Contract tests for the distributed sampler.

Run with::

    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from sampler.cli import build_schedule, run_report
from sampler.data import SAMPLE_BYTES, class_histogram, sample_block, sample_from_key
from sampler.job import (
    LIVE,
    PIN,
    Delivery,
    JobConfig,
    _run_process_entry,
    buffer_overhead,
    job_block_id,
    job_plan,
    oracle_job,
    process_plan,
    run_job,
    train_job,
)
from sampler.prefetch import BlockPrefetcher, BlockSpec, PrefetchConfig
from sampler.trainer import LinearSoftmax, replay_from_state
from sampler.weights import SwitchSchedule, WeightSet


def _schedule() -> SwitchSchedule:
    return SwitchSchedule.two_way(
        first=WeightSet(1, (0.5, 0.5)),
        second=WeightSet(2, (0.9, 0.1)),
        switch_step=4,
    )


def _cfg(**kw) -> JobConfig:
    base = dict(
        num_processes=3,
        num_steps=8,
        batches_per_step=2,
        switch_step=4,
        samples_per_block=8,
        depth=6,
        seed=7,
    )
    base.update(kw)
    return JobConfig(**base)


class WeightScheduleTests(unittest.TestCase):
    def test_switch_is_exact_and_step_driven(self):
        s = _schedule()
        self.assertEqual(s.version_for_step(3), 1)
        self.assertEqual(s.version_for_step(4), 2)
        self.assertEqual(s.version_for_step(99), 2)
        self.assertEqual(s.weights_for_step(0).class_weights, (0.5, 0.5))
        self.assertEqual(s.weights_for_step(50).class_weights, (0.9, 0.1))

    def test_binding_ignores_wall_clock(self):
        s = _schedule()
        spec = BlockSpec.bind(block_id=7, step=3, schedule=s)
        self.assertEqual(spec.version, 1)
        # Resolving the same step again, however late, must not drift.
        self.assertEqual(spec, BlockSpec.bind(block_id=7, step=3, schedule=s))
        # And claiming at the switch boundary must not retro-bind old blocks.
        self.assertEqual(BlockSpec.bind(8, 4, s).version, 2)

    def test_rejects_bad_weights(self):
        with self.assertRaises(ValueError):
            WeightSet(1, (0.0, 1.0))
        with self.assertRaises(ValueError):
            WeightSet(1, (float("nan"), 1.0))
        with self.assertRaises(ValueError):
            SwitchSchedule((WeightSet(1, (1, 1)), WeightSet(1, (1, 1))), (3,))


class PrefetchTests(unittest.TestCase):
    def _prefetcher(self, mode=PIN, drop=None, n=4):
        s = _schedule()

        from sampler.job import LiveEpoch

        epoch = LiveEpoch(s)

        def fetch(spec, weights, is_refill):
            if mode == LIVE:
                epoch.observe_fetch(spec)
            return sample_block(spec, weights, seed=7, samples_per_block=8)
        pf = BlockPrefetcher(
            schedule=s,
            config=PrefetchConfig(depth=4, binding=mode),
            process_id=0,
            fetch_fn=fetch,
            live_version_fn=epoch if mode == LIVE else None,
        ).start()
        return pf, epoch

    def test_only_the_dropped_block_is_refetched(self):
        pf, _ = self._prefetcher()
        s = _schedule()
        spec = BlockSpec.bind(5, 2, s)
        pf.claim(spec.block_id, spec.step)
        block = pf.take(spec.block_id)
        self.assertEqual(block.fetches, 1)
        pf.drop(block)
        refilled = pf.take(spec.block_id)
        m = pf.metrics()
        pf.stop()
        self.assertEqual(refilled.fetches, 2)
        self.assertEqual(refilled.samples, block.samples)  # byte-identical
        self.assertEqual(set(m.fetch_counts), {5})
        self.assertEqual(m.drops, 1)
        self.assertEqual(m.refills, 1)

    def test_pinned_refill_keeps_old_version_after_epoch_flip(self):
        pf, epoch = self._prefetcher(mode=PIN)
        s = _schedule()
        old = BlockSpec.bind(1, 3, s)
        new = BlockSpec.bind(2, 5, s)
        pf.claim(old.block_id, old.step)
        pf.claim(new.block_id, new.step)
        b_old = pf.take(old.block_id)
        pf.take(new.block_id)  # this fetch observes the switch
        pf.drop(b_old)
        refilled = pf.take(old.block_id)
        m = pf.metrics()
        pf.stop()
        self.assertEqual(refilled.fetched_version, 1)
        self.assertEqual(refilled.fetched_version, epoch.labels[0])
        self.assertEqual(m.refill_after_new_epoch, 0)

    def test_live_refill_leaks_new_version(self):
        pf, epoch = self._prefetcher(mode=LIVE)
        s = _schedule()
        old = BlockSpec.bind(1, 3, s)
        new = BlockSpec.bind(2, 5, s)
        pf.claim(old.block_id, old.step)
        pf.claim(new.block_id, new.step)
        old_block = pf.take(old.block_id)
        pf.take(new.block_id)  # this fetch observed the switch
        pf.drop(old_block)
        refilled = pf.take(old.block_id)
        m = pf.metrics()
        pf.stop()
        self.assertEqual(refilled.fetched_version, 2)
        self.assertEqual(m.refill_after_new_epoch, 1)

    def test_bounded_depth(self):
        pf, _ = self._prefetcher()
        s = _schedule()
        specs = [BlockSpec.bind(i, 0, s) for i in range(6)]
        for i, sp in enumerate(specs[:2]):
            pf.claim(sp.block_id, sp.step)
        total = 0
        for sp in specs:
            if sp.block_id >= 2:
                pf.claim(sp.block_id, sp.step)
            pf.take(sp.block_id)
            total += 1
        m = pf.metrics()
        pf.stop()
        self.assertEqual(m.max_outstanding, 2)
        self.assertEqual(m.blocks_claimed, 6)


class DataTests(unittest.TestCase):
    def test_sampling_matches_weights(self):
        s = _schedule()
        spec = BlockSpec.bind(10, 5, s)
        samples = sample_block(spec, s.weights_for_step(5), seed=7, samples_per_block=2000)
        hist = class_histogram(samples)
        self.assertAlmostEqual(hist[0], 0.9, delta=0.05)

    def test_sample_keys_round_trip(self):
        s = _schedule()
        spec = BlockSpec.bind(10, 5, s)
        samples = sample_block(spec, s.weights_for_step(5), seed=7, samples_per_block=16)
        rebuilt = tuple(sample_from_key(k) for k in (x.key() for x in samples))
        self.assertEqual(samples, rebuilt)


class JobTests(unittest.TestCase):
    def test_plan_covers_every_block_exactly_once(self):
        cfg = _cfg()
        s = _schedule()
        plan = job_plan(cfg, s)
        self.assertEqual(len(plan), cfg.num_processes * cfg.num_steps * cfg.batches_per_step)
        self.assertEqual(len({p.block_id for p in plan}), len(plan))
        for proc in range(cfg.num_processes):
            self.assertEqual(len(process_plan(cfg, s, proc)), cfg.num_steps * cfg.batches_per_step)
            self.assertTrue(all(p.block_id % cfg.num_processes == proc for p in process_plan(cfg, s, proc)))

    def test_pin_mode_reproduces_oracle_exactly(self):
        cfg = _cfg(drop=(0, job_block_id(3, 1, 0, _cfg())))
        s = _schedule()
        ds, metrics = run_job(cfg, s, PIN)
        log = train_job(ds, cfg, s)
        oracle = oracle_job(cfg, s)
        self.assertEqual(log.order(), oracle.order())
        self.assertEqual(log.versions(), oracle.versions())
        self.assertEqual(log.final_snapshot, oracle.final_snapshot)
        self.assertEqual(
            [b.sample_keys for b in log.batches], [b.sample_keys for b in oracle.batches]
        )

    def test_pin_mode_sample_order_is_exact(self):
        cfg = _cfg()
        s = _schedule()
        ds, _ = run_job(cfg, s, PIN)
        log = train_job(ds, cfg, s)
        by_id = {d.spec.block_id: d for d in ds}
        for step in range(cfg.num_steps):
            for b in range(cfg.batches_per_step):
                ids = [job_block_id(step, b, p, cfg) for p in range(cfg.num_processes)]
                expected_keys = [k for bid in ids for k in (s.key() for s in by_id[bid].samples)]
                record = log.batches[step * cfg.batches_per_step + b]
                self.assertEqual(list(record.sample_keys), expected_keys)

    def test_drop_refills_exactly_one_block(self):
        cfg = _cfg(drop=(0, job_block_id(3, 1, 0, _cfg())))
        s = _schedule()
        for mode in (PIN, LIVE):
            _, metrics = run_job(cfg, s, mode)
            total_claims = sum(m.blocks_claimed for m in metrics)
            total_fetches = sum(sum(m.fetch_counts.values()) for m in metrics)
            self.assertEqual(total_claims, cfg.num_processes * cfg.num_steps * cfg.batches_per_step)
            self.assertEqual(total_fetches, total_claims + 1)  # exactly one retry
            self.assertEqual(sum(m.drops for m in metrics), 1)

    def test_pin_deliveries_never_leak(self):
        cfg = _cfg(drop=(0, job_block_id(3, 1, 0, _cfg())))
        s = _schedule()
        ds, _ = run_job(cfg, s, PIN)
        self.assertTrue(all(d.fetched_version == d.spec.version for d in ds))
        refills = [d for d in ds if d.is_refill]
        self.assertEqual(len(refills), 1)

    def test_live_mode_diverges_and_pin_does_not(self):
        cfg = _cfg(drop=(0, job_block_id(3, 1, 0, _cfg())))
        s = _schedule()
        pin_log = train_job(run_job(cfg, s, PIN)[0], cfg, s)
        live_log = train_job(run_job(cfg, s, LIVE)[0], cfg, s)
        oracle = oracle_job(cfg, s)
        self.assertEqual(pin_log.final_snapshot, oracle.final_snapshot)
        self.assertNotEqual(live_log.final_snapshot, oracle.final_snapshot)

    def test_batch_versions_follow_schedule_under_both_modes(self):
        cfg = _cfg(drop=(0, job_block_id(3, 1, 0, _cfg())))
        s = _schedule()
        for mode in (PIN, LIVE):
            log = train_job(run_job(cfg, s, mode)[0], cfg, s)
            for record in log.batches:
                self.assertEqual(record.version, s.version_for_step(record.step))


class RecoveryTests(unittest.TestCase):
    def test_checkpoint_replay_is_exact(self):
        cfg = _cfg(drop=(0, job_block_id(3, 1, 0, _cfg())))
        s = _schedule()
        log = train_job(run_job(cfg, s, PIN)[0], cfg, s)
        for index in (0, 3, len(log.batches) - 2):
            model = LinearSoftmax()
            model.load_snapshot(log.batches[index].params_after, log.batches[index].step)
            recovered = replay_from_state(log, model, start=index + 1)
            self.assertEqual(recovered.final_snapshot, log.final_snapshot)
            self.assertEqual(
                [b.params_after for b in recovered.batches],
                [b.params_after for b in log.batches[index + 1:]],
            )

    def test_recovery_distribution_matches_recorded_stream(self):
        cfg = _cfg(drop=(0, job_block_id(3, 1, 0, _cfg())))
        s = _schedule()
        ds, _ = run_job(cfg, s, PIN)
        log = train_job(ds, cfg, s)
        # A refilled block must contribute exactly the samples the pinned version
        # produces; the post-switch distribution must match the oracle's.
        refilled = [d for d in ds if d.is_refill]
        self.assertEqual(len(refilled), 1)
        pinned = refilled[0].spec
        self.assertEqual(
            refilled[0].samples,
            sample_block(pinned, s.weights_for_version(pinned.version), seed=cfg.seed, samples_per_block=cfg.samples_per_block),
        )
        post = [b for b in log.batches if b.step >= s.switch_step]
        oracle_post = [b for b in oracle_job(cfg, s).batches if b.step >= s.switch_step]
        self.assertEqual(
            [b.class_histogram for b in post], [b.class_histogram for b in oracle_post]
        )


class OverheadTests(unittest.TestCase):
    def test_pin_adds_only_per_block_metadata(self):
        cfg = _cfg()
        s = _schedule()
        _, pin_m = run_job(cfg, s, PIN)
        _, live_m = run_job(cfg, s, LIVE)
        pin_o = buffer_overhead(cfg, PIN, pin_m)
        live_o = buffer_overhead(cfg, LIVE, live_m)
        self.assertEqual(pin_o.peak_payload_bytes, live_o.peak_payload_bytes)
        self.assertEqual(live_o.peak_meta_bytes, 0)
        self.assertGreater(pin_o.peak_meta_bytes, 0)
        self.assertEqual(pin_o.per_block_payload_bytes, cfg.samples_per_block * SAMPLE_BYTES)


class ReportTests(unittest.TestCase):
    def test_report_is_written_and_self_consistent(self):
        cfg = _cfg(drop=(0, job_block_id(3, 1, 0, _cfg())))
        s = _schedule()
        report = run_report(cfg, s)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(report, f)
            with open(path, encoding="utf-8") as f:
                loaded = json.load(f)
        self.assertTrue(loaded["comparison"]["order_matches_oracle"][PIN])
        self.assertTrue(loaded["comparison"]["batch_versions_match_oracle"][PIN])
        self.assertEqual(loaded["comparison"]["max_abs_final_param_diff_vs_oracle"][PIN], 0.0)
        self.assertTrue(all(loaded[mode]["recovery"]["final_snapshot_matches"] for mode in (PIN, LIVE)))
        pin_leaks = loaded[PIN]["version_pinning"]["leaked_blocks"]
        live_leaks = loaded[LIVE]["version_pinning"]["leaked_blocks"]
        self.assertEqual(pin_leaks, [])
        self.assertTrue(len(live_leaks) >= 1)
        self.assertLess(
            loaded[LIVE]["overhead"]["peak_meta_bytes"],
            loaded[PIN]["overhead"]["peak_meta_bytes"],
        )


if __name__ == "__main__":
    unittest.main()
