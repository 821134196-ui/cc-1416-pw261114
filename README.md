# Step-pinned distributed sampler

A distributed sampling layer that sits in front of a lightweight training
runner.  Each sampler process owns its own blocks, prefetches them on
background threads, and the job switches from weight set 1 to weight set 2 at
an exact training step.  The design goal is the one property that is easy to
get wrong once prefetch and a mid-run switch coexist:

> A block that belongs to an *old* training step must keep using the *old*
> weights, even if it is re-fetched long after the job has switched.

## Layout

```
sampler/
  weights.py    WeightSet, SwitchSchedule (version_for_step is the truth)
  prefetch.py   BlockPrefetcher: bounded buffer, pin/live binding, drop+refill
  data.py       deterministic synthetic samples keyed by (seed, block, version)
  trainer.py    LinearSoftmax + TrainingLog + checkpoint replay
  job.py        JobConfig, per-process execution, train_job, oracle_job, overhead
  cli.py        python -m sampler.cli -> artifacts/report.json
tests/
  test_sampler.py   contract tests (stdlib unittest, no third-party deps)
```

## Design

**Version pinning.** A `BlockSpec` is `(block_id, step, version)` where
`version = schedule.version_for_step(step)`.  It is resolved once, at
`claim` time, and never recomputed from wall-clock or "current" sampler state.
The prefetcher fetches with `schedule.weights_for_version(spec.version)`.

**Concurrent prefetch.** Each process runs a bounded pipeline: at most
`depth` blocks are claimed but not yet consumed, materialised by `workers`
background threads.  The consumer pops blocks in plan order.

**Single-block loss.** `drop(block)` removes that block from the ready buffer and
re-queues it under the same `BlockSpec`.  Retries sit behind all
already-claimed forward work, so exactly one block is re-materialised and the
rest of the pipeline is untouched (`fetch_counts` proves this: exactly one id
goes from 1 to 2).

**Two policies for comparison.**

| Mode | Version source | Refill behaviour |
|---|---|---|
| `pin` (batch-bound) | block's step, resolved at claim | same pinned version |
| `live` (job-global) | job epoch at fetch time | whatever epoch is live at refill |

The `live` baseline is driven by `LiveEpoch`: it advances when that worker fetches
a block whose step is at or after the switch, i.e. the moment new weights have
landed in a worker that may still hold old-epoch payloads.

`live` stores no per-block version, so it is cheaper, but a retry of an
old-epoch block that runs after the switch pulls in new weights.

**Verification is against the actual run.** The report is produced by real
training over the delivered blocks; nothing is asserted from a formula.
`oracle_job` is an independent no-prefetch stream used as the reference.

## Run

```bash
python3 -m sampler.cli --out artifacts/report.json --drop-process 0
python3 -m unittest discover -s tests -v
```

The CLI defaults are chosen so the injected loss lands on the last block of the
last pre-switch step (`switch_step=4`, 3 processes, 2 batches/step → block 21
of process 0).

## What the current report shows

From `artifacts/report.json` (3 processes × 8 steps × 2 batches, 8 samples/block,
depth 6, one lost block on process 0):

```
order_matches_oracle              pin: True     live: True
batch_versions_match_oracle       pin: True     live: True
max|final params - oracle|        pin: 0.0      live: 0.01823
post-switch class-0 mean share    pin: 0.901    live: 0.849   (oracle 0.901)
leaked blocks                     pin: 0        live: 4
```

- Sample order is identical to the oracle under both policies (that part was
  already correct), and every batch's *bound* version follows the schedule.
- Under `pin`, final parameters are bit-identical to the oracle; the refilled
  block (id 21, step 3) is byte-identical to the lost payload and uses version 1.
- Under `live`, the refill of block 21 uses version 2, and because retries are
  deprioritised behind the next epoch's forward work, blocks 24–26 of step 4
  are fetched with version 1 while queued before the switch.  That crosses the
  step→version binding in both directions and moves the post-switch class
  distribution from 0.901 to 0.849, with final parameters differing by up to
  0.018.
- Recovery: restoring the checkpoint from any recorded batch and replaying the
  recorded sample stream reproduces the final parameters exactly in both modes.

## Buffer overhead

Payload bytes are identical by construction.  The only difference is metadata:
`pin` keeps `(block_id, step, version)` per buffered block (**12 bytes/block**;
72 bytes at peak over 6 in-flight blocks/process × 3 processes), `live` keeps
zero.  That is the price of correctness here: 0.9% of payload at these sizes,
and it scales with buffer depth, not run length.  Note the comparison is
deliberately generous to `live` — it ignores the global epoch synchronisation
that `live` would need instead.
