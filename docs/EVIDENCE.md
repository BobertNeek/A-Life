# Evidence

## Principle

Evidence supports only the claim it causally measures. A unit test proves its fixture, preflight proves preflight, and a screenshot proves one rendered frame; none alone proves an end-to-end GPU organism loop.

## Reproducing a result

Include enough context to reproduce and interpret the run: source revision, config, inputs, command, outcome, and uncertainty. Hardware measurements require device, backend, workload, timings, and memory use; continuation/recovery runs retain package identities and integrity checks. Existing codecs and logs suffice—no new receipt schema is required per change.

Match the check to the claim: save/load needs restore verification, GPU changes need real device execution, learning claims need unprompted later behavior, and UI/control changes need live application observation. Older results stay bound to their original revision and do not automatically certify `HEAD`.

## Honest status terms

| Term | Meaning |
| --- | --- |
| `Pass` | Named checks passed for the stated claim |
| `Blocked` | Ran far enough to observe a failing or missing prerequisite |
| `Unavailable` | Required hardware or service could not execute (never fallback success) |
| `Unknown` | Evidence does not measure the value (never zero) |
| `Missed` | Expected observation was not produced |

Never convert `Blocked`, `Unavailable`, `Unknown`, or `Missed` into `Pass` via imputation, relabeling, CPU substitution, or omission.

## Historical records (context only; non-gating)

### Retired EI campaigns (preserved in Git history)
- [EI0 lifecycle & GPU battery](https://github.com/BobertNeek/A-Life/blob/168ff7867f7b761365a67cc5320187f0fc97a1ef/crates/alife_tools/reports/ei0_exit_gate_report.json) (`ab806c2c`): 8 founders, 14 live organisms, 3 generations, 128 post-restore ticks, tamper rejection, 15 challenge worlds (92 GPU dispatches each, RTX 3050/Vulkan). Bounded lifecycle/save check, not an autonomous game.
- [EI0 heuristic fixture](https://github.com/BobertNeek/A-Life/blob/168ff7867f7b761365a67cc5320187f0fc97a1ef/crates/alife_tools/reports/ei0_real_fixture_report.json): deterministic `HeuristicBaseline` tooling check, not neural intelligence.
- [EI1 report](https://github.com/BobertNeek/A-Life/blob/168ff7867f7b761365a67cc5320187f0fc97a1ef/crates/alife_tools/reports/era1_promotion_report.json) & [sidecar](https://github.com/BobertNeek/A-Life/blob/168ff7867f7b761365a67cc5320187f0fc97a1ef/crates/alife_tools/reports/era1_trial_evidence.jsonl.zst) (`cb3c8dd`): 2,640 descendant receipts, 52,800 GPU dispatches (RTX 3050/Vulkan); verdict `Blocked` (`NonPositiveIntact`, `ControlNotWorseForEveryCell`, `ControlMarginBelowMinimum`, plateau unknown).

### Earlier care, training & review context
- [Core game-loop plan](https://github.com/BobertNeek/A-Life/blob/f49bc8d94b6f2733bb2fcaa59f10bd5267a079de/docs/core-game-loop-plan-2026-09-20.md), [training regimen](https://github.com/BobertNeek/A-Life/blob/f49bc8d94b6f2733bb2fcaa59f10bd5267a079de/docs/n2048-care-training-regimen-2026-09-21.md), [operator guide](https://github.com/BobertNeek/A-Life/blob/f49bc8d94b6f2733bb2fcaa59f10bd5267a079de/docs/n2048-training-operator.md) (bounded checks on original source; raw `target/` paths are local to originating machine).
- [Oct 1 CPU preparation](https://github.com/BobertNeek/A-Life/blob/f49bc8d94b6f2733bb2fcaa59f10bd5267a079de/docs/performance/20261001-cpu-preparation.md), [Oct 1 cloud validation](https://github.com/BobertNeek/A-Life/blob/f49bc8d94b6f2733bb2fcaa59f10bd5267a079de/docs/reviews/2026-10-01-cloud-validation.md), [exact-population checkpoint decision](https://github.com/BobertNeek/A-Life/blob/f49bc8d94b6f2733bb2fcaa59f10bd5267a079de/docs/performance/exact-population-checkpoint-design.md), [recovered review outcomes](https://github.com/BobertNeek/A-Life/blob/f49bc8d94b6f2733bb2fcaa59f10bd5267a079de/docs/reviews/2026-09-11-recovered-review-outcomes.md).
