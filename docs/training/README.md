# Offline training & evaluation guides

Offline GPU and opt-in CPU training execute the same compiled neural/learning semantics as gameplay while keeping optimizer state, training targets, and auxiliary heads out of player saves. Report CPU results separately from GPU results.

## Active workflows

Use the [N2048 survival benchmark](../benchmarks/n2048-survival.md) to evaluate Standard2048 candidates. Only its full qualification run can mark a brain ready for Island deployment.

| Guide | Purpose |
| --- | --- |
| [current-checkpoint.md](current-checkpoint.md) | **Canonical native serial workflow** (`scripts/run_current_care.py`, self-contained `current.alife-checkpoint` replacing legacy history retention) |
| [cpu-care-rounds.md](cpu-care-rounds.md) | Cooperative CPU care rounds (`train_cpu_care_round`), matched serial comparisons (`compare_cpu_care_rounds.py`), and feeding/relocation diagnostic schemas |
| [continuous-world.md](continuous-world.md) | Continuous-world training host and care assistance boundaries |
| [resident-serial.md](resident-serial.md) | Resident serial training lane atop continuous-world |
| [same-individual-ppo.md](same-individual-ppo.md) | Native same-individual PPO (`--resident-continuous`) and opt-in safe-food imitation |
| [simulator-rehearsal.md](simulator-rehearsal.md) | Offline simulator-based varied rehearsal (`rehearse_n2048_care`) |
| [foundation-checkpoint-assessment.md](foundation-checkpoint-assessment.md) | Matched fresh foundation-checkpoint comparison (`compare_foundation_probes.py`) |
| [../benchmarks/qualia-lifelong-habitats.md](../benchmarks/qualia-lifelong-habitats.md) | Disclosed cross-save lifelong habitat protocols (`run_qualia_lifelong.py`) |

## Specialized protocols & historical notes

- [cpu-cadence.md](cpu-cadence.md) — Opt-in CPU memory/topology cadence parity
- [night-temporary-frontier.md](night-temporary-frontier.md) — Bounded night-frontier protocol (`--preserve-final-private-life` seam; host journal runtime unimplemented)
- [terminal-attempt.md](terminal-attempt.md) — Terminal-attempt accounting rules
- [compressed-checkpoint-evidence-v1.md](compressed-checkpoint-evidence-v1.md) — Opt-in `.cp.zst` evidence envelope API (`LocalEvidence`)
- [explicit-new-life.md](explicit-new-life.md) — Explicit new-life cohort semantics
- [Group-50 shared habitat test protocol](../experiments/training/2026-10-19-group50-shared-habitat-test-protocol.md) — October 19, 2026
