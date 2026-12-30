# Documentation index

Start at root [AGENTS.md](../AGENTS.md) and [README.md](../README.md). Read only the files relevant to your task.

## Core guides

| File | Scope |
| --- | --- |
| [VISION.md](VISION.md) | Product destination, hard design principles, and non-goals |
| [STATUS.md](STATUS.md) | Current integration state, known limits, and unmeasured areas |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Crate map, neural tick, biology/aging, clearance, voxel startup, persistence |
| [ROADMAP.md](ROADMAP.md) | Priorities from care loop and Creature English to brain scaling and `AOA-DEF-005` |
| [BRAIN_SCALING_AND_EVOLUTION_PLAN.md](BRAIN_SCALING_AND_EVOLUTION_PLAN.md) | Staged brain-expansion order, live-world evolution epochs, inter-layer hooks, and developmental pruning |
| [NEUROCHEMICAL_CONTRACT.md](NEUROCHEMICAL_CONTRACT.md) | `N2048` 16-channel chemical-to-behavior API, priority rules, `n288..n303` relay bank, and Bio-Steering gate |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Windows commands, controls, check suites, headless tracing, GPU benchmarks |
| [REFERENCE.md](REFERENCE.md) | Grounded sensing/Eat/Play/steering rules, `BrainScaleTier`, inheritance, SLM, archive rules |
| [EVIDENCE.md](EVIDENCE.md) | Evidence standards, honest failure states, and historical campaign links |
| [LANTERN_GARDEN.md](LANTERN_GARDEN.md) | Minimal on-screen text, Hand care loop, kinship album, orchard, field camera, nursery art |
| [FRONTEND_WORLD_SPEC.md](FRONTEND_WORLD_SPEC.md) | Exhaustive frontend, island map (14 locations), flora, foods, wildlife, objects, and game-loop spec |
| [AGENTS.md](AGENTS.md) | Documentation maintenance rules |

## Workflows and evidence

| Question | Start here |
| --- | --- |
| What governs the organism? | [Architecture and diagrams](architecture/README.md) · [Grounded hazard contact](physics/grounded-hazard-contact.md) |
| How do I train or resume? | [Training workflows](training/README.md) · [Current checkpoint](training/current-checkpoint.md) |
| Which benchmark applies? | [N2048 survival](benchmarks/n2048-survival.md) · [Qualia capability v3](benchmarks/qualia-capability-v3/README.md) · [Lifelong habitats](benchmarks/qualia-lifelong-habitats.md) |
| What changed in recovery? | [Awake rest and fatigue relief](experiments/recovery/awake-rest-v1-fatigue-relief.md) · [Two waking timers](experiments/recovery/waking-timers-v1-body-calibration.md) |
| Which learning changes helped? | [Joint membership, negative CPU pilot](experiments/learning/2182-joint-membership-cpu-negative-result.md) · [Oja drift at zero credit](experiments/learning/2026-10-20-oja-zero-credit-drift-fix.md) |
| What was tested at birth? | [Founder sensing and newborn pain fixes](experiments/development/2026-10-20-founder-sensing-and-newborn-pain-fixes.md) · [Group-50 test protocol](experiments/training/2026-10-19-group50-shared-habitat-test-protocol.md) |
| Where does runtime go? | [Time ledger](performance/time-ledger.md) · [Continuous runtime](performance/continuous-runtime-profile.md) · [CPU training measurements](performance/cpu-training/) · [Replay preparation](performance/replay/) |
| Which CPU studies are opt-in? | [Foraging](research/foraging/) · [Navigation](research/navigation/) · [Policy calibration](research/policy-calibration/retained-parent-corner-tournament.md) · [Age policy](research/lifespan/retained-age-policy-forks.md) |

Use [status](STATUS.md) for integration decisions and [evidence standards](EVIDENCE.md) for what a run establishes. Dated results apply to the revisions they tested.
