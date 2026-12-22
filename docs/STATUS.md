# Current status

**22 December 2026 · Research alpha** · Source reviewed through `3a67851d`. New Game defaults to **Nano512**. The Standard2048 candidate **R83 remains unqualified**. The immediate goal is a population that feeds, rests, matures and reproduces without assistance across unfamiliar Islands.

## Integration summary

| Area | Implemented behavior |
| --- | --- |
| Gameplay | The [GPU brain](ARCHITECTURE.md) selects actions and speech and learns from sealed outcomes. The world validates actions and carries speech spatially. A missing GPU stops cognition. The local language model can assist with translation. |
| Island | New games and [survival trials](benchmarks/n2048-survival.md) use `nursery-grove-v5` with 476 edible items at startup and natural regrowth. The [chemical contract](NEUROCHEMICAL_CONTRACT.md) keeps retired drive slot `drive_ext1` at zero for checkpoint compatibility. |
| Families | Reproductive drive stays off before puberty. Pregnancy lasts 600 ticks, followed by up to 1,200 ticks of incubation. The default hatch limit is 24 living creatures. Ready eggs wait at capacity. Ordinary play allows mutation. |
| Creature editor | [Ferracotta 0.2.0](../scripts/ferracotta/ALIFE.md) is built into the Island frontend. Kilnkin inherit their parents’ forms. Players can [edit a clay ball at the kiln](../README.md#clay-families-and-buildings) and pass the artwork to descendants without changing the creature’s biology. |
| Care and presentation | [Lantern Garden](LANTERN_GARDEN.md) includes hand care, an orchard, a kinship album and a field camera. The [Shaper](../README.md#shape-the-island) opens with F9 for buildings, paths, planting and terrain. [Windows builds](DEVELOPMENT.md) use Rust 1.100.1, Bevy 0.20.1 and wgpu 30.0.2 with Vulkan by default. |
| Persistence | `GeneticRebuild` reconstructs from the genome and foundation. `DurableLearnedFounder` carries consolidated learning into a new life. `ExactResume` restores the same individual from a sealed GPU checkpoint. See [checkpoint and archive semantics](ARCHITECTURE.md). |

## Cognition and training

Production admits N512, N1024 and N2048. The [bundled terrain founder](../assets/founders/terrain-care-n2048-v3/README.md) is experimental and separate from R83. [Larger brains](BRAIN_SCALING_AND_EVOLUTION_PLAN.md) remain research targets. Offline training supports an opt-in CPU backend. Follow the [current checkpoint guide](training/current-checkpoint.md) for publication and recovery.

Standard2048 now expresses inherited circuit settings at birth. A living creature retains its own learned weights and memory on restore. The [gene audit](benchmarks/n2048-genetic-expression.md) records which settings affected the measured behavior.

## Measured R83 survival

The [matched public run](benchmarks/n2048-r83-expression-results.json) used the same R83 checkpoint on an RTX 3050 with Vulkan. Each build ran 116 room trials at revision 4 and two 18,000-tick Islands with four juvenile founders, natural supplies, lifetime learning and mutations disabled.

| Build | Reflexes / 25 | Transfer / 15 | Island / 60 | Total / 100 |
| --- | ---: | ---: | ---: | ---: |
| Before inherited circuit changes (`366f340e`) | 25 | 15 | 45 | 85.00 |
| With inherited circuit changes (`2afb0a7e`) | 25 | 14.75 | 45 | 84.75 |

- **Navigation.** The second build missed one left-hand U-shaped detour. [Paired memory tests](benchmarks/n2048-r83-concept-control.md) recovered it when both old memory limits were restored. Those tests did not measure reproduction.
- **Survival.** On the second build, seed 21419 reached generation five with 15 alive. On 53047, two founders starved and only one second-generation child hatched. Both builds missed the two-child minimum on 53047. Neither recorded reproductive drive before puberty.

## Known limits and unmeasured behavior

- **Deployment.** The earlier 99.99 was a public score on different binaries. [Qualification](benchmarks/n2048-survival.md) requires all criteria across 290 room trials and five Islands, including three fresh seeds. It covers the exact checkpoint under those conditions. Survival with mutations enabled needs separate evidence.
- **Live play.** Verify the full family lifecycle through ageing, death, archive and fresh-process reload, including retained learning. First-time use of the care controls and embedded editor still needs a playtest on this revision.
- **Performance.** The [50-creature target](ROADMAP.md) of 20 FPS with 20 Hz simulation and cognition remains unverified at 1080p on the i7-3770K, 32 GB RAM and RTX 3050 8 GB. The separate goal of smooth 60 FPS rendering in ordinary play also needs a live measurement.
- **Release.** Packaging, observed care and learning, restart persistence, measured performance and the owner’s release decision remain open. [Evidence](EVIDENCE.md) records the scope of historical tests.
