# Current status

**22 December 2026 · Research alpha** · Source reviewed through `3d25de6e`. New Game defaults to **Nano512** on `GroundedTerrainVisionV1`. The Standard2048 candidate **R83 remains unqualified**. The immediate goal is a population that feeds, rests, matures and reproduces without assistance across unfamiliar Islands.

## Integration summary

| Area | Implemented behavior |
| --- | --- |
| Gameplay | The [GPU brain](ARCHITECTURE.md) runs unthrottled (`BrainActivityPolicyV1::production_v2`) with zero production cognitive energy debit, selects actions and speech, and learns from channel-specific sealed outcomes. The world validates single-step atomic acquire+bite `Eat`, Play-on-pickup, safe grounded hand placement, real obstacle/hazard clearance and contact radii, sleep/rest/soothing healing rules, and deduplicated spatial speech with peer-reply cooldown. A missing GPU stops cognition. The local language model can assist with translation. |
| Island | New games and [survival trials](benchmarks/n2048-survival.md) use `nursery-grove-v5` with 476 edible items at startup, natural regrowth, visible/smellable wildlife hazards, and lifecycle cleanup across death, egg hatching/rescue, and composted orchard beds. The [chemical contract](NEUROCHEMICAL_CONTRACT.md) keeps retired drive slot `drive_ext1` at zero for checkpoint compatibility. |
| Families | Reproductive drive stays off before puberty. Fresh founders use mating-inhibitor retention codon `32` (`3d25de6e`). Same-tick multi-pair adult conception respects barriers, maturity, and consent. Pregnancy lasts 600 ticks, followed by up to 1,200 ticks of incubation. The default hatch limit is 24 living creatures. Ready eggs wait at capacity. Ordinary play allows mutation. |
| Creature editor | [Ferracotta 0.2.0](../scripts/ferracotta/ALIFE.md) is built into the Island frontend, with Studio editing separated from animated kiln firing (`16e0527e`). Kilnkin inherit their parents’ forms. Players can [edit a clay ball at the kiln](../README.md#clay-families-and-buildings) and pass the artwork to descendants without changing the creature’s biology. |
| Care and presentation | [Lantern Garden](LANTERN_GARDEN.md) includes hand care (sleep/hearing/touch gated), an orchard, a kinship album, dual-lane speech translation, and a field camera. The [Shaper](../README.md#shape-the-island) opens with F9 for buildings, paths, planting, model previews, and terrain. [Windows builds](DEVELOPMENT.md) use Rust 1.100.1, Bevy 0.20.1 and wgpu 30.0.2 with Vulkan by default. |
| Persistence | `GeneticRebuild` reconstructs from the genome and foundation. `DurableLearnedFounder` carries consolidated learning into a new life. `ExactResume` restores the same individual from a sealed GPU checkpoint (including v1→v2 activity policy upgrade). See [checkpoint and archive semantics](ARCHITECTURE.md). |

## Cognition and training

Production admits N512, N1024 and N2048. The [bundled terrain founder](../assets/founders/terrain-care-n2048-v3/README.md) is experimental and separate from R83. [Larger brains](BRAIN_SCALING_AND_EVOLUTION_PLAN.md) remain research targets. Offline training supports an opt-in CPU backend. Follow the [current checkpoint guide](training/current-checkpoint.md) for publication and recovery.

Standard2048 now expresses inherited circuit settings at birth and protects motor width, learned connections, memory, and learning on new spontaneous mutations. A living creature retains its own learned weights and memory on restore. The [gene audit](benchmarks/n2048-genetic-expression.md) records which settings affected the measured behavior.

## Measured R83 survival

All runs below used the same R83 checkpoint (`1871203b747d`) on an RTX 3050 with Vulkan, four juvenile founders, natural supplies, lifetime learning, and mutations disabled.

| Build & protocol | Reflexes / 25 | Transfer / 15 | Island / 60 | Total / 100 |
| --- | ---: | ---: | ---: | ---: |
| Before inherited circuit changes (`366f340e`, rooms rev 4, `v1`) | 25 | 15 | 45 | 85.00 |
| With inherited circuit changes (`2afb0a7e`, rooms rev 4, `v1`) | 25 | 14.75 | 45 | 84.75 |
| Combined gameplay rules + low-friction ATP (`eb20480c`, rooms rev 5, `v2`, before `9ceb275b`/`b0c09fa3`) | 20.00 | 10.875 | 60.00 | 90.875 |
| Current combined tree (`3d25de6e` / `1f7e5a86`, rooms rev 5, `single_eat_acquire_first_bite_v1`, `v2`, rooms-only re-check) | 25.00 | 14.50 | *unrerun* | *39.50 / 40* |

- **Rooms (`3d25de6e` / `1f7e5a86`).** All 25/25 reflexes (`flinch` 4/4, `play` 2/2) and 16/16 detours (`wide_two_turn_maze`, `doorway_chambers`, `dogleg_corridor`, `u_detour` all 4/4) passed with zero deaths. The sole remaining room miss is `get_food` (`requests = 0.50/1.00`), which is intentional under `single_eat_acquire_first_bite_v1` because R83 responds with `Eat` instead of `Grab`.
- **Island (`eb20480c`, prior to `9ceb275b`/`b0c09fa3`).** Both 18,000-tick public seeds (`21419` and `53047`) scored 60.0/60.0 with 0 deaths across all 48 creatures (24/24 alive at tick 18,000, Gen 4 reached on both seeds, ~99% eat success). A matched public Island re-run on `3d25de6e` is still needed to confirm parity after the final contact/velocity/smell ABI refinement.
- **Historical comparison (`366f340e` vs `2afb0a7e`).** Archived in [matched public run](benchmarks/n2048-r83-expression-results.json) and [paired memory tests](benchmarks/n2048-r83-concept-control.md).

## Open TODOs and known limits

- **Live audio test (TODO — piggyback on next test run).** Run a live audio verification pass covering player care cues, speech dedupe, chimes, and sanctuary audio the next time tests are run for another reason; automated `b0c09fa3` integration verification ran silent CPU/ECS suites only.
- **Live play (TODO).** Verify the full family lifecycle through ageing, death, archive and fresh-process reload, including retained learning. First-time use of the care controls, Shaper, and embedded Studio/Kiln editor still needs a live playtest on `3d25de6e`.
- **Brain-training follow-ups (TODO, tracked in lab notebook).** (1) Train the next candidate brain to use `Grab` rather than `Eat` for `"get food"` under `single_eat_acquire_first_bite_v1` (R83 scores `0/4`). (2) Move grounded object velocity units and observer gaze-frame alignment (`GROUNDED_VELOCITY_CEILING`) into a new versioned sensor profile paired with a freshly trained brain; existing profiles stay at `4.0` / world-frame to protect frozen checkpoints (stale velocity on sleep/stationary ticks is already fixed).
- **Deployment & qualification (TODO).** Re-run matched public Islands on `3d25de6e` and complete full [qualification](benchmarks/n2048-survival.md) across all criteria on 290 room trials and five Islands, including three blind seeds. Survival with mutations enabled needs separate evidence.
- **Performance (TODO).** The [50-creature target](ROADMAP.md) of 20 FPS with 20 Hz simulation and cognition remains unverified at 1080p on the i7-3770K, 32 GB RAM and RTX 3050 8 GB. The separate goal of smooth 60 FPS rendering in ordinary play also needs a live measurement.
- **Release (TODO).** Packaging, observed care and learning, restart persistence, measured performance and the owner’s release decision remain open. [Evidence](EVIDENCE.md) records the scope of historical tests.
