# Current status

**24 December 2026 · Research alpha** · Source updated past `fd3b5af4`. New Game now defaults to certified **Standard2048 (`R86`, `17ecdfcb365e`)** on `GroundedTerrainVisionV1`, launching two chemistry-driven rival founding breeds (**Hearthkin** and **Bramblekin**) that share the exact same trained `Standard2048` brain (`assets/founders/standard-n2048-r86/`). `Nano512`, `builtin-standard2048`, custom `n2048:` germlines, promoted breeds, and existing saves remain supported.

## Integration summary

| Area | Implemented behavior |
| --- | --- |
| Gameplay | The [GPU brain](ARCHITECTURE.md) runs unthrottled (`BrainActivityPolicyV1::production_v2`) with zero production cognitive energy debit, selects actions and speech, and learns from channel-specific sealed outcomes. The world validates single-step atomic acquire+bite `Eat`, Play-on-pickup, safe grounded hand placement, real obstacle/hazard clearance and contact radii, sleep/rest/soothing healing rules, and deduplicated spatial speech with peer-reply cooldown. Opt-in biochemical flow provenance accounting (`advance_with_trace`) is available in `alife_core` with zero overhead on ordinary gameplay ticks (`6515d24a`). A missing GPU stops cognition. The local language model can assist with translation. |
| Island | New games and [survival trials](benchmarks/n2048-survival.md) use `nursery-grove-v5` with 476 edible items at startup, natural regrowth, visible/smellable wildlife hazards, and lifecycle cleanup across death, egg hatching/rescue, and composted orchard beds. The [chemical contract](NEUROCHEMICAL_CONTRACT.md) keeps retired drive slot `drive_ext1` at zero for checkpoint compatibility. |
| Families & Breeds | Default New Game starts with four juvenile founders (`Hearthkin` M+F and `Bramblekin` M+F) sharing the identical certified `R86` `Standard2048` brain (`32,768` weights, `512` dendritic branches) while differing in inherited chemistry, appearance hue, lineage ID, and diploid `KinScentLoci`. Nearby kin soothe; unfamiliar rivals trigger mild cortisol/fear (`social_disapproval_v1`) that fades into learned `PeerScentFamiliarity` through shared proximity (persisted in saves). Close-relative mating stays unblocked. Reproductive drive stays off before puberty, fresh founders use mating-inhibitor retention codon `32` (`3d25de6e`), pregnancy lasts 600 ticks, incubation up to 1,200 ticks, default hatch cap is 24 living creatures, and ordinary play allows mutation. |
| Creature editor | [Ferracotta 0.2.0](../scripts/ferracotta/ALIFE.md) is built into the Island frontend, with Studio editing separated from animated kiln firing (`16e0527e`) and presentation-only body-language, drowsiness/eyelid, jaw/yawn, and grounded foot-contact polish (`6515d24a`). Kilnkin inherit their parents’ forms. Players can [edit a clay ball at the kiln](../README.md#clay-families-and-buildings) and pass the artwork to descendants without changing the creature’s biology. |
| Care and presentation | [Lantern Garden](LANTERN_GARDEN.md) includes hand care (sleep/hearing/touch gated), an orchard, a kinship album, dual-lane speech translation, and a field camera. The [Shaper](../README.md#shape-the-island) opens with F9 for buildings, paths, planting, model previews, and terrain. [Windows builds](DEVELOPMENT.md) use Rust 1.100.1, Bevy 0.20.1 and wgpu 30.0.2 with Vulkan by default. |
| Persistence | `GeneticRebuild` reconstructs from the genome and foundation. `DurableLearnedFounder` carries consolidated learning into a new life. `ExactResume` restores the same individual from a sealed GPU checkpoint (including v1→v2 activity policy upgrade and `PeerScentFamiliarity` persistence). See [checkpoint and archive semantics](ARCHITECTURE.md). |

## Cognition and training

Production admits N512, N1024 and N2048. Certified **Standard2048 (`R86`)** is bundled as a compact `878 KB` acquired-state-free germline in [`assets/founders/standard-n2048-r86/`](../assets/founders/standard-n2048-r86/README.md) with pinned `blake3` hashes. The separate [bundled terrain founder](../assets/founders/terrain-care-n2048-v3/README.md) remains experimental. [Larger brains](BRAIN_SCALING_AND_EVOLUTION_PLAN.md) (`N4096+`) remain research targets. Offline training supports an opt-in CPU backend. Follow the [current checkpoint guide](training/current-checkpoint.md) for publication and recovery.

Standard2048 expresses inherited circuit settings at birth and bounds 24 brain loci for new spontaneous mutations (`8b887b3f`) to protect motor width, learned connections, memory, and learning without freezing evolution. A living creature retains its own learned weights and memory on restore. The [gene audit](benchmarks/n2048-genetic-expression.md) records which settings affected measured behavior.

## Measured Standard2048 survival & certification

All `fd3b5af4` runs below used `n2048-survival-v2`, `ROOM_REVISION = 5`, `single_eat_acquire_first_bite_v1`, `nursery-grove-v5`, `BrainActivityPolicyV1::production_v2`, four juvenile founders per Island, natural supplies, lifetime learning, and mutations disabled in benchmark scoring (separate mutations-ON evidence below).

| Candidate & build / protocol | Mode | Reflexes / 25 | Transfer / 15 | Island / 60 | Total / 100 |
| --- | --- | ---: | ---: | ---: | ---: |
| `R83` (`1871203b747d`, `fd3b5af4`, Colab L4) | `--public-full` (3 matched rounds) | 25.00 | 14.50 | 60.00 | 99.50 |
| `R84` (`cae370163e17`, `fd3b5af4`, Colab L4) | `--public-full` (3 matched rounds) | 25.00 | 15.00 | 60.00 | 99.99 |
| `R84` (`cae370163e17`, `fd3b5af4`, Colab L4) | `--qualify` (2 public + 3 blind) | 24.80 | 14.70 | 60.00 | 99.50 |
| `R85` (`e3014ffede74`, `fd3b5af4`, Colab T4) | `--qualify` (2 public + 3 blind) | 25.00 | 14.90 | 60.00 | 99.90 |
| **`R86` (`17ecdfcb365e`, `fd3b5af4`, Colab T4)** | **`--qualify` (2 public + 3 fresh blind)** | **25.00** | **15.00** | **60.00** | **100.00** |

- **Official blind qualification (`R86`, `fd3b5af4`).** Scored **`100 / 100` (`deployment_ready: true`, `room_deaths: 0`, `blockers: []`, all 25/25 skills `100%`)** across `290` room trials and `5 × 18,000`-tick Islands (`2` public + `3` fresh blind seeds `>= 1,000,000`). Fixes vs `R83`: sparse `n1741` `"get food"` `Grab` vs `Eat` edges (`R84`), deep-blue hazard `flinch` protection via `n1790`/`n1780` (`R85`), and mirrored `[277]/[287]` wall-tangent brake tuning (`R86`, `0` decoder edits, `512/512` branches).
- **Separate ordinary mutations-ON multigeneration verification (`R86`, `8b887b3f` 24-locus bounds).** Passed **6/6 Islands** (`4 × 4-founder / 18,000-tick` reaching Gen 3–4 + `2 × 8-founder / 30,000-tick` reaching Gen 3): `24/24` alive on every world (`144/144` total), **`1,538` spontaneous mutations**, `0` extinctions, `0` runtime errors. All 6 matched `R86` vs `R85` Island pairs also finished `24/24` alive (`R86` Gen 5 / Gen 4, `0` errors).
- **Historical comparison (`366f340e` vs `2afb0a7e`).** Archived in [matched public run](benchmarks/n2048-r83-expression-results.json) and [paired memory tests](benchmarks/n2048-r83-concept-control.md).

## Measured RTX 3050 1080p combined performance

Measured on local **NVIDIA GeForce RTX 3050 (8 GB, Vulkan, driver 621.47, 1920×1080)** with release `alife_game_app.exe` (`--features production-voxel-frontend`, `ALIFE_SLM_PRIOR=off`, 20 s warmup + 25 s sample, certified `R86` `Standard2048`, `authority_error: null`):

| Workload | Measured FPS (p50 / p95 frame) | Sim tick rate | GPU render (`render_to_cleanup`) | GPU neural (`inf` + `pla`) | Main-thread tick (`tick_wall`) | Target status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **50 creatures** (`HighSpecScaleUp`, 1080p) | **11.22 FPS** (`89.59 / 94.47 ms`) | 11.22 Hz | 6.67 ms | 9.92 ms/tick (`8.74 + 1.18`) | 66.09 ms/tick | **Below** `20 FPS / 20 Hz` target |
| **4 creatures** (default rival clans, `Balanced1080p`, 1080p) | **42.81 FPS** (`16.15 / 35.71 ms`) | **20.01 Hz** | 7.46 ms | 0.97 ms/tick (`0.90 + 0.07`) | 22.65 ms/tick | Full 20 Hz sim; **below** `60 FPS` render target |

- **Root cause:** Both Vulkan rendering (`6.7–7.5 ms`) and N2048 GPU neural compute (`0.97–9.92 ms/tick`, matching isolated compute benchmarks) sit well inside budget. The frame-rate gap is **synchronous main-thread CPU tick execution**: at 50 creatures, `update_ms` averages `88.0 ms` (`perception_sleep_preparation = 29.26 ms/tick`, including `perception_terrain_vision = 14.19 ms/tick` and `preparation_grounded_perception = 20.47 ms/tick`, plus `seal_world_body_biochemistry = 10.27 ms/tick` and synchronous GPU transaction walls). At 4 creatures, non-sim frames run at ~60+ FPS (`p50 = 16.15 ms`), while 20 Hz sim frames block the main thread for `22.65 ms/tick`.

## Open TODOs and known limits

- **Combined 1080p performance optimization (TODO).** Decouple the 20 Hz simulation/GPU-learning tick from Bevy's main render thread and parallelize/cache CPU `perception_terrain_vision` and `preparation_grounded_perception` so the RTX 3050 reaches `20 FPS / 20 Hz` at 50 `Standard2048` creatures and smooth `60 FPS` during ordinary 4–8 creature play.
- **Live interactive playtest & full audio walkthrough (TODO).** Automated GPU tests verified live `CertifiedStandard2048` admission, sleep/consolidation/wake, exact save/reload, and `sanctuary_audio` synthesis, and a live Windows audio startup smoke exited cleanly with 0 errors. A human-observed full playtest through ageing, death, archive, fresh-process reload of a `CertifiedStandard2048` save, care controls, Shaper, Studio/Kiln, and live audio cues (speech dedupe, chimes, hand care) still remains open.
- **Sensor profile vNext (TODO, tracked in lab notebook).** Move grounded object velocity units and observer gaze-frame alignment (`GROUNDED_VELOCITY_CEILING`) into a new versioned sensor profile paired with a freshly trained brain; existing profiles stay at `4.0` / world-frame to protect certified checkpoints (stale velocity on sleep/stationary ticks is already fixed).
- **N4096+ expansion & guided evolution (TODO).** With `Standard2048` certified as the cheap survival core, next research tiers cover prenatal circuit-viability checks for guided evolution and `N4096` expansion (per-drive relief memory projection, developmental-stratum selective plasticity).
- **Release (TODO).** Packaging, observed care and learning, restart persistence, target performance sign-off, and the owner’s release decision remain open. [Evidence](EVIDENCE.md) records the scope of historical tests.
