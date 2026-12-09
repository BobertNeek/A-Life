# Feature 6 native benchmark

Source revision `ad2e0150`, including the approved `61df1be9` PBR assets. Windows 10 19045, Intel Core i7-3770K (4 cores, 8 threads), Nvidia GeForce RTX 3050 8 GB, driver 610.88, Vulkan. The optimized Bevy release ran at a native 1920 × 1080 with MinSpecComfort1080p, 1× playback, and the same Nursery camera. The recorder sampled 25 seconds after a 20-second warmup that started when terrain and inland water were ready. It measures elapsed real time for frames reaching the render schedule’s cleanup stage. The 50-resident run used the existing `render-benchmark-nano512` fixture with 50 occupied slots of a 64-slot GPU arena.

| Live Hearthlings | Rendered frames | Sample seconds | Average FPS | p95 frame | GPU-authoritative ticks | World ticks/s | 3D draw groups/frame | Instances/frame |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 1,501 | 25.015 | **60.00** | 18.18 ms | 487 | 19.47 | 170.45 | 1,527.25 |
| 50 | 1,499 | 25.000 | **59.96** | 18.30 ms | 95 | 3.80 | 183.58 | 1,937.92 |

Tick time and render time overlap. The live worker receives the single authoritative runtime and publishes completed ticks back to Bevy in order. The renderer uses the latest committed creature poses and climate between commits. `1×` requests 20 world ticks per second. The measured world rates in the table reflect the ticks the machine actually committed.

## Live tick costs

Times are milliseconds per committed world tick. Indented rows are included in their parent stages. GPU command durations come from Vulkan timestamp queries and are included within the inference and learning transactions. Draw groups are Bevy main-pass opaque and alpha-mask batches plus sorted transparent items.

| Stage | 6 Hearthlings | 50 Hearthlings |
| --- | ---: | ---: |
| Total authoritative runtime tick | 36.673 | 248.562 |
| Tick preamble and admission | 0.418 | 0.835 |
| ↳ Perception index construction | 0.345 | 0.458 |
| World rollback snapshot clone | 0.468 | 0.778 |
| Resident rollback snapshot clone | 0.135 | 1.370 |
| Perception and sleep preparation | 3.869 | 20.253 |
| ↳ Grounded frame preparation | 0.391 | 3.631 |
| ↳ Indexed visibility, source extraction, and line of sight | 0.175 | 1.452 |
| ↳ Candidate enumeration | 0.027 | 0.244 |
| ↳ Terrain vision | 0.000 | 0.000 |
| ↳ Sleep eligibility and replay | 0.355 | 1.796 |
| CPU neural input staging | 0.193 | 2.105 |
| Inference transaction and compact readback | 2.959 | 15.025 |
| ↳ Vulkan GPU inference | 0.239 | 0.349 |
| GPU selection preparation | 1.196 | 12.340 |
| World and body action seal | 5.044 | 54.953 |
| Sealed commit | 15.829 | 100.073 |
| ↳ Learning transaction | 4.449 | 11.355 |
| ↳ Vulkan GPU plasticity | 0.031 | 0.061 |
| ↳ Memory sidecar | 0.374 | 3.731 |
| ↳ Topology sidecar | 2.827 | 18.500 |
| ↳ Cognitive authority sealing | 1.558 | 15.670 |
| ↳ State reference hashing | 1.466 | 14.939 |
| World authority advance | 0.936 | 1.338 |
| ↳ Ecology and autonomous world updates | 0.598 | 0.603 |
| Resident synchronization | 0.041 | 0.253 |
| Passive observation | 0.631 | 6.673 |
| Population reconciliation | 0.044 | 0.311 |
| Presentation snapshot and publication | 0.826 | 1.600 |

The original 50-resident Phase 31 profile spent 227.48 ms per frame in the synchronous live tick. Moving the complete tick off the desktop update cleared both render gates. With the verification processes closed, the final 50-resident runtime used 248.56 ms per committed tick, with 54.95 ms in the world and body action seal and 100.07 ms in the sealed commit. In the same worker setup, the pre-audit run averaged 253.14 ms per tick with 54.35 ms in the action seal. The batch audit removed repeated cohort checks. The samples show a small change in tick time, and simulation at 50 remains below the requested 20 Hz clock.

The world already indexed the physically relevant objects for perception. The visibility probe includes indexed object, obstacle, and critter lookups, line of sight, and source extraction. The render-only dressing placements stay in the renderer. Ecology timing includes wildlife, rolling toys, island dressing, and resource refresh. The benchmark fixture uses object-slot sensing and therefore has no terrain-vision raster cost. The two populations use the same authority pipeline. Selection, learning, and canonical world commits stay in their established order.

## Native captures

- [Nursery PBR and atmosphere](01_nursery_pbr_and_shaders_day.png)
- [Hot Springs travertine and Emberstone](02_hotsprings_travertine_ember_bloom.png)
- [Mist Falls feathered edge](03_river_bridge_and_falls_fixed.png)
- [Night hearth, lantern, and fireflies](04_night_hearth_lantern_bloom.png)
- [Live 50-resident Nursery](05_50_creatures_20fps_verified.png)

The first four images use fixed in-engine review cameras and clock settings. The fifth comes from the live release benchmark. The Mist Falls close-up frames the cascade. The Wooden Bridge is downstream and was inspected in a separate native capture.

## Verification

- `scripts/check.ps1 --quick` and `scripts/check_core_boundaries.ps1` passed.
- The world library passed 390 tests with 3 ignored. The targeted world integration suites passed 107 tests covering byte-stable determinism, save/load, bindings, ecology, perception, and canonical New Game. The ordered motor batch test compares complete receipts and world state with individual validation and rejects corrupt peers before mutation.
- The focused renderer passed 276 tests, and the two focused action-sealing tests passed. Texture decoding passed 2 tests, and production frontend preflight passed 5 tests.
- The broader app library recorded 596 passed, 3 failed, and 5 ignored. The three app-bundle fixture failures reproduce in a pre-Feature-6 binary. The separate legacy New Game and GPU continuity failures also reproduced before Feature 6. The GPU continuity test fails at its startup assertion on `b5bd2040`.
- The additional FVR03 integration run recorded 19 passed and 9 failed. The failures cover curated GPU startup, camera follow, selection and inspection, and V0 UI fixture assertions.
- Native camera pan, pause, and resume passed at 50 residents. A separate native six-resident checkpoint restored tick 103 and the exact climate after advancing to tick 164.

The 50-resident image was captured at world tick 182 and reports 13 LOD0, 27 LOD1, and 10 LOD2 Hearthlings. The authority recorder reported 95 worker commits, with 4,750 resident inference rows and 4,750 learning rows. Every committed tick yielded a Vulkan timestamp sample.
