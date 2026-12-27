# Current status

**27 December 2026 · Research alpha** · New Game and `--new-game` use the same four juvenile founders by default. Both families share the certified **Standard2048 R86** brain (`17ecdfcb365e`, `GroundedTerrainVisionV1`). Their inherited chemistry, appearance and ancestry differ. The [germline](../assets/founders/standard-n2048-r86/README.md) carries no acquired state. Existing saves, `Nano512`, `builtin-standard2048`, custom `n2048:` germlines and promoted breeds remain supported.

## Integration summary

| Area | Implemented behavior |
| --- | --- |
| Gameplay | The [GPU brain](ARCHITECTURE.md) selects actions and speech and learns from sealed outcomes for each channel. `production_v2` ignores hardware pressure and applies no cognitive energy debit. The four-to-three microstep transition at 75% brain ATP remains. The world validates single-step atomic acquire+bite `Eat`, Play-on-pickup, safe grounded hand placement, real obstacle/hazard clearance and contact radii, sleep/rest/soothing healing rules, and deduplicated spatial speech with peer-reply cooldown. Opt-in biochemical flow provenance accounting (`advance_with_trace`) is available in `alife_core` with zero overhead on ordinary gameplay ticks (`6515d24a`). A missing GPU stops cognition. The local language model can assist with translation. |
| Island | New games and [survival trials](benchmarks/n2048-survival.md) use `nursery-grove-v5` with 476 edible items at startup, natural regrowth, visible/smellable wildlife hazards, and lifecycle cleanup across death, egg hatching/rescue, and composted orchard beds. The [chemical contract](NEUROCHEMICAL_CONTRACT.md) keeps retired drive slot `drive_ext1` at zero for checkpoint compatibility. |
| Families & Breeds | Default New Game starts with four juvenile founders (`Hearthkin` M+F and `Bramblekin` M+F) sharing the identical certified `R86` `Standard2048` brain (`32,768` weights, `512` dendritic branches) while differing in inherited chemistry, appearance hue, lineage ID, and diploid `KinScentLoci`. Nearby kin soothe; unfamiliar rivals trigger mild cortisol/fear (`social_disapproval_v1`) that fades into learned `PeerScentFamiliarity` through shared proximity (persisted in saves). Close-relative mating stays unblocked. Reproductive drive stays off before puberty, fresh founders use mating-inhibitor retention codon `32` (`3d25de6e`), pregnancy lasts 600 ticks, incubation up to 1,200 ticks, default hatch cap is 24 living creatures, and ordinary play allows mutation. |
| Creature editor | [Ferracotta 0.2.0](../scripts/ferracotta/ALIFE.md) is built into the Island frontend, with Studio editing separated from animated kiln firing (`16e0527e`) and presentation-only body-language, drowsiness/eyelid, jaw/yawn, and grounded foot-contact polish (`6515d24a`). Kilnkin inherit their parents’ forms. Players can [edit a clay ball at the kiln](../README.md#clay-families-and-buildings) and pass the artwork to descendants without changing the creature’s biology. |
| Care and presentation | [Lantern Garden](LANTERN_GARDEN.md) includes hand care (sleep/hearing/touch gated), an orchard, a kinship album, dual-lane speech translation, and a field camera. The [Shaper](../README.md#shape-the-island) opens with F9 for buildings, paths, planting, model previews, and terrain. [Windows builds](DEVELOPMENT.md) use Rust 1.100.1, Bevy 0.20.1 and wgpu 30.0.2 with Vulkan by default. |
| Persistence | `GeneticRebuild` reconstructs from the genome and foundation. `DurableLearnedFounder` carries consolidated learning into a new life. `ExactResume` restores the same individual from a sealed GPU checkpoint (including v1→v2 activity policy upgrade and `PeerScentFamiliarity` persistence). Exact saves also carry recall caches, attention, concept state, refresh times, heard utterances and the reply cooldown. A prior save missing these fields starts with empty caches. The Windows close button and Alt+F4 now request the same save as Quit. See [checkpoint and archive semantics](ARCHITECTURE.md) and the [lifecycle checks](benchmarks/qualia-live-lifecycle.md). |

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

## What the new experiments establish

- **Unassisted families.** In [World Epoch 1](experiments/world-epoch.md#ordinary-ageing-and-turnover), three uninterrupted R86 Islands on `f44de497` reached 18,000 ticks with 72 residents, 60 hatches and no early reproductive drive. At tick 48,000 on seed 21419, all four founders had died. Twenty-four descendants were alive, 22 of them adults. No candidate was automatically promoted.
- **Rest and memory.** Six [matched T4 worlds](experiments/world-epoch.md#matched-sleep-experiment-on-the-t4) ran for 18,000 ticks apiece on `cfdab851`. The experimental Rest rule produced 215 neural sleep cycles. Of 72 survivors, 71 retained nonzero lifetime weights. The control worlds had no completed cycles at that horizon. Both groups reached the population cap. The experiment took 7.7 times as long and showed no established skill benefit. It stays opt-in.
- **Reload.** Early observations on `f44de497` diverged on the first tick after reload. The [restart checks](experiments/world-epoch.md#check-the-first-tick-after-loading) on `f0d09d9e` matched the uninterrupted first tick on an RTX 3050 and a T4 for seed 240910. The RTX 3050 also matched both sleep conditions on seed 21419, including acquired connections. A separate four-founder test on `07ed21dd` matched 24 consecutive ticks in a fresh process using the recorded GPU pressure inputs.
- **Voluntary speech.** In one [unassisted colony](experiments/world-epoch.md#speech-in-the-older-colony) the first utterances came after tick 36,000. By tick 48,000 the world had emitted 341, with zero heard tokens recorded. Earlier counters included failed attempts. The new count uses actual vocal execution. We have no evidence of conversation from that run.
- **Teaching.** In the first [care experiment](benchmarks/r86-care-lesson.md) on two seeds, creatures hearing repeated speech tried to grab a meadow ball for 24 quiet ticks after the prompts ended. Eight prompted lives ate two of 16 offers each. Both silent lives ate all 16. The run stopped at a check that assumed fixed replay addresses after structural growth. It established no independent food preference after restart.
- **Prenatal checks.** Three matched pairs of ordinary Islands reached 24 survivors and 20 hatches apiece. None of 121 checks changed a genome. In a separate [controlled cross on the GPU](benchmarks/n2048-prenatal-checks.md#what-changed-in-the-newborn-on-the-gpu), one repaired allele prevented changes at all 8,144 connections with zero eligibility on the first tick. The newborns chose the same actions over eight ticks. A survival benefit remains unproven.
- **Brain growth.** [N4096 migration](benchmarks/n4096-research-growth.md) preserves the original reflex circuits in a detached research copy. [Per-drive relief memory](architecture/large4096-drive-memory.md) and [selective plasticity](experiments/learning/n4096-selective-plasticity.md) let experiments target the added capacity. New learning and survival at this size remain open questions. R86 remains the default.

## Measured combined 1080p performance

All runs below used release `alife_game_app` (`--features production-voxel-frontend`, `ALIFE_SLM_PRIOR=off`, 20 s warmup + 25 s sample, certified `R86` `Standard2048`, `authority_error: null`, zero throttling or fidelity compromises):

### Local RTX 3050 (8 GB, Windows Vulkan, driver 621.47, 1920×1080)

| Workload | Baseline (`8ee64527`) | Final (Pass 1–4 + adaptive priority gate) | Target status |
| --- | --- | --- | --- |
| **50 creatures** (`HighSpecScaleUp`, decoupled worker) | 61.13 FPS / **8.76 Hz** (`tick = 88.11 ms`, `perc = 34.66 [gr = 23.46]`, `seal = 11.23`) | **45.09 FPS / 19.98 Hz** (`500/500` ticks, `p50 = 21.60 ms`, `tick = 47.00 ms`, `perc = 10.53 [gr = 3.75]`, `seal = 6.46`, `prep = 0.56`, `pub = 0.01`, `gpu = 4.70 + 0.72 ms`) | **Exceeds** `20 FPS / 20 Hz` (`2.28×` sim Hz) |
| **50 creatures** (`HighSpecScaleUp`, `--record-performance` sync) | 11.22 FPS / 11.22 Hz (`tick = 66.09 ms`) | **17.29 FPS / 17.29 Hz** (`tick = 44.59 ms`, `p50 = 59.61 ms`, `upd = 56.69 ms`) | `+54.1%` sync throughput |
| **8 creatures** (`Balanced1080p`, decoupled worker) | 65.05 FPS / 19.99 Hz (`tick = 33.33 ms`, `perc = 6.40 [gr = 3.65]`) | **64.49 FPS / 20.00 Hz** (`500/500` ticks, `p50 = 15.18 ms`, `p95 = 17.50 ms`, `87.4% <= 16.7 ms`, `tick = 26.14 ms`, `perc = 2.66 [gr = 0.93]`, `pub = 0.01`) | **Meets** `60 FPS / 20 Hz` |
| **4 creatures** (default rival clans, `Balanced1080p`, decoupled worker) | 42.81 FPS sync / 65.80 FPS worker (`tick = 31.48 ms`, `perc = 4.10 [gr = 2.08]`) | **67.42 FPS / 19.97 Hz** (`499/500` ticks, `p50 = 14.64 ms`, `p95 = 16.09 ms`, `97.9% <= 16.7 ms`, `tick = 23.72 ms`, `perc = 1.40 [gr = 0.52]`, `pub = 0.01`) | **Exceeds** `60 FPS / 20 Hz` |

### Matched before vs. after (Colab NVIDIA L4 24 GB, Vulkan, 1920×1080, same VM)

| Workload | Baseline (`8ee64527`) FPS / Sim Hz (`tick_wall`) | Optimized (`6601052f`) FPS / Sim Hz (`tick_wall`) | Key stage reductions (`before → after`) |
| --- | --- | --- | --- |
| **50 creatures** (`HighSpecScaleUp`, decoupled worker) | 44.63 FPS / **8.97 Hz** (`73.00 ms`) | **40.89 FPS / 20.02 Hz** (`39.63 ms`) | `perc_sleep 35.38 → 10.99 ms`, `grounded 24.77 → 4.38 ms`, `seal 11.67 → 7.20 ms`, `prep 8.62 → 1.18 ms`, `pub 3.99 → 0.01 ms`, `res_sync 1.13 → 0.18 ms` |
| **50 creatures** (`HighSpecScaleUp`, `--record-performance` sync) | 10.51 FPS / 10.51 Hz (`68.18 ms`) | **16.77 FPS / 16.77 Hz** (`43.29 ms`) | `p50` frame `94.74 → 59.88 ms`, `update_ms 93.82 → 58.29 ms` |
| **8 creatures** (`Balanced1080p`, decoupled worker) | 44.15 FPS / 20.01 Hz (`21.46 ms`) | **45.09 FPS / 20.00 Hz** (`13.59 ms`) | `perc_sleep 6.56 → 2.90 ms`, `grounded 4.09 → 1.04 ms`, `pub 0.94 → 0.01 ms` |
| **4 creatures** (`Balanced1080p`, decoupled worker) | 44.28 FPS / 20.00 Hz (`17.73 ms`) | **45.46 FPS / 19.99 Hz** (`11.43 ms`) | `perc_sleep 4.19 → 2.04 ms`, `grounded 2.23 → 0.65 ms`, `pub 0.91 → 0.01 ms` |

- Under Colab `Xvfb + PrimusVK`, software swapchain copy (`surface_phase_ms ≈ 7.6 ms`) caps display output near `~45–46 FPS` while real L4 Vulkan rendering runs in `7.0–7.7 ms/frame` and 50-creature N2048 GPU compute runs in `5.01 ms/tick`. Live Vulkan + software GPU tests passed **52/52** on Colab L4; all receipts are archived in `D:\Qualia-Local-Lab-20261128\runs\R86-perf-opt-20261224\`.

## Open TODOs and known limits

- **Live interactive playtest & full audio walkthrough (TODO).** Automated GPU tests verified live `CertifiedStandard2048` admission, sleep/consolidation/wake, exact save/reload, and `sanctuary_audio` synthesis, and a live Windows audio startup smoke exited cleanly with 0 errors. A human-observed full playtest through ageing, death, archive, fresh-process reload of a `CertifiedStandard2048` save, care controls, Shaper, Studio/Kiln, and live audio cues (speech dedupe, chimes, hand care) still remains open.
- **[Experimental motion sensing](training/grounded-terrain-motion-v3.md).** The opt-in V3 profile measures motion relative to gaze, normalized at 0.2 metres per tick. A fresh V3 learner and its fresh V1 control ate nothing across two public 2,400-tick Islands each. R86 ate 15 and 13 times on those seeds. V3 needs more training and a full independent survival evaluation. The certified sensor stays unchanged.
- **Guided evolution and N4096+ expansion.** [Standard2048 prenatal circuit checks](benchmarks/n2048-prenatal-checks.md) are opt-in. The survival benefit of an actual repair remains unmeasured. Larger brains still need evidence of useful new learning, exact recovery and independent survival before admission to gameplay.
- **Release (TODO).** Packaging, observed care and learning, restart persistence, target performance sign-off, and the owner’s release decision remain open. [Evidence](EVIDENCE.md) records the scope of historical tests.
