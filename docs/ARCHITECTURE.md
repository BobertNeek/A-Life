# Current implementation map

> Maps the current codebase. Intended organism/gameplay behavior lives in the [controlling architecture](architecture/ALife_Complete_Organism_and_Intelligence_Architecture_v2.0_CONTROLLING.md); current layouts and constants remain replaceable.

## Authority model

```text
world perception + unscored legal candidates  (alife_world)
                    │
                    ▼
   GPU neural selection & learning            (alife_gpu_backend / alife_runtime)
                    │
                    ▼
 world validation → execution → sealed outcome (alife_world)
                    │
                    ▼
    read-only presentation projection         (alife_game_app / Bevy)
```

- `alife_world` owns perception facts, legality, candidates, execution, outcomes, ecology, speech events, persistence, and world identity.
- `alife_gpu_backend` owns gameplay WGSL execution and GPU neural state. Unavailable hardware returns typed `Unavailable`; CPU helpers never take over production gameplay.
- `alife_training` (`cpu-backend` feature) runs opt-in offline CPU training with identical compiled neural/learning semantics, preserving weights, moments, and integer optimizer ages (reported separately; see [CPU backend report](performance/cpu-training/2026-10-19-native-backend-measurements.md)).
- `alife_game_app` schedules the live loop and projects authoritative state into Bevy UI/rendering; renderers never mutate world truth.

## Workspace map

| Crate | Responsibility |
| --- | --- |
| `alife_core` | Engine-neutral ABI, genomes, phenotypes, foundations, brain classes, memory, language, chemistry |
| `alife_world` | Authoritative world, ecology, perception, candidates, actions, outcomes, spatial speech and nursery, persistence |
| `alife_gpu_backend` | GPU buffers, WGSL neural execution, plasticity, sleep consolidation, state capture |
| `alife_runtime` | Shared GPU session, lifecycle ordering, and durable checkpoint authority |
| `alife_archive` | Immutable birth/life manifests, SQLite index, content-addressed assets, lineage, checkpoints |
| `alife_storage` | Optional process-local logical-byte quotas for exclusively owned output trees |
| `alife_semantic` | Private local SLM prior and bounded speech translation |
| `alife_training` | Offline foundation training, replay, cooperative CPU shards, CPU/GPU handoff |
| `alife_tools` | Asset builders, persistence validators, and GPU diagnostics (`benchmark_tiers`) |
| `alife_game_app` | CLI, headless smokes, Bevy production shell, Lantern Garden UX, voxel presentation |

## Neural tick & cadences

Per admitted organism, the live runtime:
1. Reconciles stable organism IDs with GPU residents.
2. Gathers grounded perception and unscored legal candidates from `alife_world`.
3. Binds cached memory/topology context without host-authored action scores.
4. Dispatches WGSL encoding, recurrent dynamics, candidate scoring, and winner selection.
5. Maps the winning index back to the exact legal candidate for world validation/execution.
6. Seals the physical/biological outcome, commits GPU learning/memory/topology updates, and advances the world.

- **Cadences:** Senses, selection, and outcome plasticity run every tick; focused episodic recall (≤16 records/channel) runs every 4 ticks or on major change; concept summaries and quiet topology updates run every 10 ticks. Each candidate gets a fresh decision key. Candidate memory admits consequences, surprises, manipulation, blocked attempts, and first novel inspection. Foundation training uses batched GPU mutable-state capture (`capture_training_states`).
- **Action & sign policy:** `ActionCandidate` and `SpeechPayload` decoders are signed. Dedicated motor populations cover `Ingest`, `Contact` (`Grab`), `Other` (`Play`), `Manipulate`, `Locomote`, and `Avoid` (valence-aware `Approach` via feature 15; non-contact spatial retreat fallback for `Avoid`). Legacy/V2 recurrent `MotorProposal` genetic weights stay nonnegative; opt-in fresh `N2048ExperimentalGraphV3` permits signed recurrent `MotorProposal` weights (new compatibility family, incompatible with V2 saves/checkpoints).

## Opt-in independent orientation (schema 2)

Fresh-genome opt-in (`CognitiveArchitectureGenomeParameters::with_independent_orientation_v2`) changes phenotype identity (old checkpoints do not migrate):
- Schema 1 prefixes `Locomotion/Manipulation/Vocal/Posture` (default 1 head). Schema 2 prefixes `Locomotion/Orientation` (plus further heads) so `Look` can sample independently when another channel owns the global representative.
- Uses a distinct v2 GPU config mask with the unchanged 6-slot joint-selection receipt format. Not enabled globally and not a navigation policy.

## Biology, rest, aging & plasticity

- **Inherited chemistry & 3-factor learning:** Sparse chemical graphs carry species baselines/reactions/emitters/receptors and a diploid `BiologicalValueProfile` sealed in biology snapshots. Baseline dopamine/cortisol modulate measured deltas rather than bare action existence. WGSL (`closed_loop_plasticity.wgsl`) and CPU training share `q = local_third_factor * credited_eligibility` and `delta_fast = lr * alpha * q - norm * abs(q) * post^2 * effective`, so zero local credit leaves genetic/lifetime weights intact.
- **Progressive organ aging:** New Game enables gradual organ wear across an inherited 10–60 min reference lifespan (`--disable-age-death` opts into an age-protected world; loads preserve saved setting). Wear starts at 25% of lifespan, scales with workload/energy/damage/thermal stress, reduces digestive meal yield, and retires the organism on health/energy exhaustion.
- **Rest & realized activity:** Biology advances once per motor bundle. `Rest` grants zero `sleep_recovery` (and reports truthful channel rejection without adding frustration to physically successful joint active actions) if any path segment translates the organism, if active `Eat`/`Grab`/`Play`/body turns execute, or if fresh damage occurs. Blocked non-damaging moves with zero translation/rotation can still coexist with stationary rest. Regressions: `cargo test -p alife_world --lib rest_motion_ -- --test-threads=1`.
- **Sleeping contact withdrawal:** Scheduled sleeping/no-decision bodies with fresh damaging contact suppress recovery and withdraw outward (or bounded backward if unlocalized) without waking cognition, creating voluntary episodes, or granting learning credit.
- **Separate research mechanisms:** [Awake-rest V1](experiments/recovery/awake-rest-v1-fatigue-relief.md) (fatigue-only relief outside neural enumeration) and [recovery-timescale V1](experiments/recovery/waking-timers-v1-body-calibration.md) (separated fatigue/sleep-pressure buildup rates) remain opt-in research baselines.

## Entity locomotion clearance

- **Swept sphere:** Entity obstacles block body motion with a closed 3D swept sphere of `obstacle_radius + LocomotionLimits.body_radius` (default `0.2` without terrain), isotropic in 3D, with stable entity-ID tie-breaking. Local steering uses the same expanded radius (or the larger conservative carrying envelope) and projects candidate endpoint heights via terrain height queries before classifying overlap escape; only the winning candidate runs full terrain/slope/water/swept validation. Terrain-AABB footprints and legacy reach/contact/carry checks remain separate.
- **Legacy overlap escape:** Moves starting inside an expanded obstacle sphere may escape only if squared center distance increases throughout the segment (strictly outward at exact boundary; stationary/inward/tangent blocked), checked per obstacle.
- **Player placement:** New agent placements cannot create new expanded obstacle overlap (existing overlap may be kept or improved); air-carry stays endpoint-only and legacy pickup/release recovery stays available.

## Production voxel startup & Lantern Garden presentation

Startup runs GPU/content preflight, restores a portable save and required GPU runtime, installs the GPU tick loop, and spawns the Bevy scene:
- The GPU runtime owns `HeadlessWorld` and publishes immutable tick-bound presentation frames (skipping unchanged writes and reusing validated island geometry on warm save restore).
- The renderer reads live transforms, spawns newborn roots, processes retirement queues and layers procedural animation over the simulation. Care, inventory and Studio commands go through the live runtime. The world owns stored items, clay ball deadlines and player-led walking. The renderer solves the hand contact against the animated wrist.
- Uses one layered-grid terrain path, one lighting path, batched terrain surfaces, lazy overlays, shared effect assets, and modular Hearthling parts. Dynamic overlays and some VFX triggers remain launch-snapshot derived.

## Persistence, archives & failure semantics

- **Checkpoint modes:** `GeneticRebuild` (foundation + genome only), `DurableLearnedFounder` (consolidated learning + durable memory, transient/world-local state cleared), `ExactResume` (digest- and tick-bound sealed GPU continuation; fail-stop on invalid state, atomic replacement).
- **Archive ordering:** Birth writes the immutable genetic archive *before* GPU insertion; death seals final statistics, optionally captures learned state, and writes the immutable life archive *before* GPU scrub and world despawn.
- **Teacher & local SLM:** Teachers enter via ordinary spatial perception. The private local SLM is restricted to optional surface speech translation (active) or offline weak developmental priors (not wired into live GPU cognition) and never selects actions, targets, rewards, or weights.
- **Failure semantics:** Neural dispatch failure marks neural action `Unavailable` without silently substituting CPU; Bevy telemetry distinguishes neural failure-stop from process exit.
