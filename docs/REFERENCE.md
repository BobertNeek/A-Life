# Current implementation reference

> Technical conventions and evidence terms for the current codebase. Intended behavior lives in the [controlling architecture](architecture/ALife_Complete_Organism_and_Intelligence_Architecture_v2.0_CONTROLLING.md); integration state lives in [Status](STATUS.md).

## Production authority

- **Gameplay neural policy:** GPU-authoritative WGSL (`Unavailable` on missing GPU; never silent CPU substitution).
- **World truth:** `alife_world` owns perception, unscored candidates, legality, targets, execution, and sealed outcomes.
- **Scheduling & UI:** `alife_game_app` schedules ticks and projects read-only state into Bevy.
- **CPU neural paths:** Reference/test helpers only in gameplay; opt-in offline CPU training (`alife_training/cpu-backend`) emits distinct CPU evidence and native optimizer handoffs ([backend report](performance/cpu-training/2026-10-19-native-backend-measurements.md)).

## Grounded sensing, preparation & local movement

### Grounded terrain sight (`GroundedTerrainVisionV1`)
- Uses bounded vision range, horizontal gaze cone, and physical line-of-sight occlusion. Zero horizontal offset (`ΔX = ΔZ = 0`) skips azimuth rejection only; vertical distance, range, occlusion, and legality still apply (`AOA-WORLD-001/002`, `AOA-SENSE-001/002`).
- Object chemistry and temperature are contact observations; bilateral smell is separate. Under danger urgency, inherited `Avoid` uses observed bearing before contact without revealing object kind; hunger primes non-contact investigation and reach-gated tasting.
- Fresh procedural candidate distance coefficients are negative; trained foundations keep their stored signed decoder coefficients. `Play` maps to `Other` and `Grab` to `Contact` (preserving all physical feature lanes including angular speed in lane 20; see [founder regression report](experiments/development/2026-10-20-founder-sensing-and-newborn-pain-fixes.md)).

### Hands-on Eat & Play interaction (`single_eat_acquire_first_bite_v1`)
- **Single-step reach-gated Eat (`single_eat_acquire_first_bite_v1`):** Selecting `Eat` on legal, reachable unheld food physically picks up that exact target (safely placing any currently held item first) and takes its exact first normal bite in one atomic manipulation (`ActionPhase::Completed` / `Consumed`, proportional nutrition/taste/harm/repair, `0.06` manipulation effort and `-0.03` pickup energy/ATP, `grip_transfers` recording `[Placed?, Acquired, Consumed?]`). Remaining multi-bite food stays held (`activity_hold = true`); subsequent held bites stay unchanged (`0.03` effort, no pickup cost). Out-of-reach, across-wall, unsafe-swap, player-held, peer-held, dead, consumed, invalid, or non-food `Eat` still fails without implicit locomotion or retargeting (no visibility-to-ingestion shortcut).
- **Mobile vs. fixed Play:** Unchanged. Mobile balls require acquisition (`Preparation`, no stimulation/praise) before activation (`Completed` + stimulation); fixed activity toys activate in place.
- **Compound swaps:** Acquiring a target while holding another validates target reach and a safe local placement for the old object atomically before mutating possession (failed swap keeps old hold; player-held targets cannot be taken). Swaps occupy one manipulation interval (0.06 energy cost) without double-advancing biology. Explicit `Grab` keeps its acquire/release toggle on the same target and swaps on another target.
- **No hidden zero-harm veto:** Acquisition and first-bite ingestion check physical capability, not future benefit/harm; harmful food still yields ordinary proportional nutrition, taste, and injury (`AOA-WORLD-002`, `AOA-BODY-007/008`).
- **Placement geometry:** Checks 8 local ring slots then the actor's feet (no floating feet fallback when player-lifted), enforcing reach, terrain support, swept 3D obstacle clearance (terrain boxes expanded by item radius), and spacing from unrelated items/peers. Non-agent items anchor on terrain (including underwater) without buoyancy/sliding.
- **Credit & labels:** `Eat` retains `Eat` identity (never awards explicit `Grab` curriculum credit, `paid_pickups`, or `"get"` custody/speech labels). `Look`, `Inspect`, `Approach`, and movement never implicitly grab/release.

### Bounded local steering & care probes
- `Approach` / entity-directed moves may take one bounded clearance step only when the target appears in a fresh canonical terrain-vision frame, using 9 nearby physical clearance ranges and observed bearing (never hidden coordinates or route search). Body radius and conservative carried-object envelope constrain clearance; transparent solids still block.
- Target occlusion immediately pauses assistance (no automatic hidden-corner detour). A persisted finite detour budget replenishes only after net improvement past best observed distance (oscillation/reloads cannot reset it).
- Care evaluation separates prompted vs. silent conditions (`EatReachableFood`, held food, short `Feeding`), requiring exact learner/target `FoundationFoodOutcome` nourishing-meal evidence.

## Brain classes (`BrainScaleTier`)

| Tier | Neurons | Active synapses | Max replay | Status |
| --- | --- | --- | --- | --- |
| `Nano512` | 512 | 8,192 | 32 | Production-admissible (default New Game founder) |
| `Small1024` | 1,024 | 16,384 | 64 | Production-admissible |
| `Standard2048` | 2,048 | 32,768 | 128 | Production-admissible reference & trained foundation class |
| `Large4096` | 4,096 | 65,536 | 256 | Research-only migration/equivalence class |
| `Cognitive32768` | 32,768 | 524,288 | 2,048 | Upper research tier (near-term GPU class) |
| `Student131k` | 131,072 | 2,097,152 | 8,192 | Upper research tier |
| `Ascended1M` / `Ascended5M` | 1.05M / 5.24M | 16.8M / 83.9M | 16,384 | Endgame upper research tiers |
| `ResearchCustom` | Custom (≥512) | `16 × N` | clamped `256..16,384` | Custom research topology |

`Standard2048` is a reference profile, not a global shape. Population caps derive from explicit neural-heap profiles.

## Foundation, inheritance & identity

- **Genetic policy:** `W_genetic = immutable curated foundation + compiled genome deltas`, with `Fixed`, `Slow`, and `Fast` lifetime plasticity bands.
- **Inherited by ordinary offspring:** Foundation identity, compatible ABI/codebook family, structural genes, sparse genetic deltas, endocrine/morphology traits, and lineage provenance.
- **Never inherited across the germline:** Lifetime weights, episodic/semantic memory, learned vocabulary/dialect, eligibility, activations, working memory, injuries, age, conversations, teacher/SLM state, or raw GPU/world handles. (`DurableLearnedFounder` is an explicit provenanced clone mode, distinct from ordinary mating.)
- **Persistent neural identity:** Neurons, projections, synapses, and decoders use persistent logical addresses; packed GPU offsets are runtime-local. Growth migration maps by logical identity with dormant expansion.

## Language, teachers & private local SLM

- **Language (`LanguageCodebookV1`):** 256 stable logical codes (surface vocabulary `1..=18` in `BASIC_VOCABULARY_V1`) defining pronounceable symbols and roles, not inherited meanings. Speech is spatial; self-narration requires GPU arbitration selecting an unscored `Vocalize` opportunity before emitting bounded raw tokens.
- **Teachers:** Interact solely through ordinary perception (hearing, vision, glyphs, gestures, demos, objects, world consequences). Private lesson planners cannot write learner concepts, weights, scores, targets, or rewards.
- **Private local SLM:** May supply weak, fading offline developmental priors (bounded schema) or surface translation between human text and bounded token schemas (with provenance/confidence). May **never** author creature thought/raw speech, act, target, inject reward, mutate weights, or bypass perception. Unaided and SLM-assisted evidence remain separate.

## Persistence & archive contracts

- **Modes:** `GeneticRebuild` (foundation + genome), `DurableLearnedFounder` (consolidated learning + durable memory, transient state cleared), `ExactResume` (digest- and tick-bound sealed GPU continuation; fail-stop on invalid neural state).
- **Archive order:** Immutable genetic birth archive precedes GPU admission; final life stats + optional learned capture + immutable life archive precede GPU scrub and world despawn. Pinned checkpoints resist eviction; import/export bundles are bounded, traversal-safe, and digest-verified.

## Evidence & status terms

- Missing exposure = `Unknown` (never zero); missing hardware = `Unavailable` (never fallback pass); failed prerequisite = `Blocked`.
- `Implemented`, `Integrated`, `Player-visible`, and `Proven` are distinct. Current-source claims need current-source evidence; historical reports retain original scope.
