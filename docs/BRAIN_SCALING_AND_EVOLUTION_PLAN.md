# Brain Scaling, World Epochs & Developmental Plasticity Plan

> **Document role:** Strategic order-of-operations and architectural intent for multi-tier brain scaling (`Standard2048 → Large4096 → Cognitive32768 / Student131k → Ascended1M / Ascended5M`), live-world evolutionary epochs, inter-layer hooks, and developmental synaptogenesis/pruning. The exact `N2048` chemical-to-behavior API and `n288..n303` relay bank live in [NEUROCHEMICAL_CONTRACT.md](NEUROCHEMICAL_CONTRACT.md); current implementation state lives in [STATUS.md](STATUS.md); measured outcomes live in [EVIDENCE.md](EVIDENCE.md); organism-level design intent lives in the [controlling architecture](architecture/ALife_Complete_Organism_and_Intelligence_Architecture_v2.0_CONTROLLING.md).

## 1. Layered Brain Model ("Geological Strata")

Rather than discarding and re-training smaller brains when scaling up, A-Life grows larger brains **cumulatively on top of conserved lower layers**, mirroring vertebrate brain evolution:

| Tier | Biological Analog | Primary Capabilities |
| :--- | :--- | :--- |
| **`Standard2048`** | Brainstem, hypothalamus, basal ganglia, amygdala | **Animal reflexes, drives, survival & grounded speech basics:** mirror-symmetric obstacle/terrain navigation, hazard flinch and fast aversive conditioning, grasping/carrying, multi-patch foraging and rest viability under homeostatic pressure, and the core Creature English / query / alias foundation. |
| **`Large4096`** | Early neocortex & prefrontal executive | **Bounded planning, tools & impulse control:** short-horizon mental simulation (`consequence_rollout`), tool causality and composition, within-life reversal/continual learning, expanded episodic context, and context-dependent modulation or outvoting of lower-layer reflexes. |
| **`Cognitive32768` / `Student131k`** | Associative, social & linguistic neocortex | **Predictive world models, episodic depth & compositional language:** deep `Temporal-Predictive` forecasts, large consolidated episodic memory (up to `16,384` replay events), individual social/kinship memory, and multi-word compositional Creature English. At this scale, manual work shifts from micro-wiring individual neurons to designing macro-regions, tracts, and plasticity rules. |
| **`Ascended1M` / `Ascended5M`** *(+ optional `AOA-DEF-005`)* | Higher deliberative cortex *(+ optional thalamocortical LLM bridge)* | **Abstract reasoning & long-horizon goals:** multi-timescale event-gated deliberation, self-directed curiosity, and (only once large native brains mature—never on `2048`/`4096`) optional continuous neural steering of a frozen local LLM (`AOA-REG-006`) with native `ActionPlanning` veto and sleep distillation. |

Inborn reflexes and drives in the `N2048` layer are **intentionally strong under high urgency** (starvation, exhaustion, immediate danger) so organisms behave like living animals rather than puppets, while staying quiet when calm so higher cortical layers can deliberate freely.

---

## 2. Order of Operations: When to Finish the World & How Evolution Fits In

Finish and stabilize the physical world simulation, ecology, breeding, care loop, and performance target (`50 creatures @ 20 FPS`) **immediately after `N2048` RL finishes—before expanding to `N4096`**.

Why this order matters:
- **Stable sensory/action ABI:** Finalizing physics, objects/tools, hazards, social cues, and care tools on `N2048` prevents later world changes from invalidating expensive `N4096` and `32k+` training.
- **Real selection environment:** Live-world natural selection between brain expansions only produces meaningful pressure if the ecology, aging, breeding, and multi-creature community are already running smoothly.
- **Playable game first:** Matches [ROADMAP.md](ROADMAP.md) priority order—delivering a real, living `N2048` creature game whose persistent worlds then serve as the evolutionary proving ground for `N4096+`.

### Staged Sequence

1. Train the `N2048` core for robust animal reflexes, survival and rapid withdrawal from harm. Use the [N2048 survival benchmark](benchmarks/n2048-survival.md) for progress and deployment. The core retains simple caregiver cues and grounded speech.
2. **Finish Playable Game & World (`N2048`):** Complete the working care loop, community & generational play, archive/save continuity, grounded world objects/tools, and `50 creatures @ 20 FPS` profiling/optimization.
3. **World Epoch 1 (Live-World Evolution on `N2048`):** Run multi-generation colonies under realistic ecological pressure (patch depletion, hazards, social groups, periodic nursery/teacher speech exposure).
   - **Darwinian vs. promoted inheritance:** Ordinary mating (`GeneticRebuild`) evolves the genome, diploid `BiologicalValueProfile`, chemical reactions/receptors, lifespan/organ wear, and innate plasticity schedules without cloning adult minds. Selecting a standout adult and running **Breed Promotion** (`DurableLearnedFounder`) captures both the evolved biology and consolidated lifetime skills into a sanitized founder.
   - Use the [anti-drift promotion gate](benchmarks/breed-promotion.md) to compare a selected adult's breed with the certified parent. Require Tier-0 regression, capability retention and survival evidence before tier expansion so peaceful colonies do not silently lose speech or rare hazard reflexes.
4. **Expand `N2048 → N4096` + Hand-Wire Minimal Hooks + `N4096` RL:** Expand the promoted `N2048` founder directly (no rollback required), wire clean inter-layer ports in the fresh dormant space, freeze them into an `N4096` framework mask, and train cortex-level skills (planning, tools, reversal, impulse control).
5. **World Epoch 2 (`N4096` Colony) → Promote → Expand to `32k / 131k` → World Epoch 3 (Social/Cultural Selection) → Expand to `1M / 5M`:** Repeat the cycle of **function-preserving expansion → structural hooks / macro-architecture → RL → live-world natural selection → gated breed promotion**.

---

## 3. Forward Expansion Without Rollback (`N2048 → N4096` and Beyond)

The [Large4096 drive memory experiment](architecture/large4096-drive-memory.md) documents the optional GPU readout, checkpoint boundary and controls for an admitted research scaffold.

Post-RL brains do **not** need to roll back to a pre-RL checkpoint (`R62`) before expanding:

- **Function-preserving lobe doubling:** `PhenotypeGrowthMigration::compile_n2048_to_n4096` in `crates/alife_core/src/phenotype/migration.rs` doubles every one of the 9 lobes. The lower half of each lobe preserves the exact trained `N2048` brain; the upper half adds `2,048` completely dormant (`0.0`-weight) neurons and `32,768` dormant synapses (including fresh `ActionCandidate` and `MemoryContext` decoder capacity).
- **Clean post-RL hand-wiring:** New circuits can read from remapped lower-half sensory/executive/memory/reflex neurons and write cleanly into the dormant upper half of lobes (and fresh `ActionPlanning` decoder synapses) without disturbing trained lower-half weights.
- **Cumulative framework masks (`qualia.framework_mask.v1`):** Each promoted tier freezes its proven circuits into a mask so the next round of RL trains in fresh plastic reserve rather than overwriting lower strata.

### Research migration from `N2048` to `N4096`

Run the [detached migration and cold verification](benchmarks/n4096-research-growth.md) on a research input. Live survivor expansion still requires the breed promotion gates above. The tool has no world, save writer, promotion command or production admission path.

1. **Preserve addresses.** Each old neuron keeps its lobe and ordinal. The receipt maps the inherited template, expressed v11 topology, taps, sparse edges, structural history, KV gates, sensor targets, alpha overrides, replay and masks. Physical GPU bank offsets and canonical synapse IDs are separate coordinate systems.
2. **Scale extension storage.** R86 has a 512-branch allowance within a 4,096-branch N2048 limit. Growth doubles the allowance to 1,024 without adding branches. The N4096 plan can hold 8,192 branches and 2,048 sparse edges. Per-neuron and per-branch bounds stay fixed.
3. **Keep the speech ABI.** `SpeechPayload` reuses one 32 by 32 bank for up to six tokens. Its 1,024 synapses keep their motor-relative coordinates. Adding another bank would require new consumers and a versioned format.
4. **Preserve architecture versions 1 through 5.** Versions 4 and 5 retain their inherited motor layout and explicit memory gain via memory plan v2. Version 5 also retains grip proprioception. Unsupported layouts and schemas fail closed.

---

## 4. Inter-Layer Hooks to Preserve for Future Intelligence & Language Layers

Because higher expansions focus increasingly on **planning, episodic reasoning, and compositional language**, every smaller tier should maintain a clean upward/downward interface:

### Upward Telemetry Bus (Lower Layers → Higher Cortex)
- **Interoceptive valence & urgency:** Clean, unscrambled channels for hunger, fatigue, pain/threat, comfort, social familiarity, and reward-prediction error so higher reasoning stays grounded in why outcomes matter.
- **Efference copy (action-taken & outcome echo):** Explicit readout of what motor/reflex bundle the lower layer just attempted and whether it succeeded or was blocked—required at `32k+` for causal attribution and agency boundaries.
- **Prediction residual / novelty trigger:** Clean surprise signal from `TemporalPredictive` to wake up metabolically expensive deliberation (`ponder_microsteps`, `consequence_rollout`, and later slow cortical bursts) only when reflexes are insufficient.

### Downward Control Bus (Higher Cortex → Lower Layers)
- **Named reflex relay handles:** Keep lower-tier RL reflexes funneled through a compact, identifiable relay bank (the `N2048` 16-channel pristine `InteroceptiveMotivational` Chemical Relay Bank at `n288..n303`, mapped 1-to-1 from `n256..n271` per [NEUROCHEMICAL_CONTRACT.md](NEUROCHEMICAL_CONTRACT.md)) so future `N4096+` executive circuits have clean targets for selective top-down inhibition without rewriting the reflexes themselves.
- **Dedicated memory write/query ports:** Maintain uncluttered write and retrieval gates into `MemoryInterface` (mirroring `R62`'s dedicated RL KV-write port) so higher reasoning and language layers can deliberately store and query episodic facts.
- **Stable language codebook contract:** Preserve `BASIC_VOCABULARY_V1` (`1..=18`) and the `256`-slot codebook (`LearnedAliasDialect` dynamic slots `129..=192`) across every tier, widening sequence/working-context capacity as syntax grows.
- **Multi-timescale ATP-gated cadences:** Keep reflexes tick-rate (`20–60 Hz`), memory/association mid-rate (`5–15 Hz`), and higher reasoning bursts event-gated at lower cadence with real ATP/fatigue cost.

---

## 5. Developmental Over-Provisioning, Critical Periods & Pruning

Biological brains over-produce synapses and dendritic branches early, run high plasticity during a juvenile critical period, and then **prune unused structure and stabilize winners** into adulthood. A-Life adopts this pattern in both offline RL and live gameplay (`AOA-DEV-001`, `AOA-DEV-006`, `AOA-STR-001..007`):

### A. Offline RL ("Juvenile Synaptogenesis → Regrow & Anneal → Ablation-Prune")
1. **Over-provision the plastic reserve at RL start:** Allocate a generous zero-initialized pool of exploratory dendritic branches and sparse edges strictly inside the plastic CDR reserve (e.g., `64–128` exploratory branches and `128–256` sparse edges on `N2048`—still well under global caps and zero-drift at `theta = 0`, never touching protected framework circuits) with higher exploration noise (`sigma`) and learning rate (`lr`). This gives ES/RL combinatorial "lottery ticket" coverage instead of gambling on a small fixed set of initial slots.
2. **Dynamic regrowth during RL:** Periodically prune dead/near-zero CDR slots (or slots repeatedly zeroed by Tier-0 receptor editing) and sprout fresh candidates into freed slots to search richer sensory-to-motor conjunctions.
3. **Anneal and ablation-prune before promotion:** Lower `sigma` and `lr` to polish surviving reflexes, then run a magnitude + ablation pruning pass that removes every CDR branch and sparse edge whose removal causes zero loss on the Crucible, Scorecard, and Tier-0 gate—followed by a short fine-tune and final cold verification pass.
   - **Benefits:** Recovers most of the global branch/edge budget for future tiers, cuts live GPU/ATP cost for 50-creature colonies, and eliminates noisy vestigial wiring before live-world deployment and `N4096` expansion.

### B. Active Play With Child Creatures (Critical Periods & Sleep Pruning)
1. **Child / juvenile stage:** Newborns inherit the stabilized germline core (survival reflexes and drives) plus an open juvenile plastic reserve:
   - Elevated plasticity multiplier (`CriticalPeriod` / `DevelopmentStage`, e.g., `2×–3×` adult rate) in `SocialCommunication`, `MultimodalAssociation`, `WorkingContextExecutive`, and `FlexibleReserve`—while keeping core survival reflexes lower so babies rapidly bond with caregivers, absorb local words/aliases, and adapt to their home biome without accidentally unlearning feeding or hazard avoidance.
   - Elevated bounded structural sprouting (`StructuralPlasticityState` + juvenile dendritic branch slots) driven by local coactivation, eligibility, and prediction surprise.
2. **Maturation & sleep-driven pruning:** As biological age advances past juvenile critical periods (modulated by developmental biochemistry per `AOA-DEV-004`):
   - Sleep consolidation prunes unreinforced juvenile sprouts/branches while consolidating heavily used pathways into slower, more stable `lifetime` weights.
   - Plasticity tapers to an adult baseline—never zero (`AOA-DEV-006`), so adults can still learn deliberately without catastrophic churn or elder brain rot.
   - When an exceptional adult is selected for **Breed Promotion** (`DurableLearnedFounder`), its brain arrives already pruned and consolidated into its leanest form before expanding to the next tier.
3. **Evolutionary & safety invariants:**
   - **Protect innate survival core from pruning:** Neither offline RL pruning nor live child-to-adult sleep pruning may remove protected germline/framework circuits (so a baby raised in a safe nursery never prunes away innate hazard-avoidance or feeding reflexes).
   - **Heritable developmental schedules:** Because critical-period amplitude, duration, and pruning thresholds live in the genome (`DevelopmentalSchedule`, `CriticalPeriod`, `PlasticityGenomeParameters`), live-world natural selection can naturally evolve different life-history strategies (fast-maturing independent lineages vs. longer-childhood, deeply teachable lineages).
