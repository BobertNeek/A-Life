# Roadmap

Prioritize the persistent creature game first (care, grounded learning, save/load, community, breeding, performance), then scale native brains and explore deferred research. Intended organism behavior lives in the [controlling architecture](architecture/ALife_Complete_Organism_and_Intelligence_Architecture_v2.0_CONTROLLING.md).

## 1. Working care loop

- Verify reachable food, eating, rest, recovery, readable needs, and direct Hand care tools on production terrain with a fresh save and one creature.
- Confirm GPU-selected actions match world consequences and visible presentation, and that a useful lesson changes later independent behavior across sleep and fresh-process restore.
- Keep pause, speed, save, load, selection, follow, and New Game consistent across runtime and presentation; failed loads must leave prior state intact, and unavailable GPU hardware must report `Unavailable`.

## 2. Community & generational play

- Extend the loop to a small community with sustainable resources, readable social behavior, reproduction, inherited variation, progressive organ aging, death, and durable lineage records.
- Preserve transaction order: birth archive precedes GPU admission; final life archive precedes retirement; save/load restores the exact family.
- Support practical named breed promotion from one selected individual (retaining a useful skill in a fresh descendant while clearing personal records and leaving the source individual intact). Ordinary mating never clones an acquired adult mind (see [historical promotion decision](https://github.com/BobertNeek/A-Life/blob/f49bc8d94b6f2733bb2fcaa59f10bd5267a079de/docs/reviews/2026-09-11-breed-promotion-scope.md)).
- Support juvenile-to-adult developmental plasticity and sleep-driven pruning of newly sprouted juvenile circuits (`AOA-DEV-006`, `AOA-STR-001`) while protecting innate survival reflexes (see [Brain Scaling & Evolution Plan](BRAIN_SCALING_AND_EVOLUTION_PLAN.md#5-developmental-over-provisioning-critical-periods--pruning)).

## 3. Grounded language & learning

- Investigate concrete learning problems with matched controls and unprompted post-training behavior while preserving acquired state (historical EI campaigns remain in [Evidence](EVIDENCE.md) and do not gate fixes).
- **Grounded "Creature English" expansion:** Preserve `BASIC_VOCABULARY_V1` (`1..=18`) bit-for-bit while expanding the canonical grounded vocabulary (`256`-slot codebook with dynamic novel-word slots), deterministic natural-English input normalization, and honest baby-babble-to-fluent creature output with **zero** LLM output rewriting (`AOA-GOAL-007`).

## 4. Performance: 50 individuals at 20 FPS

- Target hardware: `i7-3770K` / 32 GB / `RTX 3050` 8 GB at 1080p, 20 Hz simulation/cognition cadence, useful learning, individual memory, and exact continuity. **Currently unmeasured on `HEAD`.**
- Profile real play sessions (source, config, population, profiles, frame/tick latency, CPU/GPU memory, bottleneck stage) before further optimization; preserve grounded candidates, private state, GPU selection, and save/load.
- Earlier arithmetic lives in the [historical optimization plan](https://github.com/BobertNeek/A-Life/blob/f49bc8d94b6f2733bb2fcaa59f10bd5267a079de/docs/performance/20261001-fifty-creature-optimization-plan.md).

## 5. Releasable game

- Verify the packaged Windows application on supported hardware: care and retained learning, full family lifecycle, truthful controls, restart continuity, and practical performance. Resolve critical defects using player feedback before release.

## 6. Upper-tier brain scaling & deferred thalamocortical LLM harness (`AOA-DEF-005`)

Keep this track separate from the ordinary playable game (`AOA-GOAL-006`, `AOA-GOAL-007`), following the staged expansion, live-world evolution, inter-layer hook, and developmental pruning strategy in [Brain Scaling & Evolution Plan](BRAIN_SCALING_AND_EVOLUTION_PLAN.md):

1. **Scale native brains cumulatively across world epochs:** Treat `Standard2048` RL as the conserved animal reflexes/drives foundation, finish the playable world and run live-world ecological evolution + gated breed promotion (`DurableLearnedFounder`) before expanding. Progress from `Standard2048` → `Large4096` → `Cognitive32768` / `Student131k` → `Ascended1M` / `Ascended5M` via function-preserving lobe doubling, cumulative framework masks, juvenile over-provisioning + end-of-RL pruning, and clean upward/downward inter-layer hooks (using optional offline high-VRAM GPU compute for heavy training sweeps while keeping local Vulkan hardware authoritative for gameplay and certification). Build substantial native compositional language, `Temporal-Predictive` world models, and consolidated episodic memory (up to `16,384` replay events) **before** coupling an external LLM. Do not bolt a hotlooped LLM onto `Standard2048`/`Large4096`, where extreme parameter asymmetry causes LLM "ventriloquism."
2. **Thalamocortical research harness (once large native brains mature):** Let the continuous WGSL + biochemical brain remain the subcortical executive and steer a frozen small local LLM in VRAM:
   - **Continuous neural steering, zero persona prompts:** Recruit a derived cortical-bridge region (`AOA-REG-006`) from `FlexibleReserve` matching the LLM's hidden width, projecting live interoceptive valence, executive goals, prediction residuals, and recalled episodes into soft-prefix embeddings and mid-layer activation steering vectors.
   - **Dual-rate workspace with metabolic cost:** Keep WGSL reflexes, homeostasis, and motor control at tick rate while running short latent cortical bursts every `4–10` ticks (`h_last` read back into `MultimodalAssociation` and `FlexibleReserve`) that consume real ATP and build fatigue.
   - **Subcortical veto, 3-factor bridge plasticity, and sleep distillation:** `ActionPlanning` retains sole motor/speech authority and vetoes cortical associations contradicting lived `Temporal-Predictive` forecasts or aversive memories; 3-factor neuromodulated plasticity updates bridge weights online; sleep replay distills useful structure into native sparse synapses (`AOA-SLM-006`).
   - **Falsifiable evaluation:** Test functional self-modeling, agency boundaries (efference copy), and interoceptive valence through causal receptor/tract interventions without claiming phenomenal consciousness.
