# `N2048` Neurochemical Response Contract ("The Biological API")

> **Document role:** Authoritative chemical-to-behavior interface between biological chemistry (`alife_core::biochemical_graph`), neural reflex training (`N2048` Crucible RL), Island world vitals (`alife_world`), and future cortical layers (`N4096+`). See [BRAIN_SCALING_AND_EVOLUTION_PLAN.md](BRAIN_SCALING_AND_EVOLUTION_PLAN.md) for tier progression and [FRONTEND_WORLD_SPEC.md](FRONTEND_WORLD_SPEC.md) for physical Island supplies.

## 1. Core Principle (WWCD — Creatures / Norn Architecture)

Decouple **brain reflex training** from **biological tuning & genetic evolution** at the chemical bus:

1. **Train the brain to a fixed, clean chemical API:** During offline RL, episodes inject controlled chemical vectors (`0.0 → 1.0`) so each chemical has a crisp, unambiguous loss function (e.g., identical room with `hunger = 0.85` → forage & eat; `hunger = 0.10` → stay calm / obey speech; `pain = 0.85 + hunger = 0.85` → flee pain first).
2. **Tune real-world survival in biology after training:** Once `N2048` reliably obeys the chemical contract, dialing in Long Gardens and Island survival (appetite curves, fatigue onset, caution, breeding cadence) edits **only** biochemical emitters, thresholds, and decay rates—zero neural retraining and zero catastrophic forgetting.
3. **Evolve temperament through genes in World Epoch 1:** Natural selection mutates `BiochemicalGraphChromosome`, chemistry loci, and `PredispositionChromosome` across generations, producing bold vs. cautious, gluttonous vs. frugal, social vs. solitary, and cold- vs. warm-adapted lineages on top of the same conserved `N2048` reflex core.

---

## 2. Standard 4-Band Concentration Scale

These bands describe possible responses to a drive. Chemistry changes urgency. The creature decides how to act and whether to speak. Any instinct to rest or signal fatigue would come from inherited traits and could vary between creatures.

| Band | Range | Possible response |
| :--- | :--- | :--- |
| **Calm / Satiated** | `0.00 – 0.25` | Reflex **OFF**. Do not compulsively forage/flee/rest; leave motor control open to caregiver speech, play, or future `N4096+` cortex. |
| **Mild / Opportunistic** | `0.25 – 0.55` | Take easy nearby satisfier if no higher drive or caregiver command is active; freely overridden by speech or higher priorities. |
| **Active Drive** | `0.55 – 0.80` | Deliberately pursue satisfier (detour walls, follow scent/explore patches, drop non-essential toys). |
| **High urgency** | `0.80 – 1.00` | An urgent need may draw attention away from play or social activity. |

---

## 3. Anchored `N2048` 16-Channel Chemical Map (Zero ABI Breakage)

`N2048ExperimentalGraphV1::anchored_recipe_digest()` freezes the 16 anchored `Interoception` ports (`lanes 0..15 → n256..n271`). Changing `receptor_count` changes the input layout of the trained brain. Lanes `16..21` (`acetylcholine`, `learning_modulator`, `developmental_hormone`, `sleep_pressure`, `praise`, `endo_ext1`) remain active through global `NeuralReceptorEffects`, `dopamine`, and `BiologicalValueProfile`, and will receive dedicated neurons cleanly during `N2048 → N4096` migration.

### A. Behavioral Drives (`L0..L10 → n256..n266`)

| Priority | Chemical | Homeo Lane | Input Neuron | Relay Neuron | Calm (`<0.25`) | Active (`0.55–0.80`) | Emergency (`>0.80`) | Grounded Sensory Path |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- |
| **P1** | **`pain`** | `L3` | `n257` | `n289` | Normal | Immediate flinch, drop/back away, detour hazard | May interrupt feeding or rest to escape, with or without a call | `tactile[0]`, `pain_signal`, visible hazard, neg. `chemical[0]` smell |
| **P1** | **`fear`** | `L2` | `n260` | `n292` | Bold | Keep distance, wary detour, heed scold | Flee to cover; blocks approaching unfamiliar objects | Hazard bearing, scold/disapproval cue, neg. smell |
| **P2** | **`temperature_stress`** | `L7` | `n258` | `n290` | Comfortable | Leave hot/cold exposure; seek shelter/comfort | Urgent shelter-seeking; overrides play & foraging | `tactile[3]` (hot/radiant hearth/emberstone/lantern), `tactile[4]` (cold/ambient chill); visible hearth `[0.98,0.56,0.16]` / emberstone `[0.96,0.36,0.08]` |
| **P3** | **`hunger`** | `L0` | `n256` | `n288` | Ignore food unless told | Approach visible food, follow L/R scent / explore patches, grab & eat | May keep foraging despite fatigue or signal hunger | Visible food slots, L/R `chemical[0] > 0` smell, sweet `tactile[5]` |
| **Reserved** | **`drive_ext1`** *(retired)* | `L10` | `n266` | `n298` | Unused (`0.0`) | Inactive on `N2048` | — | None |
| **P4** | **`fatigue`** | `L1` | `n259` | `n291` | Little fatigue | May slow down or seek a safe place | May choose `Rest` or keep going. No call is required. | Internal fatigue signal and perceived surroundings |
| **P5** | **`reproductive_drive`** | `L8` | `n264` | `n296` | Non-reproductive | Approach adult peer & court/mate | Strong mate-seeking when fed & safe | Visible `Agent` slots + peer vocal calls |
| **P5** | **`loneliness`** | `L4` | `n261` | `n293` | Fine alone | Move toward peer/caregiver, stay near group | Persistent peer-seeking / friendly call | Visible `Agent` slots + caregiver/peer calls |
| **P6** | **`curiosity`** | `L5` | `n262` | `n294` | Content | Inspect novel objects, roam new patches | Active exploration | `novelty_signal`, visible toys/objects, terrain depth fan |
| **P6** | **`boredom`** (`drive_ext0`) | `L9` | `n265` | `n297` | Content | Seek play/toys/movement when safe & fed | Restless play/roaming | Visible toys (`Ball`, `ActivityToy`), open terrain |
| **Guard** | **`brain_atp`** *(inverted)* | `L6` | `n263` | `n295` | High (`>0.60`): normal | Low (`<0.35`): stop flailing/pondering, favor `Rest` | Critical (`<0.15`): essential reflexes only | Internal metabolic reserve |

### B. Endocrine Modulators (`L11..L15 → n267..n271`)

| Chemical | Homeo Lane | Input Neuron | Relay Neuron | Global `NeuralReceptorEffects` | Behavioral Modulation Contract |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`adrenaline`** | `L11` | `n267` | `n299` | `regional_excitability` | Boosts urgency & decisive action; suppresses `Idle`/`Rest` during threats |
| **`cortisol`** | `L12` | `n268` | `n300` | `plasticity_aversive` | Sustained caution/avoidance after bad food (`VenomPuffShroom`, `SpoiledFood`) or scold |
| **`dopamine`** | `L13` | `n269` | `n301` | `plasticity_appetitive` | Reinforces rewarding food, play, and caregiver praise (`PlayerReward → DOPAMINE`) |
| **`oxytocin`** | `L14` | `n270` | `n302` | *(neural-read)* | Calms `fear`/`cortisol` near familiar peers & caregiver; promotes huddling/bonding |
| **`serotonin`** | `L15` | `n271` | `n303` | `consolidation_gate` | Stabilizes calm stillness, patience, and restful sleep when safe & satiated |

*Toxic / spoiled food note:* `N2048` does not need a separate unwired toxin lane; noxious ingestion routes cleanly through **`pain` (`n257`) + `cortisol` (`n268`) + bitter taste (`tactile_contact[6]`)**.

---

## 4. Priority Arbitration & Encoder Scaling Invariants

1. **Competing needs.** The P1–P6 labels describe the original training priorities. When hunger and fatigue coincide, either seeking food or resting may make sense given the animal’s surroundings, inherited tendencies and experience.
   - **Voluntary rest.** The [inherited reflex](../crates/alife_core/src/phenotype/io_compile.rs) can bias the choice toward `Rest`. Fatigue alone does not prescribe an action or a word.
   - **Physiological sleep.** The [sleep controller](../crates/alife_core/src/sleep.rs) can put the body to sleep independently of that choice. The [inherited brain and chemistry traits](../crates/alife_core/src/evolutionary_genetics.rs) set the sleep-pressure threshold used by the [runtime](../crates/alife_runtime/src/canonical_preparation.rs). The separate fatigue cutoff currently uses the shared value `0.9`.
2. **Exact GPU Encoder Scaling (`closed_loop_encode.wgsl`):**
   - Homeostasis lanes enter `n256..n271` as `source * interoceptive_gain * regional_excitability + (state_gate - 0.5) * 0.05`.
   - Under `early_mammal_reference()`, `interoceptive_gain = 0.50` and baseline `regional_excitability ≈ 0.58` (`adrenaline = 0.20`), so a raw `1.0` chemical enters as `~0.29`, rising up to `~0.50` under high `adrenaline`.
   - **Invariant:** Never alter `interoceptive_gain` on `R62` (it would shift frozen hand-wired thresholds). Train all dose-response curves through the exact GPU encoder and **jitter `adrenaline` during non-emergency episodes** so the network never misreads an adrenaline spike as phantom hunger or fatigue.

---

## 5. Zero-Drift, Zero-ATP `n288..n303` Chemical Relay Bank & Motor Gradient Highway

In `R62`'s CSR synapse graph, `InteroceptiveMotivational` (`n256..n271`) projects only into `1968..1983` → `1216..1231`, a **dead end with zero outgoing CSR path to any motor family** (`Approach`, `Avoid`, `Contact`, `Ingest`, `Rest` all receive `0` CSR synapses from `n256..n271`, and `Rest 1744..1759` receives `0` incoming CSR synapses from anywhere). Without bridging this gap, WGSL PPO has mathematically zero gradient from chemicals to motor actions.

`InteroceptiveMotivational` neurons **`n288..n303`** are `16 / 16` pristine (`0` incoming CSR, `0` outgoing CSR, `bias = 0.0`, `Tanh`, `0 / 16` protected, zero `R62` branches/edges). Furthermore, in `closed_loop_recurrent.wgsl`, every gated `v11_dendritic_branch` increments `branches_evaluated` / `inputs_evaluated` ATP cost (shifting `brain_atp` on 512-decision `frozen-29` mazes), whereas `v11_sparse_edges` carry full forward + backward BPTT gradients in `foundation_train.wgsl` at **zero extra dendritic ATP cost**. We therefore build a two-stage pure-sparse-edge **Zero-Drift Chemical Relay Bank** (`r62_chem_relay_recipe.json` + `r62_chem_relay_framework_mask.json`):

1. **Stage 1 — 16-Channel Relay Bank (`n256 + k → n288 + k`, `k ∈ 0..15`):**
   - `16` fixed `v11_sparse_edges` (`weight = +2.0`, `-2.0` on inverted `brain_atp / n263`). Verified live on GPU: every relay `n288..n303` swings cleanly across Calm → Active (`+0.125` to `+0.648`, with `hunger +0.579`, `pain +0.630`, `fatigue +0.603`, `drive_ext1 +0.648`) at `0` extra dendritic ATP cost.
2. **Stage 2 — Motor Gradient Highway (`76` `v11_sparse_edges`, `n288..n303` → Motor `TP` Tiles & `Rest`):**
   - Per-group zero-drift weights (`Z5_micro`: `Avoid_TP 0.0004`, `Contact_TP 0.0004`, `Approach_TP 5e-5`, `Ingest_TP 2e-5`, `Rest 1747..1756 1e-5`, `Rest 1757..1759 0.001` — well above AdamW `eps = 1e-8`, so AdamW normalizes gradients to full-sized PPO updates) feed `n288..n303` into:
     - **`Approach_TP` (`1329..1343`, excluding protected-heavy `n1328`)** → `120+` trainable CSR synapses to `Approach` (`--unlock-approach-steer`),
     - **`Avoid_TP` (`1088..1103`)** → `192` trainable CSR synapses to `Avoid`,
     - **`Contact_TP` (`1296..1311`)** → `160` trainable CSR synapses to `Contact`,
     - **`Ingest_TP` (`1056..1071`)** → `224` trainable CSR synapses to `Ingest`,
     - **`Rest` (`1747..1759`, 13 free motor neurons)** → `312` direct trainable `ActionCandidate(Rest)` decoder synapses.
   - **Verified Tier-0 & Budget (`R62 + r62_chem_relay_v1`):** `frozen-29 = 98.33/100` (exact match to base `R62`), `52`-room Dev retention `= 0.9183` (`+0.0000` drop, `0` forbidden, `0` errors), `ppo_init` verified `27,376 / 32,768` trainable synapses (`vnext = True`). Consumes `0` dendritic branches (`306 / 512` remain free) and `92` sparse edges (`936 / 1,024` remain free).
   - **Forward hook for `N4096+`:** Once `N2048` reflexes lock at low plasticity, `n288..n303` serves as the exact 16-channel **Downward Control Bus** where higher cortical layers selectively inhibit individual instincts (impulse control) without rewriting the survival core.

---

## 6. Training, Bio-Steering Gate & Island Integration Rules

The [N2048 survival benchmark](benchmarks/n2048-survival.md) defines the current deployment criteria. Low hunger is a comparison condition. Eating while full is allowed. The reserved `drive_ext1` channel (`L10`, `n266`, `n298`) reads zero.

1. **Harness-Only Chemical Overrides (`hot_weight_workbench`):**
   - Training and benchmark room specs may specify optional `initial_chemicals` (initial drives/hormones applied after spawn) and `chemical_clamp` (optional per-tick hold for clean dose-response measurement). Live gameplay never uses clamps.
2. **Paired Dose-Response Crucible Arms:**
   - Train identical room geometries across paired chemical doses (`Calm` vs. `Active`, `Emergency` conflict overrides, `adrenaline` jitter, and L/R mirror twins) so visual shortcuts cannot bypass the chemical bus.
3. **Bio-Steering Verification Gate:**
   - Hold `N2048` weights completely frozen and sweep chemical doses (and virtual mutant biochemical profiles: *hungry*, *satiated*, *pained + hungry*, *fatigued*, *scared*, *thermal-stressed*, *social/mating*). Graduation requires crisp, mirror-symmetric behavior flips controlled solely by chemistry, followed by a multi-generation **Generational Survivor Loop** check.
4. **Island World & Genetics Wiring (Shipped Cue & Hook Specification):**
   - **Island Vitals → Neurochemical Bus:** Ambient thermal exposure (`air < 0.62` or `air > 1.03`) drives `temperature_stress` (`n258`), while comfortable microclimates (`0.003`/tick) and radiant warmth / shelter (`0.008`/tick near hearth, hot spring, emberstone, or cozy nest) passively relieve awake thermal stress. `DriveChannel::Extension1` (`drive_ext1`, `L10`, `n266`) is retired and left untouched by Island simulation ticks.
   - **Grounded Island Sensory Cue Table (1:1 with `ScenarioSpawnPropSpec` `surface_chemical` / `surface_color` / `surface_material` / `surface_temperature`):**
     - **Sanctuary Pavilion Hearth (`island-landmark-pavilion_hearth`):** `color = [0.98, 0.56, 0.16]`, `material = [0.75, 0.35, 0.18]`, `shape = [0.80, 0.45, 0.80]`, `chemical = [0.0, 0.0, 0.0]`, `surface_temperature = 0.72`; radiates warmth into `tactile_contact[3]` linearly up to `5.5` m.
     - **Volcanic Emberstone (`island-landmark-volcanic_emberstone-*`):** `color = [0.96, 0.36, 0.08]`, `material = [0.85, 0.25, 0.15]`, `shape = [0.78, 0.62, 0.78]`, `chemical = [-0.75, 0.0, 0.0]` (Band 1 hazard scent, zero `chemical[1]`), `surface_temperature = 0.88`; radiates heat into `tactile_contact[3]` linearly up to `4.0` m.
     - **Camp Lantern (`IslandCareKind::Lantern`):** `color = [0.98, 0.72, 0.24]`, `material = [0.65, 0.45, 0.20]`, `shape = [0.35, 0.55, 0.35]`, `chemical = [0.0, 0.0, 0.0]`, `surface_temperature = 0.65`; radiates warmth (`0.50` peak) into `tactile_contact[3]` up to `6.0` m during Dusk/Night.
     - **Hot Springs & Ambient Air:** Hot Springs emit warm `tactile_contact[3] >= 0.65`; ambient chill (`air < 0.62`) feeds `tactile_contact[4]`, ambient heat (`air > 1.03`) feeds `tactile_contact[3]`. Non-thermal Island landmarks and decorative care props (including `DewBowl`) neutralize `chemical[1..3]` and `surface_temperature = 0.0` to avoid Band 2/3 scent collisions.
   - **Partner scent** raises reproductive drive (`n264`) in healthy, sufficiently fueled adults. Both animals must have reached puberty. An eligible opposite-sex adult within 24 m supplies a cue that weakens with distance and stops at solid barriers. The reproductive emitter responds to the strongest cue weighted by inherited mate preference. The two nostrils sample local concentrations in `smell_chemistry[6..8]`, so the brain can learn which way to turn. Either adult can initiate mating by directing the shared activation motor (213) at the other within hand reach (1.25 m). The same motor operates toys. Proximity alone cannot start a fertility trial. An uninterrupted activation gives the pair one attempt, subject to pair eligibility, physical readiness and post-mating inhibition. Both scent and contact require a male and a female. The female carries one pregnancy for 30 simulated seconds and is unavailable to potential mates until delivery. The Island has a separate incubation period after laying. Gardens have live births.
   - **Egg cost and birth energy** are independent. At conception each parent spends 10% of its genetic investment budget, capped at 10% of the energy above its 0.20 reserve. An Island egg records the combined cost. A hatchling or live-born offspring starts with every organ at full energy. Incubation and hatching charge neither parent again.
   - **Genetic Expression (`BiochemicalPhenotype::with_chromosome_traits`):** Default-centered around `early_mammal_founder()` midpoints (`reproductive_threshold = midpoint(0.62, 0.69)`, `temperature_tolerance = midpoint(0.47, 0.54)` — exact identity on baseline / `R62`). Genetic variation symmetrically modulates `REPRODUCTIVE` baseline, `MatingOpportunity` emitter threshold/gain, and `DriveChannel::Reproductive` receptor onset/sensitivity (preserving full `[0, 1]` reachability at saturation), and modulates `TemperatureStress` emitter & `DriveChannel::TemperatureStress` receptor comfort threshold and sensitivity.
