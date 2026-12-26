# N2048 Brain Atlas, WGSL Execution & Mask Audit Reference

Authoritative source: `crates/alife_core/src/foundation.rs`, `phenotype/io_compile.rs`, `dendritic.rs`, `activity.rs`, `neural_receptors.rs`, `crates/alife_gpu_backend/shaders/closed_loop_*.wgsl`, `crates/alife_training/src/types.rs`, `docs/NEUROCHEMICAL_CONTRACT.md`.

## 1. Contiguous 9-Lobe Layout (`N = 2048`, 16-Neuron Aligned)

| Lobe | Range | Len | Cadence | Priority | Bias | Key Sub-Banks |
|---|---:|---:|---|---|---:|---|
| `PerceptualIntegration` | `0..256` | 256 | `Hot60Hz` | Essential | `0.0` | Sensory (`0..42`) & Body (`0..13`) encoder ports; **`n0` = resting sensory reference** |
| `InteroceptiveMotivational` | `256..384` | 128 | `Hot10To30Hz` | Essential | `0.0` | **Chemical ports `256..272`**, **Zero-ATP Relay Bank `288..304`**, free `272..288` & `304..384` |
| `SocialCommunication` | `384..640` | 256 | `Hot15To60Hz` | Medium | `0.0` | Social/dialogue state; `SILENT_INNER_SPEECH` pools `384..640 -> 1632..1648` |
| `MultimodalAssociation` | `640..896` | 256 | `Hot15To60Hz` | High | `0.0` | 256 bit-encoded language/prior lanes (`HeardLanguage` 128b + `SemanticPrior` 128b, `scale=0.5`) |
| `TemporalPredictive` | `896..1344` | 448 | `Hot15To60Hz` | High | `0.0` | Rollout (`896..968`), MemoryContext targets (`896..960`), `VisibleObject` V2 (`908..916`, `928..976`), Motor TP tiles (`1056..1071`, `1088..1103`, `1296..1311`, `1328..1343`), dead-end `1216..1231` |
| `MemoryInterface` | `1344..1600` | 256 | `Hot5To15Hz` | Low | `0.0` | MemoryContext inputs (`1344..1408`); free scratch/relay pools (`1456..1599`, verify unoccupied!) |
| `WorkingContextExecutive` | `1600..1728` | 128 | `Hot15To60Hz` | High | `0.0` | vNext 16×16 KV Scratchpad (`1600..1680`), free executive pool (`1680..1728`) |
| `ActionPlanning` | `1728..1952` | 224 | `Hot60Hz` | Essential | **`0.05`** | 8 Motor families (`1728..1856`), SpeechPayload in (`1856..1888`) & out (`1888..1920`), tail (`1920..1952`) |
| `FlexibleReserve` | `1952..2048` | 96 | `Hot5To15Hz` | SleepOnly | `0.0` | Tile 0 (`1952..1968`), V1 dead-end `1968..1984`, **Semantic Role Summary (`2016..2048`)** |

## 2. Sensory Packing, Chemical Bus & Motor Maps

### 2.1 Anchored Chemical Ports (`n256..n271`) & Priority Hierarchy
`Interoception` hard-maps 16 Homeostasis lanes (`scale=1.0, bias=0.0, clamp=[-1, 1]`):

| Neuron | Port / Drive | Priority | Relay (`n288..n303`) | Notes |
|---:|---|---|---:|---|
| `n256` | `hunger` (L0) | **P3** Survival | `n288` (`+2.0`) | Food approach/eat |
| `n257` | `pain` (L3) | **P1** Emergency | `n289` (`+2.0`) | Immediate flinch/avoid; vetoes eating/rest/social |
| `n258` | `temperature_stress` (L7) | **P2** Thermal | `n290` (`+2.0`) | Seek cool shade / warm hearth |
| `n259` | `fatigue` (L1) | **P4** Recovery | `n291` (`+2.0`) | Stop moving & rest/sleep |
| `n260` | `fear` (L2) | **P1** Emergency | `n292` (`+2.0`) | Retreat / caution |
| `n261` | `loneliness` (L4) | **P5** Social | `n293` (`+2.0`) | Approach peers when calm/fed |
| `n262` | `curiosity` (L5) | **P6** Explore | `n294` (`+2.0`) | Explore/inspect novel objects |
| `n263` | `brain_atp` (L6) | **Guard** | `n295` (`-2.0`) | Inverted: high = healthy, low = depleted |
| `n264` | `reproductive_drive` (L8) | **P5** Breeding | `n296` (`+2.0`) | Adult-gated; never fires in juveniles |
| `n265` | `boredom` (L9) | **P6** Play | `n297` (`+2.0`) | Play / toy engagement |
| `n266` | `drive_ext1` (L10) | *Reserved* | `n298` (`+2.0`) | Fixed at zero for N2048 checkpoint compatibility |
| `n267..n271` | `adrenaline`, `cortisol`, `dopamine`, `oxytocin`, `serotonin` | Modulators | `n299..n303` | Excitability, aversive/appetitive plasticity, bonding, consolidation |

- **Priority order:** `P1 (pain, fear) > P2 (temperature_stress) > P3 (hunger) > P4 (fatigue, low ATP) > P5 (reproductive_drive, loneliness) > P6 (curiosity, boredom)`.
- Unmapped homeostasis lanes `16..21` (`acetylcholine`, `learning_modulator`, `developmental_hormone`, `sleep_pressure`, `praise`, `endo_ext1`) act only through global receptors/plasticity, not dedicated input neurons.

### 2.2 SensoryChannel (`0..42`), Body (`42..55`) & Candidate Vector (`0..23`)
- **SensoryChannel (`0..42` -> `PerceptualIntegration 0..256`):**
  - `0..16`: 16 terrain depth rays spanning `±110°` (`VISION_HALF_ANGLE`), primary pitch `-0.18` + 7 lower opaque pitches, normalized `hit / HEADLESS_VISION_RADIUS`.
  - `16..24`: auditory (`16` max heard confidence, `17` praise, `18` disapproval, dialogue cues).
  - `24..32`: `smell_chemistry` (4 bands × bilateral L/R sampled at `±0.25 m`).
  - `32..40`: `tactile_contact` (`32` contact/damage, `33` ground, `34` carrying/grip, `35` heat, `36` cold, `37` sweet taste, `38` bitter taste, `39` previous-tick actual `Blocked` receipt).
  - `40`: `pain_signal`, `41`: `novelty_signal`.
- **Exact receptor indices are checkpoint-specific** (`sensor_layout_seed` deterministic mapping; inspect `phenotype.sensor_encoder` via `inspect_recipe.py` — never hardcode indices across unrelated founders!). In the `R69–R82` lineage, common zero-referenced ports include: `0` resting reference, `33/34` peer odor (note `33` superposes depth `18` + left peer odor), `37/38` bilateral food odor, `105` grip occupancy, `199` vertical velocity (`vel.y`), `237` tactile contact, `243` forward motion/speed, and `L/R` depth ray pairs.
- **Candidate Feature Vector (`0..23`, used by `ActionCandidate` decoder):**
  `[0..2]` bearing, `[2]` distance, `[3..6]` rel_velocity, `[6..9]` color, `[9..12]` material, `[12..15]` shape, `[15..18]` chemical (lane `15` = innate food/hazard taste; zeroed at distance in grounded sensing!), `[18]` contact, `[19..21]` proprioception, `[21]` temperature, `[22..24]` terrain.

### 2.3 Motor Families, Speech & vNext Banks
- **8 Motor Families (`1728..1856`, 16 units each)**. Locks below apply only when `ppo_init` builds a framework mask. Without a mask every synapse is trainable.
  - `1728..1744` `Idle` (**hard-locked** in `StageTrainableMask`)
  - `1744..1760` `Rest` (`0` incoming CSR in R62; `1747..1759` free pool)
  - `1760..1776` `Inspect`
  - `1776..1792` `Approach` (`unlock_approach_steer` unlocks only `[1776,1777,1778,1779,1782,1783,1788,1789]`, protecting `1784/1791`)
  - `1792..1808` `Avoid`
  - `1808..1824` `Contact`
  - `1824..1840` `Ingest`
  - `1840..1856` `Other` / Vocalize / Play (**hard-locked** in `StageTrainableMask`)
- **SpeechPayload:** Input `1856..1888` (**hard-locked**; `1856..1874` static, `1874..1888` recurrent loop); Output `1888..1920` (`0..8` SpeechActKind, `8..16` 8-bit token ID, `16` emit, `17` stop, `18..32` recurrent control).
- **16×16 KV Scratchpad (`1600..1680`):** `1600..1616` Key, `1616..1632` Value, `1632..1648` Query, `1648` write gate (`act > 0.25`), `1649` reset gate (`act > 0.5`), `1664..1680` Readout (`M @ q`, clamped `[-2, 2]`).
- **Consequence Rollout (`896..968`):** `896..920` `pred_blocked`, `920..944` `pred_pain`, `944..968` `pred_valence`.
- **Semantic Role Summary (`2016..2048`):** `tid >= 15` guarded Qwen3-0.6B shift-invariant pooling into `4×8` banks.

## 3. Structural Traps, Dead Ends & Leak Cones

1. **Birth-Dendrite Motor Polarity Asymmetry (`1728..1791` vs. `1792..1855`):**
   - `GpuV11CausalState::for_phenotype` auto-installs 64 birth dendritic branches (`threshold=-1.0, gain=6.0`) onto `1728..1791` (`Idle`, `Rest`, `Inspect`, `Approach`), giving them a **positive resting baseline (~`+0.56`)**.
   - `1792..1855` (`Avoid`, `Contact`, `Ingest`, `Other`) lack birth dendrites and sit **negative** at rest due to `local_threshold_shift = 0.25`. Always check resting activation sign before designing motor edits!
2. **Compiled CSR Dead Ends (Never Trust Lobe Diagrams):**
   - Frozen V1 interoception: `n256..n271 -> 1968..1983 -> 1216..1231` has **0** CSR paths to any motor family.
   - `Rest (1744..1759)` has **0** incoming CSR synapses in R62 (requires `v11_sparse_edges` or branches to receive signal/gradient).
   - `PI 128..143` (carrying 15/16 terrain vision rays in R62) projects ONLY to `TP 912..927 -> MI 1584..1599`, a **0-motor CSR dead end**. Only 2 of 14 `r=0` vision tiles in R62 are both motor-reaching and speech-disjoint: `PI 224..239 -> Approach_TP 1329..1343` (skipping protected `n1328`) and `PI 144..159 -> Ingest_TP 1056..1071`.
3. **PPO Freeze Mask & Speech Leak Cones (`crates/alife_training/src/types.rs:673-805`):**
   - With a framework mask, `StageTrainableMask::from_framework_mask_json_with_options` freezes the SpeechPayload decoder and protects Idle, Other and speech input neurons. Recurrent protection checks the target only. Other decoder synapses check both endpoints. Audit upstream paths separately. The default steering unlock removes the eight listed Approach neurons from protection unless listed in `protected_neurons.motor_protected`.
   - **Critical pitfalls caught in `R64` audit:**
     - `MemoryContext` decoder (`4,096` synapses, `1344..1407 -> 896..959`) is **NOT** hard-frozen by `types.rs` — lock it explicitly via `protected_decoder_edits`!
     - Locking speech output neuron `S` fails if 1–2 hop upstream neurons (`Avoid 1792..1807 -> 1840..1855`, especially `n1796 -> 1855: -28.055`, or `2016..2031` semantic role summary) remain trainable.
     - `r=1` (`SocialCommunication 608..623 -> Ingest_TP 1056..1071`) and `r=6` (`SpeechPayload 1872..1887 -> Ingest`) cross-leak speech into eating.
     - **Exploit:** `protected_decoder_edits` is checked **before** `match synapse.kind()`, so any individual synapse index in `0..32767` (Recurrent or Decoder!) can be surgically frozen (e.g., locking `Avoid` `r=5` recurrent inputs while unlocking `ActionCandidate(Avoid)` decoder synapses).

## 4. WGSL Execution, ATP Cost & Plasticity Equations

- **Effective weight:** `w_eff = w_genetic + w_lifetime + alpha * w_fast`.
  - Sign policies: `LateralInhibition` = `StrictNegative` (`< 0`, AdamW `<= -1e-4`); `Homeostatic` & non-V3 `MotorProposal` = `Nonnegative` (`>= 0`, AdamW `>= +1e-4`); decoders & others = `Signed`.
- **Recurrent microstep** (`leak = 0.25`, `Tanh`, 2–4 microsteps or up to `8` when pondering):
  - `z_i = b_i + encoded_i + g_proj * (S_csr + S_sparse + S_vnext + S_dend) - g_homeo * m_i - theta_shift`
  - `a_i(t) = 0.75 * a_i(t-1) + 0.25 * tanh(z_i)`
  - Cadence: `Hot60Hz` every microstep; `Hot15To60Hz`/`Hot10To30Hz` on even microsteps; `Hot5To15Hz` on microstep `0` only. **`v11_sparse_edges` fire on every microstep.**
- **Dendritic branch math & ATP cost:**
  - `excess = max(sum(a[src_k] * w_k) - threshold, 0); S_dend += tanh(excess) * output_gain`.
  - Each evaluated branch costs `1 + input_count` work units per microstep by default, even at zero excess. With `gated_only_dendritic_atp=true`, only positive excess incurs this charge. Zero output gain alone never exempts an active branch.
  - Live organ energy debit scales by `(weighted_work_total * 1e-6) * metabolic_turnover * 2^(0.56 - brain_atp_efficiency)`. Ungated branches or 24–33 cell delay chains silently burn ATP and break 512–1024t mazes and long lives; **`v11_sparse_edges` add `0` dendritic ATP**.
- **BrainAtp Q16 throttle:** `Full >= 75%`, `Reduced 50..75%` (drops `NonEssential`, `microsteps - 1`), `EssentialOnly < 50%` (`min_microsteps = 2`).
- **3-Factor plasticity & sleep:** Fast weights clamp within `[-8, 8]` (default `[-2, 2]`). Sleep consolidation updates `lifetime` clamped to `±weight_limit` (default `4.0`) and decays `fast`. Verify that masked weights, moments and integer optimizer ages retain their previous values.
