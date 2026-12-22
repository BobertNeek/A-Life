# Standard2048 R83 working-set capacity counterfactual

This note records an independent counterfactual test of the R83 baseline-preservation difference between pre-repair commit `366f340e` (`control`) and the first gene-expression repair `2afb0a7e` (`prod`, documented at `d944c32e`).

## Findings

1. **Active concept capacity (`16` vs `32`) alone reconciles all 1,072 six-step trials bitwise, but is insufficient for `53047 L u_detour` and the 116-room suite.**
   - R83's saved genome carries `active_concept_limit = 16` and `active_gap_limit = 4`, with 256 stored concepts and 0 open gaps in its restored topology sidecar.
   - Restoring only effective concept capacity to `MAX_ACTIVE_CONCEPTS = 32` (`concept32`, keeping `active_gap_limit = 4` and honest work/ATP billing intact) reconciled **1,072 / 1,072** six-step chemistry trajectories bitwise in IEEE-754 `f32` against `chemistry-control.json` (eliminating all 360 neural mismatches: `heat: 194`, `neutral: 101`, `sham: 41`, `food_base: 24`).
   - On `53047 L u_detour` (1,024 steps), `concept32` reconciled steps `0..58` bitwise across all 2,048 neurons and `interval_observations`, eliminating the step-12 `brain_atp` (neuron 263) divergence and step-23 candidate divergence seen in `prod`.
   - However, at **step 59** `.after.energy` became `+1` ULP (`+5.96e-8`) higher in `concept32` than in `control` (growing to `+32` ULPs by step 117), causing neuron 256 (`hunger`) to diverge by 1 ULP at step 62, logits at step 81, and the same step-118 choice flip (`605` instead of `105`), so `53047 L u_detour` still scored `0` (`115/116` room observations matched `control`).
2. **Active gap capacity (`4` vs `32`) is the exact second cause.**
   - R83 starts with 0 open gaps; while open unresolved gaps remain `<= 4` (including all 6-step chemistry trials and `u_detour` steps `0..58`), `active_gap_limit = 4` and legacy `MAX_ACTIVE_GAPS = 32` behave identically.
   - At step 59 of `53047 L u_detour`, open gaps exceed 4, capping `gap_ops` at 4 in both `prod` and `concept32` and lowering cognitive energy billing (`debit_energy_pro_rata`).
   - Holding **both** `concepts = 32` and `gaps = 32` (`concept32+gap32`) on the otherwise unmodified `d944c32e` (`2afb0a7e`) codebase reconciled **100% of `53047 L u_detour` bitwise** across all 1,024 steps × 2,048 neurons (`0` ULPs, identical `decision_traces`, `interval_observations`, and `navigation_outcome`, score `1`) and **all 116 / 116 public room observations** (`0` diffs vs `control-shared-public`).
   - Because `concept32+gap32` still uses `2afb0a7e`'s `target_bound_topology_scores` (scanning only the active 32 concepts/gaps rather than all 256), GPU shaders, developmental plasticity gains, predictor, and memory paths, those changes caused zero bitwise drift on R83.

## Paired counterfactual summary

All runs used the immutable R83 checkpoint (`1871203b747df2f4fe891c55c27fbf51d87dbb3f13afd50768e14440f98011d4`), `room_revision = 4`, `biochemical_atp = true`, `plasticity_mode = "active"`, `controlled_gpu_time_ns = 0`, audio and SLM disabled, on the same NVIDIA GeForce RTX 3050 Vulkan driver (`e26da364c539829d79f7588984d0b24aa932b8220107eb24a453bf52e6acc0f0`) under `guarded.py`.

| Evaluator (`concepts / gaps`) | 1,072 six-step actions vs control | 1,072 six-step `f32` traces vs control | 116 room obs vs control | `53047 L u_detour` score | `u_detour` first `f32` act diff vs control | `u_detour` step-118 choice (`105` vs `605` logits) | `u_detour` 1,024-step `f32` SHA-256 |
|---|---:|---:|---:|---:|---|---|---|
| `control` (`366f340e`, `32 / 32`) | baseline | baseline | baseline (`116/116`) | `1` | — | `105` (`1918.71` vs `1912.37`) | `8dfe17063399f622...` |
| `prod` (`2afb0a7e`, `16 / 4`) | `1072/1072` | `712/1072` | `115/116` (`u_detour=0`) | `0` | step 12, unit 263 (`2` ULP) | `605` (`1914.34` vs `1912.37`) | `69841d247468081c...` |
| `concept32` (`d944c32e`, `32 / 4`) | `1072/1072` | `1072/1072` | `115/116` (`u_detour=0`) | `0` | step 62, unit 256 (`1` ULP) | `605` (`1910.69` vs `1912.37`) | `01bc9592dc10e3cc...` |
| `concept32+gap32` (`d944c32e`, `32 / 32`) | not re-run* | not re-run* | `116/116` (`0` diffs) | `1` | none (`0` ULP across 1,024 steps) | `105` (`1918.71` vs `1912.37`) | `8dfe17063399f622...` |

\* `concept32` (`32 / 4`) already achieved `1072/1072` bitwise action and `f32` neural-trace parity with `chemistry-control.json` across all six-step trials (open gaps never exceeded 4 within 6 steps).

### Direct intervention proofs

- **Concept override (`16 -> 32`)**: comparing pre-action `observed_drives[6]` (`brain_atp`) on `53047 L u_detour` between `concept32` and `prod` shows `concept32` lowered `brain_atp` by `-5.96e-8` (`-1` ULP) at steps 12–14, `-1.19e-7` (`-2` ULP) at step 15, `-1.79e-7` (`-3` ULP) at steps 16–17, `-2.38e-7` (`-4` ULP) at step 18, and `-2.98e-7` (`-5` ULP) at step 19, while matching `control` `.after.energy` at `0` ULP through step 58 (whereas `prod - control` already grew to `+44` ULPs by step 58).
- **Gap override (`4 -> 32`)**: comparing `concept32+gap32` against `concept32` shows `0` ULP difference on steps `0..58`, then `.after.energy` drops by `-5.96e-8` (`-1` ULP) at step 59, `-1.19e-7` (`-2` ULP) at steps 60–61, and `-1.79e-7` (`-3` ULP) at steps 63–64 (with `brain_atp` dropping `-1` ULP at step 63), bringing all 1,024 steps back to bitwise identity with `control`.

## Reproducible recipe

Run in a disposable worktree at `d944c32e` (do not commit the temporary override; restore immediately after building). A cloned checkpoint was not used because changing `active_concept_limit` alters the checkpoint SHA-256 and compiled `phenotype_hash` validated against saved GPU assets and `--reference` matching.

1. Apply one temporary global override in `crates/alife_core/src/topology/working_set.rs` (`ActiveContextLimits::for_brain`):
   - `concept32`: `Self { concepts: crate::MAX_ACTIVE_CONCEPTS, gaps: plan.active_gap_limit().into() }`
   - `concept32+gap32`: `Self { concepts: crate::MAX_ACTIVE_CONCEPTS, gaps: crate::MAX_ACTIVE_GAPS }`
2. Save `git diff`, build with normal release features, copy the binary out, and restore the worktree:
   ```powershell
   cargo build --locked --release -p alife_game_app --features hot-weight-workbench --bin hot_weight_workbench
   git checkout -- crates/alife_core/src/topology/working_set.rs
   ```
3. Run all GPU probes under the lab guard with audio and SLM disabled (`DIR = D:\Qualia-Local-Lab-20261128\runs\R83-expression-audit-20261221-223738`, `CP = D:\Qualia-Local-Lab-20261128\source\R83\Current.alife-checkpoint`):
   ```powershell
   $env:ALIFE_NO_AUDIO = "1"
   python -B "$DIR\guarded.py" python -B "$DIR\neon-concept-control\probe_concept32_udetour.py"
   python -B "$DIR\guarded.py" python -B "$DIR\neon-concept-control\probe_concept32_rooms.py"
   python -B "$DIR\guarded.py" python -B scripts/n2048_chemical_expression.py "$DIR\neon-concept-control\hot_weight_workbench.exe" "$CP" "$DIR\neon-concept-control\chemistry-concept32.json" --reference "$DIR\chemistry-control.json"
   python -B "$DIR\guarded.py" python -B "$DIR\neon-concept-control\probe_concept32_gap32_udetour.py"
   python -B "$DIR\guarded.py" python -B "$DIR\neon-concept-control\probe_concept32_gap32_rooms.py"
   ```

## Provenance digests

All raw binaries, patches, and reports live in `D:\Qualia-Local-Lab-20261128\runs\R83-expression-audit-20261221-223738\neon-concept-control\`.

| Artifact | SHA-256 |
|---|---|
| `source/R83/Current.alife-checkpoint` (unchanged) | `1871203b747df2f4fe891c55c27fbf51d87dbb3f13afd50768e14440f98011d4` |
| `control/hot_weight_workbench.exe` (`366f340e`) | `8be874502ac5b6044841b3c097d6c21b61eedbaab8a8f6967e79327f663a953f` |
| `prod/hot_weight_workbench.exe` (`2afb0a7e`) | `2dfe284d1f42305112a3aefe0017032b495f7869a77c9772b3a8043728883fca` |
| `chemistry-control.json` | `93a541662a359a46ef31e4e1ec86f465f5d7fbc376b50cc90500ca54cbb6d64a` |
| `chemistry-prod.json` | `c911e437b11f9a64ba01a3b92c17e3d50f6b839b0969813d8beec8363429f37b` |
| `neon-concept-control/concept32.patch` | `cc7d815a472a76d62f77f122c3ec2f24f3d0de84f87bbf8d4acbc09c83e95afa` |
| `neon-concept-control/hot_weight_workbench.exe` (`concept32`) | `970e5789f734960bb8a13d543030a1a3c0740af98e66c308287186e6d8343d60` |
| `neon-concept-control/udetour_concept32_summary.json` | `2fa36566751e82100d6a3e684d87e3a8b5780cf5cb014163d1cfa9ae59cf3899` |
| `neon-concept-control/rooms-21419.json` (`concept32`) | `8214652c72410138be305cddfc93bf99132a528729cc4210fabae3e36e03f39b` |
| `neon-concept-control/rooms-53047.json` (`concept32`) | `3d82cd49cae1ac1618f59ca970bd31d0b5fc9f4637d8e2e962c2b3a63822e11f` |
| `neon-concept-control/chemistry-concept32.json` | `b5c6b029fbe94a102c931d07ca166bdc14274cb3782ab5ae489823147f6e8fe6` |
| `neon-concept-control/concept32_gap32.patch` | `96081aff3110cd94be9df7fc7fab344f8d32edb0b68b3d2a1067ac950c9e701e` |
| `neon-concept-control/hot_weight_workbench_concept32_gap32.exe` | `face14d0e88e6eb1d44fdf5d332f893f158f545f63b98d90538cd801c661f78f` |
| `neon-concept-control/udetour_concept32_gap32_summary.json` | `d37b91b424cac857a6e9dfabf68081864d3c6fe386f13556a3c8a11df9c5b6a2` |
| `neon-concept-control/rooms-concept32-gap32-21419.json` | `6e6280a81c9f2aa6b8de68e4b61f1aabdad62e993975cc69928ac162e68a54d3` |
| `neon-concept-control/rooms-concept32-gap32-53047.json` | `6e6280a81c9f2aa6b8de68e4b61f1aabdad62e993975cc69928ac162e68a54d3` |

## Recommendation and uncertainty

- **Do not weaken expression or fake billing parity.** Both `active_concept_limit` and `active_gap_limit` are acting honestly through `CognitiveWorkReceipt` -> `debit_energy_pro_rata`; zero other changes in `2afb0a7e` altered a single bit of R83's room or chemistry trajectories.
- **General options (no checkpoint/maze special-casing):**
  1. **Accept the expressed `(16, 4)` baseline on `2afb0a7e` (recommended for clean gene expression):** document that R83's stored `CognitiveArchitectureParameters::default()` alleles (`active_concept_limit = 16`, `active_gap_limit = 4`) now take effect and that the single `-0.25` detour miss comes from 1-ULP metabolic drift flipping a close step-118 logit contest.
  2. **If strict legacy-checkpoint parity is required:** introduce an explicit versioned schema opt-in on `CognitiveArchitectureParameters` (defaulting legacy `schema_version = 1` records to `32/32` while expressing `active_concept_limit`/`active_gap_limit` for new schema versions), or update `CognitiveArchitectureParameters::default()` (`crates/alife_core/src/genome.rs`) from `(16, 4)` to `(32, 32)` for newly created founders.
- **Open scope / uncertainty:** Only `hot_weight_workbench` rooms and six-step chemistry trials (`controlled_gpu_time_ns = 0`) were measured here. The 18,000-tick live-GPU-timing Island cohorts (`generational_survivor_eval`) were not re-run under `concept32` or `concept32+gap32`, so Island seed `21419`/`53047` differences remain unattributed between working-set expression and live GPU timing variance.
