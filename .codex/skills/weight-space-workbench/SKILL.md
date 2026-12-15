---
name: weight-space-workbench
description: >-
  Weight-space neural programming, surgical circuit editing, and parallelized GPU/CPU
  training on A-Life N2048 brains using hot_weight_workbench. Use when tracing neuron
  activations or decision logits, crafting or auditing patch_weights recipes (genetic
  synapses, dendritic branches, v11_sparse_edges, vNext config), building PPO/ES masks,
  or parallelizing sweeps across the local RTX 3050, read-only CPU replay subagents, and
  Colab GPUs. Skip for unrelated frontend rendering, art/Blender assets, or UI work.
---

# Weight-Space Programming & Hot Workbench Operations

Edit, train, and certify A-Life N2048 brains with deterministic weight-space recipes and high-throughput `hot_weight_workbench` workflows. Keep changes causally grounded in live activations, logits, and physical outcomes — never hill-climb blind proxies or mutate source checkpoints in place.

## Core Loop: Trace → Design → Preflight → Hot Screen → Cold Certify

1. **Pin inputs and inspect read-only first.**
   - Hash the source `.alife-checkpoint`, `hot_weight_workbench` binary, and `generational_survivor_eval` binary before starting. Never overwrite source checkpoints; always compare candidates against identical pinned binary SHA-256s.
   - Use [`scripts/inspect_recipe.py`](./scripts/inspect_recipe.py) (or read-only checkpoint decoding) to inspect existing branches, sparse edges, `vnext_config`, and per-target branch occupancy before writing edits.
2. **Trace the real failure before touching weights.**
   - Run matched counterfactual rooms (`capture_activations=true`, `include_decision_traces=true`) and reconstruct exact candidate logits from activations + inherited decoder weights.
   - Check **all 6 motor channels** (e.g., head-look `602` can outscore body-turn `605` and freeze locomotion without showing up in a single-channel summary).
   - Separate world, physics, chemistry, and scorer bugs from brain bugs before editing weights (e.g., grip collision inside boulders, fleeing prey counted as nearby food, stale wall/teacher odors, saved-adult vs. fresh-juvenile baseline sign flips).
3. **Choose the right edit mechanism and keep dormant behavior invariant.**
   - **`v11_sparse_edges`** (max `1024`): linear cross-lobe relays (`n256..n271 -> n288..n303 -> motor TP/Rest`). Zero extra dendritic ATP cost and full WGSL BPTT gradient flow (fixed during AdamW). Never wire positive-resting neurons linearly to motors.
   - **`v11_dendritic_branches`** (max `512` total, `<= 16/target`, `1..=32` inputs, sorted by `target`) implement nonlinear gates, vetoes and latches. Dormant branches avoid dendritic ATP charges only when `gated_only_dendritic_atp=true` **and** excess stays zero. Changing this flag affects all branches. Preserve the base config and measure ATP on matched controls.
   - **Genetic `edits`** (`scope`, strictly ascending `index`, bit-exact `old_bits` vs. **base** checkpoint): continuous readout tuning via empirical null-space projection onto evacuated neurons (`n1784`, `n1819`, `n1820`, `n1872..n1876`) or paired neutral-reference cancellation (`1782/1790`, `1792/1796`, `1838/1829`, `1776/1788`).
   - **Zero-reference sensory & chemical inputs (`k < 272`)** by subtracting resting baseline neuron `0` (`a[k] - a[0]`), and offset thresholds by `w * base_src` whenever adding a veto to an existing branch.
   - **Hybridize with gradient/RL when continuous geometry matters:** fit compact policies (2–24 params) offline in PyTorch on recorded GPU traces or synthetic physics (`cast_rl.py` / `crest.py`), compile into sparse dendritic circuits, OR use a zero-drift weight-space bridge as a warm-start for bounded WGSL `ppo_init`/`ppo_collect`/`ppo_update` under a cone-audited `qualia.framework_mask.v1`.
4. **Preflight offline, then hot-screen in one resident daemon.**
   - Run `python -B .codex/skills/weight-space-workbench/scripts/inspect_recipe.py validate <recipe.json> --base <checkpoint>` for raw `patch_weights` arguments or a V1 export (add `--template` for saved lab recipes that omit `expected_revision` or include audit metadata beside `"patch"`). Without `--base`, the validator skips checkpoint-dependent checks. See [protocol §4](./references/workbench-protocol.md) for the limits of preflight.
   - Keep **one** `hot_weight_workbench` daemon alive, `capture_cut` once at `revision="0"` (`pre_step_ticks=0`, zero GPU work), then sweep candidates via `patch_weights` → `evaluate` (or `evaluate_population` for dendritic/vNext sweeps) → `reset_weights`.
   - Always test with `biochemical_atp=true`, `controlled_gpu_time_ns="0"`, `plasticity_mode="active"`, exact L/R mirror pairs, and counterfactual controls (silence, decoy, harmless contact, shifted hormones, unfamiliar recolored surfaces).
5. **Cold-export and certify on full horizons before promoting.**
   - Export via `export_checkpoint` (assert `cold_verified=true`, `source_unchanged=true`, and verified `HOT-WEIGHT-EXPORT-RECEIPT.json`), then verify cold reopen in a fresh daemon.
   - Note: `export_checkpoint` rejects vNext-only patches that change neither genetic `edits` nor `v11_dendritic_branches` (see [`references/workbench-protocol.md`](./references/workbench-protocol.md)).
   - Never promote on a single noisy live Island run or a short 32-tick prefix. Run **3 matched alternating-order live Island rounds** (`['cand','base']` vs. `['base','cand']`) on identical frozen binary hashes, keep mutation-free training strictly labeled apart from normal-mutation qualification, and atomically update `working-base.json` with a `.bak.json` backup.

## Hard Invariants & Never-Do Rules

- **Base-relative `patch_weights`:** Every call replaces against revision `0` (`session.base`), never incrementally. Omitted fields reset to base; omitted subfields inside `vnext_config` revert to `VNextNeuralConfig::default()`. `v11_membrane_biases` and `v11_receptor_scales` do not exist (`deny_unknown_fields`).
- **No TIES/DARE or global recurrence scaling:** Both destroy low-magnitude calibrated weights and collapse multi-step backtracking. Merge wins via disjoint parameter support, null-space/orthogonal projection, or clean recipe replay on the current anchor.
- **No Dev-only LP overfitting:** Fit rotation-invariant, L/R mirror-symmetric geometric detectors; verify on unfamiliar recolored surfaces and held-out seeds.
- **No raw high-gain hormone subtraction:** Resting offsets (`~0.014` on hatchlings) freeze offspring under naive `a[269] - a[270]`; use lagged-follower transitions and verify across shifted baselines (`±0.03`).
- **Protect weights before PPO.** On a fresh `ppo_init`, omitting `framework_mask_path` or passing `null` trains every synapse, including speech. Supply an audited mask for protected runs and verify the reported counts before collection. See the [mask audit](./references/n2048-atlas.md#3-structural-traps-dead-ends--leak-cones) and [trainer initialization](./references/workbench-protocol.md#3-all-17-supported-operations).
- **Report CPU results as CPU results:** Offline replay and surrogate fits generate hypotheses only; live GPU closed-loop rooms + Island survival are required to claim gains.

## Parallelization Strategy (4 Tiers)

1. **Inside one GPU daemon:** Group rooms by horizon and pack up to `floor(admitted_slots / rooms)` candidates per wave. For traces, [size batches by serialized response bytes](./references/parallel-execution.md#14-slot-sizing-vram-budgeting--response-caps) across all rooms, candidates and waves. Clear unused cuts before the 128-cut limit.
2. **Parallel read-only CPU-replay subagents:** Capture GPU activations/vitals traces once, then fan out 1–2 thread read-only CPU subagents to fit/audit separate subsystems (route steering, social cohesion, receptor aliasing, grip geometry) against 25k+ recorded frames while GPUs run live trials.
3. **Polite local RTX 3050 sharing:** Serialize local GPU work through `lab_gpu_access.lab_gpu()` (boot-safe FIFO ticket queue + `local-gpu.lock` + `>10 GiB` disk reserve), poll every `~1s` for foreground player apps (`RobloxPlayerBeta`, `alife_game_app.exe`, `STOP`) to yield cleanly with exit code `75`, and keep per-cohort JSONs resumable.
4. **Horizontal Colab multi-VM sharding:** Shard independent benchmarks/cohorts heaviest-first across 2–5 T4/L4 VMs with real NVIDIA Vulkan ICD (`/tmp/nvidia_real_icd.json`, hard-reject `llvmpipe`), `ALIFE_SLM_PRIOR=off`, alternating A/B order, and `try/finally` VM teardown.

## References (Load Only What the Task Needs)

- **Building, launching, or scripting `hot_weight_workbench` (all 17 NDJSON ops, exact schemas, `ChemicalOverrides`, assertions, cold export):** read [`references/workbench-protocol.md`](./references/workbench-protocol.md).
- **Neuron indices, sensory/chemical/motor/KV/speech banks, dead ends, birth-dendrite polarity, WGSL/ATP math, PPO freeze masks:** read [`references/n2048-atlas.md`](./references/n2048-atlas.md).
- **Circuit design idioms (`referenced()`, null-space projection, paired cancellation, `atanh` inversion, early-copy receptor aliasing, hybrid RL→circuit compilation, debugging traps):** read [`references/weight-space-patterns.md`](./references/weight-space-patterns.md).
- **Throughput tuning, VRAM formulas, `evaluate_population`, CPU-replay subagents, local GPU locks/yield, Colab Vulkan & multi-VM sharding:** read [`references/parallel-execution.md`](./references/parallel-execution.md).
- **Offline preflight validation & read-only checkpoint inspection:** run [`scripts/inspect_recipe.py`](./scripts/inspect_recipe.py).
