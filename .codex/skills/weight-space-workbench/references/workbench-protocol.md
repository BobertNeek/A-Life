# Hot Weight Workbench Protocol & Schema Reference

Authoritative source: `crates/alife_game_app/src/hot_weight_workbench/` (`protocol.rs`, `mod.rs`, `patch.rs`, `scenario.rs`, `vnext_ppo.rs`), `crates/alife_core/src/phenotype/weight_edits.rs`, `crates/alife_core/src/dendritic.rs`, `crates/alife_gpu_backend/src/closed_loop_runtime/hot_weight_workbench.rs`.

## 1. Build, Pinning & Verification

```powershell
# Canonical release build (Windows uses rust-lld via .cargo/config.toml)
cargo build --locked --release -p alife_game_app --features hot-weight-workbench `
  --bin hot_weight_workbench --bin generational_survivor_eval

# Zero-GPU capabilities probe
target\release\hot_weight_workbench.exe --capabilities

# Offline verification suite
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/check_core_boundaries.ps1
cargo check --locked --workspace
cargo test --locked -p alife_core -- weight_edits
cargo test --locked -p alife_game_app --features hot-weight-workbench,gpu-tests -- hot_weight_workbench

# Physical-GPU full-capacity & cold-reopen qualification
python -B scripts/run_hot_weight_workbench_capacity.py `
  target\release\hot_weight_workbench.exe <checkpoint> <new_out_dir> --adapter "RTX 3050"
```

- Always set `ALIFE_SLM_PRIOR=off`, `ALIFE_SLM_PRIOR_BACKEND=off`, `WGPU_BACKEND=vulkan`, `ALIFE_GPU_BACKEND=vulkan`.
- The binary spawns a dedicated thread with a **32 MiB** stack (`src/bin/hot_weight_workbench.rs`).
- Pin SHA-256 of the source checkpoint and both executables in every experiment manifest; never compare scores across differing binary hashes.

## 2. Transport, Limits & Error Taxonomy

- **NDJSON over stdin/stdout:** one JSON object per line, strictly `#[serde(deny_unknown_fields)]`.
- **Request:** `{"schema":1,"id":"<1..=256 bytes>","op":"<op>","args":{...}}`
- **Success:** `{"schema":1,"id":"<id>","ok":true,"result":{...}}`
- **Error:** `{"schema":1,"id":"<id|null>","ok":false,"error":{"code":"...","message":"...","field":null,"room_id":null,"previous_session_recoverable":false}}`
- **Error codes:** `invalid_request`, `invalid_source`, `revision_conflict`, `unsupported`, `capacity`, `io`, `backend_lost`.
  - `capacity` and `Recoverable` errors never poison the GPU backend.
  - `backend_lost` drops only the GPU backend while preserving CPU state, current policy, and captured cuts; call `recover_backend` to resume on the exact pinned adapter.
- **`DecimalU64` wire rule:** ALL 64-bit unsigned integer fields (`revision`, `expected_revision`, `policy_version`, `controlled_gpu_time_ns`, `max_vram_snapshot_cache_bytes`, ticks, telemetry counters) MUST be canonical decimal **strings** (`"0"`, `"1073741824"`), never JSON numbers.

| Limit | Value | Notes |
|---|---:|---|
| `MAX_LINE_BYTES` | `16 MiB` | Oversized line drains to `\n` and returns `invalid_request` |
| `MAX_RESPONSE_BYTES` | `128 MiB` | Exceeding returns `capacity`; cap eval batch width accordingly |
| `MAX_ROOMS` / `max_parallel_slots` | `64` | Per cut and per daemon |
| `MAX_EDITS` | `32,768` | Total N2048 genetic synapses |
| `MAX_DECISIONS` | `1,024` | Per `evaluate` call |
| `max_world_ticks` | `8,192` | Effective steps = `min(max_decisions, max_world_ticks)` |
| `max_pre_step_ticks` | `256` | Per `capture_cut` |
| `MAX_CUTS` | `128` | Call `clear_cuts` to reset in long-lived daemons |
| `MAX_CACHE_BYTES` | `2 GiB` | VRAM snapshot cache ceiling (auto-falls back to host RAM) |
| `DEFAULT_GPU_TIME_NS` | `"1000000"` | Pass `"0"` for deterministic zero-throttle benchmarks |

## 3. All 17 Supported Operations

| Op | Required / Key Args | Key Result Fields & Behavior |
|---|---|---|
| `capabilities` | `{}` | Returns `supported_ops` (17 ops), `limits`, `brain_class:"n2048"`, `vnext_neural_features:true`. |
| `load_checkpoint` | `checkpoint_path`, `max_parallel_slots?` (`1..=64`, def 32), `max_vram_snapshot_cache_bytes?` (def `"2147483648"`) | Pre-validates before dropping any healthy session. Returns `source_sha256`, `base_phenotype_hash`, `revision:"0"`, `admitted_wave_slots`, `hardware`. |
| `recover_backend` | `{}` | Re-opens exact same pinned GPU adapter after `backend_lost`, preserving `revision` and `cuts`. |
| `list_synapses` | `offset?`, `limit?` (`1..=2048`), `kind?`, `decoder_head?`, `decoder_family?`, `source_lobe?`, `target_lobe?`, `projection_type?`, `sign_policy?`, `modified_only?` | Returns `{total_matching, rows}` with exact `index`, `source`, `target`, `sign_policy`, `genetic_weight_bits` (`u32`). |
| `capture_cut` | `cut_id`, `suite` (`1..=64` rooms), `pre_step_ticks?` (`0..=256`), `pre_step_plasticity?` (`active`\|`frozen`), `controlled_gpu_time_ns?`, `biochemical_atp?` (def `false`) | Zero-GPU fast path when `pre_step_ticks==0 && revision==0`. Returns `room_ticks`, `pin_eligible`, `published_openings`. |
| `clear_cuts` | `{}` | Unpins active GPU slots and clears all cuts (`cut_count:0`). |
| `patch_weights` | `expected_revision`, `scope`, `edits`, `guardrails?`, `v11_dendritic_branches?`, `v11_sparse_edges?`, `vnext_config?` | **Base-relative full replacement** (see §4). Increments `revision`. Rejects no-op patches. |
| `reset_weights` | `expected_revision` | Restores `session.base` completely; increments `revision`. |
| `evaluate` | `cut_id`, `room_ids?`, `plasticity_mode` (`active`\|`frozen`), `max_decisions`, `max_world_ticks`, `controlled_gpu_time_ns?`, `capture_activations?`, `include_decision_traces?` | Runs `1` decision/tick. Returns `rooms`, `all_passed`, `pinned_same_slot`, `reused_source_slots_across_cuts`, `memory_accounting`, `submission_telemetry`. |
| `evaluate_population` | Same as `evaluate` + `candidates` (`1..=256` of `{v11_dendritic_branches?, vnext_config?, v11_sparse_edges?}`) | Packs `K = floor(admitted_slots / R)` dendritic/vNext candidates into one GPU wave on zero-step cuts. Omitted fields inherit `session.current.*` (not `base`). Cannot alter genetic weights or toggle `kv_scratchpad_enabled`. |
| `export_recipe` | `output_path?` | Returns `HotWeightRecipeV1`. Writes with `create_new(true)` (fails if file exists). |
| `export_checkpoint` | `output_dir` (must not exist), `controlled_gpu_time_ns?` | Drops workbench (zero VRAM overlap), writes `CALIBRATED-PARENT.alife-checkpoint`, cold-verifies 1 tick parity on pinned adapter, reopens workbench, publishes atomically. |
| `ppo_init` | `expected_revision`, `framework_mask_path?`, `learning_rate?`, `weight_decay?`, `gradient_clip?`, `unlock_approach_steer?` (def `true`), `reset_if_initialized?` | Opens a second training backend. **Missing or null mask on initialization makes every synapse trainable.** |
| `ppo_collect` | `cut_id`, `rollout_id`, `room_ids?`, `max_decisions`, `max_world_ticks`, `temperature?` (`0.01..=16.0`), `sample_seed?`, `controlled_gpu_time_ns?`, `include_decision_traces?` | Runs cut in `frozen` mode with stochastic seeds and replay capture. Caches up to `8` rollouts in RAM. |
| `ppo_update` | `rollout_id`, `rewards_by_room`, `epochs?` (def 2), `clip_ratio?` (0.2), `target_kl?` (0.025), `entropy_coefficient?` (0.005), `value_coefficient?` (0.5), `discount_half_life_seconds?` (12), `gae_half_life_seconds?` (6), `center_advantages?` (true), `effective_batch_size?` (4), `learning_rate?`, `weight_decay?`, `value_learning_rate?`, `discard_rollout?` (true) | Runs WGSL vNext BPTT PPO, snapshots pre-update state for rollback, commits updated weights to `session.current`, increments `revision` & `policy_version`. |
| `ppo_rollback` | `{}` | Restores 1-step pre-update actor, value head, and `session.current`; increments `revision`. |
| `shutdown` | `{}` | Dumps `ALIFE_PROFILE=1` breakdown to stderr if enabled and exits `0`. |

**Before protected PPO runs**, pass an audited `framework_mask_path` and set `unlock_approach_steer=false` unless the steering exception is intentional. Verify `trainable_synapses` and `locked_synapses` against the audited counts before collecting or updating. Stop on mismatch. Counts alone cannot identify which weights are protected. A repeat `ppo_init` returns the existing trainer and ignores a new mask unless `reset_if_initialized=true`. Use a fresh session or explicitly reinitialize only when the old trainer state can be discarded.

## 4. `patch_weights` Exact Rules & Gotchas

**Offline preflight** accepts the raw `args` object (including `expected_revision` as a decimal string and `edits` as an array), a `HotWeightRecipeV1` export, or their `patch` / `recipe` wrappers. Pass `--template` for saved lab recipe templates that omit `expected_revision` (injected at runtime from the live session) or keep audit metadata keys beside `"patch"`; inner payload checks remain strict. For an NDJSON request, extract `args` first. Export metadata is never valid in `patch_weights` arguments. The validator flags unknown configuration and edge keys even where Serde would silently ignore them.

Use `--base` to check old bits, scope, sign policy, scoped fraction and relative L2 limits, and export source identity. Offline checks cannot verify the live session revision, current policy, recompilation, or the target phenotype hash. Check the daemon response before evaluating.

- **Strictly base-relative:**
  - `edits`: `old_bits` must match `session.base` (`revision 0`) bit-for-bit (distinguishes `-0.0` vs `+0.0`). Indices must be **strictly ascending**, `new_bits != old_bits`, finite, within `scope` (`"action_candidate_only"`, `"decoder_all"`, `"recurrent_only"`, `"recurrent_and_decoder"`), and pass each synapse's `sign_policy` (`signed`, `strict_negative`, `nonnegative`).
  - `v11_dendritic_branches`: `null`/omitted resets to base. When provided, `branches` MUST already be **sorted non-decreasing by `target`** (else rejected as non-canonical), `len <= 512` (N2048 cap), `<= 16` per target, `1..=32` inputs per branch, all indices `< 2048`, all floats finite.
  - `v11_sparse_edges`: `null`/omitted resets to base; `Some(vec)` does **full replacement** (`len <= 1024`, `source/target < 2048`, `route <= 65535` default `0`, finite `weight`). Daemon sorts by `(target, source, route)` and accumulates duplicates.
  - `vnext_config`: `null`/omitted resets to base. Because `VNextNeuralConfig` uses `#[serde(default)]`, **any omitted field inside a `vnext_config` object falls back to `VNextNeuralConfig::default()`, NOT `session.base.vnext_config`** — always pass the complete object! Bounds: `max_ponder_microsteps in 4..=8`, `kv_decay in 0.0..=1.0`, `ponder_conflict_margin >= 0.0`.
- **Unsupported keys:** `v11_membrane_biases` and `v11_receptor_scales` do **not** exist and fail deserialization immediately.
- **Phenotype hash & zero-recapture fast path:** If `edits` leave genetic weights bit-equal to base and `kv_scratchpad_enabled` does not toggle, `phenotype_hash` stays unchanged and the daemon broadcasts dendritic/vNext words in **1 GPU submit** without recompiling the brain or recapturing VRAM snapshots.
- **`export_checkpoint` vNext-only caveat:** `same_individual_workbench_calibration_successor` (`crates/alife_training/src/current_checkpoint/same_individual.rs:474-483`) checks only genetic `edits` and `dendritic_branches`. An export with `edits: []` and unchanged `v11_dendritic_branches` (changing *only* `v11_sparse_edges` or `vnext_config`) fails at export validation — include a valid branch or genetic edit if exporting a cold checkpoint.

## 5. `ScenarioSetup`, `ChemicalOverrides` & Assertions

### 5.1 Six `ScenarioSetup` Variants (`room_id`: 1..=128 unique bytes)
1. `{"kind":"saved_life_baseline"}`
2. `{"kind":"cue_free_food"}`
3. `{"kind":"navigation_task","task":{"kind":"l_corner"|"two_turn_maze"|"two_turn_visible_maze"|"moving_prey"|"autonomous_prey"|"dogleg_corridor"|"u_detour"|"doorway_chambers","rotation_radians":0.0,"mirror":false,"prey_speed_per_tick":0.0},"initial_chemicals":{...}?}`
4. `{"kind":"flat_physical","fixture":{"objects":[...],"opening_contacts":[...],"last_placement_from_mm":[x,y]?}}` (teacher-free, silent, mm coordinates).
5. `{"kind":"published_opening","case":"<registered_id>","initial_chemicals":{...}?}`
6. `{"kind":"custom_world", ...}` — all fields optional:
   - `terrain`: `{surface:{width,depth,origin_x,origin_z,spacing,heights,obstacles,water_level?}, route_witness, carry_prop?, after_move_route?}`
   - `remove_labels`, `move_props` (`[{label,position:{x,y,z}}]`), `spawn_props` (`kind`: `"food"|"hazard"|"obstacle"|"token"|"ball"|"activity_toy"|"pressure_plate"`, `nutrition`, `hazard_pain`, `radius`, `token_id?`, `surface_temperature?` `[-0.9,0.9]`, `surface_material?`, `surface_color?`, `surface_chemical?` `[-1,1]`)
   - `observe_labels` (up to `4`, or `6` with `pressure_gate`), `record_visibility`, `social_peer_position`, `pressure_gate`
   - `events` (max `16`: `{when:{kind:"at_tick",offset}|{kind:"near_waypoint",position,radius}, move_prop}`)
   - `utterances` (`[{offset_ticks,source_position,addressee_organism,address_peer?,words}]`, 1..=6 words)
   - `require_teacher_free`, `require_true_silence`
   - `initial_chemicals`, `chemical_clamp` (re-applied every tick), `chemical_events` (max `16`: `{offset_ticks, set_chemicals, update_clamp?}`)
   - `teaching_feedback`: `{"kind":"food_progress","target"}` or `{"kind":"movement_command","target","cue_offset_ticks","intent":"approach"|"retreat"}` (requires unclamped `pain`)
   - `thermal_shelter`: `{"source","shelter"}` (contacting `shelter` relieves `temperature_stress`)

### 5.2 `ChemicalOverrides` Allowed Keys (each `0.0..=1.0`, finite, `deny_unknown_fields`)
`hunger`, `fatigue`, `fear`, `pain`, `loneliness`, `curiosity`, `brain_atp`, `temperature_stress`, `reproductive_drive`, `boredom`, `drive_ext1` (reserved/retired), `adrenaline`, `cortisol`, `dopamine`, `oxytocin`, `serotonin`, `acetylcholine`, `learning_modulator`, `developmental_hormone`, `sleep_pressure`, `praise`, `endo_ext1`, `energy`.

### 5.3 All 12 `ScenarioAssertion` Kinds
`require_representative_action`, `forbid_representative_action`, `require_motor_channel_action`, `forbid_motor_channel_action`, `require_min_logit_margin`, `require_approach_target`, `require_food_consumed`, `require_spoken_word`, `forbid_creature_speech`, `require_navigation_captured`, `require_navigation_traversed`, `require_alive_at_end`.

### 5.4 Decision Trace & Activation Output Notes
- `decision_traces` (`include_decision_traces: true`): `logits` is strictly masked by `representative_mask`; `candidate_inputs` is populated **only** when `capture_activations: true` as well.
- `activations` (`capture_activations: true`): triggers an extra GPU readback submit per tick; keep `false` during large sweeps and turn `true` only for targeted diagnostic rooms.

## 6. Minimal Python Daemon Client & Read-Only Checkpoint Decode

Reuse `scripts/run_hot_weight_workbench_capacity.py` (`daemon`, `Client`, `sha256`) or keep a tight context manager:

```python
import base64, json, os, subprocess
from pathlib import Path

def read_checkpoint_assets(ck_path: Path):
    """Read-only decode of phenotype, live-structural-topology, and v11-exact-cognitive."""
    doc = json.loads(ck_path.read_bytes()[56:])  # 56-byte framed header
    assets = doc["life"]["assets_base64"]
    pick = lambda tag: json.loads(base64.b64decode(
        next(v for k, v in assets.items() if k.startswith(f"gpu-brain/{tag}-"))
    ))
    return pick("phenotype"), pick("live-structural-topology"), pick("v11-exact-cognitive")
```

For multi-candidate sweeps in one daemon:
1. `load_checkpoint(..., max_parallel_slots=48, max_vram_snapshot_cache_bytes="1073741824")`
2. `capture_cut(cut_id="probe", suite=rooms, biochemical_atp=True, controlled_gpu_time_ns="0")`
3. Loop candidates: `u = patch_weights(expected_revision=rev, **recipe)` -> `evaluate(...)` -> `rev = reset_weights(expected_revision=u["revision"])["revision"]`
4. `shutdown()`.
