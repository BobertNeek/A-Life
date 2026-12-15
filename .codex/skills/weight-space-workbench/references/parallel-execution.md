# Parallelizing Training & Experiments with the Hot Workbench

Proven patterns from `R44 -> R82+`, `scripts/run_hot_weight_workbench_capacity.py`, `scripts/n2048_rooms.py`, `lab_gpu_access.py`, `pinned_evaluation_waves.py`, `cloud79.py`, and `t4_pairs.py`.

## 1. Tier 1 — Maximize Throughput Inside One Resident Daemon

Cold `load_checkpoint` takes **~18 seconds** on an RTX 3050, whereas a pinned VRAM rewind takes **<1 ms** and dendritic/vNext policy broadcasts take **1 GPU submit**. Never restart `hot_weight_workbench` per candidate or per suite!

### 1.1 Reuse One Daemon & Hit All Three Fast Paths
1. **Zero-GPU `capture_cut`:** Capture cuts at `revision="0"` with `pre_step_ticks=0` — runs 0 GPU ops and shares `Arc::clone(&base_cut)`.
2. **Cross-cut source-slot reuse:** Multiple zero-step cuts at `revision="0"` reuse the same pinned GPU slots and VRAM snapshots (`reused_source_slots_across_cuts: true`).
3. **Zero-recapture policy broadcast:** Keep genetic weights constant (`edits: []` or unchanged) and keep `kv_scratchpad_enabled` constant when sweeping dendritic branches, `v11_sparse_edges`, or `vnext_config`. Loop:
   `patch_weights(expected_revision=rev)` → `evaluate(...)` → `reset_weights(...)`.
   - Call `clear_cuts()` between distinct room families or every `25–50` PPO/ES generations so you never hit `MAX_CUTS = 128`.
   - Restart a **brand-new daemon** ONLY for independent cold-reopen certification after `export_checkpoint`.

### 1.2 Horizon Grouping & Zero-Idle-Slot Batching
Never mix 96-step probes and 1024-step mazes in one `evaluate` call — short rooms sit idle while waiting for the longest room in the wave.
- Group rooms by exact `(max_decisions, max_world_ticks)` (as in `scripts/n2048_rooms.py:124-137`: `96` for reflexes, `256` for `search`/`patches`/`switch`/`ridge`, `1024` for mazes).
- For PPO (`crucible_scheduler.py`), pack `48–64` rooms from complementary families sharing the same horizon bucket into a single `capture_cut` + `ppo_collect` + `ppo_update`.
- Run tiered fast-fail gating: run a fast 16–20 room micro-canary every iteration (`~3–6 s`) and fail-first on previously failed rooms before paying for full 1024-step maze waves.

### 1.3 Mega-Batched Population Sweeps (`evaluate_population`)
For dendritic / `v11_sparse_edges` / `vnext_config` sweeps on zero-step cuts where `R <= admitted_slots`:
- Pack `K = floor(admitted_slots / R)` distinct candidates (up to `256` candidates total across waves) into ONE `evaluate_population` call. Example: `6` rooms × `10` candidates = `60` slots in a single GPU wave!
- **Important caveats:**
  - `evaluate_population` cannot change genetic synapse weights or toggle `kv_scratchpad_enabled`.
  - Omitted candidate fields inherit `session.current.*` (not `session.base.*`).
  - For sweeps varying genetic synapse weights, either loop `patch_weights` → `evaluate` → `reset_weights` in one daemon OR run multiple independent daemons on high-VRAM cloud GPUs.

### 1.4 Slot Sizing, VRAM Budgeting & Response Caps
- **Actual N2048 footprint:** `~5.02 MiB/slot` logical heap, `~0.85 MiB/slot` mutable snapshot (`887 KB`), hardcoded `2 GiB` ceiling per daemon -> **up to `64` parallel slots** fit even on an RTX 3050 8 GB (~734 MiB total).
- **Multi-worker VRAM formula (when running `total_wb` concurrent daemons on one GPU):**
  ```python
  vram_safe_slots = int(((vram_mb * 0.78) / total_wb - 250.0) / 65.0)
  vram_safe_slots = max(16, min(64, (vram_safe_slots // 8) * 8))
  wb_threads = max(1, min(6, ncpu // total_wb))  # ALIFE_WORKBENCH_THREADS
  ```
- **Hardware sweet spots:**
  - **Local RTX 3050 (8 GB):** `1` daemon with `16–48` slots (`1 GiB` snapshot cache) for fast sweeps; drop to `4–16` slots (`512 MiB` cache) if running simultaneously with `ppo_init` (which opens a second `Training` GPU backend on the same adapter!).
  - **Colab T4 (16 GB, 2 vCPU):** `1` wide `32–48`-slot daemon (`ALIFE_WORKBENCH_THREADS=2`, `OMP_NUM_THREADS=1`, `2 GiB` cache) — extra daemons oversubscribe 2 vCPUs.
  - **Colab L4 (24 GB, 12 vCPU) / A100 (40–80 GB, 12 vCPU):** `1` wide `64`-slot `evaluate_population` daemon (`ALIFE_WORKBENCH_THREADS=6`) per shard, or `2–4` independent daemons when sweeping distinct genetic-weight patches.
- **Budget the entire serialized response.** The daemon limits each JSON response to 128 MiB across all waves. Each captured decision includes 2,048 floating-point activations, plus metadata and any decision traces. Binary float size understates the JSON cost.
  1. Probe one room and one candidate at the intended horizon and trace settings. Measure the UTF-8 byte length of the complete response line before parsing. Use the largest representative full-length sample for that workload. Re-measure after changing flags, room complexity or horizon.
  2. Start with `pairs = (96 * 1024**2) // largest_sample_bytes` to leave headroom for variation. Keep `len(room_ids) * candidate_count <= pairs` for each call (`candidate_count = 1` for `evaluate`). Apply slot limits separately. This estimate cannot guarantee a fit.
  3. On a response-size `capacity` error from `evaluate` or `evaluate_population`, halve the candidate or room batch and retry each half from the same cut, preserving candidate IDs. If one pair exceeds the budget, reduce optional traces or stop and report the limit. Shorter diagnostic runs cannot certify the original horizon. Never blindly retry state-changing operations.
- **Profiling & live PPO tuning:** Set `ALIFE_PROFILE=1` to dump per-stage wall timings on `shutdown`. For long PPO runs, poll `mtime` of a small `live_env_config.json` file each iteration to hot-tune LR, family mix, or gate mode without restarting the warm daemon.

## 2. Tier 2 — Parallel Read-Only CPU-Replay Subagents

When the GPU is busy running 18,000-tick Island trials or long benchmarks, parallelize **zero-GPU-contention** analysis and circuit synthesis across read-only CPU subagents (pattern proven by `/root/route` and `/root/social` in `R79–R82`):

1. **Capture once on GPU:** Record compact gzipped activation + decision traces (`capture_activations=true` on targeted rooms, plus Island vitals/position traces).
2. **Fan out independent CPU subagents** (each pinned to `1–2` threads, `torch.set_num_threads(2)`, strictly read-only on `D:\A life` and source checkpoints, writing outputs to isolated subdirectories like `route/` and `social/`):
   - Subagent A: fit optical/steering reflexes or audit early-copy receptor aliasing across 25,000+ recorded samples.
   - Subagent B: diagnose grip/boulder geometry or fit social-cohesion `atanh` odor demixing on recorded encounters.
   - Subagent C: run vectorized synthetic physics rollouts (`cast_rl.py`) or PyTorch surrogate fits across randomized food patches.
3. **Merge & verify on GPU:** Each subagent returns a pure recipe-transform function (`def patch(tree) -> tree` with strict occupancy/cap assertions) plus CPU evidence. The coordinator composes transforms, validates via `inspect_recipe.py`, and verifies live on GPU. **Always label CPU results as CPU results until verified live.**

## 3. Tier 3 — Local Multi-Agent & Player-Safe GPU Coordination (RTX 3050)

Never launch uncoordinated local GPU jobs when multiple threads or the user may share the RTX 3050:

- **Acquire the lab FIFO GPU lock (`D:\Qualia-Local-Lab-20261128\lab_gpu_access.py`):**
  - Uses Windows boot FILETIME (`BOOT_NS`) to ignore stale `.wait` tickets from prior boots.
  - Creates an auto-deleting `NamedTemporaryFile` in `runs\local-gpu-waiters\*.wait`, waits until lexically minimal, then acquires `msvcrt.locking(..., LK_NBLCK, 1)` on `runs\local-gpu.lock`.
  - Anti-starvation: `resume_started_case=True` prioritizes quick replays during short bursts, then yields behind ordinary tickets waiting `> 90 s`.
  - Enforces `STOP-LAB` sentinel and `> 10 GiB` free disk space on both `D:` and `C:`.
- **Foreground player yield (`busy()` guard):**
  - Spawn a 1-second daemon thread watching `tasklist.exe` for `robloxplayer`, `windows10universal.exe`, `alife_game_app.exe`, or `STOP` sentinel files.
  - If detected, terminate child workbench processes immediately, exit with status `75`, and leave completed cohort JSONs on disk so the script resumes seamlessly later.
- **Crash-safe atomic persistence & non-ECC integrity:**
  - Write receipts, JSON results, and `working-base.json` updates to a sibling `.tmp`/`.pending` file and atomically `.replace()` into place (never overwrite directly).
  - Verify SHA-256 of source checkpoints, exported checkpoints, and binaries before and after runs (catches intermittent single-bit host RAM flips on non-ECC systems).

## 4. Tier 4 — Multi-VM Colab Sharding & Paired A/B Comparisons

- **Mandatory Colab Vulkan environment (prevents silent `llvmpipe` fallback!):**
  ```python
  os.environ.update(
      ALIFE_GPU_BACKEND="vulkan", WGPU_BACKEND="vulkan",
      VK_DRIVER_FILES="/tmp/nvidia_real_icd.json",
      VK_ICD_FILENAMES="/tmp/nvidia_real_icd.json",
      ALIFE_SLM_PRIOR="off", ALIFE_SLM_PRIOR_BACKEND="off",
      ALIFE_WORKBENCH_THREADS="2", OMP_NUM_THREADS="1",
  )
  ```
  Hard-assert `"T4"` / `"L4"` / `"A100"` in `hardware["adapter_name"]` on every run; fail immediately if software Vulkan (`llvmpipe`) appears.
- **Horizontal sharding across 2–5 VMs:**
  - Build stock Linux binaries once from a SHA-256-verified source tarball (`cargo +1.96.0 build --locked --release -p alife_game_app --features hot-weight-workbench --bin hot_weight_workbench --bin generational_survivor_eval`) and log their hashes in `build.json`.
  - Pull jobs heaviest-first (`18k` Island seeds first, then shorter room suites) from a shared queue, serialize `colab new`/`stop` calls, and wrap every VM lifecycle in `try/finally` teardown so zero orphan VMs remain.
- **Order-alternating matched paired comparisons (required for promotion):**
  - Never compare a candidate's new run against an old cached score from a different build or hardware.
  - Run `3` matched rounds × `DEV_SEEDS` (`21419`, `53047`), alternating execution order (`['cand', 'base']` on even `(round + seed_idx)`, `['base', 'cand']` on odd) on identical frozen binary hashes, reusing each candidate's verified cold room receipt across its 3 Island restarts.
  - Assert zero `premature_reproductive_drive`, unchanged checkpoint/binary SHA-256s, and matching `room_revision` + `island_revision` before registering a new `working-base.json` (backing up the prior base to `working-base.<prev>.bak.json`).
