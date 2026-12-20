# alife_game_app

Application shell, launch policy, runtime scheduling, controls, foundation training runners, diagnostics, and Bevy voxel presentation for A-Life.

## Launch & package

The launcher defaults to an optimized release build (pass `-BuildProfile dev` for unoptimized iteration):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -NewGame -Population 1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package_windows_production_voxel.ps1
```

Use `-NewGame -Seed 2345 -Population 1 -DryRun` with the source launcher to check a founder without opening a window. It admits the requested brain on the GPU and validates a temporary world. The reported save path is the intended destination. No player save, lineage, or founder catalog is written.

Production requires GPU-authoritative neural execution (`Unavailable` on missing/failed GPU; never CPU fallback). The shell restores and ticks a live `GpuLiveBrainRuntime`, projects authoritative positions/births/retirements into Bevy read-only, and completes death archives before GPU/visual retirement.

With `foundation-training`, mutable GPU state before and after each tick is captured across active creatures in two batched submissions (`capture_training_state_batch`).

## Player controls & tracing

- **Care dock (7 controls):** `E` place/offer food, `C` pet, `J` offer toy / roll ball, `K` praise, `V` scold, `B` slap, `Enter` speech composer.
- **Navigation & tools:** `Escape` menu, arrows/edge/wheel camera, `Home` snap, `R` reset view, `F` follow, `PageUp`/`PageDown` (`Tab`/`Shift+Tab`) cycle, `N` urgent creature, `F2` name, `F1` help, `F12` screenshot, `Y` family album, `Z` fieldglass, `F5` field camera, `F6` garden survey, `U` confirm orchard sow.
- **Developer mode:** `F3` toggles debug rails and textual inspector **only** when launched with `-DeveloperOverlay` (`--developer-overlay`).
- **Behavior trace:** Set `ALIFE_ACTION_TRACE_PATH` to a non-existent JSONL file in an existing directory (default 10,000 ticks; see [Development](../../docs/DEVELOPMENT.md#headless-production-life-trace-headless-max) for `headless-max`).

See [Lantern Garden](../../docs/LANTERN_GARDEN.md) for UX rules, asset rebuilds, and GPU smoke examples.

## Validation & training tools

```powershell
cargo run -p alife_game_app --bin alife_game_app -- validate-production-assets
cargo run -p alife_game_app --features gpu-runtime --bin alife_game_app -- gpu-closed-loop-acceptance --help
cargo run -p alife_game_app --features gpu-tests --bin alife_game_app -- gpu-closed-loop-soak --help
```

The Slice A acceptance test compares two continuous-wake GPU runs. Fixture v2 registers a founder, restores its starting body energy between ticks and supplies baseline drives. Each tick still incurs the usual neural work cost. This measures replay consistency.

The Slice D soak exercises sleep with real checkpoint journals. It rotates hazards in visual range beyond the distance the creature can walk between refreshes. Both this soak and the timestamp benchmark replenish body energy to 0.75 when it falls below 0.25 because the synthetic worlds have no sustained food supply. Use normal gameplay to assess survival.

The Slice D memory check samples the process working set every 64 ticks after warmup. Version 2 counts the largest increase above an earlier low, including rebounds after memory is released. It keeps the original growth limit of 16 MiB or 5% of the warmup sample, whichever is larger, and the separate 512 MiB headroom limit. Version 1 receipts retain the original peak-to-low range check.

Offline training runners (`train_cpu_care`, `train_cpu_care_round`, `train_n2048_care`, `rehearse_n2048_care`, `inspect_archived_success`) and diagnostic receipt schemas are documented in [docs/training/](../../docs/training/README.md) (especially [cpu-care-rounds.md](../../docs/training/cpu-care-rounds.md)).

## Ownership

- `alife_world` owns perception, unscored candidates, legality, targets, execution, outcomes, and world identity.
- `alife_runtime` and `alife_gpu_backend` own production neural state and GPU execution.
- `alife_game_app` schedules those systems and projects read-only state for Bevy; UI and render code never own simulation truth.
