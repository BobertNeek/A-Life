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

- **Care dock** includes `E` place/offer food, `C` pet, `J` offer toy / roll ball, `K` praise, `V` scold, `B` slap, `Enter` speech composer, `U` orchard and `X` inventory.
- **Hand** uses right-drag on a creature to lead and Shift + right-click to lift. Hold left on loose items to pick them up. Drop items on the satchel or press `X` to store them.
- **Camera** uses left-drag on ground or middle-drag to pan and right-drag on ground or Alt + middle-drag to orbit and tilt.
- **Navigation & tools:** `Escape` menu, arrows/edge/wheel camera, `Home` snap, `R` reset view, `F` follow, `PageUp`/`PageDown` (`Tab`/`Shift+Tab`) cycle, `N` urgent creature, `F2` name, `F1` help, `F12` screenshot, `Y` family album, `Z` fieldglass, `F5` field camera, `F6` garden survey, `U` confirm orchard sow.
- **Developer mode:** `F3` toggles debug rails and textual inspector **only** when launched with `-DeveloperOverlay` (`--developer-overlay`).
- **Behavior trace:** Set `ALIFE_ACTION_TRACE_PATH` to a non-existent JSONL file in an existing directory (default 10,000 ticks; see [Development](../../docs/DEVELOPMENT.md#headless-production-life-trace-headless-max) for `headless-max`).

See [Lantern Garden](../../docs/LANTERN_GARDEN.md) for UX rules, asset rebuilds, and GPU smoke examples.

## Checking the Shaper and living clay

Press `Ctrl + Shift + H` in game to see the joints that drive the hand.
The [authoring guide](assets/hand/README.md) covers the Blender rig and skin export.
Ferracotta supplies the hand's clay surface and the creature's entire visual family.
Awakening samples the baby's paint, keeps its body solid through the turning clay
and unfolds its parts around their own attachment points.

These GPU tests run in silent hidden windows. Run each in its own process from the repository root.

```powershell
foreach ($case in 'render_hand_rig', 'render_clay_birth', 'render_furnace', 'render_shaper', 'workshop_playthrough') {
    cargo test --locked -p alife_game_app --features production-voxel-frontend --lib $case -- --ignored --test-threads=1
    if ($LASTEXITCODE -ne 0) { throw "$case failed" }
}
```

The hand frames in `target/shaper-hand/live` show the actual joint positions beside the skin.
The two sequences in `target/clay-awakening` show the same infant before and after a Studio edit.
Set `ALIFE_FERRACOTTA_SKIN` to a starter name such as `quadruped` for a different body plan.
Clear it before the island playthrough, which uses a new world in `target/shaper-playthrough`.
Set `QUALIA_WORKSHOP_CARD` to the absolute path of a five-form PNG to drop it into the embedded
Studio during this test. The test compares the draft, the created ball, the awakened family and
the rendered newborn. Leave the variable unset to exercise the default Studio design.
Both paths check the held mesh and its pigment against the saved design. Beside `carry-ball.png`,
`carry-ball.json` records the ball mesh, its world transform and the hand joints in world space.
A packaged test writes to its own `target/shaper-playthrough` beside the executable.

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
