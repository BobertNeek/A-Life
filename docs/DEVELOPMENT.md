# Development

## Environment

Targets Windows with Rust, Bevy `0.18.0` (`bevy_anti_alias 0.18.1`), wgpu `29.0.3` (`alife_game_app` pins `27.0.1` for Bevy), Vulkan, and WGSL. Install a current Rust toolchain and Git for Windows. Always use the PowerShell wrappers in `scripts/`—they invoke Git Bash and avoid accidental WSL calls.

Check prerequisites:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run-git-bash.ps1 scripts/setup.sh
```

Read root [AGENTS.md](../AGENTS.md) and the nearest crate `AGENTS.md` before making changes.

## Launch & package

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -NewGame -Population 1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -DryRun
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -PreviewCommand
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package_windows_production_voxel.ps1
```

- `-NewGame`: starts a fresh creature with newborn nociception and gradual organ aging enabled (pass `--disable-age-death` on the raw CLI for an age-protected world). Add `-Founder 'n2048:assets/founders/terrain-care-n2048-v2/trained.alife-foundation'` (or `terrain-care-n2048-v1`) to test the experimental N2048 terrain founder.
- `-DryRun`: runs real preflight on an existing save without opening a window.
- `-PreviewCommand`: prints the Cargo invocation without running it.
- Default profile: `MinSpecComfort1080p`; graphics floor: `MinimumSettings30x30` (GPU cognition still required). Use `-BuildProfile dev` for unoptimized iteration.

## Controls & UI

| Input | Action |
| --- | --- |
| `Escape` | Pause menu (Play, Save, Load, Speed, Settings, Quit) |
| Arrows / edge pan / wheel | Pan and zoom camera |
| `Home` / `R` / `F` | Snap to selected / reset view / toggle follow |
| `PageUp` / `PageDown` (`Tab` / `Shift+Tab`) / `N` | Cycle creatures / jump to urgent creature |
| `E` / `C` / `J` / `K` / `V` / `B` / `Enter` | 7-control care dock: Food, Pet, Toy (or roll ball), Praise, Scold, Slap, Speech |
| `Y` / `Z` / `F5` / `F6` / `U` | Family album / Fieldglass / Field camera photo / Garden survey / Confirm orchard sow |
| `F2` / `F1` / `F12` | Name selected creature / Help / Screenshot (`target/artifacts/player-captures`) |
| `F3` (requires `-DeveloperOverlay` / `--developer-overlay`) | Toggle developer debug rails and textual inspector |

## Standard checks

Run the smallest check that falsifies the changed behavior (keep generated artifacts under ignored `target/artifacts/`):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/check.ps1 --quick
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/check_core_boundaries.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/check.ps1
```

Release-grade workspace suite:

```powershell
cargo fmt --all -- --check
cargo check --locked --workspace --all-targets
cargo test --locked --workspace --all-targets
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo check --locked --workspace --all-features --all-targets
cargo test --locked --workspace --all-features --all-targets
```

Focused persistence, asset, texture, and soak checks:

```powershell
cargo run -p alife_tools --bin p34_persistence -- validate-save crates/alife_world/tests/fixtures/p34/tiny_save.json crates/alife_world/tests/fixtures/p34
cargo run -p alife_game_app --bin alife_game_app -- validate-production-assets
cargo test --locked -p alife_game_app --features production-voxel-frontend --test bevy_texture_decode
cargo test -p alife_world --test headless_soak fast_headless_soak_preserves_release_gate_invariants
```

## Headless production life trace (`headless-max`)

`headless-max` runs the admitted production runtime across meals and sleep until `--smoke-seconds` or a `.stop` file, then writes/verifies its normal checkpoint.

1. Prepare a **disposable complete copy** of an exact save, its assets, and hidden durable manifest/journal siblings.
2. Place the manifest at `COPY_ROOT/assets/environments/environment_manifest.json` pointing to the copied fixture root. Production derives its launch root from the manifest's **third ancestor** (not the fixture root), putting saves under `COPY_ROOT/target/artifacts/fvr05/`. Keep the exact runtime filename `PROFILE_SEED_SAVEIDHASH_runtime_save.json` (`SAVEIDHASH` = first 16 hex chars of BLAKE3 of save ID) and confirm the announced `.stop` path lies inside `COPY_ROOT`.
3. Set `ALIFE_ACTION_TRACE_PATH` to a non-existent JSONL path in an existing directory (default limit `10,000` ticks; override via `ALIFE_HEADLESS_TRACE_MAX_TICKS` in `1..=1000000`) and launch directly:

```powershell
$env:ALIFE_ACTION_TRACE_PATH = 'target/artifacts/care-observation.jsonl'
$env:ALIFE_HEADLESS_TRACE_MAX_TICKS = '100000'
cargo run --release --locked -p alife_game_app --features production-voxel-frontend --bin alife_game_app -- production-voxel --manifest ABSOLUTE_COPY_ROOT/assets/environments/environment_manifest.json --scenario COPY_SCENARIO_ID --run-mode headless-max --smoke-seconds 120
```

- Rows stream to disk with zero extra neural readback and cover every progressed tick (including sleep and empty-population ticks). Check `.headless.json` for trace coverage and errors.
- Track one `organism_id`/`stable_id` across rows; `neural_sleep` gives authoritative scheduler/consolidation state (`body_sleeping` is body-only), and sealed action outcomes carry before/after physiology. A missing runtime checkpoint materializes a fresh launch and is not exact continuation.

## Native CPU need-condition comparison

Runs the disposable native N2048 CPU loop with no GPU or checkpoint writes across matched hungry/fatigued, fed/fatigued, and fed/rested windows:

```sh
VK_ICD_FILENAMES=/no-vulkan-icd.json cargo test --locked -p alife_training --features cpu-backend --test cpu_collector native_need_switching -- --nocapture
```

- Canonical private CPU checkpoints use **schema 2** (retaining observer tracked-object records and next-ID cursors); schema 1 remains inspectable but is rejected for exact private-life restore (no automatic migration; GPU save formats unchanged).
- Exercises CPU mechanics only—does not qualify trained GPU brains or autonomous care. (`forced_sleep_completes_wake_and_resumes_real_decisions` tests explicit CPU sleep consolidation separately.)

## GPU measurements

See [time-ledger.md](performance/time-ledger.md) for cost boundaries, then measure real GPU work:

```powershell
cargo run -p alife_tools --bin benchmark_tiers -- --backend gpu-closed-loop --targets TARGETS.json --classes CLASSES --sensor-profiles PROFILES --populations POPULATIONS --base-seed 4404 --output OUTPUT.json
```

Supports `--write-canonical-targets PATH` and `--validate PATH`. Record source, hardware, config, and observed timings; never treat CPU fixtures or preflight as GPU evidence.

## Dependency security & texture compatibility

`alife_game_app` enables `bevy/zstd_c` (workspace `zstd 0.13.5`) rather than `zstd_rust` (avoiding `ruzstd ^0.8.0` / [RUSTSEC-2026-0344](https://rustsec.org/advisories/RUSTSEC-2026-0344.html)) while keeping KTX2 and tonemapping LUT support enabled (tested by `bevy_texture_decode`). Lockfile pins also resolve `anyhow 1.0.103` ([0190](https://rustsec.org/advisories/RUSTSEC-2026-0190.html)), `event-listener 5.4.2` ([0221](https://rustsec.org/advisories/RUSTSEC-2026-0221.html)), `memmap2 0.9.11` ([0186](https://rustsec.org/advisories/RUSTSEC-2026-0186.html)), and `quick-xml 0.41.0` ([0194](https://rustsec.org/advisories/RUSTSEC-2026-0194.html), [0195](https://rustsec.org/advisories/RUSTSEC-2026-0195.html) — Linux build-time `wayland-scanner` only). Reassess the dependency graph on future upgrades.

## Optional code navigation

Graphify is optional and never required for Cargo. On Windows use `scripts/graphify.ps1`: `update --no-cluster`, `query "<q>"`, `path "<A>" "<B>"`, or `explain "<concept>"` (outputs under ignored `graphify-out/`; verify against source directly).
