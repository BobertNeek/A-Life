# Development

## Environment

Install rustup and Git for Windows. [The workspace toolchain](../rust-toolchain.toml) selects Rust 1.100.1 with Clippy and rustfmt. Use the PowerShell wrappers in `scripts/` to run shell scripts through Git Bash.

The production frontend uses Bevy `0.20.1`, its built-in anti-aliasing plugins and `bevy_hanabi 0.20.0`. Rendering, cognition and training share wgpu and Naga `30.0.2`. Bevy materials use WESL, while the compute kernels use WGSL.

On Ubuntu, install the native build dependencies for windowing, gamepads, audio and system font discovery.

```bash
sudo apt-get update
sudo apt-get install -y build-essential pkg-config libudev-dev libasound2-dev libfontconfig-dev libwayland-dev libxkbcommon-dev
```

On Windows, run the environment check from the workspace root.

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

- `-NewGame`: starts a fresh creature with newborn nociception and gradual organ aging enabled (pass `--disable-age-death` on the raw CLI for an age-protected world). Add `-Founder 'n2048:assets/founders/terrain-care-n2048-v3/trained.alife-foundation'` to try the [experimental N2048 terrain founder](../assets/founders/terrain-care-n2048-v3/README.md).
- Use `-DryRun` with the source launcher to check an existing save without opening a window. Add `-NewGame` to admit the selected founder on the GPU and verify a temporary world without saving it. The packaged launcher uses `-DryRun` for a command preview only.
- `-PreviewCommand`: prints the Cargo invocation without running it.
- Default profile: `MinSpecComfort1080p`; graphics floor: `MinimumSettings30x30` (GPU cognition still required). Use `-BuildProfile dev` for unoptimized iteration.

### Private Windows package

The package builder writes an extracted tree and a ZIP under
`target/artifacts/fvr08_windows_production`. Extract the ZIP into a **new**
writable folder. [Play Qualia.cmd](../scripts/windows_package/Play%20Qualia.cmd)
starts two rival pairs the first time and resumes the newest launcher Island
on later runs. The [packaged guide](../scripts/windows_package/README_PACKAGE.md)
covers saved worlds, skins and backup. Use `-Preflight` on the packaged runner
to verify file checksums and execute the GPU checks without playing.

From the checkout used for the build, Python 3.11+ can check the ZIP, embedded
R86 inputs, fonts, Kilnkin, model dependencies, notices and shaders. It checks
the bundled WGSL against the executable to catch a stale build. The second
command also extracts into a new folder, gives the game a disposable Windows
profile and checks that a second process continues the exact saved tick on
Vulkan. `--render` adds a silent hidden window with a timed rendering receipt.

```powershell
$zip = 'target/artifacts/fvr08_windows_production/alife-production-voxel-windows.zip'
python -B scripts/windows_package/verify.py $zip
python -B scripts/windows_package/smoke.py $zip "target/artifacts/windows-package-check-$([guid]::NewGuid())" --render
```

## Graphics and neural backends

Windows uses Vulkan by default. Pass `-GraphicsBackend dx12` to render through DirectX 12. This option controls Bevy graphics independently of neural compute.

For a DirectX 12 neural run, set `$env:ALIFE_GPU_BACKEND = "dx12"` in the launching PowerShell session. The neural shaders require DXC. The game looks for `dxcompiler.dll` beside the executable and in the installed Windows 10 or 11 SDK, then uses the Windows DLL search path. The legacy FXC compiler is disabled for neural dispatch because it can cause device loss. Remove the override with `Remove-Item Env:ALIFE_GPU_BACKEND` to restore automatic selection.

Keep the neural backend consistent when reopening a checkpoint. Vulkan and DirectX 12 have distinct compatibility digests. Changing only the renderer leaves the neural backend selection intact.

## Controls & UI

| Input | Action |
| --- | --- |
| `Escape` | Pause menu (Play, Save, Load, Speed, Settings, Quit) |
| Arrows / edge pan / wheel | Pan and zoom camera |
| Left-drag ground / middle-drag | Pan from a point on the ground |
| Right-drag ground / Alt + middle-drag | Orbit and tilt. Alt + middle-drag also works in the Shaper. |
| Hold right on a creature / Shift + right-click | Lead at walking speed / pick up |
| `X` / satchel | Store the held item or open the inventory drawer |
| `Ctrl + Shift + H` | Switch between the clay hand and its live finger skeleton |
| `Home` / `R` / `F` | Snap to selected / reset view / toggle follow |
| `PageUp` / `PageDown` (`Tab` / `Shift+Tab`) / `N` | Cycle creatures / jump to urgent creature |
| `E` / `C` / `J` / `K` / `V` / `B` / `Enter` | Food, Pet, Toy (or roll ball), Praise, Scold, Slap, Speech |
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

These checks cover current and legacy save admission, assets, textures, and multigeneration survival.

```powershell
cargo test --locked -p alife_tools --test save_load_configs_assets
cargo run -p alife_game_app --bin alife_game_app -- validate-production-assets
cargo test --locked -p alife_game_app --features production-voxel-frontend --test bevy_texture_decode
cargo test --locked -p alife_world --test integration generational_survivor_loop::
```

## Saving on window close

The Windows close button and Alt+F4 use the same checkpoint as Quit in the menu. The game waits for the requested save to finish, even on a busy drive. Choose **Stay in game** or press Esc to cancel the exit while the save continues. A failed save keeps the window open for a retry. A timed graphical capture exits after its final screenshots and does not ask to save on quit.

The following silent Vulkan test starts a four-founder world, sends a native close request during play, then starts a separate process and verifies the saved tick and all four GPU brain checkpoints. It uses an isolated profile under `target/artifacts/native-close`.

```powershell
cargo test --locked -p alife_game_app --features production-voxel-frontend --lib native_close_saves_and_reopens_live_gpu_world -- --ignored --nocapture --test-threads=1
```

## Capturing gameplay after the loading screen

Set `ALIFE_GRAPHICS_CAPTURE_DIR` to an empty output folder and `ALIFE_GRAPHICS_CAPTURE_AFTER_OPENING=1` to start the automatic capture delay when the island becomes visible. `ALIFE_GRAPHICS_CAPTURE_START_SECONDS` still sets the delay in seconds. By default the delay starts at launch, which also lets you record the opening. F12 screenshots and the action trace remain available throughout. Allow enough time for loading when setting `--smoke-seconds`.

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

## Native CPU collection and recovery

The CPU suite exercises sealed observations, sleep, optimizer continuity and
recovery with disposable checkpoints. It does not qualify trained GPU brains
or establish autonomous care.

```sh
VK_ICD_FILENAMES=/no-vulkan-icd.json cargo test --locked -p alife_training --features cpu-backend --test cpu_suite
```

Canonical private CPU checkpoints use schema 2 and retain observer tracked-object
records and next-ID cursors. Schema 1 remains inspectable and cannot resume an
exact private life. GPU saves keep their existing formats.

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
