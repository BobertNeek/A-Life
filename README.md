# A-Life

Rust, Bevy 0.18, wgpu, and WGSL artificial-life game and research workspace building persistent embodied organisms whose neural policy runs on the GPU under an authoritative world.

## Quick start (Windows)

Prerequisites: current Rust toolchain, Git for Windows (PowerShell wrappers route shell scripts through Git Bash, never WSL), and a Vulkan-capable GPU.

```powershell
# Fresh game with 1 creature (fresh seed, existing saves preserved)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -NewGame -Population 1

# Preflight existing save, assets, and GPU without opening a window (-DryRun does not run New Game)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -DryRun

# Print the Cargo command without running it
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -PreviewCommand

# Build local Windows package
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package_windows_production_voxel.ps1
```

Default presentation profile: `MinSpecComfort1080p` (`MinimumSettings30x30` is the graphics floor; cognition always requires GPU).

## Project map

Read only what your task needs:

| Document | Purpose |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Repo-wide engineering rules (see nearest crate `AGENTS.md` too) |
| [Vision](docs/VISION.md) | Product direction, principles, and non-goals |
| [Controlling architecture](docs/architecture/ALife_Complete_Organism_and_Intelligence_Architecture_v2.0_CONTROLLING.md) | Intended organism, gameplay, and deferred research design (`AOA-*`) |
| [Status](docs/STATUS.md) | Current integration state, limits, and unmeasured areas |
| [Architecture](docs/ARCHITECTURE.md) | Current crate map, neural tick, biology, persistence, and boundaries |
| [Roadmap](docs/ROADMAP.md) | Path from care loop to releasable game, scaling, and deferred research |
| [Development](docs/DEVELOPMENT.md) | Build/check commands, controls, headless traces, and GPU benchmarks |
| [Reference](docs/REFERENCE.md) | World/physics rules, brain classes, inheritance, SLM rules, and evidence terms |
| [Evidence](docs/EVIDENCE.md) | Evidence standards and historical campaign links |
| [Docs index](docs/README.md) | Full map of core guides, training workflows, and historical archives |
| [Lantern Garden](docs/LANTERN_GARDEN.md) | Wordless player UX, Hand care loop, kinship album, orchard, and nursery art |
| [Training guides](docs/training/README.md) | Offline GPU/CPU training workflows, single-current checkpoint, rehearsal |
| [N2048 survival benchmark](docs/benchmarks/n2048-survival.md) | Score instinct, transfer and autonomous Island reproduction for deployment |
| [Lifelong habitats](docs/benchmarks/qualia-lifelong-habitats.md) | Disclosed cross-save habitat evaluation and aging-policy comparisons |

## Hard boundaries (current codebase)

- **GPU-authoritative gameplay:** Production cognition runs in WGSL; unavailable hardware returns `Unavailable` with zero CPU fallback. Opt-in offline CPU training (`alife_training/cpu-backend`) is separate and reported as CPU.
- **World authority:** `alife_world` owns perception, unscored legal candidates, validation, outcomes, and sealed experience; Bevy presentation is strictly read-only.
- **Grounded teaching & private SLM:** External teachers act through ordinary spatial perception. The local SLM provides optional bounded translation or offline developmental priors only; it never selects actions, targets, rewards, or weights.
- **Scalable brains:** `Standard2048` is a reference class, not a global shape (`N512`/`N1024`/`N2048` production-admissible; `N4096`–`Ascended5M` research tiers).
- **Honest status:** Missing observations are `Unknown`, `Unavailable`, or `Blocked`—never a pass.

## Licensing

No project license has been selected for A-Life. Third-party assets retain their own licenses and notices.
