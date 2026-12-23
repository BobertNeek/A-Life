# Qualia (A-Life repository)

Follow the requested behavior across the simulation, creature brain and evaluator. Treat dated implementation plans as historical context. Preserve current behavioral contracts and verify results under the requested conditions. Record any changes to the workload or test conditions. See [survival evaluation](docs/benchmarks/n2048-survival.md) for Island comparisons.

For behavior, consult relevant sections of [organism and gameplay design](docs/architecture/ALife_Complete_Organism_and_Intelligence_Architecture_v2.0_CONTROLLING.md). For current code use [architecture](docs/ARCHITECTURE.md) and the touched crate's AGENTS.md. Check [status](docs/STATUS.md) for current repo-wide TODOs and open limits. On open gameplay questions consider Creatures 3 / Docking Station and the effects on creature and player.

Gameplay cognition runs on GPU. The world validates actions and carries speech spatially. The local SLM supplies private context. External teachers use ordinary perception. Offline CPU training is opt-in and must preserve neural and learning semantics.

Protect acquired state, checkpoints and recovery. Remove obsolete disposable formats. For persistence changes verify current saves and new creatures.

Exercise the affected behavior. Windows checks live in `scripts/check.ps1` and `scripts/check_core_boundaries.ps1`. Use Git Bash for shell wrappers. Keep automated tests silent. For character changes, check silhouette, foot contact and expression in motion at gameplay distance. Preserve editable rigs and clips. For a Ferracotta skin issue, trace the same creature from Studio export through the [game adapter](scripts/ferracotta/ALIFE.md) and check simulation state. For authorized Colab graphics tests follow the [disposable smoke procedure](README.md#play-on-google-colab).
