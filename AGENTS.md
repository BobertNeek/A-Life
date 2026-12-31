# Qualia (A-Life repository)

Treat dated implementation plans as historical context. Verify the requested behavior across the simulation, creature brain and evaluator under the requested conditions. Record any changes to the workload or test conditions. See [survival evaluation](docs/benchmarks/n2048-survival.md) for Island comparisons.

For behavior, consult relevant sections of [organism and gameplay design](docs/architecture/ALife_Complete_Organism_and_Intelligence_Architecture_v2.0_CONTROLLING.md). For current code use [architecture](docs/ARCHITECTURE.md) and the touched crate's AGENTS.md. Check [status](docs/STATUS.md) for current repo-wide TODOs and open limits. On open gameplay questions consider Creatures 3 / Docking Station and the effects on creature and player.

[Build on inherited instincts](docs/architecture/ALife_Complete_Organism_and_Intelligence_Architecture_v2.0_CONTROLLING.md#build-on-inherited-instincts). Genetics creates tendencies. Chemistry creates urgency. Experience shapes preferences. The creature makes decisions. The world determines consequences. Design the world around the animal's senses and survival skills. Measure learning through later unaided choices and real consequences. Keep arbitrary preference reversal secondary to survival and useful learning.

Gameplay cognition runs on GPU. The world validates actions and carries speech spatially. The local SLM supplies private context. External teachers use ordinary perception. Offline CPU training is opt-in and must preserve neural and learning semantics.

Development saves are disposable test data. Avoid backward compatibility work, migrations and tests for obsolete save formats. For save changes, check that a new world reopens in the same build with its creatures, learning and edits intact.

Exercise the affected behavior. Windows checks live in `scripts/check.ps1` and `scripts/check_core_boundaries.ps1`. Use Git Bash for shell wrappers. Keep automated tests silent. For character changes, check silhouette, foot contact and expression in motion at gameplay distance. Preserve editable rigs and clips. For a Ferracotta skin issue, trace the same creature from Studio export through the [game adapter](scripts/ferracotta/ALIFE.md) and check simulation state. For authorized Colab graphics tests follow the [disposable smoke procedure](README.md#play-on-google-colab).
