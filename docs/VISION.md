# Vision

See [the Lantern Garden direction](LANTERN_GARDEN.md) for how the game uses visual cues, keeps text minimal and supports care through the Hand.

## Destination

A-Life is a persistent artificial-life game and research platform where embodied organisms live, learn, reproduce, communicate, and die inside one authoritative world. Each organism has:

- a GPU-resident neural policy with inherited structure and lifetime plasticity;
- grounded perception of its body, objects, peers, spatial speech, and consequences;
- persistent identity, lineage, episodic history, and an immutable archive;
- needs, biochemistry, sleep, injury, progressive organ aging, reproduction, and death;
- a bounded compositional language learned through ordinary experience;
- visible relationships with the player, peers, and optional teachers.

## Design principles

- **One authoritative world:** `alife_world` owns perception, unscored legal candidates, action validation, outcomes, and sealed experience. Rendering, UI, teachers, and semantic providers only project or translate that truth.
- **One organism across compute backends:** Gameplay cognition is GPU-authoritative WGSL; memory/topology sidecars, world physics, and persistence run on CPU without becoming a second policy. Opt-in offline CPU training (`alife_training/cpu-backend`) executes identical compiled neural/learning semantics and is reported separately.
- **Biological inheritance:** Offspring inherit foundation identity, body and brain structure, endocrine traits, and sparse genetic deltas—never lifetime weights, episodic memories, learned vocabulary, or world-local bindings.
- **Grounded language:** Symbols acquire meaning through perception, demonstration, action, and sealed consequences. Translators render raw creature tokens for humans; they never invent creature thought.
- **Assistance never becomes authority:** Teachers interact through the visible/audible world. The local SLM provides weak offline developmental priors or surface translation only; it cannot act, target, inject reward, mutate weights, or bypass perception.
- **Evidence matches the claim:** `Implemented`, `Integrated`, `Player-visible`, and `Proven` are distinct. Describe what was measured and leave gaps explicit.

## Near-term product

A focused, honest artificial-life research game featuring a live GPU-to-voxel loop, autonomous birth/aging/death/archiving, truthful save/load/pause/care/speech controls, observable grounded learning, and measured performance on supported Windows hardware.

## Non-goals

- No claim of AGI, phenomenal consciousness, sentience, or human-equivalent cognition.
- No CPU neural fallback presented as GPU success.
- No fixed global `Standard2048` brain shape.
- No hidden teacher or SLM channel writing organism cognition.
- No release claim based only on screenshots, UI mocks, fixtures, or preflight receipts.
