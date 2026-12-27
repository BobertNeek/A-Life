# Public Island approach v1

This ignored diagnostic measures whether a juvenile closes on a loose pear, acquires it, nourishes itself, feeds again and survives. It uses the Island and the production GPU gameplay loop. It has its own schema and placement rules. It does not change the survival benchmark, train a policy, award a score or select a winner.

## Run a matched set

Choose the public layout keys, biology seeds, both mirrors, horizon and frozen subjects **before** looking at behavior. Run every cell once in a fresh process. Preserve failures. A failed guard invalidates the cell. Do not redraw based on behavior. Pair by layout, biology seed, mirror and horizon. Compare the same founder ID across policies. The two mirrors share a quartet and terrain. The four founders share a world. Neither is an independent replication.

Example for a single authorized physical GPU run from the repository root, using a new output filename in an existing directory.

```powershell
$env:TEMP = 'E:\Dev\tmp'
$env:TMP = $env:TEMP
$env:CARGO_TARGET_DIR = 'E:\Dev\cargo-target\qualia-night-core'
$env:ALIFE_SLM_PRIOR = 'off'
Remove-Item Env:QUALIA_LESSON_DIR -ErrorAction SilentlyContinue
$env:QUALIA_APPROACH_SUBJECT = 'certified-r86'
$env:QUALIA_APPROACH_SEED = '21419'
$env:QUALIA_APPROACH_LAYOUT = '101'
$env:QUALIA_APPROACH_MIRROR = '0'
$env:QUALIA_APPROACH_TICKS = '2400'
$env:QUALIA_APPROACH_OUTPUT = 'E:\Dev\tmp\r86-21419-101-0-2400.json'
cargo test --locked --offline -j 2 --release -p alife_game_app --features hot-weight-workbench,world-epoch --lib -- generational_survivor::public_approach::public_island_approach_v1 --exact --ignored --nocapture --test-threads=1
```

`SUBJECT` also accepts the absolute path of a frozen single-subject Current for grounded terrain vision V1 or motion V3. The Current is validated and passed through the survivor germline loader. The embedded arm uses the pin-verified R86 bundle. Check the Current SHA-256 and policy version against the preregistered input. R86 has no external Current in this run, so `policy_version` is null and the embedded provenance is in `compiler_policy`. The trial admits the trained genetic foundation to fresh brains. No adult memories, optimizer or training sampler are restored.

`SEED` is 21419 or 53047 and controls biology and the ordinary world clock and ecology. `LAYOUT` is an independent unsigned 64-bit integer. `MIRROR` is 0 or 1. `TICKS` is 2400 for the short screen or 18000 for a longer survival observation. The run closes early only on extinction with no eggs pending. An already existing output is refused. The fresh exact birth checkpoint and lineage archive are private to a disposable directory under the process temp root.

For the device-free native checks, use the same Cargo options through `--lib`, followed by `-- generational_survivor::public_approach:: --test-threads=1`. They exercise actual R86 new-game construction, staged Island geometry, sensor guard negatives, motion, failed-attempt history and repeat feeding. The ignored test is the only policy run.

## Frozen opening

- Admit four age-zero Standard2048 founders, Hearthkin 1 and 2, Bramblekin 3 and 4. Check scent, lineage, source weights, sensory layout, birth checkpoints and private inventory. Use the default Island clock and hatch limit, natural regrowth, no replenishment, offspring mutation disabled for this screen, and no teacher or language prior.
- In object ID order, enumerate stationary edible Island fruit outside 35.85 horizontal metres from the nursery center. Each proposal uses SHA-256 of the UTF-8 schema `qualia.public_island_approach.v1`, little-endian layout key and little-endian 32-bit draw number starting at zero. Use the first admissible quartet from at most 2048 proposals. The native [layout code](../../crates/alife_game_app/src/generational_survivor/public_approach/layout.rs) fixes the draws and bounds.
- Place the quartet on a rotated 3.85 m ring facing outward with up to 0.35 rad yaw variation. Move four fresh nursery Lantern Pears and four existing portable play objects. Retain their identities, recipes and ordinary regrowth sites. At each station put one of each 2.35–2.80 m forward and 1.25 m to either side, with a maximum 0.08 m difference in 3D range. Swap their positions for the mirror. Each breed has food on both sides across its two founders. Terrain and object counts are unchanged. The pears and toys have different physical properties. This is a matched-distance choice.
- Both mirror worlds must pass before GPU admission. Require walkable dry sites, world-swept routes, a clear opening, no initially grabbable or safely edible food, and a farther alternative food. A clone must authorize pickup at a swept endpoint 0.6 horizontal metres short of each item and safe ingestion only for the pear. Both V1 and V3 must expose distinct motionless, noncontact sensor cues with positive confidence and APPROACH, GRAB and EAT candidates for both objects. The probes issue no commands to live founders.
- Editing poses after observation could leak the old location or invented velocity into tracking and memory. Placement precedes the private birth save and all cognition. Clear editor displacement, synchronize Island last position and shelter, probe only clones and reject stale tracking. Recheck geometry after restore and admission, then compare the actual first sealed sensory pose and matched alternatives with the preflight.
- Keep normal bounded exploration keyed by organism, tick and action identity. Its scale can depend on ordinary internal state. The layout key never seeds the decoder. Keep production throttling, learning, sleep, ecology and reproduction. Different biology seeds can produce the same motor trace.

## Interpret a receipt

Require matching `layout_rules_blake3`, `opening.pair_blake3` across both mirrors and `opening_blake3` within each mirror across arms. Check actual positions and IDs in `opening.stations`, including routes, range, `food_side` (positive is left), peer and alternate-food distances and slot indices in V1 and V3. `initial_world` and `closure.final_world` also bind subject-dependent world state. Record the code revision with each run. `receipt_blake3` covers the compact native JSON before adding that field. Preserve wire bytes and integer precision.

- `founders` contains four lives. `closure.offspring` keeps later births separate. Positive gain is horizontal closing from the locomotion receipt alone, using the same fixed point before and after. `food` and `distractor` track the original sites until the object moves, becomes held, ceases to be edible or disappears. `first_closing_tick` includes incidental motion. `first_targeted_closing_tick` requires a closing APPROACH command for that object. Compare both sites. `first_reach_tick` records actual availability or pickup at the site. `first_site_acquisition_tick` requires acquisition there. `first_acquisition_tick`, object-specific attempts and bites follow the object ID even after it moves.
- `first_decision` records sealed frame identity, commands and the two sensor cues. `first_motion` records actual displacement and requested direction. `path_xz`, `forward_xz` and `lateral_xz` use actual horizontal movement and pre-step body heading. `joint_commands` counts all primitive IDs, including APPROACH 101, STEP_FORWARD 105, EAT 210 and GRAB 211.
- Every EAT is a failed attempt, preparation or confirmed consumed bite. The inclusive `failures` runs merge only consecutive ticks and sealed sequences with identical target and reason. Successful acquisitions, preparations, bites, hatches and deaths appear in `events`. A pickup and bite can share a tick. Nutrition and energy inputs come from the sealed ingestion channel. Hunger relief and energy change span the measured joint interval and can include other costs.
- `nourishing_bites` requires positive nutrition. `second_distinct_food_tick` requires another nourishing object in the same life. Multiple bites of one pear do not suffice. `fed_after_sleep_tick` requires a prior nourishing bite, subsequent sleep and later nourishment. `hungry_ticks` uses pre-interval hunger above 0.15. `observed_ticks` includes the terminal interval. A living subject at the horizon is right-censored.
- The observer reconciles each live interval, terminal archive, seal, memory update, GPU dispatch and committed learning receipt. `closure.history_blake3` binds causal patches and authority receipts. `closure.behavior_blake3` compares subject/tick/sequence coverage, channel, primitive, target, direction, success, displacement and contact without driver timing or private neural state. Inspect `hardware` and `closure.throttle_levels` before attributing differences. A short run measures opening behavior. Even an 18000-tick survivor establishes only survival through that horizon.

## Audit the 862741 screen offline

Use Python 3.10+ with `blake3==1.0.12`. Keep the original compact reports in one directory, named `{arm}-{seed}-{layout}-{mirror}-{ticks}.json`. Use both biology seeds (21419, 53047), both layout keys (101, 102) and both mirrors (0, 1). The 2400-tick screen includes `certified-r86`, `v1-01`, `v3-01`, `v1-11` and `v3-11`. Only `certified-r86` repeats at 18000 ticks. Keep the frozen manifest and new summary outside the 48-report directory.

```powershell
python -B scripts/audit_public_approach.py --frozen 862741/frozen.json --reports reports --out approach-summary.json
```

The audit checks the original receipt bytes, frozen checkpoint identities, physical adapter metadata, matched openings, fresh residents and lifetime accounting. It never follows checkpoint paths or runs the simulation. Receipt hashes detect corruption. They cannot independently attest a GPU or reconstruct omitted private state.

Each subject, mirror and horizon group covers four worlds with 16 founders. Compare site pickup with acquisition anywhere, confirmed bites with positive nutrition, and each assigned pear with its paired distractor. Founder totals include other objects. GRAB failures are available only across targets. Identical behavior hashes flag repeated traces across biology seeds. Mirrors, cohabitants and repeated horizons share conditions.

Protocol base `0c411a222974b52c0ed35b1cc9e4972ff71e7bec`. This document defines the measurement. It contains no hardware result or claim about any policy.
