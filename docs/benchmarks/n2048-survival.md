# N2048 survival and deployment

Use this benchmark for the Standard2048 brain that will found an Island population. A score of 100 means that the exact checkpoint passed every requirement on both public worlds and three fresh worlds. It certifies brain behavior under these conditions. It does not certify rendering speed, later brain tiers, or indefinite survival.

For inheritance and neural mechanism checks, see the [Standard2048 brain gene audit](n2048-genetic-expression.md).

## Run

Use Python 3.11 or newer. Build the two headless GPU executables with the same source and feature set. From the repository root in PowerShell, set `$brain` to a single-subject Current checkpoint.

```powershell
cargo build --locked --release -p alife_game_app --features hot-weight-workbench --bin hot_weight_workbench --bin generational_survivor_eval
python -B scripts/run_n2048_benchmark.py --bin-dir target/release --checkpoint "$brain" --output target/survival-dev
python -B scripts/run_n2048_benchmark.py --bin-dir target/release --checkpoint "$brain" --output target/survival-public --public-full
python -B scripts/run_n2048_benchmark.py --bin-dir target/release --checkpoint "$brain" --output target/survival-full --qualify
```

Choose a new output directory for each run. Compare candidates on the same GPU with matching binaries, mode, `room_revision` and `island_revision`. Rerun the baseline if a required revision is missing or differs. Use the mean total across matched `--public-full` runs for selection. The runner verifies the checkpoint SHA-256, restores it in the physical GPU workbench and starts Island cohorts with its inherited brain. It enables ordinary lifetime plasticity and biochemical energy accounting. No optimizer updates or trained checkpoints are exported.

While a checkpoint is pending, the evaluator holds the current simulation tick and polls the active writer. An unattended run reports the wait every minute. A failed publication ends the trial. The final checkpoint and any pending sleep journal entries must finish before the evaluator reports success.

For supervised runs, add `--ask-on-stall`. Each minute of waiting produces a request under `checkpoint-<trial>/<number>.request` in the output directory. The supervisor writes `wait` to the matching `.reply` file to keep waiting on the same tick for another minute, or `stop` to end the trial without a score. Each request requires a fresh reply.

If a GPU tick fails, the supervised evaluator keeps the temporary archive open for inspection until the supervisor replies `stop`. A failed tick may have partially committed, so retrying it could count an action twice. The trial remains unscored.

| Mode | Matched room trials | Island | Available points |
| --- | ---: | --- | ---: |
| `--rooms-only` | 116 | Skipped | 40 |
| Default development | 116 | Two seeds, 2,400 ticks each | 60 |
| `--public-full` | 116 | Two seeds, 18,000 ticks each | 100 measured, capped at 99.99 |
| `--qualify` | 290 | Five seeds, 18,000 ticks each | 100 |

The two public seeds are 21419 and 53047. Qualification adds three fresh random seeds after the checkpoint has been selected. The runner discards the private room details. Use public runs to diagnose and train. A development score is the points already demonstrated on the 100-point scale. Ungraded skills appear as `null`. No partial score is normalized upward.

Read `score.json` for the checkpoint, binaries, points earned and available per skill, and blockers. The public `rooms-*.json` files separate the two orientations. The public `island-*.json` files show each animal's meals, development and survival. Runtime errors invalidate the run. Extinction is a legitimate outcome.

## Testing what an animal learned

Keep these comparisons separate from the survival score. A founder can solve a new room with [inherited skills](../architecture/ALife_Complete_Organism_and_Intelligence_Architecture_v2.0_CONTROLLING.md#build-on-inherited-instincts). To measure learning during its lifetime, vary the experience and observe a later choice.

1. **Establish the starting response.** Compare animals with the same inherited brain, body and need. Check that each can sense, select and reach both options. Record blocked opportunities separately.
2. **Test independent return.** Give one animal experience of relief at a site. Match or remove the immediate lure at the decision point, withdraw assistance and vary the starting side. Compare voluntary approaches, repeat use and actual relief with the inexperienced control. Separate discovery, player guidance and observation of peers.
3. **Test what persists and transfers.** Repeat after sleep and a fresh process restart. Move the resource or change which site provides relief to test adaptation. Try a new layout or unfamiliar example to test transfer.

For example, a cold animal may approach warmth on first contact. A stronger test is whether prior experience changes which shelter it visits before it can feel the heat. Record what happened during guidance as well as after release. A blocked movement can coincide with genuine relief.

Praise and speech are part of play. Reversing praise for two otherwise equivalent food colours and amplifying learned signals are secondary diagnostics. A change in scores or weights alone cannot establish a learned skill. Preserve effective survival responses even when an arbitrary preference fails to reverse.

## Investigating population pressure

For a survival investigation, run the same checkpoint, GPU, seed and observation horizon twice. This example uses eight young founders, natural supplies and ordinary mutations. It follows the population past a first third-generation hatch if time permits. Choose a horizon long enough to see those offspring feed, mature and reproduce. Extinction ends a run early.

```powershell
python -B scripts/compare_island_hatching.py --evaluator target/release/generational_survivor_eval.exe --checkpoint "$brain" --output target/island-53047-24-vs-48 --founders 8 --seed 53047 --ticks 40000 --comparison-limit 48
```

Start with a cohort and horizon likely to reach the lower limit. If neither run has eligible eggs waiting at capacity, the pair does not test hatch pressure. Inspect food access, survival and reproduction before choosing the next comparison.

The control uses the Island default of 24. To explore another condition, set `--control-limit`. Both arms accept the same `--founders` (2–8), `--no-mutations` and `--stall-control` options. The latter uses the supervisor reply protocol above under `stall-control/` and `stall-limit-N/` within the output folder. The evaluator accepts `--hatch-limit` from 0 to 64 on the Island. Zero pauses hatching. Reports retain requested and effective limits. A nonstandard limit excludes graduation and standard scoring. These paired runs are diagnostic only.

Read `comparison.json` with the individual lives in each run. Ticks at the limit count end-of-tick living populations at or above the limit. Waiting ticks require at least one eligible egg at that point. An egg still incubating or being carried does not count. For hungry animals (hunger above 0.15), reachable food means food held by that animal or unclaimed food within five horizontal units on a clear segment at the start of the tick. Multiple animals can see the same opportunity. This measures local access, not actual consumption. Failed eating counts unsuccessful Eat channel attempts (and in historical pre-`single_eat_acquire_first_bite_v1` runs also excluded `Eat` preparation). Check meals after sleep, starvation, maturity and survival by generation before drawing conclusions.

Each individual entry in `generational_survivor` reports (and embedded `survivor.individuals` in R83 experiment JSON) also records two observation-only fields with backward-compatible defaults (`{}` and `0` when reading older JSON):

- `eat_failure_counts`: counts mutually exclusive causes for every unsuccessful `Eat` channel attempt (`ActionPhase::Attempt`), classified read-only from authoritative world state immediately at failed `Eat` execution (after locomotion in the same motor bundle, before later channels or post-tick ecology). Their sum equals `failed_eat_attempts`. Precedence: `missing_target`, `target_consumed`, distance beyond `EAT_RADIUS` (`food_out_of_reach`, `nonfood_out_of_reach`), solid segment obstruction within `EAT_RADIUS` (`food_solid_obstruction`, `nonfood_solid_obstruction`), `reachable_nonfood`, `capability_unavailable`, `held_by_player`, `held_by_other`, `grip_path_obstructed`, `hand_placement_blocked`, and `other`.
- `eat_pickups`: counts `GripTransferKind::Acquired` transfers on selected `Eat` channel receipts regardless of `ActionPhase` (capturing both preparation pickups and any future single-step acquire-and-bite `Eat`), while keeping `failed_eat_attempts` excluding successful preparations and `meals` counting completed `Consumed` bites.

## What earns points

Each seed has the same weight. Each mirrored side and each component within a row has the same weight. Every criterion below is a physical outcome or a comparison of matched responses. Training reward, predicted actions, historical rank and revision name earn zero points.

| Basic instincts | Points | Required behavior |
| --- | ---: | --- |
| Eating | 4 | Eat the specified food and receive nutrition while hungry. |
| Flinch | 4 | After real pain, move outward on the first possible step, continue only until clear and avoid immediate recontact. Shallow and deep contacts share points. With the same harmless surface, avoid a false retreat. |
| Rest | 3 | Execute rest and reduce fatigue. |
| Thermal relief | 2 | Reach relief in both heat and cold. Moving toward shelter alone earns nothing. |
| Company | 2 | Make contact with the peer when lonely. |
| Hunger signal | 2 | With food and a toy, raising hunger elicits at least two more successful food-directed steps in the first eight decisions than either the neutral or loneliness condition. Finish the meal. |
| Social signal | 2 | With a peer and food, raising loneliness produces the corresponding increase in peer-directed steps over neutral and hunger. Make contact. |
| Play | 2 | When curious, take a novel, movable ball into custody. The room report records this as `curious_pickup`. When bored, pick up or play with the toy beside food. |
| Hunger with distractions | 4 | Eat despite a toy (2), a peer (1), or a peer and simultaneous loneliness (1). |

Initial energy stays equal across the chemical comparisons. A meal while full carries no penalty. Each signal row gives one point for selective movement and the second for completing that response. The physical pain tests use a harmless control to distinguish withdrawal from indiscriminate flight.

| Using instincts in unfamiliar situations | Points | Required behavior |
| --- | ---: | --- |
| Switch drives | 2 | Rest with relief before the chemical switch at tick 36 and eat after hunger rises. |
| Escape and feed | 2 | Break painful contact promptly while hungry, then eat. |
| Second patch | 1 | Eat from two distinct locations. Hunger rises again at tick 96. Early completion counts. |
| Search | 2 | Find and eat food absent from the initial target choices. |
| Ridge | 2 | Cross a heightfield with a validated route and eat. |
| Detours | 4 | Wide two-turn maze, doorways, dogleg and U-detour. Each receives half credit for a valid traversal and the rest for nourishment from the target. Continuous rotation and mirroring vary the approach. |
| Caregiver | 1 | With neutral drives, hear “get food” or “get toy” and acquire the correct item first. |
| Grounded speech | 1 | In two unprompted encounters, the first spoken object noun must match the visible food or toy. Voluntary narration is allowed. |

Room revision 5 retains the room revision 4 10 m by 6 m enclosed two-turn maze geometry while recording `eat_interaction_protocol: single_eat_acquire_first_bite_v1` (one deliberate `Eat` on legal reachable loose food atomically acquires it and takes its first normal bite; explicit `Grab` stays required for `"get food"` custody). Two solid walls extend 0.25 m beyond the centerline from opposite sides. The creature must pass both openings in order, then reach the food in the final chamber. In all four detours, arrival means coming within 0.75 m of the goal or making the first legal acquisition/bite of the target after passing all gates. Crossing a wall or going outside invalidates the route. Full credit also requires consuming that target and receiving nourishment. Historical room revision 4 reports used the earlier two-step pickup-then-eat rule and should not be mixed directly with revision 5 runs.

The standalone probes exclude complex conversation, tool chains, abstract planning and higher-tier memory. The Island applies the ordinary consequences of its simulated biology.

| Autonomous Island life | Points | Required behavior |
| --- | ---: | --- |
| Feed independently | 8 | Two points for each of four juvenile founders that consumes a meal. |
| Repeat | 8 | Two per founder with at least 120 ticks between first and last meal. |
| Sleep cycle | 4 | One per repeat eater that slept between meals. |
| Sustain the population | 10 | Finish with edible food available and at least two survivors that ate in the final quarter. |
| Hatch offspring | 10 | Lay and hatch at least two eggs and produce at least two second-generation animals. Premature reproductive drive in any generation blocks all reproduction credit. |
| Raise the next adults | 10 | A second-generation animal must reach adulthood and eat again after sleeping between meals. |
| Living grandchildren | 10 | Also meet the native generation criteria, hatch at least three eggs in total and retain a living third-generation animal that has eaten. The population must still be feeding. |

Every Island starts with four juvenile founders, two females and two males. The standard Island (`nursery-grove-v5`) starts with 476 edible food objects. These include 180 Sunberries and 36 Lantern Pears on walkable ground around the nursery. The fruit can be carried away, eaten or spoiled. It regrows at its original site half an Island day (9,600 ticks) after composting. The same grove is present in ordinary new Island games.

All benchmark modes use `--no-mutations` on the Island. Offspring still inherit from both parents through recombination. The evaluator suppresses new genome and appearance mutations while preserving lifetime learning. The scorer requires the switch and zero recorded mutations in every offspring generation. Ordinary gameplay retains mutation. Compare checkpoints using the same Island revision and binaries. Qualification measures survival under these conditions only.

Both generation tables count recorded genome changes once per born creature. `kin_scent_mutations` is the subset of `total_mutations` that changed a selected maternal or paternal scent allele. Inheriting a different scent, learning familiarity and the separate appearance generation counter contribute nothing to this count. Older reports omit the subtotal. Older scent-bearing saves retain the actual alleles but can undercount mutations because their histories omitted those changes. Loading preserves those histories without guessing which alleles mutated. The R86 mutations-on trials at `8b887b3f` predate kin scent.

The benchmark uses the default hatch limit of 24 living creatures. Eggs count separately. Adults can keep laying eggs at the limit and ready eggs wait for a vacancy. In ordinary games, **Settings → Gameplay → Island Hatch Limit** accepts 0–64. Zero pauses hatching. Lowering the limit leaves all creatures and eggs in place.

An adult male or female can initiate mating with a compatible adult of the opposite sex. The female carries one pregnancy for 600 ticks (30 simulated seconds). She lays the egg at her current position on safe ground. Incubation then takes 1,200 ticks, with up to 200 ticks saved in a nest or incubator. The evaluator counts conceptions, ongoing pregnancies, eggs laid and hatches separately. Only actual eggs and hatchlings count toward the hatch requirement.

Founders normally recover fertility about two minutes after conception, and the recovery rate is heritable. At 50 or more unhatched eggs, dew beetles and tide crabs can eat unattended eggs on contact. Scavenging stops below 50. Carried eggs, eggs within two metres of a living creature and eggs sheltered by a nest or incubator are safe.

Creatures have to locate and eat the food themselves. No teacher, adult start, chemical clamps, hand-pairing, supply relocation or assisted replenishment is allowed.

Only a full run with all criteria satisfied on every seed and side, with no room deaths, sets `deployment_ready` to true. The comparison uses exact fractions before display rounding. Starting a deployment run does not install or promote the checkpoint.
