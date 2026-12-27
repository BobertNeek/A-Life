# Standard2048 prenatal circuit checks

This experiment asks whether a new brain mutation removes an expressed mechanism that the same inherited gametes would have supplied. It makes no prediction about the child's worth, survival or eventual skill. A slow learner, a weak organism, an unusual receptor mix and a close-relative pairing remain eligible. Ecological outcomes stay with the creatures and their world.

## Operating the experiment

Build `generational_survivor_eval` with `--features foundation-training`. Use the same read-only checkpoint and executable for all arms. This example uses three public research seeds.

```powershell
python -B scripts/compare_island_guidance.py --evaluator $exe --checkpoint $checkpoint --output D:\Qualia-Runs\guided-pairs --seeds 21419 53047 240910
```

The runner alternates which arm starts first. It keeps both raw reports, the input hashes, each pair summary and a file listing any failures. Check `any_repair` before interpreting a difference. A pair with no restored circuit cannot measure the benefit of a repair.

For a supervised run, add `--stall-control`. A pending checkpoint after 60 seconds pauses the evaluator. Inspect the numbered request in the arm’s `.control` folder and use its reply file to wait or stop. Every timeout requires a separate decision. An errored GPU tick cannot be retried. Incomplete runs and runtime errors are recorded as failures. Early extinction is a valid result.

Pass `--guided-evolution` to `generational_survivor_eval` on the treatment run. For a matched control omit that flag and keep the checkpoint, seed, founders, supplies, habitat, horizon, hatch limit, backend and other settings fixed. Keep ordinary mutations enabled in both arms. The separate `--no-mutations` switch still controls spontaneous mutation in Island runs. It leaves crossover intact.

The [standard Island benchmark](n2048-survival.md) suppresses spontaneous mutations. It cannot exercise these repairs. A guided cohort still reports the outcome of every survival criterion. Even if all criteria pass and no repair was needed, `graduation_passed` stays false and the standard scorer rejects the report.

Use `--observe-learning` for **both** runs on the same GPU. Compare the report's `gpu_learning_v1.by_organism` entries to the same IDs in `individuals`. The observer counts committed waking updates and the subset with a nonzero weight change. Repeated changes to a weight count each time. A creature without a receipt contributes no updates. The observer reads existing receipts after each completed tick and requests no new GPU transfers. A change in fast weights alone cannot establish a learned skill or lasting retention.

Code creating a fresh world can call `HeadlessWorld::enable_guided_evolution_for_new_game()` before the first tick, including before advancing the founders to adulthood. The rule is off by default. A world that opted in saves `guided_evolution_v1` and includes it in the canonical signature. Its presence also identifies treatment reports. A missing field retains the previous save encoding and behavior. Load never enrolls an existing pregnancy.

The report counts motor, waking credit, learning and sleep checks separately. A skipped circuit had no monitored mutation or used an unsupported brain. A restored circuit can involve several alleles. An inconclusive check could not validate a repair and kept the accepted conception. These counters never affect decisions, physiology, eligibility, time to birth or reproduction.

## What the checks establish

The [pregnancy clock](../../crates/alife_world/src/headless/gestation.rs) schedules four opportunities across 600 ticks. Each conception seed supplies an offset of 1 through 149 ticks within each quarter. Age and seed already survive saving. No cursor, additional random draw or live father is needed. Checks end before laying or live birth, including when delivery is delayed. Eggs and newborns have no additional evaluation loop.

The [check](../../crates/alife_core/src/evolutionary_genetics/prenatal.rs) reads the spontaneous mutation journal and uses the [birth expression code](../../crates/alife_core/src/evolutionary_genetics.rs) for the affected settings. It includes diploid averaging, dominance where applicable, the selected layout and the fit to inherited wiring. Unchanged groups skip expression. The common path never compiles a second network, evaluates neural activity, reads a GPU buffer or runs a behavior trial. The four groups cover 23 numeric brain positions.

| Mechanism | Mutation positions | Condition under review |
|---|---|---|
| Motor planning | 69 | Expressed width falls to four or less. The [Standard2048 width experiments](../../crates/alife_core/src/genome.rs) found lost feeding or reproduction at four and one. At two and three the [retired sites](../../crates/alife_core/src/phenotype/allocation.rs) include the sites lost at four for the same head count. This provisional behavioral rule needs matched trials. One head is normal in the shipped layout. |
| Waking credit | 5, 81, 85–86, 90–97 | Recurrent plasticity or delayed eligibility goes to zero, the fast interval excludes a zero initial bank, or every general credit lane cancels. Individual sign changes and inactive lanes are allowed. Signed decoder overrides remain separate. |
| Learning and recall | 73, 77–80, 98 | The expressed predictor, attention, concept, motor or structural learning rate goes to zero, or the bound on recalled evidence reaches zero. |
| Sleep | 75–76, 84, 87 | An architecture or connection multiplier for replay or consolidation goes to zero. |

The [gene audit](n2048-genetic-expression.md) distinguishes these functions from learned performance. The [learning compiler](../../crates/alife_core/src/phenotype/learning.rs) separates recurrent and decoder credit. The [GPU update](../../crates/alife_gpu_backend/shaders/closed_loop_plasticity.wgsl) multiplies local credit by eligibility and clamps the fast bank after the change. Excluding zero can force a change even with zero credit. The [sleep plan](../../crates/alife_core/src/phenotype/record.rs) combines inherited staging and architecture gain.

Only a newly lost mechanism qualifies. The check reconstructs the implicated alleles from their recorded pre-mutation values, verifies the stored post-mutation values and re-expresses the same gametes. An inherited limitation remains when undoing the mutation would leave it intact. Compensating changes to the other copy of a fast bound or motor width survive. Previously silent credit lanes can keep balanced substitutions. The child keeps all mutation records except the reverted ones.

The existing conception path has already bound the trained asset. In the [fixed Standard2048 layout](../../crates/alife_core/src/phenotype/abi_validation.rs) the route and plasticity digests are constant. Repaired rates, credit lanes and widths within the eight-wide core can use the same asset after complete genome expression and validation. A change to the optional recall gain affects the [decoder digest](../../crates/alife_core/src/phenotype/io_compile.rs). The ordinary newborn binder verifies that case and expansions beyond the core width. A stale journal or failed rebind cannot publish a partial replacement. The existing birth and save validators remain in force.

Position 98 stores a single-precision logarithm. The legacy 0.5 bound is recovered exactly. An arbitrary explicit pre-mutation gain can have several possible floating-point values for one logged value. Such a repair uses the normal inheritance transform. This ambiguity only applies to reconstructing a lost gain. Saves carry the actual alleles and never run an elapsed check again.

The ordinary mutation limits, lineage and kin-scent inheritance, prepuberty clamp, mating rules, appearance and parental investment are unchanged. No acquired bank, private memory or adult checkpoint participates. Experimental weight graphs, other brain classes, segregation alone and unmeasured traits are outside this intervention. No automatic default change follows from a passing construction test.

## Reproducing the construction and continuation checks

From the repository root, use a Cargo target on a development drive. The tests build their worlds from the [bundled R86 germline](../../assets/founders/standard-n2048-r86/README.md). Portable saves stay in memory. The larger cohort is an explicit test so regular gameplay and the ordinary test loop do no cohort work.

```powershell
$env:TEMP = 'E:\Dev\tmp'
$env:TMP = $env:TEMP
$env:CARGO_TARGET_DIR = 'E:\Dev\cargo-target\qualia-night-core'
cargo test --locked --offline -j 2 --release -p alife_core --lib -- prenatal --test-threads=1 --nocapture
cargo test --locked --offline -j 2 --release -p alife_core --test integration -- evolutionary_genetics:: --test-threads=1
cargo test --locked --offline -j 2 --release -p alife_world --lib -- guided_evolution managed_pairing_starts_one_pregnancy proximity_alone_never_conceives --test-threads=1 --nocapture
cargo test --locked --offline -j 2 --release -p alife_world --lib -- guided_evolution_spontaneous_fast_interval_loss_during_gestation guided_evolution_r86_pregnancy_repair_resume_laying_and_hatch guided_evolution_r86_rebinds_the_recall_decoder same_tick_late_contact_preserves_barrier_puberty_energy_and_refractory_guards retire_dead_father_preserves_clay_form_for_pregnant_mother_until_delivery --test-threads=1 --nocapture
cargo test --locked --offline -j 2 --release -p alife_world --lib -- guided_evolution_r86_mutation_cohort --ignored --test-threads=1 --nocapture
cargo test --locked --offline -j 2 --release -p alife_world --test integration -- chemistry_breeds_share_identical_standard2048_brain headless_world_signature:: tiny_save_load_round_trip_restores_stable_world_and_summaries composite_genome_foundation_and_nonzero_lifetime_state_survive_portable_restore --test-threads=1
cargo check --locked --offline -j 2 -p alife_world --lib
cargo check --locked --offline -j 2 -p alife_game_app --features foundation-training --bin generational_survivor_eval
```

The [locus tests](../../crates/alife_core/src/evolutionary_genetics/prenatal/tests.rs) include forced damage, masked alleles, small positive rates, partial credit and a stale record. All eight passed. With the legal fast-weight minimum set to −0.001 on both copies of parents 117 and 331, the first ordinary cross to exclude zero was conception seed 40. This deliberately sensitive fixture establishes that ordinary mutation can trigger the mechanism. It does not estimate its frequency in R86.

The [world tests](../../crates/alife_world/src/headless/gestation/tests.rs) advance real gestation and delivery clocks after starting the four seed-53047 founders as adults and calling the shared conception path. These fixtures bypass mate search and the fertility trial. A separate genetic cross disables fresh mutations to isolate transmission of a novel predictor setting.

The control cohort uses 1,024 conceptions per pairing in seed order 1 through 4,096. The first two blocks pair Hearthkin and Bramblekin within each line. The last two cross the lines in each direction. All use the inherited ordinary mutation and crossover settings and the full newborn foundation binder. The timed section isolates the 600 scheduling calls and any triggered checks for each pregnancy. These controls have no world ticks, active brains or survival scores. The separate lifecycle tests cover world ticks, laying, live birth, incubation and hatching.

## Construction results on Windows

The release control on base `ec60b8cff2a1` with these changes recorded 56,578 substitutions across 4,096 children. Every child had at least one mutation. The 2,962 children with a continuous brain substitution carried 5,396 such changes between them. Every child expressed successfully and preserved the weight bits at all 32,768 trained addresses and the inherited wiring. No new setting was removed. The on-disk founder files were read only.

| Counted event | Observations |
|---|---:|
| Pregnancies with a monitored substitution | 2,378 |
| Motor checks | 15 |
| Waking credit checks | 1,606 |
| Learning and recall checks | 774 |
| Sleep checks | 611 |
| Opportunities skipped before expression | 13,378 |
| Repaired circuits, reverted alleles, inconclusive checks | 0, 0, 0 |

The same fixed seeds gave the same counts before and after reducing repair work. The two measurements are repeats of one control cohort. Wall times were measured under concurrent builds on a shared Core i7-3770K. Full loop time includes reproduction, binding and assertions. The schedule column totals 2,457,600 calls including the checks. The last four columns give time per pregnancy. The timers exclude renderer, simulation and gameplay neural work.

| Release run | Full loop | Schedule | Median | p95 | p99 | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 2,387.34 s | 21.38 ms | 4.9 µs | 7.7 µs | 9.8 µs | 380.8 µs |
| Optimized repair path | 1,768.78 s | 23.60 ms | 5.1 µs | 8.1 µs | 9.9 µs | 894.7 µs |

### What happened when a mechanism was actually lost

In a matched Garden pair, parents with the R86 asset and a fast minimum of −0.001 conceived 68 ticks after adult initialization. Conception seed `4367762093591053887` produced the same child in both worlds. Its spontaneous lower-bound change left the expressed interval at [0.009969437, 2]. The control delivered that interval unchanged. The treatment ran one waking credit check, skipped the other three groups and restored one allele. The resulting interval was [−0.001, 2]. Everything else in the newborn genome matched, including the upper bound, wiring, scent and remaining mutations.

In the Island damage fixture, valid substitutions outside the spontaneous mutation limits disabled motor width, eligibility, motor learning and sleep staging. The four checks at ages 30, 180, 330 and 480 restored eight alleles in total. A separate stale journal produced one inconclusive check and no replacement. The halfway portable reload and uninterrupted world reached the same canonical signature after hatching. The newborn had positive recurrent credit, motor learning and sleep staging, a zero prepuberty reproductive drive, the original 512 branches and unchanged trained weight bits. The independent predictor setting 0.017 survived into a further cross. Two simultaneous ordinary Garden births also matched the default and legacy-save paths byte for byte after removing the optional experiment counters.

The final release replay measured 2.78, 1.45, 1.44 and 1.44 ms for the four repairs respectively. These single observations time inspection and replacement construction only. Full compiler admission after each repair was a separate test assertion. The original version had taken 304–397 ms for each of the same repairs by rebinding every time. Changing the optional recall gain still required a full decoder rebind and took 398 ms. An earlier shared-host observation reached 593 ms for recall and 4.72 s for a single sleep repair during heavy contention. Wall time includes any scheduling stalls. These measurements give no frame-time guarantee.

The release genetics suite passed all 24 tests after updating two old fixtures to share wiring through `Arc`. The five world integration checks passed, including legacy recovery, nonzero lifetime state, kin scent and close-relative mating. The world library and evaluator compiled. A separate debug world test build picked up incompatible core objects from a concurrent worktree in the shared Cargo target. The release world test build compiled this checkout's core and passed all selected tests.

These counts show selectivity under existing mutation limits. They cannot establish that each change helps, that no harmful change escaped, or that these offspring would acquire skills, survive or reproduce on the Island.

## Matched Island results on 26 December 2026

Three public seeds ran once with the checks disabled and once with them enabled. All six worlds used the same Windows release build of `generational_survivor_eval` from `4b63e95c`, an RTX 3050 via Vulkan, the certified R86 checkpoint, `GroundedTerrainVisionV1`, four juvenile founders, natural supplies and ordinary mutations. Each ran for 18,000 ticks with learning observation enabled. The command above with `--stall-control` reproduces the experiment.

The two reports for each seed matched in every field except elapsed time, eligibility for graduation and the optional check counters. Each row gives the result **per world**. Counts include only that world's residents and descendants. The two runs of a seed represent the same history.

| Seed | Alive | Deaths | Highest generation | Hatches | Meals | Mutations | Committed updates with a nonzero change | Checks run |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 21419 | 24 | 0 | 4 | 20 | 205 | 234 | 251,672 | 41 |
| 53047 | 24 | 0 | 5 | 20 | 198 | 269 | 225,526 | 33 |
| 240910 | 24 | 0 | 3 | 20 | 210 | 326 | 276,751 | 47 |

Only the guided arm ran prenatal checks. Across the three worlds it made 2 motor, 62 waking credit, 31 learning and 26 sleep checks. It skipped 598 opportunities, had no inconclusive checks and restored no alleles. Every descendant recorded at least one nonzero weight change. No creature showed reproductive drive before puberty. No runtime or post-commit observation error was recorded.

These runs show that the checks left these three histories intact. A benefit from repair remains unmeasured. A nonzero update alone cannot demonstrate what a creature learned. The experiment stays opt-in and separate from certification.

The run archive is `qualia-integration-20261226/guided-4b63e95c`. The `mutations-on` directory contains the plan, paired reports and failure list. `independent-guidance-3-pairs.json` records the hashes of all six reports and the comparison against their individual histories.

- Evaluator SHA-256 `4dba5d6e43df131c56f534d54ad9fafe5ab6170566f527af117aa26d800bfcb2`
- Checkpoint SHA-256 `17ecdfcb365ebe75505839e132d3645245eecaf9c89ca34e731c4edc82b8c965`

## What changed in the newborn on the GPU

The [paired GPU replay](../../crates/alife_game_app/src/gpu_live_runtime/prenatal_learning.rs)
uses the [same deliberately sensitive Garden](../../crates/alife_world/src/headless/gestation/tests/garden.rs)
described above. Both parents had their lower limit set to −0.001 before
the pairing. The mutation arose during ordinary inheritance. The two
newborns had identical trained weights, learning rates, initial chemistry
and eligibility wiring. Only the repaired lower limit differed in the
uploaded learning rules.

On an RTX 3050 running Vulkan at `694bb3a4`, both newborns started with
32,768 zero fast weights. On the first update, the control pushed all
32,768 to the positive minimum of 0.009969437. A positive minimum forces
a change even when a connection has no local signal to learn from.

| First update at tick 2,492 | Control | Repaired |
| --- | ---: | ---: |
| Weights changed among 8,144 with zero eligibility | 8,144 | 0 |
| Weights changed among 24,624 with nonzero eligibility | 24,624 | 24,624 |
| Sum of absolute changes across all fast weights | 326.6785 | 0.002763 |
| Changes among 384 decoder sites in the selected action family | 384 | 48 |
| Changes among 2,688 decoder sites in the other action families | 2,688 | 0 |

These groups overlap. The decoder rows describe a subset of the same
weights. In the first eight ticks after birth, the two runs matched on
perception, executed actions, physical success and experienced value.
The complete experience digests differed at tick 2,495. Both lives
committed all eight updates. The repair prevented unrelated first-step
changes in this cross. Its effects on learning a useful skill and on
survival remain open.

Run the physical GPU test with gameplay audio and the private prior off.

```powershell
$env:ALIFE_NO_AUDIO = '1'
$env:ALIFE_SLM_PRIOR = 'off'
$env:ALIFE_GPU_BACKEND = 'vulkan'
cargo test --locked --release -p alife_game_app --features world-epoch,gpu-tests --lib -- `
  gpu_live_runtime::prenatal_learning::prenatal_repair_paired_garden_gpu_learning `
  --exact --ignored --test-threads=1 --nocapture
```

The archived `qualia-integration-20261226/lesson-694bb3a4` directory
contains `prenatal-1.log`, `prenatal-1.verified.json` and `verify-probes.py`.
