# Standard2048 prenatal circuit checks

This experiment asks whether a new brain mutation removes an expressed mechanism that the same inherited gametes would have supplied. It makes no prediction about the child's worth, survival or eventual skill. A slow learner, a weak organism, an unusual receptor mix and a close-relative pairing remain eligible. Ecological outcomes stay with the creatures and their world.

## Operating the experiment

Pass `--guided-evolution` to `generational_survivor_eval` on the treatment run. For a matched control omit that flag and keep the checkpoint, seed, founders, supplies, habitat, horizon, hatch limit, backend and other settings fixed. Keep ordinary mutations enabled in both arms. The separate `--no-mutations` switch still controls spontaneous mutation in Island runs. It leaves crossover intact.

The [standard Island benchmark](n2048-survival.md) suppresses spontaneous mutations. It cannot exercise these repairs. The experiment leaves that protocol and its scoring unchanged.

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
cargo test --locked --offline -j 2 --release -p alife_world --lib -- guided_evolution_r86_mutation_cohort --ignored --test-threads=1 --nocapture
cargo check --locked --offline -j 2 -p alife_game_app --features foundation-training --bin generational_survivor_eval
```

The [locus tests](../../crates/alife_core/src/evolutionary_genetics/prenatal/tests.rs) include forced damage, masked alleles, small positive rates, partial credit and a stale record. All eight passed. With the legal fast-weight minimum set to −0.001 on both copies of parents 117 and 331, the first ordinary cross to exclude zero was conception seed 40. This deliberately sensitive fixture establishes that ordinary mutation can trigger the mechanism. It does not estimate its frequency in R86.

The [world tests](../../crates/alife_world/src/headless/gestation/tests.rs) advance real gestation and delivery clocks after starting the four seed-53047 founders as adults and calling the shared conception path. These fixtures bypass mate search and the fertility trial. A separate genetic cross disables fresh mutations to isolate transmission of a novel predictor setting.

The control cohort uses 1,024 conceptions per pairing in seed order 1 through 4,096. The first two blocks pair Hearthkin and Bramblekin within each line. The last two cross the lines in each direction. All use the inherited ordinary mutation and crossover settings and the full newborn foundation binder. The timed section isolates the 600 scheduling calls and any triggered checks for each pregnancy. These controls have no world ticks, active brains or survival scores. The separate lifecycle tests cover world ticks, laying, live birth, incubation and hatching.

## Construction results on Windows

The release control on base `ec60b8cff2a1` with these changes recorded 56,578 substitutions across 4,096 children. Of those, 5,396 were continuous brain substitutions. Every child expressed successfully and preserved the weight bits at all 32,768 trained addresses and the inherited wiring. No new setting was removed. The on-disk founder files were read only.

| Counted event | Observations |
|---|---:|
| Pregnancies with a monitored substitution | 2,378 |
| Motor checks | 15 |
| Waking credit checks | 1,606 |
| Learning and recall checks | 774 |
| Sleep checks | 611 |
| Opportunities skipped before expression | 13,378 |
| Repaired circuits, reverted alleles, inconclusive checks | 0, 0, 0 |

The first measurement on a shared Core i7-3770K took 2,387.34 s including reproduction, binding and assertions. The 2,457,600 scheduling calls took 21.38 ms in total. Per pregnancy the median was 4.9 µs, the 95th percentile 7.7 µs, the 99th percentile 9.8 µs and the maximum 380.8 µs. These are wall times under concurrent builds. They exclude renderer, simulation and gameplay neural work. No timing or aggregate count is a threshold for changing an allele.

These counts show selectivity under existing mutation limits. They cannot establish that each change helps, that no harmful change escaped, or that these offspring would acquire skills, survive or reproduce on the Island. Before changing the default, compare matched runs with observations of learning as well as survival and reproduction. A cohort with no interventions provides no estimate of benefit from repairs.
