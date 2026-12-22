# Standard2048 brain gene expression

An inherited setting passes this audit when a deliberate change affects the process it is meant to control. A changed hash or a different number in a save is insufficient. A working allele can still be harmful, neutral in one environment, or useful only with another allele. This audit assigns no mutation permissions.

## Scope

The subject is the R83 foundation with 2,048 neurons, 32,768 inherited weights, 512 dendritic branches and 12 additional sparse edges. The tests copy the original weights into fresh lives. They never train or edit the source checkpoint. Each room in the chemistry experiment starts with the same saved adult. Paired trials change initial chemical levels and leave the brain and biochemical genes alone. A separate test on fresh lives checks coverage as the sensitivity allele changes. Within each pair the genome, weights, age and scene are identical.

The [survival benchmark](n2048-survival.md) measures outcomes under specified conditions. These diagnostics measure the mechanisms that can produce those outcomes. Neither a neural response nor a high public score establishes the survival of a mutated population.

## R83 survival and preservation check

The [measurement record](n2048-r83-expression-results.json) compares commit `366f340e` with `2afb0a7e`, the first expression repair. It identifies the binaries, input checkpoint, driver, test executable and individual reports by digest. We used the same R83 checkpoint in both builds. Its SHA-256 remained `1871203b747df2f4fe891c55c27fbf51d87dbb3f13afd50768e14440f98011d4`.

**The expression checks passed. The first repair did not fully preserve the baseline.** In the 116 public room trials, the control succeeded on the U-shaped detour at seed 53047, left orientation. The repaired build missed it. The same miss occurred in an earlier run without foreground gameplay. All other scored room observations matched. This difference cost 0.25 points. The maze, seeds, observation horizon and grading rules were unchanged.

The [paired memory limit tests](n2048-r83-concept-control.md) reproduced the original detour exactly when the repaired evaluator used the old limits of 32 active concepts and 32 unresolved questions. Restoring only the concept limit left the miss in place. The production evaluator keeps the inherited limits of 16 and 4 and bills the work performed. These tests explain the room difference. They did not measure the effect of these limits on Island reproduction.

| Evaluator | Public score | Reflexes | Transfer | Island |
|---|---:|---:|---:|---:|
| Control | 85.00 | 25 | 15 | 45 |
| First repair | 84.75 | 25 | 14.75 | 45 |

Each Island started with four juveniles, 476 edible items and natural regrowth. Each ran 18,000 ticks with normal lifetime learning, no assisted supplies, no mutation and no hatch-limit override. Room tests fixed GPU time pressure at zero while retaining biochemical costs. Island used live GPU timing. We ran the public suites serially at below-normal priority while allowing gameplay on the same computer. The instantaneous load could differ. These are paired public observations, with no private qualification or selection claim.

| Evaluator | Island seed | Highest generation | Living at end | Starved | Meals | Food left | Regrown |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 21419 | 6 | 11 | 2 | 140 | 385 | 49 |
| First repair | 21419 | 5 | 15 | 0 | 180 | 359 | 63 |
| Control | 53047 | 3 | 6 | 0 | 95 | 424 | 43 |
| First repair | 53047 | 2 | 3 | 2 | 57 | 446 | 27 |

On seed 53047 each build produced only one second-generation child. The [scoring rules](../../scripts/n2048_scoring.py) require at least two. That prerequisite also governs credit for the next generation of adults and grandchildren, even though the control produced a grandchild. Both builds lost 15 Island points. No creature showed reproductive drive before puberty.

The two founders that starved on the repaired seed 53047 had each eaten twice. One had accessible food on 699 of 8,421 hungry ticks and the other on 995 of 8,506. The evaluator counts a held food item or an unclaimed edible item within five units along a clear segment. The remaining 446 items rule out island-wide depletion at the end. The counts leave open whether specific deaths came from navigation, competition, failing to act on a local opportunity or a combination.

On an earlier unshared run of the same repaired binary, seed 21419 also reached generation five but ended with nine alive, three starvation deaths and 404 edible items. We retained the extra result separately and excluded it from the paired score. A single Island cannot establish the effect of a gene. A separate earlier evaluator pair scored 99.99 on this checkpoint and reached generations six and three. We recorded the binary hashes separately. The 99.99 score is the public ceiling and does not establish deployment readiness.

### What the earlier 99.99 measured

R83 earned the public maximum on three T4 repeats with mutations disabled. Each repeat used the same two public seeds, four juvenile founders per Island, natural supplies and 18,000 ticks. All six populations reproduced and survived to the end. The score measures performance across skills. Individual creatures can die in a run that earns every available point.

| T4 repeat | Score out of 100 | Highest generation on 21419 | Highest generation on 53047 | Living at end on 21419 / 53047 |
|---|---:|---:|---:|---:|
| v1 | 99.99 | 6 | 6 | 16 / 18 |
| v2 | 99.99 | 5 | 7 | 12 / 17 |
| v3 | 99.99 | 7 | 4 | 14 / 14 |

These runs used room revision 3 and Island `nursery-grove-v4`. The local comparison above used room revision 4 and Island `nursery-grove-v5`. The hardware and binaries also differed. Use the matched local control to measure the local repair difference. The historical scores demonstrate multigenerational survival on those two worlds only. Qualification on fresh worlds and mutation viability require separate evidence.

The lab's `source/R83/comparison.json` (SHA-256 `34db289d36d802b7312e545e3837064276413f7d864fb7886e30ac923a73a1df`) records the selected checkpoint and the hashes of all 15 matching reports under `runs/R83-family/t4/headway/{v1,v2,v3}`. Each repeat has one score, two room reports and two Island reports.

## Local expression results

We tested R83 on an NVIDIA GeForce RTX 3050 using Vulkan. All 52 edits changed their intended construction measurement while preserving all 32,768 inherited weight values and source indices. Matched trials covered 44 settings. Two of these tested the expected absence of an effect on a trained brain when changing a procedural weight prior. The other eight settings required a longer history, a different sensor profile, structural replay or a sleep pressure test. We also checked 19 changes to inherited circuits, including the scratchpad, prediction, inner speech, dendritic work and sparse connections.

| Mechanism | Observation under a matched stimulus |
|---|---|
| Attention | Increasing capacity from one to four produced four selected targets. |
| Memory | After 513 distinct experiences, four inherited bank sizes retained 4, 16, 256 and 512 records respectively. Each retained its count through compaction and reload. |
| Prediction | Capacity 16 supplied 13 forecast targets and eight nonzero forecasts. Capacity 32 supplied 29 targets and 11 nonzero forecasts. Holding capacity fixed and increasing the predictor rate from 0.01 to 0.10 reduced the mean absolute error after one observation from 0.3100 to 0.2818. |
| Dendrites | A request for 768 branches added 256 to the 512 inherited branches. Under the same stimulus the number of active branches counted toward work rose from 305 to 316. Five neurons changed. |
| Learning | Doubling the base rate from 0.01 to 0.02 increased the sum of absolute fast weights after one matched outcome from 0.00567 to 0.01126. The credit signals were identical. |
| Regional allocation | Expanding perception, association or working context separately recruited 16 sites and added 32 sparse connections per experiment. The changed activity reached 249, 246 and 197 cells respectively. Contraction also changed activity for all three regions. |
| Density | Adding 192 pairs changed 341 cells. Withdrawing 192 changed 312. The inactive connections stayed out of both waking and sleep updates. |
| Inherited reflexes | With each drive at 0.98, the largest founder advantage over a zero-gain control was 1.65 for rest under fatigue, 1.12 for approach under hunger and 3.07 for avoidance under pain. Each comparison used the same action and target. |

The original 24,576 recurrent connections, 512 dendritic branches and 12 extra edges were counted across all nine regions. The reserve already had activity before recruitment. Recruitment gives existing cells new connections and a regional role. It does not imply that these cells were previously empty. The controls preserve all original addresses. The three regions without incoming recurrent pairs still receive direct input.

All 32 crossed offspring passed serialization and construction. Twenty-seven had recorded changes on the brain chromosome. All ten combinations of regional extremes and one through five motor heads admitted 4,096 branches. A separate two-creature test combined seven changes. After four ticks the creatures had 25,312 and 25,016 nonzero fast weights. Both restored the same weights, memory, inherited wiring and next selected action.

### How much chemistry reaches the brain

The saved R83 adult saw 16 scenes spanning two seeds, two orientations and four contexts. Of 20 named inputs, 17 changed neural activity, 13 changed the score of a matched action, five changed the first choice and 11 changed at least one choice over six steps. At low and middle fatigue the first choice was rest in zero scenes. At high fatigue it was rest in all 16.

Against the earlier executable, all 1,072 six-step trials matched on selected actions, targets and motor choices. Exactly 712 also matched on all 2,048 activation values across all six steps. Of the 360 different neural traces, 194 were in heat, 101 in the neutral scene, 41 in the sham and 24 in the food scene. Any bit difference counts here. These numbers do not measure its magnitude. GPU pressure was fixed at zero in both sets. The reference ran before sharing and the repaired comparison during sharing. The older executable did not expose pre-action chemistry, so attribution uses the repaired executable's verified readback.

The fresh founder directly encoded 15 of the 20 named channels. Acetylcholine and sleep pressure also changed neural activity through modulation. The learning modulator, developmental hormone and praise had no measurable neural or fast-weight effect in the fresh founder probe. The extension input is reported separately and the reserved slot is excluded.

Changing just the brain receptor sensitivity to 1.0 exposed all 20 named channels. Every one changed neural activity and the waking update between low and high doses. The sum of absolute fast-weight differences for each of the three newly responsive signals was only about 0.0000015. None changed the first choice. In this single scene loneliness was the only dose change to alter the first action in either the fresh founder or the sensitive brain. Repeating the experiment with both sensitivity and body acuity at maximum preserved the 20 neural responses but produced no first-choice changes. All three variants suppressed reproductive drive before puberty.

These are paired responses within each genotype. Receptor sensitivity also changes how the brain samples outside stimuli, so comparing the two genotypes directly cannot isolate a chemical effect. A breeder can now test all the inputs. Consistent differences in behavior, including whether a response is helpful, still need to be measured across situations and lifetimes.

## What passes from one generation to the next

1. [Brain chromosomes](../../crates/alife_core/src/evolutionary_genetics.rs) carry the two inherited copies. Numeric architecture and learning settings recombine at stable positions. Motor layouts and named decoder policies stay intact. The optional recall gain and storage limit have their own positions. Parents without those extensions consume no extra random draws for them.
2. A fresh Standard2048 life expresses a [brain genome](../../crates/alife_core/src/genome.rs). The available motor area and the branch count of the inherited template constrain the expressed size. The original requested width and branch capacity survive in the DNA. A crossed pair of inverted fast-weight limits is ordered during inheritance. A legal narrow interval survives intact. The mutation record reports the value that was stored.
3. [Compiler inputs](../../crates/alife_core/src/phenotype/inputs.rs) and the [compiled plan](../../crates/alife_core/src/phenotype/record.rs) include effective allocation and inherited wiring in the identity. Missing legacy extensions do not add digest bytes. Rebinding a deliberately edited newborn requires matching foundation coordinates. A live brain keeps its acquired state and its original identity.
4. The [birth constructor](../../crates/alife_gpu_backend/src/closed_loop_v11/inherited.rs) uses the same template in normal admission and the cohort evaluator. It builds extra branches and regional wiring once. A saved live topology is restored directly. Inheriting the original template prevents a descendant from growing the same extra wiring twice. The template contains no eligibility history, acquired weight banks, episodic memories, predictor rows, scratchpad contents or lifetime structural edits.
5. The [checkpoint importer](../../crates/alife_game_app/src/generational_survivor.rs) uses both copies of a donor's brain chromosome when its expressed genome matches the compiler inputs. When only compiler inputs survive, the importer reconstructs equivalent settings where possible. For a six-channel sensor layout it intersects the gain ranges consistent with the rounded counts, then checks the result by forward expression. The two original alleles cannot be recovered from their mean. A bare weight file does not carry a donor genome or the extra wiring. For a legacy promoted checkpoint like R83, the archived branch set, neural configuration and sparse edges serve as the initial template. Contemporary descendants use their stored birth template. When the founder specifies procedural construction without an inherited template, the importer rebuilds it from the genes.

## Inventory

The numbers are positions within the brain chromosome. Positions 8–63 are unassigned. Named policies have no independent numeric mutation position. “Partial” describes a working mechanism whose inherited setting previously failed to control all relevant paths. “Reserved” marks a deliberate identity or interface constraint. The table separates those cases from dropped inputs and arbitrary limits.

| Position and gene | Original state | What the expressed value controls and how to check it |
|---|---|---|
| 0, brain class | Reserved | An N2048 genome must fit its foundation, sensor layout and language addresses. Incompatible parents are rejected. |
| 1, sensory lobe ratio | Disconnected on N2048 | Recruit perceptual relay sites or withdraw native outputs. Inspect incoming and outgoing pairs and active units. |
| 2, association lobe ratio | Disconnected on N2048 | Same test for multimodal association. |
| 3, working memory ratio | Disconnected on N2048 | Same test for executive context. This allocation is separate from episode count. |
| 4, connectivity density | Disconnected on N2048 | Add distinct pairs or turn off existing recurrent connections. Check the uploaded mask, active units and weight changes. |
| 5, plasticity | Partial | Controls recurrent learning scales and alpha. An explicit zero disables the corresponding plasticity instead of falling through to default learning. |
| 6, receptor sensitivity | Partial | Varies receptor counts with sensory acuity. All 16 ancestral internal addresses remain present on fresh N2048 lives, including the reserved position. At maximum sensitivity the brain can address all 22 positions even with low body acuity. The reserved drive remains inactive. The last position is an extension. |
| 7, genetic weight variation | Functional for procedural births | Changes the prior seed and generated weights. A trained, addressed foundation supplies its own weights. The legacy wire name is genetic_weight_bias. |
| 64, attention capacity | Partial | Select 1–4 foci on N2048. Use ranked foci for candidate slots and average their novelty. Contact has priority. A sparse scene or the available action slots can limit the result. |
| 65, active concept limit | Disconnected | Select up to 32 stored concepts by salience times confidence. Only the active subset supplies context. |
| 66, active gap limit | Disconnected | Select up to 32 open gaps by salience or curiosity. Neither limit deletes long-term records. |
| 67, predictor capacity | Partial | Bound the number of successor errors learned on each observation. Above 16, additional measured body signals and second moments become forecast targets. At 32 the current observation supplies 29 dimensions. At the ancestral 16 it supplies 13. The GPU and CPU share the [decoder projection](../../crates/alife_core/src/cognitive_context.rs). The first 13 predictions keep their trained addresses. Prediction error, replay and optional second-step estimates use all dimensions. |
| 68, motor head count | Restricted by layout | Enable up to four factorized channels on V1, or five on the orientation layouts. Mixed parents retain a valid layout. |
| 69, motor head width | Disconnected | Wider heads add a predictive input and a lateral readout per extra site. Narrower heads retire incoming projections at connected planning sites. The 224 planning sites are shared across active heads. |
| 70, dendritic branch capacity | Restricted | A birth retains all inherited branches and grows paired inputs to the requested capacity, up to 4,096 branches and 16 per neuron. Check branch evaluation and downstream activity. |
| 71, structural candidate budget | Restricted | Replay considers up to 256 proposals. Forming a pair takes two eligible observations. Budgets within the full capture window of 64 use adjacent observations. Higher budgets can also consider more distant pairs. The retained regional shortlist has eight slots. |
| 72, structural edit budget | Functional | Limit accepted structural changes to 1–4 per phase, subject to evidence and available space. |
| 73, predictor learning rate | Partial | Changes the successor update. Zero keeps prediction active and learning off. |
| 74, sleep trigger threshold | Partial | Sets the architecture contribution to sleep pressure. A biological deviation from the founder setpoint is applied separately. |
| 75, sleep replay rate | Disconnected | Scale replay after age and connection limits. Compare post-sleep fast weights with the same waking experience. |
| 76, sleep consolidation rate | Disconnected | Scale transfer to lifetime weights. Zero permits sleep without transfer. |
| 77, attention learning rate | Disconnected | Scale learning on perceptual routes. |
| 78, concept learning rate | Disconnected | Scale learning on association routes. |
| 79, motor learning rate | Disconnected | Scale action-planning inputs and decoder learning. |
| 80, structural learning rate | Disconnected | Scale the strength of structural evidence. At zero, no proposals are produced. |
| 81, eligibility decay | Functional | Retention of prior eligibility across decisions. The elapsed time between decision and outcome also discounts the first decision. |
| 82, base learning rate | Functional | Change in fast weights after an otherwise matched waking outcome. |
| 83, normalization rate | Functional | Homeostatic weight adjustment. A disabled learning route stays disabled. |
| 84, learning replay rate | Functional | Sets the connection-level replay rate before the architecture gain. |
| 85–86, fast minimum and maximum | Restricted | Clamp fast weights separately at each bound. Preserve narrow legal intervals. |
| 87, sleep staging rate | Restricted | Baseline fraction transferred to lifetime weights. Zero is representable. |
| 88, sleep weight limit | Functional | Clamp the magnitude of lifetime weights during consolidation. |
| 89, sleep fast decay rate | Functional | Retain a fraction of the fast bank after sleep. |
| 90–97, eight receptor weights | Functional | Project each independent input into learning credit. In order these are prediction residual, pain, homeostatic improvement, frustration, novelty, social consequence, appetitive signal and aversive signal. |
| 98, memory candidate bound | Incorrect mutation position | Limits recalled evidence applied to a candidate. An explicit value no longer shifts the learning positions. |
| 99, episodic capacity | Previously fixed | Separate storage allele. Fresh banks default to 256, support 4–1,000,000 entries and retain their configured size on restore. Retrieval still selects four. Sleep checks the bank capacity before replay and compacts distinct records against that capacity. |
| Procedural distance gain | Functional for procedural births | Changes generated distance readouts. The trained asset remains authoritative in R83. |
| Motor layouts V2 and V3 | Partial at crossover | Independent orientation and [grounded orientation](../architecture/Grounded_Orientation_Repertoire_V3.md) can have different repertoires. Both support five channels. The new look and gaze opportunities in V3 apply to the object-slot profile. R83 uses terrain vision. |
| Grip proprioception V5 | Functional | [Grip sensing](../architecture/Grip_Proprioception_V5.md) enables the held-object scan on the object-slot profile. R83 terrain vision already populates this tactile address. The extra scan stays off in that profile. The gene can coexist with a memory bound and a selected motor layout. |
| Action candidate credit profile | Functional | Changes which decoder connections receive signed consequences. Check actual assignments, since the set of receptor types can stay unchanged. |
| Decoder lifetime rate policy | Functional | Sets scales for named decoder heads and action families. Check the assigned rate for the affected head. |
| Predisposition 1, reflex strength | Partial at import | Changes the innate action score. Probe rest under fatigue. |
| Predisposition 2, food attraction | Partial at import | Test ingest with an explicit food cue and approach under high hunger in the live scene. |
| Predisposition 3, hazard aversion | Partial at import | Probe avoidance under pain with negative evidence. This locus also affects the body's fear response. |
| Foundation weights, sensor address seed and V11 wiring | Partial at admission | Preserve all weight coordinates and the fixed sensory frame. Pass the initial wiring through ordinary birth, including births outside the evaluator. |

## Fields in the compiled brain genome

The [brain genome](../../crates/alife_core/src/genome.rs) also has fields that can change a serialized identity without changing this animal's behavior. They are easy to mistake for additional mutation targets. This is how the Standard2048 construction path uses them.

| Field group | Status and reader |
|---|---|
| Schema, ID, parents, lineage, class and seeds | Identity and construction inputs. A genetic prior seed influences procedural weights. A sensor layout seed fixes the addresses for sensation and language. Species and identity seeds supply construction provenance. The mutation, crossover and development seeds in this record are not separate tuning controls for the birth process. |
| Lobe ratios, macro connection masks, density priors and route limits | Fixed foundation contract. The [topology compiler](../../crates/alife_core/src/phenotype/topology_compile.rs) verifies the expected route set, shares and 24,576 recurrent coordinates. Editing these to simulate a regional mutation can make the input invalid. Allocation and the sparse connections carry the functional changes. |
| Alpha and plasticity masks | Derived from plasticity. The topology compiler resolves alpha for each pair. The [learning compiler](../../crates/alife_core/src/phenotype/learning.rs) assigns rates and receptor profiles. Masks and overrides for lobes, projections, tiles and individual synapses are compiler inputs with no separate position on the creature's chromosome. |
| Sensor layout and motor affordances | The [input and output compiler](../../crates/alife_core/src/phenotype/io_compile.rs) reads the sensor assignments. The generic motor affordance list describes a growing animal. N2048 uses its trained decoder with 3,072 action, 1,024 speech and 4,096 memory weights. Editing an affordance's unit count does not resize this decoder. Layout, head count and width have separate tests. |
| Developmental schedule | Derived from the development chromosome. Age and the actual critical periods control the developmental gains. A fully addressed newborn brain is still a juvenile. |
| Mutation rates and crossover | Derived summaries. [Reproduction](../../crates/alife_core/src/evolutionary_genetics.rs) reads the parents' reproduction chromosomes for continuous and discrete rates, maximum change, crossover probability and segment limit. Editing the summary in a compiled brain is ineffective. No per-gene permissions were assigned here. |
| Inheritance flags | Reserved and off in ordinary births. The flags for inherited familiarity, culture, acquired weights and lifetime consolidation are validated and included in the construction identity. They do not cause a child to receive the parent's personal memories or learned banks. |

## Related inputs and boundaries

* Body sensory acuity and brain receptor sensitivity jointly determine external receptor counts. The importer takes sensory acuity from the donor when available. Acuity and sensitivity can compensate for one another, so equal layouts need not imply equal genes.
* The other predispositions have separate jobs. Starter vocabulary supplies recognizable token identities in the world. Social attention scales contact signals. Novelty bias affects baseline curiosity. These are outside the brain chromosome. The audit leaves these systems and the biochemical inheritance rules in place.
* The development chromosome schedules maturation, puberty, sensor and motor availability, biochemical expression, critical periods and migration readiness. Fixed-address brains are constructed at their full address width. Actual age determines learning during critical periods. An early reproductive stimulus must remain ineffective before puberty.
* Sensor and language seeds, projection identities, motor families and decoder coordinates constrain the meaning of a trained weight. The compiler checks these during construction. It does not independently mutate each compiled index, the genome identifiers or the generated masks.
* The wiring template is linked. The brain does not inherit learned fast weights, lifetime weights or a parent's temporary memory. A checkpoint of the same living animal restores those banks separately. Changing the number of branches inside a saved personal brain is outside this birth experiment.

## Interpreting regional expression

The address map stays fixed so an inherited weight continues to refer to its trained pair. [Allocation](../../crates/alife_core/src/phenotype/allocation.rs) changes which recurrent paths transmit and which reserve sites relay signals. It leaves the number of neurons and the boundaries of the saved lobes unchanged. The compiler selects cells across tiles by their connections, without using the value of any weight. This prevents a reduction in width from retiring only unused cells. The live GPU, CPU replay and offline GPU replay omit the withdrawn connections. Their trained coordinates remain available to descendants.

The two original founder values define a neutral interval for each regional trait. The intervals are 0.20–0.23 for perception, 0.26–0.30 for association, 0.10–0.13 for executive context and 0.45–0.52 for density. This preserves the original allocation when ancestral values segregate without mutation. Each homolog contributes its normalized excess beyond the interval. The combined effect rounds outward to a whole site or connection. Equal and opposite contributions can cancel. Log the realized changes before counting distinct experimental conditions.

Each of the first three traits can recruit or release up to 16 sites. The three pools start at 1952, 1968 and 1984. They leave the semantic summary area at 2016–2047 alone. Density can change up to 192 pairs. These implementation ranges say nothing about safe mutation sizes. Regional connections, inherited edges and wider motor heads share 1,024 slots. The original R83 template uses 12. Even the largest simultaneous expansions fit in the remaining space. With a larger custom template, inherited connections take precedence. When the remaining slots cannot fit every request, expression scales additions in proportion to their connection costs and assigns leftover slots in whole units. The requested values remain in the DNA. Negative density uses no new slots. An invalid input template still fails validation. Keep admission errors separate from deaths in any future screen.

Regional rates are relative to the canonical architecture, so the ancestral multiplier is one. On shared routes the order is action-planning destination, perceptual input or output, then association input or output. Rate zero and disabled synapses are tested separately. The GPU runs gameplay cognition. The opt-in CPU evaluator uses the same inherited construction and learning settings.

## Inherited wiring and conditional behavior

These [neural configuration fields](../../crates/alife_core/src/dendritic.rs) travel together in the birth template. They can be edited deliberately. They do not each have a random mutation position. The GPU diagnostic holds its stimulus fixed, repeats the control and changes one setting at a time. To exercise otherwise quiet gates it supplies ordinary audible tokens and a controlled set of dendritic inputs. It seeds the scratchpad after checking fresh admission. The measurements describe how the circuit works when active. They do not measure how often an unmodified creature uses it.

| Setting | What to observe |
|---|---|
| Dendritic target, threshold, input references, input weights and output gain | A branch sums weighted presynaptic activity, applies a bounded response to positive excess above the threshold and delivers it to the target. Check a failed and a successful conjunction and change the output gain. |
| Sparse source, target and weight | Extra neural input between the specified addresses. The route field is a provenance tag. |
| Gated-only dendritic ATP | Only branches with positive excess and their inputs count toward the work charge. Changing billing alone must leave activations identical. CPU collection now charges actual gated work. |
| Maximum ponder microsteps | Pain, a heard cue, blocked movement or fear can request extra recurrent steps. The activity policy limits the request when resources are scarce. CPU and GPU use the same cues. |
| Conflict margin, consequence rollout switch and gain | After the first scores are available, the optional circuit revisits the two leaders when their gap is smaller than the margin. Zero preserves unconditional rollout. A positive margin requires two candidates. This threshold had no reader. R83 ships with this circuit disabled. |
| Silent inner speech switch and gain | Social activity influences executive queries between the first and last microsteps. This can happen without audible narration. |
| Scratchpad switch, decay, write gain, read gain, write gate address and reset gate address | Read back the GPU memory after the decision. Compare storage, decay and reset separately from the readout into working context. |
| Semantic role summary switch and gain | A cue containing a token outside the starter vocabulary can affect the 32 summary cells. Starter-only speech leaves this circuit silent. |
| Lexical mirror switch and gain | Strong vocal activation affects the internal query and readout. |

The [GPU replay implementation](../../crates/alife_training/shaders/foundation_train.wgsl) stores the two candidate indices before reconsideration and the derivatives of the predicted effects. Its backward pass uses the same pair even if the ordering changes. The test perturbs an incoming weight in an isolated calculation and compares the observed change with the calculated derivative. No optimizer update is needed.

## How to read the measurements

* **Counts and responses.** Each entry in `construction.checks` records one requested value and the measurements before and after expression. The regional ratios, density and motor width use the number of sparse connections. Receptor sensitivity uses the number of compiled encoder assignments. The eight learning receptors use their responses when the chosen input alone is one.
* **Location.** `regional_control` maps the nine regions by their trained coordinates. For each edit, `regional_observations` contains only the fields that changed. Values replace the corresponding control fields. A relay used for perception still occupies a reserve address. The count of functional sites credits perception, while the count of changed activations credits the reserve. Recurrent counts exclude disabled pairs. Each dendritic input is counted at its source and the branch at its destination.
* **One decision.** `gpu_differences` uses the same convention. An L1 difference is the sum of absolute changes across the relevant vector. A null logit comparison means the candidates differed. Each `observation_only` entry describes a condition in which the test makes no causal claim. For example, increasing a weight limit when no weight reaches the old limit is inconclusive. The narrower limit, marked `.low`, tests actual clipping. A second memory condition supplies a matched episode. The urgent conditions use matched high drives. The grip and sleep trigger checks use their own sensors and controller.
* **Learning signals.** A receptor divides its weighted sum by the sum of absolute weights. Even a silent input can change that denominator. For each of the eight receptor genes, `sign_control` compares +1.5 with −1.5. The scale stays fixed. The test applies eight separate unit inputs to the profile assigned in the GPU upload, then runs the same real outcome on both brains. Only the chosen coordinate should reverse on the unit inputs. In the physical trial a zero signal should leave the waking update unchanged.
* **Capacity over time.** The [memory test](../../crates/alife_core/tests/suite/candidate_memory_retrieval.rs) feeds 513 distinct experiences to each of four offspring. It checks retained counts before and after compaction and reload. The [concept and gap test](../../crates/alife_core/tests/suite/topological_map.rs) restricts access to a populated map and checks that the stored knowledge survives. The [replay test](../../crates/alife_gpu_backend/tests/cpu_contracts/expression.rs) varies the number of eligible observations, rate and edit budget, then counts accepted edges.
* **Chemical responses.** Counts for a saved adult use the high and low initial levels in 16 scenes. A response above 0.000001 in one scene is sufficient to count a channel. The fresh lives use a separate high and low pair per channel and genotype. The tests track selected actions, targets and motor selections. These probes can detect a response without establishing that it improves survival.

## Saving acquired state

Wiring and learned state have different lifetimes. The matrix used for short-term associative memory starts blank at birth. The [device checkpoint reader](../../crates/alife_gpu_backend/src/closed_loop_buffers/bucket.rs) originally copied only the plan and weights during individual topology capture. Its readback of the matrix therefore returned zeros. Bulk saves could instead keep the initial host copy. During restore, remapping live synapses could overwrite the requested matrix with the old resident's memory.

The individual, population and offline capture paths now read the 256 persistent values from the corresponding GPU transaction. The following 16 temporary values belong to a single tick. They can be nonzero and are excluded from the matrix. Restoring replaces the matrix. Changing branches or growing a connection preserves it. Compact sleep journals bind the published state by asset digest and dispatch generation while checking the resident's original topology for changes. The [GPU regression test](../../crates/alife_gpu_backend/tests/gpu_contracts/v11_training.rs) queues a population capture, rewires the brain and clears the matrix before collecting the snapshot. It checks the original values after restore. Previously lost values cannot be reconstructed from a save that contains zeros.

## Running the checks locally

The workspace run passed 593 tests with five skipped. The feature-enabled release library passed 94 tests with both the physical adapter and a software Vulkan adapter available. The two explicit software fixtures used SwiftShader. The five opt-in R83 tests ran separately. All five passed. Only physical RTX 3050 results are used for the behavior measurements. The additional GPU contracts, application integration tests, CPU and GPU replay checks and Python probe tests also passed.

Use a disposable output directory and the original checkpoint. The five ignored R83 tests require a local checkpoint. The four selected by `r83_gpu_expression` require a physical GPU. Keep the source read-only and serialize local GPU work.

~~~powershell
$env:ALIFE_EXPRESSION_CHECKPOINT = $brain
$env:ALIFE_EXPRESSION_REPORT = (New-Item -ItemType Directory -Path "target/expression-results" -ErrorAction Stop).FullName
$env:ALIFE_NO_AUDIO = "1"
$env:ALIFE_SLM_PRIOR = "off"
$env:ALIFE_SLM_PRIOR_BACKEND = "off"
$env:ALIFE_WORKBENCH_DISABLE_SLM = "1"
cargo test --locked -p alife_core -p alife_world -p alife_gpu_backend --features "alife_gpu_backend/gpu-tests,alife_gpu_backend/hot-weight-workbench" --lib --test integration --test cpu_contracts expression_
cargo test --locked --release -p alife_game_app --features "gpu-tests,hot-weight-workbench,cpu-training" --lib r83_birth_expression -- --ignored --nocapture --test-threads=1
cargo test --locked --release -p alife_game_app --features "gpu-tests,hot-weight-workbench,cpu-training" --lib r83_gpu_expression -- --ignored --nocapture --test-threads=1
cargo test --locked -p alife_gpu_backend --features "gpu-tests,hot-weight-workbench" --test gpu_contracts -- --include-ignored --test-threads=1
cargo test --locked -p alife_game_app --features "gpu-tests,hot-weight-workbench,cpu-training" --test gpu_integration -- --test-threads=1
cargo test --locked -p alife_training --features "cpu-backend,gpu-tests" --lib --test cpu_suite -- --test-threads=1
python -B -m unittest discover -s scripts -p "test_n2048*.py"
cargo build --locked --release -p alife_game_app --features hot-weight-workbench --bin hot_weight_workbench --bin generational_survivor_eval
python -B scripts/n2048_chemical_expression.py target/release/hot_weight_workbench.exe "$brain" "$env:ALIFE_EXPRESSION_REPORT/chemistry.json"
~~~

The [birth test](../../crates/alife_game_app/src/generational_survivor/expression.rs) changes one locus or named option at a time. It checks the original weight bits and source indices, ten combinations of regional and motor extremes, a deliberately mismatched set of parental limits and 32 serialized offspring. Sixteen use ordinary parental alleles and sixteen exercise crossover between different layouts. These are deterministic compatibility tests. They are too small and too selected to estimate evolutionary viability. The [hardware test](../../crates/alife_game_app/src/generational_survivor/expression/hardware.rs) uses a real observation, action, physical outcome, learning and a controlled sleep cycle. Deliberate sleep staging tests the transfer machinery independently of the decision to sleep. A second condition supplies an identical previously consolidated episode to each brain. The memory bound and signed credit checks need this evidence. The empty bank results remain separate. Innate salience is also checked with high fatigue, hunger or pain. The save test combines seven settings in two newly admitted creatures, checks learned weights and stored memories after reload, and compares the next decisions.

The [chemical probe](../../scripts/n2048_chemical_expression.py) uses both public seeds, both orientations and four contexts. In every context it compares three doses per channel plus independent repeated controls. It checks the input received before the first action. Later differences can include feedback from the world. A changed output ranking, a changed action, and an appropriate response are different observations. Use the matched physical tasks in the survival suite for the last of these. The reserved drive slot is excluded. Reproductive probes use a post-puberty subject.

To compare a previous executable that lacks chemical readback, set `$previous` to its workbench path and run both commands from the current checkout. The older executable supplies behavior only. The comparison checks the initial requests, checkpoint identity, GPU, driver, horizon and trial keys, then compares full six-step sequences of choices and neural activations. It lists any differences by trial.

~~~powershell
$results = $env:ALIFE_EXPRESSION_REPORT
python -B scripts/n2048_chemical_expression.py "$previous" "$brain" "$results/before.json" --behavior-only
python -B scripts/n2048_chemical_expression.py target/release/hot_weight_workbench.exe "$brain" "$results/after.json" --reference "$results/before.json"
~~~
