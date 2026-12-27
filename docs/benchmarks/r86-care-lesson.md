# Can a care lesson survive sleep and restart?

## Question

After a caretaker praises bites of one color, does the same R86 creature independently choose the more nourishing food? The useful outcome is an executed bite of the safe object. A changed weight, a spoken word, a selected command that failed, or a save that loads successfully cannot establish this behavior on its own.

Look for more safe bites than in matched silent, cue-only and unpaired controls, and a shift toward the opposite color when the caretaker teaches the opposite rule. Inspect both safety assignments, both presentation sides and both food varieties. Count unrelated meals and failures to bite.

## Experiment

The [driver](../../scripts/run_r86_care_lesson.py) runs an ignored [physical GPU test](../../crates/alife_game_app/src/gpu_live_runtime/care_lesson.rs) in two subprocesses per arm. The driver writes the entire schedule before launch. It derives public lesson seeds from the cohort name and row, checks uniqueness, and uses fresh output directories. This assay does not use qualification rooms, blind manifests or a tournament score.

1. Start a canonical New Game on the Island with one certified Standard2048 R86 founder, ordinary age death, terrain vision, GPU cognition and empty acquired weight banks. Match the initial world, organism, phenotype and neural checkpoint across all arms for each seed. Each arm runs a separate life from this common start.
2. Move food, balls, tokens and activity toys within 12 metres of the nursery to a perimeter 16 to 20 metres away, once before teaching. Keep the terrain and landmarks intact. Leave the creature free to move. Offer one Sunberry tasting portion (0.002 nutrition, zero damage) at 0.48 metres every three ticks for 16 presentations. The caregiver alternates presentation sides and reverses the color order every four presentations. Except in the silent arm, the player says *eat food* through spatial hearing. Feedback is available only after the creature actually bites that trial's item and there is time for the next world tick. Keep missed exposures in the record.
3. Use the ordinary player interaction queue and verify the applied receipt. The lesson praises the subsequently safe color. The reversed arm praises the other color. Unpaired care alternates two praise opportunities with two omissions regardless of color, crossing both feedback conditions with both colors and sides every eight presentations. Cue-only omits feedback. Silent omits both speech and feedback. The optional `--scold` variant gives a correction in place of each omission in the three feedback arms.
4. Allow 24 independent ticks, then request one recovery sleep through the runtime. Record replay before the request and when the GPU admits the batch. Check its digest against the pending request and follow submission, commitment and waking. A structural insertion can change local synapse numbers. Verify the same events, samples and connection identities against the two live plans. Verify nonzero lifetime weights, a cleared replay journal and a sleep-work receipt. Publish a validated GPU save before any test food appears.
5. In the live process, present both colors without player prompts or care. The pair occupies symmetric bearings and has a new shade, angle and distance. Half the eight layouts use SunFigs with different shape and chemistry. Reverse side and creation order across layouts. Assign the safe food 0.70 nutrition and no damage, the bitter food 0.15 nutrition and 0.08 damage. Check that these changes leave pre-action perception identical in disposable world copies.
6. Stop at the first physical consumption within eight ticks. Bind the executed channel and its target to the sealed food transaction, including nutrition and damage. Keep every scheduled trial in the denominator.
7. Exit the first process. Restore the save into a fresh physical GPU runtime in the second process. Verify the world, learner, checkpoint, active banks and sleep state. Repeat the first probe exactly and compare its complete recorded trajectory. Restore the same pre-probe save for each further layout so no earlier test bite can train a later answer. Check the source manifest hash again.

The harness authors food appearance and contents in the world. It never selects a creature action, feeds the answer to the brain, edits a weight or substitutes a speech response. The words are identical for both colors. This is a contingency-learning test, and cannot demonstrate comprehension of a color name.

Use `--quiet-care` in a separate cohort to test ordinary feedback without repeated prompts. It removes player prompts only from the three feedback arms. The matching no-care condition is cue-only in the spoken cohort and silent in the quiet cohort. Report the cohorts separately. Count emitted prompts, actually heard tokens and spontaneous creature calls separately. The learner remains free to vocalize throughout.

### Counting learners and branches

With `--pairs 8`, one full cohort has 16 learner seeds, five separate lives per seed and 80 lives in total. Each life supplies eight branches from one pre-probe state. In `comparisons.json`, `live_and_repeat` counts the live layout once after its exact fresh-process repeat. `restart_transfer` counts seven additional restores. `all_layouts` therefore has 128 observations per arm and 640 per cohort. The 80 repeats verify that a fresh process reproduces the live trajectories. They add no observations. Use the learner as the unit of comparison. No learner experiences eight successive test meals.

The `reversed` arm teaches the opposite rule in a separate life from the same start. The safe test color stays fixed across that learner's five lives. A shift under reversed teaching cannot show that an individual unlearned a rule. Separately, `paired.color_reversals` compares four pairs of branches within each life (contexts 0/1, 2/3, 4/5, 6/7). Each pair swaps colors and their consequences between fixed objects while preserving identity, side, spawn order and initial pose. Choosing one color twice differs from returning to one side twice. A missing offered bite on either branch leaves the pair incomplete.

### Opportunity at the opening and at the bite

The [opportunity audit](../../crates/alife_game_app/src/gpu_live_runtime/care_lesson/opportunity.rs) tries each offered EAT candidate on its own copy of the pre-action world. The scorer checks both lists against the offered IDs and that tick's sealed EAT targets. Missing lists, duplicates, unsupported entries and offered bites outside the movement-conditioned list invalidate the receipt. A genuine empty list is valid. Neither counterfactual changes a live action.

* `stationary_food_ids` tests execution without moving or turning on that tick. `both_at_start` requires both objects in the first stationary window. Seeing two candidates alone is insufficient.
* `available_food_ids` retains the learner's actual locomotion and orientation before manipulation. Movement can add or remove options even on tick one. `both_at_bite` requires an offered meal and both options in this window on the bite tick.
* `paired.legal_options` counts zero, one and two options at the stationary opening, after the first movement and at the terminal tick (first meal or tick eight). Its `offered_bites` subset excludes abstentions and unrelated meals. `transitions` runs from the stationary opening to the movement-conditioned terminal window.

Read `paired.lesson_vs_control` first with every layout, including abstentions, unrelated meals and lives with no instruction received. Narrower counts require identical initial pose and offers, then two stationary opening options in both branches, then two options at both offered bites, then two first-tick choices. Each condition retains the previous ones. Later poses can differ. Even first-tick choices can depend on movement. The journal identifies interrupted arms, which cannot supply inferred choices.

### Comparing actual exposure

Each arm's `pre_sleep_dose` records offered tastes by trial, color, step tick, nutrition and damage, including late bites. It records each heard player token by trial, tick, ID and confidence, and each applied praise or scold by trial, color, kind and receipt tick. A step tick is the pre-action tick. Care applies at the end of the transaction following a timely bite. The receipt identifies delivered care. Matching leaves the learner's physiological response free to differ. Other meals through the 24 quiet ticks retain their tick, target, nutrition and damage. Prompt emission, candidate presence and scheduled praise opportunities alone earn no exposure credit.

In `paired.by_learner`, `dose_vs_control` lists the exact differing ticks for each field. Look up the corresponding events in the two arms' `pre_sleep_dose` histories. A delayed bite appears at both the original and the later tick. Each control's `dose_screen` counts learners with each mismatch, so counts can overlap. The following subsets select whole learner pairs using only pre-sleep observations. Read `all` within each subset before any opportunity or choice restriction.

* Both lives need tastes of both colors during their own offers. Feedback lives also need timely tastes of both colors and at least one positive and one negative opportunity, including withholding.
* `inputs_matched` requires identical ordered taste, heard-token and other-meal histories. This comparison can show the intended absence of care in the matching no-care arm. It allows different feedback.
* `dose_matched` also requires identical applied care histories. Equal praise counts on different trials or ticks fail. With meaningful exposure the reversed and no-care arms necessarily differ from the lesson. Even an unpaired match means the realized reinforcement histories coincided.

Report learners with and without pairs, including zero matches. An empty subset gives no estimate. Training behavior affects exposure, so subset differences are descriptive and cannot establish that feedback caused a choice. A replay match establishes admission of a learning transaction. It cannot assign synaptic credit for an individual meal.

### What counts as sleep

The [body](../../crates/alife_core/src/biochemistry.rs) can report sleeping after a physical recovery dose while the GPU scheduler still reports Awake. The driver records those bouts during teaching and the quiet interval. Natural neural entry checks fatigue, inherited sleep pressure and recovery conditions. There is no minimum number of consecutive physical rests that by itself admits a neural cycle. The [sleep controller](../../crates/alife_core/src/sleep.rs) applies phase durations after admission.

The experiment calls the runtime's recovery request once and records the returned transition. The [scheduler](../../crates/alife_runtime/src/sleep_scheduler.rs) uses the admitted cycle to run due sleep work even when actual pressure has fallen. See the recorded pre-request peaks and thresholds for the animal's own physiology. A result under this protocol alone cannot establish how often consolidation occurs in unassisted play.

At the completed GPU boundary, poll the normal save worker until the matching durable permit arrives. Advancing the simulation during that wait would make the learner's age depend on storage latency. The headless Windows test keeps this worker at normal thread priority while the lesson directory is set. Gameplay scheduling is unchanged.

## Reproduction

Build the library test with serde and shader dependencies pinned by the repository lockfile. Use a private executable and an unused laboratory output directory. On Windows, set both temporary directories and the Cargo target on development drives before building.

```
cargo test --locked -j 2 -p alife_game_app --features gpu-tests --lib --no-run
python -B scripts/test_r86_care_lesson.py
python -B scripts/run_r86_care_lesson.py --exe <test-executable> --out <new-directory> --cohort <fresh-name> --pairs 8
```

The driver makes its own binary copy, runs the named test alone, and disables audio and the local language prior. Use Python 3.11 or newer. Eight pairs cover both safety assignments in every first layout. Use `--trace` for additional readbacks of the ingest decoder during diagnostic runs. Those readbacks may change wall time.

The run directory contains the schedule, binary and driver hashes, per-process logs and times, device receipts, training observations, replay, sleep progression, the pre-probe save, both state snapshots, action traces and paired counts.

The optional first-step `ingest_red_minus_blue` readout needs a sealed first tick and both EAT candidates. A missing readout supplies no contrast. Its `rgb` and `other` vectors each give inherited, lifetime and alpha-scaled fast contributions to part of the red-minus-blue ingest decoder difference. They omit other pathways, including memory, drives, exploration and final arbitration. Their sign cannot establish the chosen food, a learned preference or the cause of a bite. They have no role in selecting or classifying the bite.

## Measured diagnostic limits

On 2026-12-26, `mechanism-c` at `6830d73ecdc480b24a52803daf2e30ebbe8be45e` ran the original food-only clearing protocol on an NVIDIA GeForce RTX 3050 with Vulkan, audio and the local prior disabled. The private Windows test binary used the dev profile with a separate final link without a PDB. Two public seeds, 793108 and 696736, each ran the five matched arms with the same first presentation order and opposite safety assignments. These were diagnostics. They did not cover the counterbalanced test layouts.

All eight speaking lives heard the 16 prompts. Only three offers per life entered the ingestion candidate list and two were eaten. The lesson and reversed conditions each delivered one praise, the unpaired condition two. All eight attempted to grab a ball during each of the next 24 quiet ticks. Both silent lives ate all 16 offers and made no grab attempt during the quiet ticks. The observations distinguish a speech effect from an effect of praise. They do not show that the color contingency was learned.

All ten lives entered requested recovery at tick 72 and woke at tick 88 after one committed cycle. None had a physical sleep bout during the 72 preceding ticks. The GPU admitted 72 events and 4,608 eligibility samples. The bounded memory work receipts covered 27 to 34 events. All ten tests then failed the original digest check before the pre-probe save. A new recurrent edge had shifted 55 of 64 replay span addresses. Comparing the persisted live plans confirmed that the connection identities, all events and every sample survived. The staged lifetime bank for the committed generation contained 26,112 to 26,640 nonzero weights, up from zero before sleep.

The revised harness verifies the remap and reads the post-sleep decoder at its live offsets. It also clears loose distractions that occupied the three grounded object slots. The ten original failures provide no live or restarted choices. The next experiment used a new binary and new lives.

## What happened after sleep and a fresh launch

On 27 December 2026, `care-confirmation` used `30fcfa3299b12c44c90edd9f95fe1781cb00755a` and Vulkan on a Tesla T4. Linux and Windows both reconstructed the reports from the Linux run. Each of the 16 seeds started five separate lives. Every version completed one requested sleep cycle, retained nonzero lifetime weights, and repeated its first test after a fresh launch. The eight tests per version branch from one save. Repeats add no choices.

**Speech changed the course of the lesson before the test.** All 64 prompted learners heard both words of *eat food* on all 16 presentations. Each ate twice. The lesson and reversed groups received one praise each per life, the unpaired group two, and the cue-only group none. All 16 silent learners ate all 16 portions.

The wake saves showed each prompted learner still holding the fourth tasting portion. On all 1,536 quiet ticks before sleep, the brain had an Eat candidate for that object and selected Grab on it instead. Grab can also release the item. After sleep, presenting the two test foods removed every Eat candidate, including the one for the held portion. The learners moved forward on all 4,096 observed test ticks. They took zero bites in 512 tests. The absence of an Eat candidate tells us what the brain could select. It does not establish whether the world could have executed a bite.

The silent group began all 128 tests with both choices available. It took 96 bites, 48 of the safe food. Of 64 mirrored pairs, 32 had two bites. All 32 returned to the same side when the colors swapped. The rest lacked at least one bite. Without the chance to bite, these results cannot tell us whether any prompted learner acquired a food preference. The equally prompted cue-only group also failed to bite, so praise was unnecessary for that failure.
