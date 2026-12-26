# Can a care lesson survive sleep and restart?

## Question

After a caretaker praises bites of one color, does the same R86 creature independently choose the more nourishing food? The useful outcome is an executed bite of the safe object. A changed weight, a spoken word, a selected command that failed, or a save that loads successfully cannot establish this behavior on its own.

Look for more safe bites than in matched silent, cue-only and unpaired controls, and a shift toward the opposite color when the caretaker teaches the opposite rule. Inspect both color assignments, both presentation sides and both food varieties. Count unrelated meals and failures to bite. The first live choice and its identical restart repeat constitute a single observation. Additional layouts from the same save are repeated measurements on one learner.

## Experiment

The [driver](../../scripts/run_r86_care_lesson.py) runs an ignored [physical GPU test](../../crates/alife_game_app/src/gpu_live_runtime/care_lesson.rs) in two subprocesses per arm. The driver writes the entire schedule before launch. It derives public lesson seeds from the cohort name and row, checks uniqueness, and uses fresh output directories. This assay does not use qualification rooms, blind manifests or a tournament score.

1. Start a canonical New Game on the Island with one certified Standard2048 R86 founder, ordinary age death, terrain vision, GPU cognition and empty acquired weight banks. Match the initial world, organism, phenotype and neural checkpoint across all arms for each seed. Each arm runs a separate life from this common start.
2. Move food, balls, tokens and activity toys within 12 metres of the nursery to a perimeter 16 to 20 metres away, once before teaching. Keep the terrain and landmarks intact. Leave the creature free to move. Offer one Sunberry tasting portion (0.002 nutrition, zero damage) at 0.48 metres every three ticks for 16 presentations. The caregiver alternates presentation sides and reverses the color order every four presentations. Except in the silent arm, the player says *eat food* through spatial hearing. Feedback is available only after the creature actually bites that trial's item and there is time for the next world tick. Keep missed exposures in the record.
3. Use the ordinary player interaction queue and verify the applied receipt. The lesson praises the subsequently safe color. The reversed arm praises the other color. Unpaired care alternates two praise opportunities with two omissions regardless of color, crossing both feedback conditions with both colors and sides every eight presentations. Cue-only omits feedback. Silent omits both speech and feedback. The optional `--scold` variant gives a correction in place of each omission in the three feedback arms.
4. Allow 24 independent ticks, then request one recovery sleep through the runtime. Record replay before the request and when the GPU admits the batch. Check its digest against the pending request and follow submission, commitment and waking. A structural insertion can change local synapse numbers. Verify the same events, samples and connection identities against the two live plans. Verify nonzero lifetime weights, a cleared replay journal and a sleep-work receipt. Publish a validated GPU save before any test food appears.
5. In the live process, present both colors without speech or care. The pair occupies symmetric bearings and has a new shade, angle and distance. Half the eight layouts use SunFigs with different shape and chemistry. Reverse side and creation order across layouts. Assign the safe food 0.70 nutrition and no damage, the bitter food 0.15 nutrition and 0.08 damage. Check that these changes leave pre-action perception identical in disposable world copies.
6. Stop at the first physical consumption within eight ticks. Bind the executed channel and its target to the sealed food transaction, including nutrition and damage. Keep every scheduled trial in the denominator.
7. Exit the first process. Restore the save into a fresh physical GPU runtime in the second process. Verify the world, learner, checkpoint, active banks and sleep state. Repeat the first probe exactly and compare its complete recorded trajectory. Restore the same pre-probe save for each further layout so no earlier test bite can train a later answer. Check the source manifest hash again.

The harness authors food appearance and contents in the world. It never selects a creature action, feeds the answer to the brain, edits a weight or substitutes a speech response. The words are identical for both colors. This is a contingency-learning test, and cannot demonstrate comprehension of a color name.

Use `--quiet-care` in a separate cohort to test ordinary feedback without repeated prompts. It silences only the three feedback arms. The silent arm then supplies the matching no-care condition, and cue-only measures the effect of speech alone. Report these cohorts separately. In both designs count the offered items that actually appeared as ingestion candidates, the bites and the care receipts separately. Unpaired opportunities need not yield equal doses if the learner stops tasting.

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

The run directory contains the schedule, binary and driver hashes, per-process logs and times, device receipts, training observations, replay, sleep progression, the pre-probe save, both state snapshots, action traces and paired counts. In the first-step readout, each vector lists the inherited, lifetime and alpha-scaled fast contributions to the red-minus-blue action-candidate difference. These values exclude other scoring pathways and arbitration. They have no role in selecting or classifying the bite.

## Measured diagnostic limits

On 2026-12-26, `mechanism-c` at `6830d73ecdc480b24a52803daf2e30ebbe8be45e` ran the original food-only clearing protocol on an NVIDIA GeForce RTX 3050 with Vulkan, audio and the local prior disabled. The private Windows test binary used the dev profile with a separate final link without a PDB. Two public seeds, 793108 and 696736, each ran the five matched arms with the same first presentation order and opposite safety assignments. These were diagnostics. They did not cover the counterbalanced test layouts.

All eight speaking lives heard the 16 prompts. Only three offers per life entered the ingestion candidate list and two were eaten. The lesson and reversed conditions each delivered one praise, the unpaired condition two. All eight attempted to grab a ball during each of the next 24 quiet ticks. Both silent lives ate all 16 offers and made no grab attempt during the quiet ticks. The observations distinguish a speech effect from an effect of praise. They do not show that the color contingency was learned.

All ten lives entered requested recovery at tick 72 and woke at tick 88 after one committed cycle. None had a physical sleep bout during the 72 preceding ticks. The GPU admitted 72 events and 4,608 eligibility samples. The bounded memory work receipts covered 27 to 34 events. All ten tests then failed the original digest check before the pre-probe save. A new recurrent edge had shifted 55 of 64 replay span addresses. Comparing the persisted live plans confirmed that the connection identities, all events and every sample survived. The staged lifetime bank for the committed generation contained 26,112 to 26,640 nonzero weights, up from zero before sleep.

The revised harness verifies the remap and reads the post-sleep decoder at its live offsets. It also clears loose distractions that occupied the three grounded object slots. The ten original failures provide no live or restarted choices. The revised experiment needs a new binary and new cohort before either behavioral claim can be assessed.
