# Can a care lesson survive sleep and restart?

## Question

After a caretaker praises bites of one color, does the same R86 creature independently choose the more nourishing food? The useful outcome is an executed bite of the safe object. A changed weight, a spoken word, a selected command that failed, or a save that loads successfully cannot establish this behavior on its own.

Look for more safe bites than in matched silent, cue-only and unpaired controls, and a shift toward the opposite color when the caretaker teaches the opposite rule. Inspect both color assignments, both presentation sides and both food varieties. Count unrelated meals and failures to bite. The first live choice and its identical restart repeat constitute a single observation. Additional layouts from the same save are repeated measurements on one learner.

## Experiment

The [driver](../../scripts/run_r86_care_lesson.py) runs an ignored [physical GPU test](../../crates/alife_game_app/src/gpu_live_runtime/care_lesson.rs) in two subprocesses per arm. The driver writes the entire schedule before launch. It derives public lesson seeds from the cohort name and row, checks uniqueness, and uses fresh output directories. This assay does not use qualification rooms, blind manifests or a tournament score.

1. Start a canonical New Game on the Island with one certified Standard2048 R86 founder, ordinary age death, terrain vision, GPU cognition and empty acquired weight banks. Match the initial world, organism, phenotype and neural checkpoint across all arms for each seed. Each arm runs a separate life from this common start.
2. Move existing food within 12 metres of the nursery to a 16-metre perimeter once, before teaching. Leave the creature free to move. Offer one Sunberry tasting portion (0.002 nutrition, zero damage) at 0.48 metres every three ticks for 16 presentations. The caregiver alternates presentation sides and reverses the color order every four presentations. Except in the silent arm, the player says *eat food* through spatial hearing. Feedback is available only after the creature actually bites that trial's item and there is time for the next world tick. Keep missed exposures in the record.
3. Use the ordinary player interaction queue and verify the applied receipt. The lesson praises the subsequently safe color. The reversed arm praises the other color. Unpaired care alternates two praise opportunities with two omissions regardless of color, crossing both feedback conditions with both colors and sides every eight presentations. Cue-only omits feedback. Silent omits both speech and feedback. The optional `--scold` variant gives a correction in place of each omission in the three feedback arms.
4. Allow 24 independent ticks, then request one recovery sleep through the runtime. Check the replay batch against the pending digest and follow submission, commitment and waking. Verify a changed lifetime bank, cleared replay journal and sleep-work receipt. Publish a validated GPU save before any test food appears.
5. In the live process, present both colors without speech or care. The pair occupies symmetric bearings and has a new shade, angle and distance. Half the eight layouts use SunFigs with different shape and chemistry. Reverse side and creation order across layouts. Assign the safe food 0.70 nutrition and no damage, the bitter food 0.15 nutrition and 0.08 damage. Check that these changes leave pre-action perception identical in disposable world copies.
6. Stop at the first physical consumption within eight ticks. Bind the executed channel and its target to the sealed food transaction, including nutrition and damage. Keep every scheduled trial in the denominator.
7. Exit the first process. Restore the save into a fresh physical GPU runtime in the second process. Verify the world, learner, checkpoint, active banks and sleep state. Repeat the first probe exactly and compare its complete recorded trajectory. Restore the same pre-probe save for each further layout so no earlier test bite can train a later answer. Check the source manifest hash again.

The harness authors food appearance and contents in the world. It never selects a creature action, feeds the answer to the brain, edits a weight or substitutes a speech response. The words are identical for both colors. This is a contingency-learning test, and cannot demonstrate comprehension of a color name.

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
