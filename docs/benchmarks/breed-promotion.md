# Breed promotion from a production save

Use this opt-in path to select one adult at an exact published boundary. The catalog can found a new game. The public comparison is research evidence only. It cannot authorize a tier expansion, change the certified founder, or qualify a release.

## Choose an adult

Use an immutable colony snapshot with its original authority files, journal and asset tree. World Epoch snapshots put `save.json` beside `assets`. The CLI also accepts a direct portable save and its asset root. The reader verifies the sealed base and reports the number of journal entries after that base. It does not advance the source to a later tick. Prefer a new publication if a later consolidation matters.

Run from the repository root in PowerShell. Use one build for the entire comparison.

```powershell
$env:TEMP = $env:TMP = 'E:\Dev\tmp'
$env:CARGO_TARGET_DIR = 'E:\Dev\cargo-target\qualia-night-app'
$env:ALIFE_AUDIO = 'off'
$env:ALIFE_DISABLE_AUDIO = '1'
$env:ALIFE_SLM_PRIOR = $env:ALIFE_SLM_PRIOR_BACKEND = 'off'
cargo build --locked -j 2 -p alife_game_app --features hot-weight-workbench,world-epoch --bin breed_promotion
$exe = Join-Path $env:CARGO_TARGET_DIR 'debug\breed_promotion.exe'
$lab = 'D:\Qualia-Local-Lab-20261128'
& $exe inspect-epoch $snapshot
```

Set `$snapshot` to the selected snapshot directory. A portable snapshot carries its own `run.json`. Early publications kept it one directory above the snapshot. When both are present their bytes must agree. With `world-epoch`, `inspect-epoch` reopens the publication through the production verifier, checks the hashes and compares nominations with native brain references. The wrapper requires this build for epoch selection.

Choose `$organismId` among the `world_epoch.reviewed_ids` that also have `eligible` set. Use the colony's independent survival and reproduction evidence to decide. Set `$verificationSeed` to a positive seed different from the source world. Use a new `$selectionDir` on a development drive.

```powershell
python -B scripts/check_breed_promotion.py --exe $exe --lab $lab `
  --snapshot $snapshot --organism-id $organismId --name 'Meadow Line' `
  --verification-seed $verificationSeed --output $selectionDir --select-only
$breed = Join-Path $selectionDir 'breed-selected\breed.json'
$receipt = Join-Path $selectionDir 'selection.json'
```

The wrapper uses the lab GPU queue. For a standalone production save, inspect with `& $exe inspect $save $assets` and replace `--snapshot $snapshot` with `--save $save --assets $assets`. Outside the lab the native selection command is `breed_promotion select SAVE ASSET_ROOT ORGANISM_ID NAME NEW_DIRECTORY VERIFY_SEED`. Capture its JSON stdout separately from the new catalog directory.

Read `source_kind` alongside the results. A direct `--save` or native selection is a `standalone-save`, even when the file came from a colony. Its comparison is private and may reflect prior assistance. Explicit private selection remains available for eligible experimental saves. The `test-fixture` is limited to export and smoke.

An `epoch-publication` requires a [World Epoch snapshot](../experiments/world-epoch.md) whose observations bind the executed ordinary protocol, checkpoint hold policy, segment identity and exact save. Inspect `world_epoch.publication` for the binding and archive counts. A v1 snapshot without the binding, including the 72,000-tick worlds from `57723db8`, carries a `legacy-declaration`. A fresh selection from that source is a private `legacy-epoch` comparison. A partial or inconsistent binding fails verification.

Ordinary review allows the scheduler's `FatigueThreshold`, `SeizureHyperactivity` and `CatatoniaEnergyHypoplasia` triggers. The latter two are physiological emergencies. A missing trigger is acceptable only before any completed cycle. Experimental, forced-only and unknown triggers exclude the publication from ordinary review.

An `epoch-continuation` records the declared prior receipt digest and the current segment's start, executable, revision when available, and hardware. It receives a private comparison. The checker never follows the continuation path in a receipt. A publication and its last trigger cannot prove the entire run was free of interventions or establish continuity across previous executions. All results retain `uninterrupted_history_verified: false`.

The selector requires a living adult or elder, an exact GPU checkpoint for that individual, a completed consolidation, a nonzero active lifetime bank and no unfinished eligibility or experience transaction. It rejects requested recovery cycles. It verifies a new game, closes it, cold-restores the newborn and checks a sealed GPU tick. A changed source or an occupied destination aborts publication. Keep the entire resulting breed directory together. An explicit game launch can use `--new-game --founder "breed:$breed"` with a fresh destination. No installation into a player profile is needed for evaluation.

### Read the sleep evidence

Physical sleep and feeding after rest cannot establish GPU consolidation. In `learning_evidence`, the combined counts and `meals_after_combined_sleep` cover physical sleep or a non-awake scheduler. Separate physical and scheduler counters cover the interval from `sleep_detail_from_tick` and remain null when historical detail is unavailable. Check the native cycle count, trigger, fast weights and committed lifetime weights separately.

The reader matches the life, birth tick, genome, lineage and available saved birth manifest. For hatchlings it checks the observed egg for conflicts and both recorded parents against the inherited genome IDs. The egg is consumed at hatch, so its historical entity ID comes from observations. On resume, the archive may record a new admission for an existing resident. Both manifests are shown.

If a matching founder opening is available in the original run, an unchanged lifetime bank blocks epoch selection. A missing opening or a descendant born between publications leaves `birth_bank_observed` false and the comparison null. The birth record can still be checked. GeneticRebuild measures a fresh genetic baseline and cannot establish what the individual inherited from a previously promoted line.

For an independently shortlisted adult with only fast changes, first check later published snapshots for a natural consolidation. The optional diagnostic below makes a disposable copy of the exact population and requests recovery sleep on that copy. Set `$diagnosticDir` to a new directory. It writes only an assisted before/after report. There is no breed or resumed save to select or score.

```powershell
python -B scripts/check_breed_promotion.py --exe $exe --lab $lab `
  --snapshot $snapshot --organism-id $organismId --output $diagnosticDir --diagnose-recovery
```

## What survives

| Mode | Genome and body | Learned and personal state |
| --- | --- | --- |
| GeneticRebuild | Inherited genome, newborn biology | Fresh lifetime weights and no adult observations |
| DurableLearnedFounder | Selected genome including diploid alleles, lineage and mutation provenance, expressed in a newborn | Committed lifetime weights with their live synapse addresses, dendrites, accepted edges, vNext configuration and predictor coefficients |
| ExactResume | Original individual and age at the saved boundary | Same-life continuation including pending work, personal history and private state supported by that checkpoint |

The reset clears autobiographical memory, concept maps and language ledgers that mix associations with individual or place references. It also clears the last predictor observation, attention, actions, scratch state, chemistry, fast weights, eligibility, replay and unaccepted structural proposals. Source IDs and ticks are provenance only. The new world allocates its own local IDs. An organism number may recur in a different world. The learned neural weights can still encode incidental associations.

## Compare with the certified parent

Use another new directory, `$comparisonDir`. Supply the same original source, organism and verification seed. For a reviewed epoch export run

```powershell
python -B scripts/check_breed_promotion.py --exe $exe --lab $lab `
  --snapshot $snapshot --organism-id $organismId --verification-seed $verificationSeed `
  --breed $breed --selection $receipt --output $comparisonDir
```

For an explicit standalone export run

```powershell
python -B scripts/check_breed_promotion.py --exe $exe --lab $lab `
  --save $save --assets $assets --organism-id $organismId --verification-seed $verificationSeed `
  --breed $breed --selection $receipt --output $comparisonDir
```

Add `--smoke` for unscored checks. Omitting it requests the full public benchmark layouts. Both modes reselect from the supplied source in a disposable directory, repeat cold admission and compare the full receipt, catalog and assets. The checker retains the original input hashes and reopens the source before reporting. Older receipts without this evidence require a fresh export. To select and compare in one invocation, run the selection command without `--select-only`.

The comparison verifies the R86 checkpoint against the compiled certificate and the lab's working base. It matches the source adult's ID and tick, the genome and the consolidated bank to the selection receipt at every admission. Both arms start at birth. The published room geometry and receiver position come from the pinned parent fixture at tick 3074. The fresh sampler starts at counter zero with the same seed and temperature in both arms. The prior and demonstrator are disabled. Plasticity is active, ATP is biochemical and controlled GPU time is zero in the room probes. The comparison requires the lab's physical NVIDIA Vulkan adapter throughout. These conditions differ from replaying a trained adult's private life.

- Tier-0 runs the frozen 29, including its original visible openings, at the locked floor of 98.33. The lab's retention and successor panels add 63 probes.
- Capability uses the locked development designs for 11 and 29 and the lab's calibrated judge. It includes the separate height diagnostic. Inspect speech, response to hazards and individual regressions even when totals improve.
- [N2048 survival v2](n2048-survival.md) runs both orientations on both public seeds, plus four juvenile founders in each natural Island for 18,000 ticks or extinction. Offspring mutations are disabled and the hatch limit is 24. Biological parent IDs stay in the genome. The four starting lives count as generation one in this trial.
- Each of three matched rounds alternates the order of the arms by seed and round. The output retains the source hashes, admitted subjects, hardware, individual suites, Island reports, per-round grades and paired differences. A paired difference is descriptive. It adds no points.

Read `new_frozen_misses` and `capability_room_losses` alongside `observed_drops`. The first two reveal newly missed frozen rooms, lost judge observations (numbered from one) and newly forbidden responses, even when the suite total stays level. Unresolved cases are recorded as public issues. Consult the two per-suite files for the underlying observations.

`comparison.json` records the holds. No private layout is opened. Long Gardens begins with a training-life retention stage requiring a living Current and actor/value state. A promoted catalog has no such training provenance. The script leaves that track ungraded and produces no overall capability percentage. Independent blind parity or improvement, private survival qualification and the official v3 operator process remain outstanding. A full public run exits 3 while held. A successful selection or smoke exits 0. A missing or failed run is unusable evidence.

### Continue after a foreground guard stop

Use an existing immutable catalog and selection receipt. Start in a **new** comparison directory with the lab foreground guard supervising the following command directly. Keep the guard's logs and receipts outside that directory. The checker still uses the lab GPU queue. Only the external guard monitors foreground applications.

```powershell
$compare = @('-3.14', '-B', 'scripts/check_breed_promotion.py',
  '--exe', $exe, '--lab', $lab, '--snapshot', $snapshot,
  '--organism-id', $organismId, '--verification-seed', $verificationSeed,
  '--breed', $breed, '--selection', $receipt, '--output', $comparisonDir)
py @compare --resumable
```

After the guard stops the process tree, supply its exit-75 `.run.json` as `$stop`. Run under the guard again from the same checkout with the same arguments. Each further stop requires the receipt for that particular invocation.

```powershell
py @compare --resume $stop
```

The guard receipt must contain the original `cmd` array (including `py -3.14 -B` or `python -B`, script and exact arguments), absolute working `directory`, Python or launcher `pid`, integer `pending_ns`, `begin_ns` and `end_ns` in Unix nanoseconds, numeric `elapsed_seconds` and integer `exit_code` 75. The window must cover this attempt. Preserve the original receipts. The checker relies on the trusted host guard for the reason the process stopped. A native failure, including a native exit of 75, invalidates the comparison.

The first invocation repeats the cold selection check. Recovery starts once `inputs.json` and `progress.json` exist. Resume reopens the source and checks the same inputs, catalog, protocol, public layouts, sampler, adapter and slot count. A room pass becomes reusable after all its suites and mirrored rooms finish and the native panel shuts down successfully. The Island is a separate unit. The checker reuses the complete prefix in order, including exact room fractions, and reruns only an unfinished unit from its opening.

Keep the whole directory together. `progress.json` retains the stop receipts and hashes of the published and interrupted evidence. Unfinished files remain under `attempt-*.partial`. Missing or edited evidence, ambiguous unsealed native output and failed or completed comparisons cannot be resumed. A guarded full comparison retains the same three rounds, evidence scope and held exit 3.

## Reproduce the focused check

Build the same binary with `--features hot-weight-workbench,world-epoch,gpu-tests` to enable `fixture NEW_DIRECTORY`. The synthetic fixture creates one juvenile and one genetic descendant, uses the test age shortcut and sets high fatigue and sleep pressure after eight native GPU decisions. The native fatigue scheduler must complete a cycle and turn a zero lifetime bank into a nonzero one. Use organism 2 from `world.json` and `world-assets` with verification seed 61430. The full public comparison rejects this test fixture. The smoke checks Tier-0 and development admission, six mirrored 96-decision food, contact and speech rooms, then two Island ticks per arm. It cannot demonstrate deployment readiness or attribute a skill to learning alone.

Run `py -3.14 -B -m unittest discover -s scripts -p "test_*breed*.py"` for gate failure cases and synthetic guard stops. Run the focused Rust fixture with `cargo test --locked -j 2 -p alife_game_app --features gpu-tests --lib founder_promotion -- --test-threads=1` when the local GPU is available. Keep automated runs silent and use the local lab GPU queue for shared hardware.
