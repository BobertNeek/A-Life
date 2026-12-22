# CPU care rounds & training diagnostics

Operational reference for `alife_game_app` offline diagnostic receipts, `train_cpu_care_round`, and matched serial comparisons (`compare_cpu_care_rounds.py`). See [crates/alife_training/README.md](../../crates/alife_training/README.md) for the underlying cooperative shard library boundary.

## Evaluation & meal diagnostic receipts

- **Bounded foundation outcomes (`pilot.json`, `lesson-trace.json`, `lesson-diagnostic.json`):** `evaluation_observation` sits beside `lesson_completed` and records requested ticks, tick calls, waking steps, last tick boundary, neural/body sleep phases, and terminal death evidence (`sleep_censored`, `not_completed`, `terminal_death`, `missing_waking_capture`). Missing historical fields mean `Unknown`.
- **Relocated-food motion (`food_relocation.rows`):** Joins organism/sequence/tick/digest to `body_before_decision` / `body_after_outcome` (position, velocity, `body_yaw`, `head_yaw`, `gaze_yaw` in X/Z radians: `0` = `+X`, positive toward `+Z`), `selected_commands` (full channel bundle), and `applied_motor_channels` (adapted world commands/outcomes). CPU-side only; zero extra GPU readback.
- **Feeding nourishment (`cycle.json`, `schedule.json`, `care-episode.json`):** Requires an eligible unconsumed target (held before for `eat_held_food`; unheld or held before for `eat_reachable_food` / `feeding` / `relocated_food` under `single_eat_acquire_first_bite_v1`), selected `Eat` consumption, and measured energy gain or hunger drop without fresh harm (pickup-only/release/regrab excluded; historical two-step logs remain valid). `generic_consumed_events` stays separate from `exact_nourishing_consumption_events` (bootstrap excluded; any unknown episode makes totals `null` alongside `known_*` subsets).
- **Continuous-world meal provenance (`food_meal_provenance_captured` / `_trained`):** Categorizes exact-target meals by observed `Eat` acquisition (including same-tick `Eat` acquire-and-first-bite with `acquisition_to_meal_ticks == 0`), `Grab` pickup, or unobserved acquisition, with overlapping prior-session cue/hearing/placement associations (temporal associations only—history before restart is `Unknown`).
- **Read-only ledger summary:** Derive a summary from an existing ledger without dispatching a trainer:
  ```powershell
  python -B -c "import json,sys; from pathlib import Path; sys.path.insert(0,'scripts'); import run_mixed_care_serial as m; l=m.read_ledger(Path(sys.argv[1])); o=str(Path(sys.argv[2]).resolve(strict=True)); print(json.dumps(m.summary(next(r for r in l['runs'] if r['output']==o)),indent=2))" ABS/LANE/.mixed-care-seed-reservations.json ABS/RUN
  ```

## One serial CPU care round (`train_cpu_care_round`)

Build once and reuse the exact executable for `plan`, `run`, and `inspect`:

```sh
cargo build --locked -p alife_game_app --features cpu-training --bin train_cpu_care --bin train_cpu_care_round
target/debug/train_cpu_care_round plan --spec care-round-spec.json --output sealed-care-plan.json
target/debug/train_cpu_care_round run --plan sealed-care-plan.json
target/debug/train_cpu_care_round inspect --result PATH/TO/NEW_ROUND/learner
```

(On Windows use `.exe`. Keep `sealed-care-plan.json` outside `output`.)

```json
{
  "schema_version": 1,
  "previous": "PATH/TO/EXPLICIT_NATIVE_CPU_SOURCE",
  "seed_history": "PATH/TO/EXACT_HISTORY.json",
  "output": "PATH/TO/NEW_ROUND",
  "known_exclusions": false,
  "temperature": 1.0,
  "prior": "deterministic_v1",
  "window_ticks": 32,
  "burn_in": 8,
  "effective_batch_size": 1,
  "record_diagnostic_replay": false,
  "collectors": [
    {"collector_run_id": "00-held", "seed": 551001, "lesson": "eat_held_food", "decisions": 32},
    {"collector_run_id": "01-reachable", "seed": 551002, "lesson": "eat_reachable_food", "decisions": 32}
  ]
}
```

- **Plan:** Read-only admission of a completed native CPU directory (`training-handoff.json`, grounded natural senses, `mixed-care-seed-history`), sealing source/executable/provider/assignment identities without reserving seeds. `known_exclusions: true` retains unknown historical freshness and pins checkout recovery validators.
- **Run:** Dispatches `1..16` collectors in canonical run-ID order (`1..128` loss decisions + bootstrap) from the same frozen state with a private in-memory deterministic prior (ignoring ambient `ALIFE_SLM_*`). Failed prior calls log and continue unaided. After all collectors seal, one central learner writes `learner/cooperative-round.json`.
- **Retry & recovery:** Re-running the same plan/executable reuses completed collectors and learner output. Failed/unsealed private lives and their excluded seeds are preserved (never silently replaced); surviving owner locks require manual reconciliation; concurrent runs are refused. Result is experimental and never auto-promoted.

### Matched serial-learning control

Compare frozen-source round collection against ordinary serial between-episode learning on the same initial source, isolated lane history, seeds, prior/dropout, doses, replay windows, actual Adam updates, and KL-stop receipts:

```sh
ALIFE_SLM_PRIOR=on ALIFE_SLM_PRIOR_BACKEND=deterministic python scripts/run_cpu_care_serial.py \
  --binary target/debug/train_cpu_care --previous PATH/TO/EXPLICIT_NATIVE_CPU_SOURCE \
  --lane PATH/TO/SEPARATE_SERIAL_LANE --seed-history PATH/TO/EXACT_HISTORY.json \
  --schedule serial-schedule.json --seeds 551001:551002 --temperature 1.0 --run
```

## Export & two-round comparison (`compare_cpu_care_rounds.py`)

Export a completed learner result into an explicit fresh-life CPU founder source (verifies raw source handoff and sealed result; carries full actor/value Adam histories, frozen coordinates, compiler inputs, and seed exclusions; never transplants prior private lives):

```sh
target/debug/train_cpu_care_round export-source \
  --source ABS/EXACT_NATIVE_SOURCE --result ABS/ROUND/learner --output ABS/NEW_FOUNDER
```

Run two cooperative rounds against an independent serial mixed-curriculum arm from the same initial source (omit `--run` first to validate/print the plan; append `--known-exclusions` for incomplete-history relative experiments with `complete:false` and valid `recovery_reconciliation`):

```sh
python -B scripts/compare_cpu_care_rounds.py --spec ABS/comparison.json
python -B scripts/compare_cpu_care_rounds.py --spec ABS/comparison.json --run
```

```json
{
  "schema": 1,
  "previous": "/ABS/EXPLICIT_NATIVE_CPU_SOURCE",
  "seed_history": "/ABS/EXISTING_COMPLETE_HISTORY.json",
  "output": "/ABS/NEW_COMPARISON",
  "care_binary": "/ABS/A-Life/target/debug/train_cpu_care",
  "round_binary": "/ABS/A-Life/target/debug/train_cpu_care_round",
  "temperature": 1.0,
  "rounds": [
    [
      {"collector_run_id":"00-held","seed":551001,"lesson":"eat_held_food","decisions":32},
      {"collector_run_id":"01-reachable","seed":551002,"lesson":"eat_reachable_food","decisions":32}
    ],
    [
      {"collector_run_id":"00-held","seed":551003,"lesson":"eat_held_food","decisions":32},
      {"collector_run_id":"01-reachable","seed":551004,"lesson":"eat_reachable_food","decisions":32}
    ]
  ],
  "assessments": [
    {"seed":551101,"lesson":"obstacle_navigation","decisions":64},
    {"seed":551102,"lesson":"relocated_food","decisions":64}
  ]
}
```

- **Matched V1 budgets:** `1..32` decisions (`replay32/burn8/batch1`); `comparison-report.json` compares actual paired Adam updates and discloses any KL-stop or budget mismatch (`budget_matched`). Standalone export cap: `64 MiB` aggregate ancestry; comparison history cap: `124` receipts / `16 MiB`. Fresh output required (no automatic comparison resume).
- **Assessment (`evaluate`):** Runs teacher- and SLM-prior-removed physical lessons with ordinary perception, biology, waking learning, and sleep (no offline updates; bootstrap excluded). Standalone command: `train_cpu_care_round evaluate --spec ABS/assessment.json` (seed must be in `assessment_seeds`). Requires complete living decision dose; death/incomplete dose retains artifacts and aborts rather than fabricating completion.
