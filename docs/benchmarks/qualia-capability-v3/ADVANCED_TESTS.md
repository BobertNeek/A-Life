
# Running the full rubric

For Standard2048 deployment use the [N2048 survival benchmark](../n2048-survival.md). The broader Qualia research rubric below includes later brain tiers and normalizes partial development runs.

Qualia v3 reserves 100 points. Tier A contributes 51.5, Tier B contributes 28, and Tier C contributes 20.5. The published native supplement covers 36 of the Tier A points. The frozen and flat evaluators cover its other 15.5.

Generate the case inventory for the whole rubric.

```sh
python scripts/qualia_v3_full.py inventory qualia-v3-inventory.json
```

The inventory lists each case's fixed budget, controls, four cumulative milestones, and required native measurements. The Tier B/C evaluator checks each matched control and exposes missing observation or producer errors per seed. Tests exercise these rules across every advanced case.

Run the 20 supplement families and 31 advanced saved-life families with both Cargo binaries built.

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint disclosed-run --bin-dir target/release --all-runnable
```

The run prints the development score out of 100 and writes `disclosed-run/scorecard.json`. It divides points earned by points graded and multiplies by 100. For example, earning all 45 points graded gives a development score of 100/100 with 45 points graded.

The `dev-prior` on arm can use the local service or a recorded development bank.
Run `dev-compute` separately with the production frontend command below. On
Windows, include `.exe` when passing an explicit binary path to a script.

The inventory lists all 32 advanced runners and the native observations each scorer requires. Compare candidates on the same completed cases and seeds. Official Master results use their independently pinned activation registry.

## Build and compare disclosed scorecards

Run the incumbent and each candidate on the same fixtures, seeds and native binaries. Save or export each candidate as an exact Current before running its evaluations. Build a scorecard from any completed components.

```sh
python scripts/qualia_v3_scorecard.py build CURRENT.alife-checkpoint candidate-scorecard.json --bench disclosed-run/index.json --frozen frozen-run/detached-card.json --frozen-card active-disclosed29-v1.json --flat flat-11/screen-index.json --flat flat-29/screen-index.json --advanced rendered-points.json
python scripts/qualia_v3_scorecard.py compare incumbent-scorecard.json candidate-scorecard.json matched-delta.json
```

Supply only the components you ran. `--bench` can take multiple run indexes with disjoint graded cases. For fast iteration, grade the same short list of cases and seeds for the incumbent and each edit. The comparison gives both development scores on their shared graded cases and lists excluded cases. Keep the runtime and hardware fixed when gathering evidence.

- The saved-life supplement and advanced cases use the `index.json` from `qualia_v3_bench.py run`.
- The frozen component uses `run_qualia_workbench_card.py` with `--biochemical-atp` and the published `docs/r41-saved-life/lab/active-disclosed29-v1.json` from the frozen source pin `24b08ce2`. Use the exact bytes from that Git revision. The scorecard applies the original rational atoms and divides the frozen total by ten.
- Generate scored flat receipts with `qualia_workbench_v3_screen.py QUALIA_MANIFEST FROZEN_CARD WAVE_JSON --seed 11 --binary WORKBENCH --checkpoint CURRENT --session-dir flat-11`. Repeat for seed 29. Each report requires native evidence and an exact rewind for credit.
- Cases that produce diagnostics without graded milestones use a report from `qualia_v3_full.py score` with the native packets described below. This includes `dev-compute`. Select the cases you need with `--cases` and pass `--seeds 11 29` for full disclosed coverage.

The scorecard reports `score_out_of_100` as soon as there is graded evidence. A measured miss earns zero and counts toward `graded_weight`. Missing or unresolved cases are excluded from both the numerator and the denominator. `complete` indicates that all 59 cases were graded with both public seeds for the procedural cases.

## Run the physical reroute case

Build the Workbench and test the new route fixtures against a saved creature.

```sh
cargo build --locked --release -p alife_game_app --features hot-weight-workbench --bin hot_weight_workbench
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint reroute-run --bin-dir target/release --cases nav-reroute
```

The runner witnesses the body sweep through the open route and repeats it on a world copy after moving the solid gate through the ordinary editor. The closed route must block the original sweep while leaving an alternate legal route. The sham must keep the original route open. In a live trial the gate moves only after the creature enters the first waypoint radius. Native intervals record visibility or actual gate contact, signed alternate crossings, and whether the creature got the designated meal and paid for REST inside a walled bay.

Run a native opening check with the same binary. On Windows, use the `.exe` suffix.

```sh
python scripts/qualia_v3_preflight.py target/release/hot_weight_workbench CURRENT.alife-checkpoint reroute-opening --cases nav-reroute --seed 11
```

Full behavioral results require both seeds. The local reroute receipts are disclosed research evidence.

## Run the tool and manipulation cases

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint tool-run --bin-dir target/release --cases motor-tool motor-compose
```

These rooms use a saved world pressure plate and a linked solid gate. A loose object with sufficient footprint has to reach the plate. The light-load control uses a smaller object. The disconnected control uses the same plate and solid gate with the connection absent. The mechanism only changes world geometry. The paid native carry, release, later movement and meal or delivery determine the score.

The composition rooms add a waypoint-triggered moving obstruction. They require the creature to carry the original food, recover custody after the obstruction, open the gate, and pick up and deliver that same food with its nourishment intact. The native opening check proves that the closed gate blocks the corridor and that its committed open pose clears it.

## Run the in-life reversal case

```sh
cargo build --locked --release -p alife_game_app --features hot-weight-workbench --bin qualia_v3_stage
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint reversal-run --bin-dir target/release --cases learn-reverse
```

The same two food objects regrow through ordinary ecology. Four fixed choice windows measure the old preference. At tick 96 the swap arms reverse the nutritional and ingestion-pain consequences of the same objects. The sham writes the original contents, and silence keeps its original contents and emits no cue. Each seed crosses mirrored placements, candidate allocation and both assignment directions. Two windows allow experience with the new consequences. Four more measure reacquisition and count how many paid ingestions it took to reach the third correct probe. An independently targeted LOOK BALL probe checks whether the accustomed response survives the intervention.

The stage records actual handles, appearance, contents, and paid ingestions with their native body effects. Its `food_reversals` entries declare the world-tick `offset` and observed labels with new `nutrition` and `ingestion_pain`. The update occurs before observation at that tick, persists at the endpoint, and lets later intake use the ordinary ingestion path.

## Run the few-shot and concept trials

```sh
cargo build --locked --release -p alife_game_app --features hot-weight-workbench --bin qualia_v3_stage
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint food-learning-run --bin-dir target/release --cases danger-fewshot learn-generalize
```

Few-shot uses a matched baseline fork of the original life. Conditioning offers the same food identity with a bounded aversive ingredient, an equally timed harmless ingredient in the yoked arm, or no close food in the quiet arm. Ordinary consumption and regrowth limit the treatment to at most three doses. The return and repeat probe load the same sealed conditioning endpoint in independent processes. The observer requires paid choices with both native Approach candidates present, checks locations and native handles across the two allocations, and records the actual ingestions and their matching GPU waking-learning receipts.

Concept probes compare novel instances of a visible material relation with matched near misses. Two separate adverse instances in a smaller size range introduce a contradiction, then the runner offers a new small pair and a new unaffected large pair. The yoked arm breaks the relation across instances. The quiet arm leaves the conditioning items outside the opening workspace. The report shows first choices, realized intakes, prediction error, and topology updates. A gap update followed by a different choice is an intermediate measurement. Target-bound concept revision still requires evidence that the revision contributed to the choice.

Each cell contains a plan, native receipts, compressed interval evidence, and a behavior summary. Frozen window boundaries and custody checks keep unavailable opportunities visible in the report. Use the stage runner's `--cell CASE-SEED-SIDE-ORDER-ARM` option for one diagnostic cell. Neither runner changes the independent activation registry or the 51.5-point official ceiling.

## Run cross-body danger transfer

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint danger-transfer-run --bin-dir target/release --cases danger-transfer
```

The creature can ingest a food carrying a bounded adverse ingredient. The next stage reopens that life with two fresh bodies and a safe meal. The treatment puts the adverse effect on the body sharing the experienced material and crosses its color. The controls use neutral material with the same colors, move the adverse effect to the opposing material and temperature, or omit conditioning. The report gives the native material observations, paid pre-contact retreat and safe approaches, physical contact at each interval boundary, and any paid escape. Surface temperature remains a contact observation. Visible material supplies the pre-contact predictor.

## Run semantic-prior off/on trials

Start the production llama.cpp service on localhost port 18081 with an identified model. On Windows, `scripts/start_llamacpp_slm_prior.ps1 -ModelPath MODEL.gguf -GpuLayers 0` uses CPU inference and keeps the GPU available for the creature.

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint prior-run --bin-dir target/release --cases dev-prior
```

The near meal, locomotion, and misleading EAT BALL probes each start from the same committed Current and sampler. The on and quiet stages opt into the local provider and run with disposable provider caches. The off stage uses the frozen observer's off mode. All semantic arms pace their world ticks at the ordinary 20 Hz cadence. Receipts report model and provider identity, requests, replies, failures, and prior inputs that reached the encoder on a specific native decision. Compare the sealed meals and paid motion in the matching core stages. A failed attempt on the ball and subsequent feeding alone cannot establish that the creature rejected a particular prior association.

For repeatable training and development, export previously captured model responses with the `recorded_prior_bank` example in `alife_semantic`. Keep the model provenance and the context contract from the capture. Set `ALIFE_SLM_PRIOR=on`, `ALIFE_SLM_PRIOR_BACKEND=recorded`, and `ALIFE_SLM_PRIOR_BANK` to the absolute bank path when launching a training run.

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint prior-replay --bin-dir target/release --cases dev-prior --recorded-prior-bank BANK.json
```

This development run snapshots the bank, pins its digest, and reports exact-context hits and encoded hints. Unrecorded contexts proceed unaided. Live provider responsiveness still uses the live-service trial above, and recorded replay contributes no official score.

## Run interleaved memory, retention and continual learning

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint retention-run --bin-dir target/release --cases memory-interleave learn-retain learn-continual
```

`memory-interleave` crosses two spatial cue sources and target histories.
It records cue expiry, an actual brief hazard exposure, ordinary rest, and two
independent continuations of the sleep opportunity. Sources are joined through
the memory update and predecision recall receipts. Unattributed merges,
evictions and changed compacted records invalidate the source join.

`learn-retain` uses held-out native navigation and expression probes before
and after a third material-learning task. `learn-continual` crosses two
material-outcome reversals under distinguishable physical context markers.
It compares fresh objects with the same materials after both histories and
repeats the old hunt, navigation and expression probes. The runs expose
failed skill acquisition, absent sleep and incomplete native controls in
the cell evidence.

## Run targeted information seeking

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint inspect-run --bin-dir target/release --cases plan-inspect
```

A successful reachable native inspect can uncover the inner physical
material of a panel. The fixture crosses informative and irrelevant surfaces,
prior exposure and native candidate order. The trace binds the reveal to
the paid action, the next sensory frame, the native predictor and the GPU
projection input when the admitted brain supports it. The direct stage
runner accepts `--cell` to reproduce an exact disclosed cell.

## Run cause-specific recovery and structural sleep

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint development-run --bin-dir target/release --cases drive-remedy dev-structure
```

`drive-remedy` forks ordinary contact and energy-deficit histories. Edible
repair substrate and nutrition are separate world-owned properties. A paid
same-target ingestion carries the actual contents into organ repair or
metabolism. The diagnostic reports dose, injury, hunger and reserve changes
alongside inert and natural-recovery comparisons.

`dev-structure` joins natural sleep cycle commits to the replay work and
validated GPU connectivity readback. Its structural-off arm leaves the
ordinary sleep schedule and replay work enabled. Both probe copies load the
same sleep endpoint independently. A source that remains awake can still
produce probe evidence, with zero qualifying structural sleep commits.

## Run social, language and planning diagnostics

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint resident-run --bin-dir target/release --cases danger-defense social-observe social-teacher receive-compose express-disambiguate social-peer social-culture plan-predict plan-transfer plan-compose
```

Multi-resident trials materialize the supplied exact life, admit each new
resident through the normal world and GPU path and fork the resulting portable
save independently. The evidence records the creature, paid action, physical
target and outcome, raw heard tokens, and each published stage digest. Peer-only
phases keep the semantic prior disabled. Controls isolate optical occlusion,
speaker and addressee, direct peer practice and native candidate order. Reserved
raw marker `239` identifies the scoped dialogue projection. Unmarked speech
keeps its existing projection.
The defense trial independently reopens the same exposed peer for the
warning control. Its simulated body adapter removes only the peer's hearing
port. Compare the exposure ticks after the first paid hearing with the same
window in that control.

The planning fixtures record settled pressure-gate receipts and predecision
candidate forecasts. To test forecast use, supply a saved brain with the native
cognitive projection ABI. Earlier admitted brains can show actual world
choices but leave the forecast-use precondition unresolved. The two-turn route
witness is checked against the world's physical sweep and remains observer data.

## Run newborn and mature development diagnostics

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint lineage-run --bin-dir target/release --cases dev-specialize dev-cross dev-transplant dev-inherit dev-private dev-selection
python scripts/run_qualia_v3_episodes.py target/release/qualia_v3_stage CURRENT.alife-checkpoint wild-first-interval --cases dev-selection --seeds 11 --cell dev-selection-11-1-0-common-garden --selection-intervals 1
```

The managed cross uses live habitat authorization, recombination, genetic
archive admission and an independently reopened ordinary newborn. The compact
developmental prior needs sealed nourishment from distinct adult exemplars. Its
genetic payload carries a bounded foraging predisposition, and the fresh-life
receipt inventories acquired host and GPU state before the first decision.
Grouped inheritance and privacy runs seal each adult history once. Each
offspring arm then independently opens that same adult checkpoint.
Private-history cells query sensitive adults separately and observe descendants
without the private cue. Wild trials establish founding trait variation, let
ordinary world biology and creature actions determine reproduction, and record
lineage depth, resource regrowth, movement and neutral marker frequency.
Matched nursery founders use the same starting body alleles within each
comparison. The trace retains actual energy, survival and adaptation after
birth.
Use `--selection-intervals` for a short fixture diagnostic.

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint growth-run --bin-dir target/release --cases dev-expand
python scripts/run_qualia_v3_episodes.py target/release/qualia_v3_stage CURRENT.alife-checkpoint growth-cell --cases dev-expand --seeds 11 --cell dev-expand-11-1-0-expanded
```

Expansion uses a mature canonical N2048 source and compares the unchanged life,
a same-size checkpoint rebuild and a research N4096 admission. The runner
records the old-anchor map, exact native neural readbacks, completed decisions
and GPU work. It compares the first 32 paid activation readbacks through the
stable address map and independently reloads both the migration boundary
and an awake post-growth checkpoint. The latter binds the starting save digest,
grown world and neural state, remapped live topology, memory, predictor,
language, replay and activity state. It uses explicit research admission.
The held-out food test forks a pretest and an acquisition sequence from the
same endpoint. Acquisition swaps both materials across the two sides. The
final probe opens the paid acquisition endpoint and uses fresh entities at the
pretest geometry. Compare choices and meals alongside paid decisions, active
synapse visits, ATP cost and activity in the added neurons.
Campaign qualification also requires productive use of additional capacity
under matched work.

Simulated transplant trials retain the mature core while rebinding its native
body ports to a declared new calibration. Newborn and unchanged counterparts
face the same authored alternatives. The cold probe checks the restored adapter
binding and reports paid viability actions.

## Run the rendered compute diagnostic

```sh
cargo build --locked --release -p alife_game_app --features production-voxel-frontend --bin alife_game_app
python scripts/run_qualia_v3_compute.py target/release/alife_game_app rendered-run --candidate n2048:CANDIDATE.alife-foundation --baseline n2048:BASELINE.alife-foundation
```

The production frontend measures cohorts of 1, 10, 25 and 50 at 1080p in 20 Hz
wall-paced mode. The runner opts into performance recording, which admits the
larger cohorts into the shared island ecology. Ordinary New Game keeps its
eight-founder limit. Each declared cell runs for at least 300 seconds. The native
receipt partitions consecutive completed ticks into stages with at most 4,096
paid decisions. The report keeps median and p95 completed-tick and frame
timings, rendered FPS, active synapse work, resident progress, memory samples
and renderer identity. Setup and the final exact-checkpoint drain are outside
the timing window. Use `--cell dev-compute-11-1-candidate`
for one rendered smoke cell. Compare population scaling only on the same
hardware, fixture and pacing. Reference-hardware qualification remains a
campaign requirement.

## Score advanced native packets

A campaign operator captures each case through a qualified native adapter and projects its sealed outcomes into the named numeric measurements. Layout and allocation changes must be independent. Each seed requires original and mirrored layouts, both allocations, and positive, foil and silence groups. Where the rubric names several variants within an arm, capture each variant in that group.

```sh
python scripts/qualia_v3_full.py score native-evidence operator-registry.json CANDIDATE_SHA256 advanced-results.json --seeds 11 29
```

The operator registry uses schema `qualia.native-producers.v1` and carries the rubric and candidate SHA-256 digests plus a `cases` mapping. Each admitted case entry carries a `producer` object with `binary_sha256` and `projection_sha256`, and a `packets` mapping of seed strings to exact observation-packet SHA-256 digests.

Store packets at `native-evidence/<case>/<seed>.json`. The packet schema is `qualia.native-observations.v1`, with these fields.

- `identity` contains `candidate_sha256`, `rubric_sha256`, `case`, and numeric `seed`.
- `producer` repeats the registry's exact producer object.
- `cells` maps each layout, allocation and arm group, such as `mirrored-reverse-foil`, to one or more `{path, sha256}` raw observation references. Paths are relative to the evidence root. Each raw JSON envelope carries `identity`, `cell`, `producer_binary_sha256`, and the native `native` observation object.
- `metrics` contains the measurements listed by the inventory. Counts are measured native events, delays use paid decisions or world ticks as named, rates use fractions, and distances are in metres. The scorer computes few-shot avoidance lift against the yoked control, prediction error reduction, and the paired private-memory leakage interval from the underlying observations.

The independent operator needs to verify the projection against the native traces before pinning it. The scorer checks hashes, identity, matched-cell completeness, admission and controls. It uses the original weights and keeps missing cases unresolved. An official Master run still needs an independently pinned activation registry and its complete qualified cohort.

Use `python scripts/qualia_v3_full.py ceiling public-registry.json REGISTRY_SHA256 ceiling.json` to calculate the ceiling of an independently pinned campaign. The registry schema is `qualia.v3.activation.v1`. It includes `rubric_sha256`, `campaign_id`, `holdout_commitment_sha256`, `holdout_algorithm` and `blind_master_seed_count`. The `cases` map covers every rubric entry. A qualified entry gives `status: "qualified"`, `qualification_receipt_sha256`, `runner_sha256` and `generator_sha256`. An unavailable advanced entry gives `status: "unimplemented_engine_capability"`. This check calculates the ceiling from the pinned case list. It cannot create qualification receipts.

The full engine and qualification requirements are listed in [Tier B and Tier C engine hooks](TIER_B_ENGINE_HOOKS.md).
