
# Running the full rubric

Qualia v3 reserves 100 points. Tier A contributes 51.5, Tier B contributes 28, and Tier C contributes 20.5. The published native supplement covers 36 of the Tier A points. The frozen and flat evaluators cover its other 15.5.

Generate the case inventory for the whole rubric.

```sh
python scripts/qualia_v3_full.py inventory qualia-v3-inventory.json
```

The inventory lists each case's fixed budget, controls, four cumulative milestones, and required native measurements. The Tier B/C evaluator checks each matched control and exposes missing observation or producer errors per seed. Tests exercise these rules across every advanced case.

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

The ordinary stage runner also accepts `food_reversals` for learning experiments. Each entry declares a world-tick `offset` and a `changes` list with observed object `label`, `nutrition`, and `ingestion_pain`. The whole batch applies before observation at that tick. The object IDs, appearance and positions stay stable, and later intake uses the ordinary ingestion path. The stage records the applied IDs and the episode saves the changed food contents. A complete `learn-reverse` result additionally needs the matched baseline, post-switch probes and unrelated skill control.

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

The remaining native mechanisms are listed in [Tier B and Tier C engine hooks](TIER_B_ENGINE_HOOKS.md). For example, the speech case needs a native grammar and nonce enrollment, the tool cases need committed object-to-object effects, and the efficiency case needs a rendered reference-hardware population. The current public runner has no default producers for these cases.
