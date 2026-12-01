# Running the 36-point Tier A supplement

These public, disclosed trials exercise the 20 case families described in the Tier A implementation plan. The existing frozen and flat-physics runners own the other 15.5 Tier A points. Use a copy of an eligible exact same-individual N2048 Current with its acquired state. The source file is read-only. Keep the original, its ancestry and its pinned digest.

Build both binaries in the tested checkout.

```sh
cargo build --locked --release -p alife_game_app --features hot-weight-workbench --bin hot_weight_workbench --bin qualia_v3_stage
```

Generate the matched rooms, interventions and scorers' object bindings without running any creatures. A fresh output directory is required.

```sh
python scripts/qualia_v3_bench.py prepare CURRENT.alife-checkpoint plans
```

Run the complete disclosed supplement. The default uses public seeds 11 and 29, crossed scene orientation and object allocation. Put outputs on a local fast disk with room for native checkpoint materialization and receipts.

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint results --bin-dir target/release
```

Select one case or group while iterating. The other cases can run independently from the same frozen candidate. `index.json` records which cases were requested. Each case has its own execution log.

```sh
python scripts/qualia_v3_bench.py run CURRENT.alife-checkpoint language-run --bin-dir target/release --cases receive-bind receive-modify --seeds 11
```

**Resident workbench.** The source-relative suite for each seed is in `designs/11.json` or `designs/29.json`. Send its `suite` to `capture_cut` with `biochemical_atp=true` and controlled GPU time `"0"`. Keep that cut resident between patches. Evaluate the same room IDs after every patch, using the manifest decision and world-tick horizons for a full result. The Python modules in `scripts/qualia_v3` expose the same layout, measurement and paired-block functions used by the command. Receipts contain the exact request, native response, revision, hardware and world observations. A short diagnostic window may prioritize edits. Repeat the full horizon before crediting retained behavior.

**Ordinary simulator.** The eight cases concerning drives, native prey and long-term memory use `qualia_v3_stage`. Each stage runs the ordinary saved-life GPU path and writes real body intervals, decisions, speech and a normal checkpoint. The next stage reopens the verified endpoint in a fresh process. The memory-reopen probe also runs an uninterrupted control at the same intervention tick. The source remains intact. Stage outputs retain the requests, receipts and compressed interval evidence. The runner disposes of its temporary world copies. A single persistent daemon cannot exercise biological sleep.

For paired timing experiments, set `controlled_gpu_time_ns` inside the solo `stage` object or at the top level of a population recipe. The normal stage uses measured device time. An explicit zero represents a device without timing pressure. Both modes charge actual neural ATP and use the native heap and saved learning state. Record the setting with each run and compare repeated actions and saved brain banks.

**Interpreting results.** A family weight is the value of that family in the pinned rubric. Generating its plans earns no credit. Inspect the matched positive, opposite and quiet arms together. A creature may lawfully eat in silence. Attribute only the specific command or outcome being tested. Inspect the retained interval and target when a control triggers. Missing native conditions, unrealized drive thresholds, unchanged candidate ordering, invalid endpoint checks and missing arms leave a comparison unresolved. `official_points` remains empty for these public runs. Ranking also requires an independent campaign, complete eligible evidence and the existing frozen contribution.

The transfer test pairs a familiar reference with fresh prop instances, a changed ordinary speaker position and a single cue. It measures behavior on the frozen candidate. Document teaching history separately when attributing a response to a particular lesson. The answer foil addresses a separate social agent present in the same world. Carry admission sweeps a conservative envelope around the body and its held prop through the native terrain. The scorer then joins the directed crossing and settled release to the same custody chain. Danger trials read back pain and temperature and compare the lengths of the native safe routes across controls. Sleep credit requires a biological sleep interval with measured relief.

For an opening check, run the command below. It admits the fixtures, runs one native interval per room, and writes hardware, source and binary pins. The 28 Tier B points and 20.5 Tier C points remain under their separate engine-capability plan.

```sh
python scripts/qualia_v3_preflight.py target/release/hot_weight_workbench CURRENT.alife-checkpoint preflight --seed 11
```
