# Large4096 drive memory experiment

This opt-in readout tests whether a grown brain can use the different physiological consequences of an action. A remembered meal can have relieved hunger and increased pain. Both signals reach the existing memory decoder. Neither selects an action on its own.

## Run the research path

1. Start with a source admitted by `PhenotypeGrowthMigration::compile_n2048_to_n4096`. Call `with_research_drive_memory()` on that fresh migration **before** creating a GPU slot or transporting state. Keep the returned phenotype and updated target hash together. The original migration and all promoted phenotypes retain their original layout.
2. Use the research GPU insertion or restore entry point. For a pre-growth V2 bank, retain the existing sidecar or call `MemorySidecarState::restore_portable_with_drive_memory` with the new phenotype. A missing vector contributes zero. No old scalar is expanded into an invented measurement.
3. Call `alife_runtime::canonical_preparation::prepare_canonical_frame_with_drive_memory` with the same current chemistry used to construct the draft. It preserves ordinary attention, routing and cognitive projection. A focused GPU harness can instead call `MemorySidecarState::recall_frame_with_drive_memory` on an already routed draft and finalize that recall.
4. Bind the finalized frame and recall with `prepare_memory_context_upload`, bind the organism's receptor effects and dispatch `tick_memory_batch`. Use the ordinary sealed outcome, sidecar observation and learning transaction paths. The extra inputs and their digest belong to that decision.

The experiment does not change production admission, the default founder, migration guards, activity limits or learning rules. It uses the audited family lookup. Approximate recall and the separate joint-membership experiment have no drive-memory mode.

The live growth anchor check continues to use the ordinary layout. The production checkpoint codec and CPU training host still require production classes. A research GPU slot can exercise the offline sampling selector through `tick_memory_batch_training` with the `training-rollout` feature. This supplies a training sample. The new rows still need a fitted readout or an admitted learning rule before a benefit can be evaluated.

## Meaning and units

The source is the measured transition sealed by `experience.rs`. A sample is the **after minus before** difference in normalized drive level over that event. Its range is −1 to +1. There is no division by elapsed ticks. Measurements must match the pre-action state and event ticks. A failed representative action cannot claim a sibling's benefit.

Candidate records retain the ten active deltas. The existing merge uses observation counts. Recall uses the same selected action-family sources and normalized similarity weights as the four ordinary family values. The aggregation uses the same `weighted_drive_delta` arithmetic as diagnostic `predicted_drive_delta`. There is no extra search. The frame context contains its ordinary 16-value rows first, followed by one ten-value row per candidate. Its digest binds both portions.

The GPU orients each expected change toward relief and multiplies by the existing family confidence once. That confidence already includes similarity, retention and any category attenuation. Positive values indicate reduced need or restored ATP. Negative values indicate increased need or ATP loss. Zero can mean no net change, no evidence or a masked channel. The vector is an input to learned weights, separate from biological reward.

| Decoder lanes | Drive order | Positive direction |
| --- | --- | --- |
| 54–59 | Hunger, fatigue, fear, pain, loneliness, curiosity | Decrease |
| 60 | Brain ATP | Increase |
| 61–63 | Temperature stress, reproductive drive, boredom | Decrease |

Reproductive evidence is zero unless both ends of the measured transition and the current creature are post-puberty. Retired drive L10 has no stored component or decoder lane.

## Compatibility and evidence

Only the opted-in class-4 phenotype has 64 decoder input lanes. Its hash differs from the unextended growth template. The lower memory rows, canonical synapse coordinates, persistent address map and weight order are unchanged. Upper duplicates of channels 0–9 read the new lanes. Their inherited weights and alpha start at zero. Channels 10 and 11 retain their original mapping. The combined memory contribution uses the existing candidate gain limit. The same projected values feed selected-row eligibility. Extra width by itself never enables a cognitive projection.

Ordinary banks stay at schema 2. A bank containing drive evidence uses schema 4 and requires explicit research restore. Its per-record, active and staged bank digests cover the canonical drive bits. The V3 joint record format and V4 drive format are mutually exclusive. Existing ordinary saves keep their original fields and bytes.

Run the focused hardware checks with a required hardware adapter and a single test thread.

```powershell
cargo test --locked -j 2 -p alife_gpu_backend -p alife_runtime --features gpu-tests,hot-shaders,training-rollout --test gpu_contracts --test integration research_drive_memory -- --nocapture --test-threads=1
```

Set `ALIFE_REFERENCE_SHADER_DIR` to a complete copy of `crates/alife_gpu_backend/shaders` from base `ec60b8cff2a1a8336a1b6e999ff1738f03b60703` to run the paired comparison on the same adapter. The control tests use measured chemical doses and controlled lifetime weights. They establish signal transport and sensitivity. They do not establish a trained policy, inherited-state migration of a live R86 organism, survival performance or permission to promote Large4096.

### Hardware observation

The Vulkan run used an NVIDIA GeForce RTX 3050 (`10de:2582`) and an unoptimized development profile with debug symbols disabled. The paired reference memory shader had SHA-256 `ace0526896c3d7159280a33a1f0f6d33aa68ac46ef4ca6f4b01cce23698e267c`. These are correctness probes. Run times under concurrent builds are unsuitable for performance comparisons.

Seed 177 produced a family confidence of 0.7809342. The GPU's staged decoder eligibility on a cold bank gave the following values in L0 through L9 order.

```text
0.19523355  -0.09761678  0.04880839  -0.29285032  0.07321258
-0.17082936  0.14642516 -0.21963775   0.122020975 0.29285032
```

The single-target control logit was 0.33379883. Applying a weight of 0.5 to hunger, fatigue or ATP in turn gave 0.43141562, 0.28499043 and 0.4070114. With a second, unfamiliar target the GPU made these choices.

| Readout | Remembered target | Unfamiliar target | Selected |
| --- | ---: | ---: | --- |
| Hunger × 0.5 | 0.43141562 | 0.45676968 | Unfamiliar |
| Hunger × 1.0 | 0.52903235 | 0.45676968 | Remembered |
| Pain × 1.0 | 0.04094851 | 0.45676968 | Unfamiliar |

The training sampler received the same two hunger × 1.0 logits. Two compatible observations used the existing source weights 0.5079886 and 0.49201143. A puberty-crossing event measured +0.34375 in L8 and stored zero. A juvenile recalling an adult memory also received zero in L8.

The N512, N1024 and N2048 memory probes and the unextended N4096 probe matched the reference shader. A founder constructed from the R86 donor, 32,768 trained weights and 512 inherited branches matched its reference selection and all 31 logit bit patterns. With an empty bank, ordinary and extended canonical N4096 agreed on the selection and all 12 logits.
