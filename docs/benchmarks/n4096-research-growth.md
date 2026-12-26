# Detached N2048 to N4096 research migration

Use this for the four [forward expansion checks](../BRAIN_SCALING_AND_EVOLUTION_PLAN.md#3-forward-expansion-without-rollback-n2048--n4096-and-beyond). Keep live survivors at their current tier until promotion gates pass. The command works on a detached neural record. It never opens a world, inserts a resident, trains, writes a game save or registers a production class.

## Reproduce and verify

Run from the repository root in PowerShell. Each migration needs a new output directory. Verification only reads files.

```powershell
$env:TEMP = $env:TMP = 'E:\Dev\tmp'
$env:CARGO_TARGET_DIR = 'E:\Dev\cargo-target\qualia-night-core'
cargo build --locked -j 2 -p alife_training --features research-growth --bin n4096_growth
$growth = Join-Path $env:CARGO_TARGET_DIR 'debug\n4096_growth.exe'
$out = Join-Path $env:TEMP ('n4096-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $out | Out-Null
& $growth migrate r86 "$out\r86"
& $growth verify r86 "$out\r86"
& $growth migrate fixture "$out\fixture"
& $growth verify fixture "$out\fixture"
& $growth verify "$out\fixture\source.json" "$out\fixture"
```

Use an independently retained source for an integrity check. Reopening `source.json` from the same bundle checks repeatability. A coordinated rewrite of both source and output is detectable only with an independent reference. The `r86` selector checks the certified [compiler inputs and inherited wiring](../../assets/founders/standard-n2048-r86/README.md) by SHA-256 before compiling. The separate donor genome is a diploid breeding asset outside the neural record.

For a previously detached N2048 snapshot, `SealedBrain::from_snapshot` verifies its physical plan against the original compiled phenotype and binds the checkpoint digests. Keep the typed `v11_checkpoint` from that same plan. Do not supply a world checkpoint.

Replace `r86` with a path to a `qualia.n2048_research_source.v1` JSON file for a custom detached input. The [typed contract](../../crates/alife_training/src/research_growth.rs) and `fixture/source.json` show the representation. Supply `--mask path\to\framework.json` to **both** commands for a source without an embedded framework mask. Unknown fields, unsupported schema versions, invalid coordinates, inconsistent physical dimensions, digest mismatches and pending transactions are errors. Each input file is limited to 128 MiB. Preserve the original input for recovery. Discard an interrupted output and retry in a fresh directory.

| File | Contents |
| --- | --- |
| `source.json` | Typed N2048 compiler inputs with the exact candidate asset and original policy provenance, v11 state, optional framework mask, sealed banks and optimizer |
| `growth.json` | Unpromoted compiled phenotype and address receipt, remapped v11 checkpoint, optional banks and optimizer, source digest, both physical plan digests and probe results |
| `inherited-wiring.json` | Remapped germline when stored separately, as in R86. Embedded templates stay in the genome. |
| `framework-mask.json` | Carried `qualia.framework_mask.v1` when supplied |
| `inherited-stratum.json` | Cumulative v1 policy with explicit freeze entries for all 32,768 inherited synapses |
| `proof.json` | Compact identities, SHA-256 for each payload, counts and measured comparisons |

Verification reconstructs every file from the named source, compares exact bytes and file membership, then checks the typed codecs. Use the complete bundle. N4096 compiler inputs alone cannot regenerate a learned brain. The N2048 foundation asset, birth digest and policy version belong to the original ABI. The grown phenotype contains the learned coefficients at their new addresses and gets its own hashes. The optimizer retains the original foundation digest. No new production `FoundationId` is assigned.

## Address and capacity contracts

Each of the nine lobe starts doubles. A packed neuron at `start + ordinal` moves to `2 * start + ordinal`. The compiler verifies persistent addresses, exact weights and alpha bits, receptor indices, expression withdrawals, sensor assignments, dynamics and replay bindings. Lobe-relative tile numbers, route IDs, head lanes, token IDs, KV matrix indices and historical work receipts keep their original meaning. Both gate IDs move even when KV is disabled. Branch input order and edge multiplicity are significant. Structural candidates and connections keep their scores and ages.

| Capacity | N2048 | Research N4096 |
| --- | ---: | ---: |
| Recurrent | 24,576 | 49,152 |
| ActionCandidate | 3,072 | 7,168 |
| SpeechPayload | 1,024 | 1,024 |
| MemoryContext | 4,096 | 8,192 |
| Total before structural edits | 32,768 | 65,536 |
| R86 branch allowance | 512 | 1,024 |
| Hard branch limit | 4,096 | 8,192 |
| Sparse vNext edge limit | 1,024 | 2,048 |

The new half starts with zero leak, zero weights, zero alpha, the disabled receptor and empty acquired banks. A zero genetic weight on a strictly inhibitory route is permitted only in a silent upper-to-upper research row. Limits remain 16 branches per neuron and 32 taps per branch. The original classes keep their storage limits. The untagged branch list is bounded by the largest supported shape, then checked against its owner. The detached migration also checks the expressed branch count against the genome's allowance, as native restore does.

The [speech ABI](../../crates/alife_core/src/language.rs), [CPU decoder](../../crates/alife_training/src/cpu/input.rs) and [closed-loop decoder](../../crates/alife_gpu_backend/shaders/closed_loop_decode.wgsl) use motor offsets 128 and 160 for the source and target banks. They reuse 32 inputs and 32 outputs, with eight act lanes, eight token bits, emit and stop gates, and fourteen recurrent lanes. The same head can emit six tokens. The [foundation training kernel](../../crates/alife_training/shaders/foundation_train.wgsl) also uses the existing bank. A second bank would require an ABI change. This migration does not enable N4096 GPU training.

[Framework v1](../../crates/alife_training/src/types.rs) protects every array in `protected_neurons`. `motor_protected` is the hard exception to unlocking approach steering. `protected_decoder_edits[].index` identifies a canonical synapse, even for a recurrent row. Optional `source` and `target` fields must match it. `lock` may be omitted or `freeze`. The verifier compares permissions with steering locked and unlocked. The cumulative file freezes inherited rows explicitly because some fresh memory rows still write to inherited outputs. A completely frozen policy is valid for transport. An optimizer stage still requires a trainable row.

The [bank transport](../../crates/alife_training/src/research_growth/banks.rs) accounts for structural inserts in target-major CSR order. It compares both activation sides, both lifetime and fast weight banks, both eligibility banks, homeostasis, generation counters, replay spans and the entire physical journal. The physical plan digest excludes mutable v11 state by design, so the research seal also binds that state by SHA-256. Offline AdamW weights, moments, integer update ages and stage permissions travel separately from runtime deltas. New coordinates start at zero and remain outside the old stage.

## Evidence boundary

The [probe](../../crates/alife_training/src/research_growth/probe.rs) runs the opt-in CPU replay implementation on both compiled graphs. Six controlled ticks include all eight action families, route throttling, nonzero threshold shifts, speech stimuli and KV write and reset opportunities. It compares inherited activations and metabolic load after each microstep, final per-tick EMA, unclamped memory readouts, logits, speech, dendritic cost and KV history. It also checks every reserve neuron for activation, EMA and metabolic load. An optimizer probe uses its own weights in a separate replay.

R86 supplies actual trained weights and extension wiring. Its germline has no acquired banks, replay traces or framework mask. The synthetic v5 fixture adds a non-default memory bound, inherited orientation, grip, regional expression, structural state, learned banks, KV contents, replay, masks and integer optimizer ages above 16,777,216. The two inputs exercise different claims. CPU replay and fixed-slot packing cannot establish gameplay performance, GPU execution parity or promotion eligibility.

## Run the checks

The first two commands need no hardware adapter. The second runs the migration, CPU replay, extension capacity, command-line rejection and WGSL validation tests. The last command requires a hardware adapter. It uses the existing isolated research insertion and restore APIs, three synthetic perception frames with empty recall, and explicit eligibility discard after each tick. It also checks that ordinary production insertion rejects the larger tier.

~~~powershell
cargo test --locked -j 2 -p alife_core --lib -- phenotype::migration --test-threads=1
cargo test --locked -j 2 -p alife_training -p alife_gpu_backend --features alife_training/research-growth --lib --test cpu_contracts --test research_growth_cli -- research_growth abi_wgsl --test-threads=1
cargo test --locked -j 2 -p alife_training --features research-growth,gpu-tests --test research_growth_gpu -- --test-threads=1 --nocapture
~~~

The [hardware comparison](../../crates/alife_training/tests/research_growth_gpu.rs) checks both activation sides, both homeostasis values per neuron, reserve silence, action selection, confidence, selected logit, factorized motor choices, speech, dendritic work, throttle and KV state. The synthetic checkpoint also exercises native restoration of both physical bank sets before dispatch. This setup measures the embedded policy under matched inputs. It supplies no survival, lifetime-learning, speed or production-readiness result.
