# N4096 selective plasticity

This experiment asks whether a recruited synapse can respond to chemistry
while a protected synapse in the same lobe retains its acquired weights.
It does not admit N4096 to gameplay or certify a founder.

## Reconstruct a research residence

1. Enable `n4096-selective-plasticity` on `alife_gpu_backend`. Compile the
   N2048 phenotype from its validated inputs, then call
   `PhenotypeGrowthMigration::compile_n2048_to_n4096`.
2. Call [`SelectivePlasticityPlan::compile`](../../../crates/alife_core/src/phenotype/selective_plasticity.rs)
   with that source, inputs, growth result, source protection, optional
   cumulative target mask, and explicit canonical source synapse IDs to
   recruit. Keep these inputs together for recovery. The compiler verifies
   the entire growth result before following either public lookup table.
3. Insert `plan.phenotype()` through the existing research API and restore
   the transported topology. Bind `bind_selective_plasticity` before the
   first decision. Supply current age and the original rate ceilings through
   `set_developmental_plasticity` as the organism develops.
4. On restore, reconstruct the same plan and bind it again before learning.
   Checkpoint formats omit these experimental permissions. Finish or discard
   outstanding learning before switching residences. A bound residence
   rejects imported completed sleep staging and structural insertions that
   would shift its synapse indices.

The bundled R86 founder carries no separate framework mask. With
`SourceProtection::AllInherited` every transported synapse stays protected.
With `FrameworkV1` the strict [training rules](../../../crates/alife_training/src/types.rs)
apply to the original N2048 coordinates. These include neurons 1728–1743
and 1840–1887, every group in `protected_neurons`, and individual entries
in `protected_decoder_edits`. Recurrent rows check the target. Decoders
check both ends and always protect speech payloads. An optional target
mask adds locks in N4096 coordinates. Neither mask grants a steering exception.

Every lobe doubles independently. The growth receipt distinguishes inherited
and reserve synapses even when a new decoder connects back to an inherited
neuron. For each selected plastic recurrent source the compiler looks up the
upper peer by persistent projection, lobe-relative endpoints and duplicate
ordinal. It copies only the receptor index and alpha to a zero-weight peer.
Fixed rows, nonzero inhibitory seeds, decoder recruitment, duplicate requests
and protected targets are rejected. A plan with no remaining plastic rows
also fails. The derived phenotype has its own identity. The original R86
assets, growth output and replay capture addresses stay intact.

## Learning rule

The backend translates the canonical permissions through the same sorted
upload used for dispatch. Each research submission carries one maturation
word and 8,192 words packing eight one-hot permissions each. The shader
rejects malformed roles and invalid ranges before a bank can be published.

Protected rows retain fast and lifetime weights through waking, replay,
normalization, promotion and decay. Eligibility and journal capture still
run. Unprotected inherited rows use the existing receptor rule. A recruited
recurrent row uses the same signed, normalized eight-lane projection `p`,
with a bounded gain during an open critical period.

```text
s = |w6| + |w7|
c = 0 if s = 0, otherwise min(1, |w6 × appetitive + w7 × aversive| / s)
p' = clamp(p × (1 + bias × (1 − maturation) × c), −1, 1)
```

The route's largest open critical-period bias supplies `bias`. Zero credit,
chemical cancellation, no matching receptor, a closed period, and full
maturation all leave the original projection unchanged. Existing rate
ceilings, architectural gains, eligibility, Oja normalization and weight
bounds still apply. Adult learning continues. The inherited replay plan
has no samples for new peers. Their waking deltas can consolidate during
sleep without inventing replay history.

## R86 audit and controls

The starting revision is `ec60b8cff2a1a8336a1b6e999ff1738f03b60703`.
The bundled compiler inputs produced 32,768 inherited rows. None used
disabled receptor index zero. All 32,768 expansion rows began with zero
alpha and receptor index zero. The exhaustive recruitment test found
23,040 eligible recurrent peers and checked their endpoints, rates and
identities against the original. The other 9,728 rows comprise decoder
rows and inhibitory seeds. No rows are recruited implicitly.

| Target lobe | Original neurons | Inbound rows | Recruitable peers |
| --- | ---: | ---: | ---: |
| PerceptualIntegration | 256 | 0 | 0 |
| InteroceptiveMotivational | 128 | 0 | 0 |
| SocialCommunication | 256 | 0 | 0 |
| MultimodalAssociation | 256 | 2,048 | 2,048 |
| TemporalPredictive | 448 | 16,384 | 12,288 |
| MemoryInterface | 256 | 1,536 | 1,536 |
| WorkingContextExecutive | 128 | 2,304 | 2,304 |
| ActionPlanning | 224 | 9,472 | 3,840 |
| FlexibleReserve | 96 | 1,024 | 1,024 |

The [native tests](../../../crates/alife_gpu_backend/tests/gpu_contracts/selective_plasticity.rs)
reconstruct the donor with 512 dendritic branches and 18 VNext edges.
The R86 control records three full-workload terrain decisions, all four
candidate logits, motor selections, waking receipts and weights, sleep
promotion and replay, both active banks and a post-sleep checkpoint.
The checkpoint is restored into a fresh GPU session.

For the N4096 comparisons a validated checkpoint supplies matched eligibility
traces of 0.625 after one sealed outcome. A second real measured outcome
provides credit. The experiment varies receptor activation, the mask and
developmental state while keeping the task fixed. These controls test the
learning rule. They cannot establish that a dormant circuit produces its
own eligibility, improves foraging, or passes survival qualification.

```powershell
cargo test --locked -j 2 -p alife_core --features n4096-selective-plasticity --lib selective_plasticity -- --nocapture --test-threads=1
cargo test --locked -j 2 -p alife_gpu_backend --features gpu-tests --test gpu_contracts selective_plasticity -- --nocapture --test-threads=1
cargo test --locked -j 2 -p alife_gpu_backend --features gpu-tests,n4096-selective-plasticity --test gpu_contracts selective_plasticity -- --nocapture --test-threads=1
```
