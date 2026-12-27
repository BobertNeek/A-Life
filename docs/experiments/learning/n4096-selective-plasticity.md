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

The original recruitment audit started at `ec60b8cff2a1a8336a1b6e999ff1738f03b60703`.
The bundled compiler inputs produced 32,768 inherited rows. None used
disabled receptor index zero. All 32,768 expansion rows began with zero
alpha and receptor index zero. The recruitment test covered 23,040
non-inhibitory recurrent peers and checked their endpoints and receptor
identities against the original. It excluded 8,192 decoder rows and 1,536
lateral inhibition rows. No rows are recruited implicitly.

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

For the controlled N4096 comparisons a validated checkpoint supplies matched eligibility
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

## Can a recruited peer generate its own eligibility?

At `310088e5`, the [growth compiler](../../../crates/alife_core/src/phenotype/migration.rs)
sets all 2,048 added neurons' update gains (`leak`) to zero. Recruitment
changes only alpha and the receptor index. The [recurrent kernel](../../../crates/alife_gpu_backend/shaders/closed_loop_recurrent.wgsl)
therefore retains each neuron's zero initial activation on every microstep,
even with a chemical threshold shift. Both endpoints of every recruited
peer are in this half. Their [eligibility increment](../../../crates/alife_gpu_backend/shaders/closed_loop_eligibility.wgsl)
is the product of the source and target activations. From a clean start
the predicted support is **0 of 23,040**. This is a code-level prediction.

Run the [unseeded hardware comparison](../../../crates/alife_gpu_backend/tests/gpu_contracts/selective_natural.rs)
separately to measure that prediction.

```powershell
cargo test --locked -j 2 -p alife_gpu_backend --features gpu-tests,n4096-selective-plasticity --test gpu_contracts -- selective_plasticity::natural::r86_natural_reserve_eligibility_and_restore --exact --nocapture --test-threads=1
```

Both arms start from the certified compiler inputs and separately transported
wiring. They see the same four terrain actions and three observations with
an audible cue, silence, then the cue again. Decisions precede successive
metabolic boundaries at ticks 1001, 1007 and 1013. The unchanged migration
exposes its staged traces before discarding each decision. The recruited
copy protects all 32,768 inherited rows and seals its GPU-selected commands
against the body's measured one-tick changes. No world action is executed.
There are no injected body events, chemical overrides or seeded traces.

The test reports active neurons, scheduled peers, coactivity, eligibility,
credit lanes and actual fast-weight changes. It checks inherited traces as
a positive control, verifies protected banks after each commit, and compares
the entire restored checkpoint and live topology after rebuilding the plan.
This probes passive physiology and neural support only.

## Does interoceptive recruitment produce repeated native updates?

After the unchanged migration, call
[`SelectivePlasticityPlan::compile_grounded_reserve`](../../../crates/alife_core/src/phenotype/selective_plasticity/grounded.rs)
with the same authenticated inputs, optional target mask, source rows
`[6656, 6704]` and `ReserveInput::Interoceptive { postsynaptic_lane: 6 }`.
Keep the recipe for recovery. All inherited rows stay protected. The R86
rows carry hunger and fatigue to one lower reserve cell. A separate brain
ATP afferent reaches that same cell. The experiment copies the two source
encodings to their upper homologues and taps the existing ATP lane directly
at the upper target. It copies only the three homologous update gains.
The original scales, clamps, weights and addresses stay intact. The new
sensor assignments and gains enter the research phenotype hash.

The [hardware test](../../../crates/alife_gpu_backend/tests/gpu_contracts/selective_grounded.rs)
compares ordinary migration, receptor recruitment alone, the same gains
without new inputs, and the full recipe. The gain-only control can respond
to background chemical thresholds. Four silent observations span consecutive
metabolic boundaries. Each learning arm seals the same passive body changes
without a physical world action. The test requires repeated coactivity,
eligibility and fast-weight changes distinct from the gain-only control
on both rows. It compares both protected weight banks, inherited activations,
motor choices and every candidate logit, then checks exact recovery with a
rebuilt plan. The isolated circuit has no action readout. Even a positive
result cannot establish a behavioral benefit or admission to gameplay.

```powershell
cargo test --locked -j 2 -p alife_core --features n4096-selective-plasticity --lib grounded_reserve -- --test-threads=1
cargo test --locked -j 2 -p alife_gpu_backend --features gpu-tests,n4096-selective-plasticity --test gpu_contracts grounded_reserve -- --nocapture --test-threads=1
```

## Do acquired weights affect a later response?

The [paired GPU test](../../../crates/alife_gpu_backend/tests/gpu_contracts/selective_recall.rs)
gives two cold copies the same eight passive observations. One consumes the
first four measured transitions. Its control discards pending eligibility.
Both discard credit through three intervening observations and the held-out
eighth probe. No acquired bank or activation is edited.

At the seventh boundary each arm forks with identical activations, neuron
homeostasis, topology and scheduler state. One branch runs native neural
sleep consolidation before the probe. The other stays awake. Both probes
must reproduce exactly in fresh GPU sessions after restoring their respective
checkpoints and replaying the same pressure. This exercises detached neural
recovery, without a world save or a simulated night.

Read `output_delta` as exposed minus control or, for `consolidation`, slept
minus awake. When `matched_history=false`, target activity can carry over
from a previous frame. The within-arm sleep contrast holds that history
fixed and measures the combined effect of fast decay and lifetime transfer.
The two recruited rows are outside replay capture. Neither contrast requires
a nonzero effect. Every other cell, protected weights, candidate logits and
motor choices must remain unchanged across the paired probe. The circuit
has no action readout, so these measurements cannot establish better behavior.

```powershell
cargo test --locked -j 2 -p alife_gpu_backend --features gpu-tests,n4096-selective-plasticity --test gpu_contracts -- selective_plasticity::natural::recall::r86_grounded_recall_after_intervening_frames_and_sleep --exact --nocapture --test-threads=1
```
