---
name: weight-space-workbench
description: Diagnose Qualia and A-Life N2048 behavior from activation traces and motor logits, edit neural circuits with patch_weights, audit PPO masks, batch hot_weight_workbench experiments and certify cold exports.
---

Keep source checkpoints immutable. Pin checkpoint, workbench and evaluator hashes. Compare baseline and candidates on matched builds, hardware, seeds and horizons.

- **Diagnose** the failure. Capture activations and decision traces for a failing case and a matched control. Reconstruct all six motor logits with the inherited decoder. A head-look win can suppress a correct body turn. Follow the winning action through the world outcome before attributing the failure to a weight. Rule out world, physics, chemistry and scorer errors. See the [atlas](references/n2048-atlas.md) for indices, ATP and mask coverage.
- **Design** from [circuit patterns](references/weight-space-patterns.md). Inspect occupancy and exact base bits. Choose sparse edges for linear relays, dendritic branches for nonlinear gates and genetic edits for readout tuning. Compare each input at rest and during the event. Subtract a matched reference for tonic inputs, then test that the circuit remains quiet across shifted baselines. Preserve resting behavior and measure cost on controls. Check mirrored, shifted and unfamiliar conditions.
- **Patch** using the [protocol](references/workbench-protocol.md). Each patch replaces against revision zero. Omitted fields restore the base, while missing nested vNext fields take schema defaults. Before protected PPO supply an audited framework mask and verify counts before collection. Missing or null masks train all synapses, including speech.
- **Preflight** with `python -B .codex/skills/weight-space-workbench/scripts/inspect_recipe.py validate <recipe.json> --base <checkpoint>`. Add `--template` for saved templates. Offline validation cannot prove live revision or export eligibility.
- **Screen** with biochemical ATP, zero controlled GPU time and active plasticity. For batching, hardware sharing or promotion read [execution](references/parallel-execution.md). Use CPU replay to fit or reject hypotheses. Replay combined edits on the same anchor and recheck on the live GPU. Short runs screen candidates only.
- **Certify** a cold export and fresh reopen before full matched live trials. Verify the export receipt, `cold_verified` and `source_unchanged`. Check vNext-only export restrictions. Keep mutation-free training separate from qualification. Promote only when authorized.
