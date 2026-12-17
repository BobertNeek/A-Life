---
name: weight-space-workbench
description: Trace, edit, train or certify A-Life N2048 brains with hot_weight_workbench.
---

Keep source checkpoints immutable. Pin checkpoint, workbench and evaluator hashes. Compare baseline and candidates on matched builds, hardware, seeds and horizons.

- **Diagnose** with matched activation and decision traces. Reconstruct all six motor logits. Rule out world, physics, chemistry and scorer errors. See the [atlas](references/n2048-atlas.md) for indices, ATP and mask coverage.
- **Design** from [circuit patterns](references/weight-space-patterns.md). Inspect occupancy and exact base bits. Preserve resting behavior and measure cost on controls. Check mirrored, shifted and unfamiliar conditions.
- **Patch** using the [protocol](references/workbench-protocol.md). Each patch replaces against revision zero. Omitted fields restore the base, while missing nested vNext fields take schema defaults. Before protected PPO supply an audited framework mask and verify counts before collection. Missing or null masks train all synapses, including speech.
- **Preflight** with `python -B .codex/skills/weight-space-workbench/scripts/inspect_recipe.py validate <recipe.json> --base <checkpoint>`. Add `--template` for saved templates. Offline validation cannot prove live revision or export eligibility.
- **Screen** with biochemical ATP, zero controlled GPU time and active plasticity. For batching, hardware sharing or promotion read [execution](references/parallel-execution.md). CPU replay and short runs support hypotheses only.
- **Certify** a cold export and fresh reopen before full matched live trials. Verify the export receipt, `cold_verified` and `source_unchanged`. Check vNext-only export restrictions. Keep mutation-free training separate from qualification. Promote only when authorized.
