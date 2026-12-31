# Workbench execution

## Local GPU

Use the lab's `lab_gpu_access.lab_gpu()` when sharing the Windows adapter. Respect the FIFO lock, stop markers and >10 GiB free on both system and lab drives. Recheck foreground games during runs. On player activity or stop, yield only owned GPU work, keep completed cohort outputs resumable and return 75 where the runner expects it. Write results via sibling temporary files and atomic replacement.

## Resident sweeps

- Reuse a daemon. At revision `"0"` capture zero-step cuts for pinned source reuse. Release unused cuts before 128. Group rooms by decision and world-tick horizon.
- For genetic changes use `patch_weights`, `evaluate`, `reset_weights` with returned revisions. For a stable genetic policy use `evaluate_population` for dendritic, sparse or vNext alternatives. Omitted candidate fields inherit the current policy. Keep `kv_scratchpad_enabled` constant.
- Check capabilities and actual admitted slots. For R rooms fitting the device, pack at most `floor(admitted_slots / R)` candidates per wave, 256 per call. Allow for the second backend opened by PPO. Measure memory before adding workers.
- Budget **128 MiB per complete JSON response**, including all waves. Measure serialized bytes for representative full-length single pairs with identical flags. A starting cap for rooms times candidates is `floor(96 * 1024**2 / largest_sample_bytes)`. Recheck after changing traces, rooms or horizons. On response capacity errors split read-only evaluations from the same cut, retaining IDs. If one pair exceeds the limit, reduce optional traces or report the limit. Never retry a mutation blindly.

### Verify reuse and size a wave

Capture the room families before changing revision. A reset restores weights but advances the revision. Check `pinned_same_slot`, `reused_source_slots_across_cuts` and the submission telemetry on the calls that should reuse state. If they disagree with expectations, inspect the cut, genetic changes and scratchpad settings before adding workers.

For example, 64 admitted slots and six rooms allow ten candidates in one wave. With a largest sampled response of 2 MiB per room and candidate, the 96 MiB target allows only 48 pairs across the entire call. Send eight candidates, retain their IDs, then send the rest from the same cut. If the room set itself exceeds the admitted slots, split it into compatible groups. Keep the same controls in comparisons and account for any repeated rooms.

Run previously failing cases early to reject regressions cheaply. Include the long horizons and held-out rooms before claiming a gain. Keep fast rejection separate from the full qualification run.

## Parallel work

Reuse captured traces for CPU fitting. Isolate outputs, bound CPU threads and verify combined edits on GPU. Use additional agents or paid runtimes only within scope.

For authorized Colab shards, verify real NVIDIA Vulkan on each adapter and reject software rendering. Check the installed ICD path. Match SLM settings, hardware and binary hashes across comparisons. Assign long cohorts first and release only runtimes created for this job, including on failure.

## Island promotion

After cold reopen, run three full matched rounds on the same seeds, alternating candidate/base order by round and seed. The historical development pair was 21419 and 53047. Use the current evaluation protocol for qualification. Do not substitute prefixes, synthetic fits or cached scores from another build.

Require matching room and island revisions, unchanged checkpoint and binary hashes, zero premature reproductive drive and the applicable qualification gates. Verify the export receipt. For authorized promotion back up the previous working base, then atomically replace `working-base.json`.
