# Weight-Space Circuit Engineering Patterns & Anti-Patterns

Distilled from `D:\Qualia-Local-Lab-20261128\LAB-NOTEBOOK.md` (`R44 -> R82+`), `SIM-MEMORY.json`, MIT CSAIL *Sparks of Weight-Space Programming*, and the live `R56–R82` recipe codebases.

## 1. Proven Weight-Space Circuit Patterns

### 1.1 Zero-Referencing Sensory & Chemical Inputs (`referenced()`)
Raw sensory and chemical neurons (`0..271`) sit near a resting potential (~`-0.406`) that can shift between saved adult bodies and fresh juvenile founders. Always cancel common-mode offset against resting reference neuron `0`:

```python
def referenced(values: dict[int, float]) -> dict[int, float]:
    assert 0 not in values
    return {**values, 0: -sum(v for k, v in values.items() if k < 272)}
```

- When adding a new veto input `(src, w)` to an existing branch, compensate its resting contribution: `threshold += w * base_src` so dormant behavior stays bit-identical.
- Route new logic through **verified unoccupied, 0-outgoing, negative-resting** cells (check both `target` and `inputs` across all existing branches and CSR outgoing edges before claiming a cell).

### 1.2 Empirical Null-Space Projection & Paired Neutral-Reference Cancellation
Never add unprojected motor-decoder weights directly — they shift logits on protected rooms and break chaotic mazes. Use one of two exact preservation techniques:

1. **Full Empirical Null-Space Projection (Evacuated Driver Neuron):**
   - Pick an unused/evacuated neuron `d` in the target decoder family (e.g., `n1784` Approach, `n1819`/`n1820` Contact, `n1872..n1876` SpeechPayload).
   - Collect activation matrix `A_base` across protected baseline rooms (`frozen-29`, quiet controls, foraging).
   - Given desired delta `driver_delta` on `d`, solve least squares `C @ w_c = -A_base[:, d] * driver_delta` over all compensator neurons `C` in the same family (`13–21` compensators -> residual `0.002–0.011`).
   - Result: baseline logits stay invariant (`0` frozen regressions) while `d` has full authority when its coincidence branch fires.
2. **Paired Differential / Neutral-Reference Cancellation (Lightweight):**
   - Pair any motor edit on `cell` with an equal-and-opposite weight delta on a same-family resting reference neuron (e.g., `1782/1790`, `1792/1796`, `1838/1829`, `1813/1815`, `1776/1788`). When both sit at resting baseline, contributions cancel to `0`.

### 1.3 Dendritic Branch Hygiene & Budget Folding
- Hard limits: `<= 512` branches total, `<= 16` branches/target, `1..=32` inputs/branch, sorted by `target`.
- **Fold before adding** if a hub saturates (e.g., `R62` folded `n1648` `kv_write_gate` from `16/16` down to `6/16` via 0-hop wildcard triggers + a dedicated 0-outgoing collector `n1612 -> n1648`, freeing 10 slots for RL).
- **Keep branch count compact and gated:** replace 24–33 cell shift-register delay chains (which burn live ATP) with **1–2 cell self-recurrent leaky integrators** (`gate(cell, thr, gain, {cell: w_self})`) gated off by pain, contact, food scent, or low ATP.
- **Scale branch weights for response speed** relative to the `0.25` membrane leak (e.g., `scale = 64.0`) when a reflex must flip within 1–2 microsteps (pain flinch, obstacle turn), and check that `tanh(excess)` saturates cleanly at the intended threshold.

### 1.4 Two-Stage Transient Filters & Lagged-Follower Transitions
- **Reject `t=0` microstep noise** with a 2-stage gate (`stage1 -> stage2`) instead of a single low-threshold branch.
- **Never threshold raw high-gain hormone differences** (e.g., `dopamine - oxytocin` `269 - 270`): in `R75`, a `0.0141` resting offset froze newborn hatchlings permanently in `Rest`. Instead, build a **lagged-follower transition detector** (a slow recurrent cell tracking a drive, compared against the live drive) — e.g., evenly spaced falling-hunger rungs (`.204..0.384`) or falling-loneliness contact detectors — and test across shifted baselines (`±0.03`).
- **Coordinate `Rest` with standing still:** choosing `Rest` and `StepForward` on the same tick cancels recovery (`R69`). Gate stillness (`-Approach` / `-Forward`) tightly to post-meal satiation or quiet rest, with immediate pain/hunger override so the creature never sleeps through pain or starves while resting.

### 1.5 Demixing Superposed Sensors & Inverting `tanh` Compression
When a physical cue sits on a superposed or saturating receptor (e.g., `R79` peer odor: sensor `33` = `depth + left_peer_odor`, sensor `18` = `depth`, sensor `34` = `right_peer_odor`), subtract the confound and invert steady `tanh` compression with a 2-term `tanh` fit to `atanh(x) + x^2` across `((33, +1), (18, -1), (34, -1), (0, +1))` (`runs/R79-forage/social/cohesion.py:43-49`).

### 1.6 Exact L/R Mirror Symmetry & Mutation-Safe Receptor Aliasing
- **Tied mirror weights (`F ± S`):** For left/right steering targets (`1770` vs `1772`, `1777` vs `1779`), tie symmetric forward components (`F`) and anti-symmetric steering components (`±S`) across mirrored depth-ray and bilateral-odor pairs (`route79.py:50-59`).
- **Mutation-safe receptor aliasing (`early_route.py`):** Offspring mutations can drop late-ranked sensory receptors (e.g., tail of 66 Vision / 16 Smell assignments, losing receptor `58`). Audit receptor assignments across mutated offspring and alias tail reads onto early, independent, exact same-lane copies (e.g., `58 -> 131`) — zero extra neurons or branches, bit-identical on founders, resilient across generations.
- **Decouple mutation noise during development:** Train and ablate cleanly with mutations disabled only to isolate brain bugs (like basal-hunger mutation faults), then **always** re-validate and promote under normal mutations.

### 1.7 Hybrid Workflow: Offline Surrogate / RL → Exact Circuit Compilation (or WSP → PPO)
- **Offline PyTorch fit → Dendritic compilation (`cast_rl.py`, `crest.py`, `route79.py`):**
  1. Fit a compact differentiable policy (2–24 parameters) on recorded GPU candidate margins or a fast vectorized physics simulator (keeping control/rehearsal frames in the loss!).
  2. Compile the fitted parameters into a handful of zero-referenced, pain/contact-guarded dendritic branches (`assert len <= 512`, `<= 16/target`, pristine scratch cells).
  3. Treat offline accuracy as **unverified** until proven in live closed-loop GPU rooms + 3-round Island runs (offline winners often miss distant meals live!).
- **WSP Structural Warm-Start → Bounded WGSL PPO / Block-ES:**
  1. Install a zero-drift `v11_sparse_edges` relay or evacuated circuit with `0` baseline regression.
  2. Run a full BFS multigraph cone audit on the `qualia.framework_mask.v1` JSON (lock speech, `MemoryContext`, `Avoid r=5` leak cone, `2016..2031` semantic-role cone, `Social -> Ingest_TP`, `Speech -> Ingest`).
  3. Train in bounded steps with rehearsal of protected rooms (`CLEAR` / Tier-0a self-antigen gate) and `ppo_rollback` on regression.

## 2. Causal Debugging Checklist (Before Writing Any Edit)

1. **Reconstruct logits first:** Multiply recorded `activations` by inherited decoder weights (`median error 0.03–0.37` on logits in the thousands) to see *which exact neuron and feature lane* won and by how much margin.
2. **Trace first divergence:** Compare `(selected_action_id, selected_target_entity_id, motor_indices[0..6])` tick-by-tick on matched A/A cuts.
3. **Check all 6 motor channels + world execution receipts:** A creature can choose `Forward + Ingest` for 104 consecutive frames while making zero progress because its forward grip lands 26 cm inside a boulder (`headless.rs` rejects overlapping pickup), or `602` head-look beats `605` body-turn.
4. **Verify sensory truth before blaming weights:**
   - Did a wall/peer/distant teacher pollute `smell_chemistry`?
   - Is a held item (`n105` high) occluding lower vision depth rays and triggering false wall-avoidance?
   - Did low `Locomotor.energy` slow walking below a stall threshold, firing false-collision spin turns?
   - Does a room harness pin a drive artificially (e.g., `loneliness = 0.08`) that never occurs on the real Island (`min = 0.276`)?
5. **Run full-horizon remove-one ablation on multi-module merges:** Short 32-tick prefixes hide late interference (`Doorway t=329/416`, `u_detour t=3452`, Island fruit regrowth at `9,600` ticks). Never skip full horizons when diagnosing interference.

## 3. Explicit Anti-Patterns (Hard-Won Failures)

| Anti-Pattern | Observed Failure | Do Instead |
|---|---|---|
| **TIES / DARE weight merging** | Collapses low-magnitude calibrated weights and multi-step precision to ~0%. | Replay WeightCode recipes on the active anchor, use disjoint support, or apply orthogonal projection. |
| **Global recurrence gain > 1.4×** | Locks agents into brittle attractors and destroys maze backtracking. | Use dedicated 1–2 cell finite-state latches with explicit reset gates. |
| **Dev-only LP / surface fitting** | `R58` `silence_lp` hit 100% Dev while collapsing Blind `express-refer` `76.6% -> 12.0%`. | Use mirror-symmetric, rotation-invariant geometric cues; test unfamiliar recolored surfaces. |
| **Ungated dendritic delay chains** | 24–33 branches burn real ATP and trap creatures in closed 5 m loops. | Use 1–2 cell leaky integrators with `gated_only_dendritic_atp=true` or `v11_sparse_edges`. |
| **Frozen-plasticity-only screening** | Active vs. frozen plasticity diverged on `1,834 / 5,888` decisions (`28/42` rooms). | Always screen and certify with `plasticity_mode="active"`. |
| **Single-trial Island promotion** | Live GPU timing variance flips single-pair totals by `±3–6` pts. | Require 3 matched alternating-order live Island rounds on identical frozen binary hashes. |
| **Short-horizon offline sim blind spot** | 6,000-tick search sims missed `9,600`-tick Island fruit regrowth, penalizing patch-return. | Match real Island timescales (`18,000` ticks, bite counts, regrowth) in diagnostic sims. |
