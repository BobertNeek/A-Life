# Current status

Source integration snapshot as of **4 December 2026**. Source integration is not a new hardware run or playtest; dated measurements live in [Evidence](EVIDENCE.md).

## Integration summary

| Area | Status | Notes |
| --- | --- | --- |
| GPU closed-loop cognition | Integrated | WGSL encoding, recurrent dynamics, signed action/speech decoding, credit-gated Oja fast plasticity, sleep consolidation, batched training capture |
| World, biology & aging | Integrated | Grounded terrain sight, unscored candidates, hands-on Eat/Play prep, progressive organ wear & aging (default-on in New Game; `--disable-age-death` opt-out) |
| Production voxel shell & UX | Integrated | Lantern Garden wordless UX: 7-control care dock (`E/C/J/K/V/B/Enter`), familiarity, kinship album (`Y`), lantern pear orchard + survey (`F6`), field signs + fieldglass (`Z`), field camera (`F5`), rattle play, grounded landmarks, island geology |
| Save/load & archives | Integrated | `GeneticRebuild`, `DurableLearnedFounder`, `ExactResume` (digest-bound GPU checkpoint); birth archive precedes GPU admission, final life archive precedes retirement |
| Offline training & evaluation | Integrated | GPU foundation trainer + opt-in native CPU backend (exact weights/moments/integer ages), single-current checkpoint workflow ([training/current-checkpoint.md](training/current-checkpoint.md)), lifelong habitats harness ([benchmarks/qualia-lifelong-habitats.md](benchmarks/qualia-lifelong-habitats.md)) |
| 50 creatures @ 20 FPS | **Unmeasured** | Target hardware (`i7-3770K` / 32 GB / `RTX 3050` 8 GB, 1080p) not yet measured on current `HEAD` |

## Cognition & training details

- **Decoders & sign policy:** Signed `ActionCandidate` and `SpeechPayload` readouts survive compilation and offline training. Legacy/V2 recurrent `MotorProposal` genetic weights stay nonnegative; opt-in fresh `N2048ExperimentalGraphV3` permits signed recurrent `MotorProposal` weights (incompatible with V2 checkpoints).
- **Action families:** `Play` uses `Other`, `Grab` uses `Contact`, preserving physical lanes (including angular speed). Non-contact `Avoid` uses spatial bearing under danger urgency; object chemistry/temperature remain contact observations.
- **Orientation:** Opt-in schema-2 independent orientation (`with_independent_orientation_v2`) separates `Look` sampling from locomotion; not enabled by default and not a navigation policy.
- **Plasticity:** Waking Oja normalization scales by `abs(local_third_factor * credited_eligibility)`; zero local credit preserves genetic/lifetime weights.
- **Language & SLM:** Spatial world speech with optional local SLM surface translation. The SLM developmental-prior service is offline-only and never wired into live gameplay cognition.
- **Retired paths:** Former synthetic evolution, active-battery, and Era 1/EI runners are retired (preserved in Git history).

## Known limits & unmeasured behavior

- **Needs live hardware verification:** Full autonomous family lifecycle (birth → learning → reproduction → ageing/death → archive → fresh-process reload), rendered controls, and human first-time playability on current `HEAD`.
- **Presentation limits:** Dynamic overlays and some VFX triggers still derive from launch snapshots (live sleep feedback follows authoritative sleep phase/pose). Creature LOD selects by graphics profile rather than camera distance.
- **Brain admission:** Production admits `N512`, `N1024`, and `N2048`. Default New Game uses the built-in `Nano512` founder; the [N2048 terrain founder v3](../assets/founders/terrain-care-n2048-v3/README.md) remains experimental. `Large4096` and upper tiers (`Cognitive32768`–`Ascended5M`) are research-only.
- **Release status:** Research alpha. Public release requires a packaged game, observed care/learning, retained individual state across restart, measured performance, and the user's release decision.

## Historical experiments

EI0 (bounded lifecycle/archive/save + GPU battery) and EI1 (`Blocked` learning comparison across 2,640 receipts / 52,800 dispatches) describe their original revisions only and do not gate current gameplay fixes. Exact reports and revisions live in [Evidence](EVIDENCE.md).
