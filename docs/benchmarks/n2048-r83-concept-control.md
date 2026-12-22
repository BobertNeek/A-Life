# How the two inherited memory limits changed one R83 detour

The [expression audit](n2048-genetic-expression.md) found a 0.25-point difference on the left U-shaped detour at seed 53047. The old evaluator allowed 32 active concepts and 32 unresolved questions (gaps). R83 stores limits of 16 and 4. Once the evaluator began reading both values, the creature turned into the wrong corridor.

**Restoring both old limits in a test build reproduced the original run exactly.** Restoring only the concept limit recovered all six-step chemistry traces, but the detour still failed. The test builds changed the limits in [ActiveContextLimits::for_brain](../../crates/alife_core/src/topology/working_set.rs) and kept the same checkpoint, learned weights, energy accounting, shaders and maze. Production continues to use each creature's genes.

## What changed

The R83 save starts with 256 stored concepts and no open gaps. The [runtime](../../crates/alife_game_app/src/gpu_live_runtime.rs) charges energy for the concepts and gaps it processes. With a smaller active set, the creature spends slightly less energy. The first detectable changes in energy, neural activity and movement occur at different times.

| Build | Active concepts / gaps | Six-step neural traces matching control | Public room outcomes matching control | First changed neuron in detour | Movement at step 118 |
|---|---:|---:|---:|---|---|
| Control `366f340e` | 32 / 32 | Reference | Reference | Reference | Forward |
| Repair `2afb0a7e` | 16 / 4 | 712 / 1,072 | 115 / 116 | Step 12, unit 263 (brain ATP) | Forward and right |
| Test with old concept limit | 32 / 4 | 1,072 / 1,072 | 115 / 116 | Step 62, unit 256 (hunger) | Forward and right |
| Test with both old limits | 32 / 32 | Untested | 116 / 116 | None over 1,024 steps | Forward |

All 1,072 action sequences matched the control in each six-step comparison that was run. The 360 neural differences in the repair occurred in the heat (194), neutral (101), sham (41) and food (24) contexts. This check compares each stimulus with the same stimulus on the other build. It does not measure the strength of the behavioral response to a chemical.

With 32 concepts and four gaps, the detour matched the control through step 58. At step 59 the observed energy after the action was higher by one representable `f32` increment (about 0.00000006). The gap limit was the only setting changed between the two test builds. The traces record energy and decisions, without a direct count of open gaps at this step.

At step 118 the original control moved forward (action 105). Both builds that missed the detour moved forward **and** turned right (actions 105 and 605). A report of the representative action alone omits part of the movement. With both old limits restored, the 2,097,152 recorded neuron activations matched the control bit for bit. Decision traces, interval observations and the navigation result also matched. Every scored room observation matched on both public seeds.

The test did not include the 16 / 32 combination. It cannot establish whether restoring only the gap limit would be sufficient. It also did not rerun the 18,000-tick Island cohorts. The separate loss of 15 Island points in both the control and repair remains unexplained by this experiment.

## Reproduction

Use the saved R83 adult and a clean checkout of `d944c32e` (same implementation as `2afb0a7e`). Keep the checkpoint unchanged so its digest and compiled phenotype remain valid. The test used an NVIDIA GeForce RTX 3050 with Vulkan, driver digest `e26da364c539829d79f7588984d0b24aa932b8220107eb24a453bf52e6acc0f0`, room revision 4, active lifetime plasticity, biochemical ATP, zero simulated GPU time pressure, no audio and no semantic prior.

1. Build two temporary workbench binaries separately. In the first, set `concepts` to `crate::MAX_ACTIVE_CONCEPTS` and read the gap limit from the brain. In the second, set both fields to their crate maxima. The exact patches are listed below. Neither override belongs in production.
2. For each build, run `cargo build --locked --release -p alife_game_app --features hot-weight-workbench --bin hot_weight_workbench`. Copy the resulting executable to a distinct location before building the next variant.
3. Use the [public room runner](../../scripts/run_n2048_benchmark.py) with `--rooms-only` in a fresh output directory for each binary. Compare both orientations on seeds 21419 and 53047. Use the [chemical probe](../../scripts/n2048_chemical_expression.py) with the control report as `--reference` for the 32 / 4 build.
4. For the detailed detour, the lab scripts `probe_concept32_udetour.py` and `probe_concept32_gap32_udetour.py` record the 1,024 decisions. Check their local paths before rerunning. Run through the lab's `guarded.py` and retain the original reports. Compare the 2,048 activations at each step as little-endian 32-bit floats in step order. The control and 32 / 32 activation hashes both start with `8dfe17063399f622`. The 16 / 4 and 32 / 4 hashes start with `69841d247468081c` and `01bc9592dc10e3cc` respectively.

## Evidence

The checkpoint path is relative to the Qualia lab root. Every other path is relative to its `runs/R83-expression-audit-20261221-223738` directory. The raw row files include the original observations. Room reports contain scored outcomes, which can be identical for different seeds.

| Artifact | SHA-256 |
|---|---|
| `source/R83/Current.alife-checkpoint` (unchanged) | `1871203b747df2f4fe891c55c27fbf51d87dbb3f13afd50768e14440f98011d4` |
| `control/hot_weight_workbench.exe` (`366f340e`) | `8be874502ac5b6044841b3c097d6c21b61eedbaab8a8f6967e79327f663a953f` |
| `prod/hot_weight_workbench.exe` (`2afb0a7e`) | `2dfe284d1f42305112a3aefe0017032b495f7869a77c9772b3a8043728883fca` |
| `chemistry-control.json` | `93a541662a359a46ef31e4e1ec86f465f5d7fbc376b50cc90500ca54cbb6d64a` |
| `chemistry-prod.json` | `c911e437b11f9a64ba01a3b92c17e3d50f6b839b0969813d8beec8363429f37b` |
| `neon-concept-control/concept32.patch` | `cc7d815a472a76d62f77f122c3ec2f24f3d0de84f87bbf8d4acbc09c83e95afa` |
| `neon-concept-control/hot_weight_workbench.exe` (`concept32`) | `970e5789f734960bb8a13d543030a1a3c0740af98e66c308287186e6d8343d60` |
| `neon-concept-control/udetour_concept32_summary.json` | `2fa36566751e82100d6a3e684d87e3a8b5780cf5cb014163d1cfa9ae59cf3899` |
| `neon-concept-control/rooms-21419.json` (`concept32`) | `8214652c72410138be305cddfc93bf99132a528729cc4210fabae3e36e03f39b` |
| `neon-concept-control/rooms-53047.json` (`concept32`) | `3d82cd49cae1ac1618f59ca970bd31d0b5fc9f4637d8e2e962c2b3a63822e11f` |
| `neon-concept-control/chemistry-concept32.json` | `b5c6b029fbe94a102c931d07ca166bdc14274cb3782ab5ae489823147f6e8fe6` |
| `neon-concept-control/concept32_gap32.patch` | `96081aff3110cd94be9df7fc7fab344f8d32edb0b68b3d2a1067ac950c9e701e` |
| `neon-concept-control/hot_weight_workbench_concept32_gap32.exe` | `face14d0e88e6eb1d44fdf5d332f893f158f545f63b98d90538cd801c661f78f` |
| `neon-concept-control/udetour_concept32_gap32_summary.json` | `d37b91b424cac857a6e9dfabf68081864d3c6fe386f13556a3c8a11df9c5b6a2` |
| `neon-concept-control/rooms-concept32-gap32-21419.json` | `6e6280a81c9f2aa6b8de68e4b61f1aabdad62e993975cc69928ac162e68a54d3` |
| `neon-concept-control/rooms-concept32-gap32-53047.json` | `6e6280a81c9f2aa6b8de68e4b61f1aabdad62e993975cc69928ac162e68a54d3` |
| `neon-diag/udetour_control_row.json` | `a00b50e230beafc727518ed0a46615d4d555c88fff86ae2996cfbbe2eb5b63e7` |
| `neon-diag/udetour_prod_row.json` | `105dcb1a85cbc22557a4ff459741032d91e72e14284dde046637b4625ffc940e` |
| `neon-concept-control/udetour_concept32_row.json` | `27c204f06a1e358c6b7bd2af91536f3cb14d25e1cfe78ae88e1d40549f3afd39` |
| `neon-concept-control/udetour_concept32_gap32_row.json` | `e54b649f3fcdb93dcc98e85b5dc160529d7e7bbccece7418fd5a1259a82775c0` |
