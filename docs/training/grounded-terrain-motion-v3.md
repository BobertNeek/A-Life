# Experimental gaze-relative motion in N2048

`GroundedTerrainMotionV3` is a fresh-training option. Its raw sensor ID is 5. It uses the terrain V1 port layout and the ordinary neural action path. The default training founder and the certified R86 checkpoint continue to use `GroundedTerrainVisionV1`.

## What the animal senses

The world commits actual linear displacement in metres per simulation tick. Body motion reflects the resolved displacement after collisions and other movement limits. Held objects use their own change in grip position. Ordinary stationary and sleeping intervals clear the previous movement. An actual contact response can still displace the body. Moving critters, hazards and rolling toys supply their own world-space motion. For a stationary object placed by a training fixture, clear the editor's relocation displacement before observation.

At 20 ticks per second, walking at 2 m/s gives 0.1 m per tick. Two such walkers closing head-on reach 0.2 m per tick. V3 uses that relative speed as full scale. With gaze yaw `a = body_yaw + head_yaw` and world velocity difference `d = object - observer`, compute

```text
forward = d.x * cos(a) + d.z * sin(a)
up      = d.y
left    = d.z * cos(a) - d.x * sin(a)
```

Divide each result by `4 / WORLD_TICKS_PER_SECOND` and clamp each lane to `[-1, 1]`. Zero yaw looks along +X, with +Z to the left. At a quarter turn toward +Z, a stationary object observed by a walker moving forward at 2 m/s has relative motion `[-0.5, 0, 0]`. Rotation changes the axes in which linear motion is expressed. A look action alone adds no linear velocity.

| Consumer | Contract |
| --- | --- |
| Object slots, object candidate lanes 3–5 and peripheral motion | Relative motion in gaze coordinates. Peripheral summaries use the slot magnitude. |
| Proprioception and object candidate lane 19 | Observer speed divided by 0.2 before embodiment gain. Lane 20 retains its angular scale. |
| CPU encoder, packed GPU body, memory body and successor predictor | Observer linear motion uses the same gaze transform and scale, without subtracting itself. |
| Memory queries | Lane 86 identifies V3. Existing profile lanes and the Look lane remain fixed. |
| Raw body, physical receipts, external teacher and portable world | World pose and per-tick displacement remain available for physical calculations. |

Earlier grounded profiles retain the world-axis divisor of 4.0. No built-in weight asset or legacy terrain transfer supplies V3. A saved profile, compiler inputs, foundation, replay and private brain must agree at the motion boundary. Matching array sizes alone cannot establish compatibility.

## Train and resume

Build the existing offline tools with the `cpu-training` feature for both the native GPU trainer and the optional CPU founder check. Use fresh output paths and training seeds outside your assessment set. These commands illustrate the first two native cycles.

```powershell
train_n2048_care --cycle $first 64 --seed $s1 --sensor-profile grounded-terrain-motion-v3 --lesson feeding
train_n2048_care --resume-cycle $first $second 96 --seed $s2 --lesson relocated_food --preserve-final-private-life
```

Only fresh `--cycle` accepts the selection flag. Continuation inherits the authenticated profile. To independently reproduce the first procedural asset, use `train_cpu_care --initialize-founder --output $proof --seed $s1 --sensor-profile grounded-terrain-motion-v3`. Its transport file is named `trained.alife-foundation` even though construction performs zero world steps and zero optimizer updates. It should match the first native cycle's `initial.alife-foundation` byte for byte.

Verify the trained replay rows, actor and critic steps, changed actor weights, continuity of the exported foundation and the next cohort's admission. Use [Current checkpoint operations](current-checkpoint.md) to preserve the final private life and the exclusion history. Evaluate on the [public Island development workload](../benchmarks/n2048-survival.md) with a matching executable. Keep experimental results separate from the working checkpoint and qualification records.

## Calibrate and compare

The focused checks cover the recorded sensor IDs and binary ordinals, legacy frame digests, resolved motion through sleep and carrying, packed GPU inputs and CPU checkpoint continuation.

```powershell
cargo test --locked -j 2 -p alife_core --test integration -- perception_digest_golden memory_query
cargo test --locked -j 2 -p alife_world --test integration -- motion_ grounded_contact_sensing composite_genome_foundation
cargo test --locked -j 2 --release -p alife_game_app --features cpu-training --lib -- motion_ foundation_training::initial_asset:: foundation_cpu_care::founder:: new_game_lifecycle::cpu_sensory_profile_tests::
```

For a paired control, initialize a second founder with `grounded-terrain-vision-v1` in a separate directory. Use the same procedural seed, training seeds, lessons, budgets and executables. Compare the initial weight bits separately from the profile-specific asset digests. Preserve the replay records with their observations, selected actions and physical outcomes.

Run this development check for each Current with a distinct output directory. Use the same evaluator build for every run. Keep both assessment seeds out of training.

```powershell
foreach ($seed in 21419, 53047) {
    generational_survivor_eval --checkpoint $current --habitat island --founders 4 --natural-supplies --no-mutations --ticks 2400 --seed $seed --out "$out/island-$seed.json"
    if ($LASTEXITCODE) { throw "Island evaluation failed for $seed" }
}
```

Check that the report names the expected checkpoint hash, profile and GPU backend. Compare meals, sleep and reproduction alongside survival. Reaching the short horizon on initial energy does not establish self-feeding.

For restore comparisons, check the input checkpoint, journal and private assets byte for byte. Preserve every hardware receipt. Its process-local generation contributes to the brain authority digest and thus the full world signature. To compare full signatures, run each restore in a fresh process with matching hardware and generation. Also compare per-tick frames, chosen actions, physical outcomes and saved biology directly. Timing measurements in separate training runs can change the throttle sidecar even when the learned weights agree.
