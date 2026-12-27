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

## Why the first pair missed every meal

The 2026-12-26 lab archive `sensor-vnext-20261226` contains fresh V1 and V3 runs from the `d77e87ef` implementation, with calibration checks in `5051a32b`. The two founders had identical initial weight bits. Each trained on 512 decisions across five scenes, with another five bootstrap observations. Both optimizers reached step 10 in each lane. Each cycle changed 14,671 to 15,367 actor weights and all 2,049 critic coefficients including bias. The following counts include all 517 sealed frames per profile.

| Observation | Vision V1 | Motion V3 |
| --- | ---: | ---: |
| Food had a grounded Eat candidate with a finite GPU logit | 226 | 229 |
| Approach that food ranked first | 215 | 221 |
| Best / median rank of Eat on that food | 8 / 10 | 9 / 10 |
| Minimum body-to-food distance after locomotion, metres | 1.32045 | 1.33948 |
| Eat commands aimed at food / other objects | 2 / 1 | 3 / 3 |
| Rejected Eat commands / nourishing meals | 3 / 0 | 6 / 0 |

Every Eat attempt was in a trained row. Even the closest pass missed the world's 1.25 m contact radius. The reconstruction uses the scene position, the recorded relocation and each locomotion channel's actual displacement. Neither learner acquired the food. The independent manipulation mask was empty throughout, so Eat depended on the representative draw. Conditional on the observed frames, the sum of food Eat probabilities was 1.05 for V1 and 0.98 for V3. Recomputing just those distributions at temperature 2.5 gives 6.77 and 6.64. These are diagnostic estimates on fixed observations. A different sample changes subsequent observations.

On the two 2,400-tick public Island screens, each profile logged 19,200 hungry ticks with a food route, zero failed Eat attempts, zero pickups and zero meals on an RTX 3050 with Vulkan. The route counter includes clear paths up to 5 m. It cannot establish bite distance. The training data show both a physical shortfall and low action rank. They leave actual selection at close range unresolved.

## Matched feeding experiment

The [Windows runner](../../scripts/run_sensor_feeding_pair.py) requires Python 3.14. For a new study, `run --source CHECKOUT --bin-dir BINARIES --first-seed FIRST --output NEW_DIRECTORY` copies and hashes the four matching executables, disables audio and the semantic prior, trains both lanes and freezes the checkpoints before assessment. The trainer uses its Git working directory to stamp every replay row. Use the checkout corresponding to the binaries. Choose an unused 12-seed training block and a fresh destination. Keep interrupted studies intact.

### Assess the frozen 862741 study

The `63a782e6` runner completed all 24 native cycles and four handoffs with binaries from `d77e87ef`. The first Island call failed before evaluation because the report path was inside its input checkpoint directory. The native output guard protects the whole checkpoint parent. All reports now go under `island/` outside the training lanes. The original failure log stays in the training archive.

The detached run finished V1 policy 1 on 21419 before the foreground guard stopped its 53047 evaluation. Run the host checks from this checkout. For the GPU step use the same foreground guard and the clean native checkout at `d77e87ef4e8b7c18a74a517a26fb050c117da58c`. The first audit verifies the archive, the completed prefix and the guard stop. The final audit requires all eight verified results and their summary. Neither audit launches native code.

```powershell
$env:TEMP = $env:TMP = 'E:\Dev\tmp'
$runs = 'D:\Qualia-Local-Lab-20261128\runs'
$frozen = Join-Path $runs 'sensor-feeding-20261227-862741'
$out = Join-Path $runs 'sensor-feeding-island-20261227-862741'
$training = 'E:\Dev\tmp\qualia-sensor-feeding-d77e87ef-20261227'
$stop = Join-Path $runs 'qualia-integration-20261226\sensor-feeding-104\screen-island-862741.run.json'
py -3.14 -B -m unittest discover -s scripts -p test_sensor_feeding_pair.py -q
py -3.14 -B scripts/run_sensor_feeding_pair.py audit --frozen $frozen --output $out --interruption $stop
# Submit only this line through the local foreground guard, with a fresh guard receipt path.
py -3.14 -B scripts/run_sensor_feeding_pair.py resume --frozen $frozen --output $out --source $training --interruption $stop
py -3.14 -B scripts/run_sensor_feeding_pair.py audit --frozen $frozen --output $out
```

The guard must record exit 75, the matching command and a time window covering the interrupted attempt. Keep each receipt at its original absolute path. After another stop supply the latest guard receipt to the prefix audit and resume commands. Recovery saves each receipt, the hashes of the original attempt files and the verified prefix under `interruptions/`. Retries append `-attempt-02`, `-attempt-03` and so on. A missing or truncated write can be preserved after a verified stop. A contradictory success, complete unverified report, unrelated file or changed summary blocks recovery. Final audit reconstructs the study using the two study directories alone.

For a new detached assessment, `screen --frozen ARCHIVE --source CHECKOUT --output NEW_DIRECTORY` verifies the full training journal and copies only its pinned evaluator. It allows the exact first pre-dispatch rejection above. `screen-inputs.json` binds the assessment to the rechecked training files and command logs. Use `audit --frozen ARCHIVE` for training alone or `audit --output DIRECTORY` for an ordinary completed study.

### Fixed schedule and interpretation

Both lanes constructed new procedural founders with seed 862741. CPU construction only proves the initial weights. Training starts independently on the native GPU. The lanes share a matched sequence of 12 distinct training seeds through 862752. Both public seeds and the full training range are excluded from future training in each experiment checkpoint. Historical freshness remains unknown.

| Block | Trained decisions per lane | Question |
| --- | ---: | --- |
| Longer ordinary feeding | 2 × 256 | Does staying in the same scene longer allow contact and an unassisted meal? |
| Four held / reachable pairs | 8 × 64 | Can the learner choose Eat when food starts in hand or loose within reach? |
| Ordinary feeding again | 2 × 256 | Do attempts and nourishment persist without prepared opportunities? |

Only the prepared scenes have the trainer's ordinary spoken request. A legal setup Grab establishes the held condition before the learner acts. The loose condition leaves the food unowned. The first three pairs sample at 2.5, then the last pair and ordinary feeding use 1.0. All choices are on-policy. There is no demonstration, scripted action, bonus reward or archived replay. The blocks change several conditions, so they cannot isolate a temperature effect.

Each lane's numbered evidence files separate trained and bootstrap attempts, body effects, setup credit, visible in-radius opportunities and changes to actor and critic coefficients. Native inspection verifies the replay manifest and command totals. The [independent reader](../../scripts/sensor_feeding_replay.py) checks frame identities, decoder inputs, selection likelihoods and joint outcomes. Its standalone archive mode reads the original fixed-food controls without launching the native digest verifier.

The runner freezes policies 1 and 11 and retains their separate final private lives before evaluating either. Both snapshots have received real training. Compare `results.json` per seed and profile for founder meals, repeated meals and failed attempts. Public screens use only 21419 and 53047 with four newborns, natural supplies and no mutations or assistance. A survivor with zero meals earns no feeding credit. This experiment cannot qualify or promote a policy.
