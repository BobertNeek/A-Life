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

### What happened in study 862741

The two fresh procedural founders started with identical actor and critic bits and different sensor assets. CPU construction did no learning. The `63a782e6` runner used native GPU binaries from `d77e87ef4e8b7c18a74a517a26fb050c117da58c` for 12 matched cycles per lane on seeds 862741–862752. Each lane trained on 1,536 decisions with another 12 bootstrap rows. Both optimizers ended at step 23 in each lane. Each cycle changed 15,097–15,880 actor weights and all 2,049 critic coefficients including bias. The entire training range and both public seeds were excluded from future training. Historical freshness is unknown.

| Scene block per lane | Temperature | Nourishing sessions V1 | Nourishing sessions V3 |
| --- | ---: | ---: | ---: |
| Ordinary Feeding, 2 × 256 | 1 | 0/2 | 0/2 |
| Held and reachable food, 3 pairs × 64 each | 2.5 | 6/6 | 6/6 |
| Held and reachable food, 1 pair × 64 each | 1 | 1/2 | 1/2 |
| Ordinary Feeding again, 2 × 256 | 1 | 1/2 | 1/2 |

Only prepared scenes included a spoken request. The held condition also began with a legal setup Grab. Both profiles missed the last held opportunity and ate the loose food. Both ordinary transfer meals came in cycle 10. No bootstrap meal contributed. The trainer sampled on-policy with the biological objective, without demonstrations, action bonuses or archived replay. The blocks changed several conditions together.

The runner froze both lanes after updates 1 and 11. For each Current file, the exported actor matched the post-update asset and every learned weight bit. The preserved private life belongs to collection under the preceding actor. Each Island run constructed four new founders from the trained handoff. All eight reports show canonical default wiring and no restored topology. The evidence does not indicate an untrained or stale actor.

#### Public Island screens

These are **per-seed** counts. Both 21419 and 53047 returned the listed actions and feeding outcomes on the RTX 3050 Vulkan backend. Every run used 2,400 ticks, natural supplies and no mutations or assistance.

| Profile and policy | Inspect | Move | Other representative actions | Eat pickups | Failed Eats | Founders fed | Repeated meals |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| V1 at 1 | 9,487 | 113 | None | 0 | 0 | 0/4 | 0 |
| V3 at 1 | 9,485 | 115 | None | 0 | 0 | 0/4 | 0 |
| V1 at 11 | 7,408 | 90 | 846 Interact, 1,256 Rest | 1 | 6 | 1/4 | 0 |
| V3 at 11 | 9,504 | 95 | 1 Look | 0 | 0 | 0/4 | 0 |

In each V1 policy 11 report founder 1 ate once at tick 299. Five failures targeted reachable nonfood and one targeted out-of-reach nonfood. All runs logged 9,600 hungry ticks with a food route. The route test reaches 5 m, well beyond the 1.25 m bite radius. Three report pairs matched apart from seed and elapsed time. V3 policy 11 also differed slightly in physiology. Treat these as public diagnostics with unresolved seed independence. They establish neither a profile advantage nor independent survival.

#### Where transfer failed

The [evaluator](../../crates/alife_game_app/src/generational_survivor.rs) counts one representative action per tick. It separately reads Eat outcomes from the actual channels. Every saved actor in this study had one motor head. The [decoder layout](../../crates/alife_core/src/phenotype/decoder.rs) assigns that independent head to locomotion. The [joint shader](../../crates/alife_gpu_backend/shaders/closed_loop_decode.wgsl) also forces the representative's own slot. Inspect can therefore accompany movement. The independent manipulation mask was empty on every trained row, so Eat had to win the representative draw. The mask did not bar Eat itself.

The [replay reader](../../scripts/sensor_feeding_replay.py) checked all 3,096 sealed rows against their journals. The following counts exclude bootstrap rows. Movement uses the locomotion receipt's resolved displacement above one micrometre. Opportunity counts stop at each episode's first consumption, inclusive, because a target can still be visible after consumption.

| Ordinary transfer, cycles 10 and 11 | V1 | V3 |
| --- | ---: | ---: |
| Moving ticks out of 512, total metres | 310, 6.953 | 386, 8.432 |
| Moving ticks with representative Inspect / all Inspect ticks | 193/349 | 241/323 |
| Rows through consumption or episode end | 409 | 373 |
| Visible food with finite Eat logit in those rows | 379 | 301 |
| Visible within 1.25 m before movement / after movement | 42 / 44 | 3 / 4 |
| Rank-one Inspect while visible in radius before movement | 42/42 | 3/3 |
| Food-directed Eat commands / out of range after movement | 16 / 15 | 14 / 13 |
| Successful draw, zero-based row and rank | 152, rank 2 | 116, rank 3 |
| Probability of that Eat / leading Inspect on that row | 4.39% / 80.85% | 3.82% / 84.38% |

The new signal reached the learner. On 242 V1 and 270 V3 moving frames with loose food visible through the first meal or episode end, the mean ratio of food motion magnitude to raw body speed was 0.25 and 5.0 respectively. The recorded slot and the GPU decoder candidate agreed on relative velocity and proprioception. Mean sensed hunger over this window was 0.3124 and 0.3123. At the initial hunger of 0.3098 and energy of 0.7925, the existing healthy-aging preparation would immediately meet its stopping condition.

Across all blocks, food Eat had a finite logit on 1,092 V1 and 1,081 V3 trained rows. Every one trailed the highest logit by more than 2, including all 16 meals. During the first six prepared sessions, mean food Eat probability through consumption was 2.269% and 2.239% at the delivered 2.5 temperature. Rescoring those exact frames at 1 gives 0.060% and 0.053%. These are fixed-frame estimates. A different draw changes future observations. The actual public game ranks candidates with state-dependent noise bounded by 1 per candidate and can rescore for blockage. Noise alone cannot close a gap above 2 on the same logits. There is no fixed gameplay softmax temperature.

The prepared meals demonstrate sampled contact and nutrition. The ordinary rows show a narrower choice gap but poor timing with proximity. The public reports lack per-tick scores, body displacement and bite distances. They cannot establish which of those mechanisms dominated on Island, or that an Inspect-heavy creature stood still.

#### Audit and recovery history

The first Island command wrote its requested output path inside the protected checkpoint directory. Native admission rejected it before evaluation. The detached run completed V1 policy 1 on 21419, then the foreground guard stopped its 53047 attempt with guard exit 75. Recovery retained the original logs, verified the completed prefix and retried only that interrupted job with suffix `-attempt-02`. It then completed the other six. All eight reports passed the final audit. The training `frozen.json` SHA-256 is `4346ac55dc97a3df59f301109feb7d88e317aa291e9076002412663c27f1f768`. The detached `results.json` SHA-256 is `7d10913c910e165d3a04ff5449425a6b9095dbab782488ced0d6ed619460a5f7`.

Both checks below are read-only. The second prints per-cycle diagnostics without changing the archived evidence.

```powershell
$env:TEMP = $env:TMP = 'E:\Dev\tmp'
$runs = 'D:\Qualia-Local-Lab-20261128\runs'
$frozen = Join-Path $runs 'sensor-feeding-20261227-862741'
$out = Join-Path $runs 'sensor-feeding-island-20261227-862741'
py -3.14 -B scripts/run_sensor_feeding_pair.py audit --frozen $frozen --output $out
py -3.14 -B scripts/run_sensor_feeding_pair.py audit --frozen $frozen --probe
```

## Next experiment — cue-free temperature contrast

[Protocol 862781](../../scripts/sensor_transfer.py) tests whether broader on-policy exploration **during independent Feeding** improves subsequent unassisted eating and approach. It has no measured results yet. Only the practice temperature changes within each profile. Native collection and PPO use that same temperature, so the contrast includes its effect on the update as well as the draw.

| Matched phase | Seeds | Decisions per arm and profile | Control | Explore |
| --- | --- | ---: | ---: | ---: |
| Common baseline | 862781 | 256 | 1 | 1 |
| Ordinary practice | 862782–862785 | 1,024 | 1 | 2.5 |
| Ordinary transfer | 862786–862787 | 512 | 1 | 1 |

Both arms start from fresh matched V1 and V3 procedural founders. They use the same native source, binary hashes, ordinary newborn scenes, optimizer configuration and decision budgets. The runner checks paired starting assets and baseline learned weights, all scene identities, actual temperatures, delivered epochs and updates. Native PPO allows two epochs and can stop early at its KL target of 0.02. Subsequent acquired state and update counts can differ. Each learner uses its own on-policy history. There is no teacher, prepared contact, forced decision, attempt reward, drive override, imported founder life, benchmark training or change to R86.

Freeze the four final policy 6 handoffs before any evaluation. Compare **explore minus control** separately within each profile and each public seed, first by founders fed and then by the fraction of founders with meals at least 120 ticks apart. The public screen is unchanged. More action attempts or meals during high-temperature practice alone do not demonstrate transfer. Treat mixed directions as inconclusive and retain all four arms.

For mechanism checks, use each numbered file's `replay.trained.probe`. Compare actual T1 transfer nourishment, movement and closure on visible loose food, contact opportunities and food Eat score gaps. Divide motion gain sums by `moving_loose_samples`, food gap sums by `food_finite`, and probability sums by the selected window's row count. Missing exposure leaves that comparison undefined. `sample_p_*` uses the received distribution and `fixed_t1_p_*` is the same-frame reference. Only channel receipts and measured physiology count as feeding evidence. Training and transfer rows precede each cycle's optimizer update. Island screens test the frozen result.

Allow about 80–100 minutes under conditions similar to 862741, plus any guard delays. This projects 28 native 256-decision cycles, 7,168 trained rows, 28 bootstraps, four handoffs and eight public screens. The previous 256-row training calls averaged 140 seconds and seven ordinary completed screens took 71–81 seconds each. One screen took 524 seconds.

Use the variables above and the clean pinned native checkout below. Keep the two new destinations separate from the original inputs. Submit `transfer-train` and `screen` individually through the local foreground guard with distinct receipts. Plan and audit are host-only.

```powershell
$training = 'E:\Dev\tmp\qualia-sensor-feeding-d77e87ef-20261227'
$bin = Join-Path $frozen 'bin'
$next = Join-Path $runs 'sensor-transfer-20261227-862781'
$screens = Join-Path $runs 'sensor-transfer-island-20261227-862781'
py -3.14 -B -m unittest discover -s scripts -p 'test_sensor*.py' -q
py -3.14 -B scripts/run_sensor_feeding_pair.py transfer-plan
py -3.14 -B scripts/run_sensor_feeding_pair.py transfer-train --source $training --bin-dir $bin --output $next
py -3.14 -B scripts/run_sensor_feeding_pair.py audit --frozen $next
py -3.14 -B scripts/run_sensor_feeding_pair.py screen --frozen $next --output $screens --source $training
py -3.14 -B scripts/run_sensor_feeding_pair.py audit --frozen $next --output $screens
```

### Guarded training restart

Start `transfer-train` in a new directory. If the foreground guard stops it, leave all artifacts in place. Use the same absolute output, native source and binary directory as the interrupted invocation. The host runner can come from a newer checkout. The lab root must contain the output and the guard receipt. Run the read-only check first. Submit only the `transfer-resume` command through the foreground guard with a **new** receipt.

```powershell
$stop = Join-Path $runs 'qualia-integration-20261226\sensor-feeding-104\practice-862781.run.json'
py -3.14 -B scripts/run_sensor_feeding_pair.py transfer-check --source $training --bin-dir $bin --output $next --lab-root $runs --interruption $stop
py -3.14 -B scripts/run_sensor_feeding_pair.py transfer-resume --source $training --bin-dir $bin --output $next --lab-root $runs --interruption $stop
py -3.14 -B scripts/run_sensor_feeding_pair.py audit --frozen $next
```

For example, the guard stopped the `1de3084e` runner during study 862781 after seven completed cycles. Control V1 had finished policies 0–3 and V3 had finished 0–2. The V3 policy 3 directory `03-862784-feeding` reported `collection-complete` with 257 replay records. The trainer had empty output streams, no command receipt, no cycle receipt and no updated checkpoints. The first replacement command targets `03-862784-feeding-attempt-02` from the same V3 policy 2 predecessor, seed 862784, temperature 1 and 256 decisions. The seven completed cycles remain untouched.

The native trainer can restore a sealed cycle boundary. It cannot continue the interrupted optimizer in memory. Recovery therefore recreates the unsealed cycle in a fresh directory. Before advancing, the initial foundation, scenario, every published compressed replay record including bootstrap, and any published manifest must match the interrupted attempt byte for byte. A partial native `.pending` write is retained separately. The check does not assert identical wall time, housekeeping or an unobserved optimizer result. A different sample stops the study with both attempts intact. Never choose between their outcomes.

The runner rechecks the fixed plan, pinned executables, clean native revision, command journal, matched peers and the guard's exit 75, process and time window. An ordinary failure, unverified completed output, damaged prefix or unrelated suffix blocks restart. A stop during read-only inspection does not repeat successful training. Each restart records the guard and hashes under `training-stops/` before dispatch, without moving files. For another interrupted attempt, use the latest matching receipt. Complete the frozen audit before starting the detached screens above.

### Guarded screen restart

After a screen stop, keep the matching exit-75 guard receipt at its original path. Set `$stop` to that path and audit the prefix, then run the resume line under a fresh guard. Each retry appends a new attempt. Finish with the full audit above. A contradictory success, complete unverified report, unrelated file or changed summary blocks recovery.

```powershell
py -3.14 -B scripts/run_sensor_feeding_pair.py audit --frozen $next --output $screens --interruption $stop
py -3.14 -B scripts/run_sensor_feeding_pair.py resume --frozen $next --output $screens --source $training --interruption $stop
```
