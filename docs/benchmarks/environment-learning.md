# Environmental learning on Standard2048

This ignored headless test measures whether ordinary exposure changes later independent choices. It makes no gameplay changes. A behavioral result needs exposure, a subsequent choice with both alternatives available, and an improvement against matched controls with measured biological benefit. A committed memory, a visit, a strike or a warmer body alone cannot establish learning.

## Running

Use Python 3.11+ and the repository's pinned Rust toolchain. Build the library test with the GPU and world epoch features. Use its exact executable path, a new output directory per run on the lab drive and the supervisor's absolute STOP-LAB path. The runner clears inherited Qualia and A-Life settings and requests Vulkan, silence and no SLM prior. The production backend must admit a physical adapter. No UI or online service is involved.

```powershell
cargo test --locked --release -p alife_game_app --lib --features world-epoch,gpu-tests --no-run
python -B scripts/test_environment_learning.py -v
python -B scripts/run_environment_learning.py --panel diagnostic --exe $exe --stop $stop --out $diagnostic
python -B scripts/run_environment_learning.py --panel full --exe $exe --stop $stop --out $full
python -B scripts/analyze_environment_learning.py $full
```

The driver fixes the design and executable SHA-256 before the first launch. STOP-LAB is checked before launches and within native tick and publication waits. A stopped or failed process leaves its partial log and cannot produce a completed report. Preserve that directory. Reanalysis verifies the schedule, executable invocation, trace and log hashes, source inventory and matching founders. Retain the executable, protocol, raw outputs and source revision together.

| Panel | Seeds | Arms per side | Exposures | Lives | Max processes | World ticks excluding sleep | Max total ticks |
|---|---|---|---|---:|---:|---:|---:|
| diagnostic | 21419 | independent, guided | early, first | 8 | 24 | 3,328 | 11,520 |
| full | 21419, 53047 | independent, guided, social | early, first, delayed | 36 | 252 | 50,784 | 87,648 |

Both signs of the initial bearing are run per seed. A blocked placement or sleep timeout cuts work and remains in the report. Counts are world ticks. Social trials run two brains. Neither repeated ticks nor mirrored arrangements are additional independent genomes.

## Physical procedure

Start a fresh CertifiedStandard2048 R86 New Game for every life. Verify genome, phenotype, biology, world and GPU fingerprints against its paired lives. Use the Shaper to remove non-plant structures within 7 m of the nursery center, including its built-in heat source, and keep normal food and terrain physics. Place a woven nest and singing stone 1.85 m away at opposite 0.65 radian offsets from the initial heading. Hold construction for three seconds of Shaper time while paused. Shaper can flatten terrain and move loose objects. Reject any staged placement that moves a resident horizontally. No teleport, receptor change, programmatic choice, custom consequence, correction, reward or rescue is supplied.

The lesson lasts 64 ticks in diagnostic and 120 in full. Independent lives explore freely. In guided lives the hand leads the subject toward the site and then back through a neutral point toward the start. In social lives only a live second founder is led, then toward a point 10 m away. The site is the nest for 21419 and the stone for 53047. Focus and seed are therefore confounded. The return interval lasts 96 ticks, or 224 with a peer. The same attempted hand path to empty ground applies to controls. Hand leading can fail to reach its goal. Count actual contact, peer observation and drive changes. A peer demonstration here is mediated by the player and does not establish spontaneous imitation or parent-child transmission.

Early lives encounter the pair during the lesson. First controls see it for the first time at the immediate probe. Delayed controls see neither structure until the post-sleep boundary. All scored probes release the hand. Probe windows last 64 ticks in diagnostic and 128 in full. A probe can itself teach. First controls are experienced by the time of the retention test. Use delayed controls for the full post-sleep comparisons.

After the immediate window, request ordinary recovery sleep if awake, or follow an existing cycle for up to 1,024 ticks. This tests consolidation under a requested sleep opportunity, not spontaneous sleep onset. Record wake, commit, replay drain and lifetime changes separately. Drain publication, capture and validate an exact portable save, then continue the live window. Each fresh-process branch uses an independently copied and verified save. Compare the restored boundary including neural state, topology, memory checkpoint, fast and lifetime weights, organism state and world digest. Report every differing tick between the live continuation and the unedited replay.

Both panels test unedited retention and exchange of the same two pieces, which reverses the location associated with each effect. Full also moves the nest alone, changes both distances and the layout axis, replaces the stone with a new chime arch at the same site, and changes the thermal context. The arch changes identity and affordance presentation together. Check its physical descriptors and the recorded sensory slots. The heat branch first puts a pavilion hearth about 4.49 m from the stone, beyond the 5.5 m heat radius from the nest. After a full window move the same pavilion to the opposite side for another window. This changes the physical contingency without changing the two test pieces. The second window has prior exposure. Test for opposing signed stress changes at both sites before interpreting adaptation. Neither warmth nor relief is guaranteed at noon.

## Reading the evidence

The report preserves all arms and blocked outcomes, phase totals, first latencies in zero-based ticks, event histories, and paired early-minus-control differences. Absent event counters mean zero within an observed window. An unavailable window has no estimate. The raw JSONL retains the pre-action candidates, grounded slots, touch and sound channels, peer context, memory hits, update receipts, executed motor evidence, measured physiology and before/after body state. Large outputs are expected.

* A two-site choice requires both grounded Approach offers on that tick, a successful target-matched movement and decreasing distance. Single-option advances and fresh zone entries are separate. Staying in a zone cannot count as entering it.
* Play requires an offered, successful Play channel touching that toy with positive measured stimulation. A pressure strike alone is insufficient. Peer witnessing requires the peer in the learner's sensory frame at the same time as the site offer and peer occupancy. This establishes opportunity only. Check the learner's own exposure for mixed direct and observational learning.
* Scored choices require a released hand and, in a two-founder world, peer distance above 8 m, no visible peer and no heard tokens. This cannot exclude residual scent or earlier interaction. Inspect peer-cued and no-choice counts. Guided occupancy belongs to exposure only.
* Distinguish successful discovery from a trained bias by checking both layouts, both opportunities, matched opening pose and sensory slots, the first choice before additional exposure, entry, play, and signed relief. Dwell totals use both endpoints inside 0.95 m for the deployed nest or 0.85 m for the toy. Stress drop is positive for improvement. These associations can include simultaneous food, movement, weather, shelter and other causes. Compare opportunity and unmatched counts before interpreting paired deltas.
* Inspect old-site choices in the first half and new-site choices in the second half alongside individual histories. A side exchange tests relocation. A change in which site actually relieves stress requires the separate heat evidence. The trials are diagnostic, with few seeds and unrestrained motion. They do not set a promotion threshold or isolate memory from all other learned and biological changes.

## Cold ridge and post-sleep transfer

The ridge panel repeats each lesson and control with the hearth near each of two sites. A held hand places the founder on an open cold slope before the first tick. Guided and social tours visit both sites in a fixed order per seed. Opposite assignments share the same tour and differ in where the heat comes from. The baseline probes exchange markers, move the fire, or extinguish it.

Use the original, byte-identical study scripts for offline review. Git keeps these files in LF format across systems. If an older Windows checkout reports driver drift, compare the script SHA-256 digests with the protocol and use a fresh copy from the matching revision. Keep the original trial directory and manifest intact.

Use the same executable for the optional transfer probes. The source and destination must be separate directories. Each probe starts a fresh process on its own copy of the saved world. The original 72 assignments and blocked trials remain in the report.

~~~powershell
python -B scripts/test_environment_transfer.py -v
python -B scripts/run_environment_learning.py --panel ridge --exe $exe --stop $stop --out $ridge
python -B scripts/run_environment_transfer.py $ridge $transfer --exe $exe --stop $stop > $report
python -B scripts/run_environment_transfer.py $ridge $transfer > $review
~~~

The appearance probe replaces the stone with a wind chime in place. This changes the instrument and its sensory features together. The relocation probe moves the nest more than 1.5 m while the hearth stays put. Both must preserve the heated side. The Shaper can level the ground under a learner or peer. A horizontal move fails validation. If only the height changes, the reader checks both positions against the physical record and saves the affected probe under `excluded`. Its observations remain available for inspection. That probe cannot support a matched comparison. A blocked edit has no probe and remains under `blocked`.

The reader also accepts the original transfer recorder with the same verified parent and executable. A run that stopped at "Shaper displaced participant" during analysis can be checked again with the review command above. Preserve the recording and its protocol. No new animal actions are required for this check.

Compare shifts in unaided approach, voluntary Play and measured relief with the delayed group. Record whether the brain received both offers. An occupied site, unavailable choice, or failed restart cannot establish a preference.

## Paired choice and transfer

Run the reader with the scripts used to collect the ridge records. Its review checks the original report, raw window hashes, cohort assignment, matched founder, sleep boundary and every retained edit. Adding the transfer folder also verifies the copied parents and two additional windows.

~~~powershell
python -B scripts/test_environment_choices.py -v
python -B scripts/analyze_environment_choices.py $ridge > $choices
python -B scripts/analyze_environment_choices.py $ridge --transfer $transfer > $transferred
~~~

There are twelve sets for each probe, one per seed, side and exposure method. Each set compares both heating assignments to their respective controls. Immediate controls meet the sites at the probe. Delayed controls meet them after sleep. A blocked run remains in the planned count.

A controlled set requires all four animals to start outside both sites and survive. Both sites must be offered at the opening, with the same starting pose, weather, positions and visible slots in each exposed and control pair. Peer cues disqualify a window. Cold comparisons require an exact replay after a committed, drained sleep cycle.

A choice requires an executed approach that reduces distance with both sites offered. A previous arrival or advance with a single option disqualifies that choice. For relief the animal must then enter the chosen site first and experience a net drop in body temperature stress during the stay. The crossing step and later visits receive no credit. The extinguished test measures retained direction only.

The reader reports a switch over controls if both exposed choices follow the appropriate location and at least one control does not. Read the recorded lesson dose and actual choices before interpreting that contrast. Check each side and seed separately. Results on a hot patch can reflect local sensory cues. A peer nearby cannot establish imitation. The sequence rows keep one teaching arm, seed and side together across every phase. No result changes the selected founder.
