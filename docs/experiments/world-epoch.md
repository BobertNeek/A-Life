# World Epoch 1

Use this experiment to follow an unattended **New Game** colony through natural
births, learning and mortality. It produces living adult records for review.
It awards no benchmark points and never installs a founder. Continue using the
[survival benchmark](../benchmarks/n2048-survival.md) for deployment decisions.

## Comparing voluntary sleep

Omit `--sleep-arm` to observe ordinary gameplay. For a paired experiment, run
the same executable twice with identical seeds, snapshot intervals and horizons.
Use fresh output directories and the same device. Keep both runs even if a
population dies or a checkpoint fails.

```powershell
python -B scripts/run_world_epoch.py --binary $exe --output D:\Qualia-Runs\sleep-control --sleep-arm matched-control
python -B scripts/run_world_epoch.py --binary $exe --output D:\Qualia-Runs\sleep-rest --sleep-arm rest-onset-v1
```

Both arms hold the world clock while completed sleep work waits for publication
to disk. The control retains ordinary sleep thresholds. The experimental arm
also permits a mature creature to begin a cycle after a successful Rest action
lowers sleep pressure without clearing it. It uses the creature's inherited
cooldown and the ordinary GPU replay and checkpoint paths.

The runner records the arm in the plan, run and cohort records. Repeat the
same option on resume and recovery. The signed-off gameplay baseline and
paired data must stay separate. Compare hatches, deaths, resident generations,
native sleep cycles, durable weight changes and successful cold reloads. A
logged Rest action by itself establishes none of those learning outcomes.
Neither arm promotes a founder or qualifies a brain.

## Run a cohort

From the repository root, select a fresh output directory on a development
drive. The only build feature required is `world-epoch`. No training backend,
teacher, graphics capture, audio, player settings or existing player saves are
needed. Use Python 3.11 or later.

```powershell
$env:TEMP = $env:TMP = 'E:\Dev\tmp'
$env:CARGO_TARGET_DIR = 'E:\Dev\cargo-target\qualia-night-epoch'
$env:QUALIA_EPOCH_REVISION = git rev-parse HEAD
cargo build --locked -j 2 --release -p alife_game_app --features world-epoch --bin world_epoch
$bin = New-Item -ItemType Directory -Path "D:\Qualia-Runs\bin\$env:QUALIA_EPOCH_REVISION"
$exe = Join-Path $bin.FullName 'world_epoch.exe'
Copy-Item -LiteralPath (Join-Path $env:CARGO_TARGET_DIR 'release\world_epoch.exe') -Destination $exe
Get-FileHash -LiteralPath $exe
python -B scripts/run_world_epoch.py --binary $exe --output D:\Qualia-Runs\epoch-a --until 18000 --every 3000
```

Record the build revision from a clean source tree. Keep a copy of the executable
with its SHA-256 for later reproduction. The wrapper runs seeds 21419, 53047 and
240910 in sequence and writes the commands before launch. These are public
research seeds. Supply other named research seeds with `--seeds`. Keep blind
qualification seeds out of this experiment. The wrapper switches off the optional
SLM prior. The only inputs to the simulation are its production state and ordinary
Island ecology. The command can run faster or slower than real time. GPU scheduling
and asynchronous publication can vary between runs. Compare observations, never
assume independent runs are byte-identical.

The Rust host calls `create_canonical_new_game_runtime_with_founder` with
`CertifiedStandard2048` and advances `GpuLiveBrainRuntime::tick_outcome`.
The bundled germline is checked by the production loader. Admission verifies
the shared R86 foundation, 512 inherited branches, juvenile start, two distinct
scent signatures, one male and one female per breed, and 476 edible objects.
The runner checks gameplay GPU authority, the `production_v2` policy digest,
full residency, aging, natural mutations and the default hatch limit of 24.
The headless launch uses an empty external asset manifest. The R86 germline is
embedded, and the runtime populates exact neural assets. There is no rendered
frontend, worker scheduling test, hardware speed claim or human interaction.

## Resume and recover

```powershell
& $exe verify D:\Qualia-Runs\epoch-a\seed-21419\00018000
python -B scripts/run_world_epoch.py --binary $exe --resume D:\Qualia-Runs\epoch-a --output D:\Qualia-Runs\epoch-b --until 72000 --every 6000
python -B scripts/run_world_epoch.py --binary $exe --recover D:\Qualia-Runs\failed --output D:\Qualia-Runs\recovered --until 18000 --every 3000
& $exe resume D:\Qualia-Runs\epoch-a\seed-21419\00018000 D:\Qualia-Runs\recovery-21419 24000 3000
```

Ticks are absolute. Each invocation needs a **new** destination. A cohort resume
requires observed outcomes for every source seed. A cohort recovery includes
only failed attempts. It restores the most recent published nonzero snapshot,
reuses the original resume source if no later snapshot was published, or restarts
the same certified New Game seed if only tick zero was reached. The single-world
command can recover a particular completed numbered directory. Preserve
the failed directory, its log and the preceding source run. A publication hold
does not consume a tick. The host logs pending work every minute and waits for
the production writer to finish or report failure. A runtime error or inconsistent
receipt ends that attempt. An error may follow a committed action. Never retry
that tick against the failed session.

On a busy Windows research host, `--above-normal` requests AboveNormal priority
for the observation process so its background checkpoint writer gets CPU time.
The wrapper records this choice in `plan.json`. This option affects host scheduling.
Keep production worker code, in-world clocks and checkpoint transactions unchanged.

Each numbered directory contains a complete `save.json` **and the sibling
authority files**, `assets/`, `run.json`, `observations.json`, `candidates.json`
and `receipt.json`. Keep them together. Early snapshots share `run.json` in the
parent directory. Partial publications have a separate name.
The runner drains pending writes at fixed boundaries without advancing the clock,
captures all residents, validates and copies only referenced assets, reopens the
production manifest and compares the exact save. The receipt binds the public save
file, run provenance and observation files by BLAKE3. The production loader verifies the authority
artifacts and referenced assets. Hashes detect drift and do not authenticate an
untrusted source. The `verify` command repeats these checks and reconstructs the
world and inventory without starting a GPU session. Resume runs the same checks
before copying a single asset.

New publications use `qualia.world_epoch.snapshot.v2` for both the receipt
schema and `run.json`'s `snapshot_schema`. The run schema still distinguishes
ordinary and experimental protocols. The observer pins the run it launches.
Each `observations.json` carries an `execution` record with the protocol used
to advance the world, the completed-work hold policy, start tick, prior receipt
digest if resumed, and digests of the run and exact save. Replacing a run file
and its receipt digest alone fails verification. Incomplete bindings fail too.
The reader never follows a prior snapshot path from a run record.

Earlier v1 snapshots, including the 72,000-tick worlds from `57723db8`, retain
their declared protocols. Their `legacy-declaration` status permits private
comparisons. A new segment binds its own execution even when it resumes a
legacy source. Neither format establishes an uninterrupted history across runs.
The archive inventory for a snapshot counts one manifest per living resident
and two per death strictly after this segment's start, including the admission
that preceded each retirement. Earlier deaths stay in the life observations.

A new process can resume the verified snapshot in a separate writable directory.
It restores the gameplay GPU, checks tick, population, biological state, passive
statistics, and egg identities against the observations, then advances normally.
A successful reopen alone establishes serialization integrity. A subsequent
successful continuation establishes GPU restore and advancement. Neither
constitutes a bitwise comparison against an uninterrupted future.

## Matched sleep experiment on the T4

The default scheduler and the experimental Rest rule each ran on public seeds
21419, 53047 and 240910 for 18,000 uninterrupted ticks. Each world started
with the same four certified R86 founders, inherited chemistry, active ageing
and normal mutations. Neither players nor teachers participated. The two
conditions shared the same checkpoint schedule and waited for publication
before resuming the world clock. Only the sleep-entry rule differed.

| At tick 18,000 across three worlds | Matched control | Rest onset v1 |
| --- | ---: | ---: |
| Living creatures | 72 | 72 |
| Hatches / deaths | 60 / 0 | 60 / 0 |
| Creatures with a completed neural sleep cycle | 0 | 71 |
| Completed neural sleep cycles | 0 | 215 |
| Nonzero lifetime weights | 0 | 1,997,936 |
| Acquired connections still present | 0 | 197 |
| Bites that increased energy | 662 | 682 |
| Creatures that ate after physical sleep | 68 | 65 |
| Living creatures with mixed ancestry | 53 | 39 |
| Elapsed time for three runs | 29.5 min | 227.1 min |

The experimental rule enabled consolidation in all three worlds. The lifetime
weight count only tells us how many entries were nonzero. A larger number
does not establish recall, a better food choice or any other learned skill.
We observed no deaths during this interval. Survival after founder turnover
needs a longer run. These three pairs also leave the difference in mixed
ancestry unresolved. The experimental rule stays opt-in.

The GPU ran the production verifier at seven milestones per world, including
tick zero. Each snapshot reopened successfully. All recorded sealed actions
matched the GPU receipt counts, with no post-seal failures or premature
reproductive drive. An independent audit of the retained reports recomputed
126 BLAKE3 digests and checked 664 observations of residents against their
learning, structural and asset records. These are repeated observations of
the same populations. The disposable host retained no complete save after
verification. The compact reports cannot support a new cold reload.

- Source `cfdab851d57c0b8294b6ad72c30420189bc7457c`, Linux Vulkan, Tesla T4, 8 vCPUs.
- Executable SHA-256 `d97f5282d05dd141c65993f36751a23c5e0429087035c875b76cc6d13892215e`.
- Local evidence under `qualia-integration-20261226/colab-cfdab851/` in
  `sleep-pairs/` and `independent-crosscheck.json`.

## Ordinary R86 observations on 26 December 2026

On the local RTX 3050, three uninterrupted New Games reached the 24-creature
limit with 60 hatches, no deaths and no pre-puberty reproductive drive.
After 18,000 ticks per world, all 72 living creatures were adults. Across the
three worlds they took 633 bites and spent 203,490 creature-ticks in physical
rest. They completed **zero** native sleep cycles. Their active fast banks had
2,040,944 nonzero entries. All active lifetime weights were zero.

| Seed | Highest living generation | Hatches | Genome mutations in offspring | Successful bites | Physical rest bouts | Nonzero learning receipts | Adults for review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 21419 | 4 | 20 | 276 | 210 | 532 | 293,375 | 19 |
| 53047 | 3 | 20 | 270 | 217 | 412 | 258,445 | 20 |
| 240910 | 3 | 20 | 254 | 206 | 444 | 296,431 | 15 |

The 54 adults qualify for inspection. These results establish neither a retained
skill nor a promotion. In each world the founders were still alive at the end.
The evidence covers early generations. It does not establish turnover or
survival after the founders die.

A separate continuation of seed 240910 from tick 3,000 also ended with 24
residents. It reached generation 4, with 268 mutations, 213 bites and 17
adults for review. It replaces none of the three uninterrupted observations.
An independent comparison on this executable found different learning and
topology updates on the very first resumed tick even though both fresh
processes agreed with one another. A save that reopens and advances can
still change the course of a creature's life.

All four final snapshots were checked against their run records, observations,
candidate inventories, recovery files and 312 referenced assets apiece. The
runner was built from `f44de497939cf27a07537fef50ace800d4725b72`.
Its executable SHA-256 was
`eb2bfd2eaa1b5b575e1c89e1e724a5b584c935c80812f8f3348bb52fc91f898c`.
The lab run directories are `world-epoch-1-20261226` and
`qualia-integration-20261226/independent-epoch-audit`.

### Ordinary ageing and turnover

Seed 21419 kept running without a player or teacher. At tick 42,000
the four founders had died. All 24 residents were descendants, including
20 adults, with a highest living generation of four. The world recorded
24 hatches, 331 offspring mutations, 506 bites and no premature reproductive
drive. Eleven adults met the review criteria. The snapshot, its recovery
files and 317 assets were checked independently. This is one continuing
colony on the original `f44de497` runner.

A separate exact GPU checkpoint between milestones, at tick 40,692,
preserves founder 1 awake after one completed cycle. Its scheduler recorded
consolidated cycle 1. Its active fast and lifetime banks each held 28,520
nonzero entries and it had one acquired connection. The founder died at
tick 41,626. At 42,000 the surviving residents had zero completed cycles
and zero nonzero lifetime entries. A survey of survivors alone would miss
this example of natural consolidation. The intermediate file and its 317
assets are evidence of that state only. It has no milestone observations or
promotion decision.

That runner counted 865,008 GPU actions and 865,008 learning receipts, but
its per-life summaries recorded only 865,004 sealed actions. Each founder
lost the presentation row for its final tick when the runtime removed it
from the live roster. Preserve the original readings. In particular, the
recorded bite count cannot rule out an extra bite on a terminal tick.

At tick 48,000 the original run had recorded 32 hatches and 12 deaths.
All 24 survivors were descendants, including 22 adults. Eighteen
adults met the review criteria. The archive contains the original save,
observations, candidate list and run record. All four matched their receipt
digests. The older observer reported 1,005,161 sealed actions out of
1,005,169 GPU actions. The eight missing records limit conclusions about
these final ticks. The job stopped before 72,000 ticks. Its later working
checkpoint at 51,133 lacks a matching set of observations.

The updated observer retains those final actions through the end of the
tick and checks the total against GPU authority. New observations also
record completed cycles and the last consolidated cycle for each creature,
including retired ones. A missing count in an older file is unknown. The
lab evidence is under `world-epoch-1-20261226/uninterrupted-72k`,
`world-epoch-1-20261226/intermediate-authority` and
`qualia-integration-20261226/independent-epoch-audit`.

### Three ordinary colonies through tick 72,000

On 27 December the same R86 executable from `57723db8` ran three fresh
four-founder colonies on a Tesla T4. Each ran without a restart for 72,000
ticks with ordinary mutation, the production activity policy and no external
teacher or private language prior. The observer retained the final action of
each retiring creature. Each Island reached 44 hatches and 24 deaths. All
12 founders produced offspring. At the end, all 72 residents were adult
descendants with ancestry from both starting families.

| World seed | Highest generation | Offspring mutations | Bites | Energy gains | Hunger reductions | Residents that ate repeatedly | Native sleep cycles | Sealed decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 21419 | 4 | 645 | 909 | 898 | 836 | 22 of 24 | 15 | 1,582,142 |
| 53047 | 5 | 610 | 1,114 | 1,107 | 1,038 | 23 of 24 | 17 | 1,543,303 |
| 240910 | 4 | 592 | 987 | 985 | 894 | 23 of 24 | 15 | 1,577,343 |

Bites, physiological changes, cycles and decisions include retired lives.
Energy and hunger are the net changes on a bite tick. The same bite can
appear in both columns. All 4,702,788 sealed decisions had corresponding
learning receipts. The observers recorded zero post-seal failures and zero
reproductive drive ticks before maturity or after retirement.

**Who kept a change?** All three runs had zero complete neural sleep
cycles at tick 18,000. By tick 72,000, 46 of 144 creatures had completed
47 cycles. Eleven of the twelve adults observed with nonzero lifetime
weights at a checkpoint had died by the end. Inspecting only the last
generation misses those earlier changes.

On seed 53047, resident 27 completed two natural cycles, most recently
from fatigue. Its final active bank had 28,280 nonzero lifetime weights
and two new synapses. It ate 14 times, last at tick 55,796. The other
71 survivors had no nonzero lifetime weights. Fast changes and records
available for recall are separate. These counts alone cannot show that
a useful skill survived sleep or would benefit a newborn.

**Could the same saves be read on Windows?** The Windows
[breed inspector](../benchmarks/breed-promotion.md) at `5db3a36c` verified
all three published Linux endpoints, including the live assets. Their
review lists contained 21, 22 and 21 adults in table order. Only resident
27 on seed 53047 also met the saved learning checks. It hatched at tick
41,394 between publications. The inspector could check its birth record,
but the lifetime bank at birth was unavailable for a direct comparison.
The three original runs carry legacy declarations and support private
comparisons only.

**Four adults never attempted a meal.** All four had moved earlier.
At the end, fourteen adults had gone 128 consecutive steps without moving
despite trying. These four belonged to that group.

| Seed | Resident | Age in ticks | Nearest food at tick 72,000 | Terrain ahead |
| --- | ---: | ---: | ---: | --- |
| 21419 | 30 | 29,301 | 19.0 m | Steep slope |
| 21419 | 43 | 22,930 | 140.9 m | Water |
| 53047 | 34 | 23,786 | 94.7 m | Steep slope |
| 240910 | 48 | 21,018 | 101.5 m | Water |

For these four adults, all 512 reconstructed steps failed the terrain
check going forward. All 512 passed the terrain check in reverse. That
check cannot establish that other objects would allow a backward step or
that food was always out of reach earlier in life. Another adult, 32 on
seed 21419, made 81 failed attempts to eat other creatures or an oak.
A full Island can hide both movement and food recognition failures.

All 39 checkpoints, taken every 6,000 ticks including the start, passed
the native verifier. Independent checks covered 117 report digests, 1,171
per-life observations across checkpoints, and the transport hashes of all
1,477 files in the three portable endpoints. The endpoints also passed
936 asset checks and 216 lineage manifest checks. The older v1 save format
cannot independently prove the starting protocol. Treat the run records
and any [founder comparison](../benchmarks/breed-promotion.md) made from
them as private research. No founder was installed.

The local evidence is in `qualia-integration-20261226` under
`colab-57723db8/world-epoch-72k`, `ordinary-world-audit-57723db8` and
`resident-audit-57723db8`. The summaries retain each life, including deaths
and the exact last observed tick. Retained action windows cover only the
end of the living creatures' histories.


### Speech in the older colony

The saved Island allocates a new identifier when it emits speech. Seed
21419 ran without player or teacher input. At the seven checkpoints up to
and including tick 36,000 the next identifier was 1. At ticks 42,000 and
48,000 it was 108 and 342. That gives **341 utterances** across the run.
An observer stopping at tick 18,000 would have seen none.

The old per-life counter on `f44de497` counted selections of the primary
vocal action, including unsuccessful attempts. Six creatures accounted
for 10,655 such selections by tick 48,000. The world imposes a 32-tick
cooldown on spontaneous speech. The current counter uses the sealed
execution result for the vocal channel and includes successful speech
alongside other actions. Earlier per-life counts retain their old meaning.

The observations recorded zero heard tokens. At tick 42,000 the two
surviving creatures that had spoken were 43.4 and 155.6 metres from their
nearest peers. At tick 48,000 the surviving speaker was 74.0 metres from
its nearest peer. The [hearing radius](../../crates/alife_world/src/speech.rs)
is six metres. Those positions were sampled 11, 29 and 10 ticks after the
respective utterances. They cannot tell us where listeners were for every
utterance or what the speakers said. The nine checkpoints were verified
against their save, run and observation digests. See `speech-age-21419.json`
and `speech-distances-21419.json` in `qualia-integration-20261226`.

Across the three 72,000-tick runs, the utterance counters advanced by
636, 497 and 310, respectively. None of the three observers recorded a
heard token. The older action counter on
`57723db8` includes failed attempts in its 43,823 primary vocal selections.

A separate RTX 3050 replay on `694bb3a4` followed the older local Island
from tick 48,000 to 48,512. Recording left the replay unchanged. Of 11,980
sealed decisions, creature 20 won the vocal choice 512 times, with 496
rejections and **16 spontaneous calls**. All 16 used the same two symbols,
`gila gola`, with the roots `pain` and `cup`. At every delivery the nearest
peer was 72.6–74.0 metres away. No peer was in range. A separate four-founder
control registered a player token. This shows voluntary output and a working
player input path. It leaves peer exchange and comprehension untested.
See `qualia-integration-20261226/lesson-694bb3a4/older-3.verified.json` and
the call records in `older-3.speech.json`.


## Check the first tick after loading

Install `blake3` once in the Python environment used for this check. Each
reload must identify the exact bytes of the selected parent receipt, its
seed and its tick. The ordinary colony runner uses only the standard library.

```powershell
python -m pip install blake3==1.0.12
python -B scripts/check_world_epoch_resume.py --binary $exe --seed 240910 --boundary 3000 --output D:\Qualia-Runs\first-tick
```

This command plays through tick 3,001 and starts two more processes from the
same tick 3,000 snapshot. It verifies the files with the production loader and
checks each run's execution record separately. It compares the world, each
brain, the active assets and all observations. Each candidate's admission is
checked against its own archive. The script compares the
schedule actually used at tick 3,001. The GPU duration measured during that
tick is recorded separately for the following sample. It affects the sample's
digest. The [production policy](../../crates/alife_core/src/activity.rs) ignores
hardware pressure when choosing work. It retains the four-to-three microstep
transition at 75% brain ATP. A difference in committed state returns a nonzero
exit status.

For a comparison with acquired connections, use `--sleep-arm rest-onset-v1`
on the same command. Use `--sleep-arm matched-control` in a fresh directory
for its control. Each invocation applies one protocol to the uninterrupted
world and both reloads. The cohort runner and this check reopen the final
snapshot with the production loader in a separate process before accepting it.

The save now includes the creature's cached recall, attention evidence, concept
summary and refresh times. A creature also retains which audible messages it
has heard and when it last replied. An older save without these fields starts
with empty caches. Saving again preserves the new state. These values belong
to the individual and never enter an offspring's germline.

### Restart results on the RTX 3050

The build from `f0d09d9e8768742f5f8b19575381a40a5e86d191` passed the
following tests. In each row, the uninterrupted process and both processes
that reloaded the boundary agreed on the first new tick. Each brain, the
world, the applied schedule and the observations matched. The next GPU
duration samples varied, so the files differ byte for byte.

| Protocol | Seed | Saved tick | First tick compared | Creatures compared |
| --- | ---: | ---: | ---: | ---: |
| Ordinary R86 | 240910 | 3,000 | 3,001 | 5 |
| Matched control | 21419 | 3,600 | 3,601 | 6 |
| Rest onset v1 | 21419 | 3,600 | 3,601 | 6 |

At tick 3,600, both worlds on seed 21419 had four founders and two
offspring. Each had 26 offspring mutations, no deaths and zero ticks of
premature reproductive drive. The rest-onset world had two completed
cycles, two acquired connections and 55,216 nonzero lifetime entries. The
control had zero of each. This exercises recovery after structural learning.
This short observation cannot establish a survival benefit. Later samples
can differ even when the work selected by the scheduler agrees.

The executable SHA-256 was
`7de05ce651e64cf8b99084f7c75b1bc8352221be0acdff043894f704a7d6b497`.
The lab directory `qualia-integration-20261226` holds the three
`restore-probe-*` comparisons. The `independent-epoch-audit` directory holds
the two `f0d-boundary-21419-*` inventories with 78 verified assets each.

### Independent T4 restart

On a Colab T4, the Linux build of `f0d09d9e` also passed the ordinary
seed 240910 comparison from 3,000 to 3,001. All five residents matched
between uninterrupted play and the two reloads on that machine. The three
next duration samples were 9,120,352, 9,139,744 and 9,143,744 ns. The T4
lab record is `colab-f0d09d9e/gpu-t4-std/receipts/epoch_resume/first-tick.json`
under `qualia-integration-20261226`. Each device was compared with itself.
The check makes no claim of equality across drivers.

### Test several updates after a fresh launch

```powershell
cargo test --locked --release -j 2 -p alife_game_app --lib --features world-epoch -- --ignored --exact world_epoch::snapshot::restart::r86_replays_across_refreshes_in_a_new_process --test-threads=1
```

This [test](../../crates/alife_game_app/src/world_epoch/snapshot/restart.rs)
saves the four founders at tick 13 on seed 240910. The child process uses
the saved sample at tick 14. For ticks 15–37 it receives the first process's
recorded pressure samples so even the timing inputs in the receipts
match. It recomputes decisions, actions and learning from the restored state.
The test compares world signatures, cognitive context, GPU receipts and
learning changes on each tick, then checks the final resident states and
asset references. Both processes validate the referenced assets.

On the RTX 3050, the build from `07ed21dd` matched all 24 ticks and the
final resident checkpoints. This comparison excludes the last hardware
timing sample, which had yet to affect a tick. It tests replay with shared
timing inputs. Different loads can produce different schedules.

## Read the evidence

- `plan.json` and `cohort.json` identify the binary and outcomes. Logs keep
  periodic observations and failed attempts. A natural extinction ends a world
  when both residents and eggs are gone. Runtime failures remain failures.
- `seed-*/run.json` identifies the workload, seed, hardware, policy, source
  revision when supplied at build time, executable digest and continuation
  source. A continuation retains cumulative life observations. Its fresh
  `work/.active.lineage` archive backfills the current residents at restore.
  Those admissions are not births. Keep each segment's original archive.
- `archive.json` records reopened birth manifests and verified death counts.
  The runtime uses its ordinary genetic archive policy. Death receipts extend
  immutable admissions with final statistics. The observation history retains
  the last living body measurements. It does not infer a cause of death from
  those measurements. Exact acquired state for living subjects is in snapshots.
- `observations.json` links an egg genome to the newborn, then resolves both
  parent genomes and their founder ancestry. Generation is one plus the higher
  parent generation. Unhatched losses are recorded separately. Genome and
  appearance mutations are separate counts. Ancestry can mix even when the
  lineage ID stays unchanged.
- A bite requires a completed `Eat` channel with `Consumed` contact and matching
  sealed experience. Energy gain and hunger relief count measured changes on
  that tick. Repeated feeding spans at least 120 ticks. Post-sleep feeding
  requires sleep strictly between two bites. The observer retains the last
  sealed action when the runtime removes a retired organism. The final
  archive remains authoritative for lifetime statistics.
- Peer records are directional. Rival exits count observer–peer pairs whose
  genetic similarity began below the rival threshold and whose effective
  affinity crossed it with learned familiarity. These are descriptive
  observations, with no causal attribution of cortisol changes or mating choices.
  Neural receipts with nonzero weight changes, sleep, memory and consolidation
  are reported separately. They do not prove a particular learned skill.
- `experience.sleep_detail` records physical sleep ticks and bouts separately
  from ticks in a non-awake native scheduler phase. They can overlap. The original
  `sleep_ticks` is their union. Earlier receipts without detailed counts allow an
  exact split only when the world still has a zero cycle ID. Otherwise new counts
  start at `from_tick`. Check `gpu_brain.sleep.cycles_completed` and
  `last_consolidated_cycle_id` in the exact save, and inspect the active fast and
  lifetime weight banks separately. Resting bodies and fast learning alone cannot
  establish durable consolidation.
- In the current memory system, `fast_memories` counts the active records
  used by recall, including records available after sleep and reload.
  `lifetime_memories` counts a separate collection used by the legacy
  memory system. A zero there does not mean a creature forgot its experiences.
  To check specific evidence, follow the record through
  [compaction and restore](../../crates/alife_core/tests/suite/candidate_memory_retrieval.rs)
  and test what the creature recalls. The lifetime **weight** bank is
  a separate measure of neural change.
- `candidates.json` lists living, mature, post-puberty animals with positive
  health and energy, repeated and post-sleep feeding, a bite in the final
  quarter, measured energy gain or hunger relief, nonzero learning, and no
  observed premature or retired drive activity. This is an unranked review
  inventory. Check the exact snapshot for pending learning, consolidation and
  retained skills before any separate promotion decision. All other lives stay
  in the observations. No selection result feeds back into a world.
