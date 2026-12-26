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

A new process can resume the verified snapshot in a separate writable directory.
It restores the gameplay GPU, checks tick, population, biological state, passive
statistics, and egg identities against the observations, then advances normally.
A successful reopen alone establishes serialization integrity. A subsequent
successful continuation establishes GPU restore and advancement. Neither
constitutes a bitwise comparison against an uninterrupted future.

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
  requires sleep strictly between two bites. The runtime removes action
  summaries for organisms retired during the tick. Their final archive is
  authoritative for lifetime statistics.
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
- `candidates.json` lists living, mature, post-puberty animals with positive
  health and energy, repeated and post-sleep feeding, a bite in the final
  quarter, measured energy gain or hunger relief, nonzero learning, and no
  observed premature or retired drive activity. This is an unranked review
  inventory. Check the exact snapshot for pending learning, consolidation and
  retained skills before any separate promotion decision. All other lives stay
  in the observations. No selection result feeds back into a world.
