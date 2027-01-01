# A-Life

A-Life is an artificial-life game and research workspace built with Rust and Bevy 0.20.1. Creatures learn and act through neural policies that run on the GPU. The world validates their actions.

## Quick start (Windows)

Install Rust through rustup and Git for Windows. The workspace selects Rust 1.100.1 automatically. The PowerShell wrappers use Git Bash. Playing requires a hardware GPU. Windows uses Vulkan by default. See [graphics and neural backends](docs/DEVELOPMENT.md#graphics-and-neural-backends) for DirectX 12.

```powershell
# Start with two Hearthkin and two Bramblekin, as in the New Game menu
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -NewGame

# Fresh game with 1 creature and a fresh seed
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -NewGame -Population 1

# Check the existing save, assets, and GPU without opening a window
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -DryRun

# Check a new founder in a temporary world without creating a player save
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -NewGame -Population 1 -DryRun

# Print the Cargo command without running it
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -PreviewCommand

# Build local Windows package
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/package_windows_production_voxel.ps1
```

Default presentation profile: `MinSpecComfort1080p` (`MinimumSettings30x30` is the graphics floor; cognition always requires GPU).

## The first few minutes

Choose **Play** to enter the island in front of you. **Continue** offers the most recent save. After switching to a numbered world, use **Worlds** to load the original **Launcher Island**. Click a creature to inspect it without moving the camera. **Tab** and **Shift+Tab** focus the next and previous creatures. Click the portrait for a closer view. Use **Pause** or **Space** to stop the clock. You can choose a speed while paused and click **Resume** when you’re ready. Open **?** for the field guide and your current keys. **Quit**, **Alt+F4** and the window close button offer **Cancel**, **Save and quit** or **Quit without saving**. Timed autosave is off by default.

- Click **Bio** beside the portrait to see hunger, temperature stress and other live readings. Hover a reading to see its signal number.
- Hold the left mouse button over a creature and rub side to side for a second. Watch the needs panel and the creature itself. Click its name to rename it. **B** is a slap and can hurt a sleeping creature.
- Select a creature or a patch of ground and open the apple. The teal ring shows where the food will land. Pick a food, then click **Find food** to watch. Each creature decides whether to eat. Later, use **? → Care → Find last gift** or press **Z**.
- Select open soil and click the seedling to plant a lantern pear. If the spot is blocked, click where the green ring appears or press **Escape** to cancel. Click the water drop when the plant sprouts. To return, click the bed on the Island map. In **Garden**, hover over a pin to check a bed, then click to select it. **Next Ready** marks a bed you can water or pick. Click **Visit Bed** to go there. Click the pear on the toolbar to set the ripe fruit beside the bed. Choose **Find creature** if it appears, or select a nearby creature yourself. Click the pear beside the satchel to offer it. You can also hold the ripe pear on the plant, then click the satchel to store it.
- Select a creature and click the striped ball to place a toy. The Hand reuses up to four balls. If they’re all packed, take an **Offered ball** from the satchel and set it down. With Shaper closed, Shift + right-drag a loose ball or fruit to aim. Point the dots at a finished chime arch and release. Watch for ripples when it strikes.
- Click the speech bubble and type or choose words. Click the first button or press **Tab** to address the selected creature or everyone nearby. A matching name at the start takes priority. Click **Say** or press **Enter** to speak from the selected spot. The ring shows how far your voice travels. Click **Find listener** to visit the named creature. If others heard you, **Next listener** visits them one by one. If you have nowhere to speak from, choose **Keep draft**, select a spot and reopen the bubble.

## Clay families and buildings

Open **? → Island** and choose **Find Studio** or **Find Kiln**. Click the building in the middle of the view to open it.

A clay ball can awaken naturally. For a ball with two parents, the baby’s coat blends their Ferracotta forms. Appearance edits can pass to descendants without changing their biology.

- **Studio** opens the in-game Ferracotta editor. Select **Create ball** to bring the design into the world as a new clay ball at this Studio. Drop an existing ball here to edit its appearance at each life stage. Hover over the checkmark to see which ball it updates. With no ball loaded, the checkmark keeps a draft for this session. If a new ball won’t fit, click the same Studio to reopen the draft. Clear a spot outside the Studio before trying again. To return to an earlier design, choose **? → Island**, use **Next draft** if you have several, then **Find draft**. Click the Studio to open it. Drafts last until you quit or load another world. Export an editable PNG card with **Ctrl+Shift+S** to keep all five forms. **Create ball** leaves the original unchanged. Reopen the Studio to keep editing the copy while it’s still there in this session. Drop another ball on the Studio to switch. Use **Find Kiln** beside the ball number to see the nearest finished Kiln. If the message has faded, use **? → Island → Find Kiln**.
- **Kiln** opens a separate firing screen. Choose a loose clay ball with the arrows and select **Load ball**, or drop one directly on the Kiln. If a ball is in your satchel, take it out and set it down first. To change your choice, select **Unload** before firing. The ball stays at the Kiln. Choose another with the arrows or press **Escape** to leave. **Fire** awakens the creature on the next simulation tick. A paused island advances just enough for the hatch and the newborn’s first decision, then stays paused. If the island is full, the ball keeps its original deadline.
- **Awakening** follows the newborn in close-up as its own coat, limbs and features emerge from the clay. Choose **Skip** or press **Enter** or **Escape** to return to the island early. After the close-up, click the newborn’s portrait to find it or click its name to rename it. Skipping the close-up leaves the newborn in the world.

**Settings → Gameplay → Pause in Studio** starts off. Right-click a clay ball and click a Studio or its gold ring to edit the creature. Choose **Kiln** in Studio to apply the edits and load that ball. In the Kiln, **Studio** opens the selected creature for editing and **Take ball** returns to the island carrying it. Only **Fire** requests awakening. See the [Ferracotta guide](scripts/ferracotta/ALIFE.md) to choose different founders.

### The Shaper’s hand

- Hold **right-click on a creature** and drag toward open ground to lead it. It walks at twice its maximum unassisted speed and takes over again when you release the button or leave the window. Use **Shift + right-click** to pick it up. Click to put it down, or drag and release in one motion.
- Right-click a loose item to pick it up. It stays in your hand until you click again to place it. Click the **satchel** or press **X** to store it. Shift + right-drag rolls a toy or fruit. The drawer accepts food, tools, toys and clay balls. A stored clay ball keeps its remaining time until awakening.
- Click the satchel or press **X** with an empty hand to open the drawer. Select an item to take it, then click to place it on the island.
- With the hand in view, press **Ctrl + Shift + H** to see its skeleton. The two orange dots mark the thumb and index fingertips. Press again to show the clay.

### Shape the island

Drag empty ground with the **left button** to pan or the **right button** to turn and tilt the camera. While building, middle-drag to pan and right-drag to orbit without putting the tool away. **Alt + middle-drag** also rotates. Scroll to zoom toward the pointer. Move in close to the pavilion to see beneath its roof. A click selects a tile and a double-click recenters the camera.

Click **Shaper** or press **F9** by default. You can change its shortcut in Settings. All designs are available. Scroll over the cards or click the arrows to browse. Scroll over the island to zoom. Select a building to see it on the island before placing it. Releasing after a single placement returns you to the hand while construction continues. Use **Repeat** to keep building. If you deliberately paused, Shaper stays open so the building can finish. **Studio** and **Kiln** are separate buildings. With rotation snapping on and grid snapping off, a kiln snaps against either side wall of a Studio. You can still move them independently.

With the island paused, keep Shaper open to watch trees grow and buildings take shape. Close Shaper to freeze that progress. Reopen it or resume time to carry on.

- **Buildings** shows the footprint and what will be cleared. Turn with **R** or **Shift+R**. Click to let a structure form over 10 to 40 seconds or hold the mouse button to fire it in about 2.4 seconds. To help finish it later, select **Move**, then hold **Shift** and the left mouse button on the building. Use Move, Copy, Remove or Repeat to revise the village.
- **Paths**, **Grow** and **Sculpt** show the full brush width. Use `[` and `]` to resize it. **Paths** remembers your last path width. Brick and Stone clear plants and small rocks. Sand and Grass leave them in place. Choose **Erase** or hold **Shift** and drag to remove paving while keeping the slope and water. Use **Undo** to recover plants cleared by your last stroke.
- **Grow** plants a seedling on open ground. Watch branches emerge and leaves unfold. Point at the young stem or the base to check progress. Hold the left button there to help it grow. You can come back later with any Grow card selected. Point at the base of a mature Hearth oak to find a fresh acorn if one has fallen. Press **Esc** to leave Grow, then right-click the acorn and click near a creature or on the satchel. When you set it down on new ground, click **Find acorn** to watch what happens. Hold **Shift** in Grow to uproot the selected kind.
- Make a pond with **Sculpt → Water** or **Spring**, then plant **Lotus** or **Marsh reeds** from the last **Grow** page. A dry root keeps its progress. Refill the pond to resume growth and let lotus produce bulbs again.
- **Sculpt** raises, lowers, levels and smooths the terrain. Choose **Ramp**, click the first end and move the pointer to see the width, span and height change. Click the other end to finish or press **Esc** to cancel. On the second page, **Scoop** digs up clay. **Pour** spends the clay in your hand to raise the ground. **Water** adds a pool, **Spring** keeps adding water and **Drain** clears water and springs.
- Hold **Shift** to switch between Raise and Lower, Scoop and Pour, or Water and Drain. Shift with Spring also drains. Release Shift to return to your selected brush. **Restore** resets the ground, paths and water.

Use **[** and **]** to resize the brush. **Ctrl+Z** and **Ctrl+Y** undo and redo design changes. **Esc** or right-click cancels a selection or closes the tray. Save the island to keep the layout, landscape and work in progress.

### Watching the island

Zoom in on a creature as it turns, picks something up or takes a bite. Ferracotta eyes lead the turn and a free hand can follow a carried object. Studio forms keep their authored clips. A form without arms uses the usual carry position. A bite gesture follows confirmed eating, so offering fruit alone will not trigger it.

Try cutting into a slope and adding a spring above the cut. The color of the earth changes with depth. Whitewater follows the slope of the moving water. Repeated trips flatten the grass until it grows back. These tracks last for the current session. Leaf colors cycle over sixteen island days.

With sound on, listen for the change from sand to paving and the reflections inside a workshop. The two founding families have different musical phrases. A birth, loss, alarm or reunion after time apart can interrupt the regular score. These cues use the Music volume. The extra clay fragments and grass movement respect Reduced Motion.

## Live shader editing on Windows

Run `./scripts/dev_hot.ps1 -NewGame` from PowerShell for a separate development game.
Use `-PreviewCommand` to inspect the command. Windows links Bevy statically because
the full renderer exceeds the DLL export limit. On other desktop systems the script
adds `bevy/dynamic_linking` unless you pass `-DynamicLinking:$false`.

The `dev-fast` feature is an alias for `hot-reload`. Bevy watches
the visual assets under `crates/alife_game_app/assets`. During gameplay, `hot-shaders`
checks the cognition WGSL in `crates/alife_gpu_backend/shaders` between ticks. Edits to the shared ABI file require a
rebuild so resident buffers keep their layout. A failed validation leaves the previous kernels active.
Use a disposable world for shader experiments. Rust source changes need a rebuild.

## Play on Google Colab

**Testing while your PC is offline** — [Open the graphics test in Colab](https://colab.research.google.com/github/BobertNeek/A-Life/blob/main/scripts/colab/smoke.ipynb).
Use a fresh high-memory T4 and select **Runtime → Run all**. The notebook
builds the latest `main` on that VM and checks GPU cognition and a rendered
720p frame in a disposable world. The build uses GPU runtime minutes too.
Choose **Runtime → Disconnect and delete runtime** after the test or on failure.

On Windows, double-click [Play A-Life on Colab](scripts/Play%20A-Life%20on%20Colab.cmd).
Requires Git, uv, OpenSSH, the [Colab CLI](https://github.com/googlecolab/google-colab-cli)
with SSH support, and a signed-in paid account with a [positive compute balance](https://research.google.com/colaboratory/faq.html).
Run `colab usage` to check the account. Colab charges compute units until the VM stops.

The launcher builds the committed game on a high-memory CPU VM when the local Linux
cache is missing. It then runs the production frontend and GPU cognition on a
separate high-memory T4. Video, sound, keyboard and mouse travel over Colab SSH. No public port
or Drive mount is needed. The first launch starts a new world with one creature.

```powershell
# Optional settings and checks
uv run --script scripts/colab/play.py --gpu L4 --resolution 1920x1080
uv run --script scripts/colab/play.py --build-only
uv run --script scripts/colab/play.py --smoke
```

Save in the game, exit normally and leave the console open until the transfer
finishes. Each successful exit backs up the cloud profile under
`%LOCALAPPDATA%\A-Life\Colab`. The next session restores the latest backup.
Local gameplay saves are separate. A VM disconnect can lose progress since the
last transfer. The silent smoke test uses a disposable world and writes
`target/colab/smoke.png`. If the launcher itself is interrupted, use `colab sessions`
and `colab stop -s NAME` to release only the session it printed.

## Project map

Read only what your task needs:

| Document | Purpose |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Repo-wide engineering rules (see nearest crate `AGENTS.md` too) |
| [Vision](docs/VISION.md) | Product direction, principles, and non-goals |
| [Controlling architecture](docs/architecture/ALife_Complete_Organism_and_Intelligence_Architecture_v2.0_CONTROLLING.md) | Intended organism, gameplay, and deferred research design (`AOA-*`) |
| [Status](docs/STATUS.md) | Current integration state, limits, and unmeasured areas |
| [Architecture](docs/ARCHITECTURE.md) | Current crate map, neural tick, biology, persistence, and boundaries |
| [Roadmap](docs/ROADMAP.md) | Path from care loop to releasable game, scaling, and deferred research |
| [Development](docs/DEVELOPMENT.md) | Build/check commands, controls, headless traces, and GPU benchmarks |
| [Reference](docs/REFERENCE.md) | World/physics rules, brain classes, inheritance, SLM rules, and evidence terms |
| [Evidence](docs/EVIDENCE.md) | Evidence standards and historical campaign links |
| [Docs index](docs/README.md) | Full map of core guides, training workflows, and historical archives |
| [Lantern Garden](docs/LANTERN_GARDEN.md) | Minimal on-screen text, Hand care loop, kinship album, orchard, and nursery art |
| [Training guides](docs/training/README.md) | Offline GPU/CPU training workflows, single-current checkpoint, rehearsal |
| [N2048 survival benchmark](docs/benchmarks/n2048-survival.md) | Score instinct, transfer and autonomous Island reproduction for deployment |
| [Lifelong habitats](docs/benchmarks/qualia-lifelong-habitats.md) | Disclosed cross-save habitat evaluation and aging-policy comparisons |

## Reproducing older builds

Revision `340e9017` contains the original Blender builders, GeneForge previews,
and retired offline experiments referenced by older generation receipts.
To inspect them alongside the current checkout, run
`git archive --format=zip --output=../alife-builders-340e9017.zip 340e9017 scripts crates`
and extract the archive in a separate folder. The game loads the built assets directly.

## Hard boundaries (current codebase)

- **GPU-authoritative gameplay:** Production cognition runs in WGSL; unavailable hardware returns `Unavailable` with zero CPU fallback. Opt-in offline CPU training (`alife_training/cpu-backend`) is separate and reported as CPU.
- **World authority:** `alife_world` owns perception, unscored legal candidates, validation, outcomes, and sealed experience; Bevy presentation is strictly read-only.
- **Grounded teaching & private SLM:** External teachers act through ordinary spatial perception. The local SLM provides optional bounded translation or offline developmental priors only; it never selects actions, targets, rewards, or weights.
- **Scalable brains:** `Standard2048` is a reference class, not a global shape (`N512`/`N1024`/`N2048` production-admissible; `N4096`–`Ascended5M` research tiers).
- **Honest status:** Missing observations are `Unknown`, `Unavailable`, or `Blocked`—never a pass.

## Licensing

No project license has been selected for A-Life. Third-party assets retain their own licenses and notices.
