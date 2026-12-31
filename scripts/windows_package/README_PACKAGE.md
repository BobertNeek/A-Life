# Qualia for Windows

Private, unsigned test build. Keep it local.

## Play

Extract the entire ZIP into a new, writable folder. Spaces in the path are fine.
Double-click **Play Qualia.cmd** once. Keep its console open until the game exits.
If you see “already opening or running”, return to the original window.
The first launch creates an Island with two Hearthkin and two Bramblekin.
They share the embedded R86 Standard2048 brain and have different inherited
chemistry. On later launches the same shortcut opens the most recently saved
launcher Island. If that Island is damaged or missing, the console lists
readable in-game Worlds by number, seed and tick. Type a number, check the
details and type **YES** to open that World. Press **Enter** at either prompt
to quit. Keep the original Island for recovery. An explicit `-ResumeSeed`
or an automated launch still stops on failure.

Use 64-bit Windows with a hardware GPU and a working Vulkan driver. Windows
also needs the x64 Microsoft Visual C++ v14 Redistributable. If Windows
reports a missing `VCRUNTIME140.dll`, install or repair that runtime from
Microsoft. The ZIP does not include it. Startup may take a while as shaders
compile. The game runs without Rust, Git, Python, Blender or a separate
Ferracotta install.

Choose **Play** to enter the island. Click a creature to select it without moving the camera.
Click its portrait to get closer. **Tab** and **Shift+Tab** move the camera
to the next or previous creature. Hold the left button and rub side to side to pet it. Hold the
right button to lead it. Release the button or move the pointer outside
the window to let go. Click **Pause** or press **Space** to stop the clock. Pick a speed and click **Resume** to play.
Open **?** for the field guide and your current keys.
The open hand pets. **Slap** (**B** by default) can hurt even a sleeping creature.

- Click **Bio** by the portrait to check hunger, temperature stress and other
  live readings. Point at a reading to see its signal number.
- Open the apple to offer food. The creature decides whether to eat. Use
  **? → Care → Find last gift** to check where an offering went.
- Select a creature and click the striped ball to place a toy.
  With Shaper closed, Shift + right-drag loose fruit or a ball. Aim the dots at a
  finished chime arch and release. Resume time to see it roll. Ripples
  show a hit.
- Open the speech bubble and type or pick words. Click the first button
  or press **Tab** to address the selected creature or everyone nearby.
  A matching name at the start takes priority. Click **Say** or press
  **Enter** to speak. **Find listener** visits a creature that heard you.
  Choose **Next listener** to visit the others.
- Click the sprout above to open **Garden**. Point at a pin to see its bed
  number and what it needs. Click a pin on the left to zoom in. Choose a bed
  in the middle or use the arrows, then click **Visit Bed**. **Next Ready**
  marks a bed you can water or pick. You can also select a bed on the
  Island map. **Find Soil** shows a planting spot.
  The button beside the satchel changes as you tend a bed. Use it to sow,
  water sprouts and pick the ripe pear. Resume play to let the plants grow.
  Hold the pear on the plant to lift it, or click the pear on the toolbar
  to set it beside the bed. Clear a landing spot if the bed is crowded.
- After picking a pear, click **Find creature** if it appears or select a
  nearby creature. Click the pear beside the satchel to offer it. If it stays
  on the ground, use **Find pear** to look again. Right-click loose fruit or another object
  to pick it up. It stays in hand when you release. Click clear ground to
  place it, or click the satchel or press **X** to store it.
  Open the satchel and click the pear to take it out.
- In **Shaper** (**F9** by default), scroll over the cards to browse or over
  the island to zoom. Pick a card and click to build. Hold the mouse button to
  finish faster. A single build returns control to the hand when playing.
  Select **Repeat** to keep building. To help again later, select **Move**, then hold **Shift**
  and the left button on the unfinished building. Middle-drag to pan,
  right-drag to orbit or right-click to cancel. Even when paused, trees
  grow and buildings take shape with Shaper open. Close it to freeze
  that progress. Reopen Shaper or resume time to continue.
- Add water with **Sculpt → Water** or **Spring**. Plant **Lotus** or **Marsh reeds**
  from the last **Grow** page. If the pond dries up, refill it to keep the
  plants growing and let lotus produce more bulbs.
- In **Grow**, select **Hearth oak** and click clear ground. Watch it branch
  and leaf out. Hold the young stem or the base in Grow to speed it up.
  Point at the base of the grown oak to find a fresh
  acorn, then press **Esc**, right-click the acorn and click the satchel.
  Set it down nearby and click **Find acorn** to watch it.
- **Paths**, **Grow** and **Sculpt** show the full brush width. Press `[` or `]`
  to resize it. **Paths** remembers the width you used there.
- Drag to lay **Paths**. Brick and Stone clear plants. **Erase** removes
  paving and keeps the slope and water. In **Sculpt**, choose **Ramp**
  and click each end. On page two, **Scoop** digs up clay and **Pour**
  puts it down. Hold **Shift** to swap those brushes, Raise and Lower,
  or Water and Drain. Shift with Spring drains. **Restore** resets
  ground, paths and water. Use the curved arrows to undo and redo.
- Use **? → Island → Find Studio**. Click the building and choose **Create
  ball**. Note the number. The checkmark shows which ball it updates.
  If a copy won’t fit, click the same Studio to reopen your session draft.
  Look under **? → Island** for **Next draft** and **Find draft**. Click
  the Studio to open the draft you chose. Export the design as a card
  with **Ctrl+Shift+S** before leaving the island to keep it.
  After making a copy, reopen the Studio to keep
  editing it while it’s there in this session. Right-click a clay ball, then click the
  Studio or its gold ring to edit that creature. **Kiln** applies the edits
  and loads the ball for firing. From the Kiln choose **Studio** to edit
  the same ball or **Take ball** to leave with it in your hand. Choose **Find Kiln** by the number or in **? → Island**,
  then click the Kiln. Match the number before choosing **Load ball** and
  **Fire**. Before firing, **Unload** leaves that ball in place so you can
  choose another. **Skip** ends the close-up. The newborn stays on the island.
  Click its portrait to find it or its name to rename it.

Press **Esc** for **Save**, **Worlds**, **Settings** and **Quit**. **Play**
takes you back to the current island. **Load** reloads that island from disk.
**Continue** offers the newest save. To return to the island you started
from after opening a numbered world, choose **Worlds**, then **Load** on
**Launcher Island**. Scroll with the wheel to see more worlds.
Check the island and day before confirming. Cancel
the warning to keep unsaved changes. Closing the window or choosing **Quit** gives you
**Cancel**, **Save and quit** and **Quit without saving**. The last option
leaves the previous save alone. Timed autosave starts off.

## Choose a world

Open PowerShell in the extracted folder. Start a separate Island with a fresh
seed, leaving the other saves intact.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_windows_production_voxel_package.ps1 -NewGame
```

For a repeatable choice, use an unused seed and reopen it later with
`-ResumeSeed`. Reusing the same seed with `-NewGame` will fail to protect the save.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_windows_production_voxel_package.ps1 -NewGame -Seed 240824
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_windows_production_voxel_package.ps1 -ResumeSeed 240824
```

`-Play` does the same thing as the shortcut. With no world option the script
loads the bundled demo. `-NewGame -Founder certified-hearthkin -Population 2`
or `-NewGame -Founder certified-bramblekin -Population 2` starts a single clan.
Use `-Profile MinimumSettings30x30` to try the lowest graphics profile.
Omit the override to use the saved graphics preference.

## Skins

Kilnkin is built in. To try the included editable Nova card on a new Island,
run these commands from the extracted folder. You can substitute a Ferracotta
JSON blueprint, an editable PNG card or a folder of 1 to 32 designs.

```powershell
$env:ALIFE_FERRACOTTA_SKIN = (Resolve-Path -LiteralPath '.\crates\ferracotta\assets\creatures\Nova.png').Path
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_windows_production_voxel_package.ps1 -NewGame
Remove-Item Env:ALIFE_FERRACOTTA_SKIN
```

Established families keep their forms. A screenshot is not an editable card.
Keep your own designs outside the package folder.

## Back up and recover

Development saves are disposable. Start a new Island when the save format changes.
For a same-build backup, close Qualia and copy the entire played folder,
including hidden files and folders. Keep these paths together:

- `target/artifacts/fvr05` holds launcher Islands (`phase3-new-game-<seed>.json`),
  their hidden save/journal files (`.phase3-new-game-<seed>.json.*`), hidden
  per-world asset stores (`.phase3-new-game-<seed>.assets`), hidden lineage
  folders (`.phase3-new-game-<seed>.lineage`), in-game `world-slots/world-N`
  folders (`sanctuary.json` with its matching hidden `.sanctuary.json.*`,
  `.sanctuary.assets` and `.sanctuary.lineage`), and interface settings.
- `config/player_settings.json` stores display, audio and gameplay preferences.
  An explicit `-UiSettings` moves the world, settings and per-world
  `.assets` directories next to the chosen interface file.
- The shared lineage library can also use `%LOCALAPPDATA%\A-Life\lineage-library`.

To restore a backup, close Qualia first and restore the entire played folder
into a clean folder (or replace a world's JSON, hidden `.json.*` files,
`.assets` folder and `.lineage` folder together—do not merge files from two
backups). If a launch fails, keep the console error and look for
`diagnostics/fvr08_acceptance/crash_summary.md`. Keep the neural backend used
to create the save. DirectX 12 neural compute requires DXC, which is not bundled.

Run a GPU and content check without opening a window or publishing a new save.
`-DryRun` by itself only prints the command.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_windows_production_voxel_package.ps1 -NewGame -Preflight -RequireGpu
```

See `package_metadata.json` for build identity, embedded assets and notice
paths. `WINDOWS_DEPENDENCIES.txt` lists the Windows dependencies and their
declared licenses. The Ferracotta and Fira Sans license texts accompany the
package. No project license has been selected for A-Life.
