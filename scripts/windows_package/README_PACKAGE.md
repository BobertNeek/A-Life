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

Choose **Play** to enter the island. Click a creature, then click its portrait
to get closer. Hold the left button and rub side to side to pet it. Hold the
right button to lead it and release to let go. Click **Pause** or press
**Space** to stop the clock. Pick a speed and click **Resume** to play.
Open **?** for the field guide and your current keys.

- Open the apple to offer food. The creature decides whether to eat. Use
  **? → Care → Find last gift** to check where an offering went.
- Open the speech bubble, type a word and press **Enter**. When a creature
  hears you, click **Find listener** to see how it responds.
- Click open soil, then the garden tool. Open **Garden** on the top bar
  to check each bed. Choose **Visit Bed** to go back. Use the water drop
  on sprouts and the pear icon to harvest. If the sides are crowded,
  move loose items away from the frame and try again.
- For a fresh harvest, select a nearby creature and click the garden tool
  to offer it the pear. To keep it for later, hold the left button on the
  pear and press **X**. Open the satchel and click the pear to take it out.
- Use **? → Island → Find Studio**, click the building, then choose **Create
  ball**. Use **Find Kiln** on the same guide page and click the Kiln.
  Choose the ball, **Load ball** and **Fire**. Click the newborn’s portrait
  after the close-up or click its name to rename it.
- Open **Shaper** (**F9** by default) to build, lay paths or reshape terrain.
  Click once to start building or hold to finish faster. Use the curved
  arrows to undo and redo a change.

Press **Esc** for **Save**, **Worlds**, **Settings** and **Quit**. **Worlds**
lists your saves. **Play** takes you back to the current island. **Load**
reloads that island from disk. **Continue** reloads the last save. Cancel
the warning to keep unsaved changes. Save before quitting and wait for
the game to finish.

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

Close the game and copy the entire played folder together. Extract each new
build into a different folder. Keep these files and directories together.

- `target/artifacts/fvr05` holds launcher Islands named `phase3-new-game-<seed>.json`,
  their matching hidden lineage folders, in-game `world-slots` and interface settings.
- `crates/alife_world/tests/fixtures/production_voxel/gpu-brain` holds learned
  state referenced by those worlds. A world JSON alone is incomplete.
- `config/player_settings.json` stores display, audio and gameplay preferences.
  An explicit `-UiSettings` moves the world and settings directories next to
  the chosen interface file. GPU assets stay in the package.
- The shared lineage library can also use `%LOCALAPPDATA%\A-Life\lineage-library`.

If a launch fails, keep the error in the console and look for
`diagnostics/fvr08_acceptance/crash_summary.md`. Restore a complete backup
before retrying a damaged save. Keep the neural backend used to create it.
DirectX 12 neural compute requires DXC, which is not bundled.

Run a GPU and content check without opening a window or publishing a new save.
`-DryRun` by itself only prints the command.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_windows_production_voxel_package.ps1 -NewGame -Preflight -RequireGpu
```

See `package_metadata.json` for build identity, embedded assets and notice
paths. `WINDOWS_DEPENDENCIES.txt` lists the Windows dependencies and their
declared licenses. The Ferracotta and Fira Sans license texts accompany the
package. No project license has been selected for A-Life.
