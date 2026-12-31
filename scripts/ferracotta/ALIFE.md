# Using Ferracotta with A-Life

The bundled Studio and CLI (`ferracotta`), Bevy plugin (`bevy_ferracotta`) and
blueprint library (`ferracotta_core`) come from [Ferracotta 0.2.0](https://github.com/BobertNeek/Ferracotta/tree/v0.2.0).
All three local manifests set `publish = false`. Use the standalone repository
for registry releases and for regenerating the sample assets. Audit both the
root and export lockfiles when changing dependencies.

Normal Island play uses the bundled [Kilnkin](../../crates/alife_game_app/assets/creatures/kilnkin.json) in four clay colors. The world still chooses what a creature sees, learns and does. A different skin changes none of its senses, abilities, needs, hit detection or saved brain state.

## Try the editor

Run the following from the A-Life checkout.

```powershell
cargo run --locked --release -p ferracotta --bin ferracotta-studio
```

Hover over icons to see the controls. The [Studio guide](README.md) covers editing, importing a model, and exporting to Blender. Use **Ctrl + S** for a JSON blueprint or **Ctrl + Shift + S** for an editable PNG card. Screenshots and re-encoded images lack the embedded creature data.

If an ornament slips off during a bend, select its joint in Studio. [Weights → Paint → Whole piece](CLI.md#edit-a-skeleton-and-its-mesh) assigns the entire ornament in one click. Check the highlighted area first because welded clay counts as one piece.

## Pass a Studio edit to offspring

Open the **Studio** building to edit a clay ball. To bring in a standalone design, drop its original Ferracotta PNG onto the editor or use the folder at the top left. The editor keeps the current age selected. Use the adult icon to see a change made only to the adult. **Undo** restores the previous family. The upward arrow saves all five forms to a new card.

The check mark applies the draft to the selected ball. With no ball selected, the Studio keeps a draft. **Create ball** makes a separate ball and keeps the original. The cross discards the draft. Load the ball into the **kiln** to fire it. The creature carries its edited appearance independently of its simulation genome. See [the mouse controls](README.md#grow-and-bend-a-finger) for painting, weights and posing.

When two parents have the same mesh connections and matching joint names, parents and rest axes, their offspring can blend the shape, paint, bends and skin weights. Adding a finger or simplifying only one parent can break that match. The child then keeps one parent's mesh and skeleton together across all ages. Where joints still line up, their bends can blend. Paint can mix at unambiguous points that still line up on the same joint. Materials and clips stay with the chosen body.

In Clips, **Use to walk** ties a loop to movement. **Use to blink** ties an open-to-closed gesture to blinks and sleep. **Use to greet** plays the selected clip while the creature signals. Give each activity its own clip. These settings travel with the inherited body. The game still decides when each activity occurs.

## Dress a creature

Use a PowerShell session variable. The first command below just prints the launch command. To play, leave off `-PreviewCommand`.

```powershell
$env:ALIFE_FERRACOTTA_SKIN = 'biped'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -PreviewCommand
```

Choose a starter (`kilnivore`, `biped`, `quadruped`, `serpent`, `glider`, `ripple`, `blank`), a JSON blueprint, an editable PNG card or a folder with 1–32 skins. The combined input limit is 128 MiB. A folder with JSON files uses only those files, preserving existing family assignments. A folder without JSON uses all its PNG files as cards. To try Studio's Nova sample from the repository root, run

```powershell
$env:ALIFE_FERRACOTTA_SKIN = (Resolve-Path -LiteralPath .\crates\ferracotta\assets\creatures\Nova.png).Path
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1
```

A sorted folder assigns founder artwork by appearance archetype. Each island stores its own forms. Later folder changes do not replace an established family. Invalid libraries fall back to Kilnkin. To return to the default for a fresh island, clear the session variable.

```powershell
Remove-Item Env:ALIFE_FERRACOTTA_SKIN -ErrorAction SilentlyContinue
```

## Extract the independent project

Run `python scripts/ferracotta/package.py` with Python 3.11+ and Cargo. Add `--offline` if the pinned dependencies are cached. Use `--output path/to/new/folder` for another copy. The command creates a standalone Cargo workspace and a source ZIP under `dist/` and refuses to replace existing outputs.

The export includes the three Ferracotta crates, their resources, licenses, examples, tests, formatting settings and a separate Cargo manifest and lockfile. The guides include a starter card, an example edit program and screenshots of Studio and the import window. The standalone project has no dependency on the simulation. The exported Ferracotta sources use MIT or Apache-2.0. The bundled Fira Sans fonts have their own SIL Open Font License. The A-Life adapter, other game code, user files, game captures, trained weights and saves are excluded.

Test the extracted directory using the commands in its README before publishing your own copy. Local packaging never creates a public repository or publishes crates.
