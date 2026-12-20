# Using Ferracotta with A-Life

The two bundled crates and the generated source ZIP are for local use. Both
manifests set `publish = false` so the export stays independent of the parent
workspace. Use the [standalone Ferracotta repository](https://github.com/BobertNeek/Ferracotta)
for registry releases. Audit both the root and export lockfiles when changing dependencies.

Ferracotta is optional. The world still chooses what a creature sees, learns and does. A different skin changes none of its senses, abilities, needs, hit detection or saved brain state.

## Try the editor

Run the following from the A-Life checkout.

```powershell
cargo run --locked --release -p bevy_ferracotta --example studio
```

Hover over icons to see the controls. The [Studio guide](README.md) covers editing, importing a model, and exporting to Blender. Use **Ctrl + S** for a Ferracotta JSON file to use in A-Life. The game reads JSON only. Studio can convert an original PNG creature card or a trusted model into JSON.

## Dress a creature

Use a PowerShell session variable. The launcher adds Cargo's `ferracotta-creatures` feature when it sees the variable. The first command below just prints the launch command. To play, leave off `-PreviewCommand`.

```powershell
$env:ALIFE_FERRACOTTA_SKIN = 'biped'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -PreviewCommand
```

Choose a starter (`kilnivore`, `biped`, `quadruped`, `serpent`, `glider`, `blank`), a full path to a JSON blueprint or a folder containing 1–32 JSON blueprints. The combined input limit is 128 MiB. For example, from the repository root after saving a file called `Kite.json` there, use the following.

```powershell
$env:ALIFE_FERRACOTTA_SKIN = (Resolve-Path -LiteralPath .\Kite.json).Path
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1
```

A folder is sorted by path, then each creature's existing appearance archetype selects a family. Changing the folder contents may change which family is shown. Ferracotta selects the matching form and follows the game root, stride clock, expression, carrying and pause state. The mapping is read once at startup. An invalid collection leaves the usual A-Life renderer active. To go back to that renderer, remove the session variable before launching again.

```powershell
Remove-Item Env:ALIFE_FERRACOTTA_SKIN -ErrorAction SilentlyContinue
```

## Extract the independent project

Run `python scripts/ferracotta/package.py` with Python 3.11+ and Cargo. Add `--offline` if the pinned dependencies are cached. Use `--output path/to/new/folder` for another copy. The command creates a standalone Cargo workspace and a source ZIP under `dist/` and refuses to replace existing outputs.

The export includes only the two Ferracotta crates, their resources, licenses, examples, formatting settings and a separate Cargo manifest and lockfile. The guides include a starter card, an example edit program and screenshots of Studio and the import window. The standalone project has no dependency on the simulation. The exported Ferracotta sources use MIT or Apache-2.0. The bundled Fira Sans fonts have their own SIL Open Font License. The A-Life adapter, other game code, user files, game captures, models, trained weights and saves are excluded.

Test the extracted directory using the commands in its README before publishing your own copy. Local packaging never creates a public repository or publishes crates.
