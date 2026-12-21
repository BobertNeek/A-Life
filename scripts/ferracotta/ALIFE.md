# Using Ferracotta with A-Life

The bundled Studio and CLI (`ferracotta`), Bevy plugin (`bevy_ferracotta`) and
blueprint library (`ferracotta_core`) come from [Ferracotta 0.2.0](https://github.com/BobertNeek/Ferracotta/tree/v0.2.0).
All three local manifests set `publish = false`. Use the standalone repository
for registry releases and for regenerating the sample assets. Audit both the
root and export lockfiles when changing dependencies.

Ferracotta is optional. The world still chooses what a creature sees, learns and does. A different skin changes none of its senses, abilities, needs, hit detection or saved brain state.

## Try the editor

Run the following from the A-Life checkout.

```powershell
cargo run --locked --release -p ferracotta --bin ferracotta-studio
```

Hover over icons to see the controls. The [Studio guide](README.md) covers editing, importing a model, and exporting to Blender. Use **Ctrl + S** for a JSON blueprint or **Ctrl + Shift + S** for an editable PNG card. Screenshots and re-encoded images lack the embedded creature data.

## Dress a creature

Use a PowerShell session variable. The launcher adds Cargo's `ferracotta-creatures` feature when it sees the variable. The first command below just prints the launch command. To play, leave off `-PreviewCommand`.

```powershell
$env:ALIFE_FERRACOTTA_SKIN = 'biped'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -PreviewCommand
```

Choose a starter (`kilnivore`, `biped`, `quadruped`, `serpent`, `glider`, `ripple`, `blank`), a JSON blueprint, an editable PNG card or a folder with 1–32 skins. The combined input limit is 128 MiB. A folder with JSON files uses only those files, preserving existing family assignments. A folder without JSON uses all its PNG files as cards. To try Studio's Nova sample from the repository root, run

```powershell
$env:ALIFE_FERRACOTTA_SKIN = (Resolve-Path -LiteralPath .\crates\ferracotta\assets\creatures\Nova.png).Path
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1
```

A folder is sorted by path, then each creature's existing appearance archetype selects a family. Changing the folder contents may change which family is shown. Ferracotta selects the matching form and follows the game root, stride clock, expression, carrying and pause state. The mapping is read once at startup. An invalid collection leaves the usual A-Life renderer active. To go back to that renderer, remove the session variable before launching again.

```powershell
Remove-Item Env:ALIFE_FERRACOTTA_SKIN -ErrorAction SilentlyContinue
```

## Extract the independent project

Run `python scripts/ferracotta/package.py` with Python 3.11+ and Cargo. Add `--offline` if the pinned dependencies are cached. Use `--output path/to/new/folder` for another copy. The command creates a standalone Cargo workspace and a source ZIP under `dist/` and refuses to replace existing outputs.

The export includes the three Ferracotta crates, their resources, licenses, examples, tests, formatting settings and a separate Cargo manifest and lockfile. The guides include a starter card, an example edit program and screenshots of Studio and the import window. The standalone project has no dependency on the simulation. The exported Ferracotta sources use MIT or Apache-2.0. The bundled Fira Sans fonts have their own SIL Open Font License. The A-Life adapter, other game code, user files, game captures, trained weights and saves are excluded.

Test the extracted directory using the commands in its README before publishing your own copy. Local packaging never creates a public repository or publishes crates.
