# Ferracotta CLI

Use **ferracotta** for scripts and **ferracotta-studio** for the desktop. Both use the same editor, import code, library and saved documents. In this checkout, replace `ferracotta` with `cargo run -q --locked --release --bin ferracotta --` if the command is not installed.

## Discover and inspect

```sh
ferracotta --help
ferracotta --schema
ferracotta --list-parts
ferracotta --search horn
ferracotta --starter kilnivore --inspect
ferracotta --open kilnivore.png --form baby --inspect
```

For a machine-readable run, check the exit status first, then parse standard output as one JSON document. A failed command exits nonzero and writes an error to standard error. Graphics and build diagnostics may also appear there. Use the console binary on Windows so the shell waits for that exit status.

Inspection includes the family digest, selected form, spine, coat and stable attachment IDs. The digest covers **all** forms. The base is `adult_female`. The other forms are `baby`, `adult_male`, `pregnant` and `elder`. A loaded blueprint without variants gets the same initial family as Studio.

## Edit a copy

```sh
ferracotta --open kilnivore.png --apply cinders.fedit --dry-run
ferracotta --open kilnivore.png --apply cinders.fedit --bundle Cinders
ferracotta --open Cinders/card.png --inspect
```

[The example](cinders.fedit) changes the coat, horns and firebox of the supplied mascot. To guard against a concurrent edit, copy the original inspection's `digest` to the top-level `expected_digest` of your program. A stale digest or invalid operation rejects the entire program. The dry run reports the proposed document without writing output or library entries. Use a new destination for the real run.

An edit program is UTF-8 JSON, up to 2 MiB and 512 operations. Use `--apply -` to read it from standard input. A person can drop the same `.fedit` on an open document in Studio and undo it as one edit.

```json
{
  "version": 1,
  "form": "adult_female",
  "operations": [
    {
      "op": "attach", "part": "horn-cinder", "as": "crest",
      "symmetry": "centerline",
      "at": {"segment": 3, "t": 1.0, "direction": [0, 1, 0]}
    },
    {"op": "part", "target": "crest", "scale": [0.52, 0.58, 0.62]},
    {"op": "coat", "iris": [255, 139, 20]}
  ]
}
```

* Target an attachment by numeric ID or an earlier operation's alias. The receipt maps aliases to IDs and lists newly kept part keys in `stored_parts`.
* The segment index starts at zero, `t` is the fraction along the segment and the direction points out from the spine. Y is up and −Z is forward. Rotations use radians.
* Put `form` inside the program. Omit `regenerate` to preserve other forms. Setting it to `true` on the base regenerates the other four forms, including any overrides.
* Use `--schema` for the complete operation list, surface and pattern names, symmetry values and import categories.

## Exchange parts and models

```sh
ferracotta --open kilnivore.png --part-id 7 --export horn.fpart
ferracotta --open horn.fpart --inspect
ferracotta --starter biped --attach horn.fpart --at 2,0.8,0.75,0.4,-0.6 --single --export horned.png
ferracotta --open ear.blend --as part --label Sail --category Ears --type Long --pair --export sail.fpart
ferracotta --open critter.blend --as creature --plan-out proposal.json
ferracotta --open critter.blend --plan-in proposal.json --review
ferracotta --open critter.blend --plan-in proposal.json --dry-run
ferracotta --open critter.blend --plan-in proposal.json --bundle Critter
```

An `.fpart` without `--part-id` captures the body. `--attach` accepts catalog IDs, library keys or part files. Use `--library ROOT` to isolate a project. The same root contains **Parts** and **Sculptiary**. Accepted source meshes and reusable pieces live there independently of their original file.

For model import, install Blender locally or set `BLENDER_BIN` to its executable. Only open models you trust. The proposal keeps the source digest, mode, ordered groups and one group index per triangle. Group zero is the body of a creature. Each group needs faces and a label, category, type and pairing preference. Preserve the digest and face order when editing a proposal. Ferracotta checks it against the evaluated mesh. Regenerate it when the source changes. `--plan-out` only writes the proposal. `--review` opens a window where a person can select and reassign faces before confirming.

## Pick an output

| Option | Result |
| --- | --- |
| `--export name.json` or `--export name.png` | Editable family. A PNG also contains a portrait. |
| `--export name.glb` or `--export name.blend` | Rigged selected form with sampled animation. Native Blender output needs Blender. |
| `--sheet views.png` | Four CPU-rendered views of the selected form. No window or GPU needed. |
| `--bundle DIR` | New directory with `creature.json`, `card.png`, `rig.glb`, `views.png` and `manifest.json`. |
| `--capture screen.png` | Actual Bevy frame in a hidden desktop window. Add `--clean` to hide tools. |
| `--capture-showcase DIR` | A sequence of tool, form, expression and gesture checks in an empty folder. |

```sh
ferracotta --capture standing.png --view three-quarter --size 1440x900
ferracotta --capture palms.png --view front --pose inspecting --time 0.3 --clean
ferracotta --open critter.blend --as creature --review --capture review.png
```

## Change the studio design

```sh
ferracotta --theme neutral --icons kilnivore
ferracotta --theme kiln --print-theme
ferracotta --list-icons
ferracotta --icons neutral --export-icons my-icons
ferracotta --theme neutral --icons my-icons --capture customized.png
```

Save the JSON from `--print-theme` as `theme.json` under the library root, or pass the file with `--theme FILE`. Colors use three sRGB bytes. Omitted fields use kiln defaults. Set `brickwork` and `glow` to zero to turn them off. A theme's `icons` selects the built-in fallback, independent of the colors.

Put replacements in `Icons/` under the library root or use `--icons DIR`. Keep only the icons you want to replace. Use `hand.mask.png` for a tinted alpha mask or `hand.png` for original colors. Each file must be a static square PNG up to 512 pixels and 2 MiB. Unknown names and duplicate slots are rejected. A built-in `--icons neutral` or `--icons kilnivore` bypasses the local folder. See [Bevy integration](../../crates/bevy_ferracotta/README.md#customize-the-studio) for runtime changes.
