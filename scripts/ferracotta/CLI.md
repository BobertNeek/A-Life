# Ferracotta CLI

Use **ferracotta** for scripts, headless renders, and batch pipelines, and **ferracotta-studio** for the desktop app. Both share the exact same mesher, Blender bridge, library, and document format. From a source checkout without installing, swap `ferracotta` for `cargo run -q --locked --release --bin ferracotta --`.

In the Windows ZIP, open PowerShell in the folder containing Ferracotta Studio.exe. Use `.\Tools\ferracotta.exe` in place of `ferracotta` in these commands. For the original 0.1.0 ZIP, use `.\ferracotta.exe` instead.

## Discover and inspect

```sh
ferracotta --help
ferracotta --schema
ferracotta --list-parts
ferracotta --search horn
ferracotta --starter kilnivore --inspect
ferracotta --open kilnivore.png --form baby --inspect
```

In 0.2.0 the Sculptiary features `kilnivore`, `pip`, `bramble`, `ripple`, `ochre`, `forest`, `nova`, `riptide` and `caldera`. You can also start from `blank`, `biped`, `quadruped`, `serpent` or `glider`. Run `ferracotta --schema` for the IDs in your build. The 0.1.0 release predates the newer starters and sample parts.

```sh
ferracotta --starter pip --inspect
ferracotta --list-parts --search pip
ferracotta --starter blank --attach sample-pip-ear --export ears.png
```

The 21 [sample creature parts](https://github.com/BobertNeek/Ferracotta/tree/main/examples/creatures/Parts) and the Tidepool sail appear with `"source":"sample"`. Use `sample-` followed by the file stem in a command or a `.fedit` program. For example, `ferracotta --starter riptide --attach sample-caldera-wing --at 2,0.25,1,0.15,0 --export flying-horse.png` adds a pair of wings. These parts are built into Studio.

In 0.2.0, `--list-parts` includes 111 catalog entries and 22 samples before any personal additions. Studio shows 132 of them in the tray. The CLI keeps `mouth-whisker` for older cards such as Pip. In the tray, use Kit smile (`mouth-kit`) for the same look.

For a machine-readable run, check the exit status first, then parse standard output as one JSON document. A failed command exits nonzero and writes an error to standard error. Graphics and build diagnostics may also appear there. Use the console binary on Windows so the shell waits for that exit status.

Inspection includes the family digest, selected form, spine, coat, and stable attachment IDs (including each attachment's `frame`). Inspecting an `.fpart` reports its top-level `frame` and `embed_depth`. The digest covers **all** forms. The base is `adult_female`. The other forms are `baby`, `adult_male`, `pregnant` and `elder`. A loaded blueprint without variants gets the same initial family as Studio.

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
* To pose a limb, use `{"op":"joint","target":"arm-stubclaw","index":2,"delta":[0.06,-0.02,0]}`. On a two-segment arm or leg, index 1 moves the elbow or knee and index 2 moves the hand or foot. The offset is in creature-local metres. Add `"mirrored":true` to apply the offset from the mirrored side. Use `unpair` first for independent edits.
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

An `.fpart` without `--part-id` captures the body. Standalone `--export name.fpart` writes the part file without adding to **Parts**. `--attach` accepts catalog IDs, sample IDs, library keys or part files. Use `--library ROOT` to isolate a project. The same root contains **Parts** and **Sculptiary**. Accepted source meshes and reusable pieces live there independently of their original file.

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
ferracotta --starter ripple --view 27 --capture ripple.png
ferracotta --capture palms.png --view front --pose inspecting --time 0.3 --clean
ferracotta --open critter.blend --as creature --review --capture review.png
```

## Preview a game template

Open the same menu a player will see in a host game. Use the sample folder included in a desktop download. From a source checkout, replace `tidepool` with `templates/tidepool`. The checkmark and the cross both exit the preview without saving.

```sh
ferracotta --template tidepool
ferracotta --template tidepool --capture preview.png --size 1280x760
```

The preview reads only the template. Combine it with `--size`, `--smoke` or `--capture`. In 0.2.0, pass `--view 34` with `--capture` to override the opening angle in degrees from the front. Use the [game integration guide](https://github.com/BobertNeek/Ferracotta/blob/main/docs/embedding.md) to set the starter, menu, icons, tools and allowed parts.

## Change the studio design

```sh
ferracotta --theme neutral --icons kilnivore
ferracotta --theme kiln --print-theme
ferracotta --list-icons
ferracotta --icons neutral --export-icons my-icons
ferracotta --theme neutral --icons my-icons --capture customized.png
```

Save the JSON from `--print-theme` as `theme.json` under the library root, or pass the file with `--theme FILE`. Colors use three sRGB bytes. Omitted fields use kiln defaults. Set `brickwork` and `glow` to zero to turn them off. A theme's `icons` selects the built-in fallback, independent of the colors.

Put replacements in `Icons/` under the library root or use `--icons DIR`. Keep only the icons you want to replace. Use `hand.mask.png` for a tinted alpha mask or `hand.png` for original colors. Each file must be a static square PNG up to 512 pixels and 2 MiB. Unknown names and duplicate slots are rejected. A built-in `--icons neutral` or `--icons kilnivore` bypasses the local folder. See [Bevy integration](https://github.com/BobertNeek/Ferracotta/blob/main/crates/bevy_ferracotta/README.md#customize-the-studio) for runtime changes.
