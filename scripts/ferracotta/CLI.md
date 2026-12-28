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

## Edit a skeleton and its mesh

Use **Build → Rig** in Studio. The same operations are available in both CLIs through `--apply`. Check `--schema` for `rig` before using an older binary. Keep an editable PNG card or family JSON. GLB is for playback and further work in 3D tools. Reimporting a model through the ordinary mesh importer does not restore all the native controls.

**Bind whole form** turns the visible pieces of the current age into one fitted mesh. It captures the colours, emissive details, joint hierarchy, skin weights, Walk and Greet. The pieces then share a surface finish and lose their individual part controls. **Bind body only** leaves modular attachments editable. Use whole form for welded regions. **Ball**, **Box**, **Rod** and **Ring** start fresh with a root joint. Ring is hollow around Y. Scale Y to make a short rim or a long cuff. Studio asks before converting or replacing a form.

On a crowded model, choose **Pick joint** and point at the surface. Studio shows the strongest joint and its influence. Click once to select it without changing the clay. **Focus** brings that joint closer. **Frame** fits the model again.

* In **Joints**, select a joint on the model or in the list. Drag from any joint with **Branch** to add a pivot inside existing clay, or use **Grow clay** to extend the surface too. Start again at the same parent to make siblings. Use **Move clay** to take the branch and its weighted vertices with you. **Pivot only** changes the bend point. Select **Reparent** and click the new parent to change a connection.
* In **Pose**, choose X, Y or Z. Scroll over a joint to bend it by five degrees per wheel step, or drag its ring. Scroll off the joints to zoom. **Local** shows the selected joint, its parent and its children. **Hide** clears the guides. **Preview** blends between the resting form and full bend. A saved bend becomes part of the Flex animation.
* **Weights** shows how strongly each area follows the selected joint. Set a weight and radius, then hover over the clay. An amber ring means the brush spans points led by different joints. Check the point count and the joints with the most clay under the brush in the side panel. Reduce the radius to stay on one finger, or use **One point** to touch a single vertex. Drag to paint. Each vertex can follow up to four joints. Its other influences adjust automatically. The heat map never becomes part of the creature's colour.
* **Weights → Paint → Whole piece** sets one weight across a connected surface, including the back. To fix an ornament slipping off a joint, select the joint, set **Weight** to 100% and turn on **Heat map**. Hover to see which points will change. The rest of the model dims. Click once on the ornament. A welded finger and palm count as one piece, so switch back to the brush for local edits. In a program use `{"op":"weight_piece","vertex":7,"bone":"Wrist","value":1}` with a vertex on the ornament. One Undo restores all the previous weights.
* **Weights → Soften** blends the influences of neighbouring vertices without reshaping the surface. Start with four passes and brush across a stiff bend. **Whole piece** applies one stroke to the entire connected piece you click. For the same edit in a program use `{"op":"soften","vertex":7,"passes":4,"radius":0.08}`. Omit `radius` for the whole piece or set it to zero for one vertex. Check the bend again before adding more passes. Too much blending can loosen a fingertip.
* In **Mesh**, drag clay, smooth a patch, split a triangle or extrude a face. Place a shape by clicking the surface, selecting a joint or setting its coordinates. The pencil buttons accept exact values. The vertex and face controls can also select points behind the visible surface.
* Use **Apply to all ages** to rebuild the other four forms from the active one. This replaces any overrides on those forms. Undo restores them. In a script use `"regenerate":true` on the base adult. Omit it to keep the other forms.

Try this wave on the supplied Kilnivore. Save the program as `wave.fedit`.

```json
{
  "version": 1,
  "operations": [
    {"op":"rig","edit":{"op":"bind"}},
    {"op":"rig","edit":{"op":"flex","bone":"arm-stubclaw-4.R.joint.0","degrees":[0,0,52]}},
    {"op":"rig","edit":{"op":"flex","bone":"arm-stubclaw-4.R.joint.1","degrees":[24,0,76]}},
    {"op":"rig","edit":{"op":"flex","bone":"ear-imp-2.L","degrees":[0,0,-24]}}
  ]
}
```

```sh
ferracotta --starter kilnivore --apply wave.fedit --export wave.png
ferracotta --open wave.png --inspect
ferracotta --open wave.png --rig-view pose
ferracotta --open wave.png --export wave.glb
```

Use `--rig-view joints|mesh|weights|pose|finish|reduce|clips` to open a panel directly. Add `--capture view.png` for a Studio screenshot. `--inspect` lists bone names, parents and pivots. Use `--export family.json` to inspect `design.source.vertices`, `design.source.triangles` and `design.rig.skin`. Indices start at zero. Joint positions are absolute rest coordinates in metres. Local `flex` angles use degrees. A rig can contain 256 joints, including its root.

For a new branch, use `{"op":"rig","edit":{"op":"add","parent":"Root","name":"Tip","position":[0.65,0.9,0],"radius":0.1,"grow":true}}` after `new` or `bind`. An ordinary branch transfers influence from a nearby connected patch of the parent. A radius of zero adds a pivot you can paint by hand. On a brush operation, a zero radius affects one vertex. `move` carries descendants and clay by default. Set `"carry":false` to move just the pivot.

**Growing fingers.** Choose Grow clay and Weld, then drag from the wrist past the surface. Start again on the wrist for each finger. Select Parent to step back up a branch. Separate keeps its own sleeve. Scripts set `"grow":true,"weld":true` on `add`.

**Shaping clay.** In Mesh, choose a shape and use Place, Scale and Turn. **Replace clay** keeps the joints and their motion but replaces the entire editable surface, paint and weights with the chosen shape on one joint. Scripts use `"replace":true` on `shape` for that operation. Leave it out to add a piece.

**Reshape** previews a change to one connected piece. Click it, adjust Move, Scale or Turn, then Apply or Cancel. Its pivot is the centre of its bounding box. The joints stay put. Both shape tools accept a per-axis `scale` from 0.05 to 8 and XYZ `rotation` in degrees from −180 to 180.

For a thin detail such as a nail, get it close to the finger and turn on **Fit to clay** before applying. The piece follows the nearest underlying surface and copies its joint weights. Check the sides and bend the joint before saving. A nearby second finger can attract part of the nail. Move it away or narrow the piece if that happens. The script equivalent is `{"op":"reshape","vertex":7,"fit":true}` with a vertex on the detail.

**Rebuild → Fuse clay** creates a continuous outside surface. Click the closed pieces to join. Amber pieces are selected. Click again to remove one or clear the selection to work on the whole form. Leave eyes and open surfaces out of the selection. More detail preserves narrower gaps and uses more vertices. Smoothing rounds joins and blends skin weights along the new surface. Thin details can vanish. Keep an editable copy and check the result in Pose. Use Undo to go back.

**Pose → Set axes** turns the local frame while the clay stays at rest. Red, green and blue show X, Y and Z. The wheel, ring and angle controls set the frame in mesh coordinates. Choose Bend to try the joint. Changing its axes also changes how existing keys bend it. A GLB export carries the rest axes into its joint transforms and inverse bind matrices.

Each line below is a separate rig edit. Use a vertex on each desired piece from the current mesh. Recheck IDs after joining or simplifying.

```jsonl
{"op":"shape","shape":"ring","bone":"Wrist","center":[0,0.2,0],"size":0.7,"scale":[1,0.6,0.84]}
{"op":"reshape","vertex":7,"offset":[0,0.03,0],"scale":[1.1,1,1],"rotation":[0,0,5]}
{"op":"fuse","pieces":[0,262],"detail":112,"smooth":0.55}
{"op":"orient","bone":"Thumb","degrees":[0,0,-48]}
```

**Finish.** Pick a joint, a connected shell, the entire mesh or a free brush. Toggle Fill to brush inside a region. Colour blends pigment at the selected opacity. Material assigns the chosen surface. Clear finish restores the coat material. In an edit program, wrap each of the following in `{"op":"rig","edit": ... }`.

```json
{"op":"finish","mask":{"bone":"Tip"},"surface":"metal","rgb":[194,135,55]}
```

Use `{"shell":7}` for the shell containing vertex 7, or `"all"` for the whole mesh. Add `"vertex":12,"radius":0.2` to brush within a mask. The `"brush"` mask requires a vertex. Omit both surface and rgb to clear a material. Strength ranges from 0 to 1 and affects colour.

**Clips.** Bend the joints in Pose, then open Clips and save a key. Set a new time, adjust the pose and save again. Play or drag Time to preview. Edit pose brings a sampled frame back to Pose. Use New clip to record another motion. In scripts, set `flex` angles then use `{"op":"key","name":"Point","time":0.5}`. Use `recall` to sample or `delete_key` to remove a key with the same fields. Saving again at a time replaces its key. Deleting the last key removes the clip. Each rig can hold 32 named clips of up to 128 keys between 0 and 60 seconds. Walk, Greet and Flex are reserved. GLB exports include the clips.

**Hold in clip** copies the current local bend to every key of a saved clip. Use `{"op":"hold","name":"Point","bone":"Index"}` for one joint or add `"branch":true` to include all descendants. Use `recall` or `flex` first to choose the bends. The parent can still move. Other clips keep their own keys. A nonzero bend needs a key at zero seconds. If the first key is later, Studio adds that starting key and keeps the original motion elsewhere. The operation reports an error if the extra key would exceed the limit.

**Blinking.** Give the lids their own joints. In a new clip, save a neutral pose at zero and a closed pose at the end. Leave other joints unchanged. Choose **Use to blink** or send `{"op":"eyelids","name":"Close eyes"}` for a saved clip with that name. Studio and host games layer the change from the opening pose over motion during a blink or sleep. With one key, its angles alone define the closed pose. Explicit clip playback takes priority. Switch off **Drives blink** or send `{"op":"eyelids","name":null}` to clear it. GLB includes the clip as an animation. Its player decides when to use it.

**Walking.** Match the first and last pose of a saved clip. Choose **Use to walk** or send `{"op":"walk","name":"Scuttle"}` to loop that clip during movement. GLB keeps the named clip and bakes a separate Walk animation. Click **Drives walk** again or send `{"op":"walk","name":null}` to restore the original gait.

**Greetings.** If a captured wave no longer fits a reshaped arm, record a new gesture and choose **Use to greet**. The equivalent edit is `{"op":"greet","name":"Snap"}` for a clip named Snap. Signalling now loops that gesture. GLB keeps Snap and bakes the new Greet. Click **Drives greeting** again or send `{"op":"greet","name":null}` to restore the captured greeting. Walking, blinking and greeting each use a separate clip. Assigning a new role clears that clip’s previous role.

**Simplify mesh.** Use `{"op":"reduce","fraction":0.42}` to aim for 42% of the original triangles. Simplify keeps points around the outline of each separate piece, including small ones like eyes. It also protects the outermost points along each axis for each joint at rest and at full Flex. This helps claws keep their reach. To protect thin shapes, Simplify checks the new triangles against other parts of the same piece at rest. Separate pieces can still overlap. Check bends and contact in the poses you plan to use. Those safeguards, boundaries, material changes and sharp changes in how the clay follows a joint can keep extra faces. Inspect vertex and triangle numbers again before the next edit.

Apply to all ages (or `"regenerate":true` on an adult edit program) rebuilds the other ages from the adult. Save a copy first if you have edited them individually. Binding preserves procedural growth for procedural bodies. Family files share identical data inside one document, so load the entire family before extracting a stage.

**Breeding.** A single rigged parent supplies the rig. Two compatible parents blend pivots, bends, vertex positions, pigments and weights. Joints match by name, parent chain and rest axes, even when siblings are stored in a different order. The rest cage, growth mode, vertex count and triangle order must also agree for full blending.

An extra finger or a simpler mesh can change that match. The child keeps one parent's complete mesh, skeleton and weights. Matching branches with the same pivots can still share bends. Pigment blends at unambiguous, coincident points led by the same joint. Unrelated rigs stay intact. Materials and clips follow the chosen donor. Studio reports the kind of match. Host games can apply the same rules to each life stage without altering their simulation genome. Save each parent's editable card to retain work the child did not inherit.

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
