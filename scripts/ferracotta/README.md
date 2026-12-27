# Ferracotta 0.2.0

Ferracotta is a free, open-source 3D creature editor and animation toolkit for Bevy 0.20.1. Sculpt a spine, attach parts, paint the surface, then take your creation for a walk. A Rust library, a desktop app and a [command-line interface](CLI.md) share the same editable files.

![Ferracotta Studio with the parts palette, manipulation tools and five forms.](studio.png)

Meet **Kilnivore**, a clay-eating gremlin with a kiln for a belly. His ears, eyelids, jaw, horns, clawed hands, feet, coiled tail and lit kiln are ordinary editable catalog parts. Try the [original editable card](kilnivore.png), one of the other built-in creatures, or a mesh of your own. The included procedural parts, shaders and icons work offline. Blender is optional for model conversion.

## Run Studio

Install Rust via rustup (the workspace selects 1.100.1), the native build tools for your platform and a graphics driver supported by Bevy. The desktop application is tested on Windows x64. Other desktop targets need the corresponding Bevy windowing dependencies and a native file dialog backend.

```sh
cargo run --locked --release --bin ferracotta
```

Install both launchers with `cargo install --locked --path crates/ferracotta`. Use `ferracotta` for terminal commands and `ferracotta-studio` to open a desktop window. Both accept a model, JSON family, PNG card or saved part as their first argument. On Windows you can drop a file onto the Studio executable.

Studio stores its local library under `~/Ferracotta` by default. The `studio` example uses its working directory. Set `FERRACOTTA_HOME` or pass `--library ROOT` to choose another location. The same root works for command-line edits. Back up both `Parts/` and `Sculptiary/`.

The first build compiles Bevy. For a quicker development build omit `--release`. Use a two-button mouse with a wheel. The editor has icon menus. Hover over a tool for its name, gesture or shortcut. Press **G** and choose the blank starter to begin with an empty body.

## Make it yours

The kiln theme and Kilnivore icons are independent. Try `ferracotta --theme neutral` for an unbranded studio, or `ferracotta --theme neutral --icons kilnivore` to keep the mascot. You can supply as few as one custom icon. Use `ferracotta --print-theme` for the editable colors and `ferracotta --list-icons` for the slots. See [theme files and icon packs](CLI.md#change-the-studio-design) or [live customization from Bevy](../../crates/bevy_ferracotta/README.md#customize-the-studio).

## Build, paint and try a creature

| Task | Controls |
| --- | --- |
| Orbit, pan, zoom | Right drag to orbit, even while carrying a part. When your hands are empty, middle drag to pan or scroll over empty space to zoom. Ctrl + wheel zooms over the creature outside placement. The lower right −/+ buttons zoom and F fits the creature. |
| Switch modes | The hand (1), brush (2) and running creature (3) along the top switch between Build, Paint and Test Drive. Hover any control to see its name. Click ? for help. |
| Find a part | Each category includes the built-in parts, pieces from the examples and your saved shapes. Choose the grid icon for **All parts** to browse everything. Scroll over the tray or click the arrows below it to change pages. |
| Add a part | Drag a thumbnail onto the creature, or click it and move the pointer over the surface. Release the left button or left-click to place. Esc cancels. |
| Adjust a part before placing | Scroll to resize. Hold the wheel button and move left or right to turn the part, up or down to tilt it. The preview stays on its contact point while you turn the part or orbit the creature. |
| Move parts and limbs | Choose the four arrows on the right. Drag ears, eyes, arms, legs or the head spine directly. Choose Body (B) for full spine and vertebra controls. |
| Reshape the body | Select the spine on the right (B). Pull an end arrow to extend, drag a vertebra to shape it, or drag the torso between nodes to lift it. Use +/− to insert or remove a vertebra. Enable free dragging to move off the center plane (Shift). |
| Try variations | In Build, click the dice at the bottom left. Each roll starts from the same design until you edit it. The dice keep the parts and joints, vary proportions together and try a new palette. Rigged, imported and brush-painted bodies keep their shape. Undo steps back one roll. |
| Breed two creatures | In Build, use the two parent buttons beside the heart at the bottom left. Choose each parent from the Sculptiary or open a file. Click the heart to edit their offspring. Undo restores the previous creature. |
| Reuse parts | Click the stack to see only **My Parts**. Pick any category to return to the full collection. The arrow into the tray (Ctrl + P) saves the selection, or the sculpted body with nothing selected. |
| Resize | Scroll over the target or choose Size (S). Drag the mint grip for uniform scale or a colored grip for one axis. Blue grips change joint thickness. |
| Rotate and reshape | Select Rotate (R or Tab) and a part. Drag the rings, enable the target for 15° snapping (Shift), or click the six arrows for precise steps. Reshape (M) shows the part’s shape handles. Select a vertebra in Body before switching tools to twist or blend it. |
| Symmetry | Toggle the mirror before placement, or click it on a selection to cycle symmetry (X). Under the spark, choose separate and drag one side of a pair (A). The flip button reverses handedness or bend (Ctrl + F). |
| Pose a limb | In Move, Shape or Body, drag a hand or foot directly or grab its mint cross. Drag a gold elbow or knee to bend the limb while keeping the tip in place. Orbit and drag again to adjust depth. Scroll over a joint to resize it. |
| Move a limb | In Move, Shape or Body, drag the shoulder or hip. Under the spark, choose free dragging to move an entire limb (Shift), or the chain to split and reattach a section (Ctrl). The same free drag option in Move offsets accessories from the surface. Click the active option again to turn it off. |
| Swap hands or feet | Pick an arm or foot in the tray and aim at a wrist or ankle ring. The new tip appears on the limb before you let go. Turn off the mirror first to replace only one side. |
| Copy or remove | Click the overlapping squares (Ctrl + D) to duplicate the selection with its ornaments. For a drag copy, open the spark and click the copy option (Alt). Drag a part clear of the model or back to the tray, or click the trash can to remove it. |
| Paint the coat | Choose the cube on the right for the whole coat. Under **Colors**, select a channel. Drag around the wheel for hue, outwards for saturation and along the strip for brightness. Click the hex value, type six digits and press Enter. The eyedropper samples the creature. |
| Coordinate colors | **Harmony** builds a palette around the primary color. Lock any channel to keep it through Harmony, coat presets, saved palettes and Build dice rolls. **Save coat palette** stores all four colors in your local library. Click a saved row to reuse it. **Neutral daylight** shows the colors under white lights. |
| Adjust a surface | Under **Materials**, choose a finish. Adjust texture size, depth, gloss, roughness and wear. Negative wear polishes the surface. These settings apply everywhere the creature uses that material. |
| Add markings | Open **Patterns** to try a coat preset or adjust the spacing, width, angle and density of markings. **Natural markings** adds a dark back, lighter belly and shading around features. |
| Paint a patch | Under **Brushes**, choose **Airbrush** for a soft stroke, **Gradient** for a two-color stroke or **Paint a material** for a local finish. For a gradient, set the first color, click **Swap**, then set the new first color. Drag from start to end. Adjust radius, hardness and opacity. Airbrush flow controls buildup while held. The mirror paints both sides. |
| Edit layers | Pick one of four layers. The eye hides it, the arrows move it, **Eraser** removes paint along a stroke and the trash can clears that layer. The number beside each layer counts samples. All four share a limit of 1,024 samples, including eraser strokes. Undo or clear a layer to free space. |
| Recolor one part | Choose the target on the right for Part Finish. Click the part, then pick its surface or color. In this mode the eraser resets only the selected part. |
| Preview | Click the mountain and choose a destination in the arena. Use the run, jump and pause buttons. Keyboard controls are WASD or arrows, Shift, Space and P. |
| History | The top arrows undo (Ctrl + Z) or redo (Ctrl + Y or Ctrl + Shift + Z). History stays in memory. |
| Save | The disk (Ctrl + S) saves JSON. The export arrow (Ctrl + Shift + S) saves an editable PNG. The folder (Ctrl + O) opens either. The camera (F12) saves a clean photo. |
| Exchange | The top import arrow (Ctrl + I) converts a model. The rig (Ctrl + E) exports the selected form to Blender. The cube (Ctrl + Shift + E) writes a rigged GLB. |

### Sculptiary and families

The five bottom icons switch between baby, adult female, adult male, pregnant and elder. Each form has its own editable geometry and coat. The DNA tool regenerates the other four forms from whichever form is currently open, after a confirmation prompt. Undo recovers overrides replaced by regeneration.

Open **Sculptiary** with the framed face (**G**). Click the pencil (**F2**) to change the name on all five forms. The check mark keeps the name in the editor. The disk saves an editable PNG card in `Sculptiary/`. Previous cards keep their original names. Existing cards in the older `creature_gallery/` directory remain readable. The two parent buttons and heart also work inside the Sculptiary. The host game controls health, intelligence, movement speed, perception and action outcomes.

A JSON blueprint or **original PNG card** preserves all five forms and embedded converted meshes. Resizing or recompressing a card in an image editor can remove the embedded data. A photo is a picture only. Keep the original JSON for further work.

## Grow and bend a finger

Open **Build → Rig** on a copy of a creature. Start with **Ball** for a simple palm. On an existing creature, **Bind body only** keeps accessories editable. **Bind whole form** turns the visible pieces into one editable mesh and replaces their separate controls.

1. In **Joints**, choose **Grow clay** and **Weld**. Set **Thickness** and drag from the wrist past the edge of the palm. Drag from the new tip to add a knuckle. Start again at the wrist for the next finger.
2. Choose **Pick joint** and point at the finger. The readout tells you which joint moves the most clay there. Click to select it, then choose **Focus** to work close up. **Frame** brings the whole model back.
3. In **Pose**, drag the ring or scroll over the knuckle. Scroll away from a joint to zoom. If the next finger bends too, open **Weights**. Warm colors show where the selected joint pulls hardest. Hover before painting. An amber ring means the brush reaches points controlled by different joints. The panel shows how many points it touches and names the main joints. Reduce **Radius** until the brush stays on the finger you want to fix. Set **Weight** to zero and brush over the clay that should stay still.

   If the knuckle pinches, choose **Soften** and brush along the crease. Try the bend again. More passes spread the bend farther. **Whole piece** softens all the clay connected to the spot you click. Undo to compare.

4. Use **Mesh** to shape the tip and **Finish** to color it. A connected piece can be the entire welded hand. Choose a joint or use the brush to paint just one finger.
5. In **Clips**, save the first key, choose **Extend by 1 s** and bend the finger in **Pose**. Save the second key. Click either key to check it. **Replace key** updates the pose at that time.

To add a nail, place a small flattened ball over the fingertip. Choose **Mesh → Reshape**, click the nail, turn on **Fit to clay** and inspect the preview from both sides. **Apply** makes it follow the finger as it bends. **Cancel** leaves it as it was.

For a creature with its own eyelid joints, save an open pose at zero and a closed pose at the end of a separate clip. Keep the body still between those keys. Click **Use to blink** to blink during movement and close the eyes for sleep. Click **Drives blink** again to switch this off. Previewing a saved clip plays its own poses exactly.

For a custom walk, start with a planted foot, key the stride and finish on the first pose. In **Clips**, click **Use to walk** and try moving the creature. Click **Drives walk** again to bring back the original gait.

If a captured wave clips through a reshaped limb, record a gesture that fits. Choose **Use to greet** to play it when the creature signals. Click **Drives greeting** to bring back the original wave. Use separate clips for walking, blinking and greeting. Changing a clip’s role keeps the keys.

To keep a finger still while the others curl, click an open key and choose **Edit pose**. Select its first joint and click **Hold in clip**. Choose **Branch** to include the knuckles. Compare **Original** and **With hold** at the same time. **Apply hold** updates all affected keys in one undoable edit. **Cancel** restores the working pose.

In Studio, use **Rebuild** to fuse overlapping clay or simplify a detailed model. The current form stays in place while the edit runs. **Cancel** discards the pending result. After it finishes, **Undo** restores the entire previous shape in one step.

Save an editable card or family JSON. **Apply to all ages** replaces the other forms. Keep a copy before using it if you shaped any ages separately.

See [the rig controls and script examples](CLI.md#edit-a-skeleton-and-its-mesh) for joining pieces, setting joint axes and simplifying a mesh.

## Blender and glTF

### Import a part or a creature

Drop a trusted `.blend`, `.glb`, `.gltf`, `.obj` or `.fbx` on Studio, or press **Ctrl + I**. Studio runs local Blender in the background with automatic script execution disabled. Set `BLENDER_BIN` to the Blender executable if discovery fails. Use one visible character, facing Blender −Y with Z up. Hide other objects. Names, vertex groups and materials help the importer suggest useful selections.

* **One part** (P) combines the visible pieces into one reusable object. Set a label, category and type, or type your own. Choose whether future placements should be mirrored. Confirm, then click the creature to place it. Esc cancels placement while keeping the part.
* **Whole creature** (Enter) opens **Identify parts**. Select a suggested region in the list or on the model. **N** adds a new selection. Assign triangles with **B**, erase back to the body with **E**, and return to picking with **V**. The brush affects visible faces by default. **T** toggles painting through the mesh. Use brackets or Shift + wheel for brush size. Right drag rotates, middle drag pans, the wheel zooms and **F** resets the view.
* Use **Ctrl + Z** and **Ctrl + Y** to revise the selections. Leave some triangles on the body. Each new selection needs faces and enough interior vertices to move. Escape dismisses a text field or menu first, then cancels the review. Confirming saves a creature card, adds reusable shapes to My Parts and replaces the current subject in one undo step. Cancelling review leaves the library alone.

![Pip’s right ear selected in Identify parts after importing a Blender model.](import.png)

Studio fits an editable seven-node spine to an imported body. Separate pieces get their own sockets. Regions cut from one connected surface share positions, normals and bone weights along their boundaries. Moving or reshaping a region pulls its interior while the boundary stays joined. Duplicate a region to place a free copy elsewhere. Edits do not reconstruct the original animation rig. A tagged leg on a sculpture is a region of skin. For a walking limb with a knee, use a procedural leg.

The converter reads evaluated geometry, vertex colors, simple material colors and simple image textures. It simplifies heavy models to a budget of 120,000 vertices. A body supports up to 32 selections beyond the torso. Geometry beyond that limit stays on the body. Animated glTF armatures use their rest pose. Native Blender files use the evaluated visible pose.

Studio 0.2.0 narrows simple hair ribbons using the opacity in their texture. The result is solid geometry. Complex shading networks, strand hair and Blender's lighting still need a new finish in Studio. A fitted body keeps its face in proportion when you generate a baby. You can then resize eyes or ears by hand.

All [seven sample creatures](../../crates/ferracotta/assets/creatures/) have editable limbs and spines. Move Nova’s head to carry the goggles along, or put Caldera’s wings on Riptide. Try changing the coat and testing the walk in Test Drive.

With symmetry on, the eye under the pointer keeps its original shape. The opposite eye mirrors it. Drop on the other side of the face to reverse the expression.

### Keep and exchange meshes

Opening, dropping or exporting a PNG card or JSON family leaves its embedded meshes in the document. Use **Ctrl + P** to save a selection. Reviewed model imports still add reusable shapes.

My Parts keeps each new shape as a self-contained `.fpart` recipe. Removing or undoing a placement leaves the library intact. Identical recipes share one shelf entry. An explicit classification on reimport updates the matching entry. Use the tray’s save button (**Ctrl + P**) to keep a reshaped version. When a saved shape is identical to a bundled one, the category shows it once and **My Parts** keeps the saved entry. A game can also [send indexed triangles directly to review](../../crates/bevy_ferracotta/README.md#review-meshes-from-a-host).

The active form exports as a new skeleton with weighted meshes, vertex colors and sampled Walk and Greet clips. Blender opens the project in bind pose. To play a clip, select the armature and choose the action in Blender's Action Editor. GLB export also works from the engine-independent crate.

```sh
cargo run --locked -p ferracotta_core --example export -- creature.glb creature.json
```

Exchange is visual and approximate. Complex Blender node graphs, an input rig, original clips, Studio fur layers and live wetness shaders are outside the exchange format. Custom Bevy scenes registered by another game must be provided separately. Keep the original Blender file and use different output names.

## Work with an agent

Ask for `ferracotta --schema` to discover operations and input limits. Edit a copy, inspect the receipt, and open the resulting PNG card in Studio. You can also drop a [versioned edit program](cinders.fedit) on the current creature and undo the whole program with one keystroke. The [CLI guide](CLI.md) covers reviewed imports, saved meshes, headless previews and rigged exports.

```sh
ferracotta --starter kilnivore --inspect
ferracotta --apply cinders.fedit --dry-run
ferracotta --apply cinders.fedit --bundle Cinders
ferracotta Cinders/card.png
```

## Add Ferracotta to a game

* [Core](../../crates/ferracotta_core/README.md) covers JSON, surface generation, IK, inheritance and GLB export without an engine.
* [Bevy plugin](../../crates/bevy_ferracotta/README.md) covers the runtime, ground probes, rendering tiers and the optional editor.
* [Host example](../../crates/bevy_ferracotta/examples/host.rs) runs a small Bevy app with a creature and no Studio interface.

```sh
cargo run --locked --release -p bevy_ferracotta --no-default-features --features window --example host
```

Supply `-- path/to/creature.png` to see your own skin. A host owns gameplay, locomotion and its entity transform. Ferracotta creates a visual child and responds to presentation inputs. You can distribute blueprints in your own Bevy project without shipping the editor.

## Verify locally

```sh
cargo fmt --all -- --check
cargo test --locked -p ferracotta -p bevy_ferracotta -p ferracotta_core --all-targets
cargo check --locked -p bevy_ferracotta --lib --no-default-features
cargo run --locked --release -p ferracotta --example studio -- --smoke
cargo run --locked --release -p ferracotta --example studio -- --capture-showcase captures
cargo run --locked --release -p bevy_ferracotta --features window --example herd
```

With Blender installed, also run `cargo test --locked -p bevy_ferracotta --features editor --lib -- --ignored --test-threads=1`. Use `--open path/to/model.blend --capture preview.png --clean` after Studio's `--` to capture a conversion. Pick fresh output paths and an empty showcase folder. Use `--help` for all the launch options. Graphics checks use a hidden desktop window and require an available graphics adapter and window system.

The herd example measures 1, 10, 25 and 50 distinct moving and paused creatures. Set `FERRACOTTA_FRAMES`, `FERRACOTTA_COUNT` or `FERRACOTTA_TIER` (`studio`, `near`, `mid`, `far`) to control the workload. `FERRACOTTA_LAYERS=entities` enables the ordinary shell path for comparison. Timing is hardware and build dependent. Mesh allocator bytes cover Bevy's mesh buffers only. Missing GPU diagnostics are reported as unavailable. Entity counts do not measure GPU draw calls.

## License

Use either the [MIT license](../../crates/bevy_ferracotta/LICENSE-MIT) or the [Apache License, Version 2.0](../../crates/bevy_ferracotta/LICENSE-APACHE). Each crate includes both texts. Fira Sans is distributed under the [SIL Open Font License 1.1](../../crates/bevy_ferracotta/src/editor/fonts/FiraSans-License.txt). Imported assets and other third-party dependencies retain their own licenses.
