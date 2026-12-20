# Ferracotta

Ferracotta is a free, open-source 3D creature editor and animation toolkit for Bevy 0.20.1. Sculpt a spine, attach parts, paint the surface, then take your creation for a walk. A Rust library, a desktop app and a [command-line interface](CLI.md) share the same editable files.

![Kilnivore in Ferracotta Studio with the parts palette, manipulation tools and five forms.](studio.png)

Meet **Kilnivore**, a clay-eating gremlin with a kiln for a belly. His ears, eyelids, jaw, horns, clawed hands, feet, coiled tail and lit kiln are ordinary editable catalog parts. Try the [original editable card](kilnivore.png), one of five other starters, or a mesh of your own. The included procedural parts, shaders and icons work offline. Blender is optional for model conversion.

## Run Studio

Install Rust via rustup (the workspace selects 1.100.1), the native build tools for your platform and a graphics driver supported by Bevy. The desktop application is tested on Windows x64. Other desktop targets need the corresponding Bevy windowing dependencies and a native file dialog backend.

```sh
cargo run --locked --release --bin ferracotta
```

Install both launchers with `cargo install --locked --path crates/bevy_ferracotta`. Use `ferracotta` for terminal commands and `ferracotta-studio` to open a desktop window. Both accept a model, JSON family, PNG card or saved part as their first argument. On Windows you can drop a file onto the Studio executable.

Studio stores its local library under `~/Ferracotta` by default. The `studio` example uses its working directory. Set `FERRACOTTA_HOME` or pass `--library ROOT` to choose another location. The same root works for command-line edits. Back up both `Parts/` and `Sculptiary/`.

The first build compiles Bevy. For a quicker development build omit `--release`. Use a two-button mouse with a wheel. The editor has icon menus. Hover over a tool for its name, gesture or shortcut. Press **G** and choose the last starter to begin with an empty body.

## Make it yours

The kiln theme and Kilnivore icons are independent. Try `ferracotta --theme neutral` for an unbranded studio, or `ferracotta --theme neutral --icons kilnivore` to keep the mascot. You can supply as few as one custom icon. Use `ferracotta --print-theme` for the editable colors and `ferracotta --list-icons` for the slots. See [theme files and icon packs](CLI.md#change-the-studio-design) or [live customization from Bevy](../../crates/bevy_ferracotta/README.md#customize-the-studio).

## Build, paint and try a creature

| Task | Controls |
| --- | --- |
| Orbit, pan, zoom | Right drag, middle drag, wheel over empty space. Ctrl + wheel always zooms. F frames the creature. |
| Switch modes | 1 builds, 2 paints and 3 opens the movement preview. Esc returns to the previous editing context. |
| Add a part | Drag a thumbnail onto the body. You can also click a thumbnail and then a socket. Right-click cancels placement. |
| Reshape the body | Drag the torso in Move mode. B exposes individual vertebrae and two growth arrows. Drag between the nodes to lift the body and extend its legs. Hold Shift to sculpt off the center plane. Insert adds a node. |
| Reuse parts | The stack icon opens My Parts. Click a category to filter, click it again to clear, or click the stack again for the catalog. Ctrl + P saves the selection, or the sculpted body if nothing is selected. |
| Resize | Wheel over a part or vertebra. S exposes scale controls. The center grip scales uniformly and colored grips change one axis. Drag shoulder and limb grips for more local changes. |
| Rotate and reshape | Tab or R shows rotation rings. Hold Shift for 15° steps. M shows part-specific shape handles. Select a vertebra for twist or blend. |
| Symmetry | A during placement creates one side. A-drag a mirrored part to separate the two sides. X cycles the selected part through single, centered and paired modes. Ctrl + F flips handedness or bend. |
| Attachments | Move a shoulder by dragging the limb. Select it and drag an orange joint to bend or extend. Drop a hand or foot at the tip to swap it. Ctrl-drag a joint to split or reattach a section. Shift-drag a body accessory to offset it from the surface. |
| Copy or remove | Alt-drag or Ctrl + D copies a part with its attached ornaments. Drag it clear of the model or back to the palette to remove it. Delete removes the selection. |
| Paint | Select a coat, pattern, material and pigment channel. Use the palette, color field or eyedropper. Paint the body with color, wetness, drying, trimming, growth and directional comb tools. Brackets resize the brush. Select a part for its own finish and pigment. |
| Preview | Select an activity or expression. Walk with WASD or the arrow keys, Shift to run, Space to jump. Click a destination in the arena. Try the ramp or enable the juvenile companion. P pauses. |
| History | Ctrl + Z undoes. Ctrl + Y or Ctrl + Shift + Z redoes. History stays in memory. |
| Save | Ctrl + S writes a JSON blueprint. Ctrl + Shift + S writes a PNG card with embedded data. Ctrl + O opens either. F12 saves a photo without editing controls. |
| Exchange | Ctrl + I converts a model. Ctrl + E exports the selected form to Blender. Ctrl + Shift + E writes a rigged GLB without Blender. |

### Sculptiary and families

The five bottom icons switch between baby, adult female, adult male, pregnant and elder. Each form has its own editable geometry and coat. The DNA tool regenerates the four alternatives from the adult female. Undo recovers overrides replaced by regeneration.

Open **Sculptiary** with **G**. Its disk saves an editable PNG card in `Sculptiary/`. Existing cards in the older `creature_gallery/` directory remain readable. Choose two parents from starters, saved cards or files and click the heart to create an editable offspring. The host game controls health, intelligence, movement speed, perception and action outcomes.

A JSON blueprint or **original PNG card** preserves all five forms and embedded converted meshes. Resizing or recompressing a card in an image editor can remove the embedded data. A photo is a picture only. Keep the original JSON for further work.

## Blender and glTF

### Import a part or a creature

Drop a trusted `.blend`, `.glb`, `.gltf`, `.obj` or `.fbx` on Studio, or press **Ctrl + I**. Studio runs local Blender in the background with automatic script execution disabled. Set `BLENDER_BIN` to the Blender executable if discovery fails. Use one visible character, facing Blender −Y with Z up. Hide other objects. Names, vertex groups and materials help the importer suggest useful selections.

* **One part** (P) combines the visible pieces into one reusable object. Set a label, category and type, or type your own. Choose whether future placements should be mirrored. Confirm, then click the creature to place it. Right-click cancels placement while keeping the part.
* **Whole creature** (Enter) opens **Identify parts**. Select a suggested region in the list or on the model. **N** adds a new selection. Assign triangles with **B**, erase back to the body with **E**, and return to picking with **V**. The brush affects visible faces by default. **T** toggles painting through the mesh. Use brackets or Shift + wheel for brush size. Right drag rotates, middle drag pans, the wheel zooms and **F** resets the view.
* Use **Ctrl + Z** and **Ctrl + Y** to revise the selections. Leave some triangles on the body. Each new selection needs faces and enough interior vertices to move. Escape dismisses a text field or menu first, then cancels the review. Confirming saves a creature card, adds reusable shapes to My Parts and replaces the current subject in one undo step. Cancelling review leaves the library alone.

![An evaluated Blender model with its right ear selected for review.](import.png)

Studio fits an editable seven-node spine. Separate pieces get their own sockets. Regions cut from one connected surface share positions, normals and bone weights along their boundaries. Moving or reshaping a region pulls its interior while the boundary stays joined. Duplicate a region to place a free copy elsewhere. Edits do not reconstruct the original animation rig. A tagged leg on a sculpture is a region of skin. For a walking limb with a knee, use a procedural leg.

The converter reads evaluated geometry, vertex colors, simple material colors and simple image textures. It simplifies heavy models to a budget of 120,000 vertices. A body supports up to 32 selections beyond the torso. Geometry beyond that limit stays on the body. Animated glTF armatures use their rest pose. Native Blender files use the evaluated visible pose.

### Keep and exchange meshes

My Parts keeps each new shape as a self-contained `.fpart` recipe. Removing or undoing a placement leaves the library intact. Identical recipes share one shelf entry. An explicit classification on reimport updates the matching entry. Use **Ctrl + P** to keep a reshaped version. A game can also [send indexed triangles directly to review](../../crates/bevy_ferracotta/README.md#review-meshes-from-a-host).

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

Supply `-- path/to/creature.json` to see your own skin. A host owns gameplay, locomotion and its entity transform. Ferracotta creates a visual child and responds to presentation inputs. You can distribute blueprints in your own Bevy project without shipping the editor.

## Verify locally

```sh
cargo fmt --all -- --check
cargo test --locked --workspace --lib
cargo check --locked -p bevy_ferracotta --lib --no-default-features
cargo run --locked --release -p bevy_ferracotta --example studio -- --smoke
cargo run --locked --release -p bevy_ferracotta --example studio -- --capture-showcase captures
cargo run --locked --release -p bevy_ferracotta --example herd
```

With Blender installed, also run `cargo test --locked -p bevy_ferracotta --lib -- --ignored --test-threads=1`. Use `--open path/to/model.blend --capture preview.png --clean` after Studio's `--` to capture a conversion. Pick fresh output paths and an empty showcase folder. Use `--help` for all the launch options. Graphics checks use a hidden desktop window and require an available graphics adapter and window system.

The herd example measures 1, 10, 25 and 50 distinct moving and paused creatures. Set `FERRACOTTA_FRAMES`, `FERRACOTTA_COUNT` or `FERRACOTTA_TIER` (`studio`, `near`, `mid`, `far`) to control the workload. `FERRACOTTA_LAYERS=entities` enables the ordinary shell path for comparison. Timing is hardware and build dependent. Mesh allocator bytes cover Bevy's mesh buffers only. Missing GPU diagnostics are reported as unavailable. Entity counts do not measure GPU draw calls.

## License

Use either the [MIT license](../../crates/bevy_ferracotta/LICENSE-MIT) or the [Apache License, Version 2.0](../../crates/bevy_ferracotta/LICENSE-APACHE). Each crate includes both texts. Fira Sans is distributed under the [SIL Open Font License 1.1](../../crates/bevy_ferracotta/src/editor/fonts/FiraSans-License.txt). Imported assets and other third-party dependencies retain their own licenses.
