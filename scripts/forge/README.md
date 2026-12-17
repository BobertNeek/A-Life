# Creature Forge

A free, open-source 3D creature creator and procedural character renderer for Bevy 0.18. Start with a bare spine, a fox, a prowler, a serpent, a glider or a model of your own. Shape it, paint it, try a gait and save a portable family of five forms.

The workspace includes all the original procedural parts, shaders and icons. There is no game installation, asset pack, network service or Blender dependency for ordinary editing.

![The fox starter in the desktop creature editor, with an ear palette, viewport tools and five life stages.](studio.png)

## Run Studio

Use stable Rust with Cargo, the native build tools for your platform and a graphics driver supported by Bevy. The desktop application is tested on Windows x64. Other desktop targets need the corresponding Bevy windowing dependencies and a native file dialog backend.

```sh
cargo run --locked --release --bin creature-forge
```

To install the desktop application from this checkout, run `cargo install --locked --path crates/bevy_creature_forge`. Launch `creature-forge` or pass a model, JSON family or PNG card as the first argument. Windows users can drop a file onto the executable. The installed application keeps gallery cards in `Creature Forge/creature_gallery` under your home folder. The `studio` example uses the working directory and prints command line errors to the console.

The first build compiles Bevy. For a quicker development build omit `--release`. Use a two-button mouse with a wheel. The editor has icon menus. Hover over a tool for its name, gesture or shortcut. Press **G** and choose the last starter to begin with an empty body.

## Build, paint and try a creature

| Task | Controls |
| --- | --- |
| Orbit, pan, zoom | Right drag, middle drag, wheel over empty space. Ctrl + wheel always zooms. F frames the creature. |
| Switch modes | 1 builds, 2 paints and 3 opens the movement preview. Esc returns to the previous editing context. |
| Add a part | Drag a thumbnail onto the body. You can also click a thumbnail and then a socket. Right-click cancels placement. |
| Reshape the body | Drag the torso in Move mode. B exposes individual vertebrae and two growth arrows. Drag between the nodes to lift the body and extend its legs. Hold Shift to sculpt off the center plane. Insert adds a node. |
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

### Families and sharing

The five bottom icons switch between baby, adult female, adult male, pregnant and elder. Each form has its own editable geometry and coat. The DNA tool regenerates the four alternatives from the adult female. Undo recovers overrides replaced by regeneration.

Save the current family with the disk in the gallery. The gallery reads PNG cards from `creature_gallery/` beside the configured Studio save path. Pick either parent slot and choose a starter, saved card or file. The heart creates a new editable child. All of this is visual. Forge leaves health, intelligence, movement speed, perception and action outcomes to the host.

A JSON blueprint or **original PNG card** preserves all five forms and embedded converted meshes. Resizing or recompressing a card in an image editor can remove the embedded data. A photo is a picture only. Keep the original JSON for further work.

## Blender and glTF

**In** — Drop a trusted `.blend`, `.glb`, `.gltf`, `.obj` or `.fbx` onto Studio. Forge runs a local Blender process in the background with automatic script execution disabled. Blender must be installed for this conversion and for native `.blend` export. Point `BLENDER_BIN` at the executable if discovery fails. For example, in PowerShell run `$env:BLENDER_BIN = 'C:\path\to\blender.exe'`. Only open models you trust.

For best results, use one character in the active scene, face Blender −Y with Z up, hide unrelated geometry and name the main mesh **Body** or **Torso**. Keep ears, horns, eyes and other pieces as separate objects if you want to select them independently. Save a native Blender model in the pose you want to start with. Animated glTF armatures use their rest pose so a walk cycle cannot raise a foot on import.

The importer evaluates visible geometry, fits an editable seven-node spine and places separate meshes on the cage. It keeps vertex colors, simple material colors and samples simple image textures. It simplifies large models to fit a 120,000-vertex budget. Extra meshes beyond 32 attachment slots share the body cage. A single welded sculpture remains one editable surface. The importer cannot infer its hidden joints, semantic parts or animation controls. Hide or split pieces in Blender first if necessary.

**Out** — The active form exports as a new skeleton with weighted meshes, vertex colors and sampled Walk and Greet clips. Blender opens the exported project in bind pose. To play a clip, select the armature and choose the action in Blender's Action Editor. GLB export also works from the engine-independent crate.

```sh
cargo run --locked -p creature_forge_core --example export -- creature.glb creature.json
```

Exchange is visual and approximate. Complex Blender node graphs, an input rig, original clips, Studio fur layers and live wetness shaders are outside the exchange format. Custom Bevy scenes registered by another game must be provided separately. Keep the original Blender file and use different output names.

For batch work, Studio can convert files without opening a window. `--export` requires a new filename. Choose an input with `--open` or `--starter` (`biped`, `quadruped`, `serpent`, `glider`, `blank`).

```sh
cargo run --locked --release --example studio -- --open artist.blend --export editable.json
cargo run --locked --release --example studio -- --open editable.json --export rigged.blend
cargo run --locked --release --example studio -- --starter glider --export glider.png
```

## Add Forge to a game

* [Core](crates/creature_forge_core/README.md) covers JSON, surface generation, IK, inheritance and GLB export without an engine.
* [Bevy plugin](crates/bevy_creature_forge/README.md) covers the runtime, ground probes, rendering tiers and the optional editor.
* [Host example](crates/bevy_creature_forge/examples/host.rs) runs a small Bevy app with a creature and no Studio interface.

```sh
cargo run --locked --release -p bevy_creature_forge --no-default-features --features window --example host
```

Supply `-- path/to/creature.json` to see your own skin. A host owns gameplay, locomotion and its entity transform. Forge creates a visual child and responds to presentation inputs. You can distribute blueprints in your own Bevy project without shipping the editor.

## Verify locally

```sh
cargo fmt --all -- --check
cargo test --locked --workspace --lib
cargo check --locked -p bevy_creature_forge --lib --no-default-features
cargo run --locked --release -p bevy_creature_forge --example studio -- --smoke
cargo run --locked --release -p bevy_creature_forge --example studio -- --capture-showcase captures
cargo run --locked --release -p bevy_creature_forge --example herd
```

With Blender installed, also run `cargo test --locked -p bevy_creature_forge --lib -- --ignored --test-threads=1`. Use `--open path/to/model.blend --capture preview.png --clean` after Studio's `--` to capture a conversion. Pick fresh output paths and an empty showcase folder. Use `--help` for all the launch options. Graphics checks use a hidden desktop window and require an available graphics adapter and window system.

The herd example measures 1, 10, 25 and 50 distinct moving and paused creatures. Set `FORGE_FRAMES`, `FORGE_COUNT` or `FORGE_TIER` (`studio`, `near`, `mid`, `far`) to control the workload. `FORGE_LAYERS=entities` enables the ordinary shell path for comparison. Timing is hardware and build dependent. Mesh allocator bytes cover Bevy's mesh buffers only. Missing GPU diagnostics are reported as unavailable. Entity counts do not measure GPU draw calls.

## License

Use either the [MIT license](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE). Each crate includes both texts. Imported assets and third-party dependencies retain their own licenses.
