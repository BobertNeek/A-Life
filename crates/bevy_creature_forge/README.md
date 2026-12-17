# bevy_creature_forge

A 3D creature creator with a desktop editor and a runtime for **Bevy 0.18**. Run `cargo run --release --bin creature-forge` to sculpt, paint, animate or import a model from Blender.

Attach editable, skinned creatures to entities in your own game. The plugin re-exports `creature_forge_core`. To embed it, keep both crates together, then adapt the local path in your game's Cargo.toml.

```toml
[dependencies]
bevy = "0.18"
bevy_creature_forge = { path = "../creature-forge/crates/bevy_creature_forge", default-features = false }
```

```rust
use bevy::prelude::*;
use bevy_creature_forge::{
    creature_forge_core::CreatureBlueprint, CreatureBlueprintComponent,
    CreatureForgeRuntimePlugin,
};

fn install(app: &mut App) {
    // Install once after the host's normal rendering, asset and PBR plugins.
    app.add_plugins(CreatureForgeRuntimePlugin::default())
        .add_systems(Startup, |mut commands: Commands| {
            commands.spawn((
                CreatureBlueprintComponent::new(CreatureBlueprint::preset_quadruped()),
                Transform::from_xyz(0.0, 0.0, -1.0),
            ));
        });
}
```

Your host provides the camera and lights. The [host example](examples/host.rs) is runnable without the editor or game files. To load a saved skin, read the JSON and pass `CreatureBlueprint::from_json(&text)?` to the component constructor. A change to the component is detected by Bevy. Call `mark_dirty()` if you edit it through code that bypasses change detection. If an update fails validation, the host can query `CreatureBuildError` on that entity. Forge holds its previous pose until you supply a valid blueprint.

### Host controls

Set `CreatureAnimationDriver` on the same entity for activity, speed, gaze, grip, expression and scale. Schedule host writes before `ForgePresentation` in `PostUpdate`. For a host-owned clock, set `paused = true` and supply `time_sec`. Movement belongs to the host. Removing the blueprint removes Forge's generated child while preserving the host and unrelated children.

Add `CreatureGround::new` with a thread-safe sampler accepting a world-space point and returning `Option<GroundHit>`. Each hit contains world height and normal. `CreatureGround::triangles` is a linear search for small test surfaces. A miss preserves the authored trajectory. Replace the component to refresh a paused creature after terrain changes.

The default `RenderTier::Auto` chooses distance from the nearest 3D camera. Use Near, Mid or Far to override. The torso uses 8, 4 or 0 fur layers respectively. Studio uses 20. A direct-drawing camera (`bevy::render::view::NoIndirectDrawing`) lets Forge draw the layers as instances when all active 3D cameras opt in. Otherwise Forge uses ordinary Bevy mesh entities. Choose after profiling your scene. The editor uses the 32³ interactive mesh while reshaping and a 48³ settled mesh. These edits run on the compute pool. Initial creation and ordinary runtime cache misses may bake synchronously.

Extend `CreaturePartRegistry.catalog` with a `PartDescriptor`. Use a stable unique ID, `external_asset: Some("parts/crest.glb".into())` for a rigid scene, and no limb chain. Place scene 0 in your game's assets with the origin at the socket, +Z pointing out. The path is supplied by the host registry. Missing registry entries can only use a fallback procedural shape. External scenes retain their own materials and are not embedded in exported blueprints, cards or GLBs.

### Feature choices

| Feature | What it supplies |
| --- | --- |
| All defaults disabled | Runtime, PBR materials, skinning, terrain probes and the visual catalog. The host owns platform setup. |
| `window` | Native desktop window and application features for the host and herd examples. |
| `editor` (default) | Window features, the Studio interface, file dialogs, card I/O, thumbnails, and optional Blender conversion. |

[Studio](src/desktop.rs) adds `CreatureForgeEditorPlugin` after the runtime. It creates its own camera, lighting, stage, input systems and icon UI for one primary window. Use it in a dedicated editing app or scene. A game that only displays authored skins needs the runtime alone.

To save through your own UI, clone `StudioFormBank`, call `store_current(&component.blueprint)` with the active `StudioCreatureRoot` and then `pack_for_save()` on that clone. Serialize as JSON or use `editor::encode_card`. `open_blueprint` handles JSON, PNG and trusted model files. Converting models or exporting native Blender files launches a local Blender process. Run that work outside the frame loop.

Licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
