# bevy_ferracotta

A 3D creature creator with a desktop editor and a runtime for **Bevy 0.20.1**. Run `cargo run --release --bin ferracotta` to sculpt, paint, animate or import a model from Blender.

Attach editable, skinned creatures to entities in your own game. The plugin re-exports `ferracotta_core`. To embed it, keep both crates together, then adapt the local path in your game's Cargo.toml.

```toml
[dependencies]
bevy = "0.20.1"
bevy_ferracotta = { path = "../ferracotta/crates/bevy_ferracotta", default-features = false }
```

```rust
use bevy::prelude::*;
use bevy_ferracotta::{
    ferracotta_core::CreatureBlueprint, CreatureBlueprintComponent,
    FerracottaRuntimePlugin,
};

fn install(app: &mut App) {
    // Install once after the host's normal rendering, asset and PBR plugins.
    app.add_plugins(FerracottaRuntimePlugin::default())
        .add_systems(Startup, |mut commands: Commands| {
            commands.spawn((
                CreatureBlueprintComponent::new(CreatureBlueprint::preset_quadruped()),
                Transform::from_xyz(0.0, 0.0, -1.0),
            ));
        });
}
```

Your host provides the camera and lights. The [host example](examples/host.rs) is runnable without the editor or game files. To load a saved skin, read the JSON and pass `CreatureBlueprint::from_json(&text)?` to the component constructor. A change to the component is detected by Bevy. Call `mark_dirty()` if you edit it through code that bypasses change detection. If an update fails validation, the host can query `CreatureBuildError` on that entity. Ferracotta holds its previous pose until you supply a valid blueprint.

### Host controls

Set `CreatureAnimationDriver` on the same entity for activity, speed, gaze, grip, expression and scale. Schedule host writes before `FerracottaPresentation` in `PostUpdate`. For a host-owned clock, set `paused = true` and supply `time_sec`. Movement belongs to the host. Removing the blueprint removes Ferracotta's generated child while preserving the host and unrelated children.

Add `CreatureGround::new` with a thread-safe sampler accepting a world-space point and returning `Option<GroundHit>`. Each hit contains world height and normal. `CreatureGround::triangles` is a linear search for small test surfaces. A miss preserves the authored trajectory. Replace the component to refresh a paused creature after terrain changes.

The default `RenderTier::Auto` chooses distance from the nearest 3D camera. Use Near, Mid or Far to override. The torso uses 8, 4 or 0 fur layers respectively. Studio uses 20. A direct-drawing camera (`bevy::render::view::NoIndirectDrawing`) lets Ferracotta draw the layers as instances when all active 3D cameras opt in. Otherwise Ferracotta uses ordinary Bevy mesh entities. Choose after profiling your scene. The editor uses the 32³ interactive mesh while reshaping and a 48³ settled mesh. These edits run on the compute pool. Initial creation and ordinary runtime cache misses may bake synchronously.

Extend `CreaturePartRegistry.catalog` with a `PartDescriptor`. Use a stable unique ID, `external_asset: Some("parts/crest.glb".into())` for a rigid scene, and no limb chain. Place scene 0 in your game's assets with the origin at the socket, +Z pointing out. The path is supplied by the host registry. Missing registry entries can only use a fallback procedural shape. External scenes retain their own materials and are not embedded in exported blueprints, cards or GLBs.

### Feature choices

| Feature | What it supplies |
| --- | --- |
| All defaults disabled | Runtime, PBR materials, skinning, terrain probes and the visual catalog. The host owns platform setup. |
| `window` | Native desktop window and application features for the host and herd examples. |
| `editor` (default) | Window features, the Studio interface, file dialogs, card I/O, thumbnails, and optional Blender conversion. |

[Studio](src/desktop.rs) adds `FerracottaEditorPlugin` after the runtime. It creates its own camera, lighting, stage, input systems and icon UI for one primary window. Use it in a dedicated editing app or scene. A game that only displays authored skins needs the runtime alone.

To save through your own UI, clone `StudioFormBank`, call `store_current(&component.blueprint)` with the active `StudioCreatureRoot` and then `pack_for_save()` on that clone. Serialize as JSON or use `editor::encode_card`. `open_blueprint` handles JSON, PNG and trusted model files. Converting models or exporting native Blender files launches a local Blender process. Run that work outside the frame loop.

### Customize the studio

With the `editor` feature, insert `StudioTheme` and `StudioIcons` before or after adding the editor plugin. Changes take effect at runtime. Defaults use a smoked brick wall, copper edges and Kilnivore pictograms. The neutral preset uses a plain background and unbranded icons. Customize either independently.

```rust
# #[cfg(feature = "editor")]
fn customize(app: &mut bevy::prelude::App, hand: bevy::prelude::Handle<bevy::prelude::Image>) -> Result<(), String> {
    use bevy_ferracotta::{IconSet, StudioIcons, StudioTheme};
    let theme = StudioTheme {
        accent: [98, 222, 187],
        active: [17, 94, 84],
        trim: [71, 204, 178],
        ..StudioTheme::neutral()
    };
    let mut icons = StudioIcons::new(IconSet::Kilnivore);
    icons.set("hand", hand, false)?;
    app.insert_resource(theme).insert_resource(icons);
    Ok(())
}
```

Use `StudioIcons::default()` to follow the theme's icon set. Pass `true` to tint white assets with the current foreground. Use `remove("hand")` to restore the fallback. The stable names in `ICON_NAMES` cover menus, life stages, actions, expressions and the import dialog. Host game textures, creature portraits, part previews and paint swatches keep their own colors.

`StudioIcons::from_directory` loads a sparse directory of PNG replacements using the same names as the CLI. `StudioIcons::png` returns a built-in mask as PNG bytes. For a portable theme, serialize `StudioTheme` as JSON. Colors are 8-bit sRGB triples. The `glow` and `brickwork` fields range from 0 to 255. Theme changes leave existing creature documents and gameplay state alone. Use `editor::encode_card_with_theme` or `editor::view_sheet_with_theme` to give CPU previews the same palette.

### Review meshes from a host

```rust
# #[cfg(feature = "editor")]
fn review(
    review: &mut bevy_ferracotta::ImportReview,
    triangles: bevy_ferracotta::ferracotta_core::SourceMesh,
) -> Result<(), String> {
    use bevy_ferracotta::{ferracotta_core::ImportMode, ImportDraft};
    let draft = ImportDraft::from_mesh("Visitor", triangles, ImportMode::Creature)?;
    review.open(draft, None)
}
```

Pass indexed triangles in model space with +Y up and −Z forward. Empty color arrays are accepted. Use `ImportMode::Part` for a single accessory. This path runs without Blender. For trusted model files, use `ImportDraft::read` on a worker. The editor writes approved pieces to the library beside its configured save path. Cancelling review keeps the original subject.

For unattended processing, clone `draft.plan()`, adjust the groups and triangle assignments, then call `draft.resolve(&plan)` for an in-memory result. `PartLibrary::new(root).commit_import(&draft, &plan)` resolves the same plan, saves reusable pieces and archives whole creatures in Sculptiary. Use `with_theme` to select a background for new cards. Disk operations belong off the render thread.

Licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
