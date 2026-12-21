# bevy_ferracotta

Drop Spore-style 3D creatures — and optionally a full in-game character creator — into an existing **Bevy 0.20.1** game. The default runtime plugin bakes smooth-min SDF bodies, renders PBR coats and multi-layer volumetric fur shells, and drives GPU-skinned procedural IK animation. Your game keeps ownership of movement, collisions, saves, and input.

Add the runtime to your Bevy 0.20.1 project. Include `--features editor` for the in-game creator.
See the [migration guide](https://github.com/BobertNeek/Ferracotta/blob/main/docs/migrating-to-0.2.md)
before updating an existing host.

```sh
cargo add bevy_ferracotta@0.2.0
```

Add the plugin after `DefaultPlugins`. Drop it into any scene with a 3D camera and light and **Kilnivore** walks right in:

```rust
use bevy::prelude::*;
use bevy_ferracotta::prelude::*;

fn install(app: &mut App) {
    app.add_plugins(FerracottaRuntimePlugin::default())
        .add_systems(Startup, |mut commands: Commands| {
            commands.spawn(CreatureBlueprintComponent::default());
        });
}
```

## Use your own creature

Save an editable PNG with Ctrl + Shift + S in [Studio](https://github.com/BobertNeek/Ferracotta/releases/latest). Put it in your game's `assets` directory. To attach it to an existing actor at startup, insert the component on that entity.

```rust
use bevy::prelude::*;
use bevy_ferracotta::prelude::*;

fn dress_player(commands: &mut Commands, player: Entity) -> Result<(), String> {
    let creature = CreatureBlueprintComponent::from_file("assets/player.png")?;
    commands.entity(player).insert(creature);
    Ok(())
}
```

`from_file` reads a filesystem path synchronously. Use it at startup or in a worker task. With bundled assets, pass the bytes to `CreatureBlueprintComponent::from_bytes`. Both functions accept editable cards and JSON blueprints. They never invoke Blender. A screenshot or a re-encoded PNG has no editable data.

Try the [host example](https://github.com/BobertNeek/Ferracotta/blob/main/crates/bevy_ferracotta/examples/host.rs) from the repository root.

```sh
cargo run --locked --release -p bevy_ferracotta --features window --example host -- kilnivore.png
```

To build a creature in code, use `CreatureBlueprintComponent::new(CreatureBlueprint::preset_quadruped())`. Bevy detects edits to the component. Call `mark_dirty()` if you bypass change detection. When validation fails, query `CreatureBuildError` on the entity. Its previous pose remains visible until you supply a valid blueprint.

### Host controls

Set `CreatureAnimationDriver` on the same entity for activity, speed, gaze, grip, expression and scale. Schedule host writes before `FerracottaPresentation` in `PostUpdate`. For a host-owned clock, set `paused = true` and supply `time_sec`. Movement belongs to the host. Removing the blueprint removes Ferracotta's generated child while preserving the host and unrelated children.

Add `CreatureGround::new` with a thread-safe sampler accepting a world-space point and returning `Option<GroundHit>`. Each hit contains world height and normal. `CreatureGround::triangles` is a linear search for small test surfaces. A miss preserves the authored trajectory. Replace the component to refresh a paused creature after terrain changes.

The default `RenderTier::Auto` chooses distance from the nearest 3D camera. Use Near, Mid or Far to override. The torso uses 8, 4 or 0 fur layers respectively. Studio uses 20. A direct-drawing camera (`bevy::render::view::NoIndirectDrawing`) lets Ferracotta draw the layers as instances when all active 3D cameras opt in. Otherwise Ferracotta uses ordinary Bevy mesh entities. Choose after profiling your scene. The editor uses the 32³ interactive mesh while reshaping and a 48³ settled mesh. These edits run on the compute pool. Initial creation and ordinary runtime cache misses may bake synchronously.

Extend `CreaturePartRegistry.catalog` with a `PartDescriptor`. Use a stable unique ID, `external_asset: Some("parts/crest.glb".into())` for a rigid scene, and no limb chain. Place scene 0 in your game's assets with the origin at the socket, +Z pointing out. The path is supplied by the host registry. Missing registry entries can only use a fallback procedural shape. External scenes retain their own materials and are not embedded in exported blueprints, cards or GLBs.

### Feature choices

| Feature | What it supplies |
| --- | --- |
| Default | Runtime, PBR materials, skinning, terrain probes and the visual catalog, including PNG and JSON loading. The host owns platform setup. |
| `window` | Native desktop window and application features for the host and herd examples. |
| `editor` | Window features, the Studio interface, file dialogs, card I/O, thumbnails, and optional Blender conversion. |

### Put character creation in your game

Enable the `editor` feature, install a `StudioTemplate` after `DefaultPlugins`, and open a session whenever the player enters character creation. Keep the default kiln aesthetic, flip to unbranded neutral, or lock down parts, icons, and paint swatches to match your game:

```rust
# #[cfg(feature = "editor")]
fn add_creator(app: &mut bevy::prelude::App) -> Result<(), String> {
    use bevy_ferracotta::prelude::*;
    let mut menu = StudioTemplate::unbranded();
    menu.rules.forms = false;
    menu.rules.lighting = false;
    menu.rules.part_ids = Some(vec!["eye-round".into(), "horn-curved".into()]);
    menu.install(app)?;
    app.world_mut().resource_mut::<StudioSession>().open()
}
```

Use `StudioTemplate::default()` for the kiln theme. `StudioTemplate::from_directory(path)?` loads a game-owned starter, icon pack, colors, allowed tools and part recipes. While the editor is open, pause your gameplay input. Read `session.take_result()` to apply the accepted appearance or handle a cancellation. An embedded session has no desktop library or file dialogs.

[Integration guide](https://github.com/BobertNeek/Ferracotta/blob/main/docs/embedding.md) · [Playable example](https://github.com/BobertNeek/Ferracotta/blob/main/crates/bevy_ferracotta/examples/game.rs) · [Sample template](https://github.com/BobertNeek/Ferracotta/tree/main/templates/tidepool)

### Run a standalone authoring tool

Enable `editor` on the dependency and add `FerracottaEditorPlugin` in a dedicated app or editing scene. It sets up the runtime if needed, plus its own camera, lights, stage and controls. For custom mesh settings, add your configured runtime plugin first.

```rust
# #[cfg(feature = "editor")]
fn studio() {
    use bevy::prelude::*;
    use bevy_ferracotta::prelude::*;

    App::new()
        .add_plugins(DefaultPlugins)
        .add_plugins(FerracottaEditorPlugin::default())
        .run();
}
```

To save through your own UI, clone `StudioFormBank`, call `store_current(&component.blueprint)` with the active `StudioCreatureRoot` and then `pack_for_save()` on that clone. Serialize as JSON or use `editor::encode_card`. `open_blueprint` handles JSON, PNG and trusted model files. Converting models or exporting native Blender files launches a local Blender process. Run that work outside the frame loop.

### Customize the studio

With the `editor` feature, insert `StudioTheme` and `StudioIcons` before or after adding the editor plugin—changes apply live at runtime. Out of the box you get the smoked brick wall, copper trim, and Kilnivore pictograms, or flip to `StudioTheme::neutral()` for a clean graphite backdrop and generic icons (theme and icon pack can be customized independently):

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
