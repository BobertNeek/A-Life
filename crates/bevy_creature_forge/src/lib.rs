//! Drop-in Spore-style creature creator & runtime plugin for Bevy.
//!
//! - `CreatureForgeRuntimePlugin`: minimal runtime to bake, cache, spawn, and procedurally
//!   animate `creature_forge_core::CreatureBlueprint` entities with triplanar PBR surface
//!   textures and multi-layer volumetric fur shells.
//! - `CreatureForgeEditorPlugin` (enabled by the `editor` feature): complete interactive 3D
//!   creature studio with spine sculpting, surface-snapping bilateral parts, Spore-style
//!   color & texture paint palettes, live IK test-drive, and genetic breed preview.

pub mod mesh_convert;
pub mod runtime;
pub mod textures;

#[cfg(feature = "editor")]
pub mod editor;

pub use creature_forge_core;
pub use mesh_convert::{baked_mesh_to_bevy_mesh, CreatureMeshCache};
pub use runtime::{
    CreatureAnimationDriver, CreatureAttachmentMesh, CreatureBlueprintComponent, CreatureBodyMesh, CreatureExpression,
    CreatureForgeRuntimePlugin, CreatureGround, CreaturePartRegistry, CreatureRuntimeConfig, CreatureStatsFormatter,
    CreatureVisualRig, GroundHit, RenderTier,
};
pub use textures::{
    CreatureFurShellExtension, CreatureFurShellMaterial, CreatureSurfaceExtension, CreatureSurfaceMaterial,
    CreatureTextureLibrary, FUR_SHELL_LAYERS,
};

#[cfg(feature = "editor")]
pub use editor::{
    CoatTheme, CreatureForgeEditorPlugin, PaintChannel, StudioCreatureRoot, StudioFormBank, StudioOrbitCamera,
    StudioState, StudioTab, COAT_THEMES,
};
