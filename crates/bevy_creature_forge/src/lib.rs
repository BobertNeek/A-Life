//! Procedural, editable creatures and a runtime plugin for Bevy.
//!
//! - `CreatureForgeRuntimePlugin`: minimal runtime to bake, cache, spawn, and procedurally
//!   animate `creature_forge_core::CreatureBlueprint` entities with triplanar PBR surface
//!   textures and multi-layer volumetric fur shells.
//! - `CreatureForgeEditorPlugin` (enabled by the `editor` feature): interactive 3D
//!   creature studio with spine sculpting, surface-snapping bilateral parts,
//!   color & texture paint palettes, live IK test-drive, and genetic breed preview.
#![doc = include_str!("../README.md")]

pub mod mesh_convert;
pub mod runtime;
pub mod textures;

#[cfg(feature = "editor")]
pub mod editor;

pub use creature_forge_core;
pub use mesh_convert::{baked_mesh_to_bevy_mesh, CreatureMeshCache};
pub use runtime::{
    CreatureAnimationDriver, CreatureAttachmentMesh, CreatureBlueprintComponent, CreatureBodyMesh, CreatureBuildError,
    CreatureExpression, CreatureForgeRuntimePlugin, CreatureGround, CreaturePartRegistry, CreatureRuntimeConfig,
    CreatureVisualRig, ForgePresentation, GroundHit, RenderTier,
};
pub use textures::{
    CreatureFurShellExtension, CreatureFurShellMaterial, CreatureSurfaceExtension, CreatureSurfaceMaterial,
    CreatureTextureLibrary, FUR_SHELL_LAYERS,
};

#[cfg(feature = "editor")]
pub use editor::{
    open_blueprint, save_blueprint, CoatTheme, CreatureForgeEditorPlugin, PaintChannel, StudioCreatureRoot,
    StudioFormBank, StudioOrbitCamera, StudioState, StudioTab, StudioTool, COAT_THEMES,
};
