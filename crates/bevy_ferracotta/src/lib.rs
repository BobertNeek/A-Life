//! Procedural, editable creatures and a runtime plugin for Bevy.
//!
//! - `FerracottaRuntimePlugin`: minimal runtime to bake, cache, spawn, and procedurally
//!   animate `ferracotta_core::CreatureBlueprint` entities with triplanar PBR surface
//!   textures and multi-layer volumetric fur shells.
//! - `FerracottaEditorPlugin` (enabled by the `editor` feature): interactive 3D
//!   creature studio with spine sculpting, surface-snapping bilateral parts,
//!   color & texture paint palettes, live IK test-drive, and genetic breed preview.
#![doc = include_str!("../README.md")]

pub mod mesh_convert;
pub mod runtime;
pub mod textures;

#[cfg(feature = "editor")]
pub mod editor;

pub use ferracotta_core;
pub use mesh_convert::{baked_mesh_to_bevy_mesh, CreatureMeshCache};
pub use runtime::{
    CreatureAnimationDriver, CreatureAttachmentMesh, CreatureBlueprintComponent, CreatureBodyMesh, CreatureBuildError,
    CreatureExpression, CreatureGround, CreaturePartRegistry, CreatureRuntimeConfig, CreatureVisualRig,
    FerracottaPresentation, FerracottaRuntimePlugin, GroundHit, RenderTier,
};
pub use textures::{
    CreatureFurShellExtension, CreatureFurShellMaterial, CreatureSurfaceExtension, CreatureSurfaceMaterial,
    CreatureTextureLibrary, FUR_SHELL_LAYERS,
};

#[cfg(feature = "editor")]
pub use editor::blender::{ImportDraft, Imported};
#[cfg(feature = "editor")]
pub use editor::{
    open_blueprint, open_part, save_blueprint, save_part, view_sheet, CoatTheme, FerracottaEditorPlugin, IconSet,
    ImportReview, PaintChannel, PartLibrary, StudioCreatureRoot, StudioFormBank, StudioIcons, StudioOrbitCamera,
    StudioState, StudioTab, StudioTheme, StudioTool, COAT_THEMES, ICON_NAMES,
};
