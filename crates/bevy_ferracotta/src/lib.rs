#![doc = include_str!("../README.md")]

mod document;
pub use document::decode_card;
pub mod mesh_convert;
pub mod runtime;
pub mod textures;

#[cfg(feature = "editor")]
pub mod editor;

pub use ferracotta_core;
pub use mesh_convert::{baked_mesh_to_bevy_mesh, CreatureMeshCache, PrewarmStatus};
pub use runtime::{
    CreatureAnimationDriver, CreatureAttachmentMesh, CreatureBlueprintComponent, CreatureBodyMesh, CreatureBuildError,
    CreatureExpression, CreatureGround, CreaturePartRegistry, CreatureRuntimeConfig, CreatureVisualRig,
    FerracottaPresentation, FerracottaRuntimePlugin, GroundHit, RenderTier,
};
pub use textures::{
    CreatureFurShellExtension, CreatureFurShellMaterial, CreatureSurfaceExtension, CreatureSurfaceMaterial,
    CreatureTextureLibrary, FUR_SHELL_LAYERS,
};

#[cfg(feature = "standalone")]
pub use editor::blender::{ImportDraft, Imported};
#[cfg(feature = "editor")]
pub use editor::{
    open_blueprint, open_part, save_blueprint, save_part, view_sheet, CoatTheme, FerracottaEditorPlugin, IconSet,
    ImportReview, PaintChannel, PartLibrary, StudioCreatureRoot, StudioFormBank, StudioIcons, StudioOrbitCamera,
    StudioOutcome, StudioRules, StudioSession, StudioState, StudioTab, StudioTemplate, StudioTheme, StudioTool,
    COAT_THEMES, ICON_NAMES,
};

/// The components and plugins needed to put a creature in a Bevy scene.
pub mod prelude {
    pub use crate::{
        ferracotta_core::{AnimationActivity, CreatureBlueprint},
        CreatureAnimationDriver, CreatureBlueprintComponent, CreatureBuildError, CreatureExpression, CreatureGround,
        FerracottaPresentation, FerracottaRuntimePlugin, RenderTier,
    };
    #[cfg(feature = "editor")]
    pub use crate::{
        FerracottaEditorPlugin, IconSet, StudioIcons, StudioOutcome, StudioRules, StudioSession, StudioTemplate,
        StudioTheme,
    };
}
