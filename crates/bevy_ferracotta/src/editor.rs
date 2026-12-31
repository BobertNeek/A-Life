//! Visual creature editor. The only on-canvas text is contextual help.
//! All editing commands operate on the portable appearance document.

use std::{path::PathBuf, sync::Arc};

#[cfg(feature = "standalone")]
pub mod blender;
mod files;
mod game;
pub use game::{StudioOutcome, StudioRules, StudioSession, StudioTemplate};
mod framing;
mod icons;
mod theme;
pub use icons::{Pen as StudioIconPen, StudioIcons, ICON_NAMES};
pub use theme::{IconSet, StudioTheme};
pub use ui::{install_fonts, StudioFonts};
mod library;
mod samples;
pub use library::{read as open_part, save_part, PartLibrary};
pub use samples::{creature_parts, StudioSamples};
mod entry;
mod paint;
mod palette;
mod placement;
mod pointer;
mod randomize;
#[cfg(feature = "standalone")]
mod review;
#[cfg(not(feature = "standalone"))]
mod review {
    use bevy::prelude::*;
    #[derive(Resource, Default)]
    pub struct ImportReview;
    impl ImportReview {
        pub fn active(&self) -> bool {
            false
        }
    }
    pub(super) fn closed() -> bool {
        true
    }
    pub(super) fn update() {}
}
mod rigging;
pub use review::ImportReview;
pub use rigging::Mode as RigView;
mod joints;
mod scaling;
pub use joints::DraggingLimbJoint;
mod thumbnail;
pub use files::{decode_card, encode_card, encode_card_with_theme, write_with_theme as save_blueprint_with_theme};
pub use thumbnail::{view_sheet, view_sheet_with_theme};
mod drive;
mod gizmo;
mod stage;
#[cfg(test)]
mod tests;
mod tools;
mod topology;
mod ui;
use crate::runtime::{CreatureAttachmentMesh, CreatureBodyMesh, StudioCamera};
use ferracotta_core::BrushKind;
pub use files::{read as open_blueprint, write as save_blueprint, StudioCloseGuard};
use scaling::ScaleDrag;
pub use tools::Tool as StudioTool;
use tools::{Command as ToolCommand, Tool, Tools};

use bevy::{
    ecs::system::SystemParam,
    input::mouse::{MouseMotion, MouseWheel},
    prelude::*,
};
use ferracotta_core::{
    math, resolve_attachment_points, solve_creature_pose, AnimationActivity, AttachmentAnchor, BodyCore,
    BreedingConfig, CoatAppearance, CoatPattern, CreatureBlueprint, CreatureFormId, CreatureVariantSet,
    EndEffectorKind, ModularAttachment, PartCategory, SpineNode, SpineSdf, SurfaceTexture, SymmetryMode,
    STARTER_PART_CATEGORIES,
};

use crate::runtime::{CreatureAnimationDriver, CreatureBlueprintComponent, CreaturePartRegistry};

/// Standalone Studio with icon tools and viewport editing.
#[derive(Debug, Clone)]
pub struct FerracottaEditorPlugin {
    pub initial_blueprint: CreatureBlueprint,
    pub save_path: PathBuf,
}

impl Default for FerracottaEditorPlugin {
    fn default() -> Self {
        Self { initial_blueprint: CreatureBlueprint::default(), save_path: PathBuf::from("creature_blueprint.json") }
    }
}

impl Plugin for FerracottaEditorPlugin {
    fn build(&self, app: &mut App) {
        // A dedicated Studio app needs only this plugin. Preserve any
        // custom runtime the host has already installed.
        if !app.is_plugin_added::<crate::FerracottaRuntimePlugin>() {
            app.add_plugins(crate::FerracottaRuntimePlugin::default());
        }
        app.insert_resource(StudioFormBank::new(self.initial_blueprint.clone()))
            .insert_resource(StudioState::initial(self.save_path.clone()))
            .insert_resource(StudioHistory::default())
            .insert_resource(StudioOrbitCamera::default())
            .add_message::<bevy::window::WindowEvent>()
            .add_message::<bevy::input::keyboard::KeyboardInput>()
            .init_resource::<files::Io>()
            .init_resource::<ImportReview>()
            .init_resource::<StudioTheme>()
            .init_resource::<StudioIcons>()
            .init_resource::<icons::Cache>()
            .init_resource::<ui::Hud>()
            .init_resource::<ui::StudioFonts>()
            .init_resource::<ui::Artwork>()
            .init_resource::<drive::Drive>()
            .add_systems(Startup, ui::install_fonts)
            .add_systems(PreUpdate, stage::apply.run_if(game::active))
            .add_systems(PostUpdate, placement::present.before(crate::FerracottaPresentation).run_if(game::active))
            .add_systems(
                PostUpdate,
                stage::floor::sync_spine_lift.before(crate::FerracottaPresentation).run_if(game::active),
            )
            .add_systems(
                PostUpdate,
                (joints::hold_height, stage::floor::seat, stage::contact::update)
                    .chain()
                    .after(crate::FerracottaPresentation)
                    .before(bevy::transform::TransformSystems::Propagate)
                    .run_if(game::active),
            )
            .add_systems(
                PostUpdate,
                stage::firelight.run_if(game::active).before(bevy::transform::TransformSystems::Propagate),
            )
            .add_systems(
                PostUpdate,
                framing::frame_subject.run_if(game::active).after(bevy::transform::TransformSystems::Propagate),
            )
            .add_systems(
                Update,
                (
                    pointer::capture,
                    (ui::input, ui::scroll).chain().run_if(review::closed),
                    samples::prepare.run_if(game::standalone),
                    library::browse.run_if(game::standalone),
                    files::update.run_if(game::file_access),
                    (
                        handle_keyboard_shortcuts,
                        tools::advance,
                        drive::update,
                        paint::paint,
                        placement::adjust,
                        handle_viewport_sculpt_and_snap,
                        update_orbit_camera_and_wheel_sculpt,
                        rigging::update,
                        joints::hold_pose,
                        draw_studio_gizmos,
                        ui::render,
                    )
                        .chain()
                        .run_if(review::closed),
                    review::update.run_if(game::standalone),
                )
                    .chain()
                    .run_if(game::active),
            );
        game::install(app);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudioTab {
    Sculpt,
    Paint,
    TestDrive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaintChannel {
    Primary,
    Secondary,
    Accent,
    Iris,
}

impl PaintChannel {
    const fn label(self) -> &'static str {
        match self {
            Self::Primary => "Base",
            Self::Secondary => "Markings",
            Self::Accent => "Belly",
            Self::Iris => "Eye Iris",
        }
    }
}

/// Holds all 5 editable biological variants (`Baby`, `Female`, `Male`, `Pregnant`, `Elder`)
/// while the studio edits whichever form is currently active.
#[derive(Resource, Debug, Clone, PartialEq)]
pub struct StudioFormBank {
    pub active_form: CreatureFormId,
    pub baby: CreatureBlueprint,
    pub female: CreatureBlueprint,
    pub male: CreatureBlueprint,
    pub pregnant: CreatureBlueprint,
    pub elder: CreatureBlueprint,
}

impl StudioFormBank {
    fn new(mut initial: CreatureBlueprint) -> Self {
        if initial.variants.is_none() {
            initial.auto_generate_variants();
        }
        let variants = initial.variants.take().expect("auto_generate_variants populates all forms");

        Self {
            active_form: CreatureFormId::AdultFemale,
            female: initial,
            baby: *variants.baby,
            male: *variants.male,
            pregnant: *variants.pregnant,
            elder: *variants.elder,
        }
    }

    pub fn store_current(&mut self, current: &CreatureBlueprint) {
        let mut clean = current.clone();
        clean.variants = None;
        match self.active_form {
            CreatureFormId::Baby => self.baby = clean,
            CreatureFormId::AdultFemale => self.female = clean,
            CreatureFormId::AdultMale => self.male = clean,
            CreatureFormId::Pregnant => self.pregnant = clean,
            CreatureFormId::Elder => self.elder = clean,
        }
    }

    pub fn get_form(&self, form: CreatureFormId) -> CreatureBlueprint {
        match form {
            CreatureFormId::Baby => self.baby.clone(),
            CreatureFormId::AdultFemale => self.female.clone(),
            CreatureFormId::AdultMale => self.male.clone(),
            CreatureFormId::Pregnant => self.pregnant.clone(),
            CreatureFormId::Elder => self.elder.clone(),
        }
    }

    pub fn set_form(&mut self, form: CreatureFormId, mut bp: CreatureBlueprint) {
        bp.variants = None;
        match form {
            CreatureFormId::Baby => self.baby = bp,
            CreatureFormId::AdultFemale => self.female = bp,
            CreatureFormId::AdultMale => self.male = bp,
            CreatureFormId::Pregnant => self.pregnant = bp,
            CreatureFormId::Elder => self.elder = bp,
        }
    }

    /// Re-synthesize Baby, Male, Pregnant, and Elder from the current base Female adult.
    pub fn regenerate_all_from_female(&mut self) {
        let mut base = self.female.clone();
        base.variants = None;
        self.baby = base.generate_form(CreatureFormId::Baby);
        self.male = base.generate_form(CreatureFormId::AdultMale);
        self.pregnant = base.generate_form(CreatureFormId::Pregnant);
        self.elder = base.generate_form(CreatureFormId::Elder);
    }

    /// Re-synthesize the other four forms from whichever form is currently open.
    pub fn regenerate_all_from_active(&mut self) {
        let source = self.active_form;
        let current = self.get_form(source);
        let base_female = current.base_adult_from_form(source);
        for form in CreatureFormId::ALL {
            let next = if form == source {
                current.clone()
            } else if form == CreatureFormId::AdultFemale {
                base_female.clone()
            } else {
                base_female.generate_form(form)
            };
            self.set_form(form, next);
        }
    }

    /// Pack all 5 forms into a single savable `CreatureBlueprint` with `variants: Some(...)`.
    pub fn pack_for_save(&self) -> CreatureBlueprint {
        let mut packed = self.female.clone();
        packed.variants = Some(CreatureVariantSet {
            baby: Box::new(self.baby.clone()),
            male: Box::new(self.male.clone()),
            pregnant: Box::new(self.pregnant.clone()),
            elder: Box::new(self.elder.clone()),
        });
        packed
    }

    /// Unpack a loaded blueprint (auto-generating variants if the file had none).
    pub fn load_from_blueprint(&mut self, bp: CreatureBlueprint) {
        *self = Self::new(bp);
    }
}

#[derive(Debug, Clone)]
pub enum HoverSnapTarget {
    Torso(ferracotta_core::SdfHit),
    Converted(ferracotta_core::SdfHit),
    Limb {
        parent_attachment_id: u32,
        segment_index: u8,
        t: f32,
        position: [f32; 3],
        normal: [f32; 3],
        parent_mirrored: bool,
    },
    Part {
        parent_attachment_id: u32,
        parent_mirrored: bool,
        local_offset: [f32; 3],
        local_normal: [f32; 3],
        position: [f32; 3],
        normal: [f32; 3],
    },
}

impl HoverSnapTarget {
    fn anchor(self, sdf: &SpineSdf, embed: f32) -> AttachmentAnchor {
        match self {
            HoverSnapTarget::Torso(hit) => sdf.hit_to_surface_anchor(hit, embed),
            HoverSnapTarget::Converted(hit) => {
                sdf.cage_anchor(math::sub(hit.position, math::scale(hit.normal, embed)), hit.normal)
            }
            HoverSnapTarget::Limb { parent_attachment_id, segment_index, t, normal, parent_mirrored, .. } => {
                AttachmentAnchor::LimbJoint {
                    parent_attachment_id,
                    segment_index,
                    t,
                    radial_dir: if parent_mirrored { math::mirror_x(normal) } else { normal },
                    parent_mirrored,
                }
            }
            HoverSnapTarget::Part { parent_attachment_id, parent_mirrored, local_offset, local_normal, .. } => {
                AttachmentAnchor::PartSurface {
                    parent_attachment_id,
                    local_offset,
                    local_normal,
                    embed_depth: embed,
                    parent_mirrored,
                }
            }
        }
    }
}

#[derive(Component)]
pub struct StudioCreatureRoot;

#[derive(Resource)]
pub struct StudioState {
    tools: Tools,
    pointer_edge: Option<pointer::Edge>,
    /// Optional logical window coordinates supplied by a host or an
    /// offscreen capture. This never moves the system pointer.
    pub virtual_pointer: Option<Vec2>,
    pub active_tab: StudioTab,
    pub active_part_category: String,
    pub paint_channel: PaintChannel,
    pub selected_node: Option<usize>,
    pub hovered_node: Option<usize>,
    pub dragging_node: Option<(usize, Vec3, Vec3)>,
    pub selected_attachment: Option<u32>,
    pub hovered_attachment: Option<u32>,
    pub dragging_attachment: Option<u32>,
    pub dragging_limb_joint: Option<DraggingLimbJoint>,
    scale_drag: Option<ScaleDrag>,
    hover_grip: Option<scaling::Grip>,
    hovered_mirrored: bool,
    selected_mirrored: bool,
    pub placing_part_id: Option<String>,
    pub hover_snap: Option<HoverSnapTarget>,
    pub breed_counter: u64,
    pub status_message: String,
    pub save_path: PathBuf,
}

impl StudioState {
    fn initial(save_path: PathBuf) -> Self {
        Self {
            pointer_edge: None,
            virtual_pointer: None,
            active_tab: StudioTab::Sculpt,
            active_part_category: "Ears".into(),
            paint_channel: PaintChannel::Primary,
            tools: Tools { frame: true, ..default() },
            selected_node: None,
            hovered_node: None,
            dragging_node: None,
            selected_attachment: None,
            hovered_attachment: None,
            dragging_attachment: None,
            dragging_limb_joint: None,
            scale_drag: None,
            hover_grip: None,
            hovered_mirrored: false,
            selected_mirrored: false,
            placing_part_id: None,
            hover_snap: None,
            breed_counter: 1,
            status_message: "Drag to move | Mint = size | Red / gold / violet = width / height / depth | A = unpaired"
                .into(),
            save_path,
        }
    }
    /// Request the same import flow as a native file drop. Models offer
    /// a choice between replacing the creature and placing a single part.
    pub fn queue_open(&mut self, path: PathBuf) {
        self.tools.inputs.push_back(path);
    }
    /// Select an interactive sculpting tool from a host integration.
    pub fn select_tool(&mut self, tool: StudioTool) {
        self.cancel_gesture();
        self.active_tab = StudioTab::Sculpt;
        self.placing_part_id = None;
        self.tools.gallery = false;
        self.tools.confirm_autogen = false;
        self.tools.rename = None;
        self.tools.extras = false;
        self.tools.modifier = None;
        self.hovered_attachment = None;
        self.hovered_node = None;
        if matches!(tool, StudioTool::Body | StudioTool::Move) && self.tools.edit != tool {
            self.selected_attachment = None;
            self.selected_node = None;
        }
        self.tools.edit = tool;
    }
    /// Show the Sculptiary, including starter creatures, cards and both parent slots.
    pub fn open_sculptiary(&mut self, open: bool) {
        self.cancel_gesture();
        self.placing_part_id = None;
        self.tools.rename = None;
        self.tools.confirm_autogen = false;
        self.tools.plans = false;
        self.tools.refresh_gallery = open;
        self.tools.gallery = open;
        self.tools.parent = None;
        self.tools.page = 0;
    }
    /// True after the current Sculptiary scan has returned, including when
    /// there are no personal cards. Useful for capturing a settled shelf.
    pub fn sculptiary_ready(&self) -> bool {
        self.tools.gallery && !self.tools.refresh_gallery && !self.tools.loading_gallery
    }
    pub fn test_drive(&mut self, arena: bool, youngster: bool) {
        self.cancel_gesture();
        self.placing_part_id = None;
        self.active_tab = StudioTab::TestDrive;
        self.tools.gallery = false;
        self.tools.confirm_autogen = false;
        self.tools.arena = arena;
        self.tools.companion = youngster;
    }
    pub fn frame_subject(&mut self) {
        self.tools.frame = true;
    }
    /// Pin the contextual controls tooltip, as if the user pressed F1.
    pub fn show_shortcuts(&mut self, visible: bool) {
        self.tools.quick_help = visible;
    }
    pub fn show_controls(&mut self, visible: bool) {
        self.tools.hidden = !visible;
    }
    /// Open the same non-destructive rig workspace as Build → Rig.
    pub fn open_rig(&mut self, mode: RigView) {
        if self.tools.shelf.game.as_ref().is_some_and(|m| !m.rules.build) {
            return;
        }
        self.select_tool(Tool::Move);
        self.tools.rig.open = true;
        self.tools.rig.mode = mode;
        self.tools.frame = true;
    }
    fn browse_parts(&mut self, page: usize) {
        self.tools.parts_page = page;
        self.tools.shelf.tiles.clear();
        self.tools.shelf.refresh = true;
        self.placing_part_id = None;
        self.cancel_gesture();
    }

    fn cancel_gesture(&mut self) {
        self.tools.rig.cancel();
        self.tools.placement = None;
        self.dragging_node = None;
        self.dragging_limb_joint = None;
        self.tools.hover_joint = None;
        self.dragging_attachment = None;
        self.scale_drag = None;
        self.hover_grip = None;
        self.hover_snap = None;
        self.tools.copy_on_move = false;
        self.tools.trash = false;
        self.tools.palette_start = None;
        self.tools.section = None;
        self.tools.drag = None;
    }
}

#[derive(Resource, Clone, Copy)]
pub struct StudioOrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
}

impl Default for StudioOrbitCamera {
    fn default() -> Self {
        // Creatures face -Z in canonical space, so yaw ~ PI - 0.55 gives a front-3/4 portrait view.
        Self { yaw: std::f32::consts::PI - 0.448, pitch: 0.078, distance: 2.95, target: Vec3::new(0.0, 0.652, 0.042) }
    }
}

/// Bounded Undo/Redo snapshot stack for fearless creature sculpting & painting.
#[derive(Resource, Default)]
pub struct StudioHistory {
    context: Option<Arc<StudioFormBank>>,
    undo_stack: Vec<Edit>,
    redo_stack: Vec<Edit>,
    wheel: Option<scaling::WheelStroke>,
    variation: Option<randomize::Variation>,
}
struct Edit {
    variation: Option<randomize::Variation>,
    forms: Option<Arc<StudioFormBank>>,
    current: CreatureBlueprint,
}
impl StudioHistory {
    fn sync(&mut self, bank: &StudioFormBank) {
        if self.context.as_deref() != Some(bank) {
            self.wheel = None;
            self.variation = None;
            self.context = Some(Arc::new(bank.clone()));
        }
    }
    pub fn push(&mut self, snapshot: CreatureBlueprint) {
        self.wheel = None;
        if self.undo_stack.last().is_some_and(|last| last.forms == self.context && last.current == snapshot) {
            return;
        }
        if self.undo_stack.len() >= 64 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(Edit { forms: self.context.clone(), current: snapshot, variation: self.variation.take() });
        self.redo_stack.clear();
    }
    pub fn undo(&mut self, current: CreatureBlueprint) -> Option<CreatureBlueprint> {
        self.wheel = None;
        let prev = self.undo_stack.pop()?;
        self.redo_stack.push(Edit { forms: self.context.take(), current, variation: self.variation.take() });
        self.context = prev.forms;
        self.variation = prev.variation;
        Some(prev.current)
    }
    pub fn redo(&mut self, current: CreatureBlueprint) -> Option<CreatureBlueprint> {
        self.wheel = None;
        let next = self.redo_stack.pop()?;
        self.undo_stack.push(Edit { forms: self.context.take(), current, variation: self.variation.take() });
        self.context = next.forms;
        self.variation = next.variation;
        Some(next.current)
    }
}

#[derive(Clone, Debug, PartialEq)]
enum StudioAction {
    Tool(ToolCommand),
    SwitchTab(StudioTab),
    SelectPartCategory(String),
    SwitchForm(CreatureFormId),
    AutoGenAllForms,
    UndoEdit,
    RedoEdit,
    MutateSlight,
    SculptMode,
    SelectPart(String),
    InflateNode(f32),
    AddSpineNode,
    RemoveSpineNode,
    ScaleSelectedPart(f32),
    RotateSelectedPart([f32; 3]),
    CycleSelectedSymmetry,
    DuplicateSelectedPart,
    DeleteSelectedPart,
    AdjustLimbLength(f32),
    AdjustLimbThickness(f32),
    FlipLimbKnee,
    CycleEndEffector,
    ApplyTheme(usize),
    SetSurface(SurfaceTexture),
    SetPattern(CoatPattern),
    SelectPaintChannel(PaintChannel),
    PickSwatch([u8; 3]),
    AdjustFluff(f32),
    AdjustDensity(f32),
    ToggleWhiteBelly,
    AdjustBellyPatch(f32),
    SetActivity(AnimationActivity, f32),
    ToggleTurntableSpin,
    TogglePause,
}

pub struct CoatTheme {
    pub label: &'static str,
    pub coat: CoatAppearance,
}

pub const COAT_THEMES: [CoatTheme; 10] = [
    CoatTheme {
        label: "Amber Fox",
        coat: CoatAppearance {
            primary_rgb: [212, 118, 48],
            secondary_rgb: [64, 34, 24],
            accent_rgb: [250, 246, 238],
            iris_rgb: [44, 194, 196],
            surface: SurfaceTexture::Fur,
            pattern: CoatPattern::BellyFade,
            marking_density: 0.48,
            fur_fluff: 0.76,
            belly_patch: 0.88,
        },
    },
    CoatTheme {
        label: "Panda Kin",
        coat: CoatAppearance {
            primary_rgb: [240, 236, 228],
            secondary_rgb: [34, 32, 38],
            accent_rgb: [252, 250, 246],
            iris_rgb: [228, 168, 42],
            surface: SurfaceTexture::Fur,
            pattern: CoatPattern::Mask,
            marking_density: 0.78,
            fur_fluff: 0.86,
            belly_patch: 0.90,
        },
    },
    CoatTheme {
        label: "Woolly Cloud",
        coat: CoatAppearance {
            primary_rgb: [232, 236, 242],
            secondary_rgb: [96, 112, 138],
            accent_rgb: [252, 252, 255],
            iris_rgb: [64, 196, 248],
            surface: SurfaceTexture::Woolly,
            pattern: CoatPattern::Saddle,
            marking_density: 0.45,
            fur_fluff: 0.92,
            belly_patch: 0.85,
        },
    },
    CoatTheme {
        label: "Jungle Viper",
        coat: CoatAppearance {
            primary_rgb: [52, 164, 96],
            secondary_rgb: [20, 56, 46],
            accent_rgb: [244, 242, 214],
            iris_rgb: [244, 152, 32],
            surface: SurfaceTexture::Scales,
            pattern: CoatPattern::Spotted,
            marking_density: 0.65,
            fur_fluff: 0.0,
            belly_patch: 0.78,
        },
    },
    CoatTheme {
        label: "Slime Ooze",
        coat: CoatAppearance {
            primary_rgb: [64, 214, 168],
            secondary_rgb: [26, 112, 128],
            accent_rgb: [228, 252, 238],
            iris_rgb: [252, 216, 62],
            surface: SurfaceTexture::Slime,
            pattern: CoatPattern::Dappled,
            marking_density: 0.55,
            fur_fluff: 0.0,
            belly_patch: 0.55,
        },
    },
    CoatTheme {
        label: "Ember Beetle",
        coat: CoatAppearance {
            primary_rgb: [192, 48, 44],
            secondary_rgb: [34, 22, 48],
            accent_rgb: [248, 226, 182],
            iris_rgb: [74, 232, 196],
            surface: SurfaceTexture::Chitin,
            pattern: CoatPattern::Banded,
            marking_density: 0.58,
            fur_fluff: 0.0,
            belly_patch: 0.45,
        },
    },
    CoatTheme {
        label: "Reef Frog",
        coat: CoatAppearance {
            primary_rgb: [46, 148, 216],
            secondary_rgb: [22, 42, 92],
            accent_rgb: [248, 244, 228],
            iris_rgb: [244, 92, 68],
            surface: SurfaceTexture::SmoothSkin,
            pattern: CoatPattern::Dappled,
            marking_density: 0.66,
            fur_fluff: 0.0,
            belly_patch: 0.82,
        },
    },
    CoatTheme {
        label: "Orchid Owl",
        coat: CoatAppearance {
            primary_rgb: [152, 94, 188],
            secondary_rgb: [46, 28, 72],
            accent_rgb: [248, 242, 250],
            iris_rgb: [246, 206, 56],
            surface: SurfaceTexture::Feathery,
            pattern: CoatPattern::Striped,
            marking_density: 0.56,
            fur_fluff: 0.72,
            belly_patch: 0.86,
        },
    },
    CoatTheme {
        label: "Forest Bark",
        coat: CoatAppearance {
            primary_rgb: [118, 92, 64],
            secondary_rgb: [56, 78, 44],
            accent_rgb: [218, 226, 178],
            iris_rgb: [238, 186, 48],
            surface: SurfaceTexture::Bark,
            pattern: CoatPattern::Striped,
            marking_density: 0.62,
            fur_fluff: 0.0,
            belly_patch: 0.40,
        },
    },
    CoatTheme {
        label: "Crystal Golem",
        coat: CoatAppearance {
            primary_rgb: [104, 176, 238],
            secondary_rgb: [68, 54, 152],
            accent_rgb: [238, 248, 255],
            iris_rgb: [248, 114, 186],
            surface: SurfaceTexture::Crystal,
            pattern: CoatPattern::Saddle,
            marking_density: 0.55,
            fur_fluff: 0.0,
            belly_patch: 0.50,
        },
    },
];

const COLOR_SWATCHES: [[u8; 3]; 18] = [
    [244, 240, 232],
    [206, 192, 170],
    [122, 94, 72],
    [54, 42, 38],
    [28, 30, 38],
    [136, 152, 174],
    [224, 72, 54],
    [232, 132, 52],
    [240, 196, 62],
    [164, 204, 68],
    [52, 168, 102],
    [36, 176, 176],
    [56, 132, 224],
    [76, 78, 186],
    [152, 78, 202],
    [214, 74, 146],
    [242, 176, 156],
    [194, 232, 244],
];

fn paint_target(state: &StudioState, bp: &CreatureBlueprint) -> Option<[u8; 3]> {
    if state.tools.part_paint {
        return bp
            .attachments
            .iter()
            .find(|a| Some(a.id) == state.selected_attachment)
            .map(|a| a.design.pigment.unwrap_or(bp.coat.primary_rgb));
    }
    if state.tools.brush.is_some() {
        return Some(state.tools.paint);
    }
    Some(match state.paint_channel {
        PaintChannel::Primary => bp.coat.primary_rgb,
        PaintChannel::Secondary => bp.coat.secondary_rgb,
        PaintChannel::Accent => bp.coat.accent_rgb,
        PaintChannel::Iris => bp.coat.iris_rgb,
    })
}

/// Swatches, sampling and the color picker all address the same destination.
/// Only the press starts an undo entry. The rest of a slider drag updates it.
fn paint_color(
    state: &mut StudioState,
    bp: &mut CreatureBlueprintComponent,
    history: &mut StudioHistory,
    rgb: [u8; 3],
    first: bool,
) {
    state.tools.dropper = false;
    if paint_target(state, &bp.blueprint).is_none() {
        state.tools.notice = Some("Click a part on the creature first".into());
        return;
    }
    if first {
        state.tools.kit.remember(rgb);
    }
    state.tools.paint = rgb;
    if state.tools.brush.is_some() {
        if !matches!(state.tools.brush, Some(BrushKind::Airbrush(_))) {
            state.tools.brush = Some(BrushKind::Color);
        }
        return;
    }
    if first {
        history.push(bp.blueprint.clone());
    }
    if state.tools.part_paint {
        if let Some(part) = bp.blueprint.attachments.iter_mut().find(|a| Some(a.id) == state.selected_attachment) {
            part.design.pigment = Some(rgb);
        }
    } else {
        match state.paint_channel {
            PaintChannel::Primary => bp.blueprint.coat.primary_rgb = rgb,
            PaintChannel::Secondary => bp.blueprint.coat.secondary_rgb = rgb,
            PaintChannel::Accent => bp.blueprint.coat.accent_rgb = rgb,
            PaintChannel::Iris => bp.blueprint.coat.iris_rgb = rgb,
        }
    }
    bp.mark_dirty();
}

fn apply_studio_action(
    action: &StudioAction,
    state: &mut StudioState,
    bank: &mut StudioFormBank,
    history: &mut StudioHistory,
    bp_comp: &mut CreatureBlueprintComponent,
    driver: &mut CreatureAnimationDriver,
) {
    if matches!(action, StudioAction::AddSpineNode | StudioAction::RemoveSpineNode | StudioAction::InflateNode(_))
        && state.tools.edit != Tool::Body
    {
        return;
    }
    if state.tools.shelf.game.as_ref().is_some_and(|menu| !menu.allows(action)) {
        return;
    }
    if state.tools.rig.open {
        if matches!(
            action,
            StudioAction::SwitchTab(_) | StudioAction::Tool(ToolCommand::Edit(_) | ToolCommand::Gallery)
        ) {
            state.tools.rig.close(driver);
        }
        if matches!(action, StudioAction::SwitchForm(_) | StudioAction::UndoEdit | StudioAction::RedoEdit) {
            state.tools.rig.cancel();
            state.tools.rig.prompt = None;
            state.tools.rig.field = None;
            state.tools.rig.last = None;
        }
    }
    if matches!(
        action,
        StudioAction::RotateSelectedPart(_)
            | StudioAction::ScaleSelectedPart(_)
            | StudioAction::DuplicateSelectedPart
            | StudioAction::CycleSelectedSymmetry
    ) && state.selected_attachment.is_none()
    {
        state.tools.notice = Some("Select a part first".into());
        return;
    }
    if matches!(action, StudioAction::InflateNode(_)) && state.selected_node.is_none() {
        state.tools.notice = Some("Select a spine point first".into());
        return;
    }
    if state.tools.part_paint
        && matches!(
            action,
            StudioAction::SetSurface(_) | StudioAction::Tool(ToolCommand::PickColor | ToolCommand::ClearPaint)
        )
        && paint_target(state, &bp_comp.blueprint).is_none()
    {
        state.tools.notice = Some("Click a part on the creature first".into());
        return;
    }
    history.sync(bank);
    if matches!(
        action,
        StudioAction::UndoEdit
            | StudioAction::RedoEdit
            | StudioAction::SculptMode
            | StudioAction::SwitchTab(_)
            | StudioAction::SwitchForm(_)
            | StudioAction::AutoGenAllForms
            | StudioAction::MutateSlight
    ) {
        state.cancel_gesture();
        state.tools.category_open = false;
        state.tools.modifier = None;
        state.tools.confirm_autogen = false;
        state.placing_part_id = None;
    }
    // Snapshot state onto undo stack before mutating edits.
    let is_mutating = !matches!(
        action,
        StudioAction::Tool(_)
            | StudioAction::SwitchTab(_)
            | StudioAction::SelectPartCategory(_)
            | StudioAction::SculptMode
            | StudioAction::SelectPart(_)
            | StudioAction::SelectPaintChannel(_)
            | StudioAction::PickSwatch(_)
            | StudioAction::SetActivity(_, _)
            | StudioAction::ToggleTurntableSpin
            | StudioAction::TogglePause
            | StudioAction::SwitchForm(_)
            | StudioAction::AddSpineNode
            | StudioAction::RemoveSpineNode
            | StudioAction::DuplicateSelectedPart
            | StudioAction::DeleteSelectedPart
            | StudioAction::UndoEdit
            | StudioAction::RedoEdit
            | StudioAction::MutateSlight
    );
    let before = is_mutating.then(|| bp_comp.blueprint.clone());

    match action {
        StudioAction::Tool(tool) => tools::apply(*tool, state, bank, history, bp_comp, driver),
        StudioAction::UndoEdit => {
            if let Some(prev) = history.undo(bp_comp.blueprint.clone()) {
                if let Some(forms) = &history.context {
                    *bank = forms.as_ref().clone();
                }
                bp_comp.blueprint = prev;
                state.selected_node = None;
                state.placing_part_id = None;
                state.tools.palette_start = None;
                bp_comp.mark_dirty();
                state.selected_attachment = None;
                state.status_message = "Undid last edit (Ctrl+Z)".into();
            } else {
                state.status_message = "Nothing to undo".into();
            }
        }
        StudioAction::RedoEdit => {
            if let Some(next) = history.redo(bp_comp.blueprint.clone()) {
                if let Some(forms) = &history.context {
                    *bank = forms.as_ref().clone();
                }
                bp_comp.blueprint = next;
                state.selected_node = None;
                state.placing_part_id = None;
                state.tools.palette_start = None;
                bp_comp.mark_dirty();
                state.selected_attachment = None;
                state.status_message = "Redid edit (Ctrl+Y)".into();
            } else {
                state.status_message = "Nothing to redo".into();
            }
        }
        StudioAction::MutateSlight => {
            let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos()
                as u64;
            randomize::roll(history, &mut bp_comp.blueprint, seed);
            bp_comp.mark_dirty();
            state.selected_attachment = None;
            state.status_message = "New variation (Ctrl+Z to undo)".into();
        }
        StudioAction::SelectPartCategory(cat) => {
            state.tools.parts_page = 0;
            state.active_part_category = cat.clone();
            state.tools.shelf.last = 0;
            state.tools.shelf.tiles.clear();
            state.tools.shelf.refresh = true;
            state.placing_part_id = None;
            state.status_message = format!("Browsing '{cat}' parts — click any part, then click body/limb to snap");
        }
        StudioAction::SwitchTab(tab) => {
            state.active_tab = *tab;
            if *tab == StudioTab::Paint && state.tools.shelf.game.is_none() {
                let path = state.save_path.clone();
                state.tools.kit.load(&path);
            }
            if *tab == StudioTab::Sculpt
                && state.selected_attachment.is_some_and(|id| {
                    !bp_comp.blueprint.attachments.iter().any(|a| a.id == id && tools::pickable(state.tools.edit, a))
                })
            {
                state.selected_attachment = None;
            }
            state.tools.gallery = false;
            state.tools.extras = false;
            state.tools.dropper = false;
            state.tools.palette_start = None;
            state.tools.last_stamp = None;
            if *tab != StudioTab::TestDrive {
                driver.activity = AnimationActivity::Idle;
                driver.speed = 0.;
                driver.expression = crate::CreatureExpression::Neutral;
                driver.grip = 0.;
            }
            if *tab != StudioTab::Sculpt {
                state.placing_part_id = None;
                state.hover_snap = None;
                state.dragging_node = None;
                state.dragging_attachment = None;
                state.dragging_limb_joint = None;
            }
            if *tab != StudioTab::TestDrive {
                driver.turntable_spin_rad_per_sec = 0.0;
                driver.turntable_yaw = 0.0;
            }
            state.status_message = match tab {
                StudioTab::Sculpt => "Drag to move | Gold = bend | Mint cross = hand or foot | Blue = thickness".into(),
                StudioTab::Paint => format!(
                    "Paint: pick a theme, texture, pattern, or color swatch for {}",
                    state.paint_channel.label()
                ),
                StudioTab::TestDrive => {
                    "Test Drive: trigger poses, switch Baby/Female/Male/Pregnant/Elder, or spin".into()
                }
            };
        }
        StudioAction::SwitchForm(form) => {
            bank.store_current(&bp_comp.blueprint);
            bank.active_form = *form;
            bp_comp.blueprint = bank.get_form(*form);
            bp_comp.mark_dirty();
            state.selected_attachment = None;
            state.selected_node = None;
            state.dragging_limb_joint = None;
            state.status_message = format!("Editing {} form (all edits to this form are preserved!)", form.label());
        }
        StudioAction::AutoGenAllForms => {
            state.tools.confirm_autogen = false;
            let source = bank.active_form;
            let mut next_bank = bank.clone();
            next_bank.store_current(&bp_comp.blueprint);
            next_bank.regenerate_all_from_active();
            if next_bank != *bank {
                history.push(bp_comp.blueprint.clone());
                *bank = next_bank;
            }
            state.selected_node = None;
            state.selected_attachment = None;
            bp_comp.blueprint = bank.get_form(source);
            bp_comp.mark_dirty();
            let msg = format!("Regenerated the other four forms from {} • Ctrl+Z to undo", source.label());
            state.tools.notice = Some(msg.clone());
            state.status_message = msg;
        }
        StudioAction::SculptMode => {
            state.placing_part_id = None;
            state.selected_attachment = None;
            state.selected_node = None;
            state.select_tool(Tool::Move);
            state.status_message = "Move parts • B for body and limbs".into();
        }
        StudioAction::SelectPart(part_id) => {
            state.tools.confirm_autogen = false;
            state.active_tab = StudioTab::Sculpt;
            state.tools.edit = Tool::Move;
            state.tools.modifier = None;
            state.tools.extras = false;
            state.selected_node = None;
            state.placing_part_id = Some(part_id.clone());
            state.tools.adjustment = None;
            state.hover_snap = None;
            state.selected_attachment = None;
            state.status_message = format!(
                "Place '{part_id}' • Wheel to resize • Middle drag to rotate • Right drag to orbit • A for one side • Esc to cancel"
            );
        }
        StudioAction::InflateNode(delta) => {
            if let (Some(idx), BodyCore::SdfSpine { nodes, .. }) = (state.selected_node, &mut bp_comp.blueprint.core) {
                if let Some(node) = nodes.get_mut(idx) {
                    node.radius = (node.radius + *delta).clamp(0.05, 0.80);
                    let new_radius = node.radius;
                    bp_comp.mark_dirty();
                    state.status_message = format!("Spine node {idx} radius -> {new_radius:.2} m");
                }
            }
        }
        StudioAction::AddSpineNode | StudioAction::RemoveSpineNode => {
            let add = matches!(action, StudioAction::AddSpineNode);
            if !add && state.selected_node.is_none() {
                state.tools.notice = Some("Select a vertebra to remove".into());
                return;
            }
            match topology::commit(bp_comp, history, |bp| topology::spine(bp, state.selected_node, add, false)) {
                Ok(index) => {
                    state.selected_node = Some(index);
                    state.selected_attachment = None;
                }
                Err(e) => state.tools.notice = Some(e.into()),
            }
        }
        StudioAction::ScaleSelectedPart(delta) => {
            if let Some(att_id) = state.selected_attachment {
                if let Some(att) = bp_comp.blueprint.attachments.iter_mut().find(|a| a.id == att_id) {
                    for axis in &mut att.scale {
                        *axis = (*axis + *delta).clamp(0.25, 3.5);
                    }
                    let s = att.scale[0];
                    let name = att.part_id.clone();
                    bp_comp.mark_dirty();
                    state.status_message = format!("Scaled '{name}' -> {s:.2}x");
                }
            }
        }
        StudioAction::RotateSelectedPart(rot_delta) => {
            if let Some(att_id) = state.selected_attachment {
                if let Some(att) = bp_comp.blueprint.attachments.iter_mut().find(|a| a.id == att_id) {
                    for (axis, &delta) in rot_delta.iter().enumerate() {
                        if delta != 0. {
                            gizmo::turn(att, axis, delta, state.selected_mirrored);
                        }
                    }
                    let name = att.part_id.clone();
                    bp_comp.mark_dirty();
                    state.status_message = format!("Rotated '{name}'");
                }
            }
        }
        StudioAction::CycleSelectedSymmetry => {
            if let Some(att_id) = state.selected_attachment {
                if bp_comp
                    .blueprint
                    .attachments
                    .iter()
                    .any(|a| a.id == att_id && bp_comp.blueprint.design.region(a).is_some())
                {
                    state.tools.notice = Some("Duplicate the welded selection to mirror it independently".into());
                    return;
                }
                if let Some(att) = bp_comp.blueprint.attachments.iter_mut().find(|a| a.id == att_id) {
                    att.symmetry = match att.symmetry {
                        SymmetryMode::BilateralX => SymmetryMode::Single,
                        SymmetryMode::Single => SymmetryMode::Centerline,
                        SymmetryMode::Centerline => SymmetryMode::BilateralX,
                    };
                    let sym = att.symmetry;
                    let name = att.part_id.clone();
                    bp_comp.mark_dirty();
                    state.status_message = format!("'{name}' symmetry -> {sym:?}");
                }
            }
        }
        StudioAction::DuplicateSelectedPart => {
            if let Some(id) = state.selected_attachment {
                match topology::commit(bp_comp, history, |bp| topology::duplicate(bp, id, true)) {
                    Ok(id) => {
                        library::remember(state, &bp_comp.blueprint, id);
                        state.selected_attachment = Some(id);
                    }
                    Err(e) => state.tools.notice = Some(e.into()),
                }
            }
        }
        StudioAction::DeleteSelectedPart => {
            if let Some(id) = state.selected_attachment.take() {
                if let Err(e) = topology::commit(bp_comp, history, |bp| {
                    topology::delete(bp, id);
                    Ok(())
                }) {
                    state.tools.notice = Some(e.into());
                }
            }
        }
        StudioAction::AdjustLimbLength(delta) => {
            if let Some(att_id) = state.selected_attachment {
                if let Some(att) = bp_comp.blueprint.attachments.iter_mut().find(|a| a.id == att_id) {
                    if let Some(chain) = &mut att.limb_chain {
                        for seg in &mut chain.segments {
                            seg.length = (seg.length + *delta).clamp(0.08, 1.2);
                        }
                        let total = chain.total_length();
                        let name = att.part_id.clone();
                        bp_comp.mark_dirty();
                        state.status_message = format!("'{name}' length -> {total:.2} m");
                    } else {
                        state.status_message = "Selected part is not an articulated limb".into();
                    }
                }
            }
        }
        StudioAction::AdjustLimbThickness(delta) => {
            if let Some(att_id) = state.selected_attachment {
                if let Some(att) = bp_comp.blueprint.attachments.iter_mut().find(|a| a.id == att_id) {
                    if let Some(chain) = &mut att.limb_chain {
                        for seg in &mut chain.segments {
                            seg.start_radius = (seg.start_radius + *delta).clamp(0.02, 0.30);
                            seg.end_radius = (seg.end_radius + *delta).clamp(0.015, 0.28);
                        }
                        let name = att.part_id.clone();
                        bp_comp.mark_dirty();
                        state.status_message = format!("Adjusted '{name}' thickness");
                    } else {
                        state.status_message = "Selected part is not an articulated limb".into();
                    }
                }
            }
        }
        StudioAction::FlipLimbKnee => {
            if let Some(att_id) = state.selected_attachment {
                if let Some(att) = bp_comp.blueprint.attachments.iter_mut().find(|a| a.id == att_id) {
                    if let Some(chain) = &mut att.limb_chain {
                        if att.design.joint_directions.is_empty() {
                            chain.pole_dir[2] = -chain.pole_dir[2];
                            if chain.pole_dir[2].abs() < 0.1 {
                                chain.pole_dir[2] = 1.0;
                            }
                        } else {
                            att.turn_bend(std::f32::consts::PI);
                        }
                        let name = att.part_id.clone();
                        bp_comp.mark_dirty();
                        state.status_message = format!("Flipped '{name}' joint bend direction");
                    } else {
                        state.status_message = "Selected part is not an articulated limb".into();
                    }
                }
            }
        }
        StudioAction::CycleEndEffector => {
            if let Some(att_id) = state.selected_attachment {
                if let Some(att) = bp_comp.blueprint.attachments.iter_mut().find(|a| a.id == att_id) {
                    if let Some(chain) = &mut att.limb_chain {
                        att.design.tip_profile = None;
                        att.design.tip_transform = None;
                        chain.end_effector = match chain.end_effector {
                            EndEffectorKind::Paw => EndEffectorKind::Hand,
                            EndEffectorKind::Hand => EndEffectorKind::Hoof,
                            EndEffectorKind::Hoof => EndEffectorKind::Claw,
                            EndEffectorKind::Claw => EndEffectorKind::Pincer,
                            EndEffectorKind::Pincer => EndEffectorKind::Club,
                            EndEffectorKind::Club => EndEffectorKind::Flipper,
                            EndEffectorKind::Flipper => EndEffectorKind::Talon,
                            EndEffectorKind::Talon => EndEffectorKind::Webbed,
                            EndEffectorKind::Webbed => EndEffectorKind::Pad,
                            EndEffectorKind::Pad => EndEffectorKind::Tip,
                            EndEffectorKind::Tip => EndEffectorKind::Paw,
                        };
                        let tip = chain.end_effector;
                        let name = att.part_id.clone();
                        bp_comp.mark_dirty();
                        state.status_message = format!("'{name}' tip -> {tip:?}");
                    } else {
                        state.status_message = "Selected part is not an articulated limb".into();
                    }
                }
            }
        }
        StudioAction::ApplyTheme(idx) => {
            if let Some(theme) = COAT_THEMES.get(*idx) {
                let doc = &mut bp_comp.blueprint;
                let mut coat = theme.coat;
                palette::set_colors(&mut coat, palette::colors(&doc.coat), doc.design.style.locks.map(|v| !v));
                doc.coat = coat;
                bp_comp.mark_dirty();
                state.status_message = format!(
                    "Applied '{}' ({}, {})",
                    theme.label,
                    theme.coat.surface.label(),
                    theme.coat.pattern.label()
                );
            }
        }
        StudioAction::SetSurface(surface) => {
            if state.tools.part_paint {
                if let Some(part) =
                    bp_comp.blueprint.attachments.iter_mut().find(|a| Some(a.id) == state.selected_attachment)
                {
                    part.design.surface = Some(*surface);
                    bp_comp.mark_dirty();
                } else {
                    state.tools.notice = Some("Click a part on the creature first".into());
                }
            } else {
                bp_comp.blueprint.coat.surface = *surface;
                if matches!(surface, SurfaceTexture::Fur | SurfaceTexture::Woolly | SurfaceTexture::Feathery)
                    && bp_comp.blueprint.coat.fur_fluff < 0.25
                {
                    bp_comp.blueprint.coat.fur_fluff = 0.68;
                }
                bp_comp.mark_dirty();
                state.status_message = format!("Surface texture -> {}", surface.label());
            }
        }
        StudioAction::SetPattern(pattern) => {
            bp_comp.blueprint.coat.pattern = *pattern;
            bp_comp.mark_dirty();
            state.status_message = format!("Coat pattern -> {}", pattern.label());
        }
        StudioAction::SelectPaintChannel(channel) => {
            state.paint_channel = *channel;
            state.tools.dropper = false;
            state.tools.paint = paint_target(state, &bp_comp.blueprint).unwrap_or(state.tools.paint);
            state.status_message = format!("Painting {} color — click any swatch below", channel.label());
        }
        StudioAction::PickSwatch(rgb) => {
            paint_color(state, bp_comp, history, *rgb, true);
        }
        StudioAction::AdjustFluff(delta) => {
            bp_comp.blueprint.coat.fur_fluff = (bp_comp.blueprint.coat.fur_fluff + *delta).clamp(0.0, 1.0);
            bp_comp.mark_dirty();
            state.status_message = format!("Volumetric fur loft -> {:.0}%", bp_comp.blueprint.coat.fur_fluff * 100.0);
        }
        StudioAction::AdjustDensity(delta) => {
            bp_comp.blueprint.coat.marking_density = (bp_comp.blueprint.coat.marking_density + *delta).clamp(0.0, 1.0);
            bp_comp.mark_dirty();
            state.status_message = format!("Marking density -> {:.0}%", bp_comp.blueprint.coat.marking_density * 100.0);
        }
        StudioAction::ToggleWhiteBelly => {
            if bp_comp.blueprint.coat.belly_patch >= 0.45 {
                bp_comp.blueprint.coat.belly_patch = 0.0;
                state.status_message = "White Belly -> OFF".into();
            } else {
                bp_comp.blueprint.coat.belly_patch = 0.88;
                bp_comp.blueprint.coat.accent_rgb = [250, 246, 238];
                state.status_message = "White Belly -> ON (works on any surface texture)".into();
            }
            bp_comp.mark_dirty();
        }
        StudioAction::AdjustBellyPatch(delta) => {
            bp_comp.blueprint.coat.belly_patch = (bp_comp.blueprint.coat.belly_patch + *delta).clamp(0.0, 1.0);
            bp_comp.mark_dirty();
            state.status_message =
                format!("Belly countershading -> {:.0}%", bp_comp.blueprint.coat.belly_patch * 100.0);
        }
        StudioAction::SetActivity(activity, speed) => {
            state.tools.dance = false;
            state.tools.sing = false;
            state.tools.pose_selected = true;
            driver.activity = *activity;
            driver.speed = *speed;
            driver.grip = 0.;
            driver.paused = false;
            state.status_message = format!("Test Drive -> {:?} (speed {:.2})", activity, speed);
        }
        StudioAction::ToggleTurntableSpin => {
            driver.turntable_spin_rad_per_sec = if driver.turntable_spin_rad_per_sec.abs() > 0.01 { 0.0 } else { 0.65 };
            if driver.turntable_spin_rad_per_sec > 0. {
                driver.paused = false;
            }
            state.status_message = if driver.turntable_spin_rad_per_sec > 0.0 {
                "Turntable spin ON".into()
            } else {
                "Turntable spin OFF".into()
            };
        }
        StudioAction::TogglePause => {
            driver.paused = !driver.paused;
            state.status_message = if driver.paused { "Animation paused".into() } else { "Animation playing".into() };
        }
    }
    if let Some(prev) = before {
        if !matches!(action, StudioAction::AutoGenAllForms) && bp_comp.blueprint != prev {
            history.push(prev);
        }
    }
    history.sync(bank);
}

#[derive(SystemParam)]
struct ViewportControls<'w, 's> {
    history: ResMut<'w, StudioHistory>,
    mouse_buttons: Res<'w, ButtonInput<MouseButton>>,
    keys: Res<'w, ButtonInput<KeyCode>>,
    windows: Query<'w, 's, &'static Window>,
    state: ResMut<'w, StudioState>,
}

// A ray cast does not inherit the editor camera's render layers. Two
// creatures can use identical attachment IDs, even at the same position.
#[derive(SystemParam)]
struct SubjectMeshes<'w, 's> {
    rigs: Query<'w, 's, &'static crate::CreatureVisualRig, With<StudioCreatureRoot>>,
    parents: Query<'w, 's, &'static ChildOf>,
}

impl SubjectMeshes<'_, '_> {
    fn contains(&self, entity: Entity) -> bool {
        self.rigs.single().is_ok_and(|rig| self.parents.get(entity).is_ok_and(|parent| parent.parent() == rig.root))
    }
}

// PartSurface stores offsets in the parent attachment frame. A moving lower
// jaw is selectable, but a hit in its hinged frame cannot be saved as one.
type SnapSurface = (With<CreatureAttachmentMesh>, Without<StudioCamera>, Without<crate::runtime::CreatureJawMesh>);

#[derive(SystemParam)]
struct SculptPicking<'w, 's> {
    subject: SubjectMeshes<'w, 's>,
    mesh_cast: MeshRayCast<'w, 's>,
    parts: Query<'w, 's, &'static CreatureAttachmentMesh>,
    piece_transforms: Query<'w, 's, &'static GlobalTransform, SnapSurface>,
    bodies: Query<'w, 's, (), With<CreatureBodyMesh>>,
}

fn update_orbit_camera_and_wheel_sculpt(
    ViewportControls { mut history, mouse_buttons, keys, windows, mut state }: ViewportControls,
    mut motion: MessageReader<MouseMotion>,
    mut wheel: MessageReader<MouseWheel>,
    clock: Res<Time<Real>>,
    mut orbit: ResMut<StudioOrbitCamera>,
    mut cam_q: Query<&mut Transform, With<StudioCamera>>,
    mut creature_q: Query<&mut CreatureBlueprintComponent, With<StudioCreatureRoot>>,
) {
    let Ok(window) = windows.single() else { return };
    let over_ui = state.tools.over_ui
        || state.tools.gallery
        || state.tools.quick_help
        || state.tools.confirm_autogen
        || state.tools.import.is_some()
        || state.cursor(window).is_none();

    let delta: Vec2 = motion.read().map(|ev| ev.delta).sum();
    let scroll = scaling::wheel_lines(wheel.read());

    let orbiting = mouse_buttons.pressed(MouseButton::Right);
    if orbiting && !over_ui {
        orbit.yaw -= delta.x * 0.008;
        orbit.pitch = (orbit.pitch + delta.y * 0.007).clamp(-0.65, 1.25);
    }

    // Keep ownership through the drop frame, even after picking cleared the part ID.
    let placing = state.tools.adjustment.is_some();
    if !placing && mouse_buttons.pressed(MouseButton::Middle) && !over_ui && delta != Vec2::ZERO {
        state.tools.manual_view = true;
        let right = Vec3::new(orbit.yaw.cos(), 0.0, -orbit.yaw.sin());
        let dist = orbit.distance;
        orbit.target -= right * delta.x * 0.003 * dist;
        orbit.target.y = (orbit.target.y + delta.y * 0.003 * dist).clamp(-0.2, 2.0);
    }

    // Keep detail work reachable after focusing a small joint. A wheel
    // step must not jump back to the normal whole-body camera distance.
    let near = if state.tools.rig.open { 0.3 } else { 1.1 };
    if state.tools.zoom != 0. {
        state.tools.manual_view = true;
        let zoom = std::mem::take(&mut state.tools.zoom);
        orbit.distance = (orbit.distance * (-zoom * 0.1).exp()).clamp(near, framing::MAX_DISTANCE);
        history.wheel = None;
    }
    if !placing && scroll.abs() > 1.0e-4 && !over_ui {
        // Pick before applying a wheel event so a quick move off the body
        // zooms the camera instead of resizing the previous frame's part.
        let resize = state.active_tab == StudioTab::Sculpt
            && !state.tools.hidden
            && !state.left(&mouse_buttons).held
            && !shortcut(&keys)
            && !orbiting;
        let consumed = resize
            && creature_q.single_mut().is_ok_and(|mut bp| {
                if state.tools.rig.open {
                    rigging::wheel(&mut state, &mut history, &mut bp, scroll, clock.elapsed())
                } else {
                    scaling::scroll(&mut state, &mut history, &mut bp, scroll, clock.elapsed())
                }
            });
        if !consumed {
            state.tools.manual_view = true;
            history.wheel = None;
            orbit.distance = (orbit.distance * (-scroll * 0.1).exp()).clamp(near, framing::MAX_DISTANCE);
        }
    }

    if let Ok(mut tf) = cam_q.single_mut() {
        // The catalog and the tool strip have different widths. Center the
        // animal in the unobstructed viewport, even after rotating the orbit.
        let right = Vec3::new(orbit.yaw.cos(), 0., -orbit.yaw.sin());
        // Use the same optical center even when a secondary tool strip
        // appears. The selected handle should not move when switching tools.
        let (left_panel, right_panel) = framing::trays(&state);
        let pixels = if state.tools.hidden { 0. } else { (left_panel - right_panel) * 0.5 };
        let pan = right * pixels * ui::scale(window.size()) * orbit.distance * 2. * std::f32::consts::FRAC_PI_8.tan()
            / window.height().max(1.);
        tf.translation = orbit_camera_position(&orbit) - pan;
        tf.look_at(orbit.target - pan, Vec3::Y);
    }
}

fn orbit_camera_position(orbit: &StudioOrbitCamera) -> Vec3 {
    let cp = orbit.pitch.cos();
    let offset = Vec3::new(orbit.yaw.sin() * cp, orbit.pitch.sin(), orbit.yaw.cos() * cp) * orbit.distance;
    orbit.target + offset
}

#[allow(clippy::too_many_arguments)]
// Shoulders are baked into the torso. Only the protruding cap belongs to
// the arm for picking, so the chest between the two arms is still editable.
fn shoulder_at(
    bp: &CreatureBlueprint,
    pose: &ferracotta_core::SolvedCreaturePose,
    position: [f32; 3],
) -> Option<(u32, bool)> {
    let closest = pose
        .limbs
        .iter()
        .filter(|l| l.role == ferracotta_core::PartRole::ManipulatorLimb)
        .filter_map(|l| {
            let part = bp.attachments.iter().find(|a| a.id == l.attachment_id)?;
            let first = part.limb_chain.as_ref()?.segments.first()?;
            let radius = (first.start_radius * part.scale.iter().sum::<f32>() / 3.0 * 1.06).clamp(0.028, 0.24);
            let distance = math::distance(*l.joints.first()?, position);
            (distance < radius * 1.8).then_some((distance, l))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))?
        .1;
    (SpineSdf::from_blueprint_spine_only(bp).eval(position) > 0.003)
        .then_some((closest.attachment_id, closest.mirrored))
}

#[derive(Default)]
struct SculptDrag {
    drag_start: Option<Vec2>,
    last_contact: Option<Vec2>,
    separate: bool,
}

// Small facial surfaces should only intercept a drop meant for them.
fn accepts_detail(role: ferracotta_core::PartRole, detail: &str) -> bool {
    use ferracotta_core::PartRole;
    match role {
        PartRole::Mouth => matches!(detail, "tooth-incisor" | "tooth-fang" | "tongue-round" | "tongue-forked"),
        PartRole::VisionOrgan => matches!(detail, "lash-fan" | "brow-arch"),
        _ => false,
    }
}

fn is_part_surface_host(bp: &CreatureBlueprint, a: &ModularAttachment) -> bool {
    a.limb_chain.is_none()
        && (bp.design.region(a).is_some()
            || a.part_id.starts_with("head-")
            || a.part_id.starts_with("wing-")
            || a.part_id.starts_with("shell-")
            || a.design.tag.as_ref().is_some_and(|t| {
                matches!(
                    t.category,
                    PartCategory::Head
                        | PartCategory::Arms
                        | PartCategory::Hands
                        | PartCategory::Legs
                        | PartCategory::Feet
                        | PartCategory::Body
                ) && !matches!(t.kind.as_str(), "Hair" | "Crest")
            }))
}

fn handle_viewport_sculpt_and_snap(
    mut gesture: Local<SculptDrag>,
    SculptPicking { mut mesh_cast, parts, piece_transforms, bodies, subject }: SculptPicking,
    ViewportControls { mut history, mouse_buttons, keys, windows, mut state }: ViewportControls,
    cam_q: Query<(&Camera, &GlobalTransform), With<StudioCamera>>,
    registry: Res<CreaturePartRegistry>,
    mut creature_q: Query<(&mut CreatureBlueprintComponent, &CreatureAnimationDriver), With<StudioCreatureRoot>>,
    hud: Option<Res<ui::Hud>>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    if state.tools.shelf.game.as_ref().is_some_and(|menu| !menu.rules.build) {
        return;
    }
    let Ok((camera, cam_gtf)) = cam_q.single() else {
        return;
    };
    let Ok((mut bp_comp, driver)) = creature_q.single_mut() else {
        return;
    };

    state.tools.placement = None;
    let previous_snap = state.hover_snap.take();
    let SculptDrag { drag_start, last_contact, separate } = &mut *gesture;
    let pointer::Left { press, held, released } = state.left(&mouse_buttons);
    if !held && !released || press {
        *last_contact = None;
    }
    use tools::DragMode;
    let modifier = state.tools.modifier;
    let alt = modifier == Some(DragMode::Copy) || keys.any_pressed([KeyCode::AltLeft, KeyCode::AltRight]);
    let ctrl = modifier == Some(DragMode::Join) || shortcut(&keys);
    let shift = matches!(modifier, Some(DragMode::Free | DragMode::Snap))
        || keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    let mut single = modifier == Some(DragMode::Separate) || keys.pressed(KeyCode::KeyA);
    if press {
        *separate = single;
    } else if state.dragging_attachment.is_some() {
        single |= *separate;
    }
    state.tools.help = None;
    state.tools.hover_joint = None;
    state.hover_grip = None;
    let warned = std::mem::take(&mut state.tools.trash);
    if state.active_tab != StudioTab::Sculpt
        || state.tools.gallery
        || state.tools.quick_help
        || state.tools.confirm_autogen
        || state.tools.import.is_some()
        || state.tools.hidden
    {
        state.cancel_gesture();
        state.hovered_attachment = None;
        state.hovered_node = None;
        return;
    }
    let Some(cursor) = state.cursor(window) else {
        if !held {
            state.cancel_gesture();
        }
        return;
    };
    if state.tools.rig.open {
        rigging::input(
            &mut state,
            &mut history,
            &mut bp_comp,
            driver,
            camera,
            cam_gtf,
            cursor,
            pointer::Left { press, held, released },
        );
        return;
    }
    if let Some(mut drag) = state.dragging_limb_joint.take() {
        if held || released {
            if let Err(message) = drag.update(cursor, &mut bp_comp, &mut history) {
                state.tools.help = Some(message);
            }
        }
        if held {
            state.dragging_limb_joint = Some(drag);
        }
        return;
    }
    if let Some(mut drag) = state.tools.drag.take() {
        if held || released {
            if let Err(e) = drag.update(cursor, shift, &mut bp_comp, &mut history) {
                state.dragging_node = None;
                state.tools.notice = Some(e.into());
                return;
            }
        }
        if held {
            state.tools.drag = Some(drag);
        } else {
            state.dragging_node = None;
        }
        return;
    }
    if let Some(drag) = &mut state.scale_drag {
        if held || released {
            if let Some(message) = drag.update(cursor, &mut history, &mut bp_comp.blueprint) {
                bp_comp.mark_dirty();
                state.status_message = message;
            }
        }
        if !held {
            state.scale_drag = None;
        }
        return;
    }

    let palette_drop = released && state.tools.palette_start.take().is_some_and(|start| start.distance(cursor) > 8.);
    let ui_scale = ui::scale(window.size());
    // Only the rendered parts tray deletes; its header buttons never do.
    let over_catalog = hud.as_ref().is_some_and(|hud| hud.over_trash(cursor, window.size()));
    if let Some(id) = state.dragging_attachment {
        let moved = drag_start.is_none_or(|p| cursor.distance_squared(p) > 36.);
        if over_catalog && state.tools.over_ui && moved && !state.tools.copy_on_move {
            state.tools.trash = true;
            if released {
                placement::remove(&mut bp_comp, &mut state, &mut history, id, single, drag_start.is_some());
            }
        }
    }
    if state.tools.over_ui {
        state.hover_snap = None;
        state.hovered_node = None;
        state.hovered_attachment = None;
        if !held {
            if palette_drop {
                state.placing_part_id = None;
            }
            state.cancel_gesture();
        }
        return;
    }

    let Ok(ray) = camera.viewport_to_world(cam_gtf, cursor) else {
        return;
    };

    let pose = solve_creature_pose(&bp_comp.blueprint, driver.activity, driver.time_sec, driver.speed, driver.ground_y);
    let visual = crate::runtime::visual_transform(driver, &pose);
    let inverse_rot = visual.rotation.inverse();
    let local_origin = (inverse_rot * (ray.origin - visual.translation)) / visual.scale;
    let ray_dir = inverse_rot * *ray.direction;

    let sdf = SpineSdf::from_blueprint(&bp_comp.blueprint);

    // The fitted spine is an editing cage, not the silhouette of the source.
    // Pick the converted triangles (including recesses and protrusions).
    let imported = bp_comp.blueprint.design.source.is_some();
    let converted = if imported {
        let body_filter = |e| {
            if !subject.contains(e) {
                return false;
            }
            bodies.contains(e)
                || parts.get(e).is_ok_and(|piece| {
                    bp_comp
                        .blueprint
                        .attachments
                        .iter()
                        .any(|a| a.id == piece.attachment_id && bp_comp.blueprint.design.region(a).is_some())
                })
        };
        mesh_cast.cast_ray(ray, &MeshRayCastSettings::default().with_filter(&body_filter)).first().map(|(_, hit)| {
            let p = (inverse_rot * (hit.point - visual.translation)) / visual.scale;
            let sample = sdf.sample(p.to_array());
            ferracotta_core::SdfHit {
                position: p.to_array(),
                normal: (inverse_rot * hit.normal).normalize_or(Vec3::Y).to_array(),
                distance: p.distance(local_origin),
                spine_segment: sample.primary_segment,
                segment_t: sample.primary_t,
            }
        })
    } else {
        None
    };
    // The field's bounds already limit the trace. A fixed short ray breaks
    // picking when Frame pulls back for very large or elongated creatures.
    let body_hit =
        if imported { converted } else { sdf.raycast(local_origin.to_array(), ray_dir.to_array(), f32::INFINITY) };
    let spine_only_sdf = (!imported).then(|| SpineSdf::from_blueprint_spine_only(&bp_comp.blueprint));
    let spine_only_hit =
        spine_only_sdf.as_ref().and_then(|s| s.raycast(local_origin.to_array(), ray_dir.to_array(), f32::INFINITY));
    let detail = state
        .placing_part_id
        .as_deref()
        .map(|key| state.tools.shelf.item(key).map_or(key, |item| item.part.part_id.as_str()))
        .or_else(|| {
            let id = state.dragging_attachment?;
            bp_comp.blueprint.attachments.iter().find(|a| a.id == id).map(|a| a.part_id.as_str())
        });
    let part_host_ids: Vec<u32> = bp_comp
        .blueprint
        .attachments
        .iter()
        .filter(|a| is_part_surface_host(&bp_comp.blueprint, a) || detail.is_some_and(|id| accepts_detail(a.role, id)))
        .map(|a| a.id)
        .collect();
    let head_spheres: Vec<(Vec3, f32)> = bp_comp
        .blueprint
        .attachments
        .iter()
        .filter(|a| part_host_ids.contains(&a.id))
        .flat_map(|a| {
            let max_s = a.scale[0].max(a.scale[1]).max(a.scale[2]);
            resolve_attachment_points(&bp_comp.blueprint, &sdf, &pose, a).into_iter().map(move |pt| {
                let center = Vec3::from_array(pt.position) + Vec3::from_array(pt.normal) * (0.20 * max_s);
                (center, 0.28 * max_s)
            })
        })
        .collect();
    let mut pick_surface = |allow_limb: bool, allow_part_host: bool, omit: Option<u32>| {
        let mut excluded = std::collections::BTreeSet::new();
        if let Some(id) = omit {
            excluded.insert(id);
            excluded.extend(bp_comp.blueprint.attachment_descendants(id));
        }
        // When snapping onto limbs is allowed on a procedural SDF torso, compare against the
        // spine-only torso so inflated shoulder/hip collars never steal upper-arm or thigh hits.
        let torso = if imported || !(allow_limb || omit.is_some()) { body_hit } else { spine_only_hit };
        let host_hit = if allow_part_host && !part_host_ids.is_empty() {
            let host_filter = |e| {
                subject.contains(e)
                    && piece_transforms.contains(e)
                    && parts.get(e).is_ok_and(|piece| {
                        !excluded.contains(&piece.attachment_id) && part_host_ids.contains(&piece.attachment_id)
                    })
            };
            mesh_cast.cast_ray(ray, &MeshRayCastSettings::default().with_filter(&host_filter)).first().and_then(
                |(e, hit)| {
                    let piece = parts.get(*e).ok()?;
                    let piece_gtf = piece_transforms.get(*e).ok()?;
                    let parent_att = bp_comp.blueprint.attachments.iter().find(|a| a.id == piece.attachment_id)?;
                    let p = (inverse_rot * (hit.point - visual.translation)) / visual.scale;
                    let n_creature = (inverse_rot * hit.normal).normalize_or(Vec3::Y);
                    let scale = Vec3::from_array(parent_att.scale);
                    let (mut loc_off, n_unrot) = if let Some(q) =
                        ferracotta_core::regions::region_rotation(&bp_comp.blueprint, &sdf, parent_att)
                    {
                        let pivot = sdf.resolve_anchor(&parent_att.anchor, SymmetryMode::Single).first()?.position;
                        let inv = Quat::from_array(q).inverse();
                        (inv * (p - Vec3::from_array(pivot)) / scale, inv * n_creature)
                    } else {
                        let (_, rot, _) = piece_gtf.to_scale_rotation_translation();
                        (piece_gtf.affine().inverse().transform_point3(hit.point), rot.inverse() * hit.normal)
                    };
                    let mut loc_nrm = (n_unrot * scale).normalize_or(Vec3::Z);
                    if piece.mirrored {
                        loc_off.x = -loc_off.x;
                        loc_nrm.x = -loc_nrm.x;
                    }
                    Some((
                        p.distance(local_origin),
                        HoverSnapTarget::Part {
                            parent_attachment_id: piece.attachment_id,
                            parent_mirrored: piece.mirrored,
                            local_offset: loc_off.to_array(),
                            local_normal: loc_nrm.to_array(),
                            position: p.to_array(),
                            normal: n_creature.to_array(),
                        },
                    ))
                },
            )
        } else {
            None
        };
        let surface = match (torso, host_hit) {
            (Some(t), Some((hd, h))) if hd <= t.distance => Some((hd, h)),
            (Some(t), _) => {
                Some((t.distance, if imported { HoverSnapTarget::Converted(t) } else { HoverSnapTarget::Torso(t) }))
            }
            (None, Some(h)) => Some(h),
            (None, None) => None,
        };
        if allow_limb {
            if let Some((distance, hit)) = raycast_limbs(&bp_comp.blueprint, &pose, local_origin, ray_dir, omit) {
                if surface.as_ref().is_none_or(|(d, _)| distance < *d) {
                    return Some(hit);
                }
            }
        }
        surface.map(|(_, target)| target)
    };
    if let Some(section) = state.tools.section {
        let chosen = pick_surface(true, false, Some(section.id));
        state.hover_snap = chosen.clone();
        state.tools.help = Some("Release on another limb to join, or on the body to attach");
        if released && cursor.distance(section.start) > 5. {
            if let Some(snap) = chosen {
                let anchor = snap.anchor(&sdf, 0.03);
                match topology::commit(&mut bp_comp, &mut history, |bp| topology::transplant(bp, section, anchor)) {
                    Ok(id) => {
                        library::remember(&mut state, &bp_comp.blueprint, id);
                        state.selected_attachment = Some(id);
                        state.selected_mirrored = false;
                    }
                    Err(e) => state.tools.notice = Some(e.into()),
                }
            }
        }
        if !held {
            state.cancel_gesture();
        }
        return;
    }

    if let Some(part_id) = state.placing_part_id.clone() {
        let Some(desc) = state.tools.shelf.descriptor(&registry, &part_id) else {
            state.placing_part_id = None;
            return;
        };
        let recipe = state.tools.shelf.item(&part_id);
        let is_whole_head = desc.id.starts_with("head-")
            || recipe
                .and_then(|r| r.part.design.tag.as_ref())
                .is_some_and(|t| t.category == PartCategory::Head && t.kind == "Head");
        let allow_head = desc.default_limb_chain.is_none() && !is_whole_head;
        let handles = joints::Handles { camera, view: cam_gtf, visual: &visual, pose: &pose };
        let adjustment = state.tools.adjustment.unwrap_or_default();
        let pinned = previous_snap.filter(|_| adjustment.pinned());
        let mut chosen = pinned.or_else(|| handles.snap(&desc, cursor)).or_else(|| {
            pick_surface(desc.default_limb_chain.is_none() || topology::tip_for(&desc).is_some(), allow_head, None)
        });
        if desc.default_limb_chain.is_some() {
            if let Some(HoverSnapTarget::Limb { parent_attachment_id, segment_index, t, .. }) = &chosen {
                let last = bp_comp
                    .blueprint
                    .attachments
                    .iter()
                    .find(|p| p.id == *parent_attachment_id)
                    .and_then(|p| p.limb_chain.as_ref())
                    .is_some_and(|chain| chain.segments.len() == *segment_index as usize + 1);
                if !last || *t < 0.52 {
                    chosen = pick_surface(false, false, None);
                }
            }
        }
        if let Some(snap) = chosen {
            let draft = placement::draft(
                &bp_comp.blueprint,
                &sdf,
                &desc,
                recipe,
                snap.clone(),
                single || !state.tools.pair,
                adjustment,
            );
            // A drag that started on the tray always commits on release,
            // even if its first sampled position is already on a socket.
            let place_now = palette_drop || (press && state.tools.palette_start.is_none());
            match draft {
                Ok(d) if place_now => {
                    let id = d.id;
                    let mirrored = d.mirrored;
                    let keep = match recipe {
                        Some(item) if part_id.starts_with("sample-") => Some(Ok(item.clone())),
                        None => Some(ferracotta_core::PartBlueprint::from_descriptor(&desc)),
                        _ => None,
                    };
                    let replaced =
                        recipe.is_none() && d.blueprint.attachments.iter().any(|a| a.id == id && a.part_id != desc.id);
                    if d.blueprint != bp_comp.blueprint {
                        history.push(std::mem::replace(&mut bp_comp.blueprint, d.blueprint));
                        bp_comp.mark_dirty();
                    }
                    if let Some(item) = keep {
                        library::remember_item(&mut state, item);
                    }
                    if replaced {
                        library::remember(&mut state, &bp_comp.blueprint, id);
                    }
                    let body = bp_comp.blueprint.attachments.iter().any(|a| a.id == id && tools::body_part(a));
                    state.tools.edit = if body { Tool::Body } else { Tool::Move };
                    state.selected_attachment = Some(id);
                    state.selected_mirrored = mirrored;
                    state.selected_node = None;
                    state.placing_part_id = None;
                }
                Ok(d) => {
                    state.hover_snap = Some(snap);
                    state.tools.placement = Some((Arc::new(d.blueprint), visual.translation.y));
                }
                Err(e) if place_now => state.tools.notice = Some(e.into()),
                Err(_) => {}
            }
        } else if palette_drop {
            state.placing_part_id = None;
        }
        return;
    }
    state.hover_snap = None;

    if let Some(id) = state.dragging_attachment.filter(|_| !state.tools.copy_on_move) {
        let is_limb = bp_comp.blueprint.attachments.iter().any(|a| a.id == id && a.limb_chain.is_some());
        let allow_head = !is_limb && !part_host_ids.contains(&id);
        if pick_surface(!is_limb, allow_head, Some(id)).is_some() {
            *last_contact = Some(cursor);
        } else if last_contact.or(*drag_start).is_some_and(|p| p.distance(cursor) > 112. * ui_scale.max(0.68)) {
            let slope = 64. * ui_scale * 2. * std::f32::consts::FRAC_PI_8.tan() / window.height().max(1.);
            if !placement::near_body(&sdf, &head_spheres, local_origin, ray_dir, slope) {
                if held {
                    state.tools.trash = true;
                } else if released && warned {
                    placement::remove(&mut bp_comp, &mut state, &mut history, id, single, drag_start.is_some());
                } else {
                    state.cancel_gesture();
                }
                return;
            }
        }
    }
    // A fast drag may have only a press and release, with no held frame.
    // Keep its last sample while clearing the live grab on mouse-up.
    let moving_part = state.dragging_attachment.filter(|_| held || released);
    let copying = state.tools.copy_on_move;
    if !held {
        state.dragging_node = None;
        state.dragging_attachment = None;
        state.tools.copy_on_move = false;
    }

    if moving_part.is_some() {
        if let Some(start) = *drag_start {
            if cursor.distance_squared(start) < 9. {
                return;
            }
            let unpair = single
                && !copying
                && bp_comp
                    .blueprint
                    .attachments
                    .iter()
                    .any(|a| Some(a.id) == moving_part && a.symmetry == SymmetryMode::BilateralX);
            if let Some(id) = moving_part.filter(|_| copying || unpair) {
                let original = bp_comp.blueprint.attachments.iter().find(|a| a.id == id);
                let is_limb = original.is_some_and(|a| a.limb_chain.is_some());
                let allow_head = !is_limb && original.is_some_and(|a| !a.part_id.starts_with("head-"));
                let grip = pick_surface(!is_limb, allow_head, Some(id));
                if grip.is_none() && (unpair || released) {
                    return;
                }
                let embed = original.map_or(0.02, |a| match a.anchor {
                    AttachmentAnchor::SdfSurface { embed_depth, .. }
                    | AttachmentAnchor::PartSurface { embed_depth, .. } => embed_depth,
                    _ => 0.02,
                });
                match topology::commit(&mut bp_comp, &mut history, |bp| {
                    let copy = if unpair {
                        topology::unpair(bp, id, state.selected_mirrored)?
                    } else {
                        topology::duplicate(bp, id, false)?
                    };
                    if let Some(snap) = grip {
                        let mut anchor = snap.anchor(&sdf, embed);
                        let sym = bp.attachments.iter().find(|a| a.id == copy).unwrap().symmetry;
                        if sym == SymmetryMode::BilateralX && state.selected_mirrored {
                            topology::mirror_in(bp, &mut anchor);
                        }
                        bp.attachments.iter_mut().find(|a| a.id == copy).unwrap().anchor = anchor;
                    }
                    Ok(copy)
                }) {
                    Ok(copy) => {
                        library::remember(&mut state, &bp_comp.blueprint, copy);
                        state.selected_attachment = Some(copy);
                        state.dragging_attachment = held.then_some(copy);
                        if unpair {
                            state.selected_mirrored = false;
                        }
                    }
                    Err(e) => {
                        state.tools.notice = Some(e.into());
                        state.cancel_gesture();
                        return;
                    }
                }
                state.tools.copy_on_move = false;
                *drag_start = None;
                return;
            }
        }
    }

    // 3. Active drag of an attached part: slide across torso OR across a limb!
    if let Some(att_id) = moving_part {
        let is_limb_itself =
            bp_comp.blueprint.attachments.iter().find(|a| a.id == att_id).is_some_and(|a| a.limb_chain.is_some());
        let welded = bp_comp
            .blueprint
            .attachments
            .iter()
            .any(|a| a.id == att_id && bp_comp.blueprint.design.region(a).is_some());
        let allow_head = !is_limb_itself
            && !welded
            && !bp_comp.blueprint.attachments.iter().any(|a| a.id == att_id && a.part_id.starts_with("head-"));
        if let Some(snap) = pick_surface(!is_limb_itself && !welded, allow_head, Some(att_id)) {
            if let Some(index) = bp_comp.blueprint.attachments.iter().position(|a| a.id == att_id) {
                let att = &bp_comp.blueprint.attachments[index];
                let embed = match att.anchor {
                    AttachmentAnchor::SdfSurface { embed_depth, .. }
                    | AttachmentAnchor::PartSurface { embed_depth, .. } => embed_depth,
                    _ => registry.catalog.get(&att.part_id).map_or(0.03, |d| d.default_embed_depth),
                };
                let mut anchor = snap.anchor(&sdf, embed);
                if welded || (imported && att.design.source.is_some() && att.part_id != "mesh") {
                    if let AttachmentAnchor::Cage { normal, .. } = &mut anchor {
                        *normal = [0., 0., 1.];
                    }
                }
                if att.symmetry == SymmetryMode::BilateralX && state.selected_mirrored {
                    topology::mirror_in(&bp_comp.blueprint, &mut anchor);
                }
                if att.anchor != anchor {
                    if drag_start.take().is_some() {
                        history.push(bp_comp.blueprint.clone());
                    }
                    bp_comp.blueprint.attachments[index].anchor = anchor;
                    bp_comp.mark_dirty();
                }
            }
        }
        return;
    }

    state.hovered_node = None;
    state.hovered_attachment = None;
    let handles = joints::Handles { camera, view: cam_gtf, visual: &visual, pose: &pose };
    let body = state.tools.edit == Tool::Body;
    let move_joint =
        matches!(state.tools.edit, Tool::Move | Tool::Body) && !alt && !shift && !single && (!held || press);
    // Selected joint handles come first, even if the wrist overlaps a spine node.
    if move_joint {
        if let Some(target) = handles.selected(&state, cursor) {
            handles.interact(target, cursor, &mut state, &bp_comp.blueprint, press, ctrl);
            if press && target.2 == 0 && !ctrl {
                *drag_start = Some(cursor);
            }
            return;
        }
    }
    if !held || press {
        let overlay = gizmo::Overlay::new(&state, &bp_comp.blueprint, &pose, &sdf, &visual, camera, cam_gtf);
        if overlay.capture(cursor, &mut state, press, &bp_comp.blueprint, &visual, (camera, cam_gtf)) {
            state.hovered_attachment = None;
            return;
        }
    }

    // Sizing controls are screen-space overlays, so they take precedence over geometry.
    if !held || press {
        let grips = scaling::grips(&state, &bp_comp.blueprint, &pose, &sdf, &visual, camera, cam_gtf);
        if let Some(grip) = scaling::hit(&grips, cursor) {
            state.hovered_node = None;
            state.hovered_attachment = None;
            state.hover_grip = Some(grip);
            state.tools.help = Some(grip.label());
            if press && !alt {
                state.scale_drag = Some(ScaleDrag::begin(grip, cursor, &bp_comp.blueprint));
            }
            return;
        }
    }

    // GPU-skinned limbs have static CPU vertex buffers. Intersect the posed
    // chain instead, so animated hands cannot leave an invisible hit target.
    let filter = |e| {
        subject.contains(e)
            && parts.get(e).is_ok_and(|p| {
                bp_comp
                    .blueprint
                    .attachments
                    .iter()
                    .find(|a| a.id == p.attachment_id)
                    .is_some_and(|a| a.limb_chain.is_none() && (!body || tools::body_part(a)))
            })
    };
    let rigid = mesh_cast
        .cast_ray(ray, &MeshRayCastSettings::default().with_filter(&filter))
        .first()
        .and_then(|(e, h)| parts.get(*e).ok().map(|p| (p.attachment_id, p.mirrored, h.distance / visual.scale.x)));
    let limb = raycast_limbs(&bp_comp.blueprint, &pose, local_origin, ray_dir, None).and_then(|(distance, p)| {
        if let HoverSnapTarget::Limb { parent_attachment_id, parent_mirrored, segment_index, t, .. } = p {
            // A bulky mitten may occlude the elbow on its own chain. Use
            // the visible limb for depth, then the closest projected joint.
            let joint = joints::limb(&pose, parent_attachment_id, parent_mirrored)
                .and_then(|chain| handles.nearest(chain, cursor))
                .unwrap_or(segment_index as usize + usize::from(t >= 0.5));
            Some((parent_attachment_id, parent_mirrored, distance, joint))
        } else {
            None
        }
    });
    let mut selection = rigid
        .into_iter()
        .chain(limb.map(|(id, side, distance, _)| (id, side, distance)))
        .filter(|(_, _, d)| body_hit.is_none_or(|t| *d < t.distance + 0.003))
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(id, m, _)| (id, m));
    // Test occlusion before the tool filter. Clicking an ear in Body must
    // not lift the torso behind it. The same rule protects an accessory
    // obscured by a hand in Move.
    if let Some((id, _)) = selection {
        if bp_comp
            .blueprint
            .attachments
            .iter()
            .find(|a| a.id == id)
            .is_some_and(|a| !tools::pickable(state.tools.edit, a))
        {
            state.tools.help = Some("Choose Move to edit this accessory");
            if press {
                state.selected_node = None;
                state.selected_attachment = None;
            }
            return;
        }
    }
    if let Some(hit) = body_hit {
        if !imported && selection.is_none() {
            selection = shoulder_at(&bp_comp.blueprint, &pose, hit.position);
        }
        if selection.is_none() {
            if let BodyCore::SdfSpine { nodes, .. } = &bp_comp.blueprint.core {
                let index = usize::from(hit.spine_segment) + usize::from(hit.segment_t >= 0.5);
                state.hovered_node = nodes.get(index).map(|_| index);
            }
        }
    }
    if move_joint {
        if let Some((id, side, _, i)) = limb.filter(|&(id, side, _, _)| selection == Some((id, side))) {
            handles.interact((id, side, i), cursor, &mut state, &bp_comp.blueprint, press, ctrl);
            if press && i == 0 && !ctrl {
                *drag_start = Some(cursor);
            }
            return;
        }
    }
    state.hovered_attachment = selection.map(|(id, _)| id);
    state.hovered_mirrored = selection.is_some_and(|(_, mirrored)| mirrored);
    if state.hovered_attachment.is_some() && state.tools.edit == Tool::Rotate {
        state.tools.help = Some("Click a part • Drag a colored ring or click the 15° arrows");
    } else if let Some(id) = state.hovered_attachment {
        state.tools.help =
            Some(if bp_comp.blueprint.attachments.iter().any(|a| a.id == id && a.limb_chain.is_some()) {
                "Drag shoulder or hip to move • Drag joints to pose • Alt drag to copy"
            } else {
                "Drag to move • Rotate with the curved arrows • More tools under the spark"
            });
    } else if state.hovered_node.is_some() {
        state.tools.help = Some(if body {
            "Drag the torso to lift • Wheel to size this section"
        } else if state.tools.edit == Tool::Move {
            "Click to shape • Drag to pull spine • Wheel to resize"
        } else {
            "Click this body section to edit its shape • Wheel to resize"
        });
    }
    if press {
        if state.hovered_attachment.is_none() && body_hit.is_some() {
            state.selected_node = state.hovered_node;
            state.selected_attachment = None;
            if body {
                state.tools.drag = Some(gizmo::Drag::lift(cursor, &bp_comp.blueprint, &visual, camera, cam_gtf));
            } else if state.tools.edit == Tool::Move {
                if let Some(index) = state.selected_node {
                    if let BodyCore::SdfSpine { nodes, .. } = &bp_comp.blueprint.core {
                        let point = Vec3::from_array(nodes[index].position);
                        let normal = visual.rotation.inverse() * cam_gtf.forward().as_vec3();
                        state.dragging_node = Some((index, point, normal));
                    }
                    state.tools.drag =
                        Some(gizmo::Drag::move_node(index, cursor, &bp_comp.blueprint, &visual, camera, cam_gtf));
                }
            }
            return;
        }
        if let Some(att_id) = state.hovered_attachment {
            state.selected_attachment = Some(att_id);
            state.selected_node = None;
            state.selected_mirrored = selection.is_some_and(|(_, mirrored)| mirrored);
            if ctrl && bp_comp.blueprint.attachments.iter().any(|a| a.id == att_id && a.limb_chain.is_some()) {
                state.tools.section = Some(topology::Section { id: att_id, index: 0, start: cursor });
                return;
            }
            if shift
                && modifier != Some(DragMode::Snap)
                && !alt
                && bp_comp.blueprint.attachments.iter().any(|a| {
                    a.id == att_id && a.limb_chain.is_none() && !matches!(a.anchor, AttachmentAnchor::LimbJoint { .. })
                })
            {
                state.tools.drag = Some(gizmo::Drag::free(
                    att_id,
                    state.selected_mirrored,
                    cursor,
                    &bp_comp.blueprint,
                    &visual,
                    camera,
                    cam_gtf,
                ));
                return;
            }
            if alt || matches!(state.tools.edit, Tool::Move | Tool::Body) {
                *drag_start = Some(cursor);
                state.dragging_attachment = Some(att_id);
                state.tools.copy_on_move = alt;
            }
        } else {
            state.selected_node = None;
            state.selected_attachment = None;
            state.selected_mirrored = false;
        }
    }
}

/// Raycast against all posed limb capsule segments so parts can snap directly onto arms/legs/tails!
fn raycast_limbs(
    bp: &CreatureBlueprint,
    pose: &ferracotta_core::SolvedCreaturePose,
    origin: Vec3,
    dir: Vec3,
    omit: Option<u32>,
) -> Option<(f32, HoverSnapTarget)> {
    let mut best: Option<(f32, HoverSnapTarget)> = None;
    for solved in &pose.limbs {
        if Some(solved.attachment_id) == omit {
            continue;
        }
        let Some(att) = bp.attachments.iter().find(|a| a.id == solved.attachment_id) else {
            continue;
        };
        let Some(chain) = &att.limb_chain else {
            continue;
        };
        let mean_s = (att.scale[0] + att.scale[1] + att.scale[2]) / 3.0;
        for (seg_idx, seg) in chain.segments.iter().enumerate() {
            if seg_idx + 1 >= solved.joints.len() {
                break;
            }
            let a = Vec3::from_array(solved.joints[seg_idx]);
            let b = Vec3::from_array(solved.joints[seg_idx + 1]);
            // Adaptive coverage avoids gaps even on stretched tentacles. Include the palm/sole.
            let steps = (a.distance(b) / (seg.start_radius.min(seg.end_radius) * mean_s).max(0.012))
                .ceil()
                .clamp(5., 96.) as u32;
            for step in 0..=steps {
                let st = step as f32 / steps as f32;
                let center = a.lerp(b, st);
                let mut r = math::lerp(seg.start_radius, seg.end_radius, st) * mean_s * 1.12;
                let mut center = center;
                if step == steps && seg_idx + 1 == chain.segments.len() && chain.end_effector != EndEffectorKind::Tip {
                    center += if att.role == ferracotta_core::PartRole::LocomotionLimb {
                        Vec3::new(0., -0.32, -0.76)
                    } else {
                        (b - a).normalize_or(Vec3::NEG_Y) * 1.22
                    } * r;
                    r *= 1.46;
                }
                if let Some(ray_t) = ray_sphere_distance(origin, dir, center, r.max(0.03)) {
                    let hit_p = origin + dir * ray_t;
                    let normal = (hit_p - center).normalize_or(Vec3::X);
                    if best.as_ref().is_none_or(|(bt, _)| ray_t < *bt) {
                        best = Some((
                            ray_t,
                            HoverSnapTarget::Limb {
                                parent_attachment_id: solved.attachment_id,
                                segment_index: seg_idx as u8,
                                t: st,
                                position: hit_p.to_array(),
                                normal: normal.to_array(),
                                parent_mirrored: solved.mirrored,
                            },
                        ));
                    }
                }
            }
        }
    }
    best
}

// Keep Control available for existing projects and accept Command on macOS.
fn shortcut(keys: &ButtonInput<KeyCode>) -> bool {
    keys.any_pressed([KeyCode::ControlLeft, KeyCode::ControlRight])
        || (cfg!(target_os = "macos") && keys.any_pressed([KeyCode::SuperLeft, KeyCode::SuperRight]))
}

fn handle_keyboard_shortcuts(
    keys: Res<ButtonInput<KeyCode>>,
    mut typing: MessageReader<bevy::input::keyboard::KeyboardInput>,
    mut state: ResMut<StudioState>,
    mut bank: ResMut<StudioFormBank>,
    mut history: ResMut<StudioHistory>,
    mut creature_q: Query<(&mut CreatureBlueprintComponent, &mut CreatureAnimationDriver), With<StudioCreatureRoot>>,
) {
    let Ok((mut bp_comp, mut driver)) = creature_q.single_mut() else {
        return;
    };

    use tools::FileAction;
    use KeyCode::*;
    use StudioAction as Action;
    let ctrl = shortcut(&keys);
    let shift = keys.any_pressed([ShiftLeft, ShiftRight]);
    let hit = |k| keys.just_pressed(k);
    let left = state.active_tab == StudioTab::Sculpt;
    if state.tools.rig.open && (state.tools.rig.field.is_some() || state.tools.rig.prompt.is_some()) {
        let mut done = None;
        for e in typing.read().filter(|e| e.state == bevy::input::ButtonState::Pressed) {
            match e.key_code {
                Escape => done = Some(rigging::Action::Cancel),
                Enter | NumpadEnter => done = Some(rigging::Action::Confirm),
                _ => {
                    if let Some(field) = &mut state.tools.rig.field {
                        field.key_bytes(e, ctrl, 160);
                    }
                }
            }
        }
        if let Some(a) = done {
            rigging::action(a, &mut state, &mut history, &mut bp_comp, &mut driver);
        }
        return;
    }
    if !state.tools.gallery || state.tools.import.is_some() {
        state.tools.rename = None;
    }
    if state.active_tab != StudioTab::Paint || state.tools.gallery {
        state.tools.kit.hex = None;
    }
    if let Some(field) = &mut state.tools.kit.hex {
        let mut done = None;
        for e in typing.read().filter(|e| e.state == bevy::input::ButtonState::Pressed) {
            match e.key_code {
                Escape => done = Some(false),
                Enter | NumpadEnter => done = Some(true),
                _ if done.is_none() => field.key(e, ctrl, 7),
                _ => {}
            }
        }
        if let Some(commit) = done {
            let rgb = palette::parse(&field.buffer);
            if !commit {
                state.tools.kit.hex = None;
            } else if let Some(rgb) = rgb {
                state.tools.kit.hex = None;
                paint_color(&mut state, &mut bp_comp, &mut history, rgb, true);
            } else {
                state.tools.notice = Some("Enter six hexadecimal digits".into());
            }
        }
        return;
    }
    if let Some(name) = &mut state.tools.rename {
        let mut done = None;
        for e in typing.read().filter(|e| e.state == bevy::input::ButtonState::Pressed) {
            match e.key_code {
                Escape => done = Some(false),
                Enter | NumpadEnter => done = Some(true),
                _ if done.is_none() => name.key_bytes(e, ctrl, 64),
                _ => {}
            }
        }
        if let Some(accept) = done {
            apply_studio_action(
                &Action::Tool(ToolCommand::EndName(accept)),
                &mut state,
                &mut bank,
                &mut history,
                &mut bp_comp,
                &mut driver,
            );
        }
        return;
    }
    typing.clear();
    if state.tools.import.is_some() || state.tools.gallery || state.tools.confirm_autogen {
        state.tools.quick_help = false;
    } else if hit(Escape) && state.tools.category_open {
        state.tools.category_open = false;
        return;
    } else if hit(F1) || (hit(Escape) && state.tools.quick_help) {
        state.tools.quick_help = !state.tools.quick_help;
        return;
    } else if state.tools.quick_help {
        return;
    } else if hit(Escape) && state.tools.dropper {
        state.tools.dropper = false;
        return;
    }
    let action = if state.tools.confirm_autogen {
        if hit(Escape) {
            Action::Tool(ToolCommand::CancelAutoGen)
        } else if hit(Enter) || hit(NumpadEnter) {
            Action::AutoGenAllForms
        } else {
            return;
        }
    } else if state.tools.import.is_some() {
        if hit(Escape) {
            Action::Tool(ToolCommand::CancelImport)
        } else if hit(KeyP) {
            Action::Tool(ToolCommand::File(FileAction::AsPart))
        } else if hit(Enter) || hit(NumpadEnter) {
            Action::Tool(ToolCommand::File(FileAction::AsCreature))
        } else {
            return;
        }
    } else if state.tools.gallery {
        if hit(F2) {
            Action::Tool(ToolCommand::Name)
        } else if hit(Escape) || hit(KeyG) {
            Action::Tool(ToolCommand::Gallery)
        } else {
            return;
        }
    } else if state.tools.shelf.game.is_some() && (hit(Enter) || hit(NumpadEnter)) {
        Action::Tool(ToolCommand::Finish(true))
    } else if ctrl {
        if hit(KeyY) || hit(KeyZ) && shift {
            Action::RedoEdit
        } else if hit(KeyZ) {
            Action::UndoEdit
        } else if hit(KeyS) {
            Action::Tool(ToolCommand::File(if shift { FileAction::Card } else { FileAction::Save }))
        } else if hit(KeyO) {
            Action::Tool(ToolCommand::File(FileAction::Open))
        } else if hit(KeyI) {
            Action::Tool(ToolCommand::File(FileAction::Blend))
        } else if hit(KeyE) {
            Action::Tool(ToolCommand::File(if shift { FileAction::Glb } else { FileAction::ExportBlend }))
        } else if hit(KeyP) && left {
            Action::Tool(ToolCommand::File(FileAction::SavePart(state.selected_attachment)))
        } else if hit(KeyD) && left {
            Action::DuplicateSelectedPart
        } else if hit(KeyF) && left {
            Action::Tool(ToolCommand::Flip)
        } else {
            return;
        }
    } else if hit(Escape) {
        if state.active_tab != StudioTab::Sculpt {
            Action::SwitchTab(StudioTab::Sculpt)
        } else {
            state.tools.edit = Tool::Move;
            state.tools.extras = false;
            state.selected_node = None;
            Action::SculptMode
        }
    } else if hit(Digit1) {
        Action::SwitchTab(StudioTab::Sculpt)
    } else if hit(Digit2) {
        Action::SwitchTab(StudioTab::Paint)
    } else if hit(Digit3) {
        Action::SwitchTab(StudioTab::TestDrive)
    } else if hit(KeyG) {
        Action::Tool(ToolCommand::Gallery)
    } else if hit(KeyF) {
        Action::Tool(ToolCommand::Frame)
    } else if hit(F12) {
        Action::Tool(ToolCommand::File(FileAction::Photo))
    } else if hit(Space) && state.active_tab == StudioTab::TestDrive {
        Action::Tool(ToolCommand::Jump)
    } else if hit(Space) || hit(KeyP) {
        Action::TogglePause
    } else if !left {
        if state.active_tab == StudioTab::Paint && (hit(BracketLeft) || hit(BracketRight)) {
            Action::Tool(ToolCommand::BrushSize(if hit(BracketLeft) { 0.82 } else { 1.22 }))
        } else {
            return;
        }
    } else if hit(Tab) || hit(KeyR) {
        let selected_body = state.selected_node.is_some()
            || bp_comp
                .blueprint
                .attachments
                .iter()
                .any(|a| state.selected_attachment == Some(a.id) && tools::body_part(a));
        let mode = if state.tools.edit != Tool::Rotate {
            Tool::Rotate
        } else if selected_body {
            Tool::Body
        } else {
            Tool::Move
        };
        Action::Tool(ToolCommand::Edit(mode))
    } else if hit(KeyS) {
        Action::Tool(ToolCommand::Edit(Tool::Size))
    } else if hit(KeyM) {
        Action::Tool(ToolCommand::Edit(Tool::Morph))
    } else if hit(KeyB) {
        Action::Tool(ToolCommand::Edit(if state.tools.edit == Tool::Body { Tool::Move } else { Tool::Body }))
    } else if hit(KeyX) && state.placing_part_id.is_none() && state.selected_attachment.is_some() {
        Action::CycleSelectedSymmetry
    } else if hit(BracketRight) || hit(Equal) || hit(BracketLeft) || hit(Minus) {
        let sign = if hit(BracketRight) || hit(Equal) { 1. } else { -1. };
        if state.selected_attachment.is_some() {
            Action::ScaleSelectedPart(sign * 0.12)
        } else {
            Action::InflateNode(sign * 0.025)
        }
    } else if hit(Insert) {
        Action::AddSpineNode
    } else if hit(Delete) || hit(Backspace) {
        if state.selected_attachment.is_some() {
            Action::DeleteSelectedPart
        } else if state.selected_node.is_some() {
            Action::RemoveSpineNode
        } else {
            return;
        }
    } else {
        return;
    };
    apply_studio_action(&action, &mut state, &mut bank, &mut history, &mut bp_comp, &mut driver);
}

fn draw_studio_gizmos(
    mut gizmos: Gizmos<game::Guides>,
    windows: Query<&Window>,
    cam_q: Query<(&Camera, &GlobalTransform), With<StudioCamera>>,
    state: Res<StudioState>,
    registry: Res<CreaturePartRegistry>,
    creature_q: Query<(&CreatureBlueprintComponent, &CreatureAnimationDriver), With<StudioCreatureRoot>>,
) {
    let Ok((bp_comp, driver)) = creature_q.single() else {
        return;
    };

    if state.tools.hidden || state.tools.gallery || state.tools.import.is_some() {
        return;
    }

    if state.active_tab != StudioTab::Sculpt {
        return;
    }

    if state.tools.rig.open {
        if let Ok((cam, view)) = cam_q.single() {
            rigging::draw(&state.tools.rig, &bp_comp.blueprint, driver, &mut gizmos, cam, view);
        }
        return;
    }
    let pose = solve_creature_pose(&bp_comp.blueprint, driver.activity, driver.time_sec, driver.speed, driver.ground_y);
    let mut visual = crate::runtime::visual_transform(driver, &pose);
    if let Some(drag) = &state.dragging_limb_joint {
        visual.translation.y = drag.height;
    }
    let world = |p| visual.transform_point(Vec3::from_array(p));
    let sdf = SpineSdf::from_blueprint(&bp_comp.blueprint);

    if state.placing_part_id.is_some() && state.hover_snap.is_some() {
        // The posed mesh itself is the target. Keep guides off its silhouette.
        return;
    }
    if let Ok((camera, view)) = cam_q.single() {
        let grips = scaling::grips(&state, &bp_comp.blueprint, &pose, &sdf, &visual, camera, view);
        let cursor = windows.single().ok().and_then(|w| state.cursor(w));
        scaling::draw(&grips, &mut gizmos, camera, view, cursor, state.scale_drag.as_ref());
        let handles = joints::Handles { camera, view, visual: &visual, pose: &pose };
        handles.draw(&state, &mut gizmos);
        if let Some(desc) = state.placing_part_id.as_ref().and_then(|id| state.tools.shelf.descriptor(&registry, id)) {
            handles.draw_sockets(&desc, &mut gizmos);
        }
        let overlay = gizmo::Overlay::new(&state, &bp_comp.blueprint, &pose, &sdf, &visual, camera, view);
        overlay.draw(&mut gizmos, camera, view, cursor, state.tools.drag.as_ref());
        if let (Some(section), Some(p)) = (state.tools.section, cursor) {
            if let (Some(a), Some(b)) = (gizmo::plane(camera, view, section.start), gizmo::plane(camera, view, p)) {
                gizmos.arrow(a, b, Color::srgb(1., 0.68, 0.14));
            }
        }
    }

    // Show the spine only when its handles are actionable.
    if state.tools.edit == Tool::Body || state.selected_node.is_some() {
        if let BodyCore::SdfSpine { nodes, .. } = &bp_comp.blueprint.core {
            for pair in nodes.windows(2) {
                let a = world(pair[0].position);
                let b = world(pair[1].position);
                gizmos.line(a, b, Color::srgba(0.95, 0.85, 0.42, 0.85));
            }
            for (i, node) in nodes.iter().enumerate() {
                let center = world(node.position);
                let color = if state.selected_node == Some(i) && state.selected_attachment.is_none() {
                    Color::srgb(1.0, 0.82, 0.20)
                } else if state.hovered_node == Some(i) {
                    Color::srgb(0.32, 0.92, 1.0)
                } else {
                    Color::srgba(0.85, 0.90, 0.96, 0.65)
                };
                gizmos.sphere(Isometry3d::from_translation(center), 0.042, color);
            }
        }
    }

    // Attached part handles.
    for att in &bp_comp.blueprint.attachments {
        if !tools::pickable(state.tools.edit, att) {
            continue;
        }
        // The posed chain has its own visible socket. Don't draw a second
        // anchor (on the undeformed surface) over the shoulder or hip.
        if att.limb_chain.is_some() && state.tools.edit == Tool::Body {
            continue;
        }
        let is_selected = state.selected_attachment == Some(att.id);
        let is_hovered = state.hovered_attachment == Some(att.id);
        if !is_selected && !is_hovered {
            continue;
        }
        let points: Vec<([f32; 3], [f32; 3], bool)> = resolve_attachment_points(&bp_comp.blueprint, &sdf, &pose, att)
            .into_iter()
            .map(|p| (p.position, p.normal, p.mirrored))
            .collect();

        for (pos, _, mirrored) in points {
            let wp = world(pos);
            if is_selected {
                let color = if mirrored { Color::srgba(0.30, 0.98, 0.76, 0.72) } else { Color::srgb(0.30, 0.98, 0.76) };
                gizmos.sphere(Isometry3d::from_translation(wp), 0.055, color);
            } else {
                gizmos.sphere(Isometry3d::from_translation(wp), 0.048, Color::srgb(0.45, 0.88, 1.0));
            }
        }
    }
}

fn ray_sphere_distance(origin: Vec3, dir: Vec3, center: Vec3, radius: f32) -> Option<f32> {
    let oc = origin - center;
    let b = oc.dot(dir);
    let c = oc.length_squared() - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t >= 0.0 {
        Some(t)
    } else {
        None
    }
}
