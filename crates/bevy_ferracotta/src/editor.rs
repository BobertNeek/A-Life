//! Visual creature editor. The only on-canvas text is contextual help.
//! All editing commands operate on the portable appearance document.

use std::{path::PathBuf, sync::Arc};

pub mod blender;
mod files;
mod framing;
mod icons;
mod theme;
pub use icons::{StudioIcons, ICON_NAMES};
pub use theme::{IconSet, StudioTheme};
mod library;
pub use library::{read as open_part, save_part, PartLibrary};
mod paint;
mod review;
pub use review::ImportReview;
mod scaling;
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
use crate::runtime::{CreatureAttachmentMesh, CreatureBodyMesh};
use ferracotta_core::BrushKind;
pub use files::{read as open_blueprint, write as save_blueprint};
use scaling::ScaleDrag;
pub use tools::Tool as StudioTool;
use tools::{Command as ToolCommand, Tool, Tools};

use bevy::{
    ecs::system::SystemParam,
    input::mouse::{MouseMotion, MouseWheel},
    prelude::*,
};
use ferracotta_core::{
    crossover_and_mutate, math, resolve_limb_joint_points, solve_creature_pose, AnimationActivity, AttachmentAnchor,
    BodyCore, BreedingConfig, CoatAppearance, CoatPattern, CreatureBlueprint, CreatureFormId, CreatureVariantSet,
    EndEffectorKind, ModularAttachment, SpineNode, SpineSdf, SurfaceTexture, SymmetryMode, STARTER_PART_CATEGORIES,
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
        let mut initial = self.initial_blueprint.clone();
        if initial.variants.is_none() {
            initial.auto_generate_variants();
        }
        let variants = initial.variants.take().expect("auto_generate_variants populates all forms");

        app.insert_resource(StudioFormBank {
            active_form: CreatureFormId::AdultFemale,
            female: initial,
            baby: *variants.baby,
            male: *variants.male,
            pregnant: *variants.pregnant,
            elder: *variants.elder,
        })
        .insert_resource(StudioState {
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
            selected_mirrored: false,
            placing_part_id: None,
            hover_snap: None,
            breed_counter: 1,
            status_message: "Drag to move | Mint = size | Red / gold / violet = width / height / depth | A = unpaired"
                .into(),
            save_path: self.save_path.clone(),
        })
        .insert_resource(StudioHistory::default())
        .insert_resource(StudioOrbitCamera::default())
        .init_resource::<files::Io>()
        .init_resource::<ImportReview>()
        .init_resource::<StudioTheme>()
        .init_resource::<StudioIcons>()
        .init_resource::<icons::Cache>()
        .init_resource::<ui::Hud>()
        .init_resource::<ui::StudioFonts>()
        .init_resource::<ui::Artwork>()
        .init_resource::<drive::Drive>()
        .add_systems(Startup, (stage::setup, drive::setup, ui::install_fonts))
        .add_systems(PreUpdate, stage::apply)
        .add_systems(
            PostUpdate,
            (stage::firelight, stage::contact::update).before(bevy::transform::TransformSystems::Propagate),
        )
        .add_systems(PostUpdate, framing::frame_subject.after(bevy::transform::TransformSystems::Propagate))
        .add_systems(
            Update,
            (
                ui::input.run_if(review::closed),
                files::update,
                (
                    handle_keyboard_shortcuts,
                    tools::advance,
                    drive::update,
                    paint::paint,
                    update_orbit_camera_and_wheel_sculpt,
                    handle_viewport_sculpt_and_snap,
                    draw_studio_gizmos,
                    ui::render,
                )
                    .chain()
                    .run_if(review::closed),
                review::update,
            )
                .chain(),
        );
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

    /// Re-synthesize Baby, Male, Pregnant, and Elder from the current base Female adult.
    pub fn regenerate_all_from_female(&mut self) {
        let mut base = self.female.clone();
        base.variants = None;
        self.baby = base.generate_form(CreatureFormId::Baby);
        self.male = base.generate_form(CreatureFormId::AdultMale);
        self.pregnant = base.generate_form(CreatureFormId::Pregnant);
        self.elder = base.generate_form(CreatureFormId::Elder);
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
    pub fn load_from_blueprint(&mut self, mut bp: CreatureBlueprint) {
        if bp.variants.is_none() {
            bp.auto_generate_variants();
        }
        let vars = bp.variants.take().expect("variants present");
        self.female = bp;
        self.baby = *vars.baby;
        self.male = *vars.male;
        self.pregnant = *vars.pregnant;
        self.elder = *vars.elder;
        self.active_form = CreatureFormId::AdultFemale;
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
        }
    }
}

#[derive(Debug, Clone)]
pub struct DraggingLimbJoint {
    pub attachment_id: u32,
    pub mirrored: bool,
    pub joint_index: usize, // 1 = knee/elbow pole, last = tip length stretch
    pub plane_point: Vec3,
    pub plane_normal: Vec3,
    pub initial_lengths: Vec<f32>,
    pub initial_reach: f32,
}

#[derive(Component)]
pub struct StudioCreatureRoot;

#[derive(Component)]
struct StudioCamera;

#[derive(Resource)]
pub struct StudioState {
    tools: Tools,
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
    selected_mirrored: bool,
    pub placing_part_id: Option<String>,
    pub hover_snap: Option<HoverSnapTarget>,
    pub breed_counter: u64,
    pub status_message: String,
    pub save_path: PathBuf,
}

impl StudioState {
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
        self.tools.edit = tool;
        if tool == StudioTool::Body {
            self.selected_attachment = None;
        }
    }
    /// Show the Sculptiary, including starter creatures, cards and both parent slots.
    pub fn open_sculptiary(&mut self, open: bool) {
        self.cancel_gesture();
        self.placing_part_id = None;
        self.tools.refresh_gallery = open;
        self.tools.gallery = open;
        self.tools.parent = None;
        self.tools.page = 0;
    }
    pub fn test_drive(&mut self, arena: bool, youngster: bool) {
        self.cancel_gesture();
        self.placing_part_id = None;
        self.active_tab = StudioTab::TestDrive;
        self.tools.gallery = false;
        self.tools.arena = arena;
        self.tools.companion = youngster;
    }
    pub fn frame_subject(&mut self) {
        self.tools.frame = true;
    }
    pub fn show_controls(&mut self, visible: bool) {
        self.tools.hidden = !visible;
    }
    fn cancel_gesture(&mut self) {
        self.dragging_node = None;
        self.dragging_limb_joint = None;
        self.dragging_attachment = None;
        self.scale_drag = None;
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
}
struct Edit {
    forms: Option<Arc<StudioFormBank>>,
    current: CreatureBlueprint,
}
impl StudioHistory {
    fn sync(&mut self, bank: &StudioFormBank) {
        if self.context.as_deref() != Some(bank) {
            self.context = Some(Arc::new(bank.clone()));
        }
    }
    pub fn push(&mut self, snapshot: CreatureBlueprint) {
        if self.undo_stack.last().is_some_and(|last| last.forms == self.context && last.current == snapshot) {
            return;
        }
        if self.undo_stack.len() >= 64 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(Edit { forms: self.context.clone(), current: snapshot });
        self.redo_stack.clear();
    }
    pub fn undo(&mut self, current: CreatureBlueprint) -> Option<CreatureBlueprint> {
        let prev = self.undo_stack.pop()?;
        self.redo_stack.push(Edit { forms: self.context.take(), current });
        self.context = prev.forms;
        Some(prev.current)
    }
    pub fn redo(&mut self, current: CreatureBlueprint) -> Option<CreatureBlueprint> {
        let next = self.redo_stack.pop()?;
        self.undo_stack.push(Edit { forms: self.context.take(), current });
        self.context = next.forms;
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

fn paint_color(state: &StudioState, bp: &mut CreatureBlueprintComponent, rgb: [u8; 3]) {
    if state.tools.part_paint {
        if let Some(part) = bp.blueprint.attachments.iter_mut().find(|a| Some(a.id) == state.selected_attachment) {
            part.design.pigment = Some(rgb);
            bp.mark_dirty();
        }
        return;
    }
    match state.paint_channel {
        PaintChannel::Primary => bp.blueprint.coat.primary_rgb = rgb,
        PaintChannel::Secondary => bp.blueprint.coat.secondary_rgb = rgb,
        PaintChannel::Accent => bp.blueprint.coat.accent_rgb = rgb,
        PaintChannel::Iris => bp.blueprint.coat.iris_rgb = rgb,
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
    );
    if is_mutating {
        history.push(bp_comp.blueprint.clone());
    }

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
            state.breed_counter += 1;
            let mutated = crossover_and_mutate(
                &bp_comp.blueprint,
                &bp_comp.blueprint,
                0xA11F_4040 ^ state.breed_counter.wrapping_mul(0x9E37_79B9),
                BreedingConfig { mutation_rate: 0.45, max_mutation_delta: 0.16, discrete_mutation_rate: 0.18 },
            );
            bp_comp.blueprint = mutated;
            bp_comp.mark_dirty();
            state.selected_attachment = None;
            state.status_message = "Applied random biological mutation (Ctrl+Z to undo)".into();
        }
        StudioAction::SelectPartCategory(cat) => {
            state.tools.parts_page = 0;
            state.active_part_category = cat.clone();
            state.tools.shelf.filter = None;
            state.tools.shelf.tiles.clear();
            state.tools.shelf.refresh = true;
            state.placing_part_id = None;
            state.status_message = format!("Browsing '{cat}' parts — click any part, then click body/limb to snap");
        }
        StudioAction::SwitchTab(tab) => {
            state.active_tab = *tab;
            state.tools.gallery = false;
            state.tools.extras = false;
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
                StudioTab::Sculpt => {
                    "Drag to move | Mint = size | Blue = joint thickness | Orange = bend or length".into()
                }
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
            // Save edits to current form; if currently on Female use it as base, otherwise regenerate from stored Female.
            bank.store_current(&bp_comp.blueprint);
            bank.regenerate_all_from_female();
            bp_comp.blueprint = bank.get_form(bank.active_form);
            bp_comp.mark_dirty();
            state.status_message =
                "Auto-generated Baby, Male, Pregnant & Elder from base Female! Click any form above to edit it.".into();
        }
        StudioAction::SculptMode => {
            state.placing_part_id = None;
            state.selected_attachment = None;
            state.status_message = "Sculpt mode: drag spine nodes, attached parts, or limb joints".into();
        }
        StudioAction::SelectPart(part_id) => {
            state.active_tab = StudioTab::Sculpt;
            state.tools.edit = Tool::Move;
            state.placing_part_id = Some(part_id.clone());
            state.selected_attachment = None;
            state.status_message = format!(
                "Place '{part_id}' on the body. Accessories also snap to limbs. Hold A for one side. Right-click cancels."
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
                    for (angle, delta) in att.rotation_xyz.iter_mut().zip(rot_delta) {
                        *angle = (*angle + delta).clamp(-std::f32::consts::PI, std::f32::consts::PI);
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
                        chain.pole_dir[2] = -chain.pole_dir[2];
                        if chain.pole_dir[2].abs() < 0.1 {
                            chain.pole_dir[2] = 1.0;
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
                bp_comp.blueprint.coat = theme.coat;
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
                return;
            }
            bp_comp.blueprint.coat.surface = *surface;
            if matches!(surface, SurfaceTexture::Fur | SurfaceTexture::Woolly | SurfaceTexture::Feathery)
                && bp_comp.blueprint.coat.fur_fluff < 0.25
            {
                bp_comp.blueprint.coat.fur_fluff = 0.68;
            }
            bp_comp.mark_dirty();
            state.status_message = format!("Surface texture -> {}", surface.label());
        }
        StudioAction::SetPattern(pattern) => {
            bp_comp.blueprint.coat.pattern = *pattern;
            bp_comp.mark_dirty();
            state.status_message = format!("Coat pattern -> {}", pattern.label());
        }
        StudioAction::SelectPaintChannel(channel) => {
            state.paint_channel = *channel;
            state.tools.paint = match channel {
                PaintChannel::Primary => bp_comp.blueprint.coat.primary_rgb,
                PaintChannel::Secondary => bp_comp.blueprint.coat.secondary_rgb,
                PaintChannel::Accent => bp_comp.blueprint.coat.accent_rgb,
                PaintChannel::Iris => bp_comp.blueprint.coat.iris_rgb,
            };
            state.status_message = format!("Painting {} color — click any swatch below", channel.label());
        }
        StudioAction::PickSwatch(rgb) => {
            state.tools.paint = *rgb;
            paint_color(state, bp_comp, *rgb);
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
            driver.activity = *activity;
            driver.speed = *speed;
            driver.paused = false;
            state.status_message = format!("Test Drive -> {:?} (speed {:.2})", activity, speed);
        }
        StudioAction::ToggleTurntableSpin => {
            driver.turntable_spin_rad_per_sec = if driver.turntable_spin_rad_per_sec.abs() > 0.01 { 0.0 } else { 0.65 };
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

#[derive(SystemParam)]
struct SculptPicking<'w, 's> {
    mesh_cast: MeshRayCast<'w, 's>,
    parts: Query<'w, 's, &'static CreatureAttachmentMesh>,
    bodies: Query<'w, 's, (), With<CreatureBodyMesh>>,
}

fn update_orbit_camera_and_wheel_sculpt(
    ViewportControls { mut history, mouse_buttons, keys, windows, mut state }: ViewportControls,
    mut motion: MessageReader<MouseMotion>,
    mut wheel: MessageReader<MouseWheel>,
    mut orbit: ResMut<StudioOrbitCamera>,
    mut cam_q: Query<&mut Transform, With<StudioCamera>>,
    mut creature_q: Query<&mut CreatureBlueprintComponent, With<StudioCreatureRoot>>,
) {
    if windows.single().is_err() {
        return;
    }
    let over_ui = state.tools.over_ui || state.tools.import.is_some();

    let mut delta = Vec2::ZERO;
    for ev in motion.read() {
        delta += ev.delta;
    }
    let mut scroll = 0.0f32;
    for ev in wheel.read() {
        scroll += ev.y;
    }

    let orbiting = mouse_buttons.pressed(MouseButton::Right);
    if orbiting && !over_ui {
        orbit.yaw -= delta.x * 0.008;
        orbit.pitch = (orbit.pitch + delta.y * 0.007).clamp(-0.65, 1.25);
    }

    if mouse_buttons.pressed(MouseButton::Middle) && !over_ui {
        let right = Vec3::new(orbit.yaw.cos(), 0.0, -orbit.yaw.sin());
        let dist = orbit.distance;
        orbit.target -= right * delta.x * 0.003 * dist;
        orbit.target.y = (orbit.target.y + delta.y * 0.003 * dist).clamp(-0.2, 2.0);
    }

    if scroll.abs() > 1.0e-4 && !over_ui {
        let mut consumed_by_sculpt = false;
        if state.active_tab == StudioTab::Sculpt
            && state.placing_part_id.is_none()
            && !keys.any_pressed([KeyCode::ControlLeft, KeyCode::ControlRight])
        {
            if let Ok(mut bp_comp) = creature_q.single_mut() {
                if state.hovered_attachment.is_some() || state.hovered_node.is_some() {
                    history.push(bp_comp.blueprint.clone());
                }
                if let Some(att_id) = state.hovered_attachment {
                    if let Some(att) = bp_comp.blueprint.attachments.iter_mut().find(|a| a.id == att_id) {
                        let step = scroll.signum() * 0.08;
                        for axis in &mut att.scale {
                            *axis = (*axis + step).clamp(0.25, 3.5);
                        }
                        let s = att.scale[0];
                        let name = att.part_id.clone();
                        state.selected_attachment = Some(att_id);
                        bp_comp.mark_dirty();
                        state.status_message = format!("Scroll-scaled '{name}' -> {s:.2}x");
                        consumed_by_sculpt = true;
                    }
                } else if let Some(node_idx) = state.hovered_node {
                    if let BodyCore::SdfSpine { nodes, .. } = &mut bp_comp.blueprint.core {
                        if let Some(node) = nodes.get_mut(node_idx) {
                            node.radius = (node.radius + scroll.signum() * 0.022).clamp(0.05, 0.80);
                            let r = node.radius;
                            state.selected_node = Some(node_idx);
                            bp_comp.mark_dirty();
                            state.status_message = format!("Scroll-inflated spine node {node_idx} -> {r:.2} m");
                            consumed_by_sculpt = true;
                        }
                    }
                }
            }
        }
        if !consumed_by_sculpt {
            orbit.distance = (orbit.distance * (1.0 - scroll * 0.1)).clamp(1.1, framing::MAX_DISTANCE);
        }
    }

    if let (Ok(mut tf), Ok(window)) = (cam_q.single_mut(), windows.single()) {
        // The catalog and the tool strip have different widths. Center the
        // animal in the unobstructed viewport, even after rotating the orbit.
        let right = Vec3::new(orbit.yaw.cos(), 0., -orbit.yaw.sin());
        let pixels = if state.tools.hidden {
            0.
        } else if state.tools.extras || state.active_tab == StudioTab::Paint || state.tools.edit == Tool::Body {
            62.
        } else {
            96.
        };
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
    grab_offset: Vec3,
}

fn handle_viewport_sculpt_and_snap(
    mut gesture: Local<SculptDrag>,
    SculptPicking { mut mesh_cast, parts, bodies }: SculptPicking,
    ViewportControls { mut history, mouse_buttons, keys, windows, mut state }: ViewportControls,
    cam_q: Query<(&Camera, &GlobalTransform), With<StudioCamera>>,
    registry: Res<CreaturePartRegistry>,
    mut creature_q: Query<(&mut CreatureBlueprintComponent, &CreatureAnimationDriver), With<StudioCreatureRoot>>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let Ok((camera, cam_gtf)) = cam_q.single() else {
        return;
    };
    let Ok((mut bp_comp, driver)) = creature_q.single_mut() else {
        return;
    };

    let SculptDrag { drag_start, last_contact, grab_offset } = &mut *gesture;
    let press = mouse_buttons.just_pressed(MouseButton::Left);
    let held = mouse_buttons.pressed(MouseButton::Left);
    if !held && !mouse_buttons.just_released(MouseButton::Left) || press {
        *last_contact = None;
    }
    let released = mouse_buttons.just_released(MouseButton::Left);
    let alt = keys.any_pressed([KeyCode::AltLeft, KeyCode::AltRight]);
    let ctrl = keys.any_pressed([KeyCode::ControlLeft, KeyCode::ControlRight]);
    let shift = keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    state.tools.help = None;
    state.tools.trash = false;
    if state.active_tab != StudioTab::Sculpt
        || state.tools.gallery
        || state.tools.import.is_some()
        || state.tools.hidden
    {
        state.cancel_gesture();
        state.hovered_attachment = None;
        state.hovered_node = None;
        return;
    }
    let Some(cursor) = window.cursor_position() else {
        if !held {
            state.cancel_gesture();
        }
        return;
    };
    if let Some(mut drag) = state.tools.drag.take() {
        if held || released {
            if let Err(e) = drag.update(cursor, shift, &mut bp_comp, &mut history) {
                state.tools.notice = Some(e.into());
                return;
            }
        }
        if held {
            state.tools.drag = Some(drag);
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
    let over_catalog = (16. * ui_scale..=292. * ui_scale).contains(&cursor.x)
        && (cursor.y - window.height() * 0.5).abs() < 264. * ui_scale;
    if let Some(id) = state.dragging_attachment {
        let moved = drag_start.is_none_or(|p| cursor.distance_squared(p) > 36.);
        if over_catalog && moved && !state.tools.copy_on_move {
            state.tools.trash = true;
            if released {
                if drag_start.is_some() {
                    history.push(bp_comp.blueprint.clone());
                }
                topology::delete(&mut bp_comp.blueprint, id);
                bp_comp.mark_dirty();
                state.selected_attachment = None;
                state.cancel_gesture();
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
    let cam_fwd = inverse_rot * cam_gtf.forward().as_vec3();

    if mouse_buttons.just_pressed(MouseButton::Right) && state.placing_part_id.is_some() {
        state.placing_part_id = None;
        state.hover_snap = None;
        state.status_message = "Returned to Spine & Part Sculpt mode".into();
        return;
    }

    let sdf = SpineSdf::from_blueprint(&bp_comp.blueprint);

    // The fitted spine is an editing cage, not the silhouette of the source.
    // Pick the converted triangles (including recesses and protrusions).
    let imported = bp_comp.blueprint.design.source.is_some();
    let converted = if imported {
        let body_filter = |e| {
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
    let body_hit = if imported { converted } else { sdf.raycast(local_origin.to_array(), ray_dir.to_array(), 12.) };
    let pick_surface = |allow_limb: bool, omit: Option<u32>| {
        let torso = if imported || (allow_limb && omit.is_none()) {
            body_hit
        } else {
            SpineSdf::from_blueprint_spine_only(&bp_comp.blueprint).raycast(
                local_origin.to_array(),
                ray_dir.to_array(),
                12.,
            )
        };
        if allow_limb {
            if let Some((distance, hit)) = raycast_limbs(&bp_comp.blueprint, &pose, local_origin, ray_dir, omit) {
                if torso.is_none_or(|t| distance < t.distance) {
                    return Some(hit);
                }
            }
        }
        torso.map(|t| if imported { HoverSnapTarget::Converted(t) } else { HoverSnapTarget::Torso(t) })
    };
    if let Some(section) = state.tools.section {
        let chosen = pick_surface(true, Some(section.id));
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
        let mut chosen = pick_surface(desc.default_limb_chain.is_none() || topology::tip_for(&desc).is_some(), None);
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
                    chosen = pick_surface(false, None);
                }
            }
        }
        state.hover_snap = chosen.clone();
        if press || palette_drop {
            if let Some(snap) = chosen {
                let symmetry = if keys.pressed(KeyCode::KeyA) || !state.tools.pair {
                    SymmetryMode::Single
                } else {
                    desc.default_symmetry
                };
                let mut anchor = snap.anchor(&sdf, desc.default_embed_depth);
                let left = symmetry == SymmetryMode::BilateralX
                    && match &anchor {
                        AttachmentAnchor::SdfSurface { radial_dir, .. } => radial_dir[0] < 0.,
                        AttachmentAnchor::Cage { offset, .. } => offset[0] < 0.,
                        _ => false,
                    };
                if left {
                    topology::mirror(&mut anchor);
                }
                let recipe = state.tools.shelf.item(&part_id).map(|p| p.part.clone());
                match topology::commit(&mut bp_comp, &mut history, |bp| {
                    topology::place(bp, &desc, recipe.as_ref(), anchor, symmetry)
                }) {
                    Ok(id) => {
                        if recipe.is_none() {
                            library::remember_item(&mut state, ferracotta_core::PartBlueprint::from_descriptor(&desc));
                            if bp_comp.blueprint.attachments.iter().any(|a| a.id == id && a.part_id != desc.id) {
                                library::remember(&mut state, &bp_comp.blueprint, id);
                            }
                        }
                        state.selected_attachment = Some(id);
                        state.selected_mirrored = left;
                        state.selected_node = None;
                        state.placing_part_id = None;
                    }
                    Err(e) => state.tools.notice = Some(e.into()),
                }
            } else if palette_drop {
                state.placing_part_id = None;
            }
        }
        return;
    }
    state.hover_snap = None;

    if let Some(id) = state.dragging_attachment.filter(|_| !state.tools.copy_on_move) {
        let is_limb = bp_comp.blueprint.attachments.iter().any(|a| a.id == id && a.limb_chain.is_some());
        if pick_surface(!is_limb, None).is_some() {
            *last_contact = Some(cursor);
        } else if last_contact.or(*drag_start).is_some_and(|p| p.distance(cursor) > 112. * ui_scale.max(0.68)) {
            // A deliberate pull clear of the model. Near misses keep the
            // last socket. HUD drops are handled separately above.
            state.tools.trash = true;
            if released {
                if drag_start.is_some() {
                    history.push(bp_comp.blueprint.clone());
                }
                topology::delete(&mut bp_comp.blueprint, id);
                bp_comp.mark_dirty();
                state.selected_attachment = None;
                state.cancel_gesture();
            }
            return;
        }
    }
    if !held {
        state.dragging_node = None;
        state.dragging_attachment = None;
        state.dragging_limb_joint = None;
        state.tools.copy_on_move = false;
    }

    if state.dragging_node.is_some() || state.dragging_attachment.is_some() || state.dragging_limb_joint.is_some() {
        if let Some(start) = *drag_start {
            if cursor.distance_squared(start) < 9. {
                return;
            }
            let unpair = keys.pressed(KeyCode::KeyA)
                && !state.tools.copy_on_move
                && bp_comp
                    .blueprint
                    .attachments
                    .iter()
                    .any(|a| Some(a.id) == state.dragging_attachment && a.symmetry == SymmetryMode::BilateralX);
            if let Some(id) = state.dragging_attachment.filter(|_| state.tools.copy_on_move || unpair) {
                let original = bp_comp.blueprint.attachments.iter().find(|a| a.id == id);
                let grip = pick_surface(original.is_some_and(|a| a.limb_chain.is_none()), None);
                let embed = original.map_or(0.02, |a| match a.anchor {
                    AttachmentAnchor::SdfSurface { embed_depth, .. } => embed_depth,
                    _ => 0.02,
                });
                match topology::commit(&mut bp_comp, &mut history, |bp| {
                    let copy = if unpair {
                        topology::unpair(bp, id, state.selected_mirrored)?
                    } else {
                        topology::duplicate(bp, id, false)?
                    };
                    if let Some(snap) = grip {
                        let a = bp.attachments.iter_mut().find(|a| a.id == copy).unwrap();
                        a.anchor = snap.anchor(&sdf, embed);
                        if a.symmetry == SymmetryMode::BilateralX && state.selected_mirrored {
                            topology::mirror(&mut a.anchor);
                        }
                    }
                    Ok(copy)
                }) {
                    Ok(copy) => {
                        library::remember(&mut state, &bp_comp.blueprint, copy);
                        state.selected_attachment = Some(copy);
                        state.dragging_attachment = Some(copy);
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
            history.push(bp_comp.blueprint.clone());
            *drag_start = None;
        }
    }

    // 2. Direct 3D dragging of a limb's elbow/knee joint (steers pole_dir) or tip (stretches length)!
    if let Some(drag) = &state.dragging_limb_joint {
        let denom = ray_dir.dot(drag.plane_normal);
        if denom.abs() > 1.0e-5 {
            let t = (drag.plane_point - local_origin).dot(drag.plane_normal) / denom;
            if t > 0.0 {
                let hit_pos = local_origin + ray_dir * t + *grab_offset;
                if let Some(solved) =
                    pose.limbs.iter().find(|l| l.attachment_id == drag.attachment_id && l.mirrored == drag.mirrored)
                {
                    if let Some(att) = bp_comp.blueprint.attachments.iter_mut().find(|a| a.id == drag.attachment_id) {
                        if let Some(chain) = &mut att.limb_chain {
                            let root = Vec3::from_array(solved.joints[0]);
                            if drag.joint_index == 1 && solved.joints.len() >= 3 {
                                let tip = Vec3::from_array(*solved.joints.last().unwrap());
                                let mid_axis = (root + tip) * 0.5;
                                let mut pole = (hit_pos - mid_axis).normalize_or(Vec3::NEG_Z);
                                if drag.mirrored {
                                    pole.x = -pole.x;
                                }
                                chain.pole_dir = pole.to_array();
                                bp_comp.mark_dirty();
                            } else {
                                // Work relative to the posed reach at mouse-down. The
                                // chain may already be bent and scaled by the user.
                                let ratio = (hit_pos - root).length() / drag.initial_reach;
                                for (seg, initial) in chain.segments.iter_mut().zip(&drag.initial_lengths) {
                                    seg.length = (initial * ratio).clamp(0.05, 1.5);
                                }
                                bp_comp.mark_dirty();
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // 3. Active drag of an attached part: slide across torso OR across a limb!
    if let Some(att_id) = state.dragging_attachment {
        let is_limb_itself =
            bp_comp.blueprint.attachments.iter().find(|a| a.id == att_id).is_some_and(|a| a.limb_chain.is_some());
        let welded = bp_comp
            .blueprint
            .attachments
            .iter()
            .any(|a| a.id == att_id && bp_comp.blueprint.design.region(a).is_some());
        if let Some(snap) = pick_surface(!is_limb_itself && !welded, None) {
            if let Some(att) = bp_comp.blueprint.attachments.iter_mut().find(|a| a.id == att_id) {
                let embed = match att.anchor {
                    AttachmentAnchor::SdfSurface { embed_depth, .. } => embed_depth,
                    _ => registry.catalog.get(&att.part_id).map_or(0.03, |d| d.default_embed_depth),
                };
                let mut anchor = snap.anchor(&sdf, embed);
                if att.design.source.is_some() || welded {
                    if let AttachmentAnchor::Cage { normal, .. } = &mut anchor {
                        *normal = [0., 0., 1.];
                    }
                }
                if att.symmetry == SymmetryMode::BilateralX && state.selected_mirrored {
                    topology::mirror(&mut anchor);
                }
                att.anchor = anchor;
                bp_comp.mark_dirty();
            }
        }
        return;
    }

    // 4. Active drag of a spine vertebra node.
    if let Some((drag_idx, plane_pt, plane_normal)) = state.dragging_node {
        let denom = ray_dir.dot(plane_normal);
        if denom.abs() > 1.0e-5 {
            let t = (plane_pt - local_origin).dot(plane_normal) / denom;
            if t > 0.0 {
                let mut hit_pos = local_origin + ray_dir * t + *grab_offset;
                if !keys.pressed(KeyCode::ShiftLeft) && !keys.pressed(KeyCode::ShiftRight) {
                    hit_pos.x = 0.0;
                }
                hit_pos = hit_pos.clamp(Vec3::new(-2.0, 0.06, -2.5), Vec3::new(2.0, 2.5, 2.5));
                if let BodyCore::SdfSpine { nodes, .. } = &mut bp_comp.blueprint.core {
                    if let Some(node) = nodes.get_mut(drag_idx) {
                        node.position = hit_pos.to_array();
                        bp_comp.mark_dirty();
                    }
                }
            }
        }
        return;
    }

    if !held || press {
        let overlay = gizmo::Overlay::new(&state, &bp_comp.blueprint, &pose, &sdf, &visual, camera, cam_gtf);
        if overlay.capture(cursor, &mut state, press, &bp_comp.blueprint, &visual, (camera, cam_gtf)) {
            state.hovered_attachment = None;
            state.hovered_node = None;
            return;
        }
    }

    // Sizing controls are screen-space overlays, so they take precedence over geometry.
    if !mouse_buttons.pressed(MouseButton::Left) || mouse_buttons.just_pressed(MouseButton::Left) {
        let grips = scaling::grips(&state, &bp_comp.blueprint, &pose, &sdf, &visual, camera, cam_gtf);
        if let Some(grip) = scaling::hit(&grips, cursor) {
            state.hovered_node = None;
            state.hovered_attachment = None;
            state.tools.help = Some(grip.label());
            if press && !alt {
                state.scale_drag = Some(ScaleDrag::begin(grip, cursor, &bp_comp.blueprint));
            }
            return;
        }
    }

    // Project the exact orange rings used by the overlay. Large arms and thick
    // coats cannot hide the grip, and the opposite arm won't intercept a drag.
    if press && !alt {
        let grips = scaling::grips(&state, &bp_comp.blueprint, &pose, &sdf, &visual, camera, cam_gtf);
        if let (Some(id), Some(ji)) = (state.selected_attachment, scaling::joint_hit(&grips, cursor)) {
            let Some(solved) = pose
                .limbs
                .iter()
                .filter(|l| l.attachment_id == id)
                .min_by_key(|l| l.mirrored != state.selected_mirrored)
            else {
                return;
            };
            let Some(chain) =
                bp_comp.blueprint.attachments.iter().find(|a| a.id == id).and_then(|a| a.limb_chain.as_ref())
            else {
                return;
            };
            if ctrl {
                state.tools.section = Some(topology::Section { id, index: ji, start: cursor });
                return;
            }
            let center = Vec3::from_array(solved.joints[ji]);
            let root = Vec3::from_array(solved.joints[0]);
            *drag_start = Some(cursor);
            *grab_offset =
                center - local_origin - ray_dir * ((center - local_origin).dot(cam_fwd) / ray_dir.dot(cam_fwd));
            state.dragging_limb_joint = Some(DraggingLimbJoint {
                attachment_id: id,
                mirrored: solved.mirrored,
                joint_index: ji,
                plane_point: center,
                plane_normal: -cam_fwd,
                initial_lengths: chain.segments.iter().map(|s| s.length).collect(),
                initial_reach: center.distance(root).max(0.001),
            });
            state.status_message = if ji == 1 && solved.joints.len() > 2 {
                "Drag to bend the elbow or knee".into()
            } else {
                "Drag to lengthen or shorten the limb".into()
            };
            return;
        }
    }

    // GPU-skinned limbs have static CPU vertex buffers. Intersect the posed
    // chain instead, so animated hands cannot leave an invisible hit target.
    let filter = |e| {
        parts.get(e).is_ok_and(|p| {
            bp_comp
                .blueprint
                .attachments
                .iter()
                .find(|a| a.id == p.attachment_id)
                .is_some_and(|a| a.limb_chain.is_none())
        })
    };
    let rigid = mesh_cast
        .cast_ray(ray, &MeshRayCastSettings::default().with_filter(&filter))
        .first()
        .and_then(|(e, h)| parts.get(*e).ok().map(|p| (p.attachment_id, p.mirrored, h.distance / visual.scale.x)));
    let limb = raycast_limbs(&bp_comp.blueprint, &pose, local_origin, ray_dir, None).and_then(|(distance, p)| {
        if let HoverSnapTarget::Limb { parent_attachment_id, parent_mirrored, .. } = p {
            Some((parent_attachment_id, parent_mirrored, distance))
        } else {
            None
        }
    });
    let mut selection = rigid
        .into_iter()
        .chain(limb)
        .filter(|(_, _, d)| body_hit.is_none_or(|t| *d < t.distance + 0.003))
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(id, m, _)| (id, m));
    state.hovered_node = None;
    if let Some(hit) = body_hit {
        if !imported && selection.is_none() {
            selection = shoulder_at(&bp_comp.blueprint, &pose, hit.position);
        }
        if state.tools.edit == Tool::Body {
            selection = None;
        }
        if selection.is_none() {
            if let BodyCore::SdfSpine { nodes, .. } = &bp_comp.blueprint.core {
                let index = usize::from(hit.spine_segment) + usize::from(hit.segment_t >= 0.5);
                state.hovered_node = nodes.get(index).map(|_| index);
            }
        }
    }
    state.hovered_attachment = selection.map(|(id, _)| id);
    if let Some(id) = state.hovered_attachment {
        state.tools.help =
            Some(if bp_comp.blueprint.attachments.iter().any(|a| a.id == id && a.limb_chain.is_some()) {
                "Drag the shoulder • Ctrl drag a joint to split or join • Alt drag to copy"
            } else {
                "Drag to place • Shift drag freely • Alt drag to copy • Tab to rotate"
            });
    } else if state.hovered_node.is_some() {
        state.tools.help = Some(if state.tools.edit == Tool::Body {
            "Drag here to lift the whole torso"
        } else {
            "Drag to sculpt • Wheel to resize • B for the spine"
        });
    }
    if press {
        if state.tools.edit == Tool::Body && body_hit.is_some() {
            state.tools.drag = Some(gizmo::Drag::lift(cursor, &bp_comp.blueprint, &visual, camera, cam_gtf));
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
                && !alt
                && bp_comp.blueprint.attachments.iter().any(|a| {
                    a.id == att_id && a.limb_chain.is_none() && !matches!(a.anchor, AttachmentAnchor::LimbJoint { .. })
                })
            {
                state.tools.drag =
                    Some(gizmo::Drag::free(att_id, cursor, &bp_comp.blueprint, &visual, camera, cam_gtf));
                return;
            }
            if alt || state.tools.edit == Tool::Move {
                *drag_start = Some(cursor);
                state.dragging_attachment = Some(att_id);
                state.tools.copy_on_move = alt;
            }
        } else if let Some(idx) = state.hovered_node {
            state.selected_node = Some(idx);
            state.selected_attachment = None;
            if state.tools.edit != Tool::Move {
                return;
            }
            if let BodyCore::SdfSpine { nodes, .. } = &bp_comp.blueprint.core {
                let node_pos = Vec3::from_array(nodes[idx].position);
                let plane_normal = if !keys.pressed(KeyCode::ShiftLeft) && !keys.pressed(KeyCode::ShiftRight) {
                    if cam_fwd.x.abs() > 0.25 {
                        Vec3::X
                    } else {
                        -cam_fwd
                    }
                } else {
                    -cam_fwd
                };
                *drag_start = Some(cursor);
                let denom = ray_dir.dot(plane_normal);
                if denom.abs() > 1.0e-5 {
                    let t = (node_pos - local_origin).dot(plane_normal) / denom;
                    *grab_offset = node_pos - (local_origin + ray_dir * t);
                    state.dragging_node = Some((idx, node_pos, plane_normal));
                }
                state.status_message =
                    format!("Spine {idx}  |  Mint = size  |  Red / gold / violet = width / height / depth");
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

fn handle_keyboard_shortcuts(
    keys: Res<ButtonInput<KeyCode>>,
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
    let ctrl = keys.any_pressed([ControlLeft, ControlRight]);
    let shift = keys.any_pressed([ShiftLeft, ShiftRight]);
    let hit = |k| keys.just_pressed(k);
    let left = state.active_tab == StudioTab::Sculpt;
    let action = if state.tools.import.is_some() {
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
        if hit(Escape) || hit(KeyG) {
            Action::Tool(ToolCommand::Gallery)
        } else {
            return;
        }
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
        Action::Tool(ToolCommand::Edit(if state.tools.edit == Tool::Rotate { Tool::Move } else { Tool::Rotate }))
    } else if hit(KeyS) {
        Action::Tool(ToolCommand::Edit(Tool::Size))
    } else if hit(KeyM) {
        Action::Tool(ToolCommand::Edit(Tool::Morph))
    } else if hit(KeyB) {
        Action::Tool(ToolCommand::Edit(Tool::Body))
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
    mut gizmos: Gizmos,
    windows: Query<&Window>,
    cam_q: Query<(&Camera, &GlobalTransform), With<StudioCamera>>,
    keys: Res<ButtonInput<KeyCode>>,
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

    let pose = solve_creature_pose(&bp_comp.blueprint, driver.activity, driver.time_sec, driver.speed, driver.ground_y);
    let visual = crate::runtime::visual_transform(driver, &pose);
    let world = |p| visual.transform_point(Vec3::from_array(p));
    let sdf = SpineSdf::from_blueprint(&bp_comp.blueprint);

    if let Ok((camera, view)) = cam_q.single() {
        let grips = scaling::grips(&state, &bp_comp.blueprint, &pose, &sdf, &visual, camera, view);
        let cursor = windows.single().ok().and_then(Window::cursor_position);
        scaling::draw(&grips, &mut gizmos, camera, view, cursor, state.scale_drag.as_ref());
        let overlay = gizmo::Overlay::new(&state, &bp_comp.blueprint, &pose, &sdf, &visual, camera, view);
        overlay.draw(&mut gizmos, camera, view, cursor, state.tools.drag.as_ref());
        if let (Some(section), Some(p)) = (state.tools.section, cursor) {
            if let (Some(a), Some(b)) = (gizmo::plane(camera, view, section.start), gizmo::plane(camera, view, p)) {
                gizmos.arrow(a, b, Color::srgb(1., 0.68, 0.14));
            }
        }
    }

    // 1. Spine skeleton + vertebra handles.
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

    // 2. Attached part grab handles + interactive orange 3D limb-joint handles!
    for att in &bp_comp.blueprint.attachments {
        let is_selected = state.selected_attachment == Some(att.id);
        let is_hovered = state.hovered_attachment == Some(att.id);
        let points: Vec<([f32; 3], [f32; 3], bool)> = if matches!(att.anchor, AttachmentAnchor::LimbJoint { .. }) {
            resolve_limb_joint_points(&bp_comp.blueprint, &pose, &att.anchor, att.symmetry)
                .into_iter()
                .map(|p| (p.position, p.normal, p.mirrored))
                .collect()
        } else {
            sdf.resolve_anchor_scaled(&att.anchor, att.symmetry, att.scale)
                .into_iter()
                .map(|p| (p.position, p.normal, p.mirrored))
                .collect()
        };

        for (pos, normal, mirrored) in points {
            let wp = world(pos);
            let wn = visual.rotation * Vec3::from_array(normal).normalize_or(Vec3::Y);
            if is_selected {
                let color = if mirrored { Color::srgba(0.30, 0.98, 0.76, 0.72) } else { Color::srgb(0.30, 0.98, 0.76) };
                gizmos.sphere(Isometry3d::from_translation(wp), 0.055, color);
                gizmos.arrow(wp, wp + wn * 0.11, color);
            } else if is_hovered {
                gizmos.sphere(Isometry3d::from_translation(wp), 0.048, Color::srgb(0.45, 0.88, 1.0));
            } else {
                gizmos.sphere(Isometry3d::from_translation(wp), 0.022, Color::srgba(0.55, 0.85, 0.95, 0.35));
            }
        }
    }

    // 3. Live placement ghost on torso OR limb (respecting live A-key asymmetry!).
    if let (Some(part_id), Some(snap)) = (&state.placing_part_id, &state.hover_snap) {
        let asym = keys.pressed(KeyCode::KeyA) || !state.tools.pair;
        let sym = if asym {
            SymmetryMode::Single
        } else {
            state.tools.shelf.descriptor(&registry, part_id).map_or(SymmetryMode::BilateralX, |d| d.default_symmetry)
        };

        let draw_marker = |gizmos: &mut Gizmos, p: [f32; 3], n: [f32; 3], color: Color| {
            let wp = world(p);
            let wn = visual.rotation * Vec3::from_array(n).normalize_or(Vec3::Y);
            gizmos.sphere(Isometry3d::from_translation(wp), 0.038, color);
            gizmos.arrow(wp, wp + wn * 0.18, color);
        };

        if let Some(desc) = state.tools.shelf.descriptor(&registry, part_id) {
            let anchor = snap.clone().anchor(&sdf, desc.default_embed_depth);
            if matches!(anchor, AttachmentAnchor::LimbJoint { .. }) {
                for pt in resolve_limb_joint_points(&bp_comp.blueprint, &pose, &anchor, sym) {
                    draw_marker(&mut gizmos, pt.position, pt.normal, Color::srgb(0.98, 0.42, 0.92));
                }
            } else {
                for pt in sdf.resolve_anchor_scaled(&anchor, sym, desc.default_scale) {
                    draw_marker(&mut gizmos, pt.position, pt.normal, Color::srgb(0.25, 0.95, 0.72));
                }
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
