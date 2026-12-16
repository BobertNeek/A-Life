//! Interactive Spore-style 3D Creature Studio plugin for Bevy.
//!
//! Features:
//! - `1. SCULPT`: 3D spine gizmo dragging, hover-wheel vertebra inflation, seamless SDF
//!   limb-root blending, 66 premade parts across 11 quick-add categories that snap onto
//!   EITHER the spine OR live IK limbs (`LimbJoint`), direct 3D limb-joint dragging
//!   (elbow/knee bend & tip stretch), `A`-key asymmetry override, and a live Complexity Meter bar.
//! - `2. PAINT`: 10 1-click themes, 10 procedural PBR surface textures (plus 12-layer volumetric
//!   fur/woolly/feather shells in ~2 MB shared VRAM), 8 3D coat patterns, 4 color channels, and 18 swatches.
//! - `3. TEST`: Gizmo-free sandbox with 11 action/emote triggers, turntable spin, and Breed Mix.
//! - **1-Click Auto-Gen Forms**: Instantly generate and hand-edit `Baby`, `Female`, `Male`,
//!   `Pregnant`, and `Elder` variants, saved together in one blueprint JSON.

use std::path::PathBuf;

mod scaling;
use crate::runtime::{CreatureAttachmentMesh, CreatureBodyMesh};
use scaling::ScaleDrag;

use bevy::{
    input::mouse::{MouseMotion, MouseWheel},
    prelude::*,
};
use creature_forge_core::{
    analyze_morphology, crossover_and_mutate, math, resolve_limb_joint_points, solve_creature_pose, AnimationActivity,
    AttachmentAnchor, BodyCore, BreedingConfig, CoatAppearance, CoatPattern, CreatureBlueprint, CreatureFormId,
    CreatureVariantSet, EndEffectorKind, ModularAttachment, SpineNode, SpineSdf, SurfaceTexture, SymmetryMode,
    STARTER_PART_CATEGORIES,
};

use crate::runtime::{
    CreatureAnimationDriver, CreatureBlueprintComponent, CreaturePartRegistry, CreatureStatsFormatter,
};

/// Drop-in Bevy plugin adding a complete 3D Spore-style Creature Studio.
#[derive(Debug, Clone)]
pub struct CreatureForgeEditorPlugin {
    pub initial_blueprint: CreatureBlueprint,
    pub save_path: PathBuf,
}

impl Default for CreatureForgeEditorPlugin {
    fn default() -> Self {
        Self {
            initial_blueprint: CreatureBlueprint::preset_biped(),
            save_path: PathBuf::from("creature_blueprint.json"),
        }
    }
}

impl Plugin for CreatureForgeEditorPlugin {
    fn build(&self, app: &mut App) {
        let mut initial = self.initial_blueprint.clone();
        if initial.variants.is_none() {
            initial.auto_generate_variants();
        }
        let variants = initial.variants.take().expect("auto_generate_variants populates all forms");

        app.insert_resource(StudioFormBank {
            active_form: CreatureFormId::AdultFemale,
            female: initial.clone(),
            baby: *variants.baby,
            male: *variants.male,
            pregnant: *variants.pregnant,
            elder: *variants.elder,
        })
        .insert_resource(StudioState {
            active_tab: StudioTab::Sculpt,
            active_part_category: STARTER_PART_CATEGORIES[0].into(),
            paint_channel: PaintChannel::Primary,
            selected_node: Some(1),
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
            initial_blueprint: initial,
        })
        .insert_resource(StudioHistory::default())
        .insert_resource(StudioOrbitCamera::default())
        .add_systems(Startup, (setup_studio_scene, setup_studio_ui))
        .add_systems(
            Update,
            (
                handle_ui_buttons,
                sync_tab_visibility,
                sync_active_button_styles,
                update_orbit_camera_and_wheel_sculpt,
                handle_viewport_sculpt_and_snap,
                handle_keyboard_shortcuts,
                draw_studio_gizmos,
                update_metrics_and_status_hud,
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
#[derive(Resource, Debug, Clone)]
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
    Torso(creature_forge_core::SdfHit),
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

#[derive(Component)]
struct MetricsText;

#[derive(Component)]
struct ComplexityLabel;

#[derive(Component)]
struct ComplexityBarFill;

#[derive(Component)]
struct StatusText;

#[derive(Component)]
struct ModeBadgeText;

#[derive(Component)]
struct SelectedPartLabel;

#[derive(Component)]
struct SculptPanel;

#[derive(Component)]
struct PaintPanel;

#[derive(Component)]
struct TestDrivePanel;

#[derive(Component)]
struct SelectedPartPanel;

#[derive(Component)]
struct ColorSwatchButton([u8; 3]);

#[derive(Component)]
struct PartCategoryItem(String);

#[derive(Resource)]
pub struct StudioState {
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
    initial_blueprint: CreatureBlueprint,
}

#[derive(Resource)]
pub struct StudioOrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
}

impl Default for StudioOrbitCamera {
    fn default() -> Self {
        // Creatures face -Z in canonical space, so yaw ~ PI - 0.55 gives a front-3/4 portrait view.
        Self { yaw: std::f32::consts::PI - 0.55, pitch: 0.16, distance: 2.95, target: Vec3::new(0.0, 0.64, 0.0) }
    }
}

/// Bounded Undo/Redo snapshot stack for fearless creature sculpting & painting.
#[derive(Resource, Default)]
pub struct StudioHistory {
    undo_stack: Vec<CreatureBlueprint>,
    redo_stack: Vec<CreatureBlueprint>,
}

impl StudioHistory {
    pub fn push(&mut self, snapshot: CreatureBlueprint) {
        if self.undo_stack.last().is_some_and(|last| last.digest() == snapshot.digest()) {
            return;
        }
        if self.undo_stack.len() >= 40 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snapshot);
        self.redo_stack.clear();
    }

    pub fn undo(&mut self, current: CreatureBlueprint) -> Option<CreatureBlueprint> {
        let prev = self.undo_stack.pop()?;
        self.redo_stack.push(current);
        Some(prev)
    }

    pub fn redo(&mut self, current: CreatureBlueprint) -> Option<CreatureBlueprint> {
        let next = self.redo_stack.pop()?;
        self.undo_stack.push(current);
        Some(next)
    }
}

#[derive(Component, Clone)]
enum StudioAction {
    SwitchTab(StudioTab),
    SelectPartCategory(String),
    SwitchForm(CreatureFormId),
    AutoGenAllForms,
    UndoEdit,
    RedoEdit,
    MutateSlight,
    LoadPreset(&'static str),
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
    UndoAttachment,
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
    BreedMix,
    SaveJson,
    LoadJson,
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

fn setup_studio_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    state: Res<StudioState>,
    orbit: Res<StudioOrbitCamera>,
) {
    commands.insert_resource(ClearColor(Color::srgb(0.10, 0.11, 0.14)));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.92, 0.94, 1.0),
        brightness: 480.0,
        ..default()
    });

    commands.spawn((
        DirectionalLight {
            illuminance: 7600.0,
            color: Color::srgb(1.0, 0.96, 0.90),
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(2.6, 4.2, -3.2).looking_at(Vec3::new(0.0, 0.60, 0.0), Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 3400.0,
            color: Color::srgb(0.74, 0.88, 1.0),
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(-3.0, 2.6, 2.8).looking_at(Vec3::new(0.0, 0.60, 0.0), Vec3::Y),
    ));

    commands.spawn((
        Name::new("StudioPedestal"),
        Mesh3d(meshes.add(Cylinder::new(1.15, 0.08))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.19, 0.21, 0.25),
            perceptual_roughness: 0.78,
            metallic: 0.08,
            ..default()
        })),
        Transform::from_xyz(0.0, -0.04, 0.0),
    ));

    let cam_pos = orbit_camera_position(&orbit);
    commands.spawn((
        StudioCamera,
        Camera3d::default(),
        // wgpu 27's DX12 indirect validation can assert on padded draw offsets.
        // The single-creature debug studio needs no indirect batching.
        #[cfg(all(windows, debug_assertions))]
        bevy::render::view::NoIndirectDrawing,
        Transform::from_translation(cam_pos).looking_at(orbit.target, Vec3::Y),
    ));

    commands.spawn((
        Name::new("StudioCreature"),
        StudioCreatureRoot,
        CreatureBlueprintComponent::new(state.initial_blueprint.clone()),
        CreatureAnimationDriver::default(),
        Transform::default(),
        Visibility::default(),
    ));
}

fn setup_studio_ui(mut commands: Commands, registry: Res<CreaturePartRegistry>) {
    let panel_bg = BackgroundColor(Color::srgba(0.08, 0.09, 0.12, 0.90));
    let header_color = TextColor(Color::srgb(0.95, 0.84, 0.52));

    // Top status bar + Form Switcher (Baby / Female / Male / Pregnant / Elder + Auto-Gen Forms!).
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(8.0),
                left: Val::Px(266.0),
                right: Val::Px(258.0),
                padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(4.0),
                ..default()
            },
            panel_bg,
        ))
        .with_children(|parent| {
            parent.spawn((
                ModeBadgeText,
                Text::new("SCULPT MODE"),
                TextFont { font_size: 13.0, ..default() },
                header_color,
            ));
            // 1-Click Auto-Generate & Editable Biological Form Switcher!
            spawn_button_row(
                parent,
                &[
                    ("Auto-Gen Forms", StudioAction::AutoGenAllForms),
                    ("Baby", StudioAction::SwitchForm(CreatureFormId::Baby)),
                    ("Female", StudioAction::SwitchForm(CreatureFormId::AdultFemale)),
                    ("Male", StudioAction::SwitchForm(CreatureFormId::AdultMale)),
                    ("Pregnant", StudioAction::SwitchForm(CreatureFormId::Pregnant)),
                    ("Elder", StudioAction::SwitchForm(CreatureFormId::Elder)),
                ],
            );
            parent.spawn((
                StatusText,
                Text::new("Ready"),
                TextFont { font_size: 11.2, ..default() },
                TextColor(Color::srgb(0.86, 0.89, 0.94)),
            ));
        });

    // Left sidebar: 3-stage Spore tabs (Sculpt / Paint / Test Drive).
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(8.0),
                left: Val::Px(8.0),
                bottom: Val::Px(8.0),
                width: Val::Px(250.0),
                padding: UiRect::all(Val::Px(10.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                overflow: Overflow::clip(),
                ..default()
            },
            panel_bg,
        ))
        .with_children(|parent| {
            spawn_section_label(parent, "CREATURE FORGE STUDIO", header_color);

            spawn_button_row(
                parent,
                &[
                    ("1. SCULPT", StudioAction::SwitchTab(StudioTab::Sculpt)),
                    ("2. PAINT", StudioAction::SwitchTab(StudioTab::Paint)),
                    ("3. TEST", StudioAction::SwitchTab(StudioTab::TestDrive)),
                ],
            );

            // --- TAB 1: SCULPT & PARTS ---
            parent
                .spawn((
                    SculptPanel,
                    Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(5.0),
                        display: Display::Flex,
                        ..default()
                    },
                ))
                .with_children(|sculpt| {
                    spawn_section_label(sculpt, "BODY PLANS", header_color);
                    spawn_button_row(
                        sculpt,
                        &[
                            ("Biped", StudioAction::LoadPreset("biped")),
                            ("Quad", StudioAction::LoadPreset("quadruped")),
                            ("Serpent", StudioAction::LoadPreset("serpent")),
                            ("Hybrid", StudioAction::LoadPreset("hearthling")),
                        ],
                    );

                    spawn_section_label(sculpt, "SPINE (SCROLL NODE TO INFLATE)", header_color);
                    spawn_button_row(
                        sculpt,
                        &[
                            ("Sculpt", StudioAction::SculptMode),
                            ("+Size", StudioAction::InflateNode(0.025)),
                            ("-Size", StudioAction::InflateNode(-0.025)),
                            ("+Node", StudioAction::AddSpineNode),
                            ("-Node", StudioAction::RemoveSpineNode),
                        ],
                    );

                    // Context-sensitive Selected Part Inspector.
                    sculpt
                        .spawn((
                            SelectedPartPanel,
                            Node {
                                flex_direction: FlexDirection::Column,
                                row_gap: Val::Px(4.0),
                                padding: UiRect::all(Val::Px(6.0)),
                                display: Display::None,
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.14, 0.20, 0.28, 0.85)),
                        ))
                        .with_children(|inspector| {
                            inspector.spawn((
                                SelectedPartLabel,
                                Text::new("SELECTED PART"),
                                TextFont { font_size: 11.2, ..default() },
                                TextColor(Color::srgb(0.45, 0.96, 0.82)),
                            ));
                            spawn_button_row(
                                inspector,
                                &[
                                    ("-Scale", StudioAction::ScaleSelectedPart(-0.12)),
                                    ("+Scale", StudioAction::ScaleSelectedPart(0.12)),
                                    ("Sym (A)", StudioAction::CycleSelectedSymmetry),
                                ],
                            );
                            spawn_button_row(
                                inspector,
                                &[
                                    ("P-", StudioAction::RotateSelectedPart([-0.18, 0.0, 0.0])),
                                    ("P+", StudioAction::RotateSelectedPart([0.18, 0.0, 0.0])),
                                    ("Y-", StudioAction::RotateSelectedPart([0.0, -0.18, 0.0])),
                                    ("Y+", StudioAction::RotateSelectedPart([0.0, 0.18, 0.0])),
                                    ("Roll", StudioAction::RotateSelectedPart([0.0, 0.0, 0.24])),
                                ],
                            );
                            spawn_button_row(
                                inspector,
                                &[
                                    ("-Len", StudioAction::AdjustLimbLength(-0.04)),
                                    ("+Len", StudioAction::AdjustLimbLength(0.04)),
                                    ("-Thick", StudioAction::AdjustLimbThickness(-0.01)),
                                    ("+Thick", StudioAction::AdjustLimbThickness(0.01)),
                                ],
                            );
                            spawn_button_row(
                                inspector,
                                &[
                                    ("Flip Knee", StudioAction::FlipLimbKnee),
                                    ("Next Tip", StudioAction::CycleEndEffector),
                                    ("Clone", StudioAction::DuplicateSelectedPart),
                                    ("Delete", StudioAction::DeleteSelectedPart),
                                ],
                            );
                        });

                    spawn_section_label(sculpt, "PART CATEGORIES (66 PARTS)", header_color);
                    let cat_buttons: Vec<(&str, StudioAction)> = STARTER_PART_CATEGORIES
                        .iter()
                        .map(|&cat| (cat, StudioAction::SelectPartCategory(cat.into())))
                        .collect();
                    spawn_button_row(sculpt, &cat_buttons);

                    spawn_section_label(sculpt, "QUICK-ADD PARTS (HOLD A = ASYM)", header_color);
                    sculpt
                        .spawn(Node {
                            flex_direction: FlexDirection::Row,
                            flex_wrap: FlexWrap::Wrap,
                            column_gap: Val::Px(4.0),
                            row_gap: Val::Px(4.0),
                            ..default()
                        })
                        .with_children(|grid| {
                            for desc in registry.catalog.iter() {
                                let show_initially = desc.category == STARTER_PART_CATEGORIES[0];
                                grid.spawn((
                                    Button,
                                    StudioAction::SelectPart(desc.id.clone()),
                                    PartCategoryItem(desc.category.clone()),
                                    Node {
                                        padding: UiRect::axes(Val::Px(6.0), Val::Px(3.5)),
                                        display: if show_initially { Display::Flex } else { Display::None },
                                        ..default()
                                    },
                                    BackgroundColor(Color::srgb(0.20, 0.24, 0.30)),
                                ))
                                .with_children(|btn| {
                                    btn.spawn((
                                        Text::new(&desc.display_name),
                                        TextFont { font_size: 10.6, ..default() },
                                        TextColor(Color::srgb(0.93, 0.95, 0.98)),
                                    ));
                                });
                            }
                        });
                    spawn_button_row(sculpt, &[("Undo Last Part", StudioAction::UndoAttachment)]);
                });

            // --- TAB 2: PAINT & FUR ---
            parent
                .spawn((
                    PaintPanel,
                    Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(6.0),
                        display: Display::None,
                        ..default()
                    },
                ))
                .with_children(|paint| {
                    spawn_section_label(paint, "1-CLICK COAT THEMES", header_color);
                    let theme_buttons: Vec<(&str, StudioAction)> =
                        COAT_THEMES.iter().enumerate().map(|(i, t)| (t.label, StudioAction::ApplyTheme(i))).collect();
                    spawn_button_row(paint, &theme_buttons);

                    spawn_section_label(paint, "SURFACE TEXTURE PALETTE", header_color);
                    let surface_buttons: Vec<(&str, StudioAction)> =
                        SurfaceTexture::ALL.iter().map(|&s| (s.label(), StudioAction::SetSurface(s))).collect();
                    spawn_button_row(paint, &surface_buttons);

                    spawn_section_label(paint, "COAT PATTERN PALETTE", header_color);
                    let pattern_buttons: Vec<(&str, StudioAction)> =
                        CoatPattern::ALL.iter().map(|&p| (p.label(), StudioAction::SetPattern(p))).collect();
                    spawn_button_row(paint, &pattern_buttons);

                    spawn_section_label(paint, "COLOR CHANNEL & SWATCHES", header_color);
                    spawn_button_row(
                        paint,
                        &[
                            ("Base", StudioAction::SelectPaintChannel(PaintChannel::Primary)),
                            ("Mark", StudioAction::SelectPaintChannel(PaintChannel::Secondary)),
                            ("Belly", StudioAction::SelectPaintChannel(PaintChannel::Accent)),
                            ("Iris", StudioAction::SelectPaintChannel(PaintChannel::Iris)),
                        ],
                    );

                    paint
                        .spawn(Node {
                            flex_direction: FlexDirection::Row,
                            flex_wrap: FlexWrap::Wrap,
                            column_gap: Val::Px(4.0),
                            row_gap: Val::Px(4.0),
                            ..default()
                        })
                        .with_children(|swatches| {
                            for rgb in COLOR_SWATCHES {
                                swatches.spawn((
                                    Button,
                                    StudioAction::PickSwatch(rgb),
                                    ColorSwatchButton(rgb),
                                    Node { width: Val::Px(34.0), height: Val::Px(22.0), ..default() },
                                    BackgroundColor(Color::srgb_u8(rgb[0], rgb[1], rgb[2])),
                                ));
                            }
                        });

                    spawn_section_label(paint, "FUR, MARKINGS & WHITE BELLY", header_color);
                    spawn_button_row(
                        paint,
                        &[
                            ("-Fluff", StudioAction::AdjustFluff(-0.15)),
                            ("+Fluff", StudioAction::AdjustFluff(0.15)),
                            ("-Mark", StudioAction::AdjustDensity(-0.15)),
                            ("+Mark", StudioAction::AdjustDensity(0.15)),
                        ],
                    );
                    spawn_button_row(
                        paint,
                        &[
                            ("White Belly", StudioAction::ToggleWhiteBelly),
                            ("-Belly", StudioAction::AdjustBellyPatch(-0.20)),
                            ("+Belly", StudioAction::AdjustBellyPatch(0.20)),
                        ],
                    );
                });

            // --- TAB 3: TEST DRIVE ---
            parent
                .spawn((
                    TestDrivePanel,
                    Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(7.0),
                        display: Display::None,
                        ..default()
                    },
                ))
                .with_children(|test| {
                    spawn_section_label(test, "ACTIONS & EMOTES", header_color);
                    spawn_button_row(
                        test,
                        &[
                            ("Idle", StudioAction::SetActivity(AnimationActivity::Idle, 0.5)),
                            ("Walk", StudioAction::SetActivity(AnimationActivity::Moving, 0.7)),
                            ("Run", StudioAction::SetActivity(AnimationActivity::Moving, 1.35)),
                            ("Wave", StudioAction::SetActivity(AnimationActivity::Signaling, 0.8)),
                            ("Inspect", StudioAction::SetActivity(AnimationActivity::Inspecting, 0.6)),
                            ("Grab", StudioAction::SetActivity(AnimationActivity::Interacting, 0.7)),
                            ("Curious", StudioAction::SetActivity(AnimationActivity::Curious, 0.6)),
                            ("Rest", StudioAction::SetActivity(AnimationActivity::Resting, 0.4)),
                            ("Sleep", StudioAction::SetActivity(AnimationActivity::Sleeping, 0.3)),
                            ("Afraid", StudioAction::SetActivity(AnimationActivity::Afraid, 0.9)),
                            ("Hurt", StudioAction::SetActivity(AnimationActivity::Hurt, 0.6)),
                        ],
                    );

                    spawn_section_label(test, "SHOWCASE & GENETICS", header_color);
                    spawn_button_row(
                        test,
                        &[
                            ("Turntable Spin", StudioAction::ToggleTurntableSpin),
                            ("Pause", StudioAction::TogglePause),
                            ("Breed Mix", StudioAction::BreedMix),
                        ],
                    );
                });

            // Shared bottom Blueprint Save/Load + Undo/Redo + Mutate footer.
            spawn_section_label(parent, "HISTORY & BLUEPRINT", header_color);
            spawn_button_row(
                parent,
                &[
                    ("Undo", StudioAction::UndoEdit),
                    ("Redo", StudioAction::RedoEdit),
                    ("Mutate", StudioAction::MutateSlight),
                    ("Breed", StudioAction::BreedMix),
                ],
            );
            spawn_button_row(parent, &[("Save JSON", StudioAction::SaveJson), ("Load JSON", StudioAction::LoadJson)]);
        });

    // Right sidebar: Spore-style Visual Complexity Meter Bar + Live Physical Metrics HUD.
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(8.0),
                right: Val::Px(8.0),
                width: Val::Px(242.0),
                padding: UiRect::all(Val::Px(10.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                ..default()
            },
            panel_bg,
        ))
        .with_children(|parent| {
            spawn_section_label(parent, "COMPLEXITY METER", header_color);
            parent.spawn((
                ComplexityLabel,
                Text::new("0 / 100"),
                TextFont { font_size: 11.5, ..default() },
                TextColor(Color::srgb(0.86, 0.92, 0.96)),
            ));
            // Meter bar track + dynamic fill.
            parent
                .spawn((
                    Node { width: Val::Percent(100.0), height: Val::Px(11.0), ..default() },
                    BackgroundColor(Color::srgb(0.16, 0.19, 0.24)),
                ))
                .with_children(|track| {
                    track.spawn((
                        ComplexityBarFill,
                        Node { width: Val::Percent(40.0), height: Val::Percent(100.0), ..default() },
                        BackgroundColor(Color::srgb(0.28, 0.84, 0.52)),
                    ));
                });

            spawn_section_label(parent, "MORPHOLOGY & COAT", header_color);
            parent.spawn((
                MetricsText,
                Text::new("Calculating..."),
                TextFont { font_size: 11.8, ..default() },
                TextColor(Color::srgb(0.86, 0.90, 0.96)),
            ));
        });
}

fn spawn_section_label(parent: &mut ChildSpawnerCommands, label: &str, color: TextColor) {
    parent.spawn((Text::new(label), TextFont { font_size: 10.8, ..default() }, color));
}

fn spawn_button_row(parent: &mut ChildSpawnerCommands, items: &[(&str, StudioAction)]) {
    parent
        .spawn(Node {
            flex_direction: FlexDirection::Row,
            flex_wrap: FlexWrap::Wrap,
            column_gap: Val::Px(4.0),
            row_gap: Val::Px(4.0),
            ..default()
        })
        .with_children(|row| {
            for (label, action) in items {
                spawn_small_button(row, label, action.clone());
            }
        });
}

fn spawn_small_button(parent: &mut ChildSpawnerCommands, label: &str, action: StudioAction) {
    parent
        .spawn((
            Button,
            action,
            Node { padding: UiRect::axes(Val::Px(6.0), Val::Px(3.5)), ..default() },
            BackgroundColor(Color::srgb(0.20, 0.24, 0.30)),
        ))
        .with_children(|btn| {
            btn.spawn((
                Text::new(label),
                TextFont { font_size: 10.6, ..default() },
                TextColor(Color::srgb(0.93, 0.95, 0.98)),
            ));
        });
}

fn sync_tab_visibility(
    state: Res<StudioState>,
    mut sculpt_q: Query<
        &mut Node,
        (
            With<SculptPanel>,
            Without<PaintPanel>,
            Without<TestDrivePanel>,
            Without<SelectedPartPanel>,
            Without<PartCategoryItem>,
        ),
    >,
    mut paint_q: Query<
        &mut Node,
        (
            With<PaintPanel>,
            Without<SculptPanel>,
            Without<TestDrivePanel>,
            Without<SelectedPartPanel>,
            Without<PartCategoryItem>,
        ),
    >,
    mut test_q: Query<
        &mut Node,
        (
            With<TestDrivePanel>,
            Without<SculptPanel>,
            Without<PaintPanel>,
            Without<SelectedPartPanel>,
            Without<PartCategoryItem>,
        ),
    >,
    mut selected_part_q: Query<
        &mut Node,
        (
            With<SelectedPartPanel>,
            Without<SculptPanel>,
            Without<PaintPanel>,
            Without<TestDrivePanel>,
            Without<PartCategoryItem>,
        ),
    >,
    mut part_items_q: Query<
        (&PartCategoryItem, &mut Node),
        (Without<SculptPanel>, Without<PaintPanel>, Without<TestDrivePanel>, Without<SelectedPartPanel>),
    >,
) {
    if !state.is_changed() {
        return;
    }
    if let Ok(mut node) = sculpt_q.single_mut() {
        node.display = if state.active_tab == StudioTab::Sculpt { Display::Flex } else { Display::None };
    }
    if let Ok(mut node) = paint_q.single_mut() {
        node.display = if state.active_tab == StudioTab::Paint { Display::Flex } else { Display::None };
    }
    if let Ok(mut node) = test_q.single_mut() {
        node.display = if state.active_tab == StudioTab::TestDrive { Display::Flex } else { Display::None };
    }
    if let Ok(mut node) = selected_part_q.single_mut() {
        node.display = if state.selected_attachment.is_some() { Display::Flex } else { Display::None };
    }
    for (PartCategoryItem(cat), mut node) in &mut part_items_q {
        node.display = if *cat == state.active_part_category { Display::Flex } else { Display::None };
    }
}

fn sync_active_button_styles(
    state: Res<StudioState>,
    bank: Res<StudioFormBank>,
    creature_q: Query<(&CreatureBlueprintComponent, &CreatureAnimationDriver), With<StudioCreatureRoot>>,
    mut buttons: Query<(&StudioAction, &Interaction, &mut BackgroundColor), Without<ColorSwatchButton>>,
) {
    let Ok((bp_comp, driver)) = creature_q.single() else {
        return;
    };
    let coat = &bp_comp.blueprint.coat;

    for (action, interaction, mut bg) in &mut buttons {
        let is_active = match action {
            StudioAction::SwitchTab(tab) => state.active_tab == *tab,
            StudioAction::SelectPartCategory(cat) => state.active_part_category == *cat,
            StudioAction::SwitchForm(form) => bank.active_form == *form,
            StudioAction::SetSurface(s) => coat.surface == *s,
            StudioAction::SetPattern(p) => coat.pattern == *p,
            StudioAction::ToggleWhiteBelly => coat.belly_patch >= 0.45,
            StudioAction::SelectPaintChannel(ch) => state.paint_channel == *ch,
            StudioAction::SelectPart(id) => state.placing_part_id.as_deref() == Some(id.as_str()),
            StudioAction::SetActivity(act, _) => driver.activity == *act,
            StudioAction::ToggleTurntableSpin => driver.turntable_spin_rad_per_sec.abs() > 0.01,
            StudioAction::TogglePause => driver.paused,
            _ => false,
        };

        *bg = match (*interaction, is_active) {
            (Interaction::Pressed, _) => BackgroundColor(Color::srgb(0.86, 0.64, 0.24)),
            (Interaction::Hovered, true) => BackgroundColor(Color::srgb(0.82, 0.62, 0.26)),
            (Interaction::None, true) => BackgroundColor(Color::srgb(0.66, 0.48, 0.18)),
            (Interaction::Hovered, false) => BackgroundColor(Color::srgb(0.30, 0.36, 0.46)),
            (Interaction::None, false) => BackgroundColor(Color::srgb(0.20, 0.24, 0.30)),
        };
    }
}

fn handle_ui_buttons(
    mut interactions: Query<
        (&Interaction, &StudioAction, &mut BackgroundColor, Option<&ColorSwatchButton>),
        Changed<Interaction>,
    >,
    mut state: ResMut<StudioState>,
    mut bank: ResMut<StudioFormBank>,
    mut history: ResMut<StudioHistory>,
    mut creature_q: Query<(&mut CreatureBlueprintComponent, &mut CreatureAnimationDriver), With<StudioCreatureRoot>>,
) {
    let Ok((mut bp_comp, mut driver)) = creature_q.single_mut() else {
        return;
    };

    for (interaction, action, mut bg, swatch) in &mut interactions {
        if let Some(ColorSwatchButton(rgb)) = swatch {
            match *interaction {
                Interaction::Pressed => {
                    apply_studio_action(action, &mut state, &mut bank, &mut history, &mut bp_comp, &mut driver);
                }
                Interaction::Hovered => {
                    *bg = BackgroundColor(Color::srgb_u8(
                        rgb[0].saturating_add(24),
                        rgb[1].saturating_add(24),
                        rgb[2].saturating_add(24),
                    ));
                }
                Interaction::None => {
                    *bg = BackgroundColor(Color::srgb_u8(rgb[0], rgb[1], rgb[2]));
                }
            }
            continue;
        }

        if *interaction == Interaction::Pressed {
            apply_studio_action(action, &mut state, &mut bank, &mut history, &mut bp_comp, &mut driver);
        }
    }
}

fn apply_studio_action(
    action: &StudioAction,
    state: &mut StudioState,
    bank: &mut StudioFormBank,
    history: &mut StudioHistory,
    bp_comp: &mut CreatureBlueprintComponent,
    driver: &mut CreatureAnimationDriver,
) {
    // Snapshot state onto undo stack before mutating edits.
    let is_mutating = !matches!(
        action,
        StudioAction::SwitchTab(_)
            | StudioAction::SelectPartCategory(_)
            | StudioAction::SculptMode
            | StudioAction::SelectPart(_)
            | StudioAction::SelectPaintChannel(_)
            | StudioAction::SetActivity(_, _)
            | StudioAction::ToggleTurntableSpin
            | StudioAction::TogglePause
            | StudioAction::SaveJson
            | StudioAction::UndoEdit
            | StudioAction::RedoEdit
    );
    if is_mutating {
        history.push(bp_comp.blueprint.clone());
    }

    match action {
        StudioAction::UndoEdit => {
            if let Some(prev) = history.undo(bp_comp.blueprint.clone()) {
                bp_comp.blueprint = prev;
                bp_comp.mark_dirty();
                state.selected_attachment = None;
                state.status_message = "Undid last edit (Ctrl+Z)".into();
            } else {
                state.status_message = "Nothing to undo".into();
            }
        }
        StudioAction::RedoEdit => {
            if let Some(next) = history.redo(bp_comp.blueprint.clone()) {
                bp_comp.blueprint = next;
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
            state.active_part_category = cat.clone();
            state.status_message = format!("Browsing '{cat}' parts — click any part, then click body/limb to snap");
        }
        StudioAction::SwitchTab(tab) => {
            state.active_tab = *tab;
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
            state.dragging_limb_joint = None;
            state.status_message = format!("Editing {} form (all edits to this form are preserved!)", form.label());
        }
        StudioAction::AutoGenAllForms => {
            // Save edits to current form; if currently on Female use it as base, otherwise regenerate from stored Female.
            bank.store_current(&bp_comp.blueprint);
            if bank.active_form != CreatureFormId::AdultFemale {
                // If user sculpted Male/etc. and hit Auto-Gen, keep Female as canonical source unless Female is active.
            }
            bank.regenerate_all_from_female();
            bp_comp.blueprint = bank.get_form(bank.active_form);
            bp_comp.mark_dirty();
            state.status_message =
                "Auto-generated Baby, Male, Pregnant & Elder from base Female! Click any form above to edit it.".into();
        }
        StudioAction::LoadPreset(kind) => {
            let preset = match *kind {
                "quadruped" => CreatureBlueprint::preset_quadruped(),
                "serpent" => CreatureBlueprint::preset_serpent(),
                "hearthling" => CreatureBlueprint::preset_hearthling_hybrid(),
                _ => CreatureBlueprint::preset_biped(),
            };
            bank.load_from_blueprint(preset);
            bp_comp.blueprint = bank.get_form(CreatureFormId::AdultFemale);
            bp_comp.mark_dirty();
            state.selected_node = Some(1);
            state.selected_attachment = None;
            state.placing_part_id = None;
            state.status_message =
                format!("Loaded '{}' + auto-generated Baby/Male/Pregnant/Elder forms", bp_comp.blueprint.name);
        }
        StudioAction::SculptMode => {
            state.placing_part_id = None;
            state.selected_attachment = None;
            state.status_message = "Sculpt mode: drag spine nodes, attached parts, or limb joints".into();
        }
        StudioAction::SelectPart(part_id) => {
            state.active_tab = StudioTab::Sculpt;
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
        StudioAction::AddSpineNode => {
            if let BodyCore::SdfSpine { nodes, .. } = &mut bp_comp.blueprint.core {
                if nodes.len() < 12 {
                    let idx = state.selected_node.unwrap_or(nodes.len() - 1).min(nodes.len() - 1);
                    let new_node = if idx + 1 < nodes.len() {
                        let a = nodes[idx];
                        let b = nodes[idx + 1];
                        SpineNode {
                            position: math::lerp3(a.position, b.position, 0.5),
                            radius: math::lerp(a.radius, b.radius, 0.5),
                            stretch: math::lerp3(a.stretch, b.stretch, 0.5),
                            roll_rad: math::lerp(a.roll_rad, b.roll_rad, 0.5),
                        }
                    } else {
                        let last = nodes[nodes.len() - 1];
                        let prev = nodes[nodes.len() - 2];
                        let dir = math::normalize_or(math::sub(last.position, prev.position), [0.0, 0.0, -1.0]);
                        SpineNode::new(math::add(last.position, math::scale(dir, 0.22)), last.radius * 0.92)
                    };
                    let insert_at = (idx + 1).min(nodes.len());
                    nodes.insert(insert_at, new_node);
                    let total = nodes.len();
                    state.selected_node = Some(insert_at);
                    bp_comp.mark_dirty();
                    state.status_message = format!("Added spine node {insert_at} (total {total})");
                } else {
                    state.status_message = "Maximum 12 spine nodes reached".into();
                }
            }
        }
        StudioAction::RemoveSpineNode => {
            if let BodyCore::SdfSpine { nodes, .. } = &mut bp_comp.blueprint.core {
                if nodes.len() > 2 {
                    let idx = state.selected_node.unwrap_or(nodes.len() - 1).min(nodes.len() - 1);
                    nodes.remove(idx);
                    let remaining = nodes.len();
                    let max_seg = (remaining - 2) as u8;
                    for att in &mut bp_comp.blueprint.attachments {
                        if let AttachmentAnchor::SdfSurface { spine_segment, .. } = &mut att.anchor {
                            *spine_segment = (*spine_segment).min(max_seg);
                        }
                    }
                    state.selected_node = Some(idx.min(remaining - 1));
                    bp_comp.mark_dirty();
                    state.status_message = format!("Removed spine node (remaining {remaining})");
                } else {
                    state.status_message = "Minimum 2 spine nodes required".into();
                }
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
                    for i in 0..3 {
                        att.rotation_xyz[i] =
                            (att.rotation_xyz[i] + rot_delta[i]).clamp(-std::f32::consts::PI, std::f32::consts::PI);
                    }
                    let name = att.part_id.clone();
                    bp_comp.mark_dirty();
                    state.status_message = format!("Rotated '{name}'");
                }
            }
        }
        StudioAction::CycleSelectedSymmetry => {
            if let Some(att_id) = state.selected_attachment {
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
            if let Some(att_id) = state.selected_attachment {
                if bp_comp.blueprint.attachments.len() < 32 {
                    if let Some(orig) = bp_comp.blueprint.attachments.iter().find(|a| a.id == att_id).cloned() {
                        let mut copy = orig;
                        copy.id = bp_comp.blueprint.next_attachment_id();
                        if let AttachmentAnchor::SdfSurface { t, .. } = &mut copy.anchor {
                            *t = (*t + 0.14).min(1.0);
                        }
                        let new_id = copy.id;
                        let name = copy.part_id.clone();
                        bp_comp.blueprint.attachments.push(copy);
                        state.selected_attachment = Some(new_id);
                        bp_comp.mark_dirty();
                        state.status_message = format!("Cloned '{name}' (#{new_id})");
                    }
                }
            }
        }
        StudioAction::DeleteSelectedPart => {
            if let Some(att_id) = state.selected_attachment.take() {
                if let Some(pos) = bp_comp.blueprint.attachments.iter().position(|a| a.id == att_id) {
                    let removed = bp_comp.blueprint.attachments.remove(pos);
                    // Also remove any child LimbJoint attachments mounted on the deleted limb.
                    bp_comp.blueprint.attachments.retain(|a| {
                        !matches!(
                            a.anchor,
                            AttachmentAnchor::LimbJoint { parent_attachment_id, .. }
                                if parent_attachment_id == att_id
                        )
                    });
                    bp_comp.mark_dirty();
                    state.status_message = format!("Deleted '{}'", removed.part_id);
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
                            EndEffectorKind::Flipper => EndEffectorKind::Tip,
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
        StudioAction::UndoAttachment => {
            if let Some(removed) = bp_comp.blueprint.attachments.pop() {
                if state.selected_attachment == Some(removed.id) {
                    state.selected_attachment = None;
                }
                bp_comp.blueprint.attachments.retain(|a| {
                    !matches!(
                        a.anchor,
                        AttachmentAnchor::LimbJoint { parent_attachment_id, .. }
                            if parent_attachment_id == removed.id
                    )
                });
                bp_comp.mark_dirty();
                state.status_message = format!("Removed part '{}'", removed.part_id);
            } else {
                state.status_message = "No attachments left to remove".into();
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
            state.status_message = format!("Painting {} color — click any swatch below", channel.label());
        }
        StudioAction::PickSwatch(rgb) => {
            match state.paint_channel {
                PaintChannel::Primary => bp_comp.blueprint.coat.primary_rgb = *rgb,
                PaintChannel::Secondary => bp_comp.blueprint.coat.secondary_rgb = *rgb,
                PaintChannel::Accent => bp_comp.blueprint.coat.accent_rgb = *rgb,
                PaintChannel::Iris => bp_comp.blueprint.coat.iris_rgb = *rgb,
            }
            bp_comp.mark_dirty();
            state.status_message =
                format!("Painted {} -> RGB({}, {}, {})", state.paint_channel.label(), rgb[0], rgb[1], rgb[2]);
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
        StudioAction::BreedMix => {
            let partners = [
                CreatureBlueprint::preset_quadruped(),
                CreatureBlueprint::preset_biped(),
                CreatureBlueprint::preset_serpent(),
            ];
            let partner = &partners[(state.breed_counter as usize) % partners.len()];
            state.breed_counter += 1;
            let child = crossover_and_mutate(
                &bp_comp.blueprint,
                partner,
                0xA11F_5EED ^ state.breed_counter.wrapping_mul(0x9E37_79B9),
                BreedingConfig::default(),
            );
            bank.load_from_blueprint(child);
            bp_comp.blueprint = bank.get_form(CreatureFormId::AdultFemale);
            bp_comp.mark_dirty();
            state.selected_node = Some(0);
            state.selected_attachment = None;
            state.status_message = format!(
                "Bred '{}' ({}) + auto-generated all 5 biological forms",
                bp_comp.blueprint.name,
                bp_comp.blueprint.coat.surface.label()
            );
        }
        StudioAction::SaveJson => {
            bank.store_current(&bp_comp.blueprint);
            let packed = bank.pack_for_save();
            match packed.to_json_pretty() {
                Ok(json) => match std::fs::write(&state.save_path, json) {
                    Ok(()) => {
                        state.status_message = format!("Saved all 5 forms -> {}", state.save_path.display());
                    }
                    Err(err) => {
                        state.status_message = format!("Save failed: {err}");
                    }
                },
                Err(err) => {
                    state.status_message = format!("Validation failed: {err}");
                }
            }
        }
        StudioAction::LoadJson => match std::fs::read_to_string(&state.save_path) {
            Ok(text) => match CreatureBlueprint::from_json(&text) {
                Ok(bp) => {
                    bank.load_from_blueprint(bp);
                    bp_comp.blueprint = bank.get_form(CreatureFormId::AdultFemale);
                    bp_comp.mark_dirty();
                    state.selected_node = Some(0);
                    state.selected_attachment = None;
                    state.status_message =
                        format!("Loaded '{}' + variants from {}", bp_comp.blueprint.name, state.save_path.display());
                }
                Err(err) => {
                    state.status_message = format!("Load invalid: {err}");
                }
            },
            Err(err) => {
                state.status_message = format!("Read failed ({}): {err}", state.save_path.display());
            }
        },
    }
}

fn cursor_over_sidebar(window: &Window) -> bool {
    let Some(pos) = window.cursor_position() else {
        return false;
    };
    pos.x < 266.0 || pos.x > (window.width() - 258.0) || pos.y < 84.0
}

fn update_orbit_camera_and_wheel_sculpt(
    mut history: ResMut<StudioHistory>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut motion: MessageReader<MouseMotion>,
    mut wheel: MessageReader<MouseWheel>,
    windows: Query<&Window>,
    mut state: ResMut<StudioState>,
    mut orbit: ResMut<StudioOrbitCamera>,
    mut cam_q: Query<&mut Transform, With<StudioCamera>>,
    mut creature_q: Query<&mut CreatureBlueprintComponent, With<StudioCreatureRoot>>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let over_ui = cursor_over_sidebar(window);

    let mut delta = Vec2::ZERO;
    for ev in motion.read() {
        delta += ev.delta;
    }
    let mut scroll = 0.0f32;
    for ev in wheel.read() {
        scroll += ev.y;
    }

    let orbiting = mouse_buttons.pressed(MouseButton::Right)
        || (keys.pressed(KeyCode::AltLeft) && mouse_buttons.pressed(MouseButton::Left));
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
        if state.active_tab == StudioTab::Sculpt && state.placing_part_id.is_none() {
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
            orbit.distance = (orbit.distance * (1.0 - scroll * 0.1)).clamp(1.1, 7.5);
        }
    }

    if let Ok(mut tf) = cam_q.single_mut() {
        tf.translation = orbit_camera_position(&orbit);
        tf.look_at(orbit.target, Vec3::Y);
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
    pose: &creature_forge_core::SolvedCreaturePose,
    position: [f32; 3],
) -> Option<(u32, bool)> {
    let closest = pose
        .limbs
        .iter()
        .filter(|l| l.role == creature_forge_core::PartRole::ManipulatorLimb)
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

fn handle_viewport_sculpt_and_snap(
    mut drag_start: Local<Option<Vec2>>,
    mut grab_offset: Local<Vec3>,
    mut mesh_cast: MeshRayCast,
    parts: Query<&CreatureAttachmentMesh>,
    bodies: Query<(), With<CreatureBodyMesh>>,
    mut history: ResMut<StudioHistory>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    windows: Query<&Window>,
    cam_q: Query<(&Camera, &GlobalTransform), With<StudioCamera>>,
    registry: Res<CreaturePartRegistry>,
    mut state: ResMut<StudioState>,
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

    if !mouse_buttons.pressed(MouseButton::Left)
        || state.active_tab != StudioTab::Sculpt
        || state.placing_part_id.is_some()
    {
        state.scale_drag = None;
    }
    if let Some(drag) = &mut state.scale_drag {
        if let Some(cursor) = window.cursor_position() {
            if let Some(message) = drag.update(cursor, &mut history, &mut bp_comp.blueprint) {
                bp_comp.mark_dirty();
                state.status_message = message;
            }
        }
        return;
    }

    if cursor_over_sidebar(window) || state.active_tab != StudioTab::Sculpt {
        state.hover_snap = None;
        state.hovered_node = None;
        state.hovered_attachment = None;
        if !mouse_buttons.pressed(MouseButton::Left) {
            state.dragging_node = None;
            state.dragging_attachment = None;
            state.dragging_limb_joint = None;
        }
        return;
    }

    let Some(cursor) = window.cursor_position() else {
        return;
    };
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

    // Placement and subsequent dragging both select the nearest visible surface.
    let pick_surface = |allow_limb: bool| {
        // Never move a limb by snapping it back to its own shoulder.
        let torso = if allow_limb {
            sdf.raycast(local_origin.to_array(), ray_dir.to_array(), 12.0)
        } else {
            SpineSdf::from_blueprint_spine_only(&bp_comp.blueprint).raycast(
                local_origin.to_array(),
                ray_dir.to_array(),
                12.0,
            )
        };
        if allow_limb {
            if let Some((distance, hit)) = raycast_limbs(&bp_comp.blueprint, &pose, local_origin, ray_dir) {
                if torso.as_ref().is_none_or(|t| distance < t.distance) {
                    return Some(hit);
                }
            }
        }
        torso.map(HoverSnapTarget::Torso)
    };

    // 1. Placing a new premade part onto EITHER the torso SDF OR any articulated limb segment!
    if let Some(part_id) = state.placing_part_id.clone() {
        let desc = registry.catalog.get(&part_id);
        let allow_limb_snap = desc.is_some_and(|d| d.default_limb_chain.is_none());

        let chosen_snap = pick_surface(allow_limb_snap);
        state.hover_snap = chosen_snap.clone();

        if mouse_buttons.just_pressed(MouseButton::Left) && !keys.pressed(KeyCode::AltLeft) {
            if let (Some(snap), Some(desc)) = (chosen_snap, desc) {
                // Spore A-key asymmetry override!
                let symmetry = if keys.pressed(KeyCode::KeyA) { SymmetryMode::Single } else { desc.default_symmetry };
                let anchor = snap.anchor(&sdf, desc.default_embed_depth);
                history.push(bp_comp.blueprint.clone());
                let id = bp_comp.blueprint.next_attachment_id();
                bp_comp.blueprint.attachments.push(ModularAttachment {
                    id,
                    part_id: desc.id.clone(),
                    role: desc.default_role,
                    anchor,
                    symmetry,
                    scale: desc.default_scale,
                    rotation_xyz: [0.0; 3],
                    limb_chain: desc.default_limb_chain.clone(),
                });
                state.selected_attachment = Some(id);
                state.placing_part_id = None;
                bp_comp.mark_dirty();
                state.status_message = format!(
                    "Snapped '{}' ({:?}) — drag to reposition or press A to toggle asymmetry",
                    desc.display_name, symmetry
                );
            }
        }
        return;
    }

    state.hover_snap = None;

    if !mouse_buttons.pressed(MouseButton::Left) {
        state.dragging_node = None;
        state.dragging_attachment = None;
        state.dragging_limb_joint = None;
    }

    // A click only selects. Record one undo step once the pointer actually moves.
    if state.dragging_node.is_some() || state.dragging_attachment.is_some() || state.dragging_limb_joint.is_some() {
        if let Some(start) = *drag_start {
            if cursor.distance_squared(start) < 9.0 {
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
        if let Some(snap) = pick_surface(!is_limb_itself) {
            if let Some(att) = bp_comp.blueprint.attachments.iter_mut().find(|a| a.id == att_id) {
                let embed = match att.anchor {
                    AttachmentAnchor::SdfSurface { embed_depth, .. } => embed_depth,
                    _ => registry.catalog.get(&att.part_id).map_or(0.03, |d| d.default_embed_depth),
                };
                att.anchor = snap.anchor(&sdf, embed);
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

    // Sizing controls are screen-space overlays, so they take precedence over geometry.
    if !mouse_buttons.pressed(MouseButton::Left) || mouse_buttons.just_pressed(MouseButton::Left) {
        let grips = scaling::grips(&state, &bp_comp.blueprint, &pose, &sdf, &visual, camera, cam_gtf);
        if let Some(grip) = scaling::hit(&grips, cursor) {
            state.hovered_node = None;
            state.hovered_attachment = None;
            state.status_message = format!("{}   |   Drag outward to grow, inward to shrink", grip.label());
            if mouse_buttons.just_pressed(MouseButton::Left) && !keys.pressed(KeyCode::AltLeft) {
                state.scale_drag = Some(ScaleDrag::begin(grip, cursor, &bp_comp.blueprint));
            }
            return;
        }
    }

    // Project the exact orange rings used by the overlay. Large arms and thick
    // coats cannot hide the grip, and the opposite arm won't intercept a drag.
    if mouse_buttons.just_pressed(MouseButton::Left) && !keys.pressed(KeyCode::AltLeft) {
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

    // Pick the visible part, including the far end of an ear, finger, or tail.
    // A torso hit blocks parts on the other side of the creature.
    let filter = |e| parts.contains(e) || bodies.contains(e);
    let settings = MeshRayCastSettings::default().with_filter(&filter);
    let picked = mesh_cast.cast_ray(ray, &settings).first().map(|(e, _)| *e);
    let part = picked.and_then(|e| parts.get(e).ok());
    let mut selection = part.map(|p| (p.attachment_id, p.mirrored));
    state.hovered_node = None;
    if selection.is_none() {
        if let Some(hit) = sdf.raycast(local_origin.to_array(), ray_dir.to_array(), 12.0) {
            selection = shoulder_at(&bp_comp.blueprint, &pose, hit.position);
            if selection.is_none() {
                if let BodyCore::SdfSpine { nodes, .. } = &bp_comp.blueprint.core {
                    let index = usize::from(hit.spine_segment) + usize::from(hit.segment_t >= 0.5);
                    state.hovered_node = nodes.get(index).map(|_| index);
                }
            }
        }
    }
    state.hovered_attachment = selection.map(|(id, _)| id);

    if mouse_buttons.just_pressed(MouseButton::Left) && !keys.pressed(KeyCode::AltLeft) {
        if let Some(att_id) = state.hovered_attachment {
            state.selected_attachment = Some(att_id);
            state.selected_mirrored = selection.is_some_and(|(_, mirrored)| mirrored);
            *drag_start = Some(cursor);
            state.dragging_attachment = Some(att_id);
            if let Some(att) = bp_comp.blueprint.attachments.iter().find(|a| a.id == att_id) {
                state.status_message = format!(
                    "{}  |  Mint = size  |  {}",
                    att.part_id,
                    if att.limb_chain.is_some() {
                        "Blue = thickness  |  Orange = bend or stretch"
                    } else {
                        "Red / gold / violet = width / height / depth"
                    }
                );
            }
        } else if let Some(idx) = state.hovered_node {
            state.selected_node = Some(idx);
            state.selected_attachment = None;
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
        }
    }
}

/// Raycast against all posed limb capsule segments so parts can snap directly onto arms/legs/tails!
fn raycast_limbs(
    bp: &CreatureBlueprint,
    pose: &creature_forge_core::SolvedCreaturePose,
    origin: Vec3,
    dir: Vec3,
) -> Option<(f32, HoverSnapTarget)> {
    let mut best: Option<(f32, HoverSnapTarget)> = None;
    for solved in &pose.limbs {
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
            // Sample 5 spheres along the tapered limb segment for fast exact picking.
            for step in 0..=4 {
                let st = step as f32 * 0.25;
                let center = a.lerp(b, st);
                let r = math::lerp(seg.start_radius, seg.end_radius, st) * mean_s * 1.15;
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

    let ctrl = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
    if ctrl && keys.just_pressed(KeyCode::KeyZ) {
        apply_studio_action(&StudioAction::UndoEdit, &mut state, &mut bank, &mut history, &mut bp_comp, &mut driver);
        return;
    }
    if ctrl && keys.just_pressed(KeyCode::KeyY) {
        apply_studio_action(&StudioAction::RedoEdit, &mut state, &mut bank, &mut history, &mut bp_comp, &mut driver);
        return;
    }

    if keys.just_pressed(KeyCode::Escape) {
        apply_studio_action(&StudioAction::SculptMode, &mut state, &mut bank, &mut history, &mut bp_comp, &mut driver);
    } else if keys.just_pressed(KeyCode::Digit1) {
        apply_studio_action(
            &StudioAction::SwitchTab(StudioTab::Sculpt),
            &mut state,
            &mut bank,
            &mut history,
            &mut bp_comp,
            &mut driver,
        );
    } else if keys.just_pressed(KeyCode::Digit2) {
        apply_studio_action(
            &StudioAction::SwitchTab(StudioTab::Paint),
            &mut state,
            &mut bank,
            &mut history,
            &mut bp_comp,
            &mut driver,
        );
    } else if keys.just_pressed(KeyCode::Digit3) {
        apply_studio_action(
            &StudioAction::SwitchTab(StudioTab::TestDrive),
            &mut state,
            &mut bank,
            &mut history,
            &mut bp_comp,
            &mut driver,
        );
    } else if keys.just_pressed(KeyCode::KeyA) && state.placing_part_id.is_none() && state.selected_attachment.is_some()
    {
        apply_studio_action(
            &StudioAction::CycleSelectedSymmetry,
            &mut state,
            &mut bank,
            &mut history,
            &mut bp_comp,
            &mut driver,
        );
    } else if keys.just_pressed(KeyCode::BracketRight) || keys.just_pressed(KeyCode::Equal) {
        if state.selected_attachment.is_some() {
            apply_studio_action(
                &StudioAction::ScaleSelectedPart(0.12),
                &mut state,
                &mut bank,
                &mut history,
                &mut bp_comp,
                &mut driver,
            );
        } else {
            apply_studio_action(
                &StudioAction::InflateNode(0.025),
                &mut state,
                &mut bank,
                &mut history,
                &mut bp_comp,
                &mut driver,
            );
        }
    } else if keys.just_pressed(KeyCode::BracketLeft) || keys.just_pressed(KeyCode::Minus) {
        if state.selected_attachment.is_some() {
            apply_studio_action(
                &StudioAction::ScaleSelectedPart(-0.12),
                &mut state,
                &mut bank,
                &mut history,
                &mut bp_comp,
                &mut driver,
            );
        } else {
            apply_studio_action(
                &StudioAction::InflateNode(-0.025),
                &mut state,
                &mut bank,
                &mut history,
                &mut bp_comp,
                &mut driver,
            );
        }
    } else if keys.just_pressed(KeyCode::Space) {
        apply_studio_action(&StudioAction::TogglePause, &mut state, &mut bank, &mut history, &mut bp_comp, &mut driver);
    } else if keys.just_pressed(KeyCode::Delete) || keys.just_pressed(KeyCode::Backspace) {
        if state.selected_attachment.is_some() {
            apply_studio_action(
                &StudioAction::DeleteSelectedPart,
                &mut state,
                &mut bank,
                &mut history,
                &mut bp_comp,
                &mut driver,
            );
        } else {
            apply_studio_action(
                &StudioAction::UndoAttachment,
                &mut state,
                &mut bank,
                &mut history,
                &mut bp_comp,
                &mut driver,
            );
        }
    }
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

    gizmos.circle(
        Isometry3d::new(Vec3::new(0.0, 0.003, 0.0), Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
        1.05,
        Color::srgba(0.55, 0.62, 0.72, 0.25),
    );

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
        let asym = keys.pressed(KeyCode::KeyA);
        let sym = if asym {
            SymmetryMode::Single
        } else {
            registry.catalog.get(part_id).map_or(SymmetryMode::BilateralX, |d| d.default_symmetry)
        };

        let draw_marker = |gizmos: &mut Gizmos, p: [f32; 3], n: [f32; 3], color: Color| {
            let wp = world(p);
            let wn = visual.rotation * Vec3::from_array(n).normalize_or(Vec3::Y);
            gizmos.sphere(Isometry3d::from_translation(wp), 0.038, color);
            gizmos.arrow(wp, wp + wn * 0.18, color);
        };

        if let Some(desc) = registry.catalog.get(part_id) {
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

#[allow(clippy::type_complexity)]
fn update_metrics_and_status_hud(
    state: Res<StudioState>,
    bank: Res<StudioFormBank>,
    registry: Res<CreaturePartRegistry>,
    formatter: Res<CreatureStatsFormatter>,
    creature_q: Query<(&CreatureBlueprintComponent, &CreatureAnimationDriver), With<StudioCreatureRoot>>,
    mut metrics_q: Query<
        &mut Text,
        (
            With<MetricsText>,
            Without<StatusText>,
            Without<ModeBadgeText>,
            Without<SelectedPartLabel>,
            Without<ComplexityLabel>,
        ),
    >,
    mut status_q: Query<
        &mut Text,
        (
            With<StatusText>,
            Without<MetricsText>,
            Without<ModeBadgeText>,
            Without<SelectedPartLabel>,
            Without<ComplexityLabel>,
        ),
    >,
    mut mode_q: Query<
        &mut Text,
        (
            With<ModeBadgeText>,
            Without<MetricsText>,
            Without<StatusText>,
            Without<SelectedPartLabel>,
            Without<ComplexityLabel>,
        ),
    >,
    mut sel_part_q: Query<
        &mut Text,
        (
            With<SelectedPartLabel>,
            Without<MetricsText>,
            Without<StatusText>,
            Without<ModeBadgeText>,
            Without<ComplexityLabel>,
        ),
    >,
    mut complexity_text_q: Query<
        &mut Text,
        (
            With<ComplexityLabel>,
            Without<MetricsText>,
            Without<StatusText>,
            Without<ModeBadgeText>,
            Without<SelectedPartLabel>,
        ),
    >,
    mut complexity_bar_q: Query<(&mut Node, &mut BackgroundColor), With<ComplexityBarFill>>,
) {
    let Ok((bp_comp, driver)) = creature_q.single() else {
        return;
    };

    let form_label = bank.active_form.label();

    if let Ok(mut text) = mode_q.single_mut() {
        let mode = match (state.active_tab, &state.placing_part_id, state.selected_attachment) {
            (StudioTab::Paint, _, _) => {
                format!("2. PAINT ({} channel)", state.paint_channel.label())
            }
            (StudioTab::TestDrive, _, _) => "3. TEST DRIVE".into(),
            (StudioTab::Sculpt, Some(part), _) => format!("1. SCULPT: SNAP '{part}'"),
            (StudioTab::Sculpt, None, Some(id)) => format!("1. SCULPT: EDIT PART #{id}"),
            (StudioTab::Sculpt, None, None) => "1. SCULPT: SPINE & PARTS".into(),
        };
        text.0 = format!("{mode}  |  FORM: {form_label}  |  POSE: {:?}", driver.activity);
    }

    if let Ok(mut text) = status_q.single_mut() {
        text.0 = state.status_message.clone();
    }

    if let (Ok(mut text), Some(att_id)) = (sel_part_q.single_mut(), state.selected_attachment) {
        if let Some(att) = bp_comp.blueprint.attachments.iter().find(|a| a.id == att_id) {
            let mount = match att.anchor {
                AttachmentAnchor::LimbJoint { .. } => "Limb",
                AttachmentAnchor::BoneSocket { .. } => "Socket",
                AttachmentAnchor::SdfSurface { .. } => "Spine",
            };
            text.0 = format!("PART: {} ({mount}, {:?}, {:.2}x)", att.part_id, att.symmetry, att.scale[0]);
        }
    }

    let m = analyze_morphology(&bp_comp.blueprint, &registry.catalog);
    let pct = (f32::from(m.complexity_points) / f32::from(m.complexity_budget).max(1.0) * 100.0).clamp(0.0, 100.0);

    if let Ok(mut text) = complexity_text_q.single_mut() {
        text.0 = format!("{} / {} pts ({:.0}%)", m.complexity_points, m.complexity_budget, pct);
    }
    if let Ok((mut node, mut bg)) = complexity_bar_q.single_mut() {
        node.width = Val::Percent(pct);
        *bg = if pct < 65.0 {
            BackgroundColor(Color::srgb(0.28, 0.84, 0.52))
        } else if pct < 85.0 {
            BackgroundColor(Color::srgb(0.95, 0.72, 0.24))
        } else {
            BackgroundColor(Color::srgb(0.94, 0.32, 0.28))
        };
    }

    if let Ok(mut text) = metrics_q.single_mut() {
        let coat = &bp_comp.blueprint.coat;
        let fur_shells =
            if matches!(coat.surface, SurfaceTexture::Fur | SurfaceTexture::Woolly | SurfaceTexture::Feathery)
                && coat.fur_fluff >= 0.06
            {
                format!("ON ({:.0}% loft)", coat.fur_fluff * 100.0)
            } else {
                "OFF".into()
            };

        let mut lines = vec![
            format!("Name: {} ({form_label})", bp_comp.blueprint.name),
            format!("Surface: {}  |  Pattern: {}", coat.surface.label(), coat.pattern.label()),
            format!("3D Fur Shells: {fur_shells}"),
            format!("Markings: {:.0}%  |  VRAM: ~2 MB", coat.marking_density * 100.0),
            String::new(),
            format!("Volume: {:.3} m3", m.total_volume_m3),
            format!("Height: {:.2} m  Radius: {:.2} m", m.height_m, m.bounding_radius_m),
            format!("Legs: {}  Arms: {}  Eyes: {}", m.leg_count, m.manipulator_count, m.eye_count),
            format!("Symmetry: {:.0}%", m.limb_symmetry * 100.0),
            format!("Vision: {:.0}%  Hearing: {:.0}%", m.vision_score * 100.0, m.hearing_score * 100.0),
            format!("Armor: {:.0}%  Insulation: {:.0}%", m.armor_score * 100.0, m.insulation_score * 100.0),
            format!("Metabolic Cost: {:.0}%", m.metabolic_cost_index * 100.0),
            String::new(),
            format!("ECOLOGY & NICHE"),
            format!("Diet: {}  |  Voice: {:.0} Hz", m.diet.label(), m.vocal_pitch_hz),
            format!("Swim: {:.0}%  Glide: {:.0}%", m.swim_score * 100.0, m.glide_score * 100.0),
            format!("Cold: {:.0}%  Heat: {:.0}%", m.cold_tolerance * 100.0, m.heat_tolerance * 100.0),
            format!(
                "Social Display: {:.0}%  Parts: {}",
                m.social_display_score * 100.0,
                bp_comp.blueprint.attachments.len()
            ),
        ];

        let custom = formatter.format(&bp_comp.blueprint, &m);
        if !custom.is_empty() {
            lines.push(String::new());
            for (k, v) in custom {
                lines.push(format!("{k}: {v}"));
            }
        }
        text.0 = lines.join("\n");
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
