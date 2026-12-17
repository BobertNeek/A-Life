use super::*;
use crate::CreatureExpression;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tool {
    #[default]
    Move,
    Rotate,
    Size,
    Morph,
    Body,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FileAction {
    Open,
    Save,
    Blend,
    ExportBlend,
    Glb,
    Card,
    Photo,
    Stash,
    Choose(usize),
    AsPart,
    AsCreature,
    SavePart(Option<u32>),
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Command {
    Edit(Tool),
    Frame,
    Light,
    TogglePair,
    ToggleExtras,
    Gallery,
    Page(i32),
    Parent(usize),
    Breed,
    File(FileAction),
    CancelImport,
    Shape(usize),
    Flip,
    MirrorAcross,
    Browse(usize),
    Filter(ferracotta_core::PartCategory),
    Brush(Option<BrushKind>),
    BrushSize(f32),
    PartPaint,
    PickColor,
    CustomColor,
    SetColor([u8; 3]),
    ClearPaint,
    StampPair,
    Emotion(CreatureExpression),
    Arena,
    Jump,
    Companion,
    Dance,
    Sing,
    Home,
}
pub(super) struct Tools {
    pub edit: Tool,
    pub over_ui: bool,
    pub extras: bool,
    pub pair: bool,
    pub frame: bool,
    pub light: usize,
    pub palette_start: Option<Vec2>,
    pub section: Option<topology::Section>,
    pub drag: Option<gizmo::Drag>,
    pub help: Option<&'static str>,
    pub copy_on_move: bool,
    pub trash: bool,
    pub brush: Option<BrushKind>,
    pub radius: f32,
    pub brush_pair: bool,
    pub part_paint: bool,
    pub dropper: bool,
    pub picker: bool,
    pub paint: [u8; 3],
    pub last_stamp: Option<Vec3>,
    pub pending: Option<FileAction>,
    pub inputs: std::collections::VecDeque<PathBuf>,
    pub import: Option<PathBuf>,
    pub shelf: library::Shelf,
    pub cards: Vec<files::Entry>,
    pub gallery: bool,
    pub refresh_gallery: bool,
    pub parent_icons: [Option<Handle<Image>>; 2],
    pub page: usize,
    pub parts_page: usize,
    pub parent: Option<usize>,
    pub parents: [Option<CreatureBlueprint>; 2],
    pub arena: bool,
    pub companion: bool,
    pub jump: bool,
    pub dance: bool,
    pub sing: bool,
    pub home: bool,
    pub notice: Option<String>,
    pub hidden: bool,
}

impl Default for Tools {
    fn default() -> Self {
        Self {
            edit: Tool::Move,
            over_ui: false,
            extras: false,
            pair: true,
            frame: false,
            light: 0,
            palette_start: None,
            section: None,
            copy_on_move: false,
            trash: false,
            drag: None,
            help: None,
            brush: None,
            radius: 0.078,
            brush_pair: true,
            part_paint: false,
            dropper: false,
            picker: false,
            paint: [250, 246, 238],
            last_stamp: None,
            pending: None,
            inputs: default(),
            import: None,
            shelf: default(),
            cards: Vec::new(),
            parent_icons: default(),
            refresh_gallery: true,
            gallery: false,
            page: 0,
            parts_page: 0,
            parent: None,
            parents: [None, None],
            arena: false,
            companion: false,
            jump: false,
            dance: false,
            sing: false,
            home: false,
            notice: None,
            hidden: false,
        }
    }
}

pub(super) fn apply(
    cmd: Command,
    state: &mut StudioState,
    bank: &mut StudioFormBank,
    history: &mut StudioHistory,
    bp: &mut CreatureBlueprintComponent,
    driver: &mut CreatureAnimationDriver,
) {
    use self::Command::*;
    let t = &mut state.tools;
    match cmd {
        Edit(mode) => {
            t.edit = mode;
            state.placing_part_id = None;
            if mode == Tool::Body {
                state.selected_attachment = None;
            }
        }
        ToggleExtras => t.extras = !t.extras,
        TogglePair => t.pair = !t.pair,
        Frame => t.frame = true,
        Light => t.light = (t.light + 1) % 3,
        Gallery => {
            t.gallery = !t.gallery;
            t.refresh_gallery = true;
            t.page = 0;
            t.parent = None;
            state.placing_part_id = None;
        }
        Page(delta) => t.page = t.page.saturating_add_signed(delta as isize).min(t.cards.len().saturating_sub(1) / 10),
        Filter(category) => {
            t.parts_page = 0;
            t.shelf.filter = (t.shelf.filter != Some(category)).then_some(category);
            t.shelf.tiles.clear();
            t.shelf.last = 0;
            t.shelf.refresh = true;
            state.placing_part_id = None;
        }
        Browse(page) => {
            t.parts_page = page;
            t.shelf.refresh = true;
            state.placing_part_id = None;
        }
        CancelImport => {
            t.import = None;
            t.pending = None;
        }
        File(action) => t.pending = Some(action),
        Parent(which) => {
            t.parent = Some(which);
            t.refresh_gallery = true;
            t.gallery = true;
            t.page = 0;
        }
        Breed => {
            let [Some(a), Some(b)] = &t.parents else {
                t.notice = Some("Pick both parents from the Sculptiary".into());
                return;
            };
            history.push(bp.blueprint.clone());
            state.breed_counter = state.breed_counter.wrapping_add(1);
            let child =
                crossover_and_mutate(a, b, state.breed_counter.wrapping_mul(0x9e3779b9), BreedingConfig::default());
            bank.load_from_blueprint(child);
            bp.blueprint = bank.female.clone();
            bp.mark_dirty();
            state.selected_attachment = None;
            state.selected_node = None;
            t.gallery = false;
        }
        Shape(i) => t.pending = Some(FileAction::Choose(i)),
        Flip | MirrorAcross => {
            let Some(id) = state.selected_attachment else { return };
            history.push(bp.blueprint.clone());
            let Some(a) = bp.blueprint.attachments.iter_mut().find(|a| a.id == id) else { return };
            if cmd == Flip {
                if let Some(chain) = &mut a.limb_chain {
                    chain.pole_dir = math::scale(chain.pole_dir, -1.);
                } else {
                    a.design.flipped = !a.design.flipped;
                }
            } else {
                topology::mirror(&mut a.anchor);
                a.rotation_xyz[1] *= -1.;
                a.rotation_xyz[2] *= -1.;
            }
            bp.mark_dirty();
        }
        Brush(kind) => {
            t.brush = kind;
            t.part_paint = false;
            t.dropper = false;
            t.picker = false;
        }
        BrushSize(delta) => t.radius = (t.radius * delta).clamp(0.015, 0.42),
        PartPaint => {
            t.part_paint = !t.part_paint;
            t.brush = None;
            t.dropper = false;
        }
        PickColor => {
            t.dropper = !t.dropper;
            t.picker = false;
        }
        CustomColor => t.picker = !t.picker,
        SetColor(c) => {
            t.paint = c;
            if t.brush.is_none() {
                apply_studio_action(&StudioAction::PickSwatch(c), state, bank, history, bp, driver);
            }
        }
        ClearPaint => {
            history.push(bp.blueprint.clone());
            if let Some(a) =
                bp.blueprint.attachments.iter_mut().find(|a| t.part_paint && Some(a.id) == state.selected_attachment)
            {
                a.design.surface = None;
                a.design.pigment = None;
            } else {
                bp.blueprint.design.paint.clear();
            }
            bp.mark_dirty();
        }
        StampPair => t.brush_pair = !t.brush_pair,
        Emotion(e) => {
            driver.expression = e;
            driver.paused = false;
        }
        Arena => {
            t.arena = !t.arena;
            t.home = true;
        }
        Jump => {
            t.jump = true;
            driver.paused = false;
        }
        Companion => t.companion = !t.companion,
        Dance => {
            t.dance = !t.dance;
            t.sing = false;
            driver.paused = false;
        }
        Sing => {
            t.sing = !t.sing;
            t.dance = false;
            driver.paused = false;
        }
        Home => t.home = true,
    }
}

pub(super) fn advance(
    mut state: ResMut<StudioState>,
    window: Query<&Window>,
    mut subject: Query<
        (&mut CreatureAnimationDriver, &mut crate::RenderTier, &CreatureBlueprintComponent),
        With<StudioCreatureRoot>,
    >,
    mut background: Query<(&stage::Backdrop, &mut MeshMaterial3d<StandardMaterial>)>,
    mut key: Query<&mut DirectionalLight, With<stage::Key>>,
) {
    let Ok((mut driver, mut tier, comp)) = subject.single_mut() else { return };
    for (bg, mut material) in &mut background {
        if material.0 != bg.0[state.tools.light] {
            material.0 = bg.0[state.tools.light].clone();
        }
    }
    for mut light in &mut key {
        let c = [Color::srgb(1., 0.883, 0.738), Color::srgb(1., 0.738, 0.555), Color::srgb(0.83, 0.972, 1.)]
            [state.tools.light];
        if light.color != c {
            light.color = c;
        }
    }
    // A rigid accessory edit never changes the torso field. Keep the settled
    // mesh in place while moving or reshaping it.
    let field_target = state
        .selected_attachment
        .is_none_or(|id| comp.blueprint.attachments.iter().any(|a| a.id == id && a.limb_chain.is_some()));
    let dragging = state.dragging_node.is_some()
        || state.dragging_limb_joint.is_some()
        || field_target
            && (state.dragging_attachment.is_some() || state.scale_drag.is_some() || state.tools.drag.is_some());
    let next = if dragging { crate::RenderTier::Interactive } else { crate::RenderTier::Studio };
    if *tier != next {
        *tier = next;
    }
    if !driver.paused {
        let gaze = window
            .single()
            .ok()
            .and_then(|w| w.cursor_position().map(|p| (p / w.size() - Vec2::splat(0.5)) * Vec2::new(-2., 2.)))
            .unwrap_or_default();
        driver.gaze = driver.gaze.lerp(gaze, 0.14);
    }
    if state.active_tab != StudioTab::TestDrive {
        state.tools.arena = false;
        state.tools.companion = false;
        state.tools.sing = false;
        state.tools.dance = false;
    }
}
