use super::*;
use crate::CreatureExpression;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Decision {
    Accept,
    Alternate,
    Transfer,
    Cancel,
}

impl From<bool> for Decision {
    fn from(accept: bool) -> Self {
        if accept {
            Self::Accept
        } else {
            Self::Cancel
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tool {
    #[default]
    Move,
    Rotate,
    Size,
    Morph,
    Body,
}
/// A latched alternative to holding a key during a pointer gesture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DragMode {
    Free,
    Separate,
    Copy,
    Join,
    Snap,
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
    Example(&'static str),
    AsPart,
    AsCreature,
    SavePart(Option<u32>),
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Command {
    Rig(rigging::Action),
    Edit(Tool),
    Drag(DragMode),
    Zoom(f32),
    Sprint,
    Finish(bool),
    FinishAlternate,
    FinishTransfer,
    QuickHelp,
    Frame,
    Light,
    TogglePair,
    ToggleExtras,
    Gallery,
    PromptAutoGen,
    CancelAutoGen,
    Name,
    EndName(bool),
    Plans,
    Page(i32),
    Parent(usize),
    Breed,
    File(FileAction),
    CancelImport,
    Shape(usize),
    Flip,
    MirrorAcross,
    Categories,
    Browse(usize),
    Brush(Option<BrushKind>),
    BrushSize(f32),
    PartPaint,
    PickColor,
    CustomColor,
    Paint(palette::Action),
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
    pub rig: rigging::Workspace,
    pub edit: Tool,
    pub modifier: Option<DragMode>,
    pub zoom: f32,
    pub sprint: bool,
    pub finish: Option<Decision>,
    pub accept_tip: Option<String>,
    pub quick_help: bool,
    pub over_ui: bool,
    pub extras: bool,
    pub pair: bool,
    pub frame: bool,
    pub manual_view: bool,
    pub light: usize,
    pub palette_start: Option<Vec2>,
    pub adjustment: Option<placement::Adjustment>,
    pub placement: Option<(Arc<CreatureBlueprint>, f32)>,
    pub section: Option<topology::Section>,
    pub drag: Option<gizmo::Drag>,
    pub help: Option<&'static str>,
    pub hover_joint: Option<(u32, bool, usize)>,
    pub copy_on_move: bool,
    pub trash: bool,
    pub brush: Option<BrushKind>,
    pub radius: f32,
    pub brush_pair: bool,
    pub part_paint: bool,
    pub dropper: bool,
    pub picker: bool,
    pub kit: palette::Kit,
    pub paint: [u8; 3],
    pub last_stamp: Option<Vec3>,
    pub pending: Option<FileAction>,
    pub inputs: std::collections::VecDeque<PathBuf>,
    pub import: Option<PathBuf>,
    pub shelf: library::Shelf,
    pub cards: Vec<files::Entry>,
    pub gallery: bool,
    pub confirm_autogen: bool,
    pub rename: Option<entry::TextEntry>,
    pub plans: bool,
    pub refresh_gallery: bool,
    pub loading_gallery: bool,
    pub parent_icons: [Option<Handle<Image>>; 2],
    pub page: usize,
    pub parts_page: usize,
    pub category_open: bool,
    pub parent: Option<usize>,
    pub parents: [Option<CreatureBlueprint>; 2],
    pub arena: bool,
    pub companion: bool,
    pub jump: bool,
    pub pose_selected: bool,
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
            rig: default(),
            modifier: None,
            zoom: 0.,
            sprint: false,
            finish: None,
            accept_tip: None,
            quick_help: false,
            over_ui: false,
            extras: false,
            pair: true,
            frame: false,
            manual_view: false,
            light: 0,
            palette_start: None,
            adjustment: None,
            placement: None,
            section: None,
            copy_on_move: false,
            trash: false,
            drag: None,
            help: None,
            hover_joint: None,
            brush: None,
            radius: 0.078,
            brush_pair: true,
            part_paint: false,
            dropper: false,
            picker: false,
            kit: default(),
            paint: [250, 246, 238],
            last_stamp: None,
            pending: None,
            inputs: default(),
            import: None,
            shelf: default(),
            cards: Vec::new(),
            parent_icons: default(),
            refresh_gallery: true,
            loading_gallery: false,
            gallery: false,
            confirm_autogen: false,
            rename: None,
            plans: false,
            page: 0,
            parts_page: 0,
            category_open: false,
            parent: None,
            parents: [None, None],
            arena: false,
            companion: false,
            jump: false,
            pose_selected: false,
            dance: false,
            sing: false,
            home: false,
            notice: None,
            hidden: false,
        }
    }
}

pub(super) fn body_part(a: &ModularAttachment) -> bool {
    use ferracotta_core::{PartCategory as C, PartRole};
    a.limb_chain.is_some()
        || a.design.tag.as_ref().map_or_else(
            || {
                matches!(a.role, PartRole::ManipulatorLimb | PartRole::LocomotionLimb | PartRole::Tail)
                    || a.part_id.starts_with("foot-")
            },
            |tag| matches!(tag.category, C::Body | C::Arms | C::Hands | C::Legs | C::Feet | C::Tails),
        )
}

pub(super) fn pickable(mode: Tool, a: &ModularAttachment) -> bool {
    match mode {
        Tool::Body => body_part(a),
        _ => true,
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
        Rig(a) => rigging::action(a, state, history, bp, driver),
        Edit(mode) => {
            let selected = state
                .selected_attachment
                .filter(|id| bp.blueprint.attachments.iter().any(|a| a.id == *id && pickable(mode, a)));
            let node = state.selected_node;
            state.select_tool(mode);
            state.selected_attachment = selected;
            state.selected_node = node;
        }
        Drag(mode) => t.modifier = (t.modifier != Some(mode)).then_some(mode),
        Zoom(lines) if lines.is_finite() => t.zoom += lines,
        Zoom(_) => {}
        Sprint => {
            t.sprint = !t.sprint;
            t.arena = true;
            driver.paused = false;
        }
        ToggleExtras => {
            t.extras = !t.extras;
            t.modifier = None;
        }
        TogglePair => t.pair = !t.pair,
        Finish(accept) => t.finish = Some(Decision::from(accept)),
        FinishAlternate => t.finish = Some(Decision::Alternate),
        FinishTransfer => t.finish = Some(Decision::Transfer),
        QuickHelp => t.quick_help = !t.quick_help,
        Frame => t.frame = true,
        Light => t.light = (t.light + 1) % 4,
        Plans => t.plans = !t.plans,
        Name => {
            t.rename = Some(entry::TextEntry::selected((), bp.blueprint.name.clone()));
        }
        EndName(accept) => {
            let Some(entry) = t.rename.take() else { return };
            if !accept {
                return;
            }
            let name = entry.buffer.trim();
            if name.is_empty() || name.len() > 64 {
                t.notice = Some("Choose a nonempty name up to 64 UTF-8 bytes".into());
                t.rename = Some(entry);
                return;
            }
            if name != bp.blueprint.name {
                history.push(bp.blueprint.clone());
                for form in [&mut bank.baby, &mut bank.female, &mut bank.male, &mut bank.pregnant, &mut bank.elder] {
                    name.clone_into(&mut form.name);
                }
                name.clone_into(&mut bp.blueprint.name);
                t.notice = Some(format!("Renamed to {name} • Save to keep a new card"));
            }
        }
        PromptAutoGen => {
            t.confirm_autogen = true;
            t.category_open = false;
            t.quick_help = false;
            t.extras = false;
            t.modifier = None;
            state.placing_part_id = None;
            state.cancel_gesture();
        }
        CancelAutoGen => t.confirm_autogen = false,
        Gallery => {
            t.confirm_autogen = false;
            t.rename = None;
            t.plans = false;
            t.gallery = !t.gallery;
            t.refresh_gallery = true;
            t.page = 0;
            t.parent = None;
            state.placing_part_id = None;
        }
        Page(delta) => t.page = t.page.saturating_add_signed(delta as isize).min(t.cards.len().saturating_sub(1) / 10),
        Categories => t.category_open = true,
        Browse(page) => state.browse_parts(page),
        CancelImport => {
            t.import = None;
            t.pending = None;
        }
        File(action) => {
            t.confirm_autogen = false;
            t.pending = Some(action);
        }
        Parent(which) => {
            t.confirm_autogen = false;
            t.parent = Some(which);
            t.refresh_gallery = true;
            t.gallery = true;
            t.page = 0;
        }
        Breed => {
            t.confirm_autogen = false;
            let [Some(a), Some(b)] = &t.parents else {
                t.notice = Some("Pick both parents from the Sculptiary".into());
                return;
            };
            history.push(bp.blueprint.clone());
            state.breed_counter = state.breed_counter.wrapping_add(1);
            let seed = state.breed_counter.wrapping_mul(0x9e3779b9);
            let child = ferracotta_core::genetics::crossover_family(a, b, seed, BreedingConfig::default());
            use ferracotta_core::rig::{inheritance, Inheritance};
            t.notice = inheritance(a, b).map(|kind| match kind {
                Inheritance::Single => "One parent supplied the custom joints and clay.".into(),
                Inheritance::Compatible => {
                    "Blended both shapes and joints. Finishes and clips come from one parent.".into()
                }
                Inheritance::Shared { joints } => {
                    format!("One parent's shape. Shared bends at {joints} joints and colour where the clay matches.")
                }
                Inheritance::Distinct => "Different anatomy. One parent supplied the shape, joints and clips.".into(),
            });
            bank.load_from_blueprint(child);
            bp.blueprint = bank.female.clone();
            bp.mark_dirty();
            state.selected_attachment = None;
            state.selected_node = None;
            t.parent = None;
            t.frame = true;
            *driver = CreatureAnimationDriver::default();
            state.select_tool(Tool::Move);
        }
        Shape(i) => {
            t.confirm_autogen = false;
            t.pending = Some(FileAction::Choose(i));
        }
        Flip | MirrorAcross => {
            let Some(id) = state.selected_attachment else { return };
            let Some(idx) = bp.blueprint.attachments.iter().position(|a| a.id == id) else { return };
            let before = bp.blueprint.clone();
            let a = &mut bp.blueprint.attachments[idx];
            // Mirroring a pair swaps its sides. Keep the same physical side selected.
            let swap = cmd == MirrorAcross && a.symmetry == SymmetryMode::BilateralX;
            if cmd == Flip {
                if let Some(chain) = &mut a.limb_chain {
                    if a.design.joint_directions.is_empty() {
                        chain.pole_dir = math::scale(chain.pole_dir, -1.);
                    } else {
                        a.turn_bend(std::f32::consts::PI);
                    }
                } else {
                    a.design.flipped = !a.design.flipped;
                }
            } else {
                topology::mirror(&mut a.anchor);
                if let Some(chain) = &mut a.limb_chain {
                    chain.pole_dir = math::mirror_x(chain.pole_dir);
                    for d in &mut a.design.joint_directions {
                        *d = math::mirror_x(*d);
                    }
                }
                a.rotation_xyz[1] *= -1.;
                a.rotation_xyz[2] *= -1.;
                if let Some(tip) = &mut a.design.tip_transform {
                    tip.yaw *= -1.;
                }
            }
            if bp.blueprint != before {
                history.push(before);
                bp.mark_dirty();
                if swap {
                    state.selected_mirrored = !state.selected_mirrored;
                }
            }
        }
        Paint(action) => palette::apply(action, state, history, bp),
        Brush(kind) => {
            t.kit.gradient = false;
            t.kit.page = if kind.is_some() { palette::Page::Brushes } else { palette::Page::Colors };
            t.brush = kind;
            t.part_paint = false;
            t.dropper = false;
            t.picker = false;
        }
        BrushSize(delta) => t.radius = (t.radius * delta).clamp(0.015, 0.42),
        PartPaint => {
            t.kit.page = palette::Page::Colors;
            t.part_paint = !t.part_paint;
            t.brush = None;
            t.dropper = false;
        }
        PickColor => {
            t.dropper = !t.dropper;
            t.picker = false;
        }
        CustomColor => {
            t.kit.page = palette::Page::Colors;
            t.dropper = false;
            t.picker = !t.picker;
        }
        SetColor(c) => paint_color(state, bp, history, c, true),
        ClearPaint => {
            t.dropper = false;
            if t.part_paint {
                let Some(index) = bp.blueprint.attachments.iter().position(|a| Some(a.id) == state.selected_attachment)
                else {
                    t.notice = Some("Click a part on the creature first".into());
                    return;
                };
                let part = &bp.blueprint.attachments[index].design;
                if part.surface.is_none() && part.pigment.is_none() {
                    return;
                }
                history.push(bp.blueprint.clone());
                let part = &mut bp.blueprint.attachments[index].design;
                part.surface = None;
                part.pigment = None;
            } else {
                if bp.blueprint.design.layer(t.kit.layer).is_empty() {
                    return;
                }
                history.push(bp.blueprint.clone());
                bp.blueprint.design.layer_mut(t.kit.layer).clear();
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
            t.sprint = false;
            t.home = true;
        }
        Jump => {
            t.jump = true;
            driver.paused = false;
        }
        Companion => t.companion = !t.companion,
        Dance => {
            t.dance = !t.dance;
            t.pose_selected = t.dance;
            t.sing = false;
            driver.paused = false;
        }
        Sing => {
            t.sing = !t.sing;
            t.pose_selected = t.sing;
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
    mut key: Query<(&stage::Key, &mut DirectionalLight)>,
) {
    let Ok((mut driver, mut tier, comp)) = subject.single_mut() else { return };
    for (bg, mut material) in &mut background {
        if material.0 != bg.0[state.tools.light] {
            material.0 = bg.0[state.tools.light].clone();
        }
    }
    for (kind, mut light) in &mut key {
        let c = match (state.tools.light, kind.0) {
            (3, _) => Color::WHITE,
            (_, 1) => Color::srgb(0.74, 0.79, 1.),
            (_, 2) => Color::srgb(0.97, 0.883, 0.774),
            (1, _) => Color::srgb(1., 0.738, 0.555),
            (2, _) => Color::srgb(0.83, 0.972, 1.),
            _ => Color::srgb(1., 0.883, 0.738),
        };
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
            .filter(|w| w.size().is_finite() && w.size().min_element() > 0.)
            .and_then(|w| state.cursor(w).map(|p| (p / w.size() - Vec2::splat(0.5)) * Vec2::new(-2., 2.)))
            .unwrap_or_default();
        driver.gaze = driver.gaze.lerp(gaze, 0.14);
    }
    if state.active_tab != StudioTab::TestDrive {
        state.tools.arena = false;
        state.tools.sprint = false;
        state.tools.companion = false;
        state.tools.sing = false;
        state.tools.dance = false;
        state.tools.jump = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::ecs::system::RunSystemOnce;

    #[test]
    fn mirror_across_keeps_the_selected_side_of_a_pair_and_zoom_ignores_nan() {
        let (mut app, _, actor, _) = crate::editor::tests::pointer_fixture();
        let w = app.world_mut();
        let mut state = w.remove_resource::<StudioState>().unwrap();
        let mut bank = w.remove_resource::<StudioFormBank>().unwrap();
        let mut bp = w.entity_mut(actor).take::<CreatureBlueprintComponent>().unwrap();
        let mut history = StudioHistory::default();
        let mut driver = CreatureAnimationDriver::default();
        let id = bp.blueprint.attachments.iter().find(|a| a.symmetry == SymmetryMode::BilateralX).unwrap().id;
        state.selected_attachment = Some(id);
        state.selected_mirrored = false;
        apply(Command::MirrorAcross, &mut state, &mut bank, &mut history, &mut bp, &mut driver);
        assert_eq!(history.undo_stack.len(), 1);
        assert!(state.selected_mirrored);
        apply(Command::MirrorAcross, &mut state, &mut bank, &mut history, &mut bp, &mut driver);
        assert!(!state.selected_mirrored);
        let zoom = state.tools.zoom;
        for lines in [f32::NAN, f32::INFINITY] {
            apply(Command::Zoom(lines), &mut state, &mut bank, &mut history, &mut bp, &mut driver);
        }
        assert_eq!(state.tools.zoom, zoom);
    }

    #[test]
    fn leaving_test_drive_drops_a_queued_jump() {
        let (mut app, _, actor, _) = crate::editor::tests::pointer_fixture();
        let w = app.world_mut();
        w.entity_mut(actor).insert(crate::RenderTier::Studio);
        {
            let mut st = w.resource_mut::<StudioState>();
            st.active_tab = StudioTab::TestDrive;
            st.tools.jump = true;
        }
        w.run_system_once(advance).unwrap();
        assert!(w.resource::<StudioState>().tools.jump);
        w.resource_mut::<StudioState>().active_tab = StudioTab::Sculpt;
        w.run_system_once(advance).unwrap();
        assert!(!w.resource::<StudioState>().tools.jump);
    }
}
