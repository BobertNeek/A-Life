//! A workspace inside Build, shared by the desktop and embedded Studio.
//! The HUD, pointer tools and scripts all commit ferracotta_core::rig::Change.
use super::*;
use ferracotta_core::rig::{self, Change, Primitive};
use std::sync::Arc;
mod viewport;
pub(super) use viewport::{draw, input, wheel};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Bones,
    Mesh,
    Weights,
    Pose,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Visibility {
    #[default]
    All,
    Local,
    Hidden,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Gesture {
    #[default]
    Move,
    Branch,
    Grow,
    Reparent,
    Smooth,
    Split,
    Extrude,
    Place(Primitive),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Field {
    Name,
    Pivot(usize),
    Bend(usize),
    Radius,
    Weight,
    Strength,
    Grip,
    Extrusion,
    Size,
    Center(usize),
    VertexId,
    FaceId,
    Vertex(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Action {
    Toggle,
    Bind(bool),
    New(Primitive),
    Confirm,
    Cancel,
    Select(usize),
    Page(i32),
    Mode(Mode),
    Gesture(Gesture),
    Edit(Field),
    Slide(Field),
    Axis(usize),
    Show(Visibility),
    Carry(bool),
    Remove,
    Reset,
    Heat,
    Point,
    Apply,
    Center,
}

pub(super) const PAGE: usize = 7;

pub(super) fn help(w: &Workspace, bp: &CreatureBlueprint) -> String {
    let text = if bp.design.rig.is_none() {
        "Bind whole form captures the visible parts together.\nBind body only leaves the other parts separate.\nBall, Box and Rod start a fresh form."
    } else {
        match w.mode {
            Mode::Bones=>"Drag a joint to move its branch, or choose Pivot only.\nBranch adds a joint. Grow clay adds a joint and a sleeve.\nDrag from a parent twice to make two separate tips.\nReparent connects a joint to a different parent.",
            Mode::Pose=>"Choose X, Y or Z and scroll over a joint to bend it.\nDrag the ring for a continuous turn.\nPreview blends the resting shape into the pose.\nUse Local to isolate a joint or Hide to see the result.",
            Mode::Weights=>"Choose a joint, then paint its influence on the surface.\nWarm areas follow it more than cool ones.\nSet Weight to zero to erase influence.\nChoose One point for individual vertices.",
            Mode::Mesh=>"Move and Smooth follow the connected surface.\nSplit adds a vertex. Extrude pulls or recesses a face.\nChoose a shape and click to add clay.\nUse the pencils for exact coordinates.",
        }
    };
    format!("Rig\n\n{text}\n\nRight drag to orbit. Middle drag to pan.\nScroll away from joints to zoom.\n\nF1, Esc or click to close")
}

pub(super) fn hover_tip(w: &Workspace, bp: &CreatureBlueprint) -> Option<String> {
    if !w.open || w.drag.is_some() || w.prompt.is_some() || w.field.is_some() {
        return None;
    }
    let b = bp.design.rig.as_ref()?.bones.get(w.hover?)?;
    Some(if w.mode == Mode::Pose {
        format!("{}   •   {} {:.1}°   •   Scroll to bend", b.name, ["X", "Y", "Z"][w.axis], b.flex[w.axis])
    } else {
        b.name.clone()
    })
}

struct InfluencePreview {
    selected: usize,
    rig: Arc<rig::Rig>,
    source: Arc<ferracotta_core::SourceMesh>,
    view: Arc<CreatureBlueprint>,
}

pub(super) struct Workspace {
    pub open: bool,
    pub mode: Mode,
    pub gesture: Gesture,
    pub selected: usize,
    pub page: usize,
    pub axis: usize,
    pub visibility: Visibility,
    pub carry: bool,
    pub shape_center: [f32; 3],
    pub radius: f32,
    pub point: bool,
    pub weight: f32,
    pub strength: f32,
    pub grip: f32,
    pub extrusion: f32,
    pub size: f32,
    pub heat: bool,
    pub prompt: Option<Change>,
    pub field: Option<entry::TextEntry<Field>>,
    pub slider: Option<(Field, Rect, bool)>,
    pub hover: Option<usize>,
    pub vertex: Option<usize>,
    pub face: Option<usize>,
    pub last: Option<usize>,
    pub last_face: Option<usize>,
    drag: Option<viewport::Drag>,
    geometry: Option<viewport::Geometry>,
    wheel: Option<(usize, usize, std::time::Duration)>,
    preview: Option<InfluencePreview>,
    restore: Option<(AnimationActivity, bool, f32, f32)>,
}

impl Default for Workspace {
    fn default() -> Self {
        Self {
            open: false,
            mode: Mode::Bones,
            gesture: Gesture::Move,
            selected: 0,
            page: 0,
            axis: 2,
            visibility: Visibility::All,
            carry: true,
            shape_center: [0.; 3],
            radius: 0.12,
            point: false,
            weight: 1.,
            strength: 0.5,
            grip: 1.,
            extrusion: 0.08,
            size: 0.24,
            heat: true,
            prompt: None,
            field: None,
            slider: None,
            hover: None,
            vertex: None,
            face: None,
            last: None,
            last_face: None,
            drag: None,
            geometry: None,
            wheel: None,
            preview: None,
            restore: None,
        }
    }
}

impl Workspace {
    pub fn cancel(&mut self) {
        self.drag = None;
        self.slider = None;
        self.hover = None;
        self.face = None;
        self.vertex = None;
        self.wheel = None;
    }
    pub fn close(&mut self, driver: &mut CreatureAnimationDriver) {
        if let Some((activity, paused, time, grip)) = self.restore.take() {
            driver.activity = activity;
            driver.paused = paused;
            driver.time_sec = time;
            driver.grip = grip;
        }
        *self = default();
    }
    pub fn current(&self, bp: &CreatureBlueprint) -> Option<usize> {
        bp.design.rig.as_ref()?.bones.get(self.selected).map(|_| self.selected)
    }
    fn shown(&self, rig: &rig::Rig, index: usize) -> bool {
        if self.gesture == Gesture::Reparent {
            return true;
        }
        match self.visibility {
            Visibility::All => true,
            Visibility::Hidden => false,
            Visibility::Local => {
                index == self.selected
                    || rig.bones[index].parent == Some(self.selected as u16)
                    || rig.bones[self.selected].parent == Some(index as u16)
            }
        }
    }
    // The generated origin usually has no skin. Start direct Pose or Weights
    // views on an authored bend, or a joint that visibly affects the model.
    fn preview_joint(&mut self, rig: &rig::Rig) {
        let bent = rig.bones.iter().position(|b| b.flex != [0.; 3]);
        let painted = || rig.skin.iter().find_map(|w| w.iter().next().map(|(i, _)| usize::from(i)));
        self.select(bent.or_else(painted).unwrap_or(0));
    }
    pub fn select(&mut self, idx: usize) {
        self.selected = idx;
        self.page = idx / PAGE;
        self.field = None;
        self.wheel = None;
    }
    pub fn brush(&self) -> f32 {
        if self.point && matches!(self.mode, Mode::Mesh | Mode::Weights) {
            0.
        } else {
            self.radius
        }
    }
    pub fn field_value(&self, bp: &CreatureBlueprint, f: Field) -> Option<f32> {
        let bone = || bp.design.rig.as_ref()?.bones.get(self.current(bp)?);
        Some(match f {
            Field::Name => return None,
            Field::Pivot(i) => bone()?.position[i],
            Field::Bend(i) => bone()?.flex[i],
            Field::VertexId => self.last.unwrap_or(0) as f32,
            Field::FaceId => self.last_face.unwrap_or(0) as f32,
            Field::Vertex(i) => bp.design.source.as_ref()?.vertices.get(self.last.unwrap_or(0))?[i],
            Field::Radius => self.radius,
            Field::Weight => self.weight,
            Field::Strength => self.strength,
            Field::Grip => self.grip,
            Field::Extrusion => self.extrusion,
            Field::Size => self.size,
            Field::Center(axis) => self.shape_center[axis],
        })
    }
    pub fn range(field: Field) -> (f32, f32) {
        match field {
            Field::Bend(_) => (-180., 180.),
            Field::Pivot(_) | Field::Vertex(_) | Field::Center(_) => (-8., 8.),
            Field::VertexId | Field::FaceId => (0., (crate::ferracotta_core::MAX_SOURCE_VERTICES * 5) as f32),
            Field::Radius => (0., 2.),
            Field::Extrusion => (-2., 2.),
            Field::Size => (0.01, 2.),
            _ => (0., 1.),
        }
    }
    pub fn fraction(field: Field, value: f32) -> f32 {
        let (a, b) = Self::range(field);
        let v = ((value - a) / (b - a)).clamp(0., 1.);
        if matches!(field, Field::Radius | Field::Size) {
            v.sqrt()
        } else {
            v
        }
    }
    pub fn measure(field: Field, t: f32) -> f32 {
        let (a, b) = Self::range(field);
        let t = t.clamp(0., 1.);
        let v = a + (b - a) * if matches!(field, Field::Radius | Field::Size) { t * t } else { t };
        let scale = if matches!(field, Field::Bend(_)) { 1. } else { 1000. };
        (v * scale).round() / scale
    }

    // A viewport-only copy. Its pigment is never put into the form bank,
    // undo snapshots, exports, or the game's accepted result.
    fn heatmap(&mut self, bp: &CreatureBlueprint) {
        if self.mode != Mode::Weights || !self.heat {
            self.preview = None;
            return;
        }
        let Some((rig, source)) = bp.design.rig.as_ref().zip(bp.design.source.as_ref()) else {
            self.preview = None;
            return;
        };
        if self.preview.as_ref().is_some_and(|p| {
            p.selected == self.selected
                && Arc::ptr_eq(rig, &p.rig)
                && Arc::ptr_eq(source, &p.source)
                && p.view.core == bp.core
                && p.view.attachments == bp.attachments
        }) {
            return;
        }
        let mut v = bp.clone();
        v.variants = None;
        v.design.clear_paint();
        v.design.style = default();
        v.coat = CoatAppearance {
            primary_rgb: [255; 3],
            secondary_rgb: [255; 3],
            accent_rgb: [255; 3],
            belly_patch: 0.,
            marking_density: 0.,
            fur_fluff: 0.,
            surface: SurfaceTexture::SmoothSkin,
            pattern: CoatPattern::Solid,
            ..default()
        };
        let mesh = Arc::make_mut(v.design.source.as_mut().unwrap());
        for (rgb, skin) in mesh.colors.iter_mut().zip(rig.skin.iter()) {
            *rgb = heat_color(skin.influence(self.selected as u16));
        }
        if !rig.emission.is_empty() {
            Arc::make_mut(v.design.rig.as_mut().unwrap()).emission = Arc::default();
        }
        self.preview = Some(InfluencePreview {
            selected: self.selected,
            rig: rig.clone(),
            source: source.clone(),
            view: Arc::new(v),
        });
    }
}

pub(super) fn heat_color(t: f32) -> [u8; 3] {
    let stops = [[43., 50., 89.], [41., 148., 179.], [90., 216., 180.], [255., 197., 84.], [244., 78., 48.]];
    let t = t.clamp(0., 1.) * 4.;
    let i = (t as usize).min(3);
    std::array::from_fn(|k| math::lerp(stops[i][k], stops[i + 1][k], t - i as f32).round() as u8)
}

pub(super) fn overlay(state: &StudioState) -> Option<&Arc<CreatureBlueprint>> {
    let t = &state.tools;
    (t.rig.open && state.active_tab == StudioTab::Sculpt && !t.hidden && !t.gallery && t.import.is_none())
        .then(|| t.rig.preview.as_ref().map(|v| &v.view))
        .flatten()
}

fn commit(
    tools: &mut Tools,
    history: &mut StudioHistory,
    bp: &mut CreatureBlueprintComponent,
    edit: Change,
    first: bool,
) -> bool {
    let before = bp.blueprint.clone();
    if let Err(e) = rig::apply(&mut bp.blueprint, &edit) {
        tools.notice = Some(e);
        return false;
    }
    if bp.blueprint == before {
        return false;
    }
    if first {
        history.push(before);
    }
    bp.mark_dirty();
    true
}

pub(super) fn change_field(
    tools: &mut Tools,
    history: &mut StudioHistory,
    bp: &mut CreatureBlueprintComponent,
    field: Field,
    value: f32,
    first: bool,
) -> bool {
    let w = &mut tools.rig;
    let (min, max) = Workspace::range(field);
    if !(min..=max).contains(&value) {
        tools.notice = Some(format!("Choose a value between {min} and {max}"));
        return false;
    }
    match field {
        Field::Name => return false,
        Field::VertexId | Field::FaceId => {
            let Some(s) = bp.blueprint.design.source.as_deref() else {
                return false;
            };
            if value.fract() != 0.
                || value as usize >= if field == Field::VertexId { s.vertices.len() } else { s.triangles.len() }
            {
                tools.notice = Some("Choose an existing index".into());
                return false;
            }
            if field == Field::VertexId {
                w.last = Some(value as usize);
            } else {
                w.last_face = Some(value as usize);
            }
        }
        Field::Vertex(i) => {
            let vertex = w.last.unwrap_or_default();
            let Some(p) = bp.blueprint.design.source.as_deref().and_then(|s| s.vertices.get(vertex)) else {
                return false;
            };
            let mut delta = [0.; 3];
            delta[i] = value - p[i];
            let change = Change::Sculpt { vertex, delta, radius: w.brush() };
            return commit(tools, history, bp, change, first);
        }
        Field::Pivot(i) | Field::Bend(i) => {
            let Some(bone) = bp.blueprint.design.rig.as_ref().and_then(|r| r.bones.get(w.selected)) else {
                return false;
            };
            let edit = if matches!(field, Field::Bend(_)) {
                w.axis = i;
                let mut degrees = bone.flex;
                degrees[i] = value;
                Change::Flex { bone: bone.name.clone(), degrees }
            } else {
                let mut position = bone.position;
                position[i] = value;
                Change::Move { bone: bone.name.clone(), position, carry: w.carry }
            };
            return commit(tools, history, bp, edit, first);
        }
        Field::Radius => {
            w.radius = value;
            w.point = false;
        }
        Field::Strength => w.strength = value,
        Field::Weight => w.weight = value,
        Field::Grip => w.grip = value,
        Field::Size => w.size = value,
        Field::Center(axis) => w.shape_center[axis] = value,
        Field::Extrusion => w.extrusion = value,
    }
    true
}

pub(super) fn action(
    a: Action,
    state: &mut StudioState,
    history: &mut StudioHistory,
    bp: &mut CreatureBlueprintComponent,
    driver: &mut CreatureAnimationDriver,
) {
    if a == Action::Toggle {
        state.cancel_gesture();
        state.placing_part_id = None;
        state.selected_attachment = None;
        state.selected_node = None;
        state.hovered_attachment = None;
        state.hovered_node = None;
        state.tools.extras = false;
        state.tools.category_open = false;
        state.tools.manual_view = false;
        state.tools.frame = true;
        let w = &mut state.tools.rig;
        if w.open {
            w.close(driver);
        } else {
            w.open = true;
            w.restore = Some((driver.activity, driver.paused, driver.time_sec, driver.grip));
            driver.activity = AnimationActivity::Idle;
            driver.time_sec = 0.;
            driver.grip = 0.;
            driver.paused = true;
        }
        return;
    }
    let t = &mut state.tools;
    let w = &mut t.rig;
    if !w.open {
        return;
    }
    w.cancel();
    let rig = bp.blueprint.design.rig.as_deref();
    let bone = rig.and_then(|r| r.bones.get(w.selected));
    let mut edit = None;
    match a {
        Action::Toggle | Action::Slide(_) => {}
        Action::Bind(body_only) => w.prompt = Some(Change::Bind { body_only }),
        Action::New(shape) => w.prompt = Some(Change::New { shape }),
        Action::Cancel => {
            w.field = None;
            w.prompt = None;
            w.gesture = Gesture::Move;
        }
        Action::Confirm => {
            if let Some(pending) = w.prompt.take() {
                edit = Some(pending);
                w.select(0);
                w.mode = Mode::Bones;
                w.gesture = Gesture::Move;
                w.last = None;
                t.frame = true;
            } else if let Some(field) = w.field.take() {
                if field.field == Field::Name {
                    if let Some(bone) = bone {
                        edit = Some(Change::Rename { bone: bone.name.clone(), name: field.buffer.trim().to_string() });
                    }
                } else if let Ok(value) = field.buffer.trim().parse::<f32>() {
                    change_field(t, history, bp, field.field, value, true);
                    return;
                } else {
                    t.notice = Some("Enter a number".into());
                    w.field = Some(field);
                }
            }
        }
        Action::Mode(mode) => {
            w.mode = mode;
            w.gesture = Gesture::Move;
            w.field = None;
            w.prompt = None;
            driver.grip = if mode == Mode::Pose { w.grip } else { 0. };
        }
        Action::Axis(axis) => w.axis = axis,
        Action::Show(visibility) => w.visibility = visibility,
        Action::Carry(carry) => w.carry = carry,
        Action::Gesture(op) => {
            if matches!(op, Gesture::Place(_)) && !matches!(w.gesture, Gesture::Place(_)) {
                w.shape_center = bone.map_or([0.; 3], |b| b.position);
            }
            if w.visibility == Visibility::Hidden && w.mode == Mode::Bones {
                w.visibility = Visibility::All;
            }
            w.gesture = if w.gesture == op { Gesture::Move } else { op };
        }
        Action::Select(i) => {
            if let (Some(b), Some(parent)) = (bone, rig.and_then(|r| r.bones.get(i))) {
                if w.gesture == Gesture::Reparent {
                    edit = Some(Change::Parent { bone: b.name.clone(), parent: parent.name.clone() });
                    w.gesture = Gesture::Move;
                } else {
                    w.select(i);
                }
            }
        }
        Action::Edit(field) => {
            let text = if field == Field::Name {
                bone.map(|b| b.name.clone()).unwrap_or_default()
            } else {
                w.field_value(&bp.blueprint, field).unwrap_or_default().to_string()
            };
            w.field = Some(entry::TextEntry::selected(field, text));
        }
        Action::Page(d) => {
            w.page =
                w.page.saturating_add_signed(d as isize).min(rig.map_or(0, |r| r.bones.len().saturating_sub(1) / PAGE))
        }
        Action::Remove => {
            if let Some(b) = bone.filter(|b| b.parent.is_some()) {
                w.prompt = Some(Change::Remove { bone: b.name.clone() });
            }
        }
        Action::Reset => {
            if let Some(b) = bone {
                edit = Some(Change::Flex { bone: b.name.clone(), degrees: [0.; 3] });
            }
        }
        Action::Heat => w.heat = !w.heat,
        Action::Point => w.point = !w.point,
        Action::Center => {
            if let (Some(b), Gesture::Place(shape)) = (bone, w.gesture) {
                edit = Some(Change::Shape { shape, bone: b.name.clone(), center: b.position, size: w.size });
            }
        }
        Action::Apply => {
            let vertex = w.last.unwrap_or(0);
            let face = w.last_face.unwrap_or(0);
            edit = match (w.mode, w.gesture) {
                (Mode::Weights, _) => {
                    bone.map(|b| Change::Weight { vertex, bone: b.name.clone(), radius: w.brush(), value: w.weight })
                }
                (_, Gesture::Smooth) => Some(Change::Smooth { vertex, radius: w.brush(), strength: w.strength }),
                (_, Gesture::Split) => Some(Change::Split { face }),
                (_, Gesture::Extrude) => Some(Change::Extrude { face, distance: w.extrusion }),
                (_, Gesture::Place(shape)) => {
                    bone.map(|b| Change::Shape { shape, bone: b.name.clone(), center: w.shape_center, size: w.size })
                }
                _ => None,
            }
        }
    }
    if let Some(change) = edit {
        commit(t, history, bp, change, true);
    }
}

pub(super) fn update(
    mut state: ResMut<StudioState>,
    mut subject: Query<(&CreatureBlueprintComponent, &mut CreatureAnimationDriver), With<StudioCreatureRoot>>,
) {
    if !state.tools.rig.open {
        return;
    }
    let Ok((bp, mut driver)) = subject.single_mut() else { return };
    if state.active_tab != StudioTab::Sculpt || state.tools.gallery || state.tools.import.is_some() {
        state.tools.rig.close(&mut driver);
        return;
    }
    let w = &mut state.tools.rig;
    let n = bp.blueprint.design.rig.as_ref().map_or(0, |r| r.bones.len());
    if w.restore.is_none() && matches!(w.mode, Mode::Pose | Mode::Weights) {
        if let Some(r) = &bp.blueprint.design.rig {
            w.preview_joint(r);
        }
    }
    w.restore.get_or_insert((driver.activity, driver.paused, driver.time_sec, driver.grip));
    if w.selected >= n && w.selected != 0 {
        w.select(0);
    }
    if n == 0 {
        w.mode = Mode::Bones;
    }
    w.page = w.page.min(n.saturating_sub(1) / PAGE);
    w.heatmap(&bp.blueprint);
    driver.activity = AnimationActivity::Idle;
    driver.paused = true;
    driver.grip = if w.mode == Mode::Pose { w.grip } else { 0. };
}
