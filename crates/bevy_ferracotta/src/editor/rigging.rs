//! A workspace inside Build, shared by the desktop and embedded Studio.
//! The HUD, pointer tools and scripts all commit ferracotta_core::rig::Change.
use super::*;
use bevy::tasks::{block_on, poll_once, AsyncComputeTaskPool, Task};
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
    Finish,
    Clips,
    Reduce,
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
    Reshape,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Field {
    Name,
    ClipName,
    Seconds,
    Retain,
    Detail,
    Softness,
    Stretch(usize),
    Turn(usize),
    Channel(usize),
    Pivot(usize),
    Bend(usize),
    Radius,
    Weight,
    Passes,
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
    Weld(bool),
    Fit,
    Fuse(bool),
    ClearPieces,
    Orient(bool),
    Transform(usize),
    Mask(Scope),
    Material(Option<SurfaceTexture>),
    Tint,
    Coat,
    Flood,
    Record,
    Hold(bool),
    Original(bool),
    EraseKey,
    Eyelids,
    Walk,
    Greet,
    LoadPose,
    NewClip,
    ShowPose,
    Extend,
    Play,
    StepClip(bool),
    StepKey(bool),
    GoKey(usize),
    KeyPage(i32),
    Toggle,
    Bind(bool),
    New(Primitive),
    Confirm,
    Cancel,
    Pick,
    Focus,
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
    WholePiece,
    Point,
    Apply,
    ReplaceClay,
    Center,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Scope {
    All,
    Bone,
    Shell,
    Brush,
}
pub(super) const PAGE: usize = 6;

pub(super) fn help(w: &Workspace, bp: &CreatureBlueprint) -> String {
    let text = if bp.design.rig.is_none() {
        "Bind whole form captures the visible parts together.\nBind body only leaves the other parts separate.\nBall, Box, Rod and Ring start a fresh form."
    } else {
        match w.mode {
            Mode::Clips => {
                "Save the current pose, then extend the clip to add a key.\n\
                Choose a key and click Edit pose to adjust its joints.\n\
                Replace updates that key. Hold in clip keeps a joint bent\n\
                through the entire motion."
            }
            Mode::Finish => {
                "Choose a material or mix a pigment.\n\
                Drag to brush, or fill a shell, a joint or the whole form.\n\
                Joint includes the points that follow it most strongly."
            }
            Mode::Reduce => {
                "Simplify removes triangles. Fuse clay joins overlapping pieces.\n\
                Use high detail for narrow gaps. Both tools renumber points and faces.\n\
                Undo restores the original."
            }
            Mode::Bones => {
                "Drag a joint to move its branch, or choose Pivot only.\n\
                Branch adds a joint. Grow clay adds a joint and clay around it.\n\
                Drag from a parent twice to make two separate tips.\n\
                Reparent connects a joint to a different parent."
            }
            Mode::Pose => {
                "Choose X, Y or Z and scroll over a joint, or drag the ring.\n\
                Set axes turns the joint frame on the resting model.\n\
                Use Local to isolate a joint or Hide to see the result.\n\
                After Edit pose, try Hold in clip to keep a finger still."
            }
            Mode::Weights if w.gesture == Gesture::Smooth => {
                "Brush across a stiff bend to share influence between neighbours.\n\
                Increase Passes for a softer transition.\n\
                Whole piece softens one connected surface per click.\n\
                Undo a stroke to compare."
            }
            Mode::Weights => {
                "Choose a joint, then paint its influence on the surface.\n\
                An amber ring spans more than one joint. Reduce Radius for a tighter stroke.\n\
                Whole piece sets one weight on all connected clay, including the back.\n\
                Set Weight to zero to erase influence."
            }
            Mode::Mesh => {
                "Move and Smooth follow the connected surface.\n\
                Split adds a vertex. Extrude pulls or recesses a face.\n\
                Click a shape to add clay. Reshape moves one connected piece.\n\
                Use Rebuild to join pieces or reduce the triangle count."
            }
        }
    };
    format!("Rig\n\n{text}\n\nPick joint reads the clay without editing it.\nFocus zooms to that joint. Frame fits the whole model.\nRight drag to orbit. Middle drag to pan.\nScroll away from joints to zoom.\n\nF1, Esc or click to close")
}

pub(super) fn hover_tip(w: &Workspace, bp: &CreatureBlueprint) -> Option<String> {
    if !w.open || w.drag.is_some() || w.prompt.is_some() || w.field.is_some() {
        return None;
    }
    let b = bp.design.rig.as_ref()?.bones.get(w.hover?)?;
    Some(if w.picking {
        let (_, weight) = bp.design.rig.as_ref()?.skin.get(w.vertex?)?.dominant()?;
        format!("{}   •   {:.0}%   •   Click to select", b.name, weight * 100.)
    } else if w.mode == Mode::Pose {
        format!("{}   •   {} {:.1}°   •   Scroll to bend", b.name, ["X", "Y", "Z"][w.axis], b.flex[w.axis])
    } else {
        b.name.clone()
    })
}

struct MeshPreview {
    selected: usize,
    error: Option<String>,
    edit: Option<Change>,
    pieces: Vec<usize>,
    weight_piece: Option<usize>,
    rig: Arc<rig::Rig>,
    source: Arc<ferracotta_core::SourceMesh>,
    view: Arc<CreatureBlueprint>,
}

// The worker owns a snapshot. Only the editor can publish the result into
// the active age and its undo history. Dropping this handle discards it.
struct Rebuild {
    before: CreatureBlueprint,
    task: Task<Result<CreatureBlueprint, String>>,
}

/// A hold has its own playhead. Comparing it with the original or cancelling
/// must leave the artist on the working pose and the original key time.
#[derive(Default)]
pub(super) struct HoldPreview {
    pub seconds: f32,
    pub original: bool,
    pub branch_len: usize,
    pub changed_keys: usize,
    pub adds_start: bool,
}

pub(super) struct Workspace {
    pub open: bool,
    pub mode: Mode,
    pub gesture: Gesture,
    pub selected: usize,
    pub page: usize,
    pub axis: usize,
    pub visibility: Visibility,
    pub picking: bool,
    focus: bool,
    pub weld: bool,
    pub fit: bool,
    pub transform: usize,
    pub stretch: [f32; 3],
    pub rotation: [f32; 3],
    pub retain: f32,
    pub fusing: bool,
    pub pieces: Vec<usize>,
    pub orienting: bool,
    pub detail: u16,
    pub softness: f32,
    pub channels: [u8; 3],
    pub material: Option<SurfaceTexture>,
    pub tint: bool,
    pub coat: bool,
    pub scope: Scope,
    pub flood: bool,
    pub shell: Option<usize>,
    pub clip_name: String,
    pub key_page: usize,
    pub seconds: f32,
    pub span: f32,
    pub playing: bool,
    pub preview_clip: bool,
    pub hold: HoldPreview,
    pub carry: bool,
    pub shape_center: [f32; 3],
    pub radius: f32,
    pub point: bool,
    pub weight: f32,
    pub passes: u8,
    pub whole_piece: bool,
    pub strength: f32,
    pub grip: f32,
    pub extrusion: f32,
    pub size: f32,
    pub heat: bool,
    pub prompt: Option<Change>,
    rebuild: Option<Rebuild>,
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
    preview: Option<MeshPreview>,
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
            picking: false,
            focus: false,
            weld: true,
            fit: false,
            transform: 0,
            stretch: [1.; 3],
            rotation: [0.; 3],
            retain: 0.42,
            fusing: false,
            pieces: Vec::new(),
            orienting: false,
            detail: 80,
            softness: 0.5,
            channels: [205, 128, 66],
            material: Some(SurfaceTexture::Metal),
            tint: false,
            coat: true,
            scope: Scope::Brush,
            flood: false,
            shell: None,
            clip_name: String::new(),
            key_page: 0,
            seconds: 0.,
            span: 1.,
            playing: false,
            preview_clip: false,
            hold: default(),
            carry: true,
            shape_center: [0.; 3],
            radius: 0.12,
            point: false,
            weight: 1.,
            passes: 4,
            whole_piece: false,
            strength: 0.5,
            grip: 1.,
            extrusion: 0.08,
            size: 0.24,
            heat: true,
            prompt: None,
            rebuild: None,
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
    pub fn clip<'a>(&self, bp: &'a CreatureBlueprint) -> Option<&'a rig::PoseClip> {
        bp.design.rig.as_ref()?.animations.iter().find(|c| c.name == self.clip_name)
    }
    pub fn timeline(&self, bp: &CreatureBlueprint) -> f32 {
        self.clip(bp).map_or(1., |c| c.duration().ceil()).max(self.span)
    }
    fn holding(&self) -> bool {
        matches!(self.prompt, Some(Change::Hold { .. }))
    }
    fn preview_hold(&mut self, bp: &CreatureBlueprint, branch: bool) {
        let Some((rig, clip)) = bp.design.rig.as_ref().zip(self.clip(bp)) else { return };
        let Ok(mask) = rig.branch_mask(self.selected) else { return };
        let selected: Vec<_> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &in_branch)| (i == self.selected || branch && in_branch).then_some(i))
            .collect();
        let mut preview = HoldPreview {
            branch_len: mask.iter().filter(|&&on| on).count(),
            adds_start: clip.keys.first().is_some_and(|k| k.time > 0.)
                && selected.iter().any(|&i| rig.bones[i].flex != [0.; 3]),
            ..default()
        };
        // Land on an informative frame even if the current key is unchanged.
        let mut largest = 0.;
        for key in &clip.keys {
            let difference = selected
                .iter()
                .map(|&i| {
                    let flex = rig.bones[i].flex;
                    (0..3).map(|axis| (key.angles[i][axis] - flex[axis]).abs()).sum::<f32>()
                })
                .sum::<f32>();
            if difference > 0. {
                preview.changed_keys += 1;
            }
            if difference > largest {
                largest = difference;
                preview.seconds = key.time;
            }
        }
        self.prompt =
            Some(Change::Hold { bone: rig.bones[self.selected].name.clone(), name: clip.name.clone(), branch });
        self.hold = preview;
        self.playing = false;
    }
    fn seek(&mut self, index: usize, seconds: f32) {
        self.key_page = index / PAGE;
        self.seconds = seconds;
        self.preview_clip = true;
        self.playing = false;
    }
    fn finish(&self, bp: &CreatureBlueprint, index: Option<usize>) -> Option<Change> {
        let mask = match self.scope {
            Scope::Brush => rig::Mask::Brush,
            Scope::Bone => rig::Mask::Bone(bp.design.rig.as_ref()?.bones.get(self.selected)?.name.clone()),
            Scope::Shell => rig::Mask::Shell(self.shell.or(index)?),
            Scope::All => rig::Mask::All,
        };
        let fill = self.flood && self.scope != Scope::Brush;
        Some(Change::Finish {
            mask,
            vertex: if fill { None } else { Some(index?) },
            radius: (!fill).then_some(self.brush()),
            rgb: self.tint.then_some(self.channels),
            surface: if self.coat { self.material } else { None },
            strength: self.strength,
        })
    }
    pub fn cancel(&mut self) {
        self.picking = false;
        self.focus = false;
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
        self.picking = false;
        self.selected = idx;
        self.page = idx / PAGE;
        self.field = None;
        self.wheel = None;
    }
    pub fn brush(&self) -> f32 {
        if self.point
            && (matches!(self.mode, Mode::Mesh | Mode::Weights)
                || self.mode == Mode::Finish && self.scope == Scope::Brush)
        {
            0.
        } else {
            self.radius
        }
    }
    pub fn working(&self) -> bool {
        self.rebuild.is_some()
    }
    fn begin_rebuild(&mut self, bp: &CreatureBlueprint, edit: &Change) -> bool {
        let Some(pool) = AsyncComputeTaskPool::try_get() else { return false };
        if cfg!(target_arch = "wasm32") || pool.thread_num() == 0 {
            return false;
        }
        let mut result = bp.clone();
        let change = edit.clone();
        self.prompt = Some(edit.clone());
        self.rebuild = Some(Rebuild {
            before: bp.clone(),
            task: pool.spawn(async move {
                rig::apply(&mut result, &change)?;
                Ok(result)
            }),
        });
        true
    }
    fn after_topology_change(&mut self, mode: Mode) {
        self.select(0);
        self.mode = mode;
        self.last_face = None;
        self.shell = None;
        self.gesture = Gesture::Move;
        self.last = None;
        self.pieces.clear();
    }
    fn targets_piece(&self) -> bool {
        self.mode == Mode::Weights && self.whole_piece
    }
    fn weight_edit(&self, vertex: usize, bone: &rig::Bone) -> Change {
        if self.gesture == Gesture::Smooth {
            Change::Soften { vertex, passes: self.passes, radius: (!self.whole_piece).then(|| self.brush()) }
        } else if self.whole_piece {
            Change::WeightPiece { vertex, bone: bone.name.clone(), value: self.weight }
        } else {
            Change::Weight { vertex, bone: bone.name.clone(), value: self.weight, radius: self.brush() }
        }
    }
    pub fn field_value(&self, bp: &CreatureBlueprint, f: Field) -> Option<f32> {
        let bone = || bp.design.rig.as_ref()?.bones.get(self.current(bp)?);
        Some(match f {
            Field::Name | Field::ClipName => return None,
            Field::Stretch(i) => self.stretch[i],
            Field::Turn(i) => self.rotation[i],
            Field::Retain => self.retain,
            Field::Detail => self.detail as f32,
            Field::Softness => self.softness,
            Field::Seconds => self.seconds,
            Field::Channel(i) => self.channels[i] as f32,
            Field::Pivot(i) => bone()?.position[i],
            Field::Bend(i) => self.angles(bone()?)[i],
            Field::VertexId => self.last.unwrap_or(0) as f32,
            Field::FaceId => self.last_face.unwrap_or(0) as f32,
            Field::Vertex(i) => bp.design.source.as_ref()?.vertices.get(self.last?)?[i],
            Field::Radius => self.radius,
            Field::Weight => self.weight,
            Field::Passes => self.passes as f32,
            Field::Strength => self.strength,
            Field::Grip => self.grip,
            Field::Extrusion => self.extrusion,
            Field::Size => self.size,
            Field::Center(axis) => self.shape_center[axis],
        })
    }
    pub fn range(field: Field) -> (f32, f32) {
        match field {
            Field::Bend(_) | Field::Turn(_) => (-180., 180.),
            Field::Channel(_) => (0., 255.),
            Field::Retain => (0.05, 0.95),
            Field::Detail => (24., 192.),
            Field::Passes => (1., 96.),
            Field::Seconds => (0., 60.),
            Field::Stretch(_) => (0.05, 8.),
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
        match field {
            Field::Radius | Field::Size | Field::Passes => v.sqrt(),
            Field::Center(_) => 0.5 + 0.5 * (2. * v - 1.).cbrt(),
            Field::Stretch(_) => (value.clamp(a, b) / a).ln() / (b / a).ln(),
            _ => v,
        }
    }
    pub fn measure(field: Field, t: f32) -> f32 {
        let (a, b) = Self::range(field);
        let t = t.clamp(0., 1.);
        let v = match field {
            Field::Radius | Field::Size | Field::Passes => a + (b - a) * t * t,
            Field::Center(_) => b * (2. * t - 1.).powi(3),
            Field::Stretch(_) => a * (b / a).powf(t),
            _ => a + (b - a) * t,
        };
        let scale = if matches!(field, Field::Bend(_) | Field::Detail | Field::Passes) { 1. } else { 1000. };
        (v * scale).round() / scale
    }

    fn angles(&self, bone: &rig::Bone) -> [f32; 3] {
        if self.orienting {
            bone.axes
        } else {
            bone.flex
        }
    }
    fn turn(&self, bone: String, degrees: [f32; 3]) -> Change {
        if self.orienting {
            Change::Orient { bone, degrees }
        } else {
            Change::Flex { bone, degrees }
        }
    }
    fn reshape(&self) -> Option<Change> {
        Some(Change::Reshape {
            vertex: self.last?,
            offset: self.shape_center,
            scale: self.stretch,
            rotation: self.rotation,
            fit: self.fit,
        })
    }

    pub fn preview_error(&self) -> Option<&str> {
        self.preview.as_ref()?.error.as_deref()
    }

    // Keep pending transforms, clip holds and the weight overlay out of history,
    // the form bank, exports and the game's accepted result.
    fn update_preview(&mut self, bp: &CreatureBlueprint) {
        let edit = if self.holding() {
            self.prompt.clone()
        } else if self.mode == Mode::Mesh && self.gesture == Gesture::Reshape {
            self.reshape()
        } else {
            None
        };
        if self.mode != Mode::Reduce
            || !self.fusing
            || self
                .preview
                .as_ref()
                .is_some_and(|p| !bp.design.source.as_ref().is_some_and(|s| Arc::ptr_eq(s, &p.source)))
        {
            self.pieces.clear();
        }
        if self.pieces.is_empty() && edit.is_none() && (self.mode != Mode::Weights || !self.heat) {
            self.preview = None;
            return;
        }
        let Some((rig, source)) = bp.design.rig.as_ref().zip(bp.design.source.as_ref()) else {
            self.preview = None;
            return;
        };
        let piece = self.hovered_weight_piece(source);
        let weight_piece = piece.map(|(id, _)| id);
        if self.preview.as_ref().is_some_and(|p| {
            p.selected == self.selected
                && p.edit == edit
                && p.pieces == self.pieces
                && p.weight_piece == weight_piece
                && Arc::ptr_eq(rig, &p.rig)
                && Arc::ptr_eq(source, &p.source)
                && p.view.core == bp.core
                && p.view.attachments == bp.attachments
        }) {
            return;
        }
        let mut v = bp.clone();
        v.variants = None;
        if let Some(change) = &edit {
            let error = rig::apply(&mut v, change).err();
            self.preview = Some(MeshPreview {
                error,
                selected: self.selected,
                edit,
                pieces: Vec::new(),
                weight_piece: None,
                rig: rig.clone(),
                source: source.clone(),
                view: Arc::new(v),
            });
            return;
        }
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
        if !self.pieces.is_empty() {
            let Ok(mask) = rig::piece_mask(mesh, &self.pieces) else {
                self.pieces.clear();
                self.preview = None;
                return;
            };
            for (rgb, selected) in mesh.colors.iter_mut().zip(mask) {
                *rgb = if selected { [255, 172, 71] } else { [105, 124, 142] };
            }
        } else {
            for (i, (rgb, skin)) in mesh.colors.iter_mut().zip(rig.skin.iter()).enumerate() {
                *rgb = if piece.is_some_and(|(_, active)| !active[i]) {
                    [66, 73, 78]
                } else {
                    heat_color(skin.influence(self.selected as u16))
                };
            }
        }
        if !rig.surfaces.is_empty() {
            Arc::make_mut(v.design.rig.as_mut().unwrap()).surfaces = Arc::default();
        }
        if !rig.emission.is_empty() {
            Arc::make_mut(v.design.rig.as_mut().unwrap()).emission = Arc::default();
        }
        self.preview = Some(MeshPreview {
            selected: self.selected,
            error: None,
            edit: None,
            pieces: self.pieces.clone(),
            weight_piece,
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
    if t.rig.holding() && t.rig.hold.original {
        return None;
    }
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
    commit_path(tools, history, bp, edit, first, &[])
}

fn commit_path(
    tools: &mut Tools,
    history: &mut StudioHistory,
    bp: &mut CreatureBlueprintComponent,
    edit: Change,
    first: bool,
    via: &[usize],
) -> bool {
    if let Change::Soften { radius: None, passes, .. } = &edit {
        // Keep individual brush strokes immediate. A whole model can
        // require millions of blends and should leave Cancel available.
        if bp.blueprint.design.source.as_ref().is_some_and(|s| s.vertices.len() * usize::from(*passes) > 200_000)
            && tools.rig.begin_rebuild(&bp.blueprint, &edit)
        {
            return false;
        }
    }
    let before = bp.blueprint.clone();
    if let Err(e) = rig::apply_stroke(&mut bp.blueprint, &edit, via) {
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
        Field::Name | Field::ClipName => return false,
        Field::Stretch(i) => w.stretch[i] = value,
        Field::Turn(i) => w.rotation[i] = value,
        Field::Retain => w.retain = value,
        Field::Detail => w.detail = value.round() as u16,
        Field::Softness => w.softness = value,
        Field::Channel(i) => {
            w.channels[i] = value.round() as u8;
            w.tint = true;
        }
        Field::Seconds => {
            w.seconds = value;
            w.span = w.span.max(value.ceil());
            w.playing = false;
            w.preview_clip = true;
        }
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
                if w.scope == Scope::Shell && (w.flood || w.shell.is_none()) {
                    w.shell = w.last;
                }
            } else {
                w.last_face = Some(value as usize);
            }
        }
        Field::Vertex(i) => {
            let Some(vertex) = w.last else {
                tools.notice = Some("Pick a point on the clay first".into());
                return false;
            };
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
                let mut degrees = w.angles(bone);
                degrees[i] = value;
                w.turn(bone.name.clone(), degrees)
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
            w.whole_piece = false;
        }
        Field::Passes => w.passes = value.round() as u8,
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
    if w.working() {
        if a == Action::Cancel {
            w.rebuild = None;
            w.prompt = None;
        }
        return;
    }
    let was_picking = w.picking;
    w.cancel();
    let rig = bp.blueprint.design.rig.as_deref();
    let bone = rig.and_then(|r| r.bones.get(w.selected));
    let mut edit = None;
    match a {
        Action::Toggle | Action::Slide(_) => {}
        Action::Pick => {
            w.picking = !was_picking;
            if w.gesture == Gesture::Reparent {
                w.gesture = Gesture::Move;
            }
        }
        Action::Focus => w.focus = true,
        Action::Bind(body_only) => w.prompt = Some(Change::Bind { body_only }),
        Action::New(shape) => w.prompt = Some(Change::New { shape }),
        Action::Cancel => {
            if w.holding() {
                w.playing = false;
            }
            w.field = None;
            w.prompt = None;
            w.gesture = Gesture::Move;
        }
        Action::Hold(branch) => w.preview_hold(&bp.blueprint, branch),
        Action::Original(original) => w.hold.original = original,
        Action::Confirm if w.holding() => {
            if w.preview_error().is_some() {
                return;
            }
            w.playing = false;
            edit = w.prompt.take();
            w.mode = Mode::Clips;
            w.seconds = w.hold.seconds;
            w.preview_clip = true;
        }
        Action::Confirm => {
            if let Some(pending) = w.prompt.take() {
                let rebuild = matches!(pending, Change::Reduce { .. } | Change::Fuse { .. });
                if rebuild && w.begin_rebuild(&bp.blueprint, &pending) {
                    return;
                }
                let mesh = rebuild || matches!(pending, Change::Shape { .. });
                w.after_topology_change(if mesh { Mode::Mesh } else { Mode::Bones });
                t.frame = true;
                edit = Some(pending);
            } else if let Some(field) = w.field.take() {
                if field.field == Field::ClipName {
                    let name = field.buffer.trim();
                    if name.is_empty()
                        || name.len() > 64
                        || ["walk", "greet", "flex"].iter().any(|n| n.eq_ignore_ascii_case(name))
                    {
                        t.notice = Some("Use 1–64 bytes. Walk, Greet and Flex are reserved.".into());
                        w.field = Some(field);
                        return;
                    }
                    if w.clip_name != name {
                        w.key_page = 0;
                        w.seconds = 0.;
                        w.span = 1.;
                    }
                    w.clip_name = name.into();
                    w.preview_clip = false;
                    w.playing = false;
                } else if field.field == Field::Name {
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
            w.whole_piece = false;
            w.orienting = false;
            w.playing = false;
            w.preview_clip = false;
            if mode == Mode::Clips && w.clip_name.is_empty() {
                w.clip_name =
                    rig.and_then(|r| r.animations.first()).map_or_else(|| "Clip 1".into(), |c| c.name.clone());
            }
            w.gesture = Gesture::Move;
            w.field = None;
            w.prompt = None;
            driver.grip = if mode == Mode::Pose { w.grip } else { 0. };
        }
        Action::Weld(weld) => w.weld = weld,
        Action::Fit => w.fit = !w.fit,
        Action::Fuse(fusing) => w.fusing = fusing,
        Action::ClearPieces => w.pieces.clear(),
        Action::Orient(orienting) => {
            w.orienting = orienting;
            driver.grip = if orienting { 0. } else { w.grip };
        }
        Action::Transform(i) => w.transform = i,
        Action::Mask(scope) => {
            w.scope = scope;
            w.shell = None;
            w.flood = scope != Scope::Brush;
        }
        Action::Material(surface) => {
            w.coat = true;
            w.material = surface;
            if surface.is_none() {
                w.tint = false;
            }
        }
        Action::Coat => {
            w.coat = !w.coat;
            if !w.coat {
                w.tint = true;
            }
        }
        Action::Tint => {
            w.tint = !w.tint;
            if !w.tint {
                w.coat = true;
            }
        }
        Action::Flood => w.flood = !w.flood,
        Action::NewClip => {
            let id = (1..)
                .find(|i| !rig.is_some_and(|r| r.animations.iter().any(|c| c.name == format!("Clip {i}"))))
                .unwrap();
            w.field = Some(entry::TextEntry::selected(Field::ClipName, format!("Clip {id}")));
            w.playing = false;
            w.preview_clip = false;
        }
        Action::ShowPose => {
            w.preview_clip = false;
            w.playing = false;
        }
        Action::Extend => {
            let last = w.clip(&bp.blueprint).and_then(|c| c.keys.last()).map_or(0., |k| k.time);
            w.seconds = (w.seconds.max(last) + 1.).min(60.);
            w.span = w.span.max(w.seconds.ceil());
            w.playing = false;
            w.preview_clip = false;
        }
        Action::Play if w.holding() => w.playing = !w.playing,
        Action::Play => {
            if let Some(clip) = w.clip(&bp.blueprint) {
                w.playing = !w.playing;
                w.preview_clip = true;
                if w.seconds >= clip.duration() {
                    w.seconds = 0.;
                }
            } else {
                t.notice = Some("Save a key first".into());
            }
        }
        Action::StepClip(next) => {
            if let Some(clips) = rig.map(|r| &r.animations).filter(|a| !a.is_empty()) {
                let i = clips.iter().position(|c| c.name == w.clip_name);
                let index =
                    i.map_or(0, |i| if next { (i + 1) % clips.len() } else { (i + clips.len() - 1) % clips.len() });
                w.clip_name = clips[index].name.clone();
                w.key_page = 0;
                w.span = 1.;
                w.seconds = 0.;
                w.preview_clip = true;
                w.playing = false;
            }
        }
        Action::KeyPage(delta) => {
            let count = w.clip(&bp.blueprint).map_or(0, |c| c.keys.len());
            let last = count.saturating_sub(1) / PAGE;
            // Browse from the visible page when the requested page no longer exists.
            w.key_page = w.key_page.min(last).saturating_add_signed(delta as isize).min(last);
        }
        Action::GoKey(i) => {
            if let Some(k) = w.clip(&bp.blueprint).and_then(|c| c.keys.get(i)) {
                w.seek(i, k.time);
            }
        }
        Action::StepKey(next) => {
            if let Some(c) = w.clip(&bp.blueprint) {
                let seconds = if w.holding() { w.hold.seconds } else { w.seconds };
                let key = if next {
                    c.keys.iter().position(|k| k.time > seconds).unwrap_or(0)
                } else {
                    c.keys.iter().rposition(|k| k.time < seconds).unwrap_or(c.keys.len().saturating_sub(1))
                };
                if let Some(k) = c.keys.get(key) {
                    if w.holding() {
                        w.hold.seconds = k.time;
                        w.playing = false;
                    } else {
                        w.seek(key, k.time);
                    }
                }
            }
        }
        Action::Eyelids | Action::Walk | Action::Greet => {
            let Some(clip) = w.clip(&bp.blueprint) else {
                t.notice = Some("Save a pose before assigning a clip".into());
                return;
            };
            edit = Some(if a == Action::Walk {
                Change::Walk { name: (!clip.walk).then(|| clip.name.clone()) }
            } else if a == Action::Greet {
                Change::Greet { name: (!clip.greet).then(|| clip.name.clone()) }
            } else {
                Change::Eyelids { name: (!clip.eyelids).then(|| clip.name.clone()) }
            });
        }
        Action::LoadPose | Action::Record | Action::EraseKey => {
            w.playing = false;
            let name = w.clip_name.clone();
            let time = w.seconds;
            edit = Some(match a {
                Action::Record => {
                    w.preview_clip = false;
                    Change::Key { name, time }
                }
                Action::EraseKey => Change::DeleteKey { name, time },
                _ => {
                    if w.clip(&bp.blueprint).is_none() {
                        t.notice = Some("Select a saved clip".into());
                        return;
                    }
                    w.mode = Mode::Pose;
                    w.grip = 1.;
                    w.preview_clip = false;
                    Change::Recall { name, time }
                }
            });
        }
        Action::Axis(axis) => w.axis = axis,
        Action::Show(visibility) => w.visibility = visibility,
        Action::Carry(carry) => w.carry = carry,
        Action::Gesture(op) => {
            w.whole_piece = false;
            if op == Gesture::Reshape {
                w.last = None;
                w.fit = false;
                w.shape_center = [0.; 3];
                w.stretch = [1.; 3];
                w.rotation = [0.; 3];
                w.transform = 1;
            }
            if matches!(op, Gesture::Place(_)) && !matches!(w.gesture, Gesture::Place(_)) {
                w.shape_center = bone.map_or([0.; 3], |b| b.position);
                w.stretch = [1.; 3];
                w.rotation = [0.; 3];
                w.transform = 0;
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
            let text = if field == Field::ClipName {
                w.clip_name.clone()
            } else if field == Field::Name {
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
                edit = Some(w.turn(b.name.clone(), [0.; 3]));
            }
        }
        Action::Heat => w.heat = !w.heat,
        Action::Point => {
            w.whole_piece = false;
            w.point = !w.point;
        }
        Action::WholePiece => {
            w.point = false;
            w.whole_piece = !w.whole_piece;
        }
        Action::Center | Action::ReplaceClay => {
            if let (Some(b), Gesture::Place(shape)) = (bone, w.gesture) {
                let replace = a == Action::ReplaceClay;
                let change = Change::Shape {
                    shape,
                    bone: b.name.clone(),
                    replace,
                    center: if replace { w.shape_center } else { b.position },
                    size: w.size,
                    scale: w.stretch,
                    rotation: w.rotation,
                };
                if replace {
                    w.prompt = Some(change);
                } else {
                    edit = Some(change);
                }
            }
        }
        Action::Apply => {
            // Rebuilding discards point numbers. An unselected point must never silently
            // target vertex zero when the panel switches back to Mesh.
            let vertex = w.last.filter(|&i| bp.blueprint.design.source.as_ref().is_some_and(|s| i < s.vertices.len()));
            let face =
                w.last_face.filter(|&i| bp.blueprint.design.source.as_ref().is_some_and(|s| i < s.triangles.len()));
            edit = match (w.mode, w.gesture) {
                (Mode::Reduce, _) => {
                    w.prompt = Some(if w.fusing {
                        Change::Fuse { detail: w.detail, smooth: w.softness, pieces: w.pieces.clone() }
                    } else {
                        Change::Reduce { fraction: w.retain }
                    });
                    None
                }
                (Mode::Finish, _) => {
                    let finish = w.finish(&bp.blueprint, vertex);
                    if finish.is_none() {
                        t.notice = Some("Click the clay to choose where to paint".into());
                    }
                    finish
                }
                (Mode::Weights, _) | (_, Gesture::Smooth) if vertex.is_none() => {
                    t.notice = Some("Pick a point on the clay or enter its number".into());
                    None
                }
                (Mode::Weights, _) => vertex.zip(bone).map(|(i, b)| w.weight_edit(i, b)),
                (_, Gesture::Smooth) => {
                    vertex.map(|vertex| Change::Smooth { vertex, radius: w.brush(), strength: w.strength })
                }
                (_, Gesture::Split | Gesture::Extrude) if face.is_none() => {
                    t.notice = Some("Click a triangle or enter its number".into());
                    None
                }
                (_, Gesture::Split) => face.map(|face| Change::Split { face }),
                (_, Gesture::Extrude) => face.map(|face| Change::Extrude { face, distance: w.extrusion }),
                (_, Gesture::Reshape) => {
                    if w.last.is_none() {
                        t.notice = Some("Click a piece of clay first".into());
                    }
                    w.reshape()
                }
                (_, Gesture::Place(shape)) => bone.map(|b| Change::Shape {
                    shape,
                    replace: false,
                    bone: b.name.clone(),
                    center: w.shape_center,
                    size: w.size,
                    scale: w.stretch,
                    rotation: w.rotation,
                }),
                _ => None,
            }
        }
    }
    if let Some(change) = edit {
        let reshape = matches!(change, Change::Reshape { .. });
        if !commit(t, history, bp, change, true) {
            return;
        }
        if reshape {
            t.rig.gesture = Gesture::Move;
            t.rig.preview = None;
        }
        // Keep the requested page on delete. The key list clamps it for display,
        // so Undo can reveal the restored key even when its page disappeared.
        if a == Action::Record || (a == Action::Confirm && t.rig.mode == Mode::Clips) {
            let w = &mut t.rig;
            w.key_page = w.clip(&bp.blueprint).map_or(0, |c| {
                c.keys.partition_point(|k| k.time < w.seconds).min(c.keys.len().saturating_sub(1)) / PAGE
            });
        }
    }
}

fn finish_rebuild(tools: &mut Tools, history: &mut StudioHistory, bp: &mut Mut<'_, CreatureBlueprintComponent>) {
    let w = &mut tools.rig;
    let Some(job) = w.rebuild.as_mut() else { return };
    if w.prompt.is_none() {
        // Switching form or restoring a document invalidates this edit.
        w.rebuild = None;
        return;
    }
    let Some(result) = block_on(poll_once(&mut job.task)) else { return };
    let job = w.rebuild.take().unwrap();
    let smoothing = matches!(w.prompt.take(), Some(Change::Soften { .. }));
    if bp.blueprint != job.before {
        tools.notice = Some("The form changed. Your newer edits were kept.".into());
        return;
    }
    let result = match result {
        Err(e) => {
            tools.notice = Some(e);
            return;
        }
        Ok(result) => result,
    };
    if result == job.before {
        return;
    }
    if !smoothing {
        let faces = |model: &CreatureBlueprint| model.design.source.as_ref().map_or(0, |s| s.triangles.len());
        tools.notice = Some(format!("{} → {} faces. Undo to compare.", faces(&job.before), faces(&result)));
        w.after_topology_change(Mode::Mesh);
        tools.frame = true;
    }
    history.push(job.before);
    bp.blueprint = result;
    bp.mark_dirty();
}

pub(super) fn update(
    mut state: ResMut<StudioState>,
    mut history: ResMut<StudioHistory>,
    mut commands: Commands,
    clock: Option<Res<Time>>,
    mut orbit: ResMut<StudioOrbitCamera>,
    mut subject: Query<
        (Entity, &mut CreatureBlueprintComponent, &mut CreatureAnimationDriver, Option<&crate::runtime::RigPlayback>),
        With<StudioCreatureRoot>,
    >,
) {
    let Ok((owner, mut bp, mut driver, playback)) = subject.single_mut() else {
        return;
    };
    let visible = state.tools.rig.open
        && state.active_tab == StudioTab::Sculpt
        && !state.tools.gallery
        && state.tools.import.is_none();
    if visible && state.tools.rig.working() {
        finish_rebuild(&mut state.tools, &mut history, &mut bp);
    }
    let w = &mut state.tools.rig;
    let holding = w.holding();
    if visible && (w.mode == Mode::Clips || holding) {
        if w.clip_name.is_empty() {
            w.clip_name = bp
                .blueprint
                .design
                .rig
                .as_ref()
                .and_then(|r| r.animations.first())
                .map_or_else(|| "Clip 1".into(), |c| c.name.clone());
            w.preview_clip = true;
        }
        if let Some(clip) = w.clip(&bp.blueprint).filter(|_| w.preview_clip || holding) {
            let seconds = if holding { &mut w.hold.seconds } else { &mut w.seconds };
            if w.playing {
                *seconds = (*seconds + clock.as_ref().map_or(0., |t| t.delta_secs())).rem_euclid(clip.duration());
            }
            let next = crate::runtime::RigPlayback { name: clip.name.clone(), seconds: *seconds };
            if playback != Some(&next) {
                commands.entity(owner).insert(next);
            }
        } else if playback.is_some() {
            commands.entity(owner).remove::<crate::runtime::RigPlayback>();
        }
    } else if playback.is_some() {
        commands.entity(owner).remove::<crate::runtime::RigPlayback>();
    }
    if !state.tools.rig.open {
        return;
    }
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
    w.update_preview(&bp.blueprint);
    driver.activity = AnimationActivity::Idle;
    driver.paused = true;
    driver.grip = match w.mode {
        Mode::Clips => 1.,
        Mode::Pose if !w.orienting => w.grip,
        _ => 0.,
    };
    if std::mem::take(&mut w.focus) && viewport::focus(&bp.blueprint, &driver, w.selected, &mut orbit) {
        state.tools.frame = false;
        state.tools.manual_view = true;
    }
}
