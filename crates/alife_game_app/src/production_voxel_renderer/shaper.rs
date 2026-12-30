//! Shaper controls are exclusive with creature care. A drag is a single undo step.
use super::*;
use alife_world::{shaping::Brush, FoodStage, FoodVariety, HeadlessWorld, Piece, Shape, Village, FLORA, STRUCTURES};
use bevy::{picking::Pickable, prelude::*, window::PrimaryWindow};
use landing::Landing;
use std::{collections::VecDeque, sync::Arc};
mod icons;
#[cfg(test)]
pub(super) mod input_tests;
mod landing;
mod models;
pub(super) mod notice;
mod selection;
mod tray;
pub(super) use tray::WheelInput;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tab {
    Build,
    Paths,
    Grow,
    Sculpt,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Tool {
    Build(usize),
    Grow(usize),
    Brush(Brush),
    Move,
    Copy,
    Remove,
}
impl Tool {
    fn modified(self, shift: bool) -> Self {
        if !shift {
            return self;
        }
        match self {
            Self::Brush(b) => Self::Brush(match b {
                Brush::Raise => Brush::Lower,
                Brush::Lower => Brush::Raise,
                Brush::Scoop => Brush::Pour,
                Brush::Pour => Brush::Scoop,
                Brush::Water | Brush::Spring => Brush::Drain,
                Brush::Drain => Brush::Water,
                // Only path finishes use Restore as their eraser (Shape::Path).
                Brush::Soil | Brush::Stone | Brush::Sand | Brush::Grass => Brush::Restore,
                Brush::Level | Brush::Smooth | Brush::Terrace | Brush::Ramp | Brush::Restore => b,
            }),
            _ => self,
        }
    }
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Action {
    Toggle,
    Tab(Tab),
    Tool(Tool),
    Turn(f32),
    Radius(f32),
    Power(f32),
    Soft,
    Grid,
    Snap,
    Undo,
    Redo,
    Page,
    Previous,
    Erase,
    Repeat,
    Cancel,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum HistoryRequest {
    Undo,
    Redo,
    CancelPreview,
}

type GrowArea = ([f32; 2], f32);

struct GrowthStep {
    village: Arc<Village>,
    last_entity: u64,
}

// Within the smallest brush, even for an off-grid seed at the corner of a grid cell.
// Widening a brush must never turn open ground into a tend target.
const ROOT_REACH: f32 = 0.72;

struct PlantRoot {
    id: u64,
    base: Vec2,
    name: String,
    loose: Option<Landing>,
}

#[derive(Default)]
struct Tending {
    root: Option<PlantRoot>,
    planted: u64,
    area: Option<GrowArea>,
    plants: Vec<u64>,
    dropped: Option<Landing>,
    percent: u8,
    dry: bool,
}

impl Tending {
    fn landing(&self) -> Option<Landing> {
        self.dropped.or_else(|| self.root.as_ref()?.loose)
    }

    fn follow(&mut self, v: &Village, area: GrowArea) {
        // Both gestures accelerate the entire area. Painting reports the
        // slowest plant, while a resumed hold reports just the chosen root.
        if self.root.is_some() || self.area == Some(area) {
            return;
        }
        self.area = Some(area);
        self.dropped = None;
        self.percent = 0;
        let ([x, z], radius) = area;
        let inside = |id: &u64| v.pieces.get(id).is_some_and(|p| (p.x - x).hypot(p.z - z) <= radius);
        self.plants.retain(|id| !v.growth.contains_key(id) && inside(id));
        self.plants.extend(v.growth.keys().copied().filter(inside));
    }

    fn finish_growth(&mut self, v: &Village, world: &HeadlessWorld, step: Option<GrowthStep>) {
        if let Some(root) = &mut self.root {
            if root.loose.is_some_and(|drop| !drop.present(world)) {
                root.loose = None;
            }
        }
        self.refresh(v);
        self.check_water(v, world);
        if self.dropped.is_some_and(|drop| !drop.present(world)) {
            self.dropped = None;
        }
        let Some(step) = step.filter(|s| v.growth.len() < s.village.growth.len()) else { return };
        // Only check plants that finished in this advance. A blocked landing
        // can leave the slot empty, or it can already hold an older harvest.
        for &id in &self.plants {
            if !step.village.growth.contains_key(&id) || v.growth.contains_key(&id) {
                continue;
            }
            let Some(fruit) = world.entity_id(&format!("village-fruit-{id}")) else { continue };
            if fruit.raw() <= step.last_entity {
                continue;
            }
            if let Some(drop) = Landing::witness(world, id, fruit) {
                self.dropped = Some(drop);
                break;
            }
        }
    }

    fn check_water(&mut self, v: &Village, world: &HeadlessWorld) {
        self.dry = self.percent < 100
            && self
                .plants
                .iter()
                .any(|id| v.growth.contains_key(id) && v.pieces.get(id).is_some_and(|p| p.needs_water(world)));
    }

    fn refresh(&mut self, v: &Village) {
        // The slowest plant determines when the hand can let go. Coarse
        // steps avoid rebuilding the whole tray for every frame of growth.
        if self.percent == 100 {
            return;
        }
        self.plants.retain(|id| v.pieces.contains_key(id));
        let progress = self.plants.iter().filter_map(|id| v.growth.get(id)).copied().reduce(f32::min);
        self.percent = progress.map_or(100, |p| ((p * 20.) as u8).min(19) * 5);
    }
}

struct BlockedPlacement {
    reason: String,
    center: Vec2,
    yaw: f32,
}

impl BlockedPlacement {
    fn new(reason: &str, p: &Piece) -> Self {
        Self { reason: reason.into(), center: Vec2::new(p.x, p.z), yaw: p.yaw }
    }
}

#[derive(Resource)]
pub(super) struct Tray {
    open: bool,
    toggle_key: &'static str,
    pub(super) readings: [Option<Rect>; 2],
    block: bool,
    wheel_idle: bool,
    right: Option<RightDrag>,
    turn_end: Option<(Vec2, Vec2)>,
    tab: Tab,
    tool: Tool,
    page: usize,
    yaw: f32,
    radius: f32,
    path_radius: f32,
    power: f32,
    soft: f32,
    grid: bool,
    snap: bool,
    erase: bool,
    repeat: bool,
    return_to_hand: bool,
    picked: Option<u64>,
    firing: Option<u64>,
    pointer: Option<Vec3>,
    preview: Option<(Piece, bool)>,
    status: String,
    blocked_placement: Option<BlockedPlacement>,
    placement_hit: Option<selection::Pick>,
    down: bool,
    stroke: bool,
    last: Option<Vec3>,
    sculpt_aim: Option<(bevy::shape::Ray3d, Vec2)>,
    level: Option<f32>,
    ramp: Option<Vec3>,
    hold: f32,
    undo: Vec<Arc<Village>>,
    redo: Vec<Arc<Village>>,
    history: VecDeque<HistoryRequest>,
    pending: Option<Shape>,
    growth: Option<GrowArea>,
    tending: Option<Tending>,
    // A hold begun on a root is never a painting or uprooting stroke.
    // Keep that intent even if the pointer leaves the plant between ticks.
    tend_only: bool,
    root_hit: Option<(Vec2, u64, Option<u64>)>,
    handoff: Option<(Landing, f64)>,
    elapsed: f32,
    last_update: Option<f64>,
    last_advance: Option<f64>,
    clay: f32,
    queued: Option<(Vec3, bool)>,
    selection: Option<selection::Pick>,
    release: Option<Vec3>,
    alternate: bool,
}
impl Default for Tray {
    fn default() -> Self {
        Self {
            open: false,
            toggle_key: "F9",
            readings: [None; 2],
            block: false,
            wheel_idle: false,
            right: None,
            turn_end: None,
            tab: Tab::Build,
            tool: Tool::Build(0),
            page: 0,
            yaw: 0.,
            radius: 2.8,
            path_radius: 1.4,
            power: 0.45,
            soft: 0.65,
            grid: false,
            snap: true,
            erase: false,
            repeat: false,
            return_to_hand: false,
            picked: None,
            firing: None,
            pointer: None,
            preview: None,
            status: String::new(),
            blocked_placement: None,
            placement_hit: None,
            down: false,
            stroke: false,
            last: None,
            sculpt_aim: None,
            level: None,
            ramp: None,
            hold: 0.,
            undo: vec![],
            redo: vec![],
            history: VecDeque::new(),
            pending: None,
            growth: None,
            tending: None,
            tend_only: false,
            root_hit: None,
            handoff: None,
            elapsed: 0.,
            last_update: None,
            last_advance: None,
            clay: 0.,
            queued: None,
            selection: None,
            release: None,
            alternate: false,
        }
    }
}
pub(super) fn install(app: &mut App) {
    models::install(app);
    app.init_resource::<Tray>()
        .add_systems(Update, notice::fade.after(edit))
        .add_systems(
            Update,
            interrupt.after(notice::fade).before(ProductionVoxelPresentationSet::RootReaders).run_if(station_open),
        )
        .add_systems(
            PostUpdate,
            landing::sync
                .after(bevy::transform::TransformSystems::Propagate)
                .after(bevy::camera::CameraUpdateSystems)
                .before(bevy::ui::UiSystems::Layout)
                .before(bevy::camera::visibility::VisibilitySystems::VisibilityPropagate),
        )
        .add_systems(
            Update,
            interrupt
                .in_set(ProductionVoxelPresentationSet::Input)
                .before(status_hud::collect_input)
                .run_if(not(menu::world_input_allowed)),
        )
        .add_systems(
            Update,
            (input, edit)
                .chain()
                .in_set(ProductionVoxelPresentationSet::Input)
                .before(status_hud::collect_input)
                .run_if(menu::world_input_allowed),
        )
        // Desktop hands the runtime back to the worker as soon as Update ends.
        // Publish the edited village and its ground together before that handoff.
        .add_systems(
            Update,
            (island::earthworks::sync, models::capture)
                .chain()
                .in_set(ProductionVoxelPresentationSet::AuthoritativeProjection),
        )
        .add_systems(
            PostUpdate,
            (tray::draw, models::project).chain().before(bevy::transform::TransformSystems::Propagate),
        );
}
/// A nearby kiln can sit flush with either side wall. This only chooses
/// the placement transform, so moving a Studio never drags another piece.
fn dock_kiln(p: &mut Piece, v: &Village) {
    let mut best = 0.60;
    let origin = Vec2::new(p.x, p.z);
    for studio in v.pieces.values().filter(|q| q.kind == "studio") {
        let (s, c) = studio.yaw.sin_cos();
        for side in [-1., 1.] {
            let wall = Vec2::new(studio.x, studio.z) + Vec2::new(c, -s) * side * (studio.extent()[0] + p.radius());
            let along = Vec2::new(s, c);
            let limit = (studio.extent()[1] - p.radius()).max(0.);
            let target = wall + along * (origin - wall).dot(along).clamp(-limit, limit);
            let distance = origin.distance(target);
            if distance < best {
                best = distance;
                p.x = target.x;
                p.z = target.y;
                p.yaw = studio.yaw;
            }
        }
    }
}
#[test]
fn kiln_aligns_only_with_nearby_studio_side_walls() {
    let mut v = Village::default();
    v.pieces
        .insert(1, Piece { kind: "studio".into(), x: 0., z: 0., yaw: std::f32::consts::FRAC_PI_2, scale: 1., born: 0 });
    for z in [-2.6, 2.6, 5.] {
        let mut kiln = Piece { kind: "egg_incubator_cradle".into(), x: 0., z, yaw: 0., scale: 1., born: 0 };
        dock_kiln(&mut kiln, &v);
        assert!((kiln.z.abs() - if z == 5. { 5. } else { 2.8 }).abs() < 0.001);
    }
}

impl Tray {
    pub(super) fn captured(&self) -> bool {
        self.open || self.block
    }
    pub(super) fn active(&self) -> bool {
        self.open
    }
    pub(super) fn hand_pose(&self) -> Option<(Vec3, usize)> {
        let at = self.pointer?;
        if !self.open || self.block {
            return None;
        }
        let tool = self.tool.modified(self.alternate);
        if matches!(tool, Tool::Brush(Brush::Scoop | Brush::Pour)) {
            Some((
                at + Vec3::Y * 2.,
                if self.down && tool == Tool::Brush(Brush::Pour) {
                    4
                } else if self.clay > 0. {
                    3
                } else {
                    2
                },
            ))
        } else {
            None
        }
    }
    fn finish_placement(&mut self) {
        if self.open && self.return_to_hand {
            self.act(Action::Toggle);
            // Consume just this edge. A placed Studio must not also open its editor.
            self.block = true;
        }
    }
    fn reset(&mut self) {
        self.return_to_hand = false;
        self.down = false;
        self.tend_only = false;
        self.stroke = false;
        self.last = None;
        self.sculpt_aim = None;
        self.firing = None;
        self.hold = 0.;
        self.growth = None;
        self.level = None;
    }
    fn clear_status(&mut self) {
        self.status.clear();
        self.blocked_placement = None;
        self.placement_hit = None;
        self.tending = None;
        self.root_hit = None;
        self.handoff = None;
    }
    fn landing(&self) -> Option<Landing> {
        self.tending.as_ref().and_then(Tending::landing).or_else(|| self.handoff.map(|(drop, _)| drop))
    }
    fn remember_landing(&mut self, drop: Landing) {
        self.handoff = Some((drop, self.last_update.unwrap_or_default() + 8.));
    }
    fn reset_clock(&mut self) {
        self.elapsed = 0.;
        self.last_advance = None;
    }
    fn advance_clock(&mut self, now: f64, active: bool) {
        if active {
            let dt = self.last_advance.replace(now).map_or(0., |last| clamp_step_seconds(now - last));
            self.elapsed = (self.elapsed + dt).min(0.6);
        } else {
            self.reset_clock();
        }
    }
    fn clear_gestures(&mut self) {
        self.right = None;
        self.turn_end = None;
        self.reset();
        self.cancel_move();
        self.selection = None;
        self.queued = None;
        self.release = None;
        self.pending = None;
        self.history.clear();
        self.preview = None;
        self.pointer = None;
        self.alternate = false;
        self.ramp = None;
        self.clear_status();
    }
    fn interrupt(&mut self) {
        self.wheel_idle = false;
        self.clear_gestures();
        self.reset_clock();
    }
    fn cancel_move(&mut self) -> bool {
        if self.picked.take().is_none() {
            return false;
        }
        // A move temporarily uses Build for its placement preview. Dropping
        // just the ID would silently turn the next click into a new copy.
        self.tool = Tool::Move;
        true
    }
    fn act(&mut self, a: Action) {
        self.right = None;
        self.turn_end = None;
        // A press awaiting the world has no snapshot on the undo stack yet.
        // Cancelling that edit must not ALSO undo the previous stroke.
        let unfinished = self.queued.is_some()
            || (!self.stroke && (self.pending.is_some() || self.picked.is_some() || self.ramp.is_some()));
        let landing = self.landing().filter(|_| self.open && self.tab == Tab::Grow);
        self.reset();
        self.selection = None;
        self.queued = None;
        self.release = None;
        self.preview = None;
        self.pointer = None;
        self.clear_status();
        if matches!(a, Action::Toggle | Action::Cancel) {
            self.history.clear();
            self.pending = None;
            self.alternate = false;
            self.erase = false;
        }
        match a {
            Action::Toggle => {
                self.open = !self.open;
                self.cancel_move();
                self.ramp = None;
            }
            Action::Cancel => {
                if !self.cancel_move() && self.ramp.take().is_none() {
                    self.open = false;
                }
            }
            Action::Tab(t) => {
                self.tab = t;
                self.page = 0;
                self.picked = None;
                self.erase = false;
                self.ramp = None;
                self.tool = match t {
                    Tab::Build => Tool::Build(0),
                    Tab::Grow => Tool::Grow(0),
                    Tab::Paths => Tool::Brush(Brush::Soil),
                    Tab::Sculpt => Tool::Brush(Brush::Raise),
                };
                if t == Tab::Paths {
                    self.radius = self.path_radius;
                }
            }
            Action::Tool(t) => {
                if matches!(t, Tool::Move | Tool::Copy | Tool::Remove) && self.tab != Tab::Build {
                    self.tab = Tab::Build;
                    self.page = 0;
                }
                self.tool = t;
                self.picked = None;
                self.ramp = None;
                self.level = None;
            }
            Action::Turn(d) => {
                self.yaw += d * if self.snap { std::f32::consts::PI / 12. } else { 0.045 };
            }
            Action::Radius(d) => {
                self.radius = (self.radius + d * 0.5).clamp(0.75, 24.);
                if self.tab == Tab::Paths {
                    self.path_radius = self.radius;
                }
            }
            Action::Power(d) => self.power = (self.power + 0.15 * d).clamp(0.1, 3.),
            Action::Soft => self.soft = if self.soft > 0.8 { 0.05 } else { self.soft + 0.3 },
            Action::Grid => self.grid = !self.grid,
            Action::Snap => self.snap = !self.snap,
            Action::Erase => self.erase = !self.erase,
            Action::Repeat => self.repeat = !self.repeat,
            Action::Previous => self.page = (self.page + tray::pages(self.tab) - 1) % tray::pages(self.tab),
            Action::Page => self.page = (self.page + 1) % tray::pages(self.tab),
            Action::Undo | Action::Redo => {
                self.pending = None;
                self.history.push_back(if a == Action::Redo {
                    HistoryRequest::Redo
                } else if unfinished {
                    HistoryRequest::CancelPreview
                } else {
                    HistoryRequest::Undo
                });
                self.cancel_move();
                self.ramp = None;
            }
        }
        if let Some(drop) = landing.filter(|_| !self.open) {
            self.remember_landing(drop);
        }
    }
    fn step_history(
        &mut self,
        request: HistoryRequest,
        current: Arc<Village>,
        restore: impl FnOnce(Arc<Village>) -> Result<(), &'static str>,
    ) -> &'static str {
        let (from, to, empty, done) = match request {
            HistoryRequest::CancelPreview => return "Unfinished edit cancelled.",
            HistoryRequest::Undo => (&mut self.undo, &mut self.redo, "Nothing to undo.", "Last edit undone."),
            HistoryRequest::Redo => (&mut self.redo, &mut self.undo, "Nothing to redo.", "Edit restored."),
        };
        let Some(next) = from.last() else { return empty };
        if let Err(reason) = restore(next.clone()) {
            return reason;
        }
        from.pop();
        to.push(current);
        done
    }

    fn record(&mut self, old: Arc<Village>) {
        if !self.stroke {
            if self.undo.len() >= 48 {
                self.undo.remove(0);
            }
            self.undo.push(old);
            self.stroke = true;
        }
        self.redo.clear()
    }
    fn surface_point(&self, surface: &alife_world::TerrainSurface, mut point: Vec3) -> Vec3 {
        if self.grid {
            point.x = point.x.round();
            point.z = point.z.round();
        }
        // Keep the clay hand and paint target on the bed at the snapped
        // coordinates. Level and Ramp also need the bed under a deck.
        if (self.grid && matches!(self.tool, Tool::Brush(_)))
            || matches!(self.tool, Tool::Brush(Brush::Level | Brush::Ramp))
        {
            point.y = surface.bed_height(point.x, point.z).unwrap_or(point.y);
        }
        point
    }

    fn leave_root(&mut self) {
        if self.tending.as_ref().is_some_and(|g| g.root.is_some()) {
            if let Some(drop) = self.tending.take().and_then(|g| g.landing()) {
                self.remember_landing(drop);
            }
        }
    }

    fn inspect_root(&mut self, world: &HeadlessWorld, at: Vec2) -> bool {
        let Some(v) = world.island_dressing_state().and_then(|s| s.village.as_deref()) else {
            self.leave_root();
            return false;
        };
        // A stem press was resolved against the displayed tree. A restore
        // or replacement during worker handoff must not turn it into paint
        // or redirect it to another plant at the same coordinates.
        let stale = self.root_hit.is_some_and(|(base, revision, _)| base == at && revision != v.revision);
        if self.tend_only && (self.last.is_none() || stale) {
            let valid = self.root_hit.is_some_and(|(base, revision, id)| {
                base == at
                    && revision == v.revision
                    && id.and_then(|id| v.pieces.get(&id)).is_some_and(|p| p.tree() && Vec2::new(p.x, p.z) == at)
            });
            if !valid {
                self.leave_root();
                self.down = false;
                return false;
            }
        }
        // Progress advances without a design revision. Cache misses too, and
        // refresh just the pointed plant from the live village after each step.
        let id = match self.root_hit {
            Some((p, revision, hit)) if p == at && revision == v.revision => hit,
            _ => {
                let hit = v
                    .pieces
                    .iter()
                    .filter_map(|(&id, p)| {
                        let d = at.distance_squared(Vec2::new(p.x, p.z));
                        (d <= ROOT_REACH * ROOT_REACH && p.plant()).then_some((id, d))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(id, _)| id);
                self.root_hit = Some((at, v.revision, hit));
                hit
            }
        };
        let Some((id, plant)) = id.and_then(|id| v.pieces.get(&id).map(|plant| (id, plant))) else {
            self.leave_root();
            return false;
        };
        let g = self.tending.get_or_insert_default();
        if g.root.as_ref().is_none_or(|r| r.id != id) {
            let dropped = g.dropped.filter(|drop| drop.plant == id);
            // An existing fruit is a location, never a new drop receipt.
            // Witness once on entry so a moved item cannot re-arm in place.
            let loose = if dropped.is_none() && !v.growth.contains_key(&id) {
                world.entity_id(&format!("village-fruit-{id}")).and_then(|fruit| Landing::witness(world, id, fruit))
            } else {
                None
            };
            let root = PlantRoot { id, base: Vec2::new(plant.x, plant.z), name: tray::name(&plant.kind), loose };
            *g = Tending { root: Some(root), plants: vec![id], dropped, ..default() };
            g.refresh(v);
            g.check_water(v, world);
            self.handoff = None;
            self.status.clear();
        }
        true
    }

    fn placement_reason(&mut self, world: &HeadlessWorld, p: &Piece, moving: Option<u64>, reason: &str) -> String {
        match reason {
            "Overlaps another structure" => {
                let v = world.village_snapshot();
                self.placement_hit
                    .take()
                    .and_then(|hit| hit.resolve(&v))
                    .filter(|&id| world.placement_blocked_by(p, moving, id))
                    .map_or_else(|| reason.into(), |id| format!("Overlaps {}", tray::name(&v.pieces[&id].kind)))
            }
            "Needs dry footing" if p.kind == "wooden_bridge" => "Set both ends on dry land".into(),
            "Needs dry footing" => "Corners need clear, dry land".into(),
            "Under water" if world.island_water_at(p.x, p.z).is_some() => "Water at the center".into(),
            "Under water" if world.terrain().is_some_and(|t| t.surface().obstacle_at(p.x, p.z, 0.2)) => {
                "Obstacle at the center".into()
            }
            _ => reason.into(),
        }
    }

    fn aim(&mut self, world: &alife_world::HeadlessWorld, pos: Vec3, press: bool, alternate: bool) {
        self.pointer = Some(pos);
        let center = [pos.x, pos.z];
        if self.pending.is_some() {
            return;
        }
        match self.tool.modified(alternate) {
            Tool::Build(i) => {
                let scale =
                    self.picked.and_then(|id| world.village_snapshot().pieces.get(&id).map(|p| p.scale)).unwrap_or(1.);
                let mut p = Piece { kind: STRUCTURES[i].into(), x: pos.x, z: pos.z, yaw: self.yaw, scale, born: 0 };
                if p.kind == "egg_incubator_cradle" && self.snap && !self.grid {
                    dock_kiln(&mut p, &world.village_snapshot());
                    self.pointer = Some(Vec3::new(p.x, pos.y, p.z));
                }
                let check = world.preview_piece(&p, self.picked);
                self.preview = Some((p.clone(), check.is_ok()));
                if press || self.firing.is_none() {
                    self.status = match check {
                        Ok(n) if self.picked.is_some() => {
                            format!("Move {}   /   Clears {}   /   Click to set", tray::name(&p.kind), n)
                        }
                        Ok(n) => {
                            let name = tray::name(&p.kind);
                            let seconds = Village::duration(&p);
                            if n == 0 {
                                format!("{name} / Click to place / {seconds:.0}s")
                            } else {
                                format!("{name} / Clears {n} / Click to place")
                            }
                        }
                        Err(e) => self.placement_reason(world, &p, self.picked, e),
                    };
                }
                if press {
                    match check {
                        Ok(_) => self.pending = Some(Shape::Place(p, self.picked)),
                        Err(_) => self.blocked_placement = Some(BlockedPlacement::new(&self.status, &p)),
                    }
                }
                if !press || check.is_err() {
                    self.placement_hit = None;
                }
            }
            Tool::Remove | Tool::Move | Tool::Copy => {
                let v = world.village_snapshot();
                self.preview = None;
                let selected = match self.selection.take() {
                    _ if world.player_held_object().is_some() => None,
                    Some(pick) => pick.resolve(&v),
                    None => selection::footprint(&v, pos),
                };
                if let Some((id, p)) = selected.and_then(|id| v.pieces.get(&id).map(|p| (id, p))) {
                    self.preview = Some((p.clone(), self.tool != Tool::Remove));
                    let action = match self.tool {
                        Tool::Remove => "remove",
                        Tool::Copy => "copy",
                        _ => "move",
                    };
                    let name = tray::name(&p.kind);
                    self.status = if let Some(progress) = v.forming.get(&id) {
                        let percent = (progress * 100.).floor();
                        if self.tool == Tool::Move {
                            format!("{name} / {percent:.0}% built / Click to move\nShift + hold to build faster")
                        } else {
                            format!("{name}   /   {percent:.0}% built   /   Click to {action}")
                        }
                    } else if self.tool == Tool::Move && matches!(p.kind.as_str(), "studio" | "egg_incubator_cradle") {
                        format!("{name} / Click to move / Esc then click to use")
                    } else {
                        format!("{name}   /   Click to {action}")
                    };
                    if press {
                        if self.tool == Tool::Move && alternate {
                            // Resume the existing build. Even if it finished between
                            // the press and the worker handoff, never pick it up.
                            if v.forming.contains_key(&id) {
                                self.firing = self.down.then_some(id);
                            } else {
                                self.status = format!("{name} / Built / Release Shift to move");
                            }
                        } else if self.tool == Tool::Remove {
                            self.pending = Some(Shape::Remove(id))
                        } else if let Some(i) = STRUCTURES.iter().position(|k| *k == p.kind) {
                            self.picked = (self.tool == Tool::Move).then_some(id);
                            self.tool = Tool::Build(i);
                            self.page = i / 6;
                            self.yaw = p.yaw;
                            self.down = false;
                        }
                    }
                } else {
                    self.status = match self.tool {
                        Tool::Move => "Move selected / Pick a card to build",
                        Tool::Copy => "Click a building to copy it.",
                        _ => "Click a building to remove it.",
                    }
                    .into()
                }
            }
            Tool::Grow(i) => {
                let erase = self.erase || alternate;
                if erase {
                    self.leave_root();
                } else if !self.down || press || self.tend_only {
                    // Only a stroke starting on a root can resume. A painting
                    // drag crossing a plant keeps its normal spacing and Undo.
                    if self.inspect_root(world, pos.xz()) {
                        if self.down {
                            self.tend_only = true;
                            self.growth = Some((center, self.radius));
                            self.last.get_or_insert(pos);
                        }
                        return;
                    }
                }
                if self.tend_only {
                    self.growth = None;
                    return;
                }
                if !self.down {
                    return;
                }
                if !erase {
                    self.growth = Some((center, self.radius));
                }
                if self.last.is_none_or(|p| (p - pos).length() > self.radius * 0.44) {
                    self.pending = Some(Shape::Grow {
                        center,
                        radius: self.radius,
                        density: self.power * 1.6,
                        erase,
                        kind: if i == 0 { "mixed" } else { FLORA[i - 1] }.into(),
                    });
                    self.last = Some(pos);
                }
            }
            Tool::Brush(tool) => {
                if !self.down {
                    return;
                }
                if self.hold > 0. && !press {
                    return;
                }
                if self.tab == Tab::Paths {
                    if self.last.is_some_and(|q| q.xz().distance(pos.xz()) < self.radius * 0.18) {
                        return;
                    }
                    self.pending = Some(Shape::Path {
                        tool,
                        start: self.last.map_or(center, |p| p.xz().to_array()),
                        end: center,
                        radius: self.radius,
                    });
                    self.last = Some(pos);
                    self.hold = 0.075;
                    return;
                }
                if tool == Brush::Restore && self.last.is_some_and(|q| q.distance(pos) < self.radius * 0.18) {
                    return;
                }
                if tool == Brush::Ramp {
                    if press {
                        self.down = false;
                        if let Some(start) = self.ramp {
                            if start.xz() == pos.xz() {
                                return;
                            }
                            self.pending = Some(Shape::Ramp {
                                start: start.xz().to_array(),
                                end: center,
                                radius: self.radius,
                                softness: self.soft,
                            });
                        } else {
                            self.ramp = Some(pos);
                        }
                    }
                    return;
                }
                let target = if tool == Brush::Level { *self.level.get_or_insert(pos.y) } else { pos.y };
                self.pending = Some(Shape::Paint {
                    center,
                    radius: self.radius,
                    strength: self.power,
                    softness: self.soft,
                    target,
                    tool,
                });
                self.hold = 0.075;
            }
        }
    }
}

fn clamp_step_seconds(delta: f64) -> f32 {
    if delta.is_finite() {
        delta.clamp(0., 0.25) as f32
    } else {
        0.
    }
}

fn interrupt(mut tray: ResMut<Tray>) {
    tray.interrupt();
    tray.block = false;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClockPolicy {
    focused: bool,
    island_v2: bool,
    opening: bool,
    loading: bool,
    menu_blocked: bool,
    station_open: bool,
    conversation_blocked: bool,
    held_object: bool,
    paused: bool,
    failed: bool,
    tray_open: bool,
}

impl ClockPolicy {
    fn blocks_input(self) -> bool {
        !self.focused
            || !self.island_v2
            || self.opening
            || self.loading
            || self.menu_blocked
            || self.station_open
            || self.conversation_blocked
    }

    fn allows_advance(self) -> bool {
        if self.blocks_input() || self.failed {
            return false;
        }
        !self.paused || (self.tray_open && !self.held_object)
    }
}

// Button edges run in Update. The camera also sees motion in PostUpdate
// between worker ticks, including drags that return to their starting point.
struct RightDrag {
    origin: Vec2,
    moved: bool,
    turn: bool,
    panel: Vec<Rect>,
}

impl RightDrag {
    fn sample(&mut self, p: Vec2) {
        // Match the four logical pixels used by the ground grip.
        self.moved |= p.distance_squared(self.origin) >= 16.;
        self.turn &= !self.panel.iter().any(|r| r.contains(p));
    }
}

impl Tray {
    pub(super) fn stop_turn(&mut self) {
        self.turn_end = None;
        if let Some(right) = &mut self.right {
            right.turn = false;
        }
    }

    pub(super) fn turn_sample(&mut self, cursor: Option<Vec2>) -> Option<(Vec2, Vec2)> {
        if let Some(end) = self.turn_end.take() {
            return Some(end);
        }
        let right = self.right.as_mut()?;
        let at = cursor?;
        right.sample(at);
        right.turn.then_some((right.origin, if right.moved { at } else { right.origin }))
    }

    #[allow(clippy::too_many_arguments)]
    fn right_input(
        &mut self,
        events: &[&bevy::window::WindowEvent],
        window: Entity,
        win: &Window,
        scale: f32,
        down: bool,
        up: bool,
        allowed: bool,
        over_control_at: impl FnOnce(Vec2) -> bool,
    ) {
        use bevy::window::WindowEvent;
        let mut cursor = None;
        let mut started = !down;
        let mut right = self.right.take().filter(|_| !down);
        let begin = |origin| RightDrag {
            origin,
            moved: false,
            turn: allowed,
            panel: tray::layout(self, win.size() / scale)
                .into_iter()
                .map(|b| Rect::from_corners(b.rect.min * scale, b.rect.max * scale))
                .collect(),
        };
        let mut events = events.iter().copied();
        while let Some(event) = events.next() {
            match event {
                WindowEvent::CursorMoved(m) if m.window == window => {
                    if started {
                        if down && right.is_none() {
                            right =
                                Some(begin(cursor.or_else(|| m.delta.map(|d| m.position - d)).unwrap_or(m.position)));
                        }
                        if let Some(r) = &mut right {
                            r.sample(m.position);
                        }
                    }
                    cursor = Some(m.position);
                }
                WindowEvent::MouseButtonInput(b) if b.window == window && b.button == MouseButton::Right => {
                    if b.state.is_pressed() {
                        started = true;
                    } else if started {
                        // Movement after button-up is not part of a click.
                        if cursor.is_none() {
                            cursor = events.find_map(|event| match event {
                                WindowEvent::CursorMoved(m) if m.window == window => m.delta.map(|d| m.position - d),
                                _ => None,
                            });
                        }
                        break;
                    }
                }
                WindowEvent::CursorLeft(e) if e.window == window => return,
                WindowEvent::WindowFocused(e) if e.window == window && !e.focused => return,
                _ => {}
            }
        }
        let Some(at) = cursor.or_else(|| win.cursor_position()) else { return };
        let mut right = match right {
            Some(r) => r,
            None if down => begin(at),
            None => return,
        };
        if down {
            // Hover describes the frame end. A HUD press owns both the
            // drag and the tap, even if it has already reached the grass.
            if over_control_at(right.origin) {
                return;
            }
            right.sample(right.origin);
        }
        right.sample(at);
        if !up {
            self.right = Some(right);
        } else if !right.moved {
            self.act(Action::Cancel);
        } else if right.turn {
            self.turn_end = Some((right.origin, at));
        }
    }
}

#[derive(bevy::ecs::system::SystemParam)]
struct StationPointer<'w, 's> {
    events: MessageReader<'w, 's, bevy::window::WindowEvent>,
    stage: Option<Res<'w, models::Stage>>,
    view: Query<'w, 's, (&'static Camera, &'static GlobalTransform), With<Fvr03ProductionVoxelCamera>>,
    frame: Option<Res<'w, LiveBrainPresentationFrameResource>>,
    surface: Res<'w, creature_grounding::RenderedTerrainSurface>,
    review: Option<Res<'w, graphics_capture::ReviewPointer>>,
    conversation: Option<Res<'w, ProductionConversationLineageUiState>>,
    ux: Option<Res<'w, Fvr05ProductionUxStateResource>>,
    schedule: Option<Res<'w, ProductionGpuBrainTickScheduleResource>>,
    studio: Option<Res<'w, bevy_ferracotta::StudioSession>>,
    opening: Option<Res<'w, island::Opening>>,
    menu: Option<Res<'w, menu::MenuState>>,
    load_request: Option<Res<'w, ProductionRuntimeLoadRequest>>,
}

impl StationPointer<'_, '_> {
    fn clock_policy(
        &self,
        focused: bool,
        island_v2: bool,
        kiln_active: bool,
        held_object: bool,
        tray_open: bool,
    ) -> ClockPolicy {
        let (paused, failed) = match self.schedule.as_deref() {
            Some(schedule) => (schedule.is_paused(), schedule.performance_failed()),
            None => (self.ux.as_deref().is_some_and(|u| u.settings.paused), false),
        };
        ClockPolicy {
            focused,
            island_v2,
            opening: self.opening.is_some(),
            loading: self.load_request.as_deref().is_some_and(|r| r.pending),
            menu_blocked: self
                .menu
                .as_deref()
                .is_some_and(|m| menu::captures_input_state(m) || menu::is_captured(m) || menu::quit_captures_input(m)),
            station_open: kiln_active || self.studio.as_deref().is_some_and(bevy_ferracotta::StudioSession::is_open),
            conversation_blocked: self
                .conversation
                .as_deref()
                .is_some_and(ProductionConversationLineageUiState::blocks_world_shortcuts),
            held_object,
            paused,
            failed,
            tray_open,
        }
    }
}

// The desktop worker can consume Pause or defer Menu before Update. Give
// the closed toggle first refusal even on its very first frame of hover.
pub(super) fn toggle_press_pending(world: &mut World) -> bool {
    use bevy::window::WindowEvent;
    if !world.contains_resource::<Tray>()
        || !world.get_resource::<ButtonInput<MouseButton>>().is_some_and(|m| m.just_pressed(MouseButton::Left))
    {
        return false;
    }
    let Ok((window, win)) = world.query_filtered::<(Entity, &Window), With<PrimaryWindow>>().single(world) else {
        return false;
    };
    let Some(events) = world.get_resource::<Messages<WindowEvent>>() else { return false };
    let scale = world.get_resource::<bevy::ui::UiScale>().map_or(1., |s| s.0);
    let layout = tray::interactive_layout(world.resource::<Tray>(), win.size() / scale, world.get_resource());
    let owns = |at: Vec2| layout.iter().any(|tile| tile.rect.contains(at / scale));
    // A temporary reader can also see the previous batch. A second quick
    // press on the HUD alone must not force a synchronous worker handoff.
    let mut reader = events.get_cursor();
    let mut samples = reader.read(events);
    while let Some(at) = left_press_position(&mut samples, window) {
        if owns(at) {
            return true;
        }
    }
    win.cursor_position().is_some_and(owns)
}

// A whole excursion can arrive between two grass samples. Only inspect
// motion belonging to this stroke, never the approach or motion after lift.
fn stroke_interrupted(
    events: &[&bevy::window::WindowEvent],
    window: Entity,
    pressed: bool,
    blocked: impl Fn(Vec2) -> bool,
) -> bool {
    use bevy::window::WindowEvent;
    let mut held = !pressed;
    for event in events {
        match event {
            WindowEvent::MouseButtonInput(b) if b.window == window && b.button == MouseButton::Left => {
                if held && !b.state.is_pressed() {
                    break;
                }
                held = b.state.is_pressed();
            }
            WindowEvent::CursorLeft(e) if held && e.window == window => return true,
            WindowEvent::CursorMoved(m) if held && m.window == window && blocked(m.position) => return true,
            _ => {}
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn input(
    mut t: ResMut<Tray>,
    mut workshop: ResMut<hearthling::ferracotta::kiln::Kiln>,
    mut pointer: StationPointer,
    controls: PointerControls,
    time: Res<Time<Real>>,
    mut keys: ResMut<ButtonInput<KeyCode>>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    mut mouse: ResMut<ButtonInput<MouseButton>>,
    ui: Option<Res<bevy::ui::UiScale>>,
    windows: Query<(Entity, &Window), With<PrimaryWindow>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    mut follow: Option<ResMut<Fvr04ProductionCreatureFollowResource>>,
    hand: Option<Res<god_hand::HandInteraction>>,
    mut travel: camera_navigation::CameraTravel,
    mut commands: Commands,
) {
    let Ok((window, win)) = windows.single() else {
        t.interrupt();
        t.block = false;
        return;
    };
    t.wheel_idle = false;
    // Desktop can present several frames between authoritative updates.
    let now = time.elapsed_secs_f64();
    let dt = t.last_update.replace(now).map_or(0., |last| clamp_step_seconds(now - last));
    if t.handoff.is_some_and(|(_, until)| now >= until) {
        t.handoff = None;
    }
    t.hold = (t.hold - dt).max(0.);
    t.block = false;
    t.growth = None;
    // Single source of truth for focus, menu/station/overlay blocking, and shaping pause.
    let mut policy = pointer.clock_policy(
        win.focused,
        terrain.as_ref().is_some_and(|s| island::is_v2(&s.0)),
        workshop.active(),
        hand.as_ref().is_some_and(|h| h.held.is_some()),
        t.open,
    );
    let frame_events: Vec<_> = pointer.events.read().collect();
    if frame_events
        .iter()
        .any(|e| matches!(e, bevy::window::WindowEvent::WindowFocused(f) if f.window == window && !f.focused))
    {
        policy.focused = false;
    }
    if policy.blocks_input() {
        t.interrupt();
        return;
    }
    // Handle input gestures inside a closure so every early exit converges on one
    // clock update reflecting the final `t.open` for this frame.
    let handle_input = || {
        // Shaper runs before mouse selection. Use the same button-down sample as the
        // hand even when a press and a drag arrive in one batch.
        let pressed = mouse.just_pressed(MouseButton::Left);
        // Consume both edges before the ordinary hand and toy gesture readers.
        let right_down = t.open && mouse.clear_just_pressed(MouseButton::Right);
        let right_up = t.open && mouse.clear_just_released(MouseButton::Right) && !mouse.pressed(MouseButton::Right);
        let right = t.open && (right_down || right_up || mouse.pressed(MouseButton::Right));
        let painting = matches!(t.tool, Tool::Brush(_) | Tool::Grow(_));
        let mut edge_shift = None;
        let mut closed_drag = None;
        // A stroke can end and an orbit start in one update. ButtonInput
        // alone can't distinguish that sequence from a two-button cancel.
        let left = mouse.pressed(MouseButton::Left);
        let released_before_turn =
            right_down && t.right.is_none() && !pressed && !left && mouse.just_released(MouseButton::Left) && {
                let mut edges = frame_events.iter().filter_map(|event| match event {
                    bevy::window::WindowEvent::MouseButtonInput(b)
                        if b.window == window && matches!(b.button, MouseButton::Left | MouseButton::Right) =>
                    {
                        Some((b.button, b.state.is_pressed()))
                    }
                    _ => None,
                });
                edges.next() == Some((MouseButton::Left, false)) && edges.next() == Some((MouseButton::Right, true))
            };
        let press_at = if right && !released_before_turn {
            None
        } else if t.open && painting && (pressed || mouse.just_released(MouseButton::Left)) {
            // Grow and Paths finish with the last held modifier. Only Sculpt
            // samples Shift again on button-up. All three stop at that position.
            if pressed || t.tab == Tab::Sculpt {
                edge_shift = shift_at_button(&frame_events, window, MouseButton::Left, pressed, &keys);
            }
            if pressed || (t.down && win.cursor_position().is_some()) {
                let point = left_button_position(frame_events.iter().copied(), window, pressed);
                // With no prior position or delta, a move after button-up can't
                // locate the release. Keep the last stroke sample in that case.
                if !pressed
                    && t.tab != Tab::Sculpt
                    && point.is_none()
                    && frame_events.iter().any(|e| {
                        matches!(e, bevy::window::WindowEvent::CursorMoved(m) if m.window == window && m.delta.is_none())
                    })
                {
                    t.down = false;
                }
                point
            } else {
                None
            }
        } else if !t.open && !pressed && !mouse.pressed(MouseButton::Left) && mouse.just_pressed(MouseButton::Right) {
            closed_drag = win.cursor_position().and_then(|at| right_button_press(&frame_events, window, at, &keys));
            None
        } else if pressed {
            left_press_position(frame_events.iter().copied(), window)
        } else {
            None
        };
        let finishing = !left
            && !pressed
            && t.down
            && mouse.just_released(MouseButton::Left)
            && painting
            && t.tool != Tool::Brush(Brush::Ramp)
            && (t.last.is_some() || t.queued.is_some());
        use crate::player_settings::GameAction::ToggleShaper;
        let settings = settings.as_deref();
        if policy.held_object {
            // A blocked shortcut must leave the Hand's click or drag intact.
            if !t.open
                && !ux_input::system_chord(&keys)
                && settings_runtime::is_action_just_pressed(settings, &keys, ToggleShaper)
            {
                notice::carry(&mut commands, hand.as_deref());
            }
            t.clear_gestures();
            return;
        }
        if !left && t.return_to_hand && !pressed {
            t.finish_placement();
            return;
        }
        if !left {
            t.down = false;
            if !finishing && t.queued.is_none() && t.release.is_none() {
                t.reset();
            }
        }
        t.toggle_key = settings.map_or("F9", |s| s.first_key_label(ToggleShaper));
        // While editing, rotate, grid and brush size keep their local meanings.
        // The close button and Escape are always available in that case.
        let mut toggle = false;
        if !ux_input::system_chord(&keys) {
            for key in settings_runtime::action_keys(settings, ToggleShaper) {
                if t.open && matches!(key, KeyCode::KeyR | KeyCode::KeyG | KeyCode::BracketLeft | KeyCode::BracketRight)
                {
                    continue;
                }
                toggle |= keys.clear_just_pressed(key);
            }
        }
        if toggle {
            t.act(Action::Toggle);
            if t.open {
                travel.interrupt();
            }
            t.block = true;
            return;
        }
        t.turn_end = None;
        if !right {
            t.right = None;
        }
        let abort = !released_before_turn
            && (right_down || t.right.is_some())
            && (pressed || left || mouse.just_released(MouseButton::Left));
        if t.open && (keys.clear_just_pressed(KeyCode::Escape) || abort) {
            if abort {
                mouse.clear_just_pressed(MouseButton::Left);
            }
            t.act(Action::Cancel);
            t.block = true;
            return;
        }
        let scale = ui.map_or(1., |s| s.0);
        let over_control_at =
            |at| pointer.view.single().is_ok_and(|(camera, _)| over_pointer_control(&controls, camera, at));
        if right {
            let allowed = !fvr05_overlay_modifier_pressed(&keys)
                && !mouse.pressed(MouseButton::Middle)
                && controls.iter().all(|(p, ..)| *p == UiPointer::None)
                && hand.as_ref().is_none_or(|h| h.leading.is_none());
            t.right_input(&frame_events, window, win, scale, right_down, right_up, allowed, over_control_at);
            if t.right.is_none() && t.turn_end.is_none() {
                t.block = true;
                return;
            }
        }
        if runtime.is_some() {
            t.preview = None;
            t.pointer = None;
        }
        let shift = keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
        if t.open {
            if let Some(f) = follow.as_mut() {
                f.enabled = false;
            }
            let ctrl = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
            for (key, a) in [
                (KeyCode::BracketLeft, Action::Radius(-1.)),
                (KeyCode::BracketRight, Action::Radius(1.)),
                (KeyCode::KeyR, Action::Turn(if shift { -1. } else { 1. })),
                (KeyCode::Delete, Action::Tool(Tool::Remove)),
                (KeyCode::KeyG, Action::Grid),
            ] {
                if keys.clear_just_pressed(key) {
                    t.act(a)
                }
            }
            if ctrl && keys.clear_just_pressed(KeyCode::KeyZ) {
                t.act(Action::Undo)
            }
            if ctrl && keys.clear_just_pressed(KeyCode::KeyY) {
                t.act(Action::Redo)
            }
        }
        let Some(cursor) = press_at.or_else(|| win.cursor_position()) else {
            t.leave_root();
            if t.down || finishing {
                t.clear_gestures();
            }
            return;
        };
        let size = Vec2::new(win.width(), win.height()) / scale;
        let layout = tray::interactive_layout(&t, size, travel.dock.as_deref());
        // The closed toggle is drawn with Pickable::IGNORE and uses this layout.
        if closed_drag
            .is_some_and(|p| layout.iter().any(|b| b.rect.contains(p.origin / scale) || b.rect.contains(p.at / scale)))
        {
            t.block = true;
            return;
        }
        let hit = layout.iter().rev().find(|b| b.rect.contains(cursor / scale));
        // Picking assigns a batched press to the final hover. Only override it
        // for a known Shaper press that moved onto a real control. Keep hover
        // blocking for holds, uncertain samples and ordinary closed-hand input.
        let hovered = (t.open || pressed) && controls.iter().any(|(p, ..)| *p != UiPointer::None);
        let on_control = pressed && over_control_at(cursor);
        let crossed = t.open
            && pressed
            && press_at.is_some()
            && hovered
            && !on_control
            && win.cursor_position().is_some_and(over_control_at);
        // The tray (including the closed toggle) is drawn above the HUD with
        // Pickable::IGNORE. Don't also click the control under the final hover.
        if pressed && hovered && (hit.is_some() || crossed) {
            mouse.clear_just_pressed(MouseButton::Left);
        }
        let over_control = on_control || (hovered && !crossed);
        let interrupted = t.open
            && painting
            && t.tool != Tool::Brush(Brush::Ramp)
            && (t.down || finishing || (pressed && left))
            && stroke_interrupted(&frame_events, window, pressed, |at| {
                layout.iter().any(|tile| tile.rect.contains(at / scale)) || over_control_at(at)
            });
        // On resize or DPI change the tray already uses the new window, but
        // the camera catches up in PostUpdate. An old card can now be grass.
        let stale_view = t.open
            && pointer.view.single().is_ok_and(|(camera, _)| {
                camera.logical_target_size().is_some_and(|size| !size.abs_diff_eq(win.size(), 0.01))
            });
        if stale_view && pressed && hit.is_none() && !over_control {
            notice::history(&mut commands, "View changed. Click again.");
        }
        if hit.is_some() || (t.open && over_control) || stale_view || (interrupted && !pressed) {
            t.block = true;
            t.pointer = None;
            t.preview = None;
            t.leave_root();
            // Zoom runs after input and edit. Don't let a wheel sample become
            // a second action after a click, a camera gesture or a queued stroke.
            t.wheel_idle = t.open
                && !right
                && !pressed
                && mouse.get_pressed().next().is_none()
                && mouse.get_just_released().next().is_none()
                && t.queued.is_none()
                && t.release.is_none()
                && t.pending.is_none();
            // Crossing UI ends the stroke. Never join the points on opposite
            // sides of the tray, even if the mouse stays down throughout.
            if t.down || finishing {
                t.reset();
            }
            if pressed {
                if let Some(a) = hit.and_then(|b| b.action) {
                    t.act(a);
                    if a == Action::Toggle && t.open {
                        travel.interrupt();
                    }
                }
            }
            return;
        }
        // A closed Shaper only handles unclaimed station presses.
        if !t.open
            && (!pressed
                || travel.dock.as_deref().is_some_and(care_dock::State::owns_ground_press)
                || pointer.ux.as_ref().is_some_and(|u| u.pending_food_move.is_some())
                || hand.as_ref().is_some_and(|h| h.leading.is_some())
                || pointer.review.is_some()
                || over_control)
        {
            return;
        }
        // The HUD portrait and offscreen renders can also have active 3D cameras.
        let ray = pointer.view.single().ok().and_then(|(camera, pose)| {
            if !camera.is_active || !camera_navigation::game_viewport(win, Some(camera)).contains(cursor) {
                return None;
            }
            camera.viewport_to_world(pose, cursor).ok()
        });
        let Some(ray) = ray else {
            t.leave_root();
            if t.down || finishing {
                t.reset();
            }
            return;
        };
        if !t.open {
            if let Some(runtime) = runtime.as_ref() {
                t.block = workshop.pick(runtime.runtime.world(), ray, pointer.frame.as_deref(), &pointer.surface);
            } else {
                workshop.pending_pick = Some(ray);
            }
            return;
        }
        let Some(terrain) = terrain else { return };
        // The same ray hits a different patch after a scoop lowers the bed.
        // A still hand must neither walk down the slope nor paint a second dab
        // with the opposite tool on release. A moved hand or camera casts anew.
        let surface = terrain.0.surface();
        let ground = if let Some((_, at)) = t.sculpt_aim.filter(|(prior, _)| {
            !pressed && (t.down || finishing) && prior.origin == ray.origin && prior.direction == ray.direction
        }) {
            surface.height(at.x, at.y).map(|y| Vec3::new(at.x, y, at.y))
        } else {
            let dir = *ray.direction;
            surface
                .ray_hit(Vec3f::new(ray.origin.x, ray.origin.y, ray.origin.z), Vec3f::new(dir.x, dir.y, dir.z), 4000.)
                .map(|p| Vec3::new(p.x, p.y, p.z))
        };
        let selecting = matches!(t.tool, Tool::Move | Tool::Copy | Tool::Remove);
        let shift = edge_shift.unwrap_or(if finishing { t.alternate } else { shift });
        let stem = pointer.stage.as_ref().and_then(|s| s.stem_hit(&t, ray, ground, pressed, shift));
        let point = if selecting {
            if t.queued.is_some() || !t.history.is_empty() || (runtime.is_none() && !pressed) {
                return;
            }
            let world = runtime.as_ref().map(|r| r.runtime.world());
            let village = pointer
                .stage
                .as_ref()
                .and_then(|s| s.village.clone())
                .or_else(|| world.map(HeadlessWorld::village_snapshot));
            let Some(village) = village else { return };
            let (pick, point) = selection::sample(
                village,
                terrain.0.surface(),
                ray,
                ground,
                pointer.frame.as_deref(),
                &pointer.surface,
                world,
            );
            t.selection = point.map(|_| pick);
            point
        } else {
            stem.map(|(base, ..)| base).or(ground)
        };
        let Some(mut pos) = point else {
            t.leave_root();
            if t.tend_only && left {
                // A low camera may have sky behind the shoot. Keep the hold
                // disarmed for painting until release, even across that gap.
                return;
            }
            if t.down || finishing {
                t.reset();
            }
            return;
        };
        if !selecting && stem.is_none() {
            pos = t.surface_point(terrain.0.surface(), pos);
        }
        t.pointer = Some(pos);
        // The worker can be away for several frames. Retire a stale hint
        // immediately, even on a release that won't call aim again this frame.
        if (runtime.is_none() || finishing)
            && t.tending
                .as_ref()
                .and_then(|g| g.root.as_ref())
                .is_some_and(|root| root.base.distance_squared(pos.xz()) > ROOT_REACH * ROOT_REACH)
        {
            t.leave_root();
        }
        // Press and release may both arrive while the worker owns the world.
        if finishing {
            let from = t.last.or_else(|| t.queued.map(|(p, _)| p));
            if from.is_some_and(|p| p.xz().distance(pos.xz()) >= t.radius * 0.18) {
                t.release = Some(pos);
                t.alternate = shift;
            }
            return;
        }
        if t.release.is_some() || t.queued.is_some() || !t.history.is_empty() {
            // The queued start owns its own modifier. Keep following the drag
            // until button-up even if the worker hasn't consumed that start.
            if painting && t.queued.is_some() && t.release.is_none() && t.down && left && !pressed {
                t.alternate = shift;
            }
            return;
        }
        if pressed {
            t.reset();
            t.clear_status();
            // A tap delivered with its release places once without starting a hold.
            t.down = left || matches!(t.tool, Tool::Brush(_) | Tool::Grow(_));
        }
        // Shift can already be up on the frame after a quick erase tap.
        if shift != t.alternate && matches!(t.tool, Tool::Grow(_) | Tool::Brush(_)) && !path_noop(&t.status) {
            t.clear_status();
        }
        t.alternate = shift;
        if t.tab == Tab::Sculpt && t.down && t.tool != Tool::Brush(Brush::Ramp) {
            t.sculpt_aim = Some((ray, pos.xz()));
        }
        if let Some((base, revision, id)) = stem {
            // Preserve the exact off-grid root across the queued button-down.
            t.root_hit = Some((base.xz(), revision, Some(id)));
            t.tend_only |= pressed;
        }
        if matches!(t.tool, Tool::Build(_)) && (pressed || (runtime.is_some() && t.firing.is_none())) {
            // Keep the ordinary Move pick as evidence only. Its wall/roof hit
            // must never replace the ground target, including on a queued tap.
            let world = runtime.as_ref().map(|r| r.runtime.world());
            t.placement_hit = pointer.stage.as_ref().and_then(|s| s.village.clone()).map(|v| {
                selection::sample(v, surface, ray, ground, pointer.frame.as_deref(), &pointer.surface, world).0
            });
        }
        if let Some(r) = runtime {
            t.aim(r.runtime.world(), pos, pressed, shift);
        } else if pressed {
            t.queued = Some((pos, shift));
        }
        if crossed || interrupted {
            // Keep the initial dab even if this same batch left the painting area.
            t.reset();
        } else if pressed && !left && matches!(t.tab, Tab::Grow | Tab::Paths) {
            t.down = false;
            t.growth = None;
        }
    };
    handle_input();
    policy.tray_open = t.open;
    t.advance_clock(now, policy.allows_advance());
}

impl Tray {
    fn watch_growth(&mut self, world: &HeadlessWorld) -> Option<GrowthStep> {
        if self.handoff.is_some_and(|(drop, _)| !drop.present(world)) {
            self.handoff = None;
        }
        let v = world.island_dressing_state()?.village.as_ref()?;
        self.follow_growth(v);
        let tending = self.tending.as_mut()?;
        // Passive progress still runs after release, but moving away ends
        // the drop receipt. A later inspection can locate the loose item.
        if !self.down
            && tending.area.is_some_and(|([x, z], r)| self.pointer.is_none_or(|p| (p.x - x).hypot(p.z - z) > r))
        {
            // Reaching the X crosses the edge of the plot. Retire the
            // receipt, but keep its witness briefly for a possible close.
            if let Some(drop) = tending.dropped.take().filter(|drop| drop.present(world)) {
                self.remember_landing(drop);
            }
            return None;
        }
        // A later completion nearby can change the revision while the
        // player is still holding a mature root.
        let watching_root = self.tend_only && (!v.growth.is_empty() || !v.forming.is_empty());
        if tending.plants.is_empty() || (tending.percent == 100 && !watching_root) {
            return None;
        }
        // Object IDs increase on spawn. Borrow the ordered map's last key
        // before advance_shaping, even when the simulation tick is paused.
        let last_entity = world.object_snapshot_map().last_key_value().map_or(0, |(&id, _)| id);
        Some(GrowthStep { village: v.clone(), last_entity })
    }

    fn finish_growth(&mut self, v: &Village, world: &HeadlessWorld, step: Option<GrowthStep>) {
        let Some(tending) = &mut self.tending else { return };
        // Maturity bumps the design revision. Carry an established hit
        // across this advance only, never across a restore or queued press.
        if let (Some(before), Some(root), Some((_, revision, Some(id)))) =
            (step.as_ref(), &tending.root, &mut self.root_hit)
        {
            if self.tend_only
                && self.last.is_some()
                && *revision == before.village.revision
                && *revision != v.revision
                && *id == root.id
                && v.pieces.get(id).is_some_and(|p| before.village.pieces.get(id) == Some(p))
            {
                *revision = v.revision;
            }
        }
        tending.finish_growth(v, world, step);
        if tending.landing().is_some() {
            self.handoff = None;
        }
    }

    fn follow_growth(&mut self, v: &Village) {
        if let Some(area) = self.growth {
            if self.status.is_empty() || self.tending.is_some() {
                self.tending.get_or_insert_default().follow(v, area);
            }
        }
    }

    fn planted(&mut self, v: &Village, old: &Village, area: GrowArea) {
        let tending = self.tending.get_or_insert_default();
        tending.planted += v.latest().saturating_sub(old.latest());
        tending.area = None;
        tending.follow(v, area);
    }

    fn rejected(&mut self, reason: &'static str) {
        // A blocked seed can still be a valid hold on existing plants.
        // Keep the placement reason as a fallback when nothing is growing.
        if reason == "Needs open, suitable ground" && self.growth.is_some() {
            let tending = self.tending.get_or_insert_default();
            tending.plants.clear();
            tending.area = None;
        } else {
            self.tending = None;
        }
        self.status = match (self.tool, reason) {
            (Tool::Grow(i), "Needs open, suitable ground")
                if i > 0 && matches!(FLORA[i - 1], "marsh_reeds" | "lotus_pad_bloom") =>
            {
                "Try open water away from other plants".into()
            }
            _ => reason.into(),
        };
    }

    fn actions(&mut self, world: &alife_world::HeadlessWorld) -> Vec<Shape> {
        if let Some((pos, shift)) = self.queued.take() {
            let held = self.down;
            self.down = true;
            self.aim(world, pos, true, shift);
            self.down &= held;
            if !self.down {
                self.growth = None;
                self.firing = None;
            }
        }
        // Merge a queued path into one strip unless a held frame switched
        // tools. In that case apply the original dab and the new strip in order.
        if let Some(Shape::Path { tool, end, .. }) = &mut self.pending {
            if let Some(to) = self.release.take_if(|_| Tool::Brush(*tool) == self.tool.modified(self.alternate)) {
                *end = to.xz().to_array();
                self.last = Some(to);
                self.down = false;
            }
        }
        let mut batch = Vec::new();
        if let Some(action) = self.pending.take() {
            self.append(action, &mut batch);
        }
        if let Some(end) = self.release.take() {
            self.hold = 0.;
            self.down = true;
            self.aim(world, end, false, self.alternate);
            self.down = false;
            self.growth = None;
            if let Some(action) = self.pending.take() {
                self.append(action, &mut batch);
            }
        }
        batch
    }

    fn append(&mut self, action: Shape, batch: &mut Vec<Shape>) {
        if let Shape::Paint { tool, center, radius, strength, softness, target } = action {
            let end = Vec3::new(center[0], target, center[1]);
            if let Some(from) = self.last {
                let n = (from.xz().distance(end.xz()) / (radius * 0.6)).ceil().clamp(1., 64.) as usize;
                for i in 1..n {
                    let p = from.lerp(end, i as f32 / n as f32);
                    batch.push(Shape::Paint { tool, center: [p.x, p.z], radius, strength, softness, target: p.y });
                }
            }
            self.last = Some(end);
        }
        batch.push(action);
    }
}

fn path_noop(reason: &str) -> bool {
    matches!(reason, "No path here" | "Path already here")
}

fn edit(
    mut commands: Commands,
    mut t: ResMut<Tray>,
    schedule: Option<Res<ProductionGpuBrainTickScheduleResource>>,
    runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    mut frame: Option<ResMut<LiveBrainPresentationFrameResource>>,
) {
    let Some(mut runtime) = runtime else { return };
    let rt = &mut runtime.runtime;
    if rt.world().island_dressing_state().is_none() {
        t.handoff = None;
        t.reset_clock();
        return;
    }
    let before = rt.world().island_dressing_state().and_then(|s| s.village.as_ref()).map(|v| v.revision);
    // Keep successive key presses in order across a worker frame. Apply at
    // most one restore per frame so a burst doesn't stall the pointer.
    if let Some(request) = t.history.pop_front() {
        let current = rt.world().village_snapshot();
        let caption = t.step_history(request, current, |entry| rt.restore_village(entry));
        notice::history(&mut commands, caption);
    }
    let actions = t.actions(rt.world());
    if let Some(rejection) = t.blocked_placement.take() {
        notice::blocked(&mut commands, t.tool, rejection);
    }
    let mut actions = actions.into_iter();
    while let Some(a) = actions.next() {
        let building = match &a {
            Shape::Place(p, moving) => Some((p.clone(), *moving)),
            _ => None,
        };
        let path = matches!(&a, Shape::Path { .. });
        let ramp = matches!(&a, Shape::Ramp { .. });
        let place = matches!(&a, Shape::Place(_, None));
        let moved = matches!(&a, Shape::Place(_, Some(_)));
        let planting = match &a {
            Shape::Grow { center, radius, erase: false, .. } => Some((*center, *radius)),
            _ => None,
        };

        match rt.shape_island(a) {
            Ok(old) => {
                t.status.clear();
                if let Some(area) = planting {
                    t.planted(&rt.world().village_snapshot(), &old, area);
                }
                t.record(old);
                if ramp {
                    t.ramp = None;
                    t.status = "Ramp finished. Click to start another.".into();
                }
                if place && t.down {
                    t.firing = Some(rt.world().village_snapshot().latest());
                }
                if moved {
                    t.picked = None;
                    t.tool = Tool::Move;
                } else if place && !t.repeat {
                    t.tool = Tool::Move;
                    // A single build should give the player their hand back.
                    // Keep an intentionally paused Shaper open so construction can progress.
                    t.return_to_hand = t.open && !schedule.as_ref().is_some_and(|s| s.is_paused());
                    if !t.down {
                        t.finish_placement();
                    }
                }
                if let Some((p, _)) = building {
                    t.placement_hit = None;
                    let name = tray::name(&p.kind);
                    let message = if moved {
                        format!("{name} moved.")
                    } else {
                        format!("{name} placed. Construction continues after you let go.")
                    };
                    notice::placement(&mut commands, t.tool, message);
                }
            }
            // Retracing a finished section is harmless. Keep dragging and
            // retain the one undo entry for the portion which did change.
            Err(e) if path && path_noop(e) && (t.stroke || matches!(actions.as_slice(), [Shape::Path { .. }])) => {}
            Err(e) => {
                t.rejected(e);
                if let Some((p, moving)) = building {
                    t.status = t.placement_reason(rt.world(), &p, moving, e);
                    notice::blocked(&mut commands, t.tool, BlockedPlacement::new(&t.status, &p));
                    t.preview = Some((p, false));
                }
                break;
            }
        }
    }
    let dt = std::mem::take(&mut t.elapsed);
    let step = t.watch_growth(rt.world());
    if dt > 0. {
        if let Err(e) = rt.advance_shaping(dt, t.firing, t.growth) {
            t.tending = None;
            t.status = e.to_string();
        }
    }
    if let Some(v) = rt.world().island_dressing_state().and_then(|s| s.village.as_ref()) {
        t.clay = v.clay;
        t.finish_growth(v, rt.world(), step);
        if let Some(id) = t.firing {
            let progress = v.progress(id);
            t.status = if progress >= 1. {
                "Built   /   Release to finish".into()
            } else {
                format!("{:.0}% built / Hold to speed up", (100. * progress).floor())
            };
        }
        if before != Some(v.revision) {
            if let Some(f) = frame.as_mut() {
                f.refresh_world_objects(rt.world());
            }
        }
    }
}
