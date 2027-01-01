//! Shaper controls are exclusive with creature care. A drag is a single undo step.
use super::*;
use alife_world::{shaping::Brush, FoodStage, FoodVariety, HeadlessWorld, Piece, Shape, Village, FLORA, STRUCTURES};
use bevy::{picking::Pickable, prelude::*, window::PrimaryWindow};
use landing::Landing;
use std::{collections::VecDeque, sync::Arc};

mod impacts;
mod landing;
mod models;
pub(super) mod notice;
mod selection;
mod tray;
pub(super) use tray::WheelInput;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Tab {
    #[default]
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
impl Default for Tool {
    fn default() -> Self {
        Self::Build(0)
    }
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
        if self.root.is_some() || self.area == Some(area) {
            return;
        }
        (self.area, self.dropped, self.percent) = (Some(area), None, 0);
        let ([x, z], radius) = area;
        let inside = |id: &u64| v.pieces.get(id).is_some_and(|p| (p.x - x).hypot(p.z - z) <= radius);
        self.plants.retain(|id| !v.growth.contains_key(id) && inside(id));
        self.plants.extend(v.growth.keys().copied().filter(inside));
    }

    fn finish_growth(&mut self, v: &Village, world: &HeadlessWorld, step: Option<GrowthStep>) {
        if let Some(root) = &mut self.root {
            if root.loose.is_some_and(|d| !d.present(world)) {
                root.loose = None;
            }
        }
        self.refresh(v);
        self.check_water(v, world);
        if self.dropped.is_some_and(|d| !d.present(world)) {
            self.dropped = None;
        }
        let Some(step) = step.filter(|s| v.growth.len() < s.village.growth.len()) else { return };
        for &id in &self.plants {
            if !step.village.growth.contains_key(&id) || v.growth.contains_key(&id) {
                continue;
            }
            let Some(fruit) = world.entity_id(&format!("village-fruit-{id}")).filter(|f| f.raw() > step.last_entity)
            else {
                continue;
            };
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

pub(super) fn menu_blocked(m: &menu::MenuState) -> bool {
    menu::captures_input_state(m) || menu::is_captured(m) || menu::quit_captures_input(m)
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
    app.init_resource::<impacts::Bursts>().add_systems(PostUpdate, impacts::animate);
    app.init_resource::<Tray>()
        .add_systems(Update, notice::fade.after(edit))
        .add_systems(Update, interrupt.after(notice::fade).before(PresentationSet::RootReaders).run_if(station_open))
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
                .in_set(PresentationSet::Input)
                .before(status_hud::collect_input)
                .run_if(not(menu::world_input_allowed)),
        )
        .add_systems(
            Update,
            (input, edit)
                .chain()
                .in_set(PresentationSet::Input)
                .before(status_hud::collect_input)
                .run_if(menu::world_input_allowed),
        )
        .add_systems(
            Update,
            (island::earthworks::sync, models::capture).chain().in_set(PresentationSet::AuthoritativeProjection),
        )
        .add_systems(
            PostUpdate,
            (tray::draw, models::project).chain().before(bevy::transform::TransformSystems::Propagate),
        );
}

fn dock_kiln(p: &mut Piece, v: &Village) {
    let (mut best, origin) = (0.60, Vec2::new(p.x, p.z));
    for studio in v.pieces.values().filter(|q| q.kind == "studio") {
        let (s, c) = studio.yaw.sin_cos();
        let (along, limit) = (Vec2::new(s, c), (studio.extent()[1] - p.radius()).max(0.));
        for side in [-1., 1.] {
            let wall = Vec2::new(studio.x, studio.z) + Vec2::new(c, -s) * side * (studio.extent()[0] + p.radius());
            let target = wall + along * (origin - wall).dot(along).clamp(-limit, limit);
            let distance = origin.distance(target);
            if distance < best {
                (best, p.x, p.z, p.yaw) = (distance, target.x, target.y, studio.yaw);
            }
        }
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
        let at = self.pointer.filter(|_| self.open && !self.block)?;
        let tool = self.tool.modified(self.alternate);
        matches!(tool, Tool::Brush(Brush::Scoop | Brush::Pour)).then_some((
            at + Vec3::Y * 2.,
            if self.down && tool == Tool::Brush(Brush::Pour) {
                4
            } else if self.clay > 0. {
                3
            } else {
                2
            },
        ))
    }
    fn finish_placement(&mut self) {
        if self.open && self.return_to_hand {
            self.act(Action::Toggle);
            self.block = true;
        }
    }
    fn reset(&mut self) {
        (self.return_to_hand, self.down, self.tend_only, self.stroke, self.hold) = (false, false, false, false, 0.);
        (self.last, self.sculpt_aim, self.firing, self.growth, self.level) = (None, None, None, None, None);
    }
    fn clear_status(&mut self) {
        self.status.clear();
        (self.blocked_placement, self.placement_hit, self.tending, self.root_hit, self.handoff) =
            (None, None, None, None, None);
    }
    fn landing(&self) -> Option<Landing> {
        self.tending.as_ref().and_then(Tending::landing).or_else(|| self.handoff.map(|(drop, _)| drop))
    }
    fn remember_landing(&mut self, drop: Landing) {
        self.handoff = Some((drop, self.last_update.unwrap_or_default() + 8.));
    }
    fn reset_clock(&mut self) {
        (self.elapsed, self.last_advance) = (0., None);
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
        (self.right, self.turn_end) = (None, None);
        self.reset();
        self.cancel_move();
        (
            self.selection,
            self.queued,
            self.release,
            self.pending,
            self.preview,
            self.pointer,
            self.ramp,
            self.alternate,
        ) = (None, None, None, None, None, None, None, false);
        self.history.clear();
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
        self.tool = Tool::Move;
        true
    }
    fn act(&mut self, a: Action) {
        (self.right, self.turn_end) = (None, None);
        let unfinished = self.queued.is_some()
            || (!self.stroke && (self.pending.is_some() || self.picked.is_some() || self.ramp.is_some()));
        let landing = self.landing().filter(|_| self.open && self.tab == Tab::Grow);
        self.reset();
        (self.selection, self.queued, self.release, self.preview, self.pointer) = (None, None, None, None, None);
        self.clear_status();
        if matches!(a, Action::Toggle | Action::Cancel) {
            self.history.clear();
            (self.pending, self.alternate, self.erase) = (None, false, false);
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
                (self.tab, self.page, self.picked, self.erase, self.ramp) = (t, 0, None, false, None);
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
                    (self.tab, self.page) = (Tab::Build, 0);
                }
                (self.tool, self.picked, self.ramp, self.level) = (t, None, None, None);
            }
            Action::Turn(d) => self.yaw += d * if self.snap { std::f32::consts::PI / 12. } else { 0.045 },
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
        self.redo.clear();
    }
    fn surface_point(&self, surface: &alife_world::TerrainSurface, mut point: Vec3) -> Vec3 {
        if self.grid {
            (point.x, point.z) = (point.x.round(), point.z.round());
        }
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
        let stale = self.root_hit.is_some_and(|(base, rev, _)| base == at && rev != v.revision);
        if self.tend_only && (self.last.is_none() || stale) {
            let valid = self.root_hit.is_some_and(|(base, rev, id)| {
                base == at
                    && rev == v.revision
                    && id.and_then(|id| v.pieces.get(&id)).is_some_and(|p| p.tree() && Vec2::new(p.x, p.z) == at)
            });
            if !valid {
                self.leave_root();
                self.down = false;
                return false;
            }
        }
        let id = match self.root_hit {
            Some((p, rev, hit)) if p == at && rev == v.revision => hit,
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
        let Some((id, plant)) = id.and_then(|id| v.pieces.get(&id).map(|p| (id, p))) else {
            self.leave_root();
            return false;
        };
        let g = self.tending.get_or_insert_default();
        if g.root.as_ref().is_none_or(|r| r.id != id) {
            let dropped = g.dropped.filter(|drop| drop.plant == id);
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
    fn aim(&mut self, world: &HeadlessWorld, pos: Vec3, press: bool, alternate: bool) {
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
                        Ok(0) => format!("{} / Click to place / {:.0}s", tray::name(&p.kind), Village::duration(&p)),
                        Ok(n) => format!("{} / Clears {n} / Click to place", tray::name(&p.kind)),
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
                        let pct = (progress * 100.).floor();
                        if self.tool == Tool::Move {
                            format!("{name} / {pct:.0}% built / Click to move\nShift + hold to build faster")
                        } else {
                            format!("{name}   /   {pct:.0}% built   /   Click to {action}")
                        }
                    } else if self.tool == Tool::Move && matches!(p.kind.as_str(), "studio" | "egg_incubator_cradle") {
                        format!("{name} / Click to move / Esc then click to use")
                    } else {
                        format!("{name}   /   Click to {action}")
                    };
                    if press {
                        if self.tool == Tool::Move && alternate {
                            if v.forming.contains_key(&id) {
                                self.firing = self.down.then_some(id);
                            } else {
                                self.status = format!("{name} / Built / Release Shift to move");
                            }
                        } else if self.tool == Tool::Remove {
                            self.pending = Some(Shape::Remove(id));
                        } else if let Some(i) = STRUCTURES.iter().position(|k| *k == p.kind) {
                            self.picked = (self.tool == Tool::Move).then_some(id);
                            (self.tool, self.page, self.yaw, self.down) = (Tool::Build(i), i / 6, p.yaw, false);
                        }
                    }
                } else {
                    self.status = match self.tool {
                        Tool::Move => "Move selected / Pick a card to build",
                        Tool::Copy => "Click a building to copy it.",
                        _ => "Click a building to remove it.",
                    }
                    .into();
                }
            }
            Tool::Grow(i) => {
                let erase = self.erase || alternate;
                if erase {
                    self.leave_root();
                } else if (!self.down || press || self.tend_only) && self.inspect_root(world, pos.xz()) {
                    if self.down {
                        self.tend_only = true;
                        self.growth = Some((center, self.radius));
                        self.last.get_or_insert(pos);
                    }
                    return;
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
                if !self.down || (self.hold > 0. && !press) {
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
                    (self.last, self.hold) = (Some(pos), 0.075);
                    return;
                }
                if tool == Brush::Restore && self.last.is_some_and(|q| q.distance(pos) < self.radius * 0.18) {
                    return;
                }
                if tool == Brush::Ramp {
                    if press {
                        self.down = false;
                        if let Some(start) = self.ramp {
                            if start.xz() != pos.xz() {
                                self.pending = Some(Shape::Ramp {
                                    start: start.xz().to_array(),
                                    end: center,
                                    radius: self.radius,
                                    softness: self.soft,
                                });
                            }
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

struct RightDrag {
    origin: Vec2,
    moved: bool,
    turn: bool,
    panel: Vec<Rect>,
}
impl RightDrag {
    fn sample(&mut self, p: Vec2) {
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
        let (mut cursor, mut started, mut right) = (None, !down, self.right.take().filter(|_| !down));
        let begin = |origin| RightDrag {
            origin,
            moved: false,
            turn: allowed,
            panel: tray::layout(self, win.size() / scale)
                .into_iter()
                .map(|b| Rect::from_corners(b.rect.min * scale, b.rect.max * scale))
                .collect(),
        };
        let mut iter = events.iter().copied();
        while let Some(event) = iter.next() {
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
                        if cursor.is_none() {
                            cursor = iter.find_map(|e| match e {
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
    view: Query<'w, 's, (&'static Camera, &'static GlobalTransform), With<VoxelCamera>>,
    frame: Option<Res<'w, PresentationFrames>>,
    surface: Res<'w, creature_grounding::RenderedTerrainSurface>,
    review: Option<Res<'w, graphics_capture::ReviewPointer>>,
    conversation: Option<Res<'w, ConversationLineageUi>>,
    ux: Option<Res<'w, PlayState>>,
    schedule: Option<Res<'w, BrainTickSchedule>>,
    studio: Option<Res<'w, bevy_ferracotta::StudioSession>>,
    opening: Option<Res<'w, island::Opening>>,
    menu: Option<Res<'w, menu::MenuState>>,
    load_request: Option<Res<'w, ProductionRuntimeLoadRequest>>,
}

impl StationPointer<'_, '_> {
    fn blocks_input(&self, focused: bool, island_v2: bool, kiln_active: bool) -> bool {
        !focused
            || !island_v2
            || self.opening.is_some()
            || self.load_request.as_deref().is_some_and(|r| r.pending)
            || self.menu.as_deref().is_some_and(menu_blocked)
            || kiln_active
            || self.studio.as_deref().is_some_and(bevy_ferracotta::StudioSession::is_open)
            || self.conversation.as_deref().is_some_and(ConversationLineageUi::blocks_world_shortcuts)
    }

    fn allows_advance(&self, held_object: bool, tray_open: bool) -> bool {
        let (paused, failed) = match self.schedule.as_deref() {
            Some(s) => (s.is_paused(), s.performance_failed()),
            None => (self.ux.as_deref().is_some_and(|u| u.settings.paused), false),
        };
        !failed && (!paused || (tray_open && !held_object))
    }
}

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
    let mut reader = events.get_cursor();
    let mut samples = reader.read(events);
    while let Some(at) = left_press_position(&mut samples, window) {
        if owns(at) {
            return true;
        }
    }
    win.cursor_position().is_some_and(owns)
}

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
    runtime: Option<NonSend<BrainRuntime>>,
    mut follow: Option<ResMut<CreatureFollow>>,
    hand: Option<Res<god_hand::HandInteraction>>,
    mut travel: camera_navigation::CameraTravel,
    mut commands: Commands,
) {
    let Ok((window, win)) = windows.single() else {
        t.interrupt();
        t.block = false;
        return;
    };
    let now = time.elapsed_secs_f64();
    let dt = t.last_update.replace(now).map_or(0., |last| clamp_step_seconds(now - last));
    if t.handoff.is_some_and(|(_, until)| now >= until) {
        t.handoff = None;
    }
    t.wheel_idle = false;
    t.hold = (t.hold - dt).max(0.);
    t.block = false;
    t.growth = None;
    let held_object = hand.as_ref().is_some_and(|h| h.held.is_some());
    let island_v2 = terrain.as_ref().is_some_and(|s| island::is_v2(&s.0));
    let blocked_by_station = pointer.blocks_input(win.focused, island_v2, workshop.active());
    let frame_events: Vec<_> = pointer.events.read().collect();
    let focused = win.focused
        && !frame_events
            .iter()
            .any(|e| matches!(e, bevy::window::WindowEvent::WindowFocused(f) if f.window == window && !f.focused));
    if blocked_by_station || !focused {
        t.interrupt();
        return;
    }
    let handle_input = || {
        let pressed = mouse.just_pressed(MouseButton::Left);
        let right_down = t.open && mouse.clear_just_pressed(MouseButton::Right);
        let right_up = t.open && mouse.clear_just_released(MouseButton::Right) && !mouse.pressed(MouseButton::Right);
        let right = t.open && (right_down || right_up || mouse.pressed(MouseButton::Right));
        let painting = matches!(t.tool, Tool::Brush(_) | Tool::Grow(_));
        let (mut edge_shift, mut closed_drag) = (None, None);
        let left = mouse.pressed(MouseButton::Left);
        let released_before_turn =
            right_down && t.right.is_none() && !pressed && !left && mouse.just_released(MouseButton::Left) && {
                let mut edges = frame_events.iter().filter_map(|e| match e {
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
            if pressed || t.tab == Tab::Sculpt {
                edge_shift = shift_at_button(&frame_events, window, MouseButton::Left, pressed, &keys);
            }
            if pressed || (t.down && win.cursor_position().is_some()) {
                let point = left_button_position(frame_events.iter().copied(), window, pressed);
                if !pressed && t.tab != Tab::Sculpt && point.is_none()
                    && frame_events.iter().any(|e| matches!(e, bevy::window::WindowEvent::CursorMoved(m) if m.window == window && m.delta.is_none()))
                {
                    t.down = false;
                }
                point
            } else {
                None
            }
        } else if !t.open && !pressed && !left && mouse.just_pressed(MouseButton::Right) {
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
        if held_object {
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
            let allowed = !overlay_modifier_pressed(&keys)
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
            let ctrl = keys.any_pressed([KeyCode::ControlLeft, KeyCode::ControlRight]);
            for (key, a) in [
                (KeyCode::BracketLeft, Action::Radius(-1.)),
                (KeyCode::BracketRight, Action::Radius(1.)),
                (KeyCode::KeyR, Action::Turn(if shift { -1. } else { 1. })),
                (KeyCode::Delete, Action::Tool(Tool::Remove)),
                (KeyCode::KeyG, Action::Grid),
            ] {
                if keys.clear_just_pressed(key) {
                    t.act(a);
                }
            }
            if ctrl && keys.clear_just_pressed(KeyCode::KeyZ) {
                t.act(Action::Undo);
            }
            if ctrl && keys.clear_just_pressed(KeyCode::KeyY) {
                t.act(Action::Redo);
            }
        }
        let Some(cursor) = press_at.or_else(|| win.cursor_position()) else {
            t.leave_root();
            if t.down || finishing {
                t.clear_gestures();
            }
            return;
        };
        let layout = tray::interactive_layout(&t, Vec2::new(win.width(), win.height()) / scale, travel.dock.as_deref());
        if closed_drag
            .is_some_and(|p| layout.iter().any(|b| b.rect.contains(p.origin / scale) || b.rect.contains(p.at / scale)))
        {
            t.block = true;
            return;
        }
        let hit = layout.iter().rev().find(|b| b.rect.contains(cursor / scale));
        let hovered = (t.open || pressed) && controls.iter().any(|(p, ..)| *p != UiPointer::None);
        let on_control = pressed && over_control_at(cursor);
        let crossed = t.open
            && pressed
            && press_at.is_some()
            && hovered
            && !on_control
            && win.cursor_position().is_some_and(over_control_at);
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
        let stale_view = t.open
            && pointer
                .view
                .single()
                .is_ok_and(|(c, _)| c.logical_target_size().is_some_and(|s| !s.abs_diff_eq(win.size(), 0.01)));
        if stale_view && pressed && hit.is_none() && !over_control {
            notice::history(&mut commands, "View changed. Click again.");
        }
        if hit.is_some() || (t.open && over_control) || stale_view || (interrupted && !pressed) {
            t.block = true;
            t.pointer = None;
            t.preview = None;
            t.leave_root();
            t.wheel_idle = t.open
                && !right
                && !pressed
                && mouse.get_pressed().next().is_none()
                && mouse.get_just_released().next().is_none()
                && t.queued.is_none()
                && t.release.is_none()
                && t.pending.is_none();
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
        let ray = pointer.view.single().ok().and_then(|(c, pose)| {
            (c.is_active && camera_navigation::game_viewport(win, Some(c)).contains(cursor))
                .then(|| c.viewport_to_world(pose, cursor).ok())
                .flatten()
        });
        let Some(ray) = ray else {
            t.leave_root();
            if t.down || finishing {
                t.reset();
            }
            return;
        };
        if !t.open {
            if let Some(r) = runtime.as_ref() {
                t.block = workshop.pick(r.runtime.world(), ray, pointer.frame.as_deref(), &pointer.surface);
            } else {
                workshop.pending_pick = Some(ray);
            }
            return;
        }
        let Some(terrain) = terrain else { return };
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
            let Some(village) = pointer
                .stage
                .as_ref()
                .and_then(|s| s.village.clone())
                .or_else(|| world.map(HeadlessWorld::village_snapshot))
            else {
                return;
            };
            let (pick, point) =
                selection::sample(village, surface, ray, ground, pointer.frame.as_deref(), &pointer.surface, world);
            t.selection = point.map(|_| pick);
            point
        } else {
            stem.map(|(base, ..)| base).or(ground)
        };
        let Some(mut pos) = point else {
            t.leave_root();
            if !(t.tend_only && left) && (t.down || finishing) {
                t.reset();
            }
            return;
        };
        if !selecting && stem.is_none() {
            pos = t.surface_point(surface, pos);
        }
        t.pointer = Some(pos);
        if (runtime.is_none() || finishing)
            && t.tending
                .as_ref()
                .and_then(|g| g.root.as_ref())
                .is_some_and(|r| r.base.distance_squared(pos.xz()) > ROOT_REACH * ROOT_REACH)
        {
            t.leave_root();
        }
        if finishing {
            if t.last.or_else(|| t.queued.map(|(p, _)| p)).is_some_and(|p| p.xz().distance(pos.xz()) >= t.radius * 0.18)
            {
                t.release = Some(pos);
                t.alternate = shift;
            }
            return;
        }
        if t.release.is_some() || t.queued.is_some() || !t.history.is_empty() {
            if painting && t.queued.is_some() && t.release.is_none() && t.down && left && !pressed {
                t.alternate = shift;
            }
            return;
        }
        if pressed {
            t.reset();
            t.clear_status();
            t.down = left || matches!(t.tool, Tool::Brush(_) | Tool::Grow(_));
        }
        if shift != t.alternate && matches!(t.tool, Tool::Grow(_) | Tool::Brush(_)) && !path_noop(&t.status) {
            t.clear_status();
        }
        t.alternate = shift;
        if t.tab == Tab::Sculpt && t.down && t.tool != Tool::Brush(Brush::Ramp) {
            t.sculpt_aim = Some((ray, pos.xz()));
        }
        if let Some((base, rev, id)) = stem {
            t.root_hit = Some((base.xz(), rev, Some(id)));
            t.tend_only |= pressed;
        }
        if matches!(t.tool, Tool::Build(_)) && (pressed || (runtime.is_some() && t.firing.is_none())) {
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
            t.reset();
        } else if pressed && !left && matches!(t.tab, Tab::Grow | Tab::Paths) {
            t.down = false;
            t.growth = None;
        }
    };
    handle_input();
    drop(frame_events);
    let allow = pointer.allows_advance(held_object, t.open);
    t.advance_clock(now, allow);
}

impl Tray {
    fn watch_growth(&mut self, world: &HeadlessWorld) -> Option<GrowthStep> {
        if self.handoff.is_some_and(|(drop, _)| !drop.present(world)) {
            self.handoff = None;
        }
        let v = world.island_dressing_state()?.village.as_ref()?;
        if let Some(area) = self.growth {
            if self.status.is_empty() || self.tending.is_some() {
                self.tending.get_or_insert_default().follow(v, area);
            }
        }
        let tending = self.tending.as_mut()?;
        if !self.down
            && tending.area.is_some_and(|([x, z], r)| self.pointer.is_none_or(|p| (p.x - x).hypot(p.z - z) > r))
        {
            if let Some(drop) = tending.dropped.take().filter(|d| d.present(world)) {
                self.remember_landing(drop);
            }
            return None;
        }
        let watching_root = self.tend_only && (!v.growth.is_empty() || !v.forming.is_empty());
        if tending.plants.is_empty() || (tending.percent == 100 && !watching_root) {
            return None;
        }
        let last_entity = world.object_snapshot_map().last_key_value().map_or(0, |(&id, _)| id);
        Some(GrowthStep { village: v.clone(), last_entity })
    }

    fn finish_growth(&mut self, v: &Village, world: &HeadlessWorld, step: Option<GrowthStep>) {
        let Some(tending) = &mut self.tending else { return };
        if let (Some(before), Some(root), Some((_, rev, Some(id)))) = (step.as_ref(), &tending.root, &mut self.root_hit)
        {
            if self.tend_only
                && self.last.is_some()
                && *rev == before.village.revision
                && *rev != v.revision
                && *id == root.id
                && v.pieces.get(id).is_some_and(|p| before.village.pieces.get(id) == Some(p))
            {
                *rev = v.revision;
            }
        }
        tending.finish_growth(v, world, step);
        if tending.landing().is_some() {
            self.handoff = None;
        }
    }

    fn rejected(&mut self, reason: &'static str) {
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

    fn actions(&mut self, world: &HeadlessWorld) -> Vec<Shape> {
        if let Some((pos, shift)) = self.queued.take() {
            let held = self.down;
            self.down = true;
            self.aim(world, pos, true, shift);
            self.down &= held;
            if !self.down {
                (self.growth, self.firing) = (None, None);
            }
        }
        if let Some(Shape::Path { tool, end, .. }) = &mut self.pending {
            if let Some(to) = self.release.take_if(|_| Tool::Brush(*tool) == self.tool.modified(self.alternate)) {
                (*end, self.last, self.down) = (to.xz().to_array(), Some(to), false);
            }
        }
        let mut batch = Vec::new();
        if let Some(a) = self.pending.take() {
            self.append(a, &mut batch);
        }
        if let Some(end) = self.release.take() {
            (self.hold, self.down) = (0., true);
            self.aim(world, end, false, self.alternate);
            (self.down, self.growth) = (false, None);
            if let Some(a) = self.pending.take() {
                self.append(a, &mut batch);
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
    mut impacts: ResMut<impacts::Bursts>,
    schedule: Option<Res<BrainTickSchedule>>,
    runtime: Option<NonSendMut<BrainRuntime>>,
    mut frame: Option<ResMut<PresentationFrames>>,
) {
    let Some(mut runtime) = runtime else { return };
    let rt = &mut runtime.runtime;
    if rt.world().island_dressing_state().is_none() {
        t.handoff = None;
        t.reset_clock();
        return;
    }
    let before = rt.world().island_dressing_state().and_then(|s| s.village.as_ref()).map(|v| v.revision);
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
        let building = if let Shape::Place(p, moving) = &a { Some((p.clone(), *moving)) } else { None };
        let (path, ramp, place, moved) = (
            matches!(&a, Shape::Path { .. }),
            matches!(&a, Shape::Ramp { .. }),
            matches!(&a, Shape::Place(_, None)),
            matches!(&a, Shape::Place(_, Some(_))),
        );
        let planting =
            if let Shape::Grow { center, radius, erase: false, .. } = &a { Some((*center, *radius)) } else { None };
        let contact = impacts::contact(&a);
        match rt.shape_island(a) {
            Ok(old) => {
                t.status.clear();
                if let Some(hit) = contact {
                    impacts.commit(hit, rt.world());
                }
                if let Some(area) = planting {
                    let v = rt.world().village_snapshot();
                    let tending = t.tending.get_or_insert_default();
                    tending.planted += v.latest().saturating_sub(old.latest());
                    tending.area = None;
                    tending.follow(&v, area);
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
                    t.return_to_hand = t.open && !schedule.as_ref().is_some_and(|s| s.is_paused());
                    if !t.down {
                        t.finish_placement();
                    }
                }
                if let Some((p, _)) = building {
                    t.placement_hit = None;
                    let name = tray::name(&p.kind);
                    let msg = if moved {
                        format!("{name} moved.")
                    } else {
                        format!("{name} placed. Construction continues after you let go.")
                    };
                    notice::placement(&mut commands, t.tool, msg);
                }
            }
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

#[cfg(test)]
#[test]
#[ignore = "Isolated hidden Vulkan window. Set ALIFE_BACKGROUND_RENDER=1 and ALIFE_RENDER_BENCHMARK_PATH."]
fn render_sculpt_and_construction() {
    use crate::{default_environment_manifest_path, FrontendProfileId, ProductionWorldSource, VoxelLaunchConfig};
    assert_eq!(std::env::var("ALIFE_BACKGROUND_RENDER").as_deref(), Ok("1"));
    assert!(renderer_benchmark::enabled());
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    std::fs::create_dir_all(scratch.path().join("profile")).unwrap();
    let mut launch =
        VoxelLaunchConfig::from_manifest(default_environment_manifest_path(), None, FrontendProfileId::Balanced1080p)
            .unwrap();
    launch.ui_settings_path = Some(scratch.path().join("profile/ui.json"));
    launch.world_source = ProductionWorldSource::NewGame { seed: 240826 };
    assert!(launch.canonical_new_game_save_path().unwrap().starts_with(scratch.path()));
    launch.smoke_seconds = Some(55);
    launch.require_gpu = true;
    launch.record_performance = true;
    launch.run_mode = Some(crate::ProductionRunMode::OneX);
    launch.resolution = (1280, 720);
    let (mut app, _) = crate::bevy_shell::build_production_voxel_frontend_app_shell(&launch).unwrap();
    app.world_mut().resource_mut::<super::CreatureFollow>().enabled = false;
    use bevy::ecs::system::RunSystemOnce;
    let (mut start, mut step) = (None, 0);
    let (mut wet, mut particles, mut building) = (false, false, false);
    let complete = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = complete.clone();
    app.add_systems(
        Update,
        (move |ecs: &mut World| {
            if !ecs.contains_resource::<renderer_benchmark::WorldVisible>()
                || flag.load(std::sync::atomic::Ordering::Relaxed)
            {
                return;
            }
            let now = ecs.resource::<Time<Real>>().elapsed_secs();
            let elapsed = now - *start.get_or_insert(now);
            particles |= ecs.query::<&impacts::Chip>().iter(ecs).next().is_some();
            let world = ecs.get_non_send::<BrainRuntime>().unwrap().runtime.world();
            let village = world.village_snapshot();
            wet |= !village.water.depth.is_empty();
            building |= !village.forming.is_empty();
            if wet && particles && building {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            if step >= 3 || elapsed < step as f32 * 1.4 + 0.4 {
                return;
            }
            let center = [97., 195.];
            let level = world.terrain().unwrap().surface().bed_height(center[0], center[1]).unwrap();
            let paint =
                |tool, strength, target| Shape::Paint { tool, center, radius: 2.7, strength, softness: 0.65, target };
            let action = match step {
                0 => paint(Brush::Level, 1., level - 1.45),
                1 => paint(Brush::Water, 1.25, 0.),
                2 => {
                    let piece = (0..80)
                        .find_map(|i| {
                            let q = Piece {
                                kind: "woven_nest_bed".into(),
                                x: 101. + (i % 8) as f32,
                                z: 193. + (i / 8) as f32,
                                yaw: 0.,
                                scale: 1.,
                                born: 0,
                            };
                            world.preview_piece(&q, None).is_ok().then_some(q)
                        })
                        .unwrap();
                    Shape::Place(piece, None)
                }
                _ => unreachable!(),
            };
            // Hidden windows have no focus. Submit the brush through the real
            // edit system after the input systems have cleared desktop gestures.
            ecs.resource_mut::<Tray>().pending = Some(action);
            ecs.run_system_once(edit).unwrap();
            let after = ecs.get_non_send::<BrainRuntime>().unwrap().runtime.world().village_snapshot();
            assert_ne!(after.revision, village.revision, "edit {step} rejected: {}", ecs.resource::<Tray>().status);
            eprintln!(
                "edit {step} water={} forming={} chips={particles}",
                after.water.depth.len(),
                after.forming.len()
            );
            step += 1;
        })
        .after(PresentationSet::Input)
        .before(PresentationSet::LiveGpuTick),
    );
    assert_eq!(app.run(), bevy::app::AppExit::Success);
    assert!(complete.load(std::sync::atomic::Ordering::Relaxed), "missing water, particles or construction");
}
