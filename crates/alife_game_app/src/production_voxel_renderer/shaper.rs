//! Shaper controls are exclusive with creature care. A drag is a single undo step.
use super::*;
use alife_world::{shaping::Brush, Piece, Shape, Village, FLORA, STRUCTURES};
use bevy::{picking::Pickable, prelude::*, window::PrimaryWindow};
use std::sync::Arc;
mod icons;
#[cfg(test)]
mod input_tests;
mod models;
pub(super) mod notice;
mod tray;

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
#[derive(Resource)]
pub(super) struct Tray {
    open: bool,
    block: bool,
    tab: Tab,
    tool: Tool,
    page: usize,
    yaw: f32,
    radius: f32,
    power: f32,
    soft: f32,
    grid: bool,
    snap: bool,
    erase: bool,
    repeat: bool,
    picked: Option<u64>,
    firing: Option<u64>,
    pointer: Option<Vec3>,
    preview: Option<(Piece, bool)>,
    status: String,
    down: bool,
    stroke: bool,
    last: Option<Vec3>,
    level: Option<f32>,
    ramp: Option<Vec3>,
    hold: f32,
    undo: Vec<Arc<Village>>,
    redo: Vec<Arc<Village>>,
    history: Option<bool>,
    pending: Option<Shape>,
    growth: Option<([f32; 2], f32)>,
    elapsed: f32,
    last_update: Option<f64>,
    clay: f32,
    queued: Option<(Vec3, bool)>,
}
impl Default for Tray {
    fn default() -> Self {
        Self {
            open: false,
            block: false,
            tab: Tab::Build,
            tool: Tool::Build(0),
            page: 0,
            yaw: 0.,
            radius: 2.8,
            power: 0.45,
            soft: 0.65,
            grid: false,
            snap: true,
            erase: false,
            repeat: false,
            picked: None,
            firing: None,
            pointer: None,
            preview: None,
            status: String::new(),
            down: false,
            stroke: false,
            last: None,
            level: None,
            ramp: None,
            hold: 0.,
            undo: vec![],
            redo: vec![],
            history: None,
            pending: None,
            growth: None,
            elapsed: 0.,
            last_update: None,
            clay: 0.,
            queued: None,
        }
    }
}
pub(super) fn install(app: &mut App) {
    models::install(app);
    app.init_resource::<Tray>()
        .add_systems(Update, notice::fade)
        .add_systems(
            Update,
            (input, edit)
                .chain()
                .in_set(ProductionVoxelPresentationSet::Input)
                .before(status_hud::collect_input)
                .run_if(menu::world_input_allowed),
        )
        .add_systems(
            PostUpdate,
            (tray::draw, island::earthworks::sync, models::project)
                .chain()
                .before(bevy::transform::TransformSystems::Propagate),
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
        if matches!(self.tool, Tool::Brush(Brush::Scoop | Brush::Pour)) {
            Some((
                at + Vec3::Y * 2.,
                if self.down && self.tool == Tool::Brush(Brush::Pour) {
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
    fn reset(&mut self) {
        self.down = false;
        self.stroke = false;
        self.last = None;
        self.firing = None;
        self.hold = 0.;
        self.growth = None;
    }
    fn act(&mut self, a: Action) {
        self.reset();
        self.queued = None;
        self.status.clear();
        match a {
            Action::Toggle => {
                self.open = !self.open;
                self.picked = None;
                self.ramp = None;
            }
            Action::Cancel => {
                if self.picked.take().is_some() {
                    self.tool = Tool::Move;
                } else if self.ramp.take().is_none() {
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
                    self.radius = 1.4;
                }
            }
            Action::Tool(t) => {
                self.tool = t;
                self.picked = None;
                self.ramp = None;
                self.level = None;
            }
            Action::Turn(d) => {
                self.yaw += d * if self.snap { std::f32::consts::PI / 12. } else { 0.045 };
            }
            Action::Radius(d) => self.radius = (self.radius + d * 0.5).clamp(0.75, 24.),
            Action::Power(d) => self.power = (self.power + 0.15 * d).clamp(0.1, 3.),
            Action::Soft => self.soft = if self.soft > 0.8 { 0.05 } else { self.soft + 0.3 },
            Action::Grid => self.grid = !self.grid,
            Action::Snap => self.snap = !self.snap,
            Action::Erase => self.erase = !self.erase,
            Action::Repeat => self.repeat = !self.repeat,
            Action::Previous => self.page = (self.page + tray::pages(self.tab) - 1) % tray::pages(self.tab),
            Action::Page => self.page = (self.page + 1) % tray::pages(self.tab),
            Action::Undo | Action::Redo => {
                self.history = Some(a == Action::Redo);
                self.picked = None;
            }
        }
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
    fn aim(&mut self, world: &alife_world::HeadlessWorld, pos: Vec3, press: bool, alternate: bool) {
        self.pointer = Some(pos);
        let center = [pos.x, pos.z];
        if self.pending.is_some() {
            return;
        }
        match self.tool {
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
                if (!self.down || press) && self.firing.is_none() {
                    self.status = match check {
                        Ok(n) => format!(
                            "{}   /   Clears {}   /   {:.0}s   /   Hold to fire",
                            tray::name(&p.kind),
                            n,
                            Village::duration(&p)
                        ),
                        Err(e) => e.into(),
                    };
                }
                if press && check.is_ok() {
                    self.pending = Some(Shape::Place(p, self.picked))
                }
            }
            Tool::Remove | Tool::Move | Tool::Copy => {
                let v = world.village_snapshot();
                let selected = v.pieces.iter().filter(|(_, q)| !q.plant() && q.distance(pos.x, pos.z) < 0.45).min_by(
                    |(_, a), (_, b)| (a.x - pos.x).hypot(a.z - pos.z).total_cmp(&(b.x - pos.x).hypot(b.z - pos.z)),
                );
                if let Some((&id, p)) = selected {
                    self.preview = Some((p.clone(), self.tool != Tool::Remove));
                    self.status = format!(
                        "{}   /   {}",
                        tray::name(&p.kind),
                        if self.tool == Tool::Remove { "Click to remove" } else { "Click to pick up" }
                    );
                    if press {
                        if self.tool == Tool::Remove {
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
                    self.status = "Point at a structure".into()
                }
            }
            Tool::Grow(i) => {
                if !self.down {
                    return;
                }
                let erase = self.erase || alternate;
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
            Tool::Brush(mut tool) => {
                if !self.down {
                    return;
                }
                if alternate {
                    tool = match tool {
                        Brush::Raise => Brush::Lower,
                        Brush::Lower => Brush::Raise,
                        Brush::Scoop => Brush::Pour,
                        Brush::Water | Brush::Spring => Brush::Drain,
                        _ => Brush::Restore,
                    };
                }
                if self.hold > 0. && !press {
                    return;
                }
                if matches!(tool, Brush::Soil | Brush::Grass | Brush::Stone | Brush::Sand | Brush::Restore)
                    && self.last.is_some_and(|q| q.distance(pos) < self.radius * 0.18)
                {
                    return;
                }
                if tool == Brush::Ramp {
                    if press && self.ramp.is_none() {
                        self.ramp = Some(pos);
                        self.down = false;
                        self.status = "Choose the far end of the ramp".into();
                        return;
                    }
                    if !press {
                        return;
                    }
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

#[allow(clippy::too_many_arguments)]
fn input(
    mut t: ResMut<Tray>,
    mut workshop: ResMut<hearthling::ferracotta::kiln::Kiln>,
    selection: Option<Res<Fvr03ProductionVoxelSelectionResource>>,
    controls: Query<&UiPointer>,
    time: Res<Time<Real>>,
    mut keys: ResMut<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    ui: Option<Res<bevy::ui::UiScale>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    cameras: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    mut follow: Option<ResMut<Fvr04ProductionCreatureFollowResource>>,
    hand: Option<Res<god_hand::HandInteraction>>,
) {
    let Ok(win) = windows.single() else { return };
    t.block = false;
    t.growth = None;
    if runtime.is_some() {
        t.preview = None;
        t.pointer = None;
    }
    // Desktop can present several frames between authoritative updates.
    let now = time.elapsed_secs_f64();
    let dt = t.last_update.replace(now).map_or(0., |last| (now - last).clamp(0., 0.25) as f32);
    t.elapsed = (t.elapsed + dt).min(0.6);
    t.hold -= dt;
    let left = mouse.pressed(MouseButton::Left);
    let finishing = !left
        && t.down
        && mouse.just_released(MouseButton::Left)
        && matches!(t.tool, Tool::Brush(b) if b != Brush::Ramp)
        && t.last.is_some();
    if !win.focused {
        t.queued = None;
        t.reset();
        return;
    }
    if !left {
        t.down = false;
        if !finishing && t.queued.is_none() {
            t.reset();
        }
    }
    if !terrain.as_ref().is_some_and(|s| island::is_v2(&s.0)) || hand.is_some_and(|h| h.held.is_some()) {
        return;
    }
    if keys.clear_just_pressed(KeyCode::F9) {
        t.act(Action::Toggle);
        t.block = true;
        return;
    }
    if t.open && (keys.clear_just_pressed(KeyCode::Escape) || mouse.just_pressed(MouseButton::Right)) {
        t.act(Action::Cancel);
        t.block = true;
        return;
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
        if let Some(r) = runtime.as_ref() {
            if let Some((pos, shift)) = t.queued.take() {
                let held = t.down;
                t.down = true;
                t.aim(r.runtime.world(), pos, true, shift);
                if !held {
                    t.down = false;
                }
                return;
            }
        }
    }
    let Some(cursor) = win.cursor_position() else {
        t.reset();
        return;
    };
    let scale = ui.map_or(1., |s| s.0);
    let size = Vec2::new(win.width(), win.height()) / scale;
    let pressed = mouse.just_pressed(MouseButton::Left);
    let layout = tray::layout(&t, size);
    let hit = layout.iter().rev().find(|b| b.rect.contains(cursor / scale));
    if let Some(button) = hit {
        t.block = true;
        if pressed {
            if let Some(a) = button.action {
                t.act(a)
            }
        }
        return;
    }
    if !t.open {
        if pressed && controls.iter().all(|p| *p == UiPointer::None) {
            if let Some(runtime) = runtime.as_ref() {
                let w = runtime.runtime.world();
                let target = selection.as_ref().and_then(|v| v.hovered);
                if target.is_some_and(|v| {
                    v.kind == StableVoxelRefKind::Creature
                        || v.stable_id
                            .is_some_and(|id| w.island_dressing_state().is_some_and(|d| d.eggs.contains_key(&id.raw())))
                }) {
                    return;
                }
                if let Some(ray) =
                    cameras.iter().filter(|(c, _)| c.is_active).find_map(|(c, g)| c.viewport_to_world(g, cursor).ok())
                {
                    t.block = workshop.pick(w, ray);
                }
            } else {
                workshop.pending_pick =
                    cameras.iter().filter(|(c, _)| c.is_active).find_map(|(c, g)| c.viewport_to_world(g, cursor).ok());
            }
        }
        return;
    }
    if pressed {
        t.down = true;
        t.stroke = false;
        t.last = None;
        t.level = None;
    }
    let Some(terrain) = terrain else { return };
    let Some(ray) = cameras.iter().filter(|(c, _)| c.is_active).find_map(|(c, g)| c.viewport_to_world(g, cursor).ok())
    else {
        return;
    };
    let dir = *ray.direction;
    let Some(hit) = terrain.0.surface().ray_hit(
        Vec3f::new(ray.origin.x, ray.origin.y, ray.origin.z),
        Vec3f::new(dir.x, dir.y, dir.z),
        4000.,
    ) else {
        return;
    };
    let mut pos = Vec3::new(hit.x, hit.y, hit.z);
    if t.grid {
        pos.x = pos.x.round();
        pos.z = pos.z.round();
    }
    t.pointer = Some(pos);
    // A drag can end between periodic brush samples. Keep its previous
    // point and undo snapshot until edit() has joined the last segment.
    if finishing {
        if t.last.is_none_or(|p| p.xz().distance(pos.xz()) < t.radius * 0.18) {
            t.reset();
            return;
        }
        t.hold = 0.;
        t.down = true;
    }
    if let Some(r) = runtime {
        t.aim(r.runtime.world(), pos, pressed, shift);
    } else if pressed || finishing {
        t.queued = Some((pos, shift));
    }
    if finishing {
        t.down = false;
    }
}

fn edit(
    mut t: ResMut<Tray>,
    runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    mut frame: Option<ResMut<LiveBrainPresentationFrameResource>>,
) {
    let Some(mut runtime) = runtime else { return };
    let rt = &mut runtime.runtime;
    if rt.world().island_dressing_state().is_none() {
        return;
    }
    let before = rt.world().island_dressing_state().and_then(|s| s.village.as_ref()).map(|v| v.revision);
    if let Some(redo) = t.history.take() {
        let saved = if redo { t.redo.pop() } else { t.undo.pop() };
        if let Some(v) = saved {
            let current = rt.world().village_snapshot();
            match rt.restore_village(v.clone()) {
                Ok(()) => {
                    if redo {
                        t.undo.push(current)
                    } else {
                        t.redo.push(current)
                    }
                }
                Err(e) => {
                    t.status = e.into();
                    if redo {
                        t.redo.push(v)
                    } else {
                        t.undo.push(v)
                    }
                }
            }
        }
    }
    if let Some(action) = t.pending.take() {
        let place = matches!(&action, Shape::Place(_, None));
        let moved = matches!(&action, Shape::Place(_, Some(_)));
        let mut batch = Vec::new();
        if let Shape::Paint { tool, center, radius, strength, softness, target } = action {
            let end = Vec3::new(center[0], target, center[1]);
            let start = if tool == Brush::Ramp { t.ramp.take() } else { t.last };
            if let Some(from) = start {
                let n = (from.xz().distance(end.xz()) / (radius * 0.6)).ceil().clamp(1., 64.) as usize;
                for i in 1..n {
                    let p = from.lerp(end, i as f32 / n as f32);
                    batch.push(Shape::Paint {
                        tool,
                        center: [p.x, p.z],
                        radius,
                        strength: if tool == Brush::Ramp { 1. } else { strength },
                        softness,
                        target: p.y,
                    });
                }
            }
            t.last = Some(end);
        }
        batch.push(action);
        for a in batch {
            match rt.shape_island(a) {
                Ok(old) => {
                    t.record(old);
                    t.status.clear();
                    if place && t.down {
                        t.firing = Some(rt.world().village_snapshot().latest());
                    }
                    if moved {
                        t.picked = None;
                        t.tool = Tool::Move;
                    } else if place && !t.repeat {
                        t.tool = Tool::Move;
                    }
                }
                Err(e) => {
                    t.status = e.into();
                    break;
                }
            }
        }
    }
    let dt = std::mem::take(&mut t.elapsed);
    if let Err(e) = rt.advance_shaping(dt, t.firing, t.growth) {
        t.status = e.to_string();
    }
    if let Some(v) = rt.world().island_dressing_state().and_then(|s| s.village.as_ref()) {
        t.clay = v.clay;
        if let Some(id) = t.firing {
            t.status = format!("Firing   {:.0}%", 100. * v.progress(id));
        }
        if before != Some(v.revision) {
            if let Some(f) = frame.as_mut() {
                f.refresh_world_objects(rt.world());
            }
        }
    }
}
