use super::*;
use ferracotta_core::SourceMesh;
use std::time::Duration;

pub(super) struct Geometry {
    source: Arc<SourceMesh>,
    nodes: Vec<SpineNode>,
    posed: Option<(Arc<rig::Rig>, f32)>,
    points: Vec<Vec3>,
    boxes: Vec<(Vec3, Vec3)>,
    coverage: Option<Coverage>,
}

// A circular cursor alone cannot show paint reaching across a welded finger web.
// Count only connected points, using the same falloff as the next dab.
struct Coverage {
    vertex: usize,
    radius: Option<f32>,
    piece: Option<Vec<bool>>,
    skin: Arc<Vec<rig::Weights>>,
    points: usize,
    joints: Vec<usize>,
}

impl Coverage {
    fn covers(&self, vertex: usize, radius: Option<f32>) -> bool {
        self.radius == radius && self.piece.as_ref().map_or(self.vertex == vertex, |m| m.get(vertex) == Some(&true))
    }
}

impl Workspace {
    fn coverage(&self) -> Option<&Coverage> {
        if self.mode != Mode::Weights || self.picking {
            return None;
        }
        let area = self.geometry.as_ref()?.coverage.as_ref()?;
        area.covers(self.vertex?, (!self.whole_piece).then(|| self.brush())).then_some(area)
    }

    pub(in crate::editor) fn brush_area(&self) -> Option<(usize, &[usize])> {
        self.coverage().map(|a| (a.points, a.joints.as_slice()))
    }

    pub(super) fn hovered_weight_piece(&self, source: &Arc<SourceMesh>) -> Option<(usize, &[bool])> {
        let area = self.coverage()?;
        Arc::ptr_eq(source, &self.geometry.as_ref()?.source)
            .then(|| area.piece.as_deref().map(|p| (area.vertex, p)))
            .flatten()
    }
}
const CHUNK: usize = 64;
impl Geometry {
    fn new(src: &Arc<SourceMesh>, nodes: &[SpineNode], rig: &Arc<rig::Rig>, grip: f32) -> Self {
        let mut points: Vec<_> =
            src.vertices.iter().map(|&p| Vec3::from_array(src.fitted_position(p, nodes))).collect();
        // A bent fingertip may be nowhere near its resting triangles.
        // The other surface tools operate in the unposed editing space.
        let posed = (grip > 0.).then(|| {
            let palette = rig.palette(&rig.rest(src, nodes), AnimationActivity::Idle, 0., grip);
            for (p, skin) in points.iter_mut().zip(rig.skin.iter()) {
                let rest = p.to_array();
                *p = skin.iter().map(|(i, w)| Vec3::from_array(palette[i as usize].point(rest)) * w).sum();
            }
            (rig.clone(), grip)
        });
        let boxes = src
            .triangles
            .chunks(CHUNK)
            .map(|faces| {
                faces.iter().flatten().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(l, h), &i| {
                    (l.min(points[i as usize]), h.max(points[i as usize]))
                })
            })
            .collect();
        Self { source: src.clone(), nodes: nodes.to_vec(), posed, points, boxes, coverage: None }
    }
    fn preview_brush(&mut self, rig: &rig::Rig, vertex: usize, radius: Option<f32>) {
        if self.coverage.as_ref().is_some_and(|area| area.covers(vertex, radius) && Arc::ptr_eq(&area.skin, &rig.skin))
        {
            return;
        }
        self.coverage = None;
        let mut reach = vec![0.; rig.bones.len()];
        let mut points = 0;
        let mut count = |i: usize, falloff: f32| {
            if let Some((id, _)) = rig.skin[i].dominant() {
                reach[id as usize] += falloff;
            }
            points += 1;
        };
        let piece = if let Some(radius) = radius {
            let Ok(picked) = rig::brush_selection(&self.source, vertex, radius) else { return };
            for (i, falloff) in picked {
                count(i, falloff);
            }
            None
        } else {
            // A single mask serves the click preview, the joint counts and every
            // hover on this connected piece until the clay or weights change.
            let Ok(mask) = rig::piece_mask(&self.source, &[vertex]) else { return };
            for (i, &included) in mask.iter().enumerate() {
                if included {
                    count(i, 1.);
                }
            }
            Some(mask)
        };
        let mut joints: Vec<_> = (0..reach.len()).filter(|&i| reach[i] > 0.).collect();
        joints.sort_by(|&a, &b| reach[b].total_cmp(&reach[a]));
        self.coverage = Some(Coverage { vertex, radius, piece, skin: rig.skin.clone(), points, joints });
    }
    // Retain original face numbers, including after a degenerate triangle.
    // A renderer may have discarded or rearranged those triangles.
    fn pick(&self, o: Vec3, d: Vec3) -> Option<(usize, usize)> {
        let inv = d.map(|v| if v.abs() < 1e-9 { 1e9 } else { v.recip() });
        let mut nearest = f32::INFINITY;
        let mut hit = None;
        for (i, &(lo, hi)) in self.boxes.iter().enumerate() {
            let a = (lo - o - Vec3::splat(1e-6)) * inv;
            let b = (hi - o + Vec3::splat(1e-6)) * inv;
            if a.min(b).max_element().max(0.) > a.max(b).min_element().min(nearest) {
                continue;
            }
            let start = i * CHUNK;
            for (j, tri) in self.source.triangles[start..].iter().take(CHUNK).enumerate() {
                let [a, b, c] = tri.map(|v| self.points[v as usize]);
                let (u, v) = (b - a, c - a);
                let p = d.cross(v);
                let det = u.dot(p);
                if det.abs() < 1e-12 {
                    continue;
                }
                let w = o - a;
                let x = w.dot(p) / det;
                if !(0.0..=1.).contains(&x) {
                    continue;
                }
                let q = w.cross(u);
                let y = d.dot(q) / det;
                if y < 0. || x + y > 1. {
                    continue;
                }
                let t = v.dot(q) / det;
                if t <= 0. || t >= nearest {
                    continue;
                }
                nearest = t;
                let pos = o + d * t;
                let vertex = tri
                    .iter()
                    .copied()
                    .min_by(|&a, &b| {
                        self.points[a as usize]
                            .distance_squared(pos)
                            .total_cmp(&self.points[b as usize].distance_squared(pos))
                    })
                    .unwrap();
                hit = Some((start + j, vertex as usize));
            }
        }
        hit
    }
}

pub(super) fn focus(
    bp: &CreatureBlueprint,
    driver: &CreatureAnimationDriver,
    index: usize,
    orbit: &mut StudioOrbitCamera,
) -> bool {
    let Some((rig, src)) = bp.design.rig.as_ref().zip(bp.design.source.as_ref()) else { return false };
    let Some(bone) = rig.bones.get(index) else { return false };
    let pose = solve_creature_pose(bp, driver.activity, driver.time_sec, driver.speed, driver.ground_y);
    let visual = crate::runtime::visual_transform(driver, &pose);
    let rest = rig.rest(src, SpineSdf::from_blueprint(bp).nodes());
    let palette = rig.palette(&rest, driver.activity, driver.time_sec, driver.grip);
    let pivot = |i: usize| visual.transform_point(Vec3::from_array(palette[i].point(rest[i])));
    orbit.target = pivot(index);
    let span = rig
        .bones
        .iter()
        .enumerate()
        .filter(|(i, b)| b.parent == Some(index as u16) || bone.parent == Some(*i as u16))
        .map(|(i, _)| pivot(i).distance(orbit.target))
        .filter(|d| *d > 0.005)
        .min_by(f32::total_cmp)
        .unwrap_or(0.23);
    orbit.distance = (span * 4.2).clamp(0.42, 2.4);
    true
}

struct Frame<'a> {
    camera: &'a Camera,
    view: &'a GlobalTransform,
    visual: Transform,
    nodes: Vec<SpineNode>,
    pivots: Vec<Vec3>,
    grip: f32,
}
impl<'a> Frame<'a> {
    fn new(
        camera: &'a Camera,
        view: &'a GlobalTransform,
        bp: &CreatureBlueprint,
        driver: &CreatureAnimationDriver,
    ) -> Option<Self> {
        let (rig, src) = bp.design.rig.as_deref().zip(bp.design.source.as_deref())?;
        let pose = solve_creature_pose(bp, driver.activity, driver.time_sec, driver.speed, driver.ground_y);
        let visual = crate::runtime::visual_transform(driver, &pose);
        let nodes = SpineSdf::from_blueprint(bp).nodes().to_vec();
        let rest = rig.rest(src, &nodes);
        let palette = rig.palette(&rest, driver.activity, driver.time_sec, driver.grip);
        let pivots = palette.iter().zip(rest).map(|(t, p)| Vec3::from_array(t.point(p))).collect();
        Some(Self { camera, view, visual, nodes, pivots, grip: driver.grip })
    }
    fn pixel(&self, p: Vec3) -> Option<Vec2> {
        self.camera.world_to_viewport(self.view, self.visual.transform_point(p)).ok()
    }
    fn scale(&self) -> f32 {
        self.camera.logical_viewport_size().map_or(1., |size| ui::scale(size).clamp(0.55, 1.35))
    }
    fn nearest(&self, cursor: Vec2, w: &Workspace, rig: &rig::Rig) -> Option<usize> {
        self.pivots
            .iter()
            .enumerate()
            .filter(|(i, _)| w.shown(rig, *i))
            .filter_map(|(i, &p)| {
                let d = self.pixel(p)?.distance(cursor);
                (d <= 14. * self.scale()).then_some((i, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|v| v.0)
    }
    fn surface(
        &self,
        src: &Arc<SourceMesh>,
        rig: &Arc<rig::Rig>,
        w: &mut Workspace,
        cursor: Vec2,
    ) -> Option<(usize, usize)> {
        if w.geometry.as_ref().is_none_or(|g| {
            !Arc::ptr_eq(src, &g.source)
                || g.nodes != self.nodes
                || match &g.posed {
                    Some((prev, grip)) => !Arc::ptr_eq(prev, rig) || *grip != self.grip,
                    None => self.grip > 0.,
                }
        }) {
            w.geometry = Some(Geometry::new(src, &self.nodes, rig, self.grip));
        }
        let ray = self.camera.viewport_to_world(self.view, cursor).ok()?;
        let inv = self.visual.to_matrix().inverse();
        w.geometry
            .as_ref()?
            .pick(inv.transform_point3(ray.origin), inv.transform_vector3(*ray.direction).normalize_or_zero())
    }
    fn drag(&self, src: &SourceMesh, p: Vec3, screen: Vec2) -> Option<(Vec3, Vec3)> {
        // Convert the screen plane back through the cage, including a baby
        // or an asymmetrically stretched torso. Use the local Jacobian.
        let fitted = |v: Vec3| Vec3::from_array(src.fitted_position(v.to_array(), &self.nodes));
        let q = fitted(p);
        let (dx, dy) = gizmo::drag_steps(self.camera, self.view, &self.visual, q, screen)?;
        let axis = |a| (fitted(p + a * 0.001) - q) * 1000.;
        let jac = Mat3::from_cols(axis(Vec3::X), axis(Vec3::Y), axis(Vec3::Z));
        if jac.determinant().abs() < 1e-6 {
            return Some((dx, dy));
        }
        let inv = jac.inverse();
        Some((inv * dx, inv * dy))
    }
}

pub(super) struct Drag {
    initial: CreatureBlueprint,
    start: Vec2,
    moved: bool,
    kind: Kind,
}
enum Kind {
    Shift { bone: String, p: Vec3, dx: Vec3, dy: Vec3 },
    Branch { parent: String, p: Vec3, dx: Vec3, dy: Vec3, end: Vec3, grow: bool },
    Sculpt { vertex: usize, dx: Vec3, dy: Vec3 },
    Bend { bone: String, center: Vec2, angle: f32, initial: [f32; 3] },
    Brush { last: usize, at: Option<Vec2> },
}
const RING: f32 = 66.;
fn name(bp: &CreatureBlueprint) -> String {
    let Some(r) = &bp.design.rig else { return "Joint".into() };
    let mut next = r.bones.len();
    loop {
        let name = format!("Joint.{next:02}");
        if r.index(&name).is_err() {
            return name;
        }
        next += 1;
    }
}

fn stroke(
    t: &mut Tools,
    history: &mut StudioHistory,
    bp: &mut CreatureBlueprintComponent,
    v: usize,
    first: bool,
    via: &[usize],
) -> bool {
    let w = &t.rig;
    let radius = w.brush();
    let edit = if w.mode == Mode::Finish {
        let Some(change) = w.finish(&bp.blueprint, Some(v)) else {
            return false;
        };
        change
    } else if w.mode == Mode::Weights {
        let Some(b) = bp.blueprint.design.rig.as_ref().and_then(|r| r.bones.get(w.selected)) else {
            return false;
        };
        w.weight_edit(v, b)
    } else {
        Change::Smooth { vertex: v, strength: w.strength, radius }
    };
    commit_path(t, history, bp, edit, first, via)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::editor) fn input(
    state: &mut StudioState,
    history: &mut StudioHistory,
    bp: &mut CreatureBlueprintComponent,
    driver: &CreatureAnimationDriver,
    cam: &Camera,
    view: &GlobalTransform,
    cursor: Vec2,
    left: pointer::Left,
) {
    use Gesture as G;
    use Mode as M;
    let t = &mut state.tools;
    let w = &mut t.rig;
    (w.hover, w.vertex, w.face) = (None, None, None);
    if w.mode == M::Clips
        || (w.mode == M::Reduce && !w.fusing)
        || w.prompt.is_some()
        || w.field.is_some()
        || w.slider.is_some()
    {
        return;
    }
    let preview = w.preview.as_ref().filter(|p| w.gesture == G::Reshape && p.edit.is_some()).map(|p| p.view.clone());
    let visible = preview.as_deref().unwrap_or(&bp.blueprint);
    let Some(frame) = Frame::new(cam, view, visible, driver) else { return };
    let Some((rig, src)) = visible.design.rig.as_ref().zip(visible.design.source.as_ref()) else { return };
    if w.selected >= rig.bones.len() {
        w.select(0);
    }
    if w.picking {
        if !t.over_ui {
            if let Some((_, vertex)) = frame.surface(src, rig, w, cursor) {
                (w.vertex, w.hover) = (Some(vertex), rig.skin[vertex].dominant().map(|(i, _)| i as usize));
                if let Some(index) = w.hover.filter(|_| left.press) {
                    w.select(index);
                    w.hover = None;
                    if w.visibility == Visibility::Hidden {
                        w.visibility = Visibility::Local;
                    }
                }
            }
        }
        return;
    }
    if !t.over_ui {
        if matches!(w.mode, M::Bones | M::Pose) {
            w.hover = frame.nearest(cursor, w, rig);
        } else if let Some((face, v)) = frame.surface(src, rig, w, cursor) {
            (w.face, w.vertex) = (Some(face), Some(v));
            if w.mode == M::Weights {
                let radius = (!w.whole_piece).then(|| w.brush());
                if let Some(geo) = w.geometry.as_mut() {
                    geo.preview_brush(rig, v, radius);
                }
            }
        }
    }
    if left.press && !t.over_ui {
        if w.mode == M::Reduce {
            if let Some(vertex) = w.vertex {
                if let Ok(shell) = rig::piece_mask(src, &[vertex]) {
                    if let Some(i) = w.pieces.iter().position(|&v| shell.get(v) == Some(&true)) {
                        w.pieces.remove(i);
                    } else {
                        w.pieces.push(vertex);
                    }
                }
            }
            return;
        }
        if matches!(w.mode, M::Pose | M::Bones) && !w.shown(rig, w.selected) {
            return;
        }
        let mut start = cursor;
        let kind = match w.mode {
            M::Pose => {
                let (b, center, scale) = (&rig.bones[w.selected], frame.pixel(frame.pivots[w.selected]), frame.scale());
                let angle = w.angles(b)[w.axis].to_radians();
                let knob = center.map(|p| p + Vec2::new(-angle.sin(), -angle.cos()) * RING * scale);
                if let Some(i) = w.hover.filter(|_| knob.is_none_or(|p| p.distance(cursor) > 9. * scale)) {
                    w.select(i);
                    return;
                }
                let Some(center) = center.filter(|c| (c.distance(cursor) - RING * scale).abs() <= 13. * scale) else {
                    return;
                };
                Kind::Bend { bone: b.name.clone(), center, angle: (cursor - center).to_angle(), initial: w.angles(b) }
            }
            M::Bones => {
                if w.gesture == G::Reparent {
                    if let Some(i) = w.hover {
                        action(Action::Select(i), state, history, bp, &mut driver.clone());
                    }
                    return;
                }
                let Some(i) = w.hover else { return };
                w.select(i);
                let b = &rig.bones[w.selected];
                let p = Vec3::from_array(b.position);
                if matches!(w.gesture, G::Branch | G::Grow) {
                    let Some(anchor) = frame.pixel(frame.pivots[w.selected]) else { return };
                    start = anchor;
                    let Some((dx, dy)) = frame.drag(src, p, anchor) else { return };
                    Kind::Branch { parent: b.name.clone(), p, dx, dy, end: p, grow: w.gesture == G::Grow }
                } else {
                    let Some((dx, dy)) = frame.drag(src, p, start) else { return };
                    Kind::Shift { bone: b.name.clone(), p, dx, dy }
                }
            }
            M::Clips | M::Reduce => return,
            M::Mesh | M::Weights | M::Finish => {
                let Some((vertex, face)) = w.vertex.zip(w.face) else { return };
                (w.last, w.last_face) = (Some(vertex), Some(face));
                if w.targets_piece() {
                    stroke(t, history, bp, vertex, true, &[]);
                    return;
                }
                if w.mode == M::Mesh && w.gesture == G::Reshape {
                    return;
                }
                if w.mode == M::Finish {
                    if w.scope == Scope::Shell && (w.flood || w.shell.is_none()) {
                        w.shell = Some(vertex);
                    }
                    if w.flood && w.scope != Scope::Brush {
                        stroke(t, history, bp, vertex, true, &[]);
                        return;
                    }
                }
                if matches!(w.mode, M::Weights | M::Finish) || w.gesture == G::Smooth {
                    let initial = bp.blueprint.clone();
                    let moved = stroke(t, history, bp, vertex, true, &[]);
                    t.rig.drag =
                        Some(Drag { initial, start, moved, kind: Kind::Brush { last: vertex, at: Some(start) } });
                    return;
                }
                let p = Vec3::from_array(src.vertices[vertex]);
                let edit = match w.gesture {
                    G::Split => Some(Change::Split { face }),
                    G::Extrude => Some(Change::Extrude { face, distance: w.extrusion }),
                    G::Place(shape) => {
                        Some(w.shape_change(shape, rig.bones[w.selected].name.clone(), p.to_array(), false))
                    }
                    _ => None,
                };
                if let Some(edit) = edit {
                    commit(t, history, bp, edit, true);
                    return;
                }
                let Some((dx, dy)) = frame.drag(src, p, start) else { return };
                Kind::Sculpt { vertex, dx, dy }
            }
        };
        w.drag = Some(Drag { initial: bp.blueprint.clone(), start, moved: false, kind });
    }
    let Some(mut drag) = w.drag.take() else { return };
    if !left.held && !left.released {
        return;
    }
    let delta = cursor - drag.start;
    let mut edit = None;
    if drag.moved || delta.length() > 2. {
        match &mut drag.kind {
            Kind::Shift { bone, p, dx, dy } => {
                edit = Some(Change::Move {
                    bone: bone.clone(),
                    position: (*p + *dx * delta.x + *dy * delta.y).to_array(),
                    carry: w.carry,
                })
            }
            Kind::Branch { parent, p, dx, dy, end, grow } => {
                *end = *p + *dx * delta.x + *dy * delta.y;
                if left.released && !t.over_ui && delta.length() > 6. {
                    let change = Change::Add {
                        name: name(&bp.blueprint),
                        parent: parent.clone(),
                        position: end.to_array(),
                        radius: w.radius,
                        grow: *grow,
                        weld: *grow && w.weld,
                    };
                    let next = rig.bones.len();
                    if commit(t, history, bp, change, true) {
                        t.rig.select(next);
                    }
                    return;
                }
            }
            Kind::Sculpt { vertex, dx, dy } => {
                edit = Some(Change::Sculpt {
                    vertex: *vertex,
                    delta: (*dx * delta.x + *dy * delta.y).to_array(),
                    radius: w.brush(),
                });
            }
            Kind::Bend { bone, center, angle, initial } => {
                let mut degrees = *initial;
                let diff = *angle - (cursor - *center).to_angle();
                degrees[w.axis] =
                    (degrees[w.axis] + diff.sin().atan2(diff.cos()).to_degrees()).round().clamp(-180., 180.);
                edit = Some(w.turn(bone.clone(), degrees));
            }
            Kind::Brush { last, at } => {
                let from = std::mem::replace(at, w.vertex.map(|_| cursor));
                if let Some(v) = w.vertex.filter(|&v| v != *last) {
                    let paint = w.mode == M::Finish || w.mode == M::Weights && w.gesture != G::Smooth;
                    let mut via = Vec::new();
                    if let Some(from) = from.filter(|_| paint && w.brush() > 0.) {
                        let p = Vec3::from_array(src.vertices[v]);
                        if let Some((dx, dy)) = frame.drag(src, p, cursor) {
                            let delta = cursor - from;
                            let count = ((dx * delta.x + dy * delta.y).length() / (0.5 * w.brush()))
                                .ceil()
                                .clamp(1., 32.) as usize;
                            for i in 1..count {
                                let Some((_, id)) =
                                    frame.surface(src, rig, w, from.lerp(cursor, i as f32 / count as f32))
                                else {
                                    via.clear();
                                    break;
                                };
                                if id != via.last().copied().unwrap_or(*last) {
                                    via.push(id);
                                }
                            }
                            if via.last() == Some(&v) {
                                via.pop();
                            }
                        }
                    }
                    (*last, w.last, w.last_face) = (v, Some(v), w.face);
                    drag.moved |= stroke(t, history, bp, v, !drag.moved, &via);
                }
            }
        }
    }
    if let Some(change) = edit {
        let mut next = drag.initial.clone();
        match rig::apply(&mut next, &change) {
            Ok(()) if next != bp.blueprint => {
                if !drag.moved {
                    history.push(drag.initial.clone());
                }
                (drag.moved, bp.blueprint) = (true, next);
                bp.mark_dirty();
            }
            Err(e) => t.notice = Some(e),
            _ => {}
        }
    }
    if left.held {
        t.rig.drag = Some(drag);
    }
}

pub(in crate::editor) fn wheel(
    state: &mut StudioState,
    history: &mut StudioHistory,
    bp: &mut CreatureBlueprintComponent,
    lines: f32,
    when: Duration,
) -> bool {
    let t = &mut state.tools;
    let w = &mut t.rig;
    if w.mode != Mode::Pose || w.picking || w.prompt.is_some() || w.field.is_some() || !lines.is_finite() {
        return false;
    }
    let Some(i) = w.hover else { return false };
    let Some(b) = bp.blueprint.design.rig.as_ref().and_then(|r| r.bones.get(i)) else { return false };
    let axis = w.axis;
    let first = w
        .wheel
        .is_none_or(|(last, k, time)| last != i || axis != k || when.saturating_sub(time) > Duration::from_millis(350));
    w.select(i);
    w.wheel = Some((i, axis, when));
    let mut angles = w.angles(b);
    angles[axis] = (angles[axis] + lines * 5.).clamp(-180., 180.);
    let change = w.turn(b.name.clone(), angles);
    commit(t, history, bp, change, first);
    true
}

pub(in crate::editor) fn draw(
    w: &Workspace,
    bp: &CreatureBlueprint,
    driver: &CreatureAnimationDriver,
    g: &mut Gizmos<game::Guides>,
    cam: &Camera,
    view: &GlobalTransform,
) {
    use Mode as M;
    let (Some(frame), Some(rig)) = (Frame::new(cam, view, bp, driver), &bp.design.rig) else { return };
    if matches!(w.mode, M::Clips | M::Reduce) || w.prompt.is_some() || w.selected >= rig.bones.len() {
        return;
    }
    let (amber, mint, ink) =
        (Color::srgb(1., 0.68, 0.20), Color::srgb(0.33, 0.97, 0.85), Color::srgb(0.12, 0.075, 0.10));
    let at = |p| gizmo::plane(cam, view, p);
    let strip =
        |g: &mut Gizmos<game::Guides>, pts: &[Vec2], col: Color| g.linestrip(pts.iter().copied().filter_map(at), col);
    let scale = frame.scale();
    let marker = |g: &mut Gizmos<game::Guides>, p: Vec2, r: f32, c: Color| {
        let r = r * scale;
        if let Some((a, b)) = at(p).zip(at(p + Vec2::X)) {
            let (size, iso) = (a.distance(b), Isometry3d::new(a, view.rotation()));
            for extra in [2., 1.] {
                g.circle(iso, (r + extra) * size, ink);
            }
            for j in 0..(r / 1.6).ceil() as usize {
                g.circle(iso, (r - j as f32 * 1.6) * size, c);
            }
        }
    };
    let pos = |i: usize| frame.pixel(frame.pivots[i]);
    if w.picking {
        if let Some((joint, vertex)) = w.hover.zip(w.vertex) {
            let point = w.geometry.as_ref().and_then(|g| g.points.get(vertex)).and_then(|p| frame.pixel(*p));
            if let Some((from, to)) = point.zip(pos(joint)) {
                strip(g, &[from, to], mint);
                marker(g, to, 7., amber);
                marker(g, from, 4., Color::WHITE);
            }
        }
        return;
    }
    if matches!(w.mode, M::Bones | M::Pose) {
        for (i, bone) in rig.bones.iter().enumerate().skip(1) {
            let Some(parent) = bone.parent.map(usize::from) else { continue };
            if !w.shown(rig, i) || !w.shown(rig, parent) {
                continue;
            }
            if w.mode == M::Pose && i != w.selected && parent != w.selected && w.hover != Some(i) {
                continue;
            }
            let Some((a, b)) = pos(parent).zip(pos(i)) else { continue };
            let col = if i == w.selected {
                amber
            } else if parent == w.selected {
                mint
            } else {
                Color::srgba(0.96, 0.86, 0.67, 0.66)
            };
            let side = (b - a).normalize_or_zero().perp() * (a.distance(b) * 0.12).min(5.5 * scale);
            let mid = a.lerp(b, 0.24);
            strip(g, &[a, mid + side, b, mid - side, a], col);
        }
        if let Some(Drag { kind: Kind::Branch { p, end, grow, .. }, .. }) = &w.drag {
            if let Some(src) = &bp.design.source {
                let fitted = |v: Vec3| frame.pixel(Vec3::from_array(src.fitted_position(v.to_array(), &frame.nodes)));
                if let Some((a, b)) = fitted(*p).zip(fitted(*end)) {
                    strip(g, &[a, b], mint);
                    if *grow {
                        let right = frame.visual.rotation.inverse() * *view.right();
                        if let Some(side) = fitted(*end + right * w.radius) {
                            let offset = (b - a).normalize_or_zero().perp() * b.distance(side);
                            for sign in [-1., 1.] {
                                strip(g, &[a + offset * sign, b + offset * sign * 0.76], mint);
                            }
                        }
                    }
                    marker(g, b, 7., mint);
                }
            }
        }
        for i in 0..rig.bones.len() {
            if i != w.selected && w.shown(rig, i) {
                if let Some(p) = pos(i) {
                    let hover = w.hover == Some(i);
                    marker(g, p, if hover { 7. } else { 4. }, if hover { Color::WHITE } else { mint });
                }
            }
        }
    }
    if let Some(p) = pos(w.selected)
        .filter(|_| w.mode == M::Weights || (matches!(w.mode, M::Bones | M::Pose) && w.shown(rig, w.selected)))
    {
        marker(g, p, 7.5, amber);
        if w.mode == M::Pose {
            let colors = [Color::srgb(1., 0.40, 0.33), mint, Color::srgb(0.38, 0.72, 1.)];
            let (axis, bone) = (colors[w.axis], &rig.bones[w.selected]);
            let angle = w.angles(bone)[w.axis].to_radians();
            if w.orienting {
                let frame_to_view = view.rotation().inverse() * frame.visual.rotation * Quat::from_array(bone.basis());
                for (i, direction) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
                    let dir = frame_to_view * direction;
                    let end = p + Vec2::new(dir.x, -dir.y) * (RING - 12.) * scale;
                    strip(g, &[p, end], colors[i]);
                    marker(g, end, if w.axis == i { 5. } else { 3. }, colors[i]);
                }
            }
            let on = |a: f32, r: f32| p + Vec2::new(-a.sin(), -a.cos()) * r * scale;
            let full = std::f32::consts::TAU;
            for (r, c) in [(RING - 1.5, ink), (RING + 1.5, ink), (RING, axis)] {
                g.linestrip((0..=80).filter_map(|i| at(on(full * i as f32 / 80., r))), c);
            }
            for i in 0..24 {
                let (a, ext) = (full * i as f32 / 24., if i % 6 == 0 { 12. } else { 5. });
                strip(g, &[on(a, RING + 3.), on(a, RING + ext)], axis);
            }
            g.linestrip((0..=48).filter_map(|i| at(on(angle * i as f32 / 48., RING - 4.))), Color::WHITE);
            marker(g, on(angle, RING), 6.5, Color::WHITE);
        }
    }
    if matches!(w.mode, M::Weights | M::Mesh | M::Finish) {
        if let Some((geo, vertex)) = w.geometry.as_ref().zip(w.vertex) {
            let Some(p) = geo.points.get(vertex).and_then(|&v| frame.pixel(v)) else { return };
            let v = geo.points[vertex];
            let face_mode = matches!(w.gesture, Gesture::Split | Gesture::Extrude);
            if let Some(tri) = w.face.and_then(|i| geo.source.triangles.get(i)) {
                g.linestrip(
                    tri.iter().chain([&tri[0]]).filter_map(|&i| frame.pixel(geo.points[i as usize]).and_then(at)),
                    if face_mode { amber } else { Color::srgba(0.95, 0.85, 0.69, 0.65) },
                );
            }
            if !face_mode {
                let radius = match w.gesture {
                    Gesture::Place(_) => w.size * 0.5,
                    Gesture::Reshape => 0.,
                    _ if w.targets_piece() => 0.,
                    _ => w.brush(),
                };
                let right = frame.visual.rotation.inverse() * *view.right();
                if let Some(edge) = frame.pixel(v + right * radius) {
                    let r = p.distance(edge);
                    if r > 4. {
                        let col = if w.brush_area().is_some_and(|(_, joints)| joints.len() > 1) { amber } else { mint };
                        g.linestrip(
                            (0..=60)
                                .filter_map(|i| at(p + Vec2::from_angle(i as f32 * std::f32::consts::TAU / 60.) * r)),
                            col,
                        );
                    }
                }
                marker(g, p, 4., Color::WHITE);
            }
        }
    }
}
