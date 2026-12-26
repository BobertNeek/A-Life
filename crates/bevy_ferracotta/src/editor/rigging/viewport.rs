use super::*;
use ferracotta_core::SourceMesh;
use std::time::Duration;

pub(super) struct Geometry {
    source: Arc<SourceMesh>,
    nodes: Vec<SpineNode>,
    points: Vec<Vec3>,
    boxes: Vec<(Vec3, Vec3)>,
}
const CHUNK: usize = 64;
impl Geometry {
    fn new(src: &Arc<SourceMesh>, nodes: &[SpineNode]) -> Self {
        let points: Vec<_> = src.vertices.iter().map(|&p| Vec3::from_array(src.fitted_position(p, nodes))).collect();
        let boxes = src
            .triangles
            .chunks(CHUNK)
            .map(|faces| {
                faces.iter().flatten().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(l, h), &i| {
                    (l.min(points[i as usize]), h.max(points[i as usize]))
                })
            })
            .collect();
        Self { source: src.clone(), nodes: nodes.to_vec(), points, boxes }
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

struct Frame<'a> {
    camera: &'a Camera,
    view: &'a GlobalTransform,
    visual: Transform,
    nodes: Vec<SpineNode>,
    pivots: Vec<Vec3>,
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
        Some(Self { camera, view, visual, nodes, pivots })
    }
    fn pixel(&self, p: Vec3) -> Option<Vec2> {
        self.camera.world_to_viewport(self.view, self.visual.transform_point(p)).ok()
    }
    fn nearest(&self, cursor: Vec2, w: &Workspace, rig: &rig::Rig) -> Option<usize> {
        self.pivots
            .iter()
            .enumerate()
            .filter(|(i, _)| w.shown(rig, *i))
            .filter_map(|(i, &p)| {
                let d = self.pixel(p)?.distance(cursor);
                (d <= 14.).then_some((i, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|v| v.0)
    }
    fn surface(&self, src: &Arc<SourceMesh>, w: &mut Workspace, cursor: Vec2) -> Option<(usize, usize)> {
        if w.geometry.as_ref().is_none_or(|g| !Arc::ptr_eq(src, &g.source) || g.nodes != self.nodes) {
            w.geometry = Some(Geometry::new(src, &self.nodes));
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
    Brush { last: usize },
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
) -> bool {
    let w = &t.rig;
    let radius = w.brush();
    if w.mode == Mode::Finish {
        let Some(change) = w.finish(&bp.blueprint, v) else {
            return false;
        };
        return commit(t, history, bp, change, first);
    }
    let edit = if w.mode == Mode::Weights {
        let Some(b) = bp.blueprint.design.rig.as_ref().and_then(|r| r.bones.get(w.selected)) else {
            return false;
        };
        Change::Weight { vertex: v, bone: b.name.clone(), value: w.weight, radius }
    } else {
        Change::Smooth { vertex: v, strength: w.strength, radius }
    };
    commit(t, history, bp, edit, first)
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
    let t = &mut state.tools;
    let w = &mut t.rig;
    w.hover = None;
    w.vertex = None;
    w.face = None;
    if matches!(w.mode, Mode::Clips | Mode::Reduce) || w.prompt.is_some() || w.field.is_some() || w.slider.is_some() {
        return;
    }
    let Some(frame) = Frame::new(cam, view, &bp.blueprint, driver) else {
        return;
    };
    let Some((rig, src)) = bp.blueprint.design.rig.as_ref().zip(bp.blueprint.design.source.as_ref()) else {
        return;
    };
    if w.selected >= rig.bones.len() {
        w.select(0);
    }
    if !t.over_ui {
        if matches!(w.mode, Mode::Bones | Mode::Pose) {
            w.hover = frame.nearest(cursor, w, rig);
        } else if let Some((face, v)) = frame.surface(src, w, cursor) {
            w.face = Some(face);
            w.vertex = Some(v);
        }
    }
    if left.press && !t.over_ui {
        if matches!(w.mode, Mode::Pose | Mode::Bones) && !w.shown(rig, w.selected) {
            return;
        }
        let mut start = cursor;
        let kind = match w.mode {
            Mode::Pose => {
                let b = &rig.bones[w.selected];
                let center = frame.pixel(frame.pivots[w.selected]);
                let angle = b.flex[w.axis].to_radians();
                let knob = center.map(|p| p + Vec2::new(-angle.sin(), -angle.cos()) * RING);
                // The bright ring handle is drawn on top of bones and must
                // stay draggable when a neighbouring joint lies under it.
                if let Some(i) = w.hover.filter(|_| knob.is_none_or(|p| p.distance(cursor) > 9.)) {
                    w.select(i);
                    return;
                }
                let Some(center) = center else {
                    return;
                };
                if (center.distance(cursor) - RING).abs() > 13. {
                    return;
                }
                Kind::Bend { bone: b.name.clone(), center, angle: (cursor - center).to_angle(), initial: b.flex }
            }
            Mode::Bones => {
                if w.gesture == Gesture::Reparent {
                    if let Some(i) = w.hover {
                        action(Action::Select(i), state, history, bp, &mut driver.clone());
                    }
                    return;
                }
                if let Some(i) = w.hover {
                    w.select(i);
                }
                let b = &rig.bones[w.selected];
                let p = Vec3::from_array(b.position);
                if matches!(w.gesture, Gesture::Branch | Gesture::Grow) {
                    let Some(anchor) = frame.pixel(frame.pivots[w.selected]) else { return };
                    start = anchor;
                    let Some((dx, dy)) = frame.drag(src, p, anchor) else { return };
                    Kind::Branch { parent: b.name.clone(), p, dx, dy, end: p, grow: w.gesture == Gesture::Grow }
                } else {
                    if w.hover.is_none() {
                        return;
                    }
                    let Some((dx, dy)) = frame.drag(src, p, start) else { return };
                    Kind::Shift { bone: b.name.clone(), p, dx, dy }
                }
            }
            Mode::Clips | Mode::Reduce => return,
            Mode::Mesh | Mode::Weights | Mode::Finish => {
                let Some((vertex, face)) = w.vertex.zip(w.face) else {
                    return;
                };
                w.last = Some(vertex);
                w.last_face = Some(face);
                if w.mode == Mode::Finish {
                    if w.scope == Scope::Shell && (w.flood || w.shell.is_none()) {
                        w.shell = Some(vertex);
                    }
                    if w.flood && w.scope != Scope::Brush {
                        stroke(t, history, bp, vertex, true);
                        return;
                    }
                }
                if matches!(w.mode, Mode::Weights | Mode::Finish) || w.gesture == Gesture::Smooth {
                    let initial = bp.blueprint.clone();
                    let moved = stroke(t, history, bp, vertex, true);
                    t.rig.drag = Some(Drag { initial, start, moved, kind: Kind::Brush { last: vertex } });
                    return;
                }
                let p = Vec3::from_array(src.vertices[vertex]);
                let edit = match w.gesture {
                    Gesture::Split => Some(Change::Split { face }),
                    Gesture::Extrude => Some(Change::Extrude { face, distance: w.extrusion }),
                    Gesture::Place(shape) => Some(Change::Shape {
                        shape,
                        bone: rig.bones[w.selected].name.clone(),
                        center: p.to_array(),
                        size: w.size,
                        scale: w.stretch,
                        rotation: w.rotation,
                    }),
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
    let Some(mut drag) = w.drag.take() else {
        return;
    };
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
                edit = Some(Change::Flex { bone: bone.clone(), degrees });
            }
            Kind::Brush { last } => {
                if let Some(v) = w.vertex.filter(|&v| v != *last) {
                    *last = v;
                    w.last = Some(v);
                    drag.moved |= stroke(t, history, bp, v, !drag.moved);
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
                drag.moved = true;
                bp.blueprint = next;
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
    if w.mode != Mode::Pose || !lines.is_finite() {
        return false;
    }
    let Some(i) = w.hover else {
        return false;
    };
    let Some(b) = bp.blueprint.design.rig.as_ref().and_then(|r| r.bones.get(i)) else {
        return false;
    };
    let axis = w.axis;
    let first = w
        .wheel
        .is_none_or(|(last, k, time)| last != i || axis != k || when.saturating_sub(time) > Duration::from_millis(350));
    w.select(i);
    w.wheel = Some((i, axis, when));
    let change = Change::Flex {
        bone: b.name.clone(),
        degrees: {
            let mut angles = b.flex;
            angles[axis] = (angles[axis] + lines * 5.).clamp(-180., 180.);
            angles
        },
    };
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
    let Some(frame) = Frame::new(cam, view, bp, driver) else {
        return;
    };
    let Some(rig) = &bp.design.rig else {
        return;
    };
    if matches!(w.mode, Mode::Clips | Mode::Reduce) || w.prompt.is_some() || w.selected >= rig.bones.len() {
        return;
    }
    let amber = Color::srgb(1., 0.68, 0.20);
    let mint = Color::srgb(0.33, 0.97, 0.85);
    let ink = Color::srgb(0.12, 0.075, 0.10);
    let at = |p| gizmo::plane(cam, view, p);
    let marker = |g: &mut Gizmos<game::Guides>, p: Vec2, r: f32, c: Color| {
        if let Some((a, b)) = at(p).zip(at(p + Vec2::X)) {
            let size = a.distance(b);
            let iso = Isometry3d::new(a, view.rotation());
            g.circle(iso, (r + 2.) * size, ink);
            g.circle(iso, (r + 1.) * size, ink);
            for j in 0..(r / 1.6).ceil() as usize {
                g.circle(iso, (r - j as f32 * 1.6) * size, c);
            }
        }
    };
    let pos = |i: usize| frame.pixel(frame.pivots[i]);
    if matches!(w.mode, Mode::Bones | Mode::Pose) {
        for (i, bone) in rig.bones.iter().enumerate().skip(1) {
            let Some(parent) = bone.parent else {
                continue;
            };
            if !w.shown(rig, i) || !w.shown(rig, parent as usize) {
                continue;
            }
            if w.mode == Mode::Pose && i != w.selected && parent as usize != w.selected && w.hover != Some(i) {
                continue;
            }
            let Some((a, b)) = pos(parent as usize).zip(pos(i)) else {
                continue;
            };
            let col = if i == w.selected {
                amber
            } else if parent as usize == w.selected {
                mint
            } else {
                Color::srgba(0.96, 0.86, 0.67, 0.66)
            };
            let width = (a.distance(b) * 0.12).min(5.5);
            let side = (b - a).normalize_or_zero().perp() * width;
            let mid = a.lerp(b, 0.24);
            g.linestrip([a, mid + side, b, mid - side, a].into_iter().filter_map(at), col);
        }
        if let Some(Drag { kind: Kind::Branch { p, end, .. }, .. }) = &w.drag {
            if let Some(src) = &bp.design.source {
                let fitted = |v: Vec3| frame.pixel(Vec3::from_array(src.fitted_position(v.to_array(), &frame.nodes)));
                if let Some((a, b)) = fitted(*p).zip(fitted(*end)) {
                    g.linestrip([a, b].into_iter().filter_map(at), mint);
                    marker(g, b, 7., mint);
                }
            }
        }
        for i in 0..rig.bones.len() {
            if i == w.selected || !w.shown(rig, i) {
                continue;
            }
            if let Some(p) = pos(i) {
                let hover = w.hover == Some(i);
                marker(g, p, if hover { 7. } else { 4. }, if hover { Color::WHITE } else { mint });
            }
        }
    }
    if let Some(p) = pos(w.selected)
        .filter(|_| w.mode == Mode::Weights || (matches!(w.mode, Mode::Bones | Mode::Pose) && w.shown(rig, w.selected)))
    {
        marker(g, p, 7.5, amber);
        if w.mode == Mode::Pose {
            let axis = [Color::srgb(1., 0.40, 0.33), mint, Color::srgb(0.38, 0.72, 1.)][w.axis];
            let angle = rig.bones[w.selected].flex[w.axis].to_radians();
            let on = |a: f32, r: f32| p + Vec2::new(-a.sin(), -a.cos()) * r;
            let full = std::f32::consts::TAU;
            for (r, c) in [(RING - 1.5, ink), (RING + 1.5, ink), (RING, axis)] {
                g.linestrip((0..=80).filter_map(|i| at(on(full * i as f32 / 80., r))), c);
            }
            for i in 0..24 {
                let a = full * i as f32 / 24.;
                let extent = if i % 6 == 0 { 12. } else { 5. };
                g.linestrip([RING + 3., RING + extent].into_iter().filter_map(|r| at(on(a, r))), axis);
            }
            g.linestrip((0..=48).filter_map(|i| at(on(angle * i as f32 / 48., RING - 4.))), Color::WHITE);
            marker(g, on(angle, RING), 6.5, Color::WHITE);
        }
    }
    if matches!(w.mode, Mode::Weights | Mode::Mesh | Mode::Finish) {
        if let Some((geo, vertex)) = w.geometry.as_ref().zip(w.vertex) {
            let Some(&v) = geo.points.get(vertex) else {
                return;
            };
            let Some(p) = frame.pixel(v) else {
                return;
            };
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
                    _ => w.brush(),
                };
                let right = frame.visual.rotation.inverse() * *view.right();
                if let Some(edge) = frame.pixel(v + right * radius) {
                    let r = p.distance(edge);
                    if r > 4. {
                        g.linestrip(
                            (0..=60)
                                .filter_map(|i| at(p + Vec2::from_angle(i as f32 * std::f32::consts::TAU / 60.) * r)),
                            mint,
                        );
                    }
                }
                marker(g, p, 4., Color::WHITE);
            }
        }
    }
}
