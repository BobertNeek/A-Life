//! Brush strokes are saved in creature space. Compute a stroke once for
//! undo and interpolate samples when the cursor crosses several brush radii.
use super::*;
use bevy::mesh::VertexAttributeValues;

fn sample(mesh: &Mesh, point: Vec3) -> Option<[u8; 3]> {
    let VertexAttributeValues::Float32x3(positions) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)? else { return None };
    let VertexAttributeValues::Float32x4(colors) = mesh.attribute(Mesh::ATTRIBUTE_COLOR)? else { return None };
    let (i, _) = positions.iter().enumerate().min_by(|(_, a), (_, b)| {
        Vec3::from_array(**a).distance_squared(point).total_cmp(&Vec3::from_array(**b).distance_squared(point))
    })?;
    let [r, g, b, _] = *colors.get(i)?;
    let c = Srgba::from(LinearRgba::rgb(r, g, b));
    Some([c.red, c.green, c.blue].map(|x| (x * 255.).round() as u8))
}

#[derive(Default)]
pub(super) struct BrushGesture {
    active: bool,
    started: bool,
    first: usize,
    elapsed: f32,
    target: Option<(u32, bool)>,
    scale: f32,
}

impl BrushGesture {
    // Capture the initial press. A palette drag must never become a brush stroke.
    fn update(&mut self, pressed: bool, just_pressed: bool, canvas: bool) {
        if !pressed || just_pressed {
            self.active = just_pressed && pressed && canvas;
            self.started = false;
            self.elapsed = 0.;
        }
    }
}

fn stroke(
    gesture: &mut BrushGesture,
    state: &mut StudioState,
    history: &mut StudioHistory,
    bp: &mut CreatureBlueprintComponent,
    position: Vec3,
    angle: f32,
) {
    let t = &mut state.tools;
    let Some(kind) = t.brush else { return };
    let id = t.kit.layer;
    if bp.blueprint.design.style.hidden[id] {
        t.notice = Some("Show the selected layer before painting".into());
        return;
    }
    let kind = match kind {
        BrushKind::Airbrush(_) => BrushKind::Airbrush(t.kit.hardness),
        BrushKind::Material(m, _) => BrushKind::Material(m, t.kit.hardness),
        BrushKind::Erase(_) => BrushKind::Erase(t.kit.hardness),
        other => other,
    };
    let spray = matches!(kind, BrushKind::Airbrush(_)) && !t.kit.gradient;
    if t.kit.opacity == 0 || (spray && t.kit.flow == 0) {
        return;
    }
    let prev = t.last_stamp.unwrap_or(position);
    let distance = prev.distance(position);
    let radius = (t.radius / if gesture.target.is_some() { gesture.scale.max(0.01) } else { 1. }).clamp(0.001, 4.);
    let stride = radius * 0.22;
    if t.last_stamp.is_some() && distance < stride && !(spray && gesture.elapsed >= 0.065) {
        return;
    }
    if bp.blueprint.design.stamp_count() >= ferracotta_core::MAX_STAMPS {
        t.notice = Some("Brush history full • Undo or clear strokes to continue".into());
        return;
    }
    if !gesture.started {
        history.push(bp.blueprint.clone());
        gesture.started = true;
        gesture.first = bp.blueprint.design.layer(id).len();
    }
    gesture.elapsed = 0.;
    let strength = t.kit.opacity as f32 * 0.01 * if spray { t.kit.flow as f32 * 0.01 } else { 1. };
    let count = ((distance / stride).ceil() as usize).clamp(1, 24);
    for step in 1..=count {
        if bp.blueprint.design.stamp_count() >= ferracotta_core::MAX_STAMPS {
            t.notice = Some("Brush history full • Undo or clear strokes to continue".into());
            break;
        }
        bp.blueprint.design.layer_mut(id).push(ferracotta_core::Stamp {
            target: gesture.target,
            center: prev.lerp(position, step as f32 / count as f32).to_array(),
            angle,
            kind,
            radius,
            rgb: t.paint,
            strength,
            bilateral: t.brush_pair,
        });
    }
    // Recompute only this stroke so the two endpoint colors span the full drag.
    if t.kit.gradient && matches!(kind, BrushKind::Airbrush(_)) {
        let layer = bp.blueprint.design.layer_mut(id);
        let start = gesture.first.min(layer.len());
        let stamps = &mut layer[start..];
        let end = stamps.len().saturating_sub(1).max(1) as f32;
        for (i, s) in stamps.iter_mut().enumerate() {
            s.rgb = std::array::from_fn(|k| {
                math::lerp(t.paint[k] as f32, t.kit.end[k] as f32, i as f32 / end).round() as u8
            });
        }
    }
    t.last_stamp = Some(position);
    bp.mark_dirty();
}

pub(super) fn paint(
    SculptPicking { mut mesh_cast, parts, bodies, subject, .. }: SculptPicking,
    ViewportControls { mut state, mut history, mouse_buttons, windows, keys }: ViewportControls,
    camera: Query<(&Camera, &GlobalTransform), With<StudioCamera>>,
    surfaces: Query<(&GlobalTransform, &Mesh3d)>,
    mut actor: Query<&mut CreatureBlueprintComponent, With<StudioCreatureRoot>>,
    mut gizmos: Gizmos<game::Guides>,
    (mut gesture, time): (Local<BrushGesture>, Option<Res<Time>>),
) {
    let canvas = state.active_tab == StudioTab::Paint
        && !state.tools.over_ui
        && !state.tools.hidden
        && !state.tools.gallery
        && !state.tools.quick_help
        && !state.tools.confirm_autogen
        && state.tools.import.is_none();
    if state.tools.dropper && (mouse_buttons.just_pressed(MouseButton::Right) || keys.just_pressed(KeyCode::Escape)) {
        state.tools.dropper = false;
    }
    let brush = canvas && state.tools.brush.is_some() && !state.tools.part_paint && !state.tools.dropper;
    let left = state.left(&mouse_buttons);
    gesture.update(left.held || left.released, left.press, brush);
    // Two clicks can arrive without an idle frame. Never join a new
    // stroke to the end of the previous one or swallow a repeated dab.
    if left.press || !gesture.active || !brush {
        state.tools.last_stamp = None;
    }
    if !canvas {
        return;
    }
    let (Ok(window), Ok((camera, view)), Ok(mut bp)) = (windows.single(), camera.single(), actor.single_mut()) else {
        return;
    };
    let Some(cursor) = state.cursor(window) else { return };
    let Ok(ray) = camera.viewport_to_world(view, cursor) else { return };
    let filter = |e| subject.contains(e) && (parts.contains(e) || bodies.contains(e));
    let settings = MeshRayCastSettings::default().with_filter(&filter);
    let Some((entity, hit)) = mesh_cast.cast_ray(ray, &settings).first().map(|(e, h)| (*e, h.clone())) else {
        state.tools.last_stamp = None;
        return;
    };
    let Ok((tf, mesh)) = surfaces.get(entity) else { return };
    let local = tf.affine().inverse().transform_point3(hit.point);
    if state.tools.dropper {
        if left.press {
            if let Some(rgb) = mesh_cast.meshes.get(&mesh.0).and_then(|m| sample(m, local)) {
                paint_color(&mut state, &mut bp, &mut history, rgb, true);
                if paint_target(&state, &bp.blueprint).is_some() {
                    state.tools.notice = Some(format!("Picked #{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2]));
                }
            } else {
                state.tools.notice = Some("No vertex color here • Pick another spot".into());
            }
        }
        return;
    }
    if state.tools.part_paint {
        if left.press {
            state.selected_attachment = parts.get(entity).ok().map(|a| a.attachment_id);
            state.selected_mirrored = parts.get(entity).is_ok_and(|p| p.mirrored);
        }
        return;
    }
    let Some(brush) = state.tools.brush else { return };
    let target = parts.get(entity).ok().and_then(|part| {
        bp.blueprint
            .attachments
            .iter()
            .find(|a| {
                a.id == part.attachment_id && a.design.source.is_some() && bp.blueprint.design.region(a).is_none()
            })
            .map(|a| (a.id, part.mirrored))
    });
    if gesture.target != target {
        gesture.target = target;
        state.tools.last_stamp = None;
    }
    gesture.scale = tf.scale().abs().element_sum() / 3.;
    if !bodies.contains(entity) && target.is_none() {
        state.tools.last_stamp = None;
        if left.press {
            state.tools.notice = Some("Use Part Finish for this part".into());
        }
        return;
    }
    let n = hit.normal.normalize_or(Vec3::Y);
    let color = if matches!(brush, BrushKind::Color | BrushKind::Airbrush(_)) {
        let [r, g, b] = state.tools.paint;
        Color::srgb_u8(r, g, b)
    } else {
        Color::srgb_u8(85, 245, 222)
    };
    let center = hit.point + n * 0.024;
    gizmos.circle(Isometry3d::new(center, Quat::from_rotation_arc(Vec3::Z, n)), state.tools.radius, color);
    if gesture.active {
        gesture.elapsed += time.as_ref().map_or(0., |t| t.delta_secs());
        let normal = tf.rotation().inverse() * n;
        let movement = local - state.tools.last_stamp.unwrap_or(local);
        let base = Vec3::new(local.x.signum() * 0.12, -0.86, 0.52);
        let tang = base.reject_from_normalized(normal).normalize_or(normal.any_orthonormal_vector());
        let angle = movement.dot(normal.cross(tang)).atan2(movement.dot(tang));
        stroke(&mut gesture, &mut state, &mut history, &mut bp, local, angle);
    }
}

#[test]
fn a_whole_stroke_uses_one_undo_and_mirrors_only_when_requested() {
    let mut app = crate::editor::tests::test_app();
    app.add_plugins(FerracottaEditorPlugin::default());
    let mut state = app.world_mut().resource_mut::<StudioState>();
    let mut history = StudioHistory::default();
    let mut bp = CreatureBlueprintComponent::new(CreatureBlueprint::preset_biped());
    state.tools.brush = Some(BrushKind::Wet);
    let mut gesture = BrushGesture::default();
    gesture.update(true, true, false);
    gesture.update(true, false, true);
    assert!(!gesture.active, "pressing the toolbar and moving onto the creature must not paint");
    gesture.update(false, false, true);
    gesture.update(true, true, true);
    assert!(gesture.active);
    for i in 0..8 {
        if i == 4 {
            // Briefly losing the mesh must break the line without splitting history.
            state.tools.last_stamp = None;
        }
        stroke(&mut gesture, &mut state, &mut history, &mut bp, Vec3::new(0.1, 0.4 + i as f32 * 0.021, 0.), 0.);
    }
    assert!(bp.blueprint.design.stamp_count() >= 8);
    let mut mesh = ferracotta_core::BakedMesh::empty();
    mesh.positions = vec![[0.1, 0.4, 0.], [-0.1, 0.4, 0.], [0.3, 0.4, 0.]];
    mesh.colors = vec![[1.; 4]; 3];
    let masks = bp.blueprint.design.apply_paint(&mut mesh);
    assert!(masks[0].wetness > 0.9 && masks[1].wetness > 0.9 && masks[2].wetness == 0.);
    assert_eq!(history.undo_stack.len(), 1);
    assert!(history.undo(bp.blueprint).unwrap().design.paint.is_empty());
}

#[test]
fn paint_and_sample_the_subject_mesh_through_the_viewport() {
    use super::tests::{pointer, pointer_fixture};
    use bevy::{
        camera::visibility::{SetViewVisibility, ViewVisibility},
        mesh::skinning::SkinnedMeshInverseBindposes,
    };
    let (mut app, win, actor, _) = pointer_fixture();
    app.add_plugins(TransformPlugin)
        .init_asset::<SkinnedMeshInverseBindposes>()
        .init_asset::<StandardMaterial>()
        .init_asset::<Image>()
        .init_resource::<Time>();
    let w = app.world_mut();
    w.resource_mut::<StudioState>().active_tab = StudioTab::Paint;
    w.run_schedule(PreStartup);
    w.run_schedule(PostUpdate);
    let body = w.get::<crate::CreatureVisualRig>(actor).unwrap().body_entity;
    // Simulate only the visibility pass. Rays hit the real Studio body.
    w.get_mut::<ViewVisibility>(body).unwrap().set_visible();
    let input = w.register_system(paint);
    let click = |w: &mut World, pos| {
        for down in [true, false] {
            pointer(w, win, pos, down);
            w.run_system(input).unwrap();
        }
    };
    let center = Vec2::new(640., 380.);
    for (i, kind) in
        [BrushKind::Color, BrushKind::Wet, BrushKind::Dry, BrushKind::Trim, BrushKind::Grow, BrushKind::Comb]
            .into_iter()
            .enumerate()
    {
        w.resource_mut::<StudioState>().tools.brush = Some(kind);
        // Start some strokes on the prior spot, others a few pixels away.
        // Each is a single dab, even if there is no intervening hover.
        click(w, center + Vec2::X * (i / 2) as f32 * 12.);
        let strokes = &w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.design.paint;
        assert_eq!(strokes.len(), i + 1, "{kind:?}");
        assert_eq!(strokes[i].kind, kind);
        assert_eq!(w.resource::<StudioHistory>().undo_stack.len(), i + 1);
    }
    let original = w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.clone();
    let mut s = w.resource_mut::<StudioState>();
    s.tools.dropper = true;
    s.tools.paint = [0, 255, 0];
    click(w, center);
    let s = w.resource::<StudioState>();
    assert!(!s.tools.dropper);
    assert_ne!(s.tools.paint, [0, 255, 0]);
    assert_eq!(s.tools.brush, Some(BrushKind::Color));
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, original);
    click(w, Vec2::splat(20.));
    assert_eq!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint, original);
}

#[test]
fn clicking_non_body_part_with_brush_emits_notice_without_painting() {
    use crate::editor::tests::{pointer, pointer_fixture};
    use bevy::{
        camera::visibility::{SetViewVisibility, ViewVisibility},
        mesh::skinning::SkinnedMeshInverseBindposes,
    };
    let (mut app, win, actor, _) = pointer_fixture();
    app.add_plugins(TransformPlugin)
        .init_asset::<SkinnedMeshInverseBindposes>()
        .init_asset::<StandardMaterial>()
        .init_asset::<Image>()
        .init_resource::<Time>();
    let w = app.world_mut();
    w.resource_mut::<StudioState>().active_tab = StudioTab::Paint;
    w.resource_mut::<StudioState>().tools.brush = Some(BrushKind::Color);
    w.run_schedule(PreStartup);
    w.run_schedule(PostUpdate);
    let body = w.get::<crate::CreatureVisualRig>(actor).unwrap().body_entity;
    // Mark attached part meshes visible while leaving the torso hidden so rays hit a non-body part.
    let part_entities: Vec<Entity> = w.query_filtered::<Entity, With<Mesh3d>>().iter(w).collect();
    for e in part_entities {
        if e != body {
            if let Some(mut v) = w.get_mut::<ViewVisibility>(e) {
                v.set_visible();
            }
        }
    }
    let input = w.register_system(paint);
    let mut hit_notice = false;
    'scan: for y in (180..580).step_by(24) {
        for x in (440..840).step_by(24) {
            pointer(w, win, Vec2::new(x as f32, y as f32), true);
            w.run_system(input).unwrap();
            pointer(w, win, Vec2::new(x as f32, y as f32), false);
            w.run_system(input).unwrap();
            if w.resource::<StudioState>().tools.notice.as_deref() == Some("Use Part Finish for this part") {
                hit_notice = true;
                break 'scan;
            }
        }
    }
    assert!(hit_notice, "clicking an attached part with a brush should emit the Part Finish notice");
    assert!(w.get::<CreatureBlueprintComponent>(actor).unwrap().blueprint.design.paint.is_empty());
    assert!(w.resource::<StudioHistory>().undo_stack.is_empty());
}

#[test]
fn gradient_and_material_paint_survive_cards_and_undo() {
    let mut state = StudioState::initial(PathBuf::new());
    state.tools.kit.layer = 2;
    state.tools.kit.gradient = true;
    state.tools.brush = Some(BrushKind::Airbrush(20));
    state.tools.paint = [245, 15, 20];
    state.tools.kit.end = [15, 80, 255];
    let mut history = StudioHistory::default();
    let mut bp = CreatureBlueprintComponent::new(CreatureBlueprint::default());
    let original = bp.blueprint.clone();
    let mut gesture = BrushGesture::default();
    stroke(&mut gesture, &mut state, &mut history, &mut bp, Vec3::ZERO, 0.);
    stroke(&mut gesture, &mut state, &mut history, &mut bp, Vec3::Y * 0.25, 0.);
    let marks = bp.blueprint.design.layer(2);
    assert_eq!(marks.first().unwrap().rgb, state.tools.paint);
    assert_eq!(marks.last().unwrap().rgb, state.tools.kit.end);
    assert!(marks.len() > 4);
    assert_eq!(history.undo_stack.len(), 1);
    state.tools.kit.gradient = false;
    state.tools.brush = Some(BrushKind::Material(SurfaceTexture::Metal, 50));
    state.tools.last_stamp = None;
    stroke(&mut BrushGesture::default(), &mut state, &mut history, &mut bp, Vec3::Y * 0.6, 0.);
    let card = encode_card(&bp.blueprint).unwrap();
    assert_eq!(decode_card(&card).unwrap(), bp.blueprint);
    let first = history.undo(bp.blueprint).unwrap();
    assert_eq!(history.undo(first).unwrap(), original);
}
