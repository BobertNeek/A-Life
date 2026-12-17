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
}

impl BrushGesture {
    // Capture the initial press. A palette drag must never become a brush stroke.
    fn update(&mut self, pressed: bool, just_pressed: bool, canvas: bool) {
        if !pressed || just_pressed {
            self.active = just_pressed && pressed && canvas;
            self.started = false;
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
    let prev = t.last_stamp.unwrap_or(position);
    let distance = prev.distance(position);
    let stride = t.radius * 0.22;
    if t.last_stamp.is_some() && distance < stride {
        return;
    }
    if bp.blueprint.design.paint.len() >= ferracotta_core::MAX_STAMPS {
        t.notice = Some("Brush history full • Undo or clear strokes to continue".into());
        return;
    }
    if !gesture.started {
        history.push(bp.blueprint.clone());
        gesture.started = true;
    }
    let count = ((distance / stride).ceil() as usize).clamp(1, 24);
    for step in 1..=count {
        if bp.blueprint.design.paint.len() >= ferracotta_core::MAX_STAMPS {
            t.notice = Some("Brush history full • Undo or clear strokes to continue".into());
            break;
        }
        bp.blueprint.design.paint.push(ferracotta_core::Stamp {
            center: prev.lerp(position, step as f32 / count as f32).to_array(),
            angle,
            kind,
            radius: t.radius,
            rgb: t.paint,
            strength: 0.94,
            bilateral: t.brush_pair,
        });
    }
    t.last_stamp = Some(position);
    bp.mark_dirty();
}

pub(super) fn paint(
    SculptPicking { mut mesh_cast, parts, bodies }: SculptPicking,
    ViewportControls { mut state, mut history, mouse_buttons, windows, .. }: ViewportControls,
    camera: Query<(&Camera, &GlobalTransform), With<StudioCamera>>,
    surfaces: Query<(&GlobalTransform, &Mesh3d)>,
    mut actor: Query<&mut CreatureBlueprintComponent, With<StudioCreatureRoot>>,
    mut gizmos: Gizmos,
    mut gesture: Local<BrushGesture>,
) {
    let canvas = state.active_tab == StudioTab::Paint
        && !state.tools.over_ui
        && !state.tools.hidden
        && !state.tools.gallery
        && state.tools.import.is_none();
    let brush = canvas && state.tools.brush.is_some() && !state.tools.part_paint && !state.tools.dropper;
    gesture.update(mouse_buttons.pressed(MouseButton::Left), mouse_buttons.just_pressed(MouseButton::Left), brush);
    if !gesture.active || !brush {
        state.tools.last_stamp = None;
    }
    if !canvas {
        return;
    }
    let (Ok(window), Ok((camera, view)), Ok(mut bp)) = (windows.single(), camera.single(), actor.single_mut()) else {
        return;
    };
    let Some(cursor) = window.cursor_position() else { return };
    let Ok(ray) = camera.viewport_to_world(view, cursor) else { return };
    let filter = |e| parts.contains(e) || bodies.contains(e);
    let settings = MeshRayCastSettings::default().with_filter(&filter);
    let Some((entity, hit)) = mesh_cast.cast_ray(ray, &settings).first().map(|(e, h)| (*e, h.clone())) else {
        state.tools.last_stamp = None;
        return;
    };
    let Ok((tf, mesh)) = surfaces.get(entity) else { return };
    let local = tf.affine().inverse().transform_point3(hit.point);
    if state.tools.dropper {
        if mouse_buttons.just_pressed(MouseButton::Left) {
            if let Some(rgb) = mesh_cast.meshes.get(&mesh.0).and_then(|m| sample(m, local)) {
                state.tools.paint = rgb;
                state.tools.dropper = false;
                state.tools.notice = Some(format!("Picked #{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2]));
            }
        }
        return;
    }
    if state.tools.part_paint {
        if mouse_buttons.just_pressed(MouseButton::Left) {
            state.selected_attachment = parts.get(entity).ok().map(|a| a.attachment_id);
            state.selected_mirrored = parts.get(entity).is_ok_and(|p| p.mirrored);
        }
        return;
    }
    let Some(brush) = state.tools.brush else { return };
    if !bodies.contains(entity) {
        state.tools.last_stamp = None;
        return;
    }
    let n = hit.normal.normalize_or(Vec3::Y);
    let color = if brush == BrushKind::Color {
        let [r, g, b] = state.tools.paint;
        Color::srgb_u8(r, g, b)
    } else {
        Color::srgb_u8(85, 245, 222)
    };
    let center = hit.point + n * 0.024;
    gizmos.circle(Isometry3d::new(center, Quat::from_rotation_arc(Vec3::Z, n)), state.tools.radius, color);
    if gesture.active {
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
    let mut app = App::new();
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
    assert!(bp.blueprint.design.paint.len() >= 8);
    let mut mesh = ferracotta_core::BakedMesh::empty();
    mesh.positions = vec![[0.1, 0.4, 0.], [-0.1, 0.4, 0.], [0.3, 0.4, 0.]];
    mesh.colors = vec![[1.; 4]; 3];
    let masks = bp.blueprint.design.apply_paint(&mut mesh);
    assert!(masks[0].wetness > 0.9 && masks[1].wetness > 0.9 && masks[2].wetness == 0.);
    assert_eq!(history.undo_stack.len(), 1);
    assert!(history.undo(bp.blueprint).unwrap().design.paint.is_empty());
}
