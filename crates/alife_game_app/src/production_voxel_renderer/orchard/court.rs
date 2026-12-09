//! Grounded ceramic court, using the existing Hand's real pointer for fit only.
use super::*;
use alife_world::orchard::{OrchardCourt, OrchardCourtFoot, ORCHARD_COURT_REVIEW};

#[derive(bevy::ecs::system::SystemParam)]
pub(in crate::production_voxel_renderer) struct PreviewInput<'w, 's> {
    hand: Option<Res<'w, god_hand::HandInteraction>>,
    selection: Option<Res<'w, Fvr03ProductionVoxelSelectionResource>>,
    menu: Option<Res<'w, menu::MenuState>>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    mouse: Option<Res<'w, ButtonInput<MouseButton>>>,
    keyboard: Option<Res<'w, ButtonInput<KeyCode>>>,
}

/// A renderer receipt only: no draft record, selection write, or use result.
pub(super) struct Ghost {
    court: OrchardCourt,
    table_pose: Transform,
}

impl PreviewInput<'_, '_> {
    pub(super) fn ghost(
        &self,
        world: &alife_world::HeadlessWorld,
        dock: Option<Res<care_dock::State>>,
        surface: &creature_grounding::RenderedTerrainSurface,
        settled: Option<OrchardCourt>,
    ) -> Option<Ghost> {
        if !ORCHARD_COURT_REVIEW
            || !menu::world_input_allowed(self.menu.as_ref().map(Res::clone))
            || !care_dock::world_input_allowed(dock.as_ref().map(Res::clone))
            || !super::ordinary_hand(dock)
            || self.keyboard.as_ref()?.just_pressed(KeyCode::Escape)
        {
            return None;
        }
        let w = self.windows.single().ok()?;
        if !w.focused || !w.cursor_position().is_some_and(|p| p.is_finite()) {
            return None;
        }
        let hand = self.hand.as_ref()?;
        let selection = self.selection.as_ref()?;
        let ray = hand.ground.filter(|p| p.is_finite())?;
        let hovered = selection.hovered?;
        let held = match world.player_held_object() {
            Some(id)
                if hand.held == Some(id) && self.mouse.as_ref()?.pressed(MouseButton::Left) =>
            {
                Some(id)
            }
            Some(_) => return None, // Restored or foreign World hold has no local pointer witness.
            None if hand.held.is_none() => None,
            None => return None,
        };
        let id = held.or_else(|| {
            selection
                .selected
                .filter(|s| s.kind == StableVoxelRefKind::Resource)?
                .stable_id
        })?;
        let tile = VoxelTileCoord::new(ray.x.floor() as i32, ray.z.floor() as i32);
        if !(super::soil_tile(Some(hovered)) == Some(tile)
            || (held == Some(id)
                && hovered.kind == StableVoxelRefKind::Resource
                && hovered.stable_id == Some(id)))
        {
            // Never preview through a different first body in the existing picker.
            return None;
        }
        let (at, court) = world.orchard_court_preview(id, Vec3f::new(ray.x, ray.y, ray.z))?;
        if settled.is_some_and(|existing| existing.bed == court.bed && existing.axis == court.axis)
        {
            // Standing inside the existing place does not stack a second translucent aisle.
            return None;
        }
        let object = world.entity(id)?;
        let [x, y, z] = object.grounded_physical.shape;
        let body_size = Vec3::new(x, y, z) * 0.3 + Vec3::splat(0.1);
        let center = live_food_projection::grounded_object_origin(at, true, surface)
            + Vec3::Y * live_food_projection::keepsake_lift(object);
        Some(Ghost {
            court,
            table_pose: Transform::from_translation(center).with_scale(body_size),
        })
    }
}

#[derive(Component)]
pub(in crate::production_voxel_renderer) struct Rim(usize);

pub(in crate::production_voxel_renderer) type Rims<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static Rim, &'static mut Transform),
    (
        Without<super::plants::Plant>,
        Without<super::wick_pot::WickPiece>,
    ),
>;

struct Pieces {
    ceramic: Handle<Mesh>,
    chime: Handle<Mesh>,
    clay: Handle<StandardMaterial>,
    ghost: Handle<StandardMaterial>,
}

#[derive(Default)]
pub(in crate::production_voxel_renderer) struct Art(Option<Pieces>);

/// Ground the signed ceramic's actual bottom on the existing surveyed normal.
fn rim_pose(contact: OrchardCourtFoot, axis: [i32; 2]) -> Transform {
    let [gx, gz] = contact.rise;
    let up = Vec3::new(-gx, 1.0, -gz).normalize();
    let full = Vec3::new(contact.ground.x, contact.ground.y, contact.ground.z)
        + up * (0.0454 * 1.08 + 0.008);
    let turn = (axis[0] as f32).atan2(axis[1] as f32);
    Transform::from_translation(full)
        .with_rotation(Quat::from_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(turn))
        .with_scale(Vec3::new(0.49, 1.08, 0.74))
}

pub(super) fn sync(
    court: Option<OrchardCourt>,
    preview: Option<Ghost>,
    server: Option<&AssetServer>,
    materials: Option<&mut Assets<StandardMaterial>>,
    state: &mut Art,
    commands: &mut Commands,
    found: &mut Rims<'_, '_>,
) {
    if court.is_none() && preview.is_none() {
        for (entity, ..) in found.iter() {
            commands.entity(entity).despawn();
        }
        return;
    }
    let (Some(server), Some(materials)) = (server, materials) else {
        return;
    };
    let form = state.0.get_or_insert_with(|| {
        let source = |path| {
            server.load(
                bevy::gltf::GltfAssetLabel::Primitive {
                    mesh: 0,
                    primitive: 0,
                }
                .from_asset(path),
            )
        };
        Pieces {
            ceramic: source("landscape/island-v2/sanctuary/mossy_boulder_a.glb"),
            chime: source("landscape/island-v2/props/toy_drum.glb"),
            clay: materials.add(StandardMaterial {
                base_color: Color::srgb(0.76, 0.64, 0.51),
                perceptual_roughness: 0.78,
                ..default()
            }),
            ghost: materials.add(StandardMaterial {
                base_color: Color::srgba(0.92, 0.85, 0.71, 0.48),
                perceptual_roughness: 0.78,
                alpha_mode: AlphaMode::Blend,
                ..default()
            }),
        }
    });
    let mut wanted = [None; 9];
    if let Some(c) = court {
        for (i, f) in c.rims.into_iter().enumerate() {
            wanted[i] = Some(rim_pose(f, c.axis));
        }
    }
    if let Some(g) = preview {
        for (i, f) in g.court.rims.into_iter().enumerate() {
            wanted[i + 4] = Some(rim_pose(f, g.court.axis));
        }
        wanted[8] = Some(g.table_pose);
    }
    for (entity, rim, mut transform) in found.iter_mut() {
        if let Some(pose) = wanted.get_mut(rim.0).and_then(Option::take) {
            transform.set_if_neq(pose);
        } else {
            commands.entity(entity).despawn();
        }
    }
    for (i, pose) in wanted.into_iter().enumerate() {
        let Some(pose) = pose else {
            continue;
        };
        let preview_part = i >= 4;
        let mesh = if i == 8 { &form.chime } else { &form.ceramic };
        let skin = if preview_part {
            &form.ghost
        } else {
            &form.clay
        };
        let mut body = commands.spawn((
            Rim(i),
            Mesh3d(mesh.clone()),
            MeshMaterial3d(skin.clone()),
            pose,
            Fvr04ProductionRuntimeSceneRoot,
            bevy::picking::Pickable::IGNORE,
        ));
        if preview_part {
            body.insert(bevy::light::NotShadowCaster);
        }
    }
}
