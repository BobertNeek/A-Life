//! Move the Kiln's camera to the newborn and light just that rig. Neither
//! the island camera nor the simulated creature moves for this close-up.
use super::*;
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct CloseUp {
    subject: Option<(Entity, OrganismId)>,
    loaded_ball: Option<Vec3>,
    wait: f32,
    original_layers: HashMap<Entity, Option<RenderLayers>>,
}

const KILN_VIEW_ASPECT: f32 = 1.5;

struct ShotFrame {
    oven_transform: Transform,
    oven_hidden: bool,
    disk_transform: Transform,
    camera_transform: Transform,
}

fn ease(start: f32, end: f32, t: f32) -> f32 {
    let s = ((t - start) / (end - start)).clamp(0., 1.);
    s * s * (3. - 2. * s)
}

fn compose_shot(loaded: Vec3, t: f32, center: Vec3, half: Vec2, height: f32) -> ShotFrame {
    // Match the apparent ball size and framing at the mouth of the kiln.
    // Slide the full-size arch straight back past the clay ball before
    // lowering and shrinking it, so the brick walls never clip the ball.
    let ball = Vec3::Y * 0.27;
    let start = |p: Vec3| ball + (p - loaded) / 0.70;
    let recede = ease(0., 0.56, t);
    let vanish = ease(0.46, 0.96, t);
    let disk_settle = ease(0., 0.88, t);
    let reveal = ease(0.06, 1.42, t);
    let rise = ease(1.05, 2.52, t);
    let turn = ease(2.95, 5.94, t);
    let fall = (t * 1.54).sin() * 0.012;

    let oven_start = start(Vec3::ZERO);
    let oven_scale = ((1. - vanish) / 0.70).max(0.001);
    let oven_translation =
        Vec3::new(oven_start.x, oven_start.y - 0.68 * vanish, oven_start.z - 1.38 * recede - 0.80 * vanish);
    let oven_transform =
        Transform { translation: oven_translation, scale: Vec3::splat(oven_scale), rotation: Quat::IDENTITY };

    let widest = half.max_element();
    let disk_radius = (widest + 0.34 * height + 0.14).max(0.56);
    let disk_transform = Transform {
        translation: start(-0.039 * Vec3::Y).lerp(Vec3::new(center.x, -0.039, center.z), disk_settle),
        scale: Vec3::splat(1. / 0.70).lerp(Vec3::new(disk_radius / 0.87, 1., disk_radius / 0.87), disk_settle),
        ..default()
    };

    // Frame both the awakening creature and the entire round turntable plinth
    // with margin inside the 3:2 kiln viewport so the disk never hard-crops.
    let yaw = 0.27 + (half.y - half.x).clamp(0., 0.57) + 0.15 * (1. - turn);
    let at = ball.lerp(Vec3::new(center.x, height * 0.45, center.z), rise);
    let direction = Vec3::new(yaw.sin(), 0.21 + fall, yaw.cos()).normalize();
    let dy = direction.y;
    let dh = (1. - dy * dy).max(0.01).sqrt();
    let below = at.y + 0.085;
    let plinth_reach = (below * dh + disk_radius * dy) / 0.35 + disk_radius * dh - below * dy;
    let above = (height * 1.18 - at.y).max(0.28);
    let crown_reach = above * dh / 0.35 - above * dy;
    let side_reach = (disk_radius / (0.36 * KILN_VIEW_ASPECT)).max(widest * 3.0);
    let distance = (height * 1.95).max(plinth_reach).max(crown_reach).max(side_reach) + 0.28 * half.y;
    let reach = distance + 0.10 * (ease(2.61, 3.58, t) - ease(5.30, 6.83, t));
    let eye = start(Vec3::new(0., 1.07, 2.78)).lerp(at + direction * reach, reveal);
    let focus = start(Vec3::Y * 0.615).lerp(at, reveal);
    let camera_transform = Transform::from_translation(eye).looking_at(focus, Vec3::Y);

    ShotFrame { oven_transform, oven_hidden: vanish >= 1., disk_transform, camera_transform }
}

fn watch_wait_limit(world: &World, firing: Firing) -> f32 {
    let awaiting_publication =
        world.get_resource::<LiveBrainPresentationFrameResource>().is_some_and(|frame| match firing {
            Firing::Waiting => true,
            Firing::Watching(id) => !frame.current.organisms().any(|row| row.organism_id == id),
        }) && world
            .get_resource::<ProductionGpuBrainAuthorityResource>()
            .is_none_or(|a| a.telemetry.unavailable_reason.is_none());
    if awaiting_publication {
        30.
    } else {
        3.
    }
}

// A skipped reveal might never acquire a visual rig. Greet the exact newborn
// once its living row has been published, without taking over a newer selection.
pub(super) fn welcome(world: &mut World) {
    let mut kiln = world.resource_mut::<Kiln>();
    if kiln.screen.is_some() {
        return;
    }
    let Some(Arrival { child, body: id, selected }) = kiln.arrival.take() else { return };
    let Some(row) = world
        .get_resource::<LiveBrainPresentationFrameResource>()
        .and_then(|f| f.current.organism(id))
        .filter(|row| status_hud::valid_row(id, child, row))
    else {
        return;
    };
    let p = row.object.position;
    let tile = VoxelTileCoord::new(p.x.floor() as i32, p.z.floor() as i32);
    let Some(mut selection) = world.get_resource_mut::<Fvr03ProductionVoxelSelectionResource>() else { return };
    if selection.selected.is_some() && selection.selected != selected {
        return;
    }
    selection.selected = Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        tile: Some(tile),
        chunk: VoxelChunkCoord::for_tile(16, tile),
    });
    if let Some(mut follow) = world.get_resource_mut::<Fvr04ProductionCreatureFollowResource>() {
        follow.target_stable_id = Some(id);
    }
    if let Some(mut dock) = world.get_resource_mut::<care_dock::State>() {
        dock.welcome_newborn(id, child);
    }
}

impl View {
    pub(super) fn dismiss(self, world: &mut World) {
        for (entity, original) in self.shot.original_layers {
            let Ok(mut e) = world.get_entity_mut(entity) else { continue };
            if let Some(layers) = original {
                e.insert(layers);
            } else {
                e.remove::<RenderLayers>();
            }
        }
        let _ = world.despawn(self.root);
        let _ = world.despawn(self.ui);
    }

    pub(super) fn watch(&mut self, world: &mut World, firing: Firing) -> bool {
        if let (None, Firing::Watching(id)) = (self.shot.subject, firing) {
            self.shot.subject = world
                .query_filtered::<(Entity, &Fvr04ProductionCreatureVisualMarker), With<birth::Birth>>()
                .iter(world)
                .find_map(|(entity, marker)| (marker.organism_id == id).then_some((entity, id)));
        }
        let Some((subject, _)) = self.shot.subject else {
            // An island can have more residents than visible rig slots.
            // Give an unpublished newborn time for its hatch + publication
            // ticks, then release the screen if no visual rig is admitted.
            self.shot.wait += world.resource::<Time<Real>>().delta_secs().min(0.25);
            return self.shot.wait < watch_wait_limit(world, firing);
        };
        let Some(birth) = world.get::<birth::Birth>(subject) else { return false };
        let (t, center, half, height) = birth.framing();
        let Some(pose) = world.get::<Transform>(subject).copied() else { return false };
        *world.get_mut::<Transform>(self.root).unwrap() = pose;
        // A growing tail, wet clay or newly baked attachment can join
        // mid-shot. Preserve any explicit layers when the view closes.
        let mut pending = vec![subject];
        while let Some(e) = pending.pop() {
            if let Some(children) = world.get::<Children>(e) {
                pending.extend(children.iter());
            }
            if world.get::<Mesh3d>(e).is_some() && !self.shot.original_layers.contains_key(&e) {
                self.shot.original_layers.insert(e, world.get::<RenderLayers>(e).cloned());
                world.entity_mut(e).insert(RenderLayers::layer(LAYER));
            }
        }

        let loaded =
            *self.shot.loaded_ball.get_or_insert_with(|| world.get::<Transform>(self.ball).unwrap().translation);
        *world.get_mut::<Visibility>(self.ball).unwrap() = Visibility::Hidden;
        let frame = compose_shot(loaded, t, center, half, height);
        *world.get_mut::<Transform>(self.oven).unwrap() = frame.oven_transform;
        if frame.oven_hidden {
            *world.get_mut::<Visibility>(self.oven).unwrap() = Visibility::Hidden;
        }
        *world.get_mut::<Transform>(self.disk).unwrap() = frame.disk_transform;
        *world.get_mut::<Transform>(self.camera).unwrap() = frame.camera_transform;
        true
    }
}

