//! Reflect consumed care as a pictogram. Only the speech channel speaks for the creature.
use super::*;
use alife_world::PlayerCareKind;
use bevy::prelude::{Query, Rectangle};

const MAX_CUES: usize = 8;
const CARE_GLYPH_SECONDS: f32 = 3.0;
const CARE_GLYPH_TICKS: u64 = (CARE_GLYPH_SECONDS * alife_world::WORLD_TICKS_PER_SECOND as f32) as u64;
const GLYPH_WIDTH: f32 = 0.42;
// Bring the billboard forward past nearby beams/posts along its own sightline.
// Limit this in a close portrait, where the camera itself is inside the pavilion.
const FOREGROUND_CLEARANCE: f32 = 3.5;

#[derive(Component)]
pub(super) struct CareCue {
    root: Entity,
    stable_id: WorldEntityId,
    organism_id: OrganismId,
    shown_tick: u64,
    seconds: f32,
    on_screen: f32,
}

#[derive(Component)]
pub(super) struct CareGlyph(PlayerCareKind);

impl CareGlyph {
    fn icon(&self) -> &'static str {
        use super::care_dock::Action;
        match self.0 {
            PlayerCareKind::Pet => Action::Pet,
            PlayerCareKind::Praise => Action::Praise,
            PlayerCareKind::Scold => Action::Scold,
            PlayerCareKind::Slap => Action::Slap,
        }
        .icon()
    }
}

#[derive(Resource, Default)]
pub(super) struct CareFeedbackEpoch(u64);

#[cfg(any(feature = "gpu-runtime", test))]
pub(super) fn reset(world: &mut World) {
    world.init_resource::<CareFeedbackEpoch>();
    let mut epoch = world.resource_mut::<CareFeedbackEpoch>();
    epoch.0 = epoch.0.wrapping_add(1);
}

#[derive(Default)]
pub(super) struct FeedbackTracker {
    last_epoch: u64,
    last_world_tick: Option<u64>,
    shown: BTreeMap<u64, (Entity, u64)>,
}

#[derive(Resource)]
pub(super) struct CareArt {
    quad: Handle<Mesh>,
    materials: BTreeMap<&'static str, (Handle<StandardMaterial>, Handle<StandardMaterial>)>,
}

pub(super) fn prepare_art(world: &mut World, icons: &BTreeMap<&'static str, Handle<Image>>) {
    world.init_resource::<Assets<Mesh>>();
    let quad = world.resource_mut::<Assets<Mesh>>().add(Rectangle::new(GLYPH_WIDTH, GLYPH_WIDTH));
    world.init_resource::<Assets<StandardMaterial>>();
    let mut assets = world.resource_mut::<Assets<StandardMaterial>>();
    let materials = [PlayerCareKind::Pet, PlayerCareKind::Praise, PlayerCareKind::Scold, PlayerCareKind::Slap]
        .into_iter()
        .map(|kind| {
            let icon = CareGlyph(kind).icon();
            let mut material = |base_color| {
                assets.add(StandardMaterial {
                    base_color,
                    base_color_texture: Some(icons[icon].clone()),
                    alpha_mode: AlphaMode::Mask(0.25),
                    unlit: true,
                    cull_mode: None,
                    ..default()
                })
            };
            (icon, (material(Color::WHITE), material(Color::srgb_u8(51, 27, 22))))
        })
        .collect();
    world.insert_resource(CareArt { quad, materials });
}

fn cared_row(
    root: &ProductionCreatureAssemblyRoot,
    visual: &Fvr04ProductionCreatureVisualMarker,
    object: Option<&alife_world::WorldObject>,
    row: Option<&WorldOrganismPresentationRow>,
) -> Option<alife_world::PlayerCareReceipt> {
    let (object, row) = (object?, row?);
    let matches = visual.stable_id == root.stable_id
        && visual.organism_id == root.organism_id
        && object.id == root.stable_id
        && object.kind == WorldObjectKind::Agent
        && object.organism_id == Some(root.organism_id)
        && row.world_entity_id == root.stable_id
        && row.organism_id == root.organism_id
        && row.object.id == root.stable_id
        && row.object.kind == WorldObjectKind::Agent
        && row.object.organism_id == Some(root.organism_id)
        && row.lifecycle.is_alive();
    if !matches {
        return None;
    }
    match &row.last_player_care {
        alife_world::PresentationEvidence::Observed { value, .. } => Some(*value),
        alife_world::PresentationEvidence::Unknown => None,
    }
}

fn cared_receipt(
    frame: &LiveBrainPresentationFrame,
    root: &ProductionCreatureAssemblyRoot,
    visual: &Fvr04ProductionCreatureVisualMarker,
) -> Option<alife_world::PlayerCareReceipt> {
    let receipt = cared_row(root, visual, frame.object(root.stable_id), frame.organism(root.stable_id))?;
    // A restored resident remembers the last touch indefinitely. Rebuilding
    // its visual must not make that old touch look like a new response.
    let age = frame.authoritative_world_tick.raw().checked_sub(receipt.applied_tick.raw())?;
    (age < CARE_GLYPH_TICKS).then_some(receipt)
}

pub(super) type CueCamera<'a> = (&'a Transform, &'a Projection, &'a Camera);

pub(super) enum CueSide {
    Care,
    Sleep,
}

// Cancel the root's nonuniform scale on the parent before turning its children
// toward the camera. Otherwise the billboard shears when the creature turns.
#[derive(Clone, Copy)]
pub(super) struct CuePose {
    anchor: Transform,
    pub(super) facing: Quat,
}

impl CuePose {
    pub(super) fn new(
        root: &Transform,
        bounds: CreatureVisualBounds,
        stage: f32,
        camera: Option<CueCamera<'_>>,
        side: CueSide,
    ) -> Self {
        // The model grows *inside* the root. Use the same measured stage heights
        // as the portrait camera. Leave the name tag above and face between cues.
        let min = Vec3::from(bounds.min);
        let extent = Vec3::from(bounds.max) - min;
        let size = extent * root.scale.abs() * stage;
        let center = root.transform_point((min + extent * Vec3::new(0.5, 0.76, 0.5)) * stage);
        let rotation = camera.map_or(Quat::IDENTITY, |(pose, ..)| pose.rotation);
        let facing = root.rotation.inverse() * rotation;
        // Project the rounded head's horizontal radii onto screen right.
        let across = (facing * Vec3::X) * size;
        let radius = 0.5 * across.x.hypot(across.z);
        let mut pixel = camera_navigation::ENCOUNTER_HEIGHT / 1080.;
        let mut front = center;
        let mut ratio = 1.;
        if let Some((pose, projection, cam)) = camera {
            let viewport = cam.logical_viewport_size().map_or(1080., |s| s.y.max(1.));
            // Keep the mark on the near side of the resident. In perspective,
            // moving along the view ray also requires scaling the offsets.
            match projection {
                Projection::Perspective(lens) => {
                    let depth = (center - pose.translation).dot(*pose.forward());
                    if depth > lens.near {
                        pixel = 2. * depth * (lens.fov * 0.5).tan() / viewport;
                        ratio = 1. - FOREGROUND_CLEARANCE.min((depth - lens.near) * 0.2) / depth;
                        front = pose.translation.lerp(center, ratio);
                    }
                }
                Projection::Orthographic(lens) => {
                    pixel = island::view_height(projection).max(f32::EPSILON) / viewport;
                    let depth = (center - pose.translation).dot(*pose.forward());
                    front -= *pose.forward() * FOREGROUND_CLEARANCE.min((depth - lens.near).max(0.) * 0.5);
                }
                _ => {}
            }
        }
        let width = (size.y * 0.34).clamp(36. * pixel, 64. * pixel);
        let gap = radius * 1.12 + 4. * pixel;
        // At island scale the minimum readable symbol can be as tall as the
        // baby. Keep its upper edge below the locator's projected head point.
        let head = root.translation + Vec3::Y * (stage * 1.75);
        let drop = (0.60 * width - (head - center).dot(rotation * Vec3::Y)).clamp(0., 0.45 * width);
        let offset = match side {
            CueSide::Care => Vec3::new(-gap - 0.5 * width, -drop, 0.),
            // The first ring is small. Let the chain climb alongside the ear.
            CueSide::Sleep => Vec3::new(gap + 0.12 * width, -drop - 0.53 * width, 0.),
        };
        let inverse = root.rotation.inverse();
        let anchor = Transform {
            translation: inverse * (front - root.translation + rotation * offset * ratio) / root.scale,
            rotation: Quat::IDENTITY,
            scale: Vec3::splat(width * ratio / GLYPH_WIDTH) / root.scale,
        };
        Self { anchor, facing }
    }

    pub(super) fn transform(self, seconds: f32) -> Transform {
        let bob = self.facing * Vec3::Y * (seconds * 1.3).sin() * 0.018;
        Transform { translation: self.anchor.translation + self.anchor.scale * bob, ..self.anchor }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn sync(
    mut commands: Commands,
    art: Option<Res<CareArt>>,
    epoch: Option<Res<CareFeedbackEpoch>>,
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    gfx: Option<Res<super::settings_runtime::GraphicsQualityRuntime>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    roots: Query<
        (
            Entity,
            &ProductionCreatureAssemblyRoot,
            &Fvr04ProductionCreatureVisualMarker,
            &Transform,
            Option<&hearthling::HearthlingVisual>,
        ),
        Without<CareCue>,
    >,
    cameras: Query<CueCamera<'_>, (With<Fvr03ProductionVoxelCamera>, Without<CareCue>)>,
    mut cues: Query<(Entity, &mut CareCue, &mut Transform, &Children), Without<ProductionCreatureAssemblyRoot>>,
    mut glyphs: Query<
        (&CareGlyph, &mut Transform),
        (Without<CareCue>, Without<ProductionCreatureAssemblyRoot>, Without<Fvr03ProductionVoxelCamera>),
    >,
    mut tracker: Local<FeedbackTracker>,
) {
    let current_epoch = epoch.as_deref().map_or(0, |e| e.0);
    let current_tick = frame.as_ref().map(|f| f.current.authoritative_world_tick.raw());
    let reset = current_epoch != tracker.last_epoch
        || current_tick.is_none()
        || tracker.last_world_tick.zip(current_tick).is_some_and(|(prev, now)| now < prev);
    if reset {
        tracker.last_epoch = current_epoch;
        tracker.shown.clear();
        for (entity, _, _, _) in &cues {
            commands.entity(entity).despawn();
        }
    }
    tracker.last_world_tick = current_tick;

    let paused = ux.as_ref().is_some_and(|u| u.settings.paused);
    let speed = ux.as_ref().map_or(1.0, |u| u.animation_speed);
    use crate::player_settings::QualityLevelWithOff as Q;
    let max_cues = match gfx.as_deref().map_or(Q::High, |g| g.effects_quality) {
        Q::Off => 0,
        Q::Low => (MAX_CUES / 2).max(1),
        Q::Medium => MAX_CUES.saturating_sub(2).max(1),
        Q::High => MAX_CUES,
    };
    let show_cues = max_cues > 0 && settings.as_deref().is_none_or(|s| s.live_preview().gameplay.care_and_sleep_cues);
    let reduced_motion = settings.as_deref().is_some_and(|s| s.live_preview().accessibility.reduced_motion);
    let camera = cameras.iter().next();

    let mut eligible = BTreeMap::new();
    if let Some(frame) = frame.as_ref() {
        for (entity, root, visual, transform, model) in &roots {
            let organism_id = root.organism_id.raw();
            let receipt = cared_receipt(&frame.current, root, visual);
            match receipt {
                None => {
                    tracker.shown.remove(&organism_id);
                }
                Some(receipt) => {
                    if tracker.shown.get(&organism_id).is_some_and(|&(prev_root, prev_tick)| {
                        prev_root != entity || receipt.applied_tick.raw() < prev_tick
                    }) {
                        tracker.shown.remove(&organism_id);
                    }
                    if show_cues && transform.scale.is_finite() && transform.scale.abs().min_element() > f32::EPSILON {
                        let stage = model.map_or(1., hearthling::HearthlingVisual::portrait_scale);
                        let pose = CuePose::new(transform, visual.local_bounds, stage, camera, CueSide::Care);
                        eligible.insert((root.stable_id.raw(), organism_id), (entity, pose, receipt));
                    }
                }
            }
        }
    }
    if eligible.is_empty() && (reset || cues.is_empty()) {
        return;
    }
    let active: BTreeSet<_> = if reset {
        BTreeSet::new()
    } else {
        cues.iter().map(|(_, c, _, _)| (c.root, c.stable_id.raw(), c.organism_id.raw(), c.shown_tick)).collect()
    };
    eligible.retain(|&(stable_id, organism_id), (root, _, receipt)| {
        let tick = receipt.applied_tick.raw();
        active.contains(&(*root, stable_id, organism_id, tick))
            || tracker.shown.get(&organism_id).is_none_or(|&(prev_root, last)| prev_root != *root || tick > last)
    });
    let mut eligible: BTreeMap<_, _> = eligible.into_iter().take(max_cues).collect();

    if !reset {
        for (entity, mut cue, mut transform, children) in &mut cues {
            let key = (cue.stable_id.raw(), cue.organism_id.raw());
            let showing = eligible.get(&key).filter(|(r, _, _)| *r == cue.root).map(|(_, p, r)| (*p, *r));
            if let Some((pose, receipt)) = showing {
                if cue.shown_tick == receipt.applied_tick.raw() {
                    cue.seconds = advance_fvr04_animation_phase(cue.seconds, time.delta_secs(), speed, paused);
                    // Pause freezes the animal and the bob, not the lifetime of
                    // a past response. A lingering thumb can look like a reply
                    // to the next food offer, spoken word or leading gesture.
                    cue.on_screen += time.delta_secs();
                    if cue.seconds.max(cue.on_screen) >= CARE_GLYPH_SECONDS {
                        commands.entity(entity).despawn();
                        eligible.remove(&key);
                        continue;
                    }
                    transform.set_if_neq(pose.transform(if reduced_motion { 0.0 } else { cue.seconds }));
                    for child in children {
                        if let Ok((_, mut tf)) = glyphs.get_mut(*child) {
                            tf.set_if_neq(Transform::from_rotation(pose.facing));
                        }
                    }
                    eligible.remove(&key);
                } else {
                    commands.entity(entity).despawn();
                }
            } else {
                commands.entity(entity).despawn();
            }
        }
    }
    for ((stable_id, organism_id), (root, pose, receipt)) in eligible {
        if tracker
            .shown
            .get(&organism_id)
            .is_some_and(|&(prev_root, t)| prev_root == root && t >= receipt.applied_tick.raw())
        {
            continue;
        }
        tracker.shown.insert(organism_id, (root, receipt.applied_tick.raw()));
        let Some(display) = receipt.display_kind() else { continue };
        commands
            .spawn((
                Name::new("Live care response: felt gesture"),
                CareCue {
                    root,
                    stable_id: WorldEntityId(stable_id),
                    organism_id: OrganismId(organism_id),
                    shown_tick: receipt.applied_tick.raw(),
                    seconds: 0.0,
                    on_screen: 0.0,
                },
                pose.transform(0.0),
                Visibility::Inherited,
                bevy::picking::Pickable::IGNORE,
                ChildOf(root),
            ))
            .with_children(|parent| {
                let glyph = CareGlyph(display);
                let icon = glyph.icon();
                let mut child =
                    parent.spawn((glyph, Transform::from_rotation(pose.facing), bevy::picking::Pickable::IGNORE));
                if let Some(art) = art.as_deref() {
                    let (ink, shadow) = &art.materials[icon];
                    child
                        .insert((
                            Mesh3d(art.quad.clone()),
                            MeshMaterial3d(ink.clone()),
                            bevy::light::NotShadowCaster,
                            bevy::light::NotShadowReceiver,
                        ))
                        .with_child((
                            // Reuse the same alpha mask for contrast over straw and pale paving.
                            Mesh3d(art.quad.clone()),
                            MeshMaterial3d(shadow.clone()),
                            Transform::from_xyz(0., -0.009, -0.004).with_scale(Vec3::splat(1.12)),
                            bevy::picking::Pickable::IGNORE,
                            bevy::light::NotShadowCaster,
                            bevy::light::NotShadowReceiver,
                        ));
                }
            });
    }
}

#[cfg(test)]
mod tests;
