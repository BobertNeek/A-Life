//! Brief, terrain-following feedback from physical placement and emitted speech.
use super::spatial_audio::{Cue, Sound};
use super::*;
use alife_world::island_dressing::IslandCareKind;
use alife_world::{WildlifeMode, DEFAULT_SPEECH_HEARING_RADIUS};
use bevy::mesh::{PrimitiveTopology, VertexAttributeValues};
use bevy::{light::NotShadowCaster, prelude::*, time::Real};

const SEGMENTS: usize = 72;

#[derive(Component)]
pub(super) struct GroundPulse {
    origin: Vec3,
    radius: f32,
    started: f32,
    duration: f32,
}

#[derive(Component)]
pub(super) struct PlacementRing;

fn fill_ring_positions(
    out: &mut [[f32; 3]],
    origin: Vec3,
    radius: f32,
    width: f32,
    terrain: &creature_grounding::RenderedTerrainSurface,
) {
    let (r0, r1) = ((radius - width * 0.5).max(0.01), radius + width * 0.5);
    for i in 0..=SEGMENTS {
        let (s, c) = (std::f32::consts::TAU * i as f32 / SEGMENTS as f32).sin_cos();
        for (k, r) in [r0, r1].into_iter().enumerate() {
            let at = origin + Vec3::new(c * r, 0., s * r);
            out[i * 2 + k] = [at.x, terrain.height(at).unwrap_or(at.y) + 0.055, at.z];
        }
    }
}

fn ring_mesh(origin: Vec3, radius: f32, width: f32, terrain: &creature_grounding::RenderedTerrainSurface) -> Mesh {
    let mut points = vec![[0.; 3]; (SEGMENTS + 1) * 2];
    fill_ring_positions(&mut points, origin, radius, width, terrain);
    let mut indices = Vec::<u32>::with_capacity(SEGMENTS * 6);
    for i in 0..SEGMENTS as u32 {
        let j = i * 2;
        indices.extend([j, j + 1, j + 3, j, j + 3, j + 2]);
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, points)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 1., 0.]; (SEGMENTS + 1) * 2])
        .with_inserted_indices(Indices::U32(indices))
}

fn update_ring_mesh(
    mesh: &mut Mesh,
    origin: Vec3,
    radius: f32,
    width: f32,
    terrain: &creature_grounding::RenderedTerrainSurface,
) {
    if let Some(VertexAttributeValues::Float32x3(pts)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        if pts.len() == (SEGMENTS + 1) * 2 {
            fill_ring_positions(pts, origin, radius, width, terrain);
            return;
        }
    }
    *mesh = ring_mesh(origin, radius, width, terrain);
}

fn ring_material(base_color: Color) -> StandardMaterial {
    StandardMaterial { base_color, unlit: true, cull_mode: None, alpha_mode: AlphaMode::Blend, ..default() }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sync(
    mut commands: Commands,
    time: Res<Time<Real>>,
    speech: Option<Res<crate::ProductionConversationLineageUiState>>,
    hand: Option<Res<god_hand::HandInteraction>>,
    terrain: Option<Res<creature_grounding::RenderedTerrainSurface>>,
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    mut audio: MessageWriter<Cue>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut pulses: Query<(Entity, &GroundPulse, &Mesh3d, &MeshMaterial3d<StandardMaterial>)>,
    mut rings: Query<(Entity, &Mesh3d, &MeshMaterial3d<StandardMaterial>), With<PlacementRing>>,
    mut speech_seen: Local<Option<(u64, Vec3f)>>,
    mut struck: Local<BTreeMap<u64, u64>>,
) {
    let (Some(terrain), Some(runtime)) = (terrain, runtime) else { return };
    let now = time.elapsed_secs();
    let mut spawn_pulse = |origin, radius, duration, color| {
        commands.spawn((
            GroundPulse { origin, radius, started: now, duration },
            Mesh3d(meshes.add(ring_mesh(origin, 0.15, 0.06, &terrain))),
            MeshMaterial3d(materials.add(ring_material(color))),
            Transform::default(),
            NotShadowCaster,
            Fvr04ProductionRuntimeSceneRoot,
            bevy::picking::Pickable::IGNORE,
        ));
    };
    let emission = speech.and_then(|s| s.last_player_emission);
    if *speech_seen != emission {
        *speech_seen = emission;
        if let Some((_, p)) = emission {
            spawn_pulse(
                Vec3::new(p.x, p.y, p.z),
                DEFAULT_SPEECH_HEARING_RADIUS,
                1.25,
                Color::srgba(1., 0.86, 0.56, 0.64),
            );
        }
    }
    let world = runtime.runtime.world();
    let tick = world.tick().raw();
    if let Some(state) = world.island_dressing_state() {
        for a in &state.wildlife {
            if a.mode == WildlifeMode::Warning
                && tick + 48 >= a.until.raw()
                && struck.insert(u64::from(a.id) | (1 << 63), a.until.raw()) != Some(a.until.raw())
            {
                spawn_pulse(
                    Vec3::new(a.position.x, a.position.y, a.position.z),
                    a.kind.warning_range(),
                    1.0,
                    Color::srgba(0.93, 0.54, 0.22, 0.60),
                );
            }
        }
        for (&id, care) in &state.care {
            let (Some(at), Some(obj)) = (care.struck_at.map(|t| t.raw()), world.entity(WorldEntityId(id))) else {
                continue;
            };
            if tick.saturating_sub(at) <= 4 && struck.insert(id, at) != Some(at) {
                let p = Vec3::new(obj.position.x, obj.position.y, obj.position.z);
                spawn_pulse(p, 2.9, 0.75, Color::srgba(1., 0.84, 0.50, 0.55));
                let note = [261.63, 293.66, 329.63, 392.0, 440.0][usize::from(care.note) % 5];
                let sound = match care.kind {
                    IslandCareKind::Ball => Sound::Ball,
                    IslandCareKind::BellWheel => Sound::Bell,
                    IslandCareKind::Drum => Sound::Drum,
                    IslandCareKind::WindChimes => Sound::Chime,
                    _ => Sound::Stone,
                };
                audio.write(Cue {
                    sound,
                    place: Some(p),
                    pitch: if sound == Sound::Drum { 1.0 } else { note / 261.63 },
                });
            }
        }
    }
    for (entity, pulse, mesh, ink) in &mut pulses {
        let t = (now - pulse.started) / pulse.duration;
        if t >= 1. {
            commands.entity(entity).despawn();
            continue;
        }
        if let Some(mut geom) = meshes.get_mut(&mesh.0) {
            update_ring_mesh(
                &mut geom,
                pulse.origin,
                0.14 + (pulse.radius - 0.14) * t.sqrt(),
                0.105 - 0.045 * t,
                &terrain,
            );
        }
        if let Some(mut mat) = materials.get_mut(&ink.0) {
            mat.base_color = mat.base_color.with_alpha(0.62 * (1. - t).sqrt());
        }
    }
    let aim = hand.as_deref().and_then(|h| Some((h.ground?, h.placement_valid?, world.entity(h.held?)?.radius)));
    let color = |v| if v { Color::srgba(0.52, 0.89, 0.43, 0.90) } else { Color::srgba(0.96, 0.36, 0.26, 0.90) };
    match (aim, rings.iter_mut().next()) {
        (Some((at, valid, r)), Some((_, mesh, ink))) => {
            if let Some(mut geom) = meshes.get_mut(&mesh.0) {
                update_ring_mesh(&mut geom, at, r.max(0.45) + 0.16, 0.073, &terrain);
            }
            if let Some(mut mat) = materials.get_mut(&ink.0) {
                mat.base_color = color(valid);
            }
        }
        (Some((at, valid, r)), None) => {
            commands.spawn((
                PlacementRing,
                Mesh3d(meshes.add(ring_mesh(at, r.max(0.45) + 0.16, 0.073, &terrain))),
                MeshMaterial3d(materials.add(ring_material(color(valid)))),
                Transform::default(),
                NotShadowCaster,
                Fvr04ProductionRuntimeSceneRoot,
                bevy::picking::Pickable::IGNORE,
            ));
        }
        (None, Some((e, ..))) => commands.entity(e).despawn(),
        (None, None) => {}
    }
}
