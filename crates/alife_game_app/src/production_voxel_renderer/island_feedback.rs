//! Brief, terrain-following feedback from physical placement and emitted speech.
use super::spatial_audio::{Cue, Sound};
use super::*;
use alife_world::island_dressing::IslandCareKind;
use alife_world::{WildlifeMode, DEFAULT_SPEECH_HEARING_RADIUS};
use bevy::mesh::PrimitiveTopology;
use bevy::{light::NotShadowCaster, prelude::*, time::Real};

#[derive(Component)]
pub(super) struct GroundPulse {
    origin: Vec3,
    radius: f32,
    started: f32,
    duration: f32,
}

#[derive(Component)]
pub(super) struct PlacementRing;

fn ring_mesh(
    origin: Vec3,
    radius: f32,
    width: f32,
    terrain: &creature_grounding::RenderedTerrainSurface,
) -> Mesh {
    const SEGMENTS: usize = 72;
    let mut points = Vec::with_capacity((SEGMENTS + 1) * 2);
    let mut indices = Vec::<u32>::with_capacity(SEGMENTS * 6);
    for i in 0..=SEGMENTS {
        let angle = std::f32::consts::TAU * i as f32 / SEGMENTS as f32;
        for r in [(radius - width * 0.5).max(0.01), radius + width * 0.5] {
            let at = origin + Vec3::new(angle.cos() * r, 0., angle.sin() * r);
            let height = terrain.height(at).unwrap_or(at.y) + 0.055;
            points.push([at.x, height, at.z]);
        }
        if i < SEGMENTS {
            let j = i as u32 * 2;
            indices.extend([j, j + 1, j + 3, j, j + 3, j + 2]);
        }
    }
    let normals = vec![[0., 1., 0.]; points.len()];
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, points)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_indices(Indices::U32(indices))
}

fn material(color: Color) -> StandardMaterial {
    StandardMaterial {
        base_color: color,
        unlit: true,
        cull_mode: None,
        alpha_mode: AlphaMode::Blend,
        ..default()
    }
}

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
    mut pulses: Query<(
        Entity,
        &GroundPulse,
        &Mesh3d,
        &MeshMaterial3d<StandardMaterial>,
    )>,
    mut rings: Query<(Entity, &Mesh3d, &MeshMaterial3d<StandardMaterial>), With<PlacementRing>>,
    mut speech_seen: Local<Option<(u64, Vec3f)>>,
    mut struck: Local<BTreeMap<u64, u64>>,
) {
    let (Some(terrain), Some(runtime)) = (terrain, runtime) else {
        return;
    };
    let now = time.elapsed_secs();
    let mut spawn_pulse = |origin, radius, duration, color| {
        commands.spawn((
            GroundPulse {
                origin,
                radius,
                started: now,
                duration,
            },
            Mesh3d(meshes.add(ring_mesh(origin, 0.15, 0.06, &terrain))),
            MeshMaterial3d(materials.add(material(color))),
            Transform::default(),
            NotShadowCaster,
            Fvr04ProductionRuntimeSceneRoot,
            bevy::picking::Pickable::IGNORE,
        ));
    };
    let emission = speech.and_then(|state| state.last_player_emission);
    if *speech_seen != emission {
        *speech_seen = emission;
        if let Some((_, position)) = emission {
            spawn_pulse(
                Vec3::new(position.x, position.y, position.z),
                DEFAULT_SPEECH_HEARING_RADIUS,
                1.25,
                Color::srgba(1., 0.86, 0.56, 0.64),
            );
        }
    }
    let world = runtime.runtime.world();
    let tick = world.tick().raw();
    if let Some(state) = world.island_dressing_state() {
        for animal in &state.wildlife {
            if animal.mode == WildlifeMode::Warning
                && tick + 48 >= animal.until.raw()
                && struck.insert(u64::from(animal.id) | (1 << 63), animal.until.raw())
                    != Some(animal.until.raw())
            {
                let p = animal.position;
                spawn_pulse(
                    Vec3::new(p.x, p.y, p.z),
                    animal.kind.warning_range(),
                    1.0,
                    Color::srgba(0.93, 0.54, 0.22, 0.60),
                );
            }
        }
        for (&id, care) in &state.care {
            let Some(at) = care.struck_at.map(|tick| tick.raw()) else {
                continue;
            };
            let Some(object) = world.entity(WorldEntityId(id)) else {
                continue;
            };
            if tick.saturating_sub(at) <= 4 && struck.insert(id, at) != Some(at) {
                let position = object.position;
                spawn_pulse(
                    Vec3::new(position.x, position.y, position.z),
                    2.9,
                    0.75,
                    Color::srgba(1., 0.84, 0.50, 0.55),
                );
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
                    place: Some(Vec3::new(position.x, position.y, position.z)),
                    pitch: if sound == Sound::Drum {
                        1.0
                    } else {
                        note / 261.63
                    },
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
        if let Some(geometry) = meshes.get_mut(&mesh.0) {
            *geometry = ring_mesh(
                pulse.origin,
                0.14 + (pulse.radius - 0.14) * t.sqrt(),
                0.105 - 0.045 * t,
                &terrain,
            );
        }
        if let Some(ink) = materials.get_mut(&ink.0) {
            ink.base_color = ink.base_color.with_alpha(0.62 * (1. - t).sqrt());
        }
    }
    let aim = hand.as_deref().and_then(|hand| {
        Some((
            hand.ground?,
            hand.placement_valid?,
            world.entity(hand.held?)?.radius,
        ))
    });
    let ring = rings.iter_mut().next();
    match (aim, ring) {
        (Some((at, valid, radius)), Some((_, mesh, ink))) => {
            if let Some(geometry) = meshes.get_mut(&mesh.0) {
                *geometry = ring_mesh(at, radius.max(0.45) + 0.16, 0.073, &terrain);
            }
            if let Some(ink) = materials.get_mut(&ink.0) {
                ink.base_color = placement_color(valid);
            }
        }
        (Some((at, valid, radius)), None) => {
            commands.spawn((
                PlacementRing,
                Mesh3d(meshes.add(ring_mesh(at, radius.max(0.45) + 0.16, 0.073, &terrain))),
                MeshMaterial3d(materials.add(material(placement_color(valid)))),
                Transform::default(),
                NotShadowCaster,
                Fvr04ProductionRuntimeSceneRoot,
                bevy::picking::Pickable::IGNORE,
            ));
        }
        (None, Some((entity, ..))) => {
            commands.entity(entity).despawn();
        }
        (None, None) => {}
    }
}

fn placement_color(valid: bool) -> Color {
    if valid {
        Color::srgba(0.52, 0.89, 0.43, 0.90)
    } else {
        Color::srgba(0.96, 0.36, 0.26, 0.90)
    }
}
