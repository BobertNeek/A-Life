//! Only successful edits eject material. The trajectory ends on the new bed.
use super::*;
use crate::production_voxel_renderer::spatial_audio::{Cue, Sound};

#[derive(Clone, Copy)]
enum Debris {
    Earth(Brush),
    Timber,
    Straw,
}
#[derive(Clone, Copy)]
pub(super) struct Contact(Vec2, f32, Debris);
pub(super) fn contact(action: &Shape) -> Option<Contact> {
    let (at, radius, brush) = match action {
        Shape::Paint { center, radius, tool, .. } => (*center, *radius, *tool),
        Shape::Ramp { end, radius, .. } => (*end, *radius, Brush::Terrace),
        Shape::Path { end, radius, tool, .. } => (*end, *radius, *tool),
        Shape::Place(p, None) => {
            let material = match p.kind.as_str() {
                "wooden_bridge" | "rope_swing" | "wind_chime_arch" | "studio" | "hearth_pavilion" => Debris::Timber,
                "woven_nest_bed" => Debris::Straw,
                _ => Debris::Earth(Brush::Stone),
            };
            return Some(Contact(Vec2::new(p.x, p.z), p.extent()[0], material));
        }
        _ => return None,
    };
    Some(Contact(at.into(), radius, Debris::Earth(brush)))
}

#[derive(Resource, Default)]
pub(super) struct Bursts {
    pending: Vec<(Contact, Vec3)>,
    sound_wait: f32,
    seed: u32,
}
impl Bursts {
    pub(super) fn commit(&mut self, c: Contact, world: &HeadlessWorld) {
        if self.pending.len() >= 4 {
            return;
        }
        let Some(s) = world.terrain().map(|t| t.surface()) else { return };
        let Vec2 { x, y: z } = c.0;
        let Some(y) = s.bed_height(x, z) else { return };
        self.pending.push((c, Vec3::new(x, s.water_height_at(x, z).unwrap_or(y).max(y), z)));
    }
}

#[derive(Component)]
pub(super) struct Chip {
    from: Vec3,
    to: Vec3,
    age: f32,
    flight: f32,
    size: Vec3,
    spin: f32,
}
impl Chip {
    fn pose(&self) -> Transform {
        let u = (self.age / self.flight).min(1.);
        let mut pos = self.from.lerp(self.to, u);
        pos.y += 4.905 * self.flight.powi(2) * u * (1. - u);
        let settle = ((self.age - self.flight) / 0.18).clamp(0., 1.);
        let mut scale = self.size * (1. - settle * settle);
        scale.y *= 1. + 0.62 * (1. - u) - 0.54 * settle;
        Transform::from_translation(pos).with_scale(scale).with_rotation(Quat::from_euler(
            EulerRot::XYZ,
            self.spin * u,
            self.spin,
            self.spin * 0.4 * u,
        ))
    }
}

#[derive(Default)]
pub(super) struct Palette {
    mesh: Handle<Mesh>,
    paints: Vec<Handle<StandardMaterial>>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn animate(
    mut commands: Commands,
    mut bursts: ResMut<Bursts>,
    mut palette: Local<Palette>,
    mut chips: Query<(Entity, &mut Chip, &mut Transform)>,
    time: Res<Time<Real>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut paints: ResMut<Assets<StandardMaterial>>,
    surface: Option<Res<creature_grounding::SelectedTerrain>>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    graphics: Option<Res<settings_runtime::GraphicsQualityRuntime>>,
    mut audio: MessageWriter<Cue>,
) {
    use crate::player_settings::QualityLevelWithOff as Q;
    let dt = time.delta_secs().min(0.1);
    bursts.sound_wait = (bursts.sound_wait - dt).max(0.);
    let quality = graphics.as_ref().map_or(Q::Medium, |g| g.effects_quality);
    let reduced = settings.is_some_and(|s| s.live_preview().accessibility.reduced_motion);
    let limit = if reduced {
        0
    } else {
        match quality {
            Q::Off => 0,
            Q::Low => 16,
            Q::Medium => 44,
            Q::High => 80,
        }
    };
    let mut count = 0;
    for (e, mut chip, mut pose) in &mut chips {
        chip.age += dt;
        if chip.age >= chip.flight + 0.18 || count >= limit || surface.is_none() {
            commands.entity(e).despawn();
        } else {
            *pose = chip.pose();
            count += 1;
        }
    }
    if bursts.pending.is_empty() {
        return;
    }
    let pending = std::mem::take(&mut bursts.pending);
    for (Contact(_, radius, debris), at) in pending {
        let (color, sound, pitch) = match debris {
            Debris::Timber => (4, Sound::StepWood, 0.76),
            Debris::Straw => (5, Sound::Step, 1.22),
            Debris::Earth(brush) => match brush {
                Brush::Water | Brush::Drain | Brush::Spring => (3, Sound::Lap, 1.2),
                Brush::Stone | Brush::Terrace => (2, Sound::StepGravel, 0.76),
                Brush::Scoop | Brush::Lower => (0, Sound::StepMud, 0.73),
                Brush::Pour | Brush::Raise => (1, Sound::StepMud, 1.17),
                _ => (0, Sound::StepSand, 0.95),
            },
        };
        if bursts.sound_wait == 0. {
            audio.write(Cue { sound, place: Some(at), pitch });
            bursts.sound_wait = 0.115;
        }
        let Some(s) = surface.as_ref().map(|v| v.0.surface()) else { continue };
        if count >= limit {
            continue;
        }
        if palette.paints.is_empty() {
            palette.mesh = meshes.add(Sphere::new(1.).mesh().ico(0).unwrap());
            for (i, rgb) in [
                [0.32, 0.17, 0.09],
                [0.67, 0.32, 0.15],
                [0.46, 0.43, 0.40],
                [0.54, 0.86, 0.93],
                [0.57, 0.33, 0.14],
                [0.86, 0.68, 0.30],
            ]
            .into_iter()
            .enumerate()
            {
                palette.paints.push(paints.add(StandardMaterial {
                    base_color: Color::srgb_from_array(rgb),
                    perceptual_roughness: if i == 3 { 0.15 } else { 0.84 },
                    ..default()
                }));
            }
        }
        let width = radius.clamp(0.4, 3.2);
        for _ in 0..(limit - count).min(10) {
            bursts.seed = bursts.seed.wrapping_add(1);
            let k = bursts.seed % 1024;
            let dir = Vec2::from_angle(k as f32 * 2.39996);
            let noise = ((k * 73) % 101) as f32 / 101.;
            let radial = dir * width * (0.35 + 0.55 * noise);
            let mut end = at.xz() + radial;
            let mut start = at.xz() + radial * 0.38;
            if matches!(debris, Debris::Earth(Brush::Pour | Brush::Raise)) {
                std::mem::swap(&mut start, &mut end);
            }
            let point = |p: Vec2| {
                Vec3::new(p.x, s.water_height_at(p.x, p.y).or_else(|| s.bed_height(p.x, p.y)).unwrap_or(at.y), p.y)
            };
            let from = if matches!(debris, Debris::Earth(Brush::Pour)) { at + Vec3::Y * 1.7 } else { point(start) };
            let chip = Chip {
                from,
                to: point(end),
                age: 0.,
                flight: 0.28 + 0.24 * noise,
                size: match debris {
                    Debris::Timber => Vec3::new(1.8, 0.38, 0.45),
                    Debris::Straw => Vec3::new(1.6, 0.16, 0.2),
                    _ => Vec3::new(1., 0.84, 0.74),
                } * (0.035 + 0.054 * noise)
                    * width.sqrt(),
                spin: noise * 8. - 4.,
            };
            commands.spawn((
                Mesh3d(palette.mesh.clone()),
                MeshMaterial3d(palette.paints[color].clone()),
                chip.pose(),
                chip,
                bevy::light::NotShadowCaster,
                Pickable::IGNORE,
                RuntimeSceneRoot,
            ));
            count += 1;
        }
    }
}

#[cfg(test)]
#[test]
fn falling_clay_meets_the_edited_surface() {
    let mut c = Chip { from: Vec3::Y * 2., to: Vec3::X, age: 0., flight: 0.5, size: Vec3::ONE, spin: 2. };
    assert_eq!(c.pose().translation, c.from);
    c.age = 0.25;
    assert!(c.pose().translation.y > 1.);
    c.age = 0.5;
    assert_eq!(c.pose().translation, c.to);
    c.age = 0.69;
    assert_eq!(c.pose().scale, Vec3::ZERO);
}
