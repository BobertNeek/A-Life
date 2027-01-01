//! RG gives the local direction of deflection, B the lasting loss of height.
//! Simulated time heals worn tracks. The Hand parts the grass without wearing a path.
use super::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

const SIDE: i32 = 192;
const SCALE: f32 = 4.;
const AREA: f32 = SIDE as f32 / SCALE;

pub(super) fn image() -> Image {
    Image::new_fill(
        Extent3d { width: SIDE as u32, height: SIDE as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        &[128, 128, 0, 0],
        TextureFormat::Rgba8Unorm,
        default(),
    )
}

pub(super) fn season(days: f32, rain: bool) -> Vec4 {
    let phase = days * std::f32::consts::TAU / 16.;
    Vec4::new(
        phase.cos().max(0.).powi(3),
        (-phase.cos()).max(0.).powi(3),
        (-phase.sin()).max(0.).powi(3),
        f32::from(rain),
    )
}

#[derive(Default)]
pub(super) struct Meadow {
    last: BTreeMap<u64, Vec2>,
    wear: BTreeMap<(i32, i32), f32>,
    tick: Option<u64>,
}
impl Meadow {
    fn walk(&mut self, id: u64, at: Vec2) {
        let Some(old) = self.last.insert(id, at) else { return };
        let d = old.distance(at);
        if !(0.001..=1.5).contains(&d) {
            return;
        }
        let steps = (d * SCALE).ceil() as usize;
        for k in 1..=steps {
            let p = old.lerp(at, k as f32 / steps as f32);
            let cell = (p * SCALE).round().as_ivec2();
            let entry = self.wear.entry((cell.x, cell.y)).or_default();
            *entry = (*entry + 0.41 * d / steps as f32).min(1.);
        }
    }

    pub(super) fn update(&mut self, world: &mut World, focus: Vec2, handle: Handle<Image>, reduced: bool) -> Vec4 {
        let frame = world.get_resource::<PresentationFrames>();
        let tick = frame.map(|f| f.current.authoritative_world_tick.raw());
        if tick < self.tick {
            *self = Self::default();
        }
        let elapsed = tick.unwrap_or_default().saturating_sub(self.tick.unwrap_or_default());
        let hand = world.get_resource::<god_hand::HandInteraction>();
        let palm = hand
            .and_then(|h| h.position.zip(h.ground))
            .filter(|(p, g)| p.distance_squared(*g) < 1.44)
            .map(|(p, _)| p.xz());
        let held = hand.and_then(|h| h.held);
        if let Some(f) = frame.filter(|_| tick != self.tick) {
            let decay = (-(elapsed as f32) / 4800.).exp();
            self.wear.retain(|_, w| {
                *w *= decay;
                *w > 0.012
            });
            self.last.retain(|id, _| f.current.object(alife_core::WorldEntityId(*id)).is_some());
            for o in f.current.objects().filter(|o| o.kind == alife_world::WorldObjectKind::Agent) {
                if held == Some(o.id) {
                    self.last.remove(&o.id.raw());
                    continue;
                }
                self.walk(o.id.raw(), Vec2::new(o.position.x, o.position.z));
            }
            self.tick = tick;
        }
        let corner = (focus * SCALE).round().as_ivec2() - IVec2::splat(SIDE / 2);
        let mut images = world.resource_mut::<Assets<Image>>();
        let Some(mut image) = images.get_mut(&handle) else { return Vec4::ZERO };
        let Some(data) = image.data.as_mut() else { return Vec4::ZERO };
        for px in data.chunks_exact_mut(4) {
            px.copy_from_slice(&[128, 128, 0, 0]);
        }
        let mut stamp = |center: Vec2, radius: f32, wear: f32| {
            let p = center * SCALE - corner.as_vec2();
            let r = radius * SCALE;
            for y in ((p.y - r).floor() as i32).max(0)..=((p.y + r).ceil() as i32).min(SIDE - 1) {
                for x in ((p.x - r).floor() as i32).max(0)..=((p.x + r).ceil() as i32).min(SIDE - 1) {
                    let v = (Vec2::new(x as f32, y as f32) - p) / r;
                    let pressure = (1. - v.length_squared()).max(0.).powi(2);
                    let px = &mut data[((y * SIDE + x) * 4) as usize..][..4];
                    if wear > 0. {
                        px[2] = px[2].max((wear * pressure * 255.) as u8);
                    } else if pressure * 255. > px[3] as f32 {
                        let bend = v * pressure * 370. + Vec2::splat(128.);
                        px[0] = bend.x as u8;
                        px[1] = bend.y as u8;
                        px[3] = (pressure * 255.) as u8;
                    }
                }
            }
        };
        for (&(x, z), &w) in &self.wear {
            stamp(Vec2::new(x as f32, z as f32) / SCALE, 0.52, w);
        }
        if !reduced {
            for &at in self.last.values() {
                stamp(at, 0.67, 0.);
            }
            if let Some(at) = palm {
                stamp(at, 0.9, 0.);
            }
        }
        let origin = (corner.as_vec2() - Vec2::splat(0.5)) / SCALE;
        Vec4::new(origin.x, origin.y, 1. / AREA, 0.)
    }
}

#[cfg(test)]
#[test]
fn paths_require_travel_and_seasons_wrap() {
    let mut m = Meadow::default();
    for x in [0., 0., 20.] {
        m.walk(1, Vec2::new(x, 0.));
    }
    assert!(m.wear.is_empty());
    for _ in 0..16 {
        m.walk(1, Vec2::new(20.2, 0.));
        m.walk(1, Vec2::new(20., 0.));
    }
    assert_eq!(m.wear[&(80, 0)], 1.);
    assert!(season(0., false).abs_diff_eq(season(16., false), 0.001));
    assert_eq!(season(8., false).y, 1.);
}
