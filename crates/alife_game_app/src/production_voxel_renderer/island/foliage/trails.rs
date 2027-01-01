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
    corner: IVec2,
}
impl Meadow {
    pub(super) fn update(&mut self, world: &mut World, focus: Vec2, handle: Handle<Image>, reduced: bool) -> Vec4 {
        let frame = world.get_resource::<PresentationFrames>();
        let tick = frame.map(|f| f.current.authoritative_world_tick.raw());
        if tick < self.tick {
            *self = Self::default();
        }
        // Keep the last published wear field while the GPU worker owns the world.
        if let Some(owner) = world.get_non_send::<crate::bevy_shell::BrainRuntime>() {
            let state = owner.runtime.world().island_dressing_state();
            self.wear.clear();
            if let (Some(state), Some(now)) = (state, tick) {
                for (&key, &mark) in &state.footpaths {
                    let at = Vec2::from(alife_world::shaping::point(key));
                    if (at - focus).abs().max_element() > AREA * 0.5 + 1. {
                        continue;
                    }
                    let w = alife_world::IslandDressingState::wear_at(mark, now) as f32 / 3000.;
                    if w > 0. {
                        let cell = (at * SCALE).round().as_ivec2();
                        self.wear.insert((cell.x, cell.y), w);
                    }
                }
            }
        }
        let hand = world.get_resource::<god_hand::HandInteraction>();
        let palm = hand
            .and_then(|h| h.position.zip(h.ground))
            .filter(|(p, g)| p.distance_squared(*g) < 1.44)
            .map(|(p, _)| p.xz());
        let held = hand.and_then(|h| h.held);
        if let Some(f) = frame.filter(|_| tick != self.tick) {
            self.last.retain(|id, _| f.current.object(alife_core::WorldEntityId(*id)).is_some());
            for o in f.current.objects().filter(|o| o.kind == alife_world::WorldObjectKind::Agent) {
                if held == Some(o.id) {
                    self.last.remove(&o.id.raw());
                    continue;
                }
                self.last.insert(o.id.raw(), Vec2::new(o.position.x, o.position.z));
            }
            self.tick = tick;
        }
        let corner = (focus * SCALE).round().as_ivec2() - IVec2::splat(SIDE / 2);
        let mut images = world.resource_mut::<Assets<Image>>();
        let Some(mut image) = images.get_mut(&handle) else { return Vec4::ZERO };
        let Some(data) = image.data.as_mut() else { return Vec4::ZERO };
        // A bent blade springs back over several samples. Do not drag a
        // previous camera tile's bends across the world as the camera pans.
        let delta = corner - self.corner;
        if delta != IVec2::ZERO {
            let shift = (delta.x + SIDE * delta.y) * 4;
            if shift.unsigned_abs() < data.len() as u32 {
                if shift > 0 {
                    data.rotate_left(shift as usize);
                } else {
                    data.rotate_right((-shift) as usize);
                }
            }
        }
        self.corner = corner;
        for (i, px) in data.chunks_exact_mut(4).enumerate() {
            let x = i as i32 % SIDE + delta.x;
            let z = i as i32 / SIDE + delta.y;
            if reduced || !(0..SIDE).contains(&x) || !(0..SIDE).contains(&z) {
                px.copy_from_slice(&[128, 128, 0, 0]);
            } else {
                for c in &mut px[..2] {
                    *c = (128. + (*c as f32 - 128.) * 0.52).round() as u8;
                }
                px[2] = 0;
                px[3] = (px[3] as f32 * 0.52) as u8;
            }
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
            stamp(Vec2::new(x as f32, z as f32) / SCALE, 0.85, w);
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
fn seasons_wrap() {
    assert!(season(0., false).abs_diff_eq(season(16., false), 0.001));
    assert_eq!(season(8., false).y, 1.);
}
