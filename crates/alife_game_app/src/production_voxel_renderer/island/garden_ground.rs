//! Local contact map for the soil and instanced grass around live orchard beds.
//! The island elevation grid is coarser than a planter. Keep this independent
//! of river depth, navigation, and the permanent canopy shade.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

#[derive(Component)]
pub(in crate::production_voxel_renderer) struct RaisedBed;

// 12.5 cm per texel keeps the timber contact narrower than the worn earth.
const SIZE: usize = 1024;
const SPAN: f32 = 128.;
const SCALE: f32 = SIZE as f32 / SPAN;
// Outer half-extents of the timber frame in build_island_botanicals.py.
const FRAME: Vec2 = Vec2::new(1.1, 0.755);

#[derive(Resource)]
pub(super) struct Cover {
    pub(super) image: Handle<Image>,
    // World-space lower corner and inverse extent. Zero extent disables sampling.
    pub(super) mapping: Vec3,
    beds: Vec<Vec2>,
}

fn blank() -> Image {
    let mut image = Image::new_fill(
        Extent3d {
            width: SIZE as u32,
            height: SIZE as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0],
        TextureFormat::R8Unorm,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::linear();
    image
}

pub(super) fn start(world: &mut World) -> Handle<Image> {
    let image = world.resource_mut::<Assets<Image>>().add(blank());
    world.insert_resource(Cover {
        image: image.clone(),
        mapping: Vec3::ZERO,
        beds: Vec::new(),
    });
    image
}

fn soil_cover(point: Vec2, bed: Vec2) -> f32 {
    let distance = ((point - bed).abs() - FRAME).max(Vec2::ZERO).length();
    if distance == 0. {
        return 1.;
    }
    if distance >= 1. {
        return 0.;
    }

    // Keep the contact shadow tight to the rails. Outside it, broad scuffs
    // and smaller clumps break up the soil/grass boundary. Anchor both to
    // world coordinates so neighbouring beds share the same worn ground.
    let packed = (1. - distance / 0.22).max(0.);
    let warp = point.dot(Vec2::new(-3.7, 5.2)).sin();
    let scuff = (point.dot(Vec2::new(5.1, 3.4)) + 1.6 * warp).sin();
    let clumps = (point.dot(Vec2::new(11.3, -14.7)) + 0.8 * scuff).sin();
    let width = 0.80 + 0.13 * scuff + 0.07 * clumps;
    let loose = (1. - distance / width).max(0.);
    0.16 * packed + 0.84 * loose
}

fn rasterize(bytes: &mut [u8], corner: Vec2, beds: &[Vec2]) {
    for &bed in beds {
        let center = (bed - corner) * SCALE;
        let reach = (FRAME + Vec2::ONE) * SCALE;
        let first = (center - reach).floor().max(Vec2::ONE).as_uvec2();
        let last = (center + reach)
            .ceil()
            .min(Vec2::splat((SIZE - 1) as f32))
            .as_uvec2();
        // Keep the edge texels clear for clamp-to-edge samples beyond this window.
        for y in first.y..last.y {
            for x in first.x..last.x {
                let point = corner + Vec2::new(x as f32 + 0.5, y as f32 + 0.5) / SCALE;
                let cover = soil_cover(point, bed);
                let value = &mut bytes[y as usize * SIZE + x as usize];
                *value = (*value).max((255. * cover).round() as u8);
            }
        }
    }
}

pub(super) fn update(world: &mut World, focus: Vec2) -> Vec3 {
    let mut beds = world
        .query_filtered::<&Transform, With<RaisedBed>>()
        .iter(world)
        .map(|pose| pose.translation.xz())
        .collect::<Vec<_>>();
    // Spawning crop children and changing their growth stage do not move the frame.
    beds.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    world.resource_scope(|world, mut cover: Mut<Cover>| {
        let center = cover.mapping.xy() + Vec2::splat(SPAN * 0.5);
        if beds == cover.beds && (beds.is_empty() || (center - focus).abs().max_element() < 24.) {
            return cover.mapping;
        }
        let corner = focus.round() - Vec2::splat(SPAN * 0.5);
        // Publish the new texture and its coordinate transform together.
        // Reusing the asset ID can keep a previous GPU image bound after
        // a camera cut, especially when the camera then remains stationary.
        let mut image = blank();
        rasterize(
            image.data.as_mut().expect("allocated contact image"),
            corner,
            &beds,
        );
        cover.image = world.resource_mut::<Assets<Image>>().add(image);
        cover.mapping = if beds.is_empty() {
            Vec3::ZERO
        } else {
            corner.extend(SPAN.recip())
        };
        cover.beds = beds;
        cover.mapping
    })
}

#[test]
fn beds_leave_contact_at_the_frame_and_restore_ground_on_removal() {
    let mut world = World::new();
    world.init_resource::<Assets<Image>>();
    start(&mut world);
    let pixel = |w: &World, offset: Vec2| {
        let at = (Vec2::splat(SPAN * 0.5) + offset) * SCALE;
        w.resource::<Assets<Image>>()
            .get(&w.resource::<Cover>().image)
            .unwrap()
            .data
            .as_ref()
            .unwrap()[at.y as usize * SIZE + at.x as usize]
    };
    let at = Vec2::new(-14., 24.);
    let entity = world
        .spawn((RaisedBed, Transform::from_xyz(at.x, 0., at.y)))
        .id();
    assert_eq!(update(&mut world, at).xy(), at - Vec2::splat(64.));
    assert_eq!(pixel(&world, Vec2::ZERO), 255);
    assert!(pixel(&world, FRAME) > 190);
    assert_eq!(pixel(&world, Vec2::new(2.5, 0.)), 0);
    let initial = world.resource::<Cover>().image.id();
    update(&mut world, at + Vec2::splat(1.));
    assert_eq!(world.resource::<Cover>().image.id(), initial);
    // Recentring the map must leave the same scuffs alongside the long rail.
    let strip = |w: &World, shift: Vec2| -> [u8; 16] {
        std::array::from_fn(|i| pixel(w, Vec2::new(i as f32 / 8. - 1., 1.125) - shift))
    };
    let before = strip(&world, Vec2::ZERO);
    assert!(before.iter().any(|&v| v != before[0]));
    let shift = Vec2::new(28., -12.);
    update(&mut world, at + shift);
    assert_eq!(strip(&world, shift), before);
    update(&mut world, at + Vec2::splat(128.));
    let away = world.resource::<Cover>().image.id();
    assert_ne!(away, initial);
    assert_eq!(pixel(&world, Vec2::ZERO), 0);
    update(&mut world, at);
    assert_eq!(pixel(&world, Vec2::ZERO), 255);
    assert_ne!(world.resource::<Cover>().image.id(), away);
    world.despawn(entity);
    assert_eq!(update(&mut world, at), Vec3::ZERO);
    assert_eq!(pixel(&world, Vec2::ZERO), 0);
}
