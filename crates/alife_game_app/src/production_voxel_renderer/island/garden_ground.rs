//! Local contact map for the soil and instanced grass around live orchard beds.
//! The island elevation grid is coarser than a planter. Keep this independent
//! of river depth, navigation, and the permanent canopy shade.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    diagnostic::FrameCount,
    gltf::GltfMaterialName,
    image::ImageSampler,
    mesh::VertexAttributeValues::{Float32x3, Float32x4},
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

#[derive(Component)]
pub(in crate::production_voxel_renderer) struct RaisedBed;

// 12.5 cm per texel keeps the timber contact narrower than the worn earth.
const SIZE: usize = 1024;
const SPAN: f32 = 128.;
// Outer half-extents of the timber frame in build_island_botanicals.py.
const FRAME: Vec2 = Vec2::new(1.1, 0.755);

#[derive(Resource)]
pub(super) struct Cover {
    pub(super) image: Handle<Image>,
    // World-space lower corner and inverse extent. Zero extent disables sampling.
    pub(super) mapping: Vec3,
    beds: Vec<Vec2>,
    empty: Handle<Image>,
    pending: Option<PendingCover>,
    vines: nursery::Vines,
    margin: Option<Handle<StandardMaterial>>,
}

struct PendingCover {
    image: Handle<Image>,
    mapping: Vec3,
    beds: Vec<Vec2>,
    staged_frame: u32,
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
    // A new island replaces the map and mesh cache. Keep one observer for
    // the world, including all four growth stages of each plant.
    if !world.contains_resource::<Cover>() {
        world.add_observer(dress_garden);
    }
    let image = world.resource_mut::<Assets<Image>>().add(blank());
    world.insert_resource(Cover {
        image: image.clone(),
        mapping: Vec3::ZERO,
        beds: Vec::new(),
        empty: image.clone(),
        pending: None,
        vines: default(),
        margin: None,
    });
    image
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects the scene hierarchy, terrain and asset stores independently"
)]
fn dress_garden(
    ready: On<bevy::scene::SceneInstanceReady>,
    beds: Query<&Transform, With<RaisedBed>>,
    crops: Query<(&ChildOf, &Transform, &Visibility), With<SceneRoot>>,
    children: Query<&Children>,
    parts: Query<(
        &GltfMaterialName,
        &Mesh3d,
        &MeshMaterial3d<StandardMaterial>,
    )>,
    island: Option<Res<IslandAssets>>,
    mut cover: ResMut<Cover>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut commands: Commands,
) {
    let root = ready.entity;
    if let Ok(bed) = beds.get(root) {
        // Take the actual local pivots from the bed. The world can rotate
        // the frame and stagger the three runners independently. Each pivot
        // has four stages, but must cut just one pocket in the soil.
        let roots: Vec<_> = children
            .get(root)
            .into_iter()
            .flatten()
            .filter_map(|&id| {
                let (_, pose, visibility) = crops.get(id).ok()?;
                (*visibility != Visibility::Hidden).then_some(pose.translation)
            })
            .collect();
        for id in children.iter_descendants(root) {
            let Ok((name, mesh, _)) = parts.get(id) else {
                continue;
            };
            if name.0 != "Soil" {
                continue;
            }
            if let Some(soil) = meshes.get(&mesh.0).and_then(|m| plant_pockets(m, &roots)) {
                commands.entity(id).insert(Mesh3d(meshes.add(soil)));
            }
            // Parent the detail to the glTF soil so a scene reload also
            // removes its old border. The soil mesh is in bed-local metres.
            if let Some(margin) = island
                .as_ref()
                .and_then(|a| nursery::bed_margin(bed, FRAME, &a.surface))
            {
                let material = cover.margin.get_or_insert_with(|| {
                    materials.add(StandardMaterial {
                        perceptual_roughness: 0.91,
                        double_sided: true,
                        cull_mode: None,
                        ..default()
                    })
                });
                commands.entity(id).with_child((
                    Name::new("Garden sorrel and spilled loam"),
                    Mesh3d(meshes.add(margin)),
                    MeshMaterial3d(material.clone()),
                    VisibilityRange {
                        start_margin: 0.0..0.0,
                        end_margin: 11.0..19.0,
                        use_aabb: false,
                    },
                    NotShadowCaster,
                    bevy::picking::Pickable::IGNORE,
                ));
            }
            break;
        }
    } else if let Ok((parent, crop, _)) = crops.get(root) {
        let Ok(bed) = beds.get(parent.parent()) else {
            return;
        };
        for id in children.iter_descendants(root) {
            let Ok((name, mesh, material)) = parts.get(id) else {
                continue;
            };
            if name.0 == "Leaf" {
                if let Some(vine) = cover.vines.dress(
                    bed.transform_point(crop.translation),
                    mesh,
                    material,
                    &mut meshes,
                    &mut materials,
                ) {
                    commands.entity(id).insert(vine);
                }
            }
        }
    }
}

// Press a shallow bowl below each runner, retaining the broken clods and
// the original textured furrows between plants. Never edit the shared GLB.
fn plant_pockets(source: &Mesh, roots: &[Vec3]) -> Option<Mesh> {
    let Float32x3(positions) = source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()? else {
        return None;
    };
    let Float32x4(colors) = source.try_attribute(Mesh::ATTRIBUTE_COLOR).ok()? else {
        return None;
    };
    if roots.is_empty() || source.indices().is_none() {
        return None;
    }
    let mut positions = positions.clone();
    let mut colors = colors.clone();
    for (p, c) in positions.iter_mut().zip(&mut colors) {
        let at = Vec2::new(p[0], p[2]);
        for root in roots {
            let d = (at - root.xz()) / Vec2::new(0.175, 0.14);
            let r = d.length_squared();
            if r >= 1. {
                continue;
            }
            let hollow = (1. - r).powi(2);
            let lip = 4. * r * (1. - r);
            p[1] += (root.y - p[1]).clamp(-0.024, 0.006) * hollow + 0.007 * lip;
            c[0] *= 1. - 0.54 * hollow + 0.09 * lip;
            c[1] *= 1. - 0.48 * hollow + 0.05 * lip;
            c[2] *= 1. - 0.38 * hollow;
        }
    }
    let mut mesh = source.clone();
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.compute_smooth_normals();
    if mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
        mesh.generate_tangents().ok()?;
    }
    Some(mesh)
}

fn soil_cover(point: Vec2, bed: Vec2) -> f32 {
    let offset = (point - bed).abs();
    let distance = (offset - FRAME).max(Vec2::ZERO).length();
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
    // Wear is strongest where a gardener can reach in over a long rail.
    // Let the grass close in around the quieter ends and corner posts.
    let access = (1. - (offset.x / FRAME.x).powi(2)).max(0.);
    let width = 0.61 + 0.18 * access + 0.14 * scuff + 0.07 * clumps;
    let loose = (1. - distance / width).max(0.);
    0.16 * packed + 0.84 * loose
}

fn rasterize(bytes: &mut [u8], corner: Vec2, scale: f32, beds: &[Vec2]) {
    for &bed in beds {
        let center = (bed - corner) * scale;
        let reach = (FRAME + Vec2::ONE) * scale;
        let first = (center - reach).floor().max(Vec2::ONE).as_uvec2();
        let last = (center + reach)
            .ceil()
            .min(Vec2::splat((SIZE - 1) as f32))
            .as_uvec2();
        // Keep the edge texels clear for clamp-to-edge samples beyond this window.
        for y in first.y..last.y {
            for x in first.x..last.x {
                let point = corner + Vec2::new(x as f32 + 0.5, y as f32 + 0.5) / scale;
                let cover = soil_cover(point, bed);
                let value = &mut bytes[y as usize * SIZE + x as usize];
                *value = (*value).max((255. * cover).round() as u8);
            }
        }
    }
}

pub(super) fn update(world: &mut World) -> Vec3 {
    let mut beds = world
        .query_filtered::<&Transform, With<RaisedBed>>()
        .iter(world)
        .map(|pose| pose.translation.xz())
        .collect::<Vec<_>>();
    // Spawning crop children and changing their growth stage do not move the frame.
    beds.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    world.resource_scope(|world, mut cover: Mut<Cover>| {
        if beds == cover.beds {
            if cover.pending.is_some() {
                cover.pending = None;
            }
            return cover.mapping;
        }
        if beds.is_empty() {
            cover.pending = None;
            cover.image = cover.empty.clone();
            cover.mapping = Vec3::ZERO;
            cover.beds.clear();
            return cover.mapping;
        }
        let frame = world.resource::<FrameCount>().0;
        // Image events may already have flushed this PostUpdate. Leave one
        // complete extraction between adding the image and rebinding every
        // island chunk and cliff. Never publish a superseded bed layout.
        if let Some(next) = cover.pending.take().filter(|next| next.beds == beds) {
            if frame.wrapping_sub(next.staged_frame) < 2 {
                cover.pending = Some(next);
            } else {
                cover.image = next.image;
                cover.mapping = next.mapping;
                cover.beds = next.beds;
            }
            return cover.mapping;
        }
        // All authored beds fit in 128 m. Expand for wider custom layouts,
        // leaving room for rail scuffs and a clear border on all sides.
        let first = beds[0];
        let lo = beds.iter().copied().fold(first, Vec2::min);
        let hi = beds.iter().copied().fold(first, Vec2::max);
        let span =
            SPAN.max(((hi - lo).max_element() + 6.).ceil() * SIZE as f32 / (SIZE - 2) as f32);
        let corner = ((lo + hi) * 0.5).round() - Vec2::splat(span * 0.5);
        let mut image = blank();
        rasterize(
            image.data.as_mut().expect("allocated contact image"),
            corner,
            SIZE as f32 / span,
            &beds,
        );
        cover.pending = Some(PendingCover {
            image: world.resource_mut::<Assets<Image>>().add(image),
            mapping: corner.extend(span.recip()),
            beds,
            staged_frame: frame,
        });
        cover.mapping
    })
}

#[test]
fn planting_seats_the_runner_without_changing_the_shared_furrows() {
    use bevy::mesh::{Indices, PrimitiveTopology};
    let source = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![[0., 0.212, 0.], [0., 0.206, 0.10], [0.21, 0.201, 0.]],
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, vec![[1.; 4]; 3])
    .with_inserted_indices(Indices::U16(vec![0, 1, 2]));
    let pocket = plant_pockets(&source, &[Vec3::new(0., 0.19, 0.)]).unwrap();
    let Float32x3(p) = pocket.attribute(Mesh::ATTRIBUTE_POSITION).unwrap() else {
        panic!()
    };
    let Float32x3(old) = source.attribute(Mesh::ATTRIBUTE_POSITION).unwrap() else {
        panic!()
    };
    assert!((p[0][1] - 0.19).abs() < 1e-5);
    assert!(p[1][1] > old[1][1]);
    assert_eq!(p[2], old[2]);
    assert_eq!(old[0][1], 0.212);
}

#[test]
fn only_the_latest_bed_layout_is_published_after_extraction() {
    let mut world = World::new();
    world.init_resource::<Assets<Image>>();
    world.insert_resource(FrameCount(u32::MAX - 1));
    let empty = start(&mut world);
    let bed = world.spawn((RaisedBed, Transform::default())).id();
    let pending_id = |w: &World| w.resource::<Cover>().pending.as_ref().unwrap().image.id();
    assert_eq!(update(&mut world), Vec3::ZERO);
    let first = pending_id(&world);
    world.resource_mut::<FrameCount>().0 = u32::MAX;
    assert_eq!(update(&mut world), Vec3::ZERO);
    assert_eq!(pending_id(&world), first);

    // The first texture is old enough to use, but the bed moved before publication.
    world.get_mut::<Transform>(bed).unwrap().translation.x = 12.;
    world.resource_mut::<FrameCount>().0 = 0;
    assert_eq!(update(&mut world), Vec3::ZERO);
    let replacement = pending_id(&world);
    assert_ne!(first, replacement);
    assert_eq!(world.resource::<Cover>().image.id(), empty.id());
    world.resource_mut::<FrameCount>().0 = 2;
    let active = update(&mut world);
    assert_eq!(active.xy(), Vec2::new(-52., -64.));
    assert_eq!(world.resource::<Cover>().image.id(), replacement);

    let other = world
        .spawn((RaisedBed, Transform::from_xyz(8., 0., 0.)))
        .id();
    assert_eq!(update(&mut world), active);
    assert_eq!(world.resource::<Cover>().image.id(), replacement);
    world.despawn(other);
    assert_eq!(update(&mut world), active);
    assert!(world.resource::<Cover>().pending.is_none());
    world.despawn(bed);
    assert_eq!(update(&mut world), Vec3::ZERO);
    assert_eq!(world.resource::<Cover>().image.id(), empty.id());
}

#[test]
fn beds_leave_contact_at_the_frame_and_restore_ground_on_removal() {
    let mut world = World::new();
    world.init_resource::<Assets<Image>>();
    world.init_resource::<FrameCount>();
    start(&mut world);
    let publish = |world: &mut World| {
        update(world);
        world.resource_mut::<FrameCount>().0 += 2;
        update(world)
    };
    let at = Vec2::new(-14., 24.);
    let pixel = |w: &World, offset: Vec2| {
        let map = w.resource::<Cover>().mapping;
        let at = (at + offset - map.xy()) * (map.z * SIZE as f32);
        w.resource::<Assets<Image>>()
            .get(&w.resource::<Cover>().image)
            .unwrap()
            .data
            .as_ref()
            .unwrap()[at.y as usize * SIZE + at.x as usize]
    };
    let entity = world
        .spawn((RaisedBed, Transform::from_xyz(at.x, 0., at.y)))
        .id();
    assert_eq!(publish(&mut world).xy(), at - Vec2::splat(64.));
    assert_eq!(pixel(&world, Vec2::ZERO), 255);
    assert!(pixel(&world, FRAME) > 190);
    assert_eq!(pixel(&world, Vec2::new(2.5, 0.)), 0);
    let initial = world.resource::<Cover>().image.id();
    update(&mut world);
    assert_eq!(world.resource::<Cover>().image.id(), initial);
    // A second bed within the authored span must leave the same scuffs.
    let strip = |w: &World| -> [u8; 16] {
        std::array::from_fn(|i| pixel(w, Vec2::new(i as f32 / 8. - 1., 1.125)))
    };
    let before = strip(&world);
    assert!(before.iter().any(|&v| v != before[0]));
    let other = world
        .spawn((RaisedBed, Transform::from_xyz(at.x + 24., 0., at.y - 105.)))
        .id();
    publish(&mut world);
    assert_eq!(strip(&world), before);
    assert_eq!(pixel(&world, Vec2::new(24., -105.)), 255);
    world.get_mut::<Transform>(other).unwrap().translation.x += 160.;
    publish(&mut world);
    assert_eq!(pixel(&world, Vec2::ZERO), 255);
    assert_eq!(pixel(&world, Vec2::new(184., -105.)), 255);
    assert_eq!(pixel(&world, Vec2::new(24., -105.)), 0);
    world.despawn(other);
    world.despawn(entity);
    assert_eq!(update(&mut world), Vec3::ZERO);
    assert_eq!(pixel(&world, Vec2::ZERO), 0);
}
