//! Local contact map for the soil and instanced grass around live orchard beds.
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

const SIZE: usize = 1024;
const SPAN: f32 = 128.;
const FRAME: Vec2 = Vec2::new(1.1, 0.755);

#[derive(Resource)]
pub(super) struct Cover {
    pub(super) image: Handle<Image>,
    pub(super) mapping: Vec3,
    beds: Vec<Vec2>,
    empty: Handle<Image>,
    pending: Option<(Handle<Image>, Vec3, Vec<Vec2>, u32)>,
    vines: nursery::Vines,
    margin: Option<Handle<StandardMaterial>>,
}

fn blank() -> Image {
    let mut img = Image::new_fill(
        Extent3d { width: SIZE as u32, height: SIZE as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        &[0],
        TextureFormat::R8Unorm,
        RenderAssetUsages::default(),
    );
    img.sampler = ImageSampler::linear();
    img
}

pub(super) fn start(world: &mut World) -> Handle<Image> {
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

#[allow(clippy::too_many_arguments)]
fn dress_garden(
    ready: On<bevy::world_serialization::WorldInstanceReady>,
    beds: Query<&Transform, With<RaisedBed>>,
    crops: Query<(&ChildOf, &Transform, &Visibility), With<WorldAssetRoot>>,
    children: Query<&Children>,
    parts: Query<(&GltfMaterialName, &Mesh3d, &MeshMaterial3d<StandardMaterial>)>,
    island: Option<Res<IslandAssets>>,
    mut cover: ResMut<Cover>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut commands: Commands,
) {
    let root = ready.entity;
    if let Ok(bed) = beds.get(root) {
        let roots: Vec<_> = children
            .get(root)
            .into_iter()
            .flatten()
            .filter_map(|&id| {
                let (_, pose, vis) = crops.get(id).ok()?;
                (*vis != Visibility::Hidden).then_some(pose.translation)
            })
            .collect();
        for id in children.iter_descendants(root) {
            let Ok((name, mesh, _)) = parts.get(id) else { continue };
            if name.0 != "Soil" {
                continue;
            }
            if let Some(soil) = meshes.get(&mesh.0).and_then(|m| plant_pockets(m, &roots)) {
                commands.entity(id).insert(Mesh3d(meshes.add(soil)));
            }
            if let Some(margin) = island.as_ref().and_then(|a| nursery::bed_margin(bed, FRAME, &a.surface)) {
                let mat = cover.margin.get_or_insert_with(|| {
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
                    MeshMaterial3d(mat.clone()),
                    VisibilityRange { start_margin: 0.0..0.0, end_margin: 11.0..19.0, use_aabb: false },
                    NotShadowCaster,
                    bevy::picking::Pickable::IGNORE,
                ));
            }
            break;
        }
    } else if let Ok((parent, crop, _)) = crops.get(root) {
        let Ok(bed) = beds.get(parent.parent()) else { return };
        for id in children.iter_descendants(root) {
            if let Ok((name, mesh, mat)) = parts.get(id) {
                if name.0 == "Leaf" {
                    if let Some(vine) =
                        cover.vines.dress(bed.transform_point(crop.translation), mesh, mat, &mut meshes, &mut materials)
                    {
                        commands.entity(id).insert(vine);
                    }
                }
            }
        }
    }
}

fn plant_pockets(source: &Mesh, roots: &[Vec3]) -> Option<Mesh> {
    let Float32x3(positions) = source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()? else { return None };
    let Float32x4(colors) = source.try_attribute(Mesh::ATTRIBUTE_COLOR).ok()? else { return None };
    if roots.is_empty() || source.indices().is_none() {
        return None;
    }
    let (mut pos, mut col) = (positions.clone(), colors.clone());
    for (p, c) in pos.iter_mut().zip(&mut col) {
        let at = Vec2::new(p[0], p[2]);
        for root in roots {
            let r = ((at - root.xz()) / Vec2::new(0.175, 0.14)).length_squared();
            if r >= 1. {
                continue;
            }
            let (hollow, lip) = ((1. - r).powi(2), 4. * r * (1. - r));
            p[1] += (root.y - p[1]).clamp(-0.024, 0.006) * hollow + 0.007 * lip;
            c[0] *= 1. - 0.54 * hollow + 0.09 * lip;
            c[1] *= 1. - 0.48 * hollow + 0.05 * lip;
            c[2] *= 1. - 0.38 * hollow;
        }
    }
    let mut mesh = source.clone();
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, col);
    mesh.compute_smooth_normals();
    if mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
        mesh.generate_tangents().ok()?;
    }
    Some(mesh)
}

fn soil_cover(point: Vec2, bed: Vec2) -> f32 {
    let offset = (point - bed).abs();
    let d = (offset - FRAME).max(Vec2::ZERO).length();
    if d == 0. {
        return 1.;
    }
    if d >= 1. {
        return 0.;
    }
    let packed = (1. - d / 0.22).max(0.);
    let warp = point.dot(Vec2::new(-3.7, 5.2)).sin();
    let scuff = (point.dot(Vec2::new(5.1, 3.4)) + 1.6 * warp).sin();
    let clumps = (point.dot(Vec2::new(11.3, -14.7)) + 0.8 * scuff).sin();
    let access = (1. - (offset.x / FRAME.x).powi(2)).max(0.);
    let width = 0.61 + 0.18 * access + 0.14 * scuff + 0.07 * clumps;
    0.16 * packed + 0.84 * (1. - d / width).max(0.)
}

fn rasterize(bytes: &mut [u8], corner: Vec2, scale: f32, beds: &[Vec2]) {
    for &bed in beds {
        let (center, reach) = ((bed - corner) * scale, (FRAME + Vec2::ONE) * scale);
        let first = (center - reach).floor().max(Vec2::ONE).as_uvec2();
        let last = (center + reach).ceil().min(Vec2::splat((SIZE - 1) as f32)).as_uvec2();
        for y in first.y..last.y {
            for x in first.x..last.x {
                let pt = corner + Vec2::new(x as f32 + 0.5, y as f32 + 0.5) / scale;
                let v = &mut bytes[y as usize * SIZE + x as usize];
                *v = (*v).max((255. * soil_cover(pt, bed)).round() as u8);
            }
        }
    }
}

pub(super) fn update(world: &mut World) -> Vec3 {
    let mut beds: Vec<_> =
        world.query_filtered::<&Transform, With<RaisedBed>>().iter(world).map(|p| p.translation.xz()).collect();
    beds.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    world.resource_scope(|world, mut cover: Mut<Cover>| {
        if beds == cover.beds {
            cover.pending = None;
            return cover.mapping;
        }
        if beds.is_empty() {
            (cover.pending, cover.image, cover.mapping) = (None, cover.empty.clone(), Vec3::ZERO);
            cover.beds.clear();
            return cover.mapping;
        }
        let frame = world.resource::<FrameCount>().0;
        if let Some((img, mapping, b, staged)) = cover.pending.take().filter(|(_, _, b, _)| *b == beds) {
            if frame.wrapping_sub(staged) < 2 {
                cover.pending = Some((img, mapping, b, staged));
            } else {
                (cover.image, cover.mapping, cover.beds) = (img, mapping, b);
            }
            return cover.mapping;
        }
        let (lo, hi) = (beds.iter().copied().fold(beds[0], Vec2::min), beds.iter().copied().fold(beds[0], Vec2::max));
        let span = SPAN.max(((hi - lo).max_element() + 6.).ceil() * SIZE as f32 / (SIZE - 2) as f32);
        let corner = ((lo + hi) * 0.5).round() - Vec2::splat(span * 0.5);
        let mut image = blank();
        rasterize(image.data.as_mut().expect("allocated contact image"), corner, SIZE as f32 / span, &beds);
        cover.pending =
            Some((world.resource_mut::<Assets<Image>>().add(image), corner.extend(span.recip()), beds, frame));
        cover.mapping
    })
}

#[test]
fn garden_pockets_bed_layout_staging_and_removal_restore_ground() {
    use bevy::mesh::{Indices, PrimitiveTopology};
    let src = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0., 0.212, 0.], [0., 0.206, 0.10], [0.21, 0.201, 0.]])
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, vec![[1.; 4]; 3])
        .with_inserted_indices(Indices::U16(vec![0, 1, 2]));
    let pocket = plant_pockets(&src, &[Vec3::new(0., 0.19, 0.)]).unwrap();
    let (Float32x3(p), Float32x3(old)) =
        (pocket.attribute(Mesh::ATTRIBUTE_POSITION).unwrap(), src.attribute(Mesh::ATTRIBUTE_POSITION).unwrap())
    else {
        panic!()
    };
    assert!((p[0][1] - 0.19).abs() < 1e-5 && p[1][1] > old[1][1] && p[2] == old[2] && old[0][1] == 0.212);

    let mut world = World::new();
    world.init_resource::<Assets<Image>>();
    world.insert_resource(FrameCount(u32::MAX - 1));
    let empty = start(&mut world);
    let bed = world.spawn((RaisedBed, Transform::default())).id();
    let pend = |w: &World| w.resource::<Cover>().pending.as_ref().unwrap().0.id();
    assert_eq!(update(&mut world), Vec3::ZERO);
    let first = pend(&world);
    world.resource_mut::<FrameCount>().0 = u32::MAX;
    assert!(update(&mut world) == Vec3::ZERO && pend(&world) == first);
    world.get_mut::<Transform>(bed).unwrap().translation.x = 12.;
    world.resource_mut::<FrameCount>().0 = 0;
    assert_eq!(update(&mut world), Vec3::ZERO);
    let repl = pend(&world);
    assert!(repl != first && world.resource::<Cover>().image.id() == empty.id());
    world.resource_mut::<FrameCount>().0 = 2;
    let active = update(&mut world);
    assert!(active.xy() == Vec2::new(-52., -64.) && world.resource::<Cover>().image.id() == repl);
    world.despawn(bed);
    assert!(update(&mut world) == Vec3::ZERO && world.resource::<Cover>().image.id() == empty.id());

    let publish = |w: &mut World| {
        update(w);
        w.resource_mut::<FrameCount>().0 += 2;
        update(w)
    };
    let at = Vec2::new(-14., 24.);
    let pixel = |w: &World, off: Vec2| {
        let map = w.resource::<Cover>().mapping;
        let pt = (at + off - map.xy()) * (map.z * SIZE as f32);
        w.resource::<Assets<Image>>().get(&w.resource::<Cover>().image).unwrap().data.as_ref().unwrap()
            [pt.y as usize * SIZE + pt.x as usize]
    };
    let e = world.spawn((RaisedBed, Transform::from_xyz(at.x, 0., at.y))).id();
    assert!(
        publish(&mut world).xy() == at - Vec2::splat(64.)
            && pixel(&world, Vec2::ZERO) == 255
            && pixel(&world, FRAME) > 190
            && pixel(&world, Vec2::new(2.5, 0.)) == 0
    );
    let other = world.spawn((RaisedBed, Transform::from_xyz(at.x + 24., 0., at.y - 105.))).id();
    publish(&mut world);
    assert_eq!(pixel(&world, Vec2::new(24., -105.)), 255);
    world.despawn(other);
    world.despawn(e);
    assert!(update(&mut world) == Vec3::ZERO && pixel(&world, Vec2::ZERO) == 0);
}
