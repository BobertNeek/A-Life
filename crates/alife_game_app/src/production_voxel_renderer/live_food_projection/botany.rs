//! Sculpt the shared island harvest meshes once as they load, keeping UVs/materials/batches.
use bevy::{asset::AssetPath, mesh::VertexAttributeValues, prelude::*, render::render_resource::TextureFormat};

#[derive(Clone, Copy)]
enum Part {
    Pear,
    Peach,
    Fig,
    Berry,
    Melon,
    BedMelon,
    Leaf,
    Blossom,
}

fn part(path: &AssetPath<'_>) -> Option<Part> {
    let file = path.path().strip_prefix("landscape/island-v2/props").ok()?;
    let primitive = path.label()?.strip_suffix("/Primitive0")?;
    match (file.to_str()?, primitive) {
        ("lantern_pear.glb", "Mesh0") => Some(Part::Pear),
        ("golden_peach.glb", "Mesh0") => Some(Part::Peach),
        ("sun_fig.glb", "Mesh0") => Some(Part::Fig),
        ("sunberry_cluster.glb", "Mesh0") => Some(Part::Berry),
        ("honey_melon.glb", "Mesh0") => Some(Part::Melon),
        ("crop_ripe.glb", "Mesh3") => Some(Part::BedMelon),
        ("lantern_pear.glb" | "golden_peach.glb" | "sun_fig.glb" | "sunberry_bush.glb", "Mesh2")
        | ("sunberry_cluster.glb", "Mesh1")
        | ("crop_sprout.glb" | "crop_bloom.glb" | "crop_ripe.glb" | "honey_melon_vine.glb", "Mesh0") => {
            Some(Part::Leaf)
        }
        ("crop_bloom.glb" | "crop_ripe.glb" | "honey_melon_vine.glb", "Mesh1") => Some(Part::Blossom),
        _ => None,
    }
}

#[derive(bevy::ecs::system::SystemParam)]
pub(in crate::production_voxel_renderer) struct HarvestAssets<'w, 's> {
    meshes: MessageReader<'w, 's, AssetEvent<Mesh>>,
    images: MessageReader<'w, 's, AssetEvent<Image>>,
}

impl HarvestAssets<'_, '_> {
    pub(super) fn finish_loaded(&mut self, server: &AssetServer, commands: &mut Commands) {
        for event in self.meshes.read() {
            let AssetEvent::Added { id } = *event else { continue };
            let Some(part) = server.get_path(id).as_ref().and_then(part) else { continue };
            commands.queue(move |world: &mut World| {
                if let Some(mut mesh) = world.resource_mut::<Assets<Mesh>>().get_mut(id) {
                    finish(&mut mesh, part);
                }
            });
        }
        for event in self.images.read() {
            let AssetEvent::Added { id } = *event else { continue };
            let Some(file) = server
                .get_path(id)
                .and_then(|p| p.path().strip_prefix("landscape/island-v2/materials").ok().map(|f| f.to_path_buf()))
            else {
                continue;
            };
            let finish_image: fn(&mut Image) = match file.to_str() {
                Some("orchardpear-glow.png") => pear_glow,
                Some("orchardpear-orm.png") => |image| skin_roughness(image, 1.28),
                Some("berry-orm.png") => |image| skin_roughness(image, 1.),
                _ => continue,
            };
            commands.queue(move |world: &mut World| {
                if let Some(mut image) = world.resource_mut::<Assets<Image>>().get_mut(id) {
                    finish_image(&mut image);
                }
            });
        }
    }
}

fn skin_roughness(image: &mut Image, multiplier: f32) {
    let desc = &image.texture_descriptor;
    if desc.format != TextureFormat::Rgba8Unorm || desc.mip_level_count != 1 {
        return;
    }
    let (stride, height) = (4 * desc.size.width as usize, desc.size.height as usize);
    let Some(bytes) = image.data.as_mut().filter(|b| stride > 0 && b.len() == stride * height) else { return };
    let extra = 0.68 * 255. / multiplier - 82.;
    for (y, row) in bytes.chunks_exact_mut(stride).enumerate() {
        let v = (y as f32 + 0.5) / height as f32;
        let t = ((v - 0.22) * 2.).clamp(0., 1.).max(1. - 12. * v);
        let bloom = (extra * t * t * (3. - 2. * t)).round() as u8;
        for texel in row.as_chunks_mut::<4>().0 {
            texel[1] = texel[1].saturating_add(bloom);
        }
    }
}

fn pear_glow(image: &mut Image) {
    let desc = &image.texture_descriptor;
    if desc.format != TextureFormat::Rgba8UnormSrgb || desc.mip_level_count != 1 {
        return;
    }
    let (width, height) = (desc.size.width as usize, desc.size.height as usize);
    let Some(bytes) = image.data.as_mut().filter(|b| b.len() == width * height * 4) else { return };
    for x in 0..width {
        let a = std::f32::consts::TAU * (x as f32 + 0.5) / width as f32;
        let (s, c) = a.sin_cos();
        let cheek = 0.5 + 0.38 * c - 0.24 * s + 0.05 * (7. * a).sin();
        for y in 0..height {
            let i = 4 * (y * width + x);
            let v = (y as f32 + 0.5) / height as f32;
            let heat = (0.45 + 0.56 * (4. * v * (1. - v)).sqrt()) * (0.84 + 0.23 * cheek);
            let blush = (1.1 - v - 0.53 * cheek).clamp(0., 1.);
            bytes[i] = (f32::from(bytes[i]) * heat) as u8;
            bytes[i + 1] = (f32::from(bytes[i + 1]) * heat * (1. - 0.65 * blush)) as u8;
            bytes[i + 2] = (f32::from(bytes[i + 2]) * heat * (1. - 0.46 * blush)) as u8;
        }
    }
}

fn finish(mesh: &mut Mesh, part: Part) {
    use VertexAttributeValues::{Float32x2, Float32x3, Float32x4};
    let (Some(Float32x3(pts)), Some(Float32x2(uv)), Some(Float32x4(cols)), Some(Float32x3(norms))) = (
        mesh.attribute(Mesh::ATTRIBUTE_POSITION),
        mesh.attribute(Mesh::ATTRIBUTE_UV_0),
        mesh.attribute(Mesh::ATTRIBUTE_COLOR),
        mesh.attribute(Mesh::ATTRIBUTE_NORMAL),
    ) else {
        return;
    };
    if mesh.indices().is_none() || mesh.primitive_topology() != bevy::mesh::PrimitiveTopology::TriangleList {
        return;
    }
    let (mut points, mut colors, original) = (pts.clone(), cols.clone(), norms.clone());
    for ((p, color), &tex) in points.iter_mut().zip(&mut colors).zip(uv) {
        let (pos, tint) = shape(part, Vec3::from_array(*p), tex);
        *p = pos.to_array();
        *color = (Vec4::from_array(*color) * tint.extend(1.)).to_array();
    }
    let mut seams = Vec::new();
    if matches!(part, Part::Pear | Part::Berry) {
        let ends = |u: f32| (0..uv.len()).filter(move |&i| uv[i][0] == u);
        for (a, b) in ends(0.).zip(ends(1.)) {
            if uv[a][1] == uv[b][1] && points[a] == points[b] {
                seams.push((a, b));
            }
        }
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, points);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.compute_area_weighted_normals();
    if let Some(Float32x3(normals)) = mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL) {
        for (n, authored) in normals.iter_mut().zip(original) {
            let (base, face) = (Vec3::from_array(authored), Vec3::from_array(*n));
            *n = if base.dot(face) > 0. { base.lerp(face, 0.55).normalize_or(base).to_array() } else { authored };
        }
        for &(a, b) in &seams {
            let left = Vec3::from_array(normals[a]);
            normals[a] = (left + Vec3::from_array(normals[b])).normalize_or(left).to_array();
            normals[b] = normals[a];
        }
    }
    if mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) && mesh.generate_tangents().is_ok() {
        if let Some(Float32x4(tangents)) = mesh.attribute_mut(Mesh::ATTRIBUTE_TANGENT) {
            for (a, b) in seams {
                let (l, r) = (Vec4::from_array(tangents[a]), Vec4::from_array(tangents[b]));
                if l.w == r.w {
                    tangents[a] = (l.truncate() + r.truncate()).normalize_or(l.truncate()).extend(l.w).to_array();
                    tangents[b] = tangents[a];
                }
            }
        }
    }
}

fn shape(part: Part, mut p: Vec3, [u, v]: [f32; 2]) -> (Vec3, Vec3) {
    let swell = (p.x * 17. + p.z * 11. + p.y * 4.).sin();
    let fleck = (p.x * 68. - p.z * 39. + p.y * 54.).sin();
    let tint = match part {
        Part::Pear | Part::Peach | Part::Fig => {
            let h = (p.y
                / match part {
                    Part::Pear => 0.345,
                    Part::Peach => 0.26,
                    _ => 0.24,
                })
            .clamp(0., 1.);
            let body = 4. * h * (1. - h);
            p.x += body * (0.008 * swell + 0.012 * (h - 0.55));
            p.z *= 1. + body * (0.055 * swell + 0.015 * fleck);
            p.y += 0.006 * body * swell;
            let blush = (0.95 * h + 0.36 * swell + 0.09 * fleck - 0.18).clamp(0., 1.);
            let cheek = match part {
                Part::Fig => Vec3::new(1.25, 0.64, 1.09),
                Part::Peach => Vec3::new(1.13, 0.29, 0.51),
                _ => Vec3::new(1.23, 0.14, 0.24),
            };
            Vec3::new(1.12, 1.24, 0.89).lerp(cheek, blush) * (0.49 + 0.57 * (h * 3.1).min(1.) + 0.065 * fleck)
        }
        Part::Melon | Part::BedMelon => {
            let height = match part {
                Part::Melon => 0.4,
                _ if p.x < 0. => 0.17544,
                _ => 0.204,
            };
            let h = (p.y / height).clamp(0., 1.);
            let body = 4. * h * (1. - h);
            let a = u * std::f32::consts::TAU;
            let groove = (10. * a + 0.48 * swell).cos();
            let relief = body * height * (0.020 * swell - 0.030 * groove);
            p.x += relief * a.cos();
            p.z -= relief * a.sin();
            p.y += height * body * (0.026 * swell - 0.021 * groove);
            Vec3::new(0.39, 0.51, 0.35)
                .lerp(Vec3::new(1.16, 0.91, 0.63), (h + 0.18 * swell + 0.07 * fleck).clamp(0., 1.))
                * (1. - 0.18 * groove * body)
        }
        Part::Berry => {
            p.x += 0.003 * swell;
            p.z += 0.002 * fleck;
            Vec3::new(1.12 + 0.26 * swell, 0.93 + 0.21 * fleck, 0.94 - 0.31 * swell)
        }
        Part::Leaf if v > 0. => {
            p.y += 4. * v * (1. - v) * (0.015 * swell + (2. * u - 1.) * (0.008 * fleck + 0.006 * swell));
            Vec3::new(0.38, 0.65, 0.92)
                .lerp(Vec3::new(1.17, 1.17, 0.63), (0.78 - 0.57 * v + 0.23 * swell + 0.08 * fleck).clamp(0., 1.))
        }
        Part::Leaf => Vec3::ONE,
        Part::Blossom => {
            let t = 1. - v;
            p.y += t * (0.011 + 0.010 * swell + 0.006 * fleck + 0.005 * (2. * u - 1.).abs());
            Vec3::new(0.68, 0.19, 0.14).lerp(Vec3::new(1.06, 1.21, 1.26), t)
        }
    };
    (p, tint)
}
