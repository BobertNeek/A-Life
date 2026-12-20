//! One-time finishing of the authored stonework, in its own local metres.
use super::*;
use bevy::{
    gltf::GltfMaterialName,
    mesh::VertexAttributeValues::{Float32x2, Float32x3, Float32x4},
};

#[allow(clippy::too_many_arguments)]
pub(super) fn dress(
    ready: On<bevy::world_serialization::WorldInstanceReady>,
    roots: Query<(&Name, &Transform)>,
    children: Query<&Children>,
    parts: Query<(&Mesh3d, &GltfMaterialName)>,
    island: Res<IslandAssets>,
    river: Option<Res<water_surface::BakedWater>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut commands: Commands,
) {
    let Ok((name, pose)) = roots.get(ready.entity) else { return };
    let ford = name.as_str() == "stepping_stones";
    for id in children.iter_descendants(ready.entity) {
        let Ok((handle, mat)) = parts.get(id) else { continue };
        let Some(source) = meshes.get(&handle.0) else { continue };
        let finished = match (ford, mat.0.as_str()) {
            (false, "Carving") => tree_relief(source),
            (false, "Granite" | "Moss") => arch(source),
            (true, "RiverShingle" | "Granite") => flagstone(source, pose, &island.surface, river.as_deref()),
            _ => None,
        };
        if let Some(m) = finished {
            commands.entity(id).insert(Mesh3d(meshes.add(m)));
        }
    }
}

fn flagstone(
    source: &Mesh,
    pose: &Transform,
    surface: &alife_world::TerrainSurface,
    river: Option<&water_surface::BakedWater>,
) -> Option<Mesh> {
    let (Float32x3(pts), Float32x4(cols)) =
        (source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()?, source.try_attribute(Mesh::ATTRIBUTE_COLOR).ok()?)
    else {
        return None;
    };
    let (mut pts, mut cols) = (pts.clone(), cols.clone());
    for (pt, col) in pts.iter_mut().zip(&mut cols) {
        let at = pose.transform_point(Vec3::from_array(*pt));
        if pt[1] < 0.13 {
            if let Some(y) = surface.bed_height(at.x, at.z) {
                let base = (1. - pt[1] / 0.13).clamp(0., 1.);
                pt[1] -= (at.y - y + 0.018).max(0.) * base * base / pose.scale.y;
            }
        }
        let water = river.map_or(f32::NEG_INFINITY, |w| w.height(at.xz()));
        let stain = (at.x * 5.8 + at.z * 3.1).sin() * (at.z * 7.3 - at.x * 2.6).sin();
        let wet = ((water + 0.085 + stain * 0.036 - at.y) / 0.11).clamp(0., 1.);
        let rim = (1. - pt[1] / 0.31).clamp(0., 1.);
        let tint =
            Vec3::new(1.13, 1.08, 0.96).lerp(Vec3::new(0.49, 0.62, 0.55), wet.max(rim * 0.8)) * (0.95 + 0.12 * stain);
        *col = (Vec4::from_array(*col).truncate() * tint).extend(col[3]).to_array();
    }
    let mut mesh = source.clone();
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, pts);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, cols);
    if let Some(Float32x2(uv)) = mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0) {
        let shift = (pose.translation.xz() * 0.41).fract();
        for t in uv {
            *t = (Vec2::from_array(*t) + shift).to_array();
        }
    }
    Some(mesh)
}

fn arch(source: &Mesh) -> Option<Mesh> {
    let (Float32x3(pts), Float32x3(norms), Float32x2(uv), Float32x4(cols)) = (
        source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()?,
        source.try_attribute(Mesh::ATTRIBUTE_NORMAL).ok()?,
        source.try_attribute(Mesh::ATTRIBUTE_UV_0).ok()?,
        source.try_attribute(Mesh::ATTRIBUTE_COLOR).ok()?,
    ) else {
        return None;
    };
    let (mut pts, mut uv, mut cols) = (pts.clone(), uv.clone(), cols.clone());
    let step = std::f32::consts::PI / 11.;
    for (i, p) in pts.iter_mut().enumerate() {
        let [x, y, z] = *p;
        if y < 1.52 {
            continue;
        }
        let depth = (z - 0.005).abs();
        if (depth - 0.41).abs() < 0.0001 {
            let lift = if y > 3.5 { 0.12 } else { 0. };
            let v = Vec2::new(x, y - 1.52 - lift);
            let angle = (v.y.atan2(v.x) / step).round() * step;
            let rad = if v.length() < 1.6 { 1.25 } else { 1.96 };
            (p[0], p[1]) = (rad * angle.cos(), 1.52 + lift + rad * angle.sin());
            let [nx, ny, nz] = norms[i];
            if nz.abs() < 0.05 {
                uv[i] = [ny * p[0] - nx * p[1], z];
            }
        }
        let shade = 0.69 + 0.41 * ((depth - 0.41) / 0.06).clamp(0., 1.);
        let tint = if x.abs() < 0.25 && y > 2.8 && z > 0.44 { Vec3::new(0.64, 0.71, 0.76) } else { Vec3::ONE };
        cols[i] = (Vec4::from_array(cols[i]).truncate() * tint * shade).extend(1.).to_array();
    }
    let mut mesh = source.clone();
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, pts);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, cols);
    if mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
        mesh.generate_tangents().ok()?;
    }
    Some(mesh)
}

fn tree_relief(source: &Mesh) -> Option<Mesh> {
    let (Float32x3(pts), Float32x2(uv)) =
        (source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()?, source.try_attribute(Mesh::ATTRIBUTE_UV_0).ok()?)
    else {
        return None;
    };
    let (mut pts, mut uv, mut cols) = (pts.clone(), uv.clone(), Vec::with_capacity(pts.len()));
    for p in &mut pts {
        let ridge = ((p[2] - 0.461) / 0.062).clamp(0., 1.);
        p[2] -= 0.013;
        cols.push([0.39 + 0.54 * ridge, 0.19 + 0.44 * ridge, 0.054 + 0.18 * ridge, 1.]);
    }
    let mut mesh = source.clone();
    let indices = mesh.indices_mut()?;
    let mut leaf = |a: Vec2, b: Vec2, w: f32| {
        let (side, mid, first) = ((b - a).normalize().perp() * w, a.lerp(b, 0.47), pts.len() as u32);
        for pt in [a, mid - side, b, mid + side] {
            pts.push(pt.extend(0.468).to_array());
            uv.push((pt * 2.).to_array());
            cols.push([0.47, 0.25, 0.058, 1.]);
        }
        pts.push(mid.extend(0.497).to_array());
        uv.push((mid * 2.).to_array());
        cols.push([1., 0.78, 0.31, 1.]);
        for i in 0..4 {
            indices.extend([first + i, first + (i + 1) % 4, first + 4]);
        }
    };
    leaf(Vec2::new(0., 3.39), Vec2::new(0., 3.514), 0.048);
    for s in [-1., 1.] {
        for (ax, ay, bx, by, w) in [
            (0.112, 3.33, 0.19, 3.434, 0.04),
            (0.168, 3.195, 0.119, 3.271, 0.029),
            (0.093, 3.076, 0.167, 3.03, 0.028),
            (0., 2.89, 0.124, 2.83, 0.021),
        ] {
            leaf(Vec2::new(s * ax, ay), Vec2::new(s * bx, by), w);
        }
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, pts);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, cols);
    mesh.compute_smooth_normals();
    if mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
        mesh.generate_tangents().ok()?;
    }
    Some(mesh)
}
