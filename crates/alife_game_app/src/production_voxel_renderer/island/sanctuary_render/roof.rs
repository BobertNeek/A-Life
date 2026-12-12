//! Finish the pavilion's existing timber and close-range thatch once, before extraction.
use super::*;
use bevy::{
    camera::visibility::VisibilityRange,
    mesh::{
        Indices,
        VertexAttributeValues::{Float32x2, Float32x3, Float32x4},
    },
};
use foliage::scatter;

// build_sanctuary_props.beam uses the same half of the timber map on every
// face, even the narrow chamfers. Unroll the eight sides in metres so knots
// keep their shape around the corners. Leave both planar end caps intact.
pub(super) fn grain(source: &Mesh) -> Option<Mesh> {
    let Float32x3(points) = source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()? else {
        return None;
    };
    let mut mesh = source.clone();
    let Float32x2(uv) = mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0)? else {
        return None;
    };
    const BEAM: usize = 8 * 4 + 2 * 8;
    if points.len() != uv.len() || !points.len().is_multiple_of(BEAM) {
        return None;
    }
    for (i, (p, map)) in points
        .chunks_exact(BEAM)
        .zip(uv.chunks_exact_mut(BEAM))
        .enumerate()
    {
        let seed = i as u32 * 3;
        let mut u = scatter(seed);
        let v = scatter(seed + 1);
        let scale = 1.03 + 0.28 * scatter(seed + 2);
        for k in (0..32).step_by(4) {
            let origin = Vec3::from_array(p[k]);
            let end = u + origin.distance(Vec3::from_array(p[k + 1])) * scale;
            let top = v - origin.distance(Vec3::from_array(p[k + 3])) * scale;
            map[k..k + 4].copy_from_slice(&[[u, v], [end, v], [end, top], [u, top]]);
            u = end;
        }
    }
    Some(mesh)
}

// Queued immediately after craft::dress creates its render-only child.
// The uploaded mesh, material, visibility range and shadow budget stay the same.
pub(super) fn finish_reeds(roof: EntityWorldMut) {
    let Some(children) = roof.get::<Children>() else {
        return;
    };
    let Some(id) = children.into_iter().find_map(|&child| {
        roof.world().get::<VisibilityRange>(child)?;
        Some(roof.world().get::<Mesh3d>(child)?.0.id())
    }) else {
        return;
    };
    let mut meshes = roof.into_world_mut().resource_mut::<Assets<Mesh>>();
    let Some(mesh) = meshes.get_mut(id) else {
        return;
    };
    // Only the leading 3x3 reed strips use this quad pattern. Stop before
    // the willow poles, mobiles, textiles and firewood in the same batch.
    let Ok(Indices::U32(indices)) = mesh.try_indices() else {
        return;
    };
    let reeds = indices
        .chunks_exact(24)
        .enumerate()
        .take_while(|(i, strip)| {
            let start = *i as u32 * 9;
            strip[0] == start && strip[1] == start + 3 && strip[20] == start + 8
        })
        .count();
    let Ok(attributes) = mesh.try_attributes_mut() else {
        return;
    };
    let (mut positions, mut colors) = (None, None);
    for (key, values) in attributes {
        if key.id == Mesh::ATTRIBUTE_POSITION.id {
            positions = Some(values);
        } else if key.id == Mesh::ATTRIBUTE_COLOR.id {
            colors = Some(values);
        }
    }
    let (Some(Float32x3(points)), Some(Float32x4(colors))) = (positions, colors) else {
        return;
    };
    for (p, c) in points
        .chunks_exact_mut(9)
        .zip(colors.chunks_exact_mut(9))
        .take(reeds)
    {
        let shoulder = Vec3::from_array(p[4]);
        let tip = Vec3::from_array(p[7]);
        let across = (Vec3::from_array(p[5]) - Vec3::from_array(p[3])).normalize_or_zero();
        // Neighbouring stalks were cut and cured together. Group by position
        // across the course so a sheaf can straddle two authored roof panels.
        let warp = 0.06 * (shoulder.x * 4.5 + shoulder.z * 4.9).sin();
        let at = shoulder + Vec3::new(warp, 0., warp) + Vec3::splat(5.);
        let cell = (at * Vec3::new(3.73, 2., 4.13)).as_uvec3();
        let seed = 3 * (cell.x + 64 * cell.z + 4096 * cell.y);
        let dry = scatter(seed);
        let tint = Vec3::new(0.48, 0.38, 0.29).lerp(Vec3::new(0.99, 0.96, 0.92), dry);
        let lean = across * (scatter(seed + 1) - 0.5) * 0.046;
        let cut = (shoulder - tip) * (0.04 + 0.39 * scatter(seed + 2));
        // Pin the roots and translate whole cross-sections, preserving each
        // fine straw's raised midrib. The course above shades the buried ends.
        for i in 0..9 {
            let (offset, light) = match i / 3 {
                0 => (Vec3::ZERO, 0.59),
                1 => (lean * 0.68, 1.),
                _ => (lean + cut, 0.79),
            };
            p[i] = (Vec3::from_array(p[i]) + offset).to_array();
            c[i] = (Vec4::from_array(c[i]).truncate() * tint * light)
                .extend(c[i][3])
                .to_array();
        }
    }
}
