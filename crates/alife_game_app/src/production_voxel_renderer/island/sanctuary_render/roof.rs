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

#[derive(Component)]
pub(super) struct Thatch(pub Entity);

fn obscures(pose: &Transform, point: Vec3, margin: f32) -> bool {
    let local = pose.rotation.inverse() * (point - pose.translation) / pose.scale;
    local.x.abs() < 3.8 + margin && local.z.abs() < 3.1 + margin
}

/// Remove just the eaves and reeds of the pavilion under inspection. Test the
/// floor and the sloping roof so both high and grazing camera angles work.
pub(super) fn cutaway(
    cameras: Query<(&Transform, &Projection), With<Fvr03ProductionVoxelCamera>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    hand: Option<Res<god_hand::HandInteraction>>,
    roots: Query<&Transform>,
    mut roofs: Query<(&Thatch, &mut Visibility)>,
) {
    if roofs.is_empty() {
        return;
    }
    let (Ok((camera, lens)), Some(terrain)) = (cameras.single(), terrain) else { return };
    let focus = super::super::focus_on_surface(camera, terrain.0.surface());
    let close = match lens {
        Projection::Perspective(p) => camera.translation.distance(focus) * (0.5 * p.fov).tan() * 2.,
        _ => super::super::view_height(lens),
    };
    for (roof, mut visibility) in &mut roofs {
        let Ok(pose) = roots.get(roof.0) else { continue };
        let was_hidden = *visibility == Visibility::Hidden;
        let margin = if was_hidden { 0.5 } else { 0. };
        let inside = |point: Vec3| {
            if obscures(pose, point, margin) {
                return true;
            }
            let ray = if matches!(lens, Projection::Perspective(_)) {
                (camera.translation - point).normalize_or_zero()
            } else {
                -*camera.forward()
            };
            let roof_y = pose.translation.y + 2.65 * pose.scale.y;
            ray.y > 0.08 && point.y < roof_y && obscures(pose, point + ray * ((roof_y - point.y) / ray.y), margin)
        };
        let see_in = close < 20. + margin * 3. && inside(focus)
            || close < 42. && hand.as_ref().and_then(|h| h.ground).is_some_and(inside);
        visibility.set_if_neq(if see_in { Visibility::Hidden } else { Visibility::Inherited });
    }
}

pub(super) fn grain(source: &Mesh) -> Option<Mesh> {
    let Float32x3(pts) = source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()? else { return None };
    let mut mesh = source.clone();
    let Float32x2(uv) = mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0)? else { return None };
    const BEAM: usize = 8 * 4 + 2 * 8;
    if pts.len() != uv.len() || !pts.len().is_multiple_of(BEAM) {
        return None;
    }
    for (i, (p, map)) in pts.as_chunks::<BEAM>().0.iter().zip(uv.as_chunks_mut::<BEAM>().0).enumerate() {
        let seed = i as u32 * 3;
        let (mut u, v, scale) = (scatter(seed), scatter(seed + 1), 1.03 + 0.28 * scatter(seed + 2));
        for k in (0..32).step_by(4) {
            let orig = Vec3::from_array(p[k]);
            let (end, top) = (
                u + orig.distance(Vec3::from_array(p[k + 1])) * scale,
                v - orig.distance(Vec3::from_array(p[k + 3])) * scale,
            );
            map[k..k + 4].copy_from_slice(&[[u, v], [end, v], [end, top], [u, top]]);
            u = end;
        }
    }
    Some(mesh)
}

pub(super) fn finish_reeds(roof: EntityWorldMut) {
    let Some(id) = roof.get::<Children>().and_then(|kids| {
        kids.into_iter().find_map(|&c| {
            roof.world().get::<VisibilityRange>(c)?;
            Some(roof.world().get::<Mesh3d>(c)?.0.id())
        })
    }) else {
        return;
    };
    let mut meshes = roof.into_world_mut().resource_mut::<Assets<Mesh>>();
    let Some(mut mesh) = meshes.get_mut(id) else { return };
    let Ok(Indices::U32(indices)) = mesh.try_indices() else { return };
    let reeds = indices
        .as_chunks::<24>()
        .0
        .iter()
        .enumerate()
        .take_while(|(i, s)| {
            let start = *i as u32 * 9;
            s[0] == start && s[1] == start + 3 && s[20] == start + 8
        })
        .count();
    let Ok(attrs) = mesh.try_attributes_mut() else { return };
    let (mut pos, mut col) = (None, None);
    for (k, v) in attrs {
        if k.id == Mesh::ATTRIBUTE_POSITION.id {
            pos = Some(v);
        } else if k.id == Mesh::ATTRIBUTE_COLOR.id {
            col = Some(v);
        }
    }
    let (Some(Float32x3(pts)), Some(Float32x4(cols))) = (pos, col) else { return };
    for (p, c) in pts.as_chunks_mut::<9>().0.iter_mut().zip(cols.as_chunks_mut::<9>().0).take(reeds) {
        let (shoulder, tip) = (Vec3::from_array(p[4]), Vec3::from_array(p[7]));
        let across = (Vec3::from_array(p[5]) - Vec3::from_array(p[3])).normalize_or_zero();
        let warp = 0.06 * (shoulder.x * 4.5 + shoulder.z * 4.9).sin();
        let cell = ((shoulder + Vec3::new(warp, 0., warp) + Vec3::splat(5.)) * Vec3::new(3.73, 2., 4.13)).as_uvec3();
        let seed = 3 * (cell.x + 64 * cell.z + 4096 * cell.y);
        let tint = Vec3::new(0.48, 0.38, 0.29).lerp(Vec3::new(0.99, 0.96, 0.92), scatter(seed));
        let (lean, cut) =
            (across * (scatter(seed + 1) - 0.5) * 0.046, (shoulder - tip) * (0.04 + 0.39 * scatter(seed + 2)));
        for i in 0..9 {
            let (off, light) = match i / 3 {
                0 => (Vec3::ZERO, 0.59),
                1 => (lean * 0.68, 1.),
                _ => (lean + cut, 0.79),
            };
            p[i] = (Vec3::from_array(p[i]) + off).to_array();
            c[i] = (Vec4::from_array(c[i]).truncate() * tint * light).extend(c[i][3]).to_array();
        }
    }
}
