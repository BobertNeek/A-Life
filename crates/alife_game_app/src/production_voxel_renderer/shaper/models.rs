//! Keep one scene per saved instance. Wet clay and placement ghosts share
//! the building's authored geometry but never modify its shared materials.
use super::*;
use bevy::{
    gltf::GltfAssetLabel,
    light::NotShadowCaster,
    mesh::{Indices, PrimitiveTopology},
};
use std::collections::BTreeMap;
#[derive(Resource, Default)]
pub(super) struct Stage {
    roots: BTreeMap<u64, (Entity, String)>,
    ghost: Option<(Entity, String)>,
    ring: Option<Entity>,
    pads: BTreeMap<u64, Option<Entity>>,
    load: Option<Entity>,
    pub(super) village: Option<Arc<Village>>,
    colors: Vec<Handle<StandardMaterial>>,
    motes: Vec<Entity>,
    bead: Option<Handle<Mesh>>,
    wet: BTreeMap<Entity, firing::Batch>,
    nursery: growth::Nursery,
    stem: Option<stem::Hit>,
}
mod firing;
mod growth;
#[cfg(test)]
mod markers;
mod stem;
pub(super) fn install(app: &mut App) {
    firing::install(app);
    stem::install(app);
}
fn asset(world: &mut World, p: &Piece) -> Option<Entity> {
    let asset = if p.kind == "studio" {
        "landscape/island-v2/props/studio.glb".to_owned()
    } else {
        alife_world::island_dressing::island_dressing().iter().find(|row| row.kind == p.kind)?.asset.clone()
    };
    let path = GltfAssetLabel::Scene(0).from_asset(asset);
    let scene = world.resource::<AssetServer>().load(path);
    let root = world
        .spawn((
            WorldAssetRoot(scene),
            Name::new(p.kind.clone()),
            Transform::default(),
            Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ))
        .id();
    if p.kind == "hearth_pavilion" {
        island::sanctuary_render::dress_pavilion(world, root);
    }
    Some(root)
}
fn pose(p: &Piece, s: &alife_world::TerrainSurface, progress: f32) -> Transform {
    let y = s.bed_height(p.x, p.z).unwrap_or(0.);
    let mut rotation = Quat::from_rotation_y(p.yaw);
    let y = if p.kind == "wooden_bridge" {
        let span = alife_world::shaping::Span { center: [p.x, p.z], yaw: p.yaw, length: p.scale * 22. };
        let bank = |sign| {
            let [x, z] = span.end(sign);
            s.bed_height(x, z).unwrap_or(y)
        };
        let (a, b) = (bank(-1.), bank(1.));
        rotation *= Quat::from_rotation_z((b - a).atan2(span.length));
        (a + b) * 0.5
    } else if p.kind == "lotus_pad_bloom" {
        s.water_height_at(p.x, p.z).unwrap_or(y)
    } else {
        y
    };
    let ease = progress * progress * (3. - 2. * progress);
    let scale = if p.plant() && !p.tree() {
        let bud = (progress * std::f32::consts::PI).sin();
        let h = 0.13 + 0.87 * ease;
        rotation *= Quat::from_rotation_z(0.12 * bud * (progress * 11. + p.x).sin());
        let spread = (0.20 + 0.80 * ease + 0.10 * bud * (progress * 14.).sin()).max(0.1);
        Vec3::new(spread, h, spread)
    } else {
        Vec3::ONE
    };
    Transform::from_xyz(p.x, y, p.z).with_rotation(rotation).with_scale(scale * p.scale)
}

struct Surface(std::sync::Weak<alife_world::TerrainSurface>);

impl PartialEq for Surface {
    fn eq(&self, other: &Self) -> bool {
        // Both relief and water are installed via Arc::make_mut. A weak
        // reference detects replacement without keeping the heightfield alive.
        self.0.ptr_eq(&other.0)
    }
}

#[derive(PartialEq)]
enum Geometry {
    Ring { surface: Surface, at: Vec3, radius: f32, ramp: Option<Vec2>, piece: Option<(Vec2, f32, [f32; 2])> },
    Load(f32),
}

// The key lives only as long as the visible scene root.
#[derive(Component)]
struct Marker {
    geometry: Geometry,
    mesh: bevy::asset::AssetId<Mesh>,
}

fn clear_marker(world: &mut World, slot: &mut Option<Entity>) {
    if let Some(e) = slot.take().and_then(|id| world.get_entity_mut(id).ok()) {
        e.despawn();
    }
}

fn show_marker(
    world: &mut World,
    slot: &mut Option<Entity>,
    geometry: Geometry,
    material: &Handle<StandardMaterial>,
    transform: Transform,
    build: impl FnOnce() -> Mesh,
) {
    if let Some(e) = *slot {
        if world.get::<Marker>(e).is_some_and(|m| {
            m.geometry == geometry
                && world.get::<Mesh3d>(e).is_some_and(|mesh| mesh.0.id() == m.mesh)
                && world.resource::<Assets<Mesh>>().get(m.mesh).is_some()
        }) {
            if world.get::<MeshMaterial3d<StandardMaterial>>(e).is_none_or(|m| m.0 != *material) {
                world.entity_mut(e).insert(MeshMaterial3d(material.clone()));
            }
            if world.get::<Transform>(e) != Some(&transform) {
                world.entity_mut(e).insert(transform);
            }
            return;
        }
        // Recreate on geometry changes so bounds are derived from the new mesh.
        clear_marker(world, slot);
    }
    let mesh = world.resource_mut::<Assets<Mesh>>().add(build());
    let ring = matches!(geometry, Geometry::Ring { .. });
    let mut entity = world.spawn((
        Marker { geometry, mesh: mesh.id() },
        Mesh3d(mesh),
        MeshMaterial3d(material.clone()),
        transform,
        Fvr04ProductionRuntimeSceneRoot,
    ));
    if ring {
        entity.insert(NotShadowCaster);
    }
    *slot = Some(entity.id());
}

fn outline(s: &alife_world::TerrainSurface, at: Vec3, p: Option<&Piece>, radius: f32, ramp: Option<Vec3>) -> Mesh {
    let mut cells = std::array::from_fn::<_, 2, _>(|_| island::earthworks::water_sampler(s));
    let mut pts = vec![];
    let mut idx = vec![];
    let width = (radius * 0.022).clamp(0.035, 0.13);
    let mut ribbon = |n: u32, curve: &dyn Fn(f32) -> Vec2| {
        let start = pts.len() as u32;
        for i in 0..=n {
            let t = i as f32 / n as f32;
            let norm = (curve((t + 0.001).min(1.)) - curve((t - 0.001).max(0.))).normalize_or_zero().perp();
            for (cell, side) in cells.iter_mut().zip([-1., 1.]) {
                let Vec2 { x, y: z } = curve(t) + side * width * norm;
                let water = cell(x, z);
                let y = s.bed_height(x, z).unwrap_or(at.y).max(water.unwrap_or(0.));
                pts.push([x, y + 0.077, z]);
            }
            if i < n {
                let a = start + i * 2;
                idx.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3]);
            }
        }
    };
    if let Some(p) = p {
        let [w, h] = p.extent();
        let map = |x, z| Vec2::new(p.x, p.z) + Vec2::from_angle(-p.yaw).rotate(Vec2::new(x, z));
        let corners = [map(-w, -h), map(w, -h), map(w, h), map(-w, h), map(-w, -h)];
        for c in corners.windows(2) {
            ribbon(64, &|u| c[0].lerp(c[1], u));
        }
        for side in [-1., 1.] {
            ribbon(8, &|u| map(side * (1. - u) * 0.32, h + 0.16 + u * 0.32));
        }
    } else if let Some(start) = ramp.filter(|a| a.xz() != at.xz()) {
        // Trace the full rounded brush footprint on the current terrain.
        // The circle marks the first click, the chevron follows the cursor.
        let a = start.xz();
        let b = at.xz();
        let forward = (b - a).normalize_or_zero();
        let side = forward.perp();
        let segments = ((b - a).length() / (alife_world::shaping::STEP * 0.5)).ceil().max(1.) as u32;
        for sign in [-1., 1.] {
            ribbon(segments, &|t| a.lerp(b, t) + side * radius * sign);
            ribbon(80, &|t| {
                let (sin, cos) = (std::f32::consts::PI * t).sin_cos();
                let center = if sign < 0. { a } else { b };
                center + (forward * (sign * sin) + side * cos) * radius
            });
            let size = (radius * 0.36).min(0.8);
            ribbon(8, &|t| b + (side * sign - forward) * (size * t));
        }
        ribbon(32, &|t| a + Vec2::from_angle(std::f32::consts::TAU * t) * 0.2);
    } else {
        for r in [radius, 0.13] {
            ribbon(160, &|u| at.xz() + Vec2::from_angle(std::f32::consts::TAU * u) * r);
        }
    }
    Mesh::new(PrimitiveTopology::TriangleList, default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 1., 0.]; pts.len()])
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pts)
        .with_inserted_indices(Indices::U32(idx))
}

pub(super) fn capture(world: &mut World) {
    let Some(r) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() else { return };
    let village = r.runtime.world().island_dressing_state().and_then(|d| d.village.clone());
    publish(world, village);
}

pub(super) fn publish(world: &mut World, village: Option<Arc<Village>>) {
    if let Some(mut stage) = world.get_resource_mut::<Stage>() {
        stage.village = village;
    } else if village.is_some() {
        world.insert_resource(Stage { village, ..default() });
    }
}

pub(super) fn project(world: &mut World) {
    project_with(world, asset);
}

fn project_with(world: &mut World, asset: impl Fn(&mut World, &Piece) -> Option<Entity>) {
    let Some(s) = world
        .get_resource::<creature_grounding::SelectedTerrain>()
        .filter(|t| island::is_v2(&t.0))
        .map(|t| t.0.surface().clone())
    else {
        if let Some(mut stage) = world.remove_resource::<Stage>() {
            for pad in stage.pads.values_mut() {
                clear_marker(world, pad);
            }
            clear_marker(world, &mut stage.ring);
            clear_marker(world, &mut stage.load);
        }
        return;
    };
    let mut stage = world.remove_resource::<Stage>().unwrap_or_default();
    let lost_color = world.resource::<Tray>().open && {
        let materials = world.resource::<Assets<StandardMaterial>>();
        stage.colors.iter().any(|h| materials.get(h).is_none())
    };
    if stage.colors.is_empty() || lost_color {
        stage.colors.clear();
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        for (i, (r, g, b, a)) in [
            (0.42, 1., 0.76, 0.45),
            (1., 0.21, 0.12, 0.5),
            (0.56, 0.21, 0.085, 1.),
            (1., 0.52, 0.13, 1.),
            (0.45, 1., 0.71, 1.),
            (1., 0.21, 0.09, 1.),
            (1., 0.78, 0.34, 1.),
        ]
        .into_iter()
        .enumerate()
        {
            stage.colors.push(materials.add(StandardMaterial {
                base_color: Color::srgba(r, g, b, a),
                alpha_mode: if i < 2 { AlphaMode::Blend } else { AlphaMode::Opaque },
                unlit: i != 2,
                perceptual_roughness: 0.88,
                reflectance: 0.17,
                cull_mode: None,
                emissive: if i == 3 { LinearRgba::rgb(4., 0.83, 0.06) } else { LinearRgba::BLACK },
                ..default()
            }));
        }
    }
    let mut sparks = Vec::new();
    let clock = world.resource::<Time<Real>>().elapsed_secs();
    stage.roots.retain(|id, (e, kind)| {
        if stage
            .village
            .as_ref()
            .and_then(|v| v.pieces.get(id).map(|p| (v, p)))
            .is_some_and(|(v, p)| *kind == p.kind && (p.care().is_none() || v.forming.contains_key(id)))
            && world.get_entity(*e).is_ok()
        {
            true
        } else {
            stage.wet.remove(e);
            stage.nursery.discard(*e);
            let _ = world.despawn(*e);
            false
        }
    });
    if let Some(v) = &stage.village {
        for (&id, p) in &v.pieces {
            let progress = v.progress(id);
            if p.care().is_some() && progress >= 1. {
                continue;
            }
            let entry = match stage.roots.entry(id) {
                std::collections::btree_map::Entry::Occupied(slot) => slot.into_mut(),
                std::collections::btree_map::Entry::Vacant(slot) => {
                    let Some(e) = asset(world, p) else { continue };
                    slot.insert((e, p.kind.clone()))
                }
            };
            let e = &entry.0;
            let Some(mut tf) = world.get_mut::<Transform>(*e) else { continue };
            let updated = pose(p, &s, progress);
            if *tf != updated {
                *tf = updated;
            }
            if !p.plant() && (progress < 1. || stage.wet.contains_key(e)) {
                let height = stage.wet.entry(*e).or_default().shape(world, *e, updated, p, progress);
                if progress < 1. {
                    let [w, d] = p.extent();
                    let hot = progress > 0.68;
                    let front = if hot { (progress - 0.68) / 0.32 } else { progress / 0.68 };
                    // Clay draws inward in opposing arcs. As the wave fires,
                    // finer sparks lift off along the finished edges.
                    for i in 0..24 {
                        let phase = i as f32 * 0.618 + id as f32 * 0.153;
                        let u = (progress * (if hot { 14. } else { 6. }) + phase).fract();
                        let a = phase * 8.1 + (if i % 2 == 0 { 1. } else { -1. }) * u * 1.65;
                        let rim = if hot { 0.9 + 0.35 * u } else { 1.32 - 0.60 * u };
                        let rise = if hot { front + u * 0.24 } else { front.sqrt() * u * 0.94 };
                        let offset = Vec3::new(a.cos() * w * rim, rise * height + 0.038, a.sin() * d * rim);
                        let size = w.min(d).clamp(0.5, 2.8)
                            * if hot { 0.013 } else { 0.032 }
                            * (std::f32::consts::PI * u).sin()
                            * ((1. - progress) * 18.).min(1.);
                        sparks.push((
                            updated.translation + updated.rotation * offset,
                            Vec3::new(size, size * 1.76, size),
                            if hot || i % 3 != 0 { 3 } else { 2 },
                        ));
                    }
                } else {
                    stage.wet.remove(e);
                }
            }
            if p.tree() {
                stage.nursery.project(world, *e, &p.kind, progress);
            }
            if p.plant() && progress < 1. {
                for i in 0..3 {
                    let u = (clock * 0.65 + i as f32 * 0.618 + id as f32 * 0.13).fract();
                    let angle = clock + i as f32 * 2.4;
                    let offset = Vec3::new(angle.cos() * 0.38, u * updated.scale.y * 1.6 + 0.08, angle.sin() * 0.38);
                    let size = 0.045 * (std::f32::consts::PI * u).sin();
                    sparks.push((updated.translation + offset, Vec3::new(size, size * 1.7, size), 4));
                }
            }
        }
    }
    stage.nursery.finish_frame();
    // A temporary pottery-wheel target at each finished Studio. Use the same
    // rotated door and terrain as the pointer, even between worker frames.
    use hearthling::ferracotta::kiln;
    let carrying =
        world.get_resource::<god_hand::HandInteraction>().is_some_and(|h| h.held.is_some() && h.carrying_clay);
    let studios = stage.village.as_deref().filter(|_| carrying);
    stage.pads.retain(|id, slot| {
        let keep =
            studios.is_some_and(|v| v.pieces.get(id).is_some_and(|p| p.kind == "studio" && v.progress(*id) >= 1.));
        if !keep {
            clear_marker(world, slot);
        }
        keep
    });
    if let Some(v) = studios {
        for (&id, p) in &v.pieces {
            if p.kind != "studio" || v.progress(id) < 1. {
                continue;
            }
            let center = kiln::studio_pad(p);
            let at = Vec3::new(center.x, s.bed_height(center.x, center.y).unwrap_or_default(), center.y);
            let radius = kiln::DROP_RADIUS;
            let geometry = Geometry::Ring { surface: Surface(Arc::downgrade(&s)), at, radius, ramp: None, piece: None };
            show_marker(
                world,
                stage.pads.entry(id).or_default(),
                geometry,
                &stage.colors[6],
                Transform::default(),
                || outline(&s, at, None, radius, None),
            );
        }
    }
    let t = world.resource::<Tray>();
    let visible = t.open
        && !world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state)
        && !world.get_resource::<bevy_ferracotta::StudioSession>().is_some_and(|s| s.is_open());
    let open = visible && !t.block;
    let ramp = t.ramp.filter(|_| visible && t.tool == Tool::Brush(Brush::Ramp));
    let uprooting = t.erase || t.alternate;
    let growing = !t.down && !uprooting;
    let (preview, point, radius, tool, clay) = (
        t.preview.clone().filter(|_| open && t.firing.is_none()),
        t.pointer.filter(|_| open),
        t.radius,
        t.tool.modified(t.alternate),
        t.clay,
    );
    if let Some(at) = point.filter(|_| t.down && matches!(tool, Tool::Brush(Brush::Scoop | Brush::Pour))) {
        let pouring = tool == Tool::Brush(Brush::Pour);
        if !pouring || clay > 0. {
            for i in 0..14 {
                let u = (clock * 1.8 + i as f32 / 14.).fract();
                let y = if pouring { 1. - u * u } else { u * u };
                let a = i as f32 * 2.4;
                let spread = (1. - y) * radius * 0.26;
                sparks.push((
                    at + Vec3::new(a.sin() * spread, y * 2., a.cos() * spread),
                    Vec3::new(0.08, 0.14, 0.08),
                    2,
                ));
            }
        }
    }
    while stage.motes.len() > sparks.len() {
        let _ = world.despawn(stage.motes.pop().unwrap());
    }
    for (i, (position, scale, shade)) in sparks.into_iter().enumerate() {
        let transform = Transform::from_translation(position).with_scale(scale);
        if let Some(&e) = stage.motes.get(i).filter(|&&e| world.get_entity(e).is_ok()) {
            world.entity_mut(e).insert((transform, MeshMaterial3d(stage.colors[shade].clone())));
        } else {
            let h = stage
                .bead
                .get_or_insert_with(|| world.resource_mut::<Assets<Mesh>>().add(Sphere::new(1.).mesh().uv(6, 4)));
            let e = world
                .spawn((
                    Mesh3d(h.clone()),
                    MeshMaterial3d(stage.colors[shade].clone()),
                    transform,
                    NotShadowCaster,
                    Pickable::IGNORE,
                    Fvr04ProductionRuntimeSceneRoot,
                ))
                .id();
            if i == stage.motes.len() {
                stage.motes.push(e)
            } else {
                stage.motes[i] = e
            }
        }
    }
    let plant = point.and_then(|at| match tool {
        Tool::Grow(i) if growing => {
            // Hovering a planted spot tends the existing plant. Leave it
            // visible instead of laying a second preview on top of it.
            let covered = stage
                .village
                .as_ref()
                .is_some_and(|v| v.pieces.values().any(|p| p.plant() && p.distance(at.x, at.z) < 0.4));
            (!covered).then(|| Piece {
                kind: FLORA[i.saturating_sub(1)].into(),
                x: at.x,
                z: at.z,
                yaw: 0.,
                scale: 1.,
                born: 0,
            })
        }
        _ => None,
    });
    let model = if matches!(tool, Tool::Build(_)) { preview.as_ref().map(|(p, _)| p) } else { plant.as_ref() };
    if let Some((e, k)) = &stage.ghost {
        if model.is_none_or(|p| p.kind != *k) || world.get_entity(*e).is_err() {
            let _ = world.despawn(*e);
            stage.ghost = None;
        }
    }
    if let Some(p) = model {
        if stage.ghost.is_none() {
            let root = if p.tree() { Some(stage.nursery.preview(world, &p.kind)) } else { asset(world, p) };
            stage.ghost = root.map(|e| (e, p.kind.clone()));
        }
        if let Some((e, _)) = &stage.ghost {
            let mut tf = pose(p, &s, 1.);
            tf.translation.y += 0.04;
            // Keep the red outline and the loaded scene while revealing the
            // obstruction. Never change the materials of an actual building.
            let reveal = matches!(tool, Tool::Build(_))
                && matches!(preview, Some((_, false)))
                && world.query::<&notice::Notice>().iter(world).any(|n| n.reveals_site(tool, p));
            let visibility = if reveal { Visibility::Hidden } else { Visibility::Inherited };
            world.entity_mut(*e).insert((tf, visibility));
        }
    }
    let marker = point.or(ramp).filter(|_| preview.is_some() || matches!(tool, Tool::Brush(_) | Tool::Grow(_)));
    if let Some(at) = marker {
        let piece = preview.as_ref().map(|v| &v.0);
        let geometry = Geometry::Ring {
            surface: Surface(Arc::downgrade(&s)),
            at,
            radius,
            ramp: ramp.map(|p| p.xz()),
            piece: piece.map(|p| (Vec2::new(p.x, p.z), p.yaw, p.extent())),
        };
        let default_ring = if matches!(tool, Tool::Grow(_)) && uprooting { 5 } else { 6 };
        let mat = &stage.colors[preview.as_ref().map_or(default_ring, |v| if v.1 { 4 } else { 5 })];
        show_marker(world, &mut stage.ring, geometry, mat, Transform::default(), || {
            outline(&s, at, piece, radius, ramp)
        });
    } else {
        clear_marker(world, &mut stage.ring);
    }
    if let Some(at) = marker.filter(|_| clay > 0. && matches!(tool, Tool::Brush(Brush::Scoop | Brush::Pour))) {
        let size = (clay * 0.24).cbrt().min(1.5);
        let pose = Transform::from_translation(at + Vec3::Y * 2.);
        show_marker(world, &mut stage.load, Geometry::Load(size), &stage.colors[2], pose, || Sphere::new(size).into());
    } else {
        clear_marker(world, &mut stage.load);
    }
    world.insert_resource(stage);
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::render::view::screenshot::save_to_disk;

    #[test]
    fn ramp_outline_marks_the_anchor_and_follows_the_terrain_at_both_edges() {
        let terrain = alife_world::island_v2_terrain();
        let s = terrain.surface();
        let start = Vec3::new(85., 30., 191.);
        let end = Vec3::new(91., 40., 191.);
        let outline = outline(s, end, None, 1.4, Some(start));
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(vertices)) = outline.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("missing ramp outline");
        };
        for [x, y, z] in vertices.iter().copied() {
            let ground = s.bed_height(x, z).unwrap().max(s.water_height_at(x, z).unwrap_or(0.));
            assert!((y - ground - 0.077).abs() < 0.001);
        }
        for [x, z] in [[85.2, 191.], [83.6, 191.], [88., 192.4], [88., 189.6], [92.4, 191.], [91., 191.]] {
            assert!(vertices.iter().any(|p| (p[0] - x).hypot(p[2] - z) < 0.09), "missing mark near {x}, {z}");
        }
    }

    #[test]
    fn oblique_path_and_sculpt_rings_clear_the_pool_triangle_at_the_ground_hit() {
        use alife_world::shaping::STEP;
        let mut scene = input_tests::island_world();
        scene
            .shape_island(Shape::Paint {
                tool: Brush::Water,
                center: [88., 195.],
                radius: 1.4,
                strength: 0.45,
                softness: 0.65,
                target: 0.,
            })
            .unwrap();
        let terrain = scene.terrain().unwrap();
        let s = terrain.surface();
        let hit = Vec3::new(88., s.bed_height(88., 195.).unwrap(), 195.);

        // The northwest pool cell has no wet neighbors beyond its two
        // outside edges. Construct the first water triangle independently.
        let level = |i: i32, j: i32| s.water_height_at(i as f32 * STEP, j as f32 * STEP).unwrap();
        let a = level(124, 276);
        let b = (a + level(124, 277)) * 0.5;
        let c = (a + level(124, 277) + level(125, 276) + level(125, 277)) * 0.25;
        for tab in [Tab::Paths, Tab::Sculpt] {
            let mut app = input_tests::oblique_brush_app(&scene, hit, (tab == Tab::Sculpt).then_some(Brush::Drain));
            app.update();
            let w = app.world_mut();
            assert!(w.resource::<Tray>().pointer.unwrap().distance(hit) < 0.001);
            w.init_resource::<Assets<Mesh>>();
            w.init_resource::<Assets<StandardMaterial>>();
            project_with(w, |_, _| None);
            let ring = w.resource::<Stage>().ring.unwrap();
            let mesh = w.resource::<Assets<Mesh>>().get(&w.get::<Mesh3d>(ring).unwrap().0).unwrap();
            let Some(bevy::mesh::VertexAttributeValues::Float32x3(vertices)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                panic!("missing brush outline");
            };
            let mut samples = 0;
            let (pairs, remainder) = vertices.as_chunks::<2>();
            assert!(remainder.is_empty(), "outline must have an inner and outer vertex at each angle");
            for pair in pairs {
                let center = (Vec3::from(pair[0]) + Vec3::from(pair[1])) * 0.5;
                let r = center.xz().distance(hit.xz());
                assert!((r - 1.4).abs() < 0.001 || (r - 0.13).abs() < 0.001);
                for &[x, y, z] in pair {
                    let u = x / STEP - 123.5;
                    let v = z / STEP - 275.5;
                    if 0. <= u && u <= v && v <= 1. {
                        let sheet = a * (1. - v) + b * (v - u) + c * u;
                        assert!((y - sheet - 0.077).abs() < 0.001, "{tab:?} at {x}, {z}: y={y}, sheet={sheet}");
                        samples += 1;
                    }
                }
            }
            assert!(samples > 0);
        }
    }

    #[test]
    fn rejected_placement_reveals_the_site_and_restores_the_same_preview_when_aim_changes() {
        let mut w = World::new();
        w.init_resource::<Time<Real>>();
        w.init_resource::<Assets<Mesh>>();
        w.init_resource::<Assets<StandardMaterial>>();
        w.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
        let p = Piece { kind: "studio".into(), x: 92., z: 195., yaw: 0., scale: 1., born: 0 };
        let tool = Tool::Build(STRUCTURES.iter().position(|kind| *kind == p.kind).unwrap());
        w.insert_resource(Tray {
            open: true,
            tool,
            pointer: Some(Vec3::new(p.x, 0., p.z)),
            preview: Some((p.clone(), false)),
            ..default()
        });
        let project = |w: &mut World| {
            project_with(w, |w, _| Some(w.spawn(Transform::default()).id()));
            let preview = w.resource::<Stage>().ghost.as_ref().unwrap().0;
            // The test scene has no other mesh. The footprint stays visible.
            assert_eq!(w.query::<&Mesh3d>().iter(w).count(), 1);
            (preview, *w.get::<Visibility>(preview).unwrap())
        };
        let (root, initial) = project(&mut w);
        assert_eq!(initial, Visibility::Inherited);
        notice::blocked(&mut w.commands(), tool, BlockedPlacement::new("Overlaps Chime arch", &p));
        w.flush();
        assert_eq!(project(&mut w), (root, Visibility::Hidden));
        let mut rotated = p.clone();
        rotated.yaw += 0.25;
        w.resource_mut::<Tray>().preview = Some((rotated, false));
        assert_eq!(project(&mut w), (root, Visibility::Inherited));
        let mut moved = p.clone();
        moved.x += 2.;
        w.resource_mut::<Tray>().preview = Some((moved, false));
        assert_eq!(project(&mut w), (root, Visibility::Inherited));
        w.resource_mut::<Tray>().preview = Some((p, true));
        assert_eq!(project(&mut w), (root, Visibility::Inherited));
    }

    #[test]
    fn worker_frames_show_the_placed_studio_through_firing_and_undo() {
        // Use the real projection, including wet clay and root lifetime, with
        // an empty scene in place of disk and GPU asset loading.
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, bevy::asset::AssetPlugin::default()))
            .init_asset::<Mesh>()
            .init_asset::<StandardMaterial>()
            .init_asset::<Shader>();
        firing::install(&mut app);
        let w = app.world_mut();
        w.init_resource::<Tray>();
        w.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_v2_terrain()));
        let render = |w: &mut World| {
            assert!(w.get_non_send::<ProductionGpuBrainRuntimeResource>().is_none());
            project_with(w, |w, _| Some(w.spawn(Transform::default()).id()));
        };
        let before = Arc::new(Village::default());
        publish(w, Some(before.clone()));
        render(w);
        let mut village = before.clone();
        let v = Arc::make_mut(&mut village);
        v.pieces.insert(1, Piece { kind: "studio".into(), x: 92., z: 195., yaw: 0., scale: 1., born: 0 });
        v.forming.insert(1, 0.);
        publish(w, Some(village.clone()));
        render(w);
        let root = w.resource::<Stage>().roots[&1].0;
        assert_eq!(w.get::<Transform>(root).unwrap().translation.xz(), Vec2::new(92., 195.));
        assert!(w.resource::<Stage>().wet.contains_key(&root));
        // A render-only frame has no new publication. Progress can then
        // change without a structural revision, until the building is done.
        render(w);
        assert_eq!(w.resource::<Stage>().roots[&1].0, root);
        Arc::make_mut(&mut village).forming.insert(1, 0.5);
        publish(w, Some(village.clone()));
        render(w);
        assert_eq!(w.resource::<Stage>().village.as_ref().unwrap().progress(1), 0.5);
        Arc::make_mut(&mut village).forming.clear();
        publish(w, Some(village));
        render(w);
        assert_eq!(w.resource::<Stage>().roots[&1].0, root);
        assert!(!w.resource::<Stage>().wet.contains_key(&root));
        publish(w, Some(before));
        render(w);
        assert!(w.get_entity(root).is_err());
    }

    #[test]
    fn catalog_and_brush_controls() {
        let mut t = Tray::default();
        t.act(Action::Toggle);
        for kind in STRUCTURES.iter().chain(FLORA) {
            let asset = if *kind == "studio" {
                "landscape/island-v2/props/studio.glb"
            } else {
                &alife_world::island_dressing::island_dressing().iter().find(|p| p.kind == *kind).unwrap().asset
            };
            assert!(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(asset).is_file(),
                "missing {kind}"
            );
        }
        for tab in [Tab::Build, Tab::Grow, Tab::Paths, Tab::Sculpt] {
            t.act(Action::Tab(tab));
            for _ in 0..tray::pages(tab) {
                for size in [Vec2::new(1024., 640.), Vec2::new(640., 480.)] {
                    let tiles = tray::layout(&t, size);
                    let screen = Rect::from_corners(Vec2::ZERO, size);
                    for b in tiles.iter().filter(|b| b.action.is_some()) {
                        assert!(screen.contains(b.rect.min) && screen.contains(b.rect.max));
                        let hit = tiles.iter().rev().find(|k| k.rect.contains(b.rect.center())).unwrap();
                        assert_eq!(hit.action, b.action);
                    }
                }
                t.act(Action::Page);
            }
            assert_eq!(t.page, 0);
        }
    }
    #[test]
    #[ignore = "Silent GPU capture of the real Shaper model and tray. Run alone."]
    fn render_shaper() {
        let mut app = App::new();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let dir = root.join("../../target/shaper-design");
        std::fs::create_dir_all(&dir).unwrap();
        app.add_plugins(
            DefaultPlugins
                .set(AssetPlugin { file_path: root.join("assets").display().to_string(), ..default() })
                .set(bevy::winit::WinitPlugin { run_on_any_thread: true })
                .set(bevy::render::RenderPlugin { synchronous_pipeline_compilation: true, ..default() })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        visible: false,
                        focused: false,
                        resolution: (1120, 730).into(),
                        ..default()
                    }),
                    ..default()
                })
                .disable::<bevy::audio::AudioPlugin>(),
        )
        .insert_resource(ClearColor(Color::srgb(0.18, 0.28, 0.3)))
        .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(std::time::Duration::from_secs_f64(1. / 30.)))
        .add_systems(PostUpdate, (tray::draw, project).chain().before(bevy::transform::TransformSystems::Propagate));
        install(&mut app);
        app.init_resource::<bevy_ferracotta::editor::StudioFonts>()
            .add_systems(Startup, bevy_ferracotta::editor::install_fonts);
        let world = app.world_mut();
        let terrain = alife_world::island_v2_terrain();
        let row = alife_world::island_dressing::island_dressing().iter().find(|p| p.kind == STRUCTURES[0]).unwrap();
        let [x, _, z] = row.position;
        let y = terrain.surface().bed_height(x, z).unwrap();
        let origin = Vec3::new(x, y, z);
        world.insert_resource(creature_grounding::SelectedTerrain(terrain));
        let p = Piece { kind: row.kind.clone(), x, z, yaw: 0., scale: 1., born: 0 };
        let mut v = Village::default();
        v.pieces.insert(1, p.clone());
        for (j, (dx, dz, kind)) in [(-6., -4., 0), (4., -6., 1), (7., -4., 4), (-5., 1., 9), (6., 0., 9), (-8., -2., 2)]
            .into_iter()
            .enumerate()
        {
            v.pieces.insert(j as u64 + 2, Piece { x: x + dx, z: z + dz, kind: FLORA[kind].into(), ..p.clone() });
        }
        let pavilion = v.pieces.remove(&1).unwrap();
        world.insert_resource(Stage { village: Some(Arc::new(v)), ..default() });
        world.insert_resource(Tray { open: true, pointer: Some(origin), preview: Some((p, true)), ..default() });
        let wide =
            Transform::from_translation(origin + Vec3::new(9., 10., 17.)).looking_at(origin - Vec3::Y * 0.48, Vec3::Y);
        let camera = world.spawn((Camera3d::default(), wide)).id();
        let workshop = Piece { kind: "studio".into(), x: x + 5.6, z: z + 4.1, yaw: 0., scale: 1., born: 0 };
        let oven = Piece {
            kind: "egg_incubator_cradle".into(),
            x: workshop.x + 2.8,
            z: workshop.z + 0.65,
            ..workshop.clone()
        };
        let kiln = asset(world, &oven).unwrap();
        let preload = asset(world, &workshop).unwrap();
        world.entity_mut(preload).insert(Visibility::Hidden);
        let kiln_pose = pose(&oven, world.resource::<creature_grounding::SelectedTerrain>().0.surface(), 1.);
        world.entity_mut(kiln).insert((kiln_pose, Visibility::Hidden));
        let spot = Vec3::new(workshop.x + 0.5, kiln_pose.translation.y, workshop.z);
        let close =
            Transform::from_translation(spot + Vec3::new(3.9, 4.5, 9.2)).looking_at(spot - Vec3::Y * 0.42, Vec3::Y);

        world.spawn((
            DirectionalLight { illuminance: 6800., shadow_maps_enabled: true, ..default() },
            Transform::from_xyz(-3., 6., 4.).looking_at(Vec3::ZERO, Vec3::Y),
        ));
        let mesh = world.resource_mut::<Assets<Mesh>>().add(Cylinder::new(50., 1.));
        let mat = world.resource_mut::<Assets<StandardMaterial>>().add(Color::srgb(0.43, 0.53, 0.32));
        world.spawn((Mesh3d(mesh), MeshMaterial3d(mat), Transform::from_translation(origin - 0.52 * Vec3::Y)));
        app.add_systems(
            First,
            move |mut commands: Commands,
                  mut frame: Local<usize>,
                  mut t: ResMut<Tray>,
                  mut stage: Option<ResMut<Stage>>,
                  mut exit: MessageWriter<AppExit>| {
                *frame += 1;
                // Hold-to-fire takes 2.4 s. Capture the complete interval at
                // 30 Hz so we can check the wet clay, firing line and handoff.
                if *frame == 35 {
                    let stage = stage.as_deref_mut().unwrap();
                    let design = Arc::make_mut(stage.village.as_mut().unwrap());
                    design.pieces.insert(1, pavilion.clone());
                    t.preview = None;
                    t.pointer = None;
                }
                if (35..107).contains(&*frame) {
                    let stage = stage.as_deref_mut().unwrap();
                    let design = Arc::make_mut(stage.village.as_mut().unwrap());
                    design.forming.insert(1, (*frame as f32 - 35.) / 72.);
                }
                if *frame == 107 {
                    let mut stage = stage.unwrap();
                    Arc::make_mut(stage.village.as_mut().unwrap()).forming.clear();
                }
                if (35..120).contains(&*frame) {
                    commands
                        .spawn(Screenshot::primary_window())
                        .observe(save_to_disk(dir.join(format!("forming-{:03}.png", *frame - 35))));
                    return;
                }
                let n = if *frame < 35 { *frame } else { *frame - 72 };
                if n == 60 {
                    t.act(Action::Tab(Tab::Sculpt));
                    t.pointer = Some(origin + Vec3::X * 4.);
                }
                if n == 70 {
                    t.act(Action::Tab(Tab::Paths));
                }
                if n == 78 {
                    t.pointer = None;
                    t.act(Action::Tab(Tab::Grow));
                }
                if n == 86 {
                    t.act(Action::Tab(Tab::Build));
                    t.act(Action::Tool(Tool::Build(3)));
                    commands.entity(camera).insert(close);
                    commands.entity(kiln).insert(Visibility::Inherited);
                    t.preview = Some((workshop.clone(), true));
                    t.pointer = Some(spot - Vec3::X * 0.5);
                }
                if n == 94 {
                    commands.entity(preload).despawn();
                    commands.entity(camera).insert(wide);
                    commands.entity(kiln).insert(Visibility::Hidden);
                    t.preview = None;
                    t.pointer = None;
                }
                if n == 102 {
                    t.act(Action::Tab(Tab::Grow));
                }
                if n == 134 {
                    t.act(Action::Tab(Tab::Build));
                    t.act(Action::Previous);
                }
                if n == 126 {
                    t.act(Action::Tab(Tab::Sculpt));
                }
                if [94, 102, 110, 118, 126].contains(&n) {
                    t.act(Action::Page);
                }
                if [30, 55, 65, 74, 82, 90, 98, 106, 114, 122, 130, 138].contains(&n) {
                    commands
                        .spawn(Screenshot::primary_window())
                        .observe(save_to_disk(dir.join(format!("shaper-{n}.png"))));
                }

                if n == 150 {
                    exit.write(AppExit::Success);
                }
            },
        );
        assert!(app.run().is_success());
    }
}
