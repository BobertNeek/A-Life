//! Shaper trees keep the same scene, rotation and materials through maturity.
//! Trees planted together share one growing mesh per species and exact age.
//! Never write to the GLB assets or the meshes of an established tree.
use super::*;
use bevy::{
    camera::primitives::{Aabb, MeshAabb},
    gltf::GltfMeshName,
    mesh::VertexAttributeValues::Float32x3,
    picking::mesh_picking::ray_cast::RayCastBackfaces,
};
use form::Form;

mod form;
mod seedling;
#[cfg(test)]
mod tests;

fn ease(t: f32, start: f32, end: f32) -> f32 {
    let x = ((t - start) / (end - start)).clamp(0., 1.);
    x * x * (3. - 2. * x)
}

fn first_stem(t: f32) -> [Vec3; 4] {
    let height = 0.65 + 3. * t;
    [0., 0.34, 0.68, 1.].map(|u| Vec3::Y * (height * u))
}

#[derive(Default)]
pub(super) struct Nursery {
    growing: BTreeMap<Entity, Tree>,
    species: BTreeMap<String, Species>,
    material: Option<Handle<StandardMaterial>>,
}

#[derive(Default)]
struct Tree {
    parts: Vec<(Entity, Handle<Mesh>)>,
    shoot: Option<Entity>,
}

#[derive(Default)]
struct Species {
    form: Option<Form>,
    frames: Vec<Frame>,
}

#[derive(Default)]
struct Frame {
    age: Option<f32>,
    first_root: Option<Entity>,
    used: bool,
    wood: Vec<(Handle<Mesh>, Aabb)>,
    shoot: Option<(Handle<Mesh>, Aabb)>,
}

impl Nursery {
    fn green(&mut self, world: &mut World) -> MeshMaterial3d<StandardMaterial> {
        MeshMaterial3d(
            self.material
                .get_or_insert_with(|| {
                    world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
                        double_sided: true,
                        cull_mode: None,
                        perceptual_roughness: 0.85,
                        ..default()
                    })
                })
                .clone(),
        )
    }

    pub(super) fn preview(&mut self, world: &mut World, kind: &str) -> Entity {
        let mesh = world.resource_mut::<Assets<Mesh>>().add(seedling::mesh(kind, 0., first_stem(0.)));
        let leaves = self.green(world);
        world
            .spawn((
                Name::new("Planting preview"),
                Mesh3d(mesh),
                leaves,
                NotShadowCaster,
                Pickable::IGNORE,
                Fvr04ProductionRuntimeSceneRoot,
            ))
            .id()
    }

    pub(super) fn discard(&mut self, root: Entity) {
        self.growing.remove(&root);
    }

    pub(super) fn project(&mut self, world: &mut World, root: Entity, kind: &str, t: f32) {
        if t >= 1. {
            if let Some(tree) = self.growing.remove(&root) {
                if let Some(shoot) = tree.shoot {
                    world.despawn(shoot);
                }
                for (child, source) in tree.parts {
                    if let Ok(mut e) = world.get_entity_mut(child) {
                        e.insert(Mesh3d(source)).remove::<Aabb>();
                    }
                }
                world.entity_mut(root).insert(Visibility::Inherited);
            }
            return;
        }
        let green = self.green(world);
        let tree = self.growing.entry(root).or_default();
        let species = self.species.entry(kind.to_owned()).or_default();
        if tree.parts.is_empty() {
            // The whole scene arrives together, after the first planted frame.
            let mut queue = vec![root];
            let mut parts = Vec::new();
            while let Some(e) = queue.pop() {
                if let Some(children) = world.get::<Children>(e) {
                    queue.extend(children.iter());
                }
                if let (Some(name), Some(mesh)) = (world.get::<GltfMeshName>(e), world.get::<Mesh3d>(e)) {
                    parts.push((name.0.as_str(), e, mesh.0.clone()));
                }
            }
            if !parts.is_empty() {
                parts.sort_by_key(|(name, ..)| *name);
                if species.form.is_none() {
                    let meshes = world.resource::<Assets<Mesh>>();
                    if let Some(sources) =
                        parts.iter().map(|(name, _, m)| Some((*name, meshes.get(m)?))).collect::<Option<Vec<_>>>()
                    {
                        species.form = Form::new(&sources);
                        if species.form.is_none() {
                            warn_once!("Unknown growth geometry for {kind}");
                        }
                    }
                }
                if species.form.is_some() {
                    tree.parts = parts.into_iter().map(|(_, e, m)| (e, m)).collect();
                }
            }
        }
        let frame = species.frame(world, root, kind, t, &tree.parts);
        let show = !frame.wood.is_empty();
        let vis = if show { Visibility::Inherited } else { Visibility::Hidden };
        if world.get::<Visibility>(root) != Some(&vis) {
            world.entity_mut(root).insert(vis);
        }
        for (&(child, _), (handle, bounds)) in tree.parts.iter().zip(&frame.wood) {
            set_shape(world, child, handle, *bounds);
        }
        if let Some((handle, bounds)) = &frame.shoot {
            let e = *tree.shoot.get_or_insert_with(|| {
                // Visible overrides the hidden adult while its GLB streams.
                // The seed leaves are visible and tendable from either side.
                world
                    .spawn((
                        Name::new("Seedling"),
                        green,
                        ChildOf(root),
                        Visibility::Visible,
                        RayCastBackfaces,
                        Pickable::IGNORE,
                    ))
                    .id()
            });
            set_shape(world, e, handle, *bounds);
        } else if let Some(e) = tree.shoot.take() {
            world.despawn(e);
        }
    }

    pub(super) fn finish_frame(&mut self) {
        self.species.retain(|_, s| {
            s.frames.retain_mut(|f| std::mem::take(&mut f.used));
            !s.frames.is_empty()
        });
    }
}

fn set_shape(world: &mut World, e: Entity, mesh: &Handle<Mesh>, bounds: Aabb) {
    if world.get::<Mesh3d>(e).is_none_or(|m| m.0 != *mesh) {
        world.entity_mut(e).insert(Mesh3d(mesh.clone()));
    }
    // Growth can move the bounds in place under the same mesh handle.
    if world.get::<Aabb>(e) != Some(&bounds) {
        world.entity_mut(e).insert(bounds);
    }
}

impl Species {
    fn frame(
        &mut self,
        world: &mut World,
        root: Entity,
        kind: &str,
        age: f32,
        parts: &[(Entity, Handle<Mesh>)],
    ) -> &Frame {
        let ready = !parts.is_empty() && age > 0.11;
        let t = if ready { age } else { age.min(0.21) };
        let matches = |f: &Frame| f.age == Some(t) && f.wood.is_empty() != ready;
        // An exact hit can swap the order of two cohorts. Prefer recycling this
        // cohort's old slot before overwriting a later tree's unchanged pose.
        let i = self
            .frames
            .iter()
            .position(matches)
            .or_else(|| self.frames.iter().position(|f| !f.used && f.first_root == Some(root)))
            .or_else(|| self.frames.iter().position(|f| !f.used))
            .unwrap_or_else(|| {
                self.frames.push(Frame::default());
                self.frames.len() - 1
            });
        let f = &mut self.frames[i];
        if !f.used {
            f.first_root = Some(root);
        }
        f.used = true;
        if matches(f) {
            return f;
        }
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        let leader = if ready {
            let form = self.form.as_mut().unwrap();
            let stem = form.grow(t);
            let mut positions = form.positions.as_slice();
            for (i, (_, original)) in parts.iter().enumerate() {
                if i == f.wood.len() {
                    // Copy the normal, UV, colour and index buffers just once.
                    let mesh = meshes.get(original).unwrap().clone();
                    f.wood.push((meshes.add(mesh), Aabb::default()));
                }
                let (handle, bounds) = &mut f.wood[i];
                let mut mesh = meshes.get_mut(&*handle).unwrap();
                let Some(Float32x3(points)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) else { unreachable!() };
                let (pose, rest) = positions.split_at(points.len());
                points.copy_from_slice(pose);
                positions = rest;
                *bounds = mesh.get_aabb().unwrap();
            }
            stem
        } else {
            f.wood.clear();
            first_stem(t)
        };
        f.shoot = if t < 0.56 {
            let shoot = seedling::mesh(kind, t, leader);
            shoot.get_aabb().map(|bounds| {
                let handle = match f.shoot.take() {
                    Some((handle, _)) => {
                        *meshes.get_mut(&handle).unwrap() = shoot;
                        handle
                    }
                    None => meshes.add(shoot),
                };
                (handle, bounds)
            })
        } else {
            None
        };
        f.age = Some(t);
        f
    }
}
