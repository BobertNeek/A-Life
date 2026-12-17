//! Close-up fur volume over the authored coat (currently disabled for masked fur cards).
use super::*;
use bevy::{
    camera::primitives::MeshAabb,
    light::NotShadowCaster,
    mesh::{skinning::SkinnedMesh, MeshTag},
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin, OpaqueRendererMethod},
    render::{
        alpha::AlphaMode,
        render_resource::{AsBindGroup, ShaderType, TextureFormat},
    },
    shader::ShaderRef,
};

const LAYERS: usize = 8;
const CLOSEST_COATS: usize = 2;
const FULL_DISTANCE: f32 = 4.6;
const HALF_LAYER_DISTANCE: f32 = 6.6;
const END_DISTANCE: f32 = 9.5;
type Shell = ExtendedMaterial<StandardMaterial, ShellExtension>;

#[derive(Clone, Copy, ShaderType)]
struct FurClearance {
    center: Vec4,
    radii: Vec4,
}
impl FurClearance {
    fn around(bounds: Option<Aabb>, pad: Vec3) -> Self {
        bounds.map_or(Self { center: Vec4::ZERO, radii: Vec4::ONE }, |b| Self {
            center: Vec3::from(b.center).extend(1.),
            radii: (Vec3::from(b.half_extents) + pad).extend(0.),
        })
    }
}

#[derive(Clone)]
pub(super) struct FaceMeshes {
    pub(super) nose: Option<Handle<Mesh>>,
    pub(super) corneas: Option<Handle<Mesh>>,
}
impl FaceMeshes {
    fn clearance(&self, meshes: &Assets<Mesh>) -> [FurClearance; 3] {
        let nose = self.nose.as_ref().and_then(|m| meshes.get(m)).and_then(MeshAabb::compute_aabb);
        let pad = Vec3::new(0.030, 0.028, 0.053);
        let mut eyes = [None; 2];
        if let Some((bounds, pos)) = self.corneas.as_ref().and_then(|h| {
            let m = meshes.get(h)?;
            Some((m.compute_aabb()?, m.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()?))
        }) {
            let (mut min, mut max) = ([Vec3::splat(f32::INFINITY); 2], [Vec3::splat(f32::NEG_INFINITY); 2]);
            for &p in pos {
                let v = Vec3::from_array(p);
                let e = usize::from(v.x > bounds.center.x);
                min[e] = min[e].min(v);
                max[e] = max[e].max(v);
            }
            eyes = std::array::from_fn(|e| min[e].is_finite().then(|| Aabb::from_min_max(min[e], max[e])));
        }
        [
            FurClearance::around(nose, Vec3::new(0.026, 0.025, 0.053)),
            FurClearance::around(eyes[0], pad),
            FurClearance::around(eyes[1], pad),
        ]
    }
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct ShellExtension {
    #[texture(100, visibility(vertex, fragment))]
    #[sampler(101, visibility(vertex, fragment))]
    flow: Handle<Image>,
    #[texture(102, visibility(vertex, fragment))]
    #[sampler(103, visibility(vertex, fragment))]
    thinness_and_length: Handle<Image>,
    #[texture(104)]
    #[sampler(105)]
    dye: Handle<Image>,
    #[uniform(106, visibility(vertex, fragment))]
    pigment: Vec4,
    #[uniform(107, visibility(vertex, fragment))]
    authored_lengths: u32,
    #[uniform(108, visibility(vertex))]
    face_clearance: [FurClearance; 3],
}
impl MaterialExtension for ShellExtension {
    fn vertex_shader() -> ShaderRef {
        "shaders/hearthling_shell.wgsl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "shaders/hearthling_shell.wgsl".into()
    }
    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
}

#[derive(Resource)]
struct Shared {
    flow: Handle<Image>,
    thinness_and_length: Handle<Image>,
    authored_lengths: Option<bool>,
    shells: BTreeMap<bevy::asset::AssetId<StandardMaterial>, Handle<Shell>>,
}
#[derive(Component)]
pub(super) struct Source {
    root: Entity,
    coat: Handle<StandardMaterial>,
    face: FaceMeshes,
    layers: [Option<Entity>; LAYERS],
}
impl Source {
    pub(super) fn new(root: Entity, coat: Handle<StandardMaterial>, face: FaceMeshes) -> Self {
        Self { root, coat, face, layers: [None; LAYERS] }
    }
}
#[derive(Component)]
#[require(NotShadowCaster)]
struct Layer;

pub(super) fn accepts_primitive(_lod: usize, _name: &str) -> bool {
    false
}

pub(super) fn install(app: &mut App, flow: Handle<Image>, thinness_and_length: Handle<Image>) {
    app.add_plugins(MaterialPlugin::<Shell>::default())
        .insert_resource(Shared { flow, thinness_and_length, authored_lengths: None, shells: BTreeMap::new() })
        .add_systems(PostUpdate, update.after(super::fur::update_wetness));
}

fn layer_tag(wet: u32, layer: usize, fade: f32) -> MeshTag {
    MeshTag(wet | (((layer + 1) as u32) << 8) | (((fade * 255.).round() as u32) << 12))
}
fn fade_at(d: f32) -> f32 {
    1. - island::atmosphere::smooth(FULL_DISTANCE, END_DISTANCE, d)
}
fn layer_fades(d: f32) -> [f32; LAYERS] {
    let (fade, alt) =
        (fade_at(d), fade_at(d) * (1. - island::atmosphere::smooth(HALF_LAYER_DISTANCE - 1., HALF_LAYER_DISTANCE, d)));
    std::array::from_fn(|l| if l % 2 == 0 { alt } else { fade })
}

fn closest_coats(candidates: impl Iterator<Item = (f32, Entity)>) -> [(f32, Entity); CLOSEST_COATS] {
    let limit = END_DISTANCE * END_DISTANCE;
    let mut closest = [(limit, Entity::PLACEHOLDER); CLOSEST_COATS];
    for c in candidates.filter(|(sq, _)| *sq < limit) {
        let i = closest.partition_point(|o| *o <= c);
        if i < CLOSEST_COATS {
            closest[i..].rotate_right(1);
            closest[i] = c;
        }
    }
    closest
}

#[allow(clippy::too_many_arguments)]
fn update(
    mut commands: Commands,
    mut shared: ResMut<Shared>,
    images: Res<Assets<Image>>,
    meshes: Res<Assets<Mesh>>,
    standard: Res<Assets<StandardMaterial>>,
    mut materials: ResMut<Assets<Shell>>,
    cameras: Query<(&Transform, &Projection), With<Fvr03ProductionVoxelCamera>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    roots: Query<&Transform, With<HearthlingVisual>>,
    mut sources: Query<(Entity, &Mesh3d, &SkinnedMesh, &MeshTag, &mut Source), Without<Layer>>,
    mut layers: Query<&mut MeshTag, With<Layer>>,
) {
    let Some(camera) = cameras.iter().next() else { return };
    if sources.is_empty() {
        return;
    }
    let eye = island::viewing_eye(camera.0, camera.1, terrain.as_ref().map(|t| t.0.surface().as_ref()));
    if shared.authored_lengths.is_none() {
        let Some(img) = images.get(&shared.thinness_and_length) else { return };
        shared.authored_lengths = Some(img.data.as_ref().is_some_and(|px| {
            matches!(img.texture_descriptor.format, TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb)
                && px.as_chunks::<4>().0.iter().any(|p| p[1] > 1 && p[1] != p[0])
        }));
    }
    let shared = &mut *shared;
    let closest = closest_coats(sources.iter().filter_map(|(e, _, _, _, s)| {
        let off = roots.get(s.root).ok()?.translation - eye;
        (off.dot(*camera.0.forward()) >= -0.5).then(|| (off.length_squared(), e))
    }));
    for (entity, mesh, skin, wetness, mut source) in &mut sources {
        let dist = closest.iter().find(|(_, n)| *n == entity).map_or(END_DISTANCE, |(sq, _)| sq.sqrt());
        if dist >= END_DISTANCE && source.layers == [None; LAYERS] {
            continue;
        }
        let mut spawned = source.layers;
        for (layer, (slot, fade)) in spawned.iter_mut().zip(layer_fades(dist)).enumerate() {
            if fade <= 0. {
                if let Some(id) = slot.take() {
                    commands.entity(id).try_despawn();
                }
                continue;
            }
            let tag = layer_tag(wetness.0, layer, fade);
            if let Some(mut cur) = slot.and_then(|id| layers.get_mut(id).ok()) {
                cur.set_if_neq(tag);
                continue;
            }
            let Some(coat) = standard.get(&source.coat) else { continue };
            let Some(dye) = coat.base_color_texture.as_ref() else { continue };
            let mat = shared.shells.entry(source.coat.id()).or_insert_with(|| {
                let t = coat.base_color.to_linear();
                materials.add(Shell {
                    base: StandardMaterial {
                        alpha_mode: AlphaMode::Blend,
                        opaque_render_method: OpaqueRendererMethod::Forward,
                        ..default()
                    },
                    extension: ShellExtension {
                        flow: shared.flow.clone(),
                        thinness_and_length: shared.thinness_and_length.clone(),
                        dye: dye.clone(),
                        pigment: Vec4::new(t.red, t.green, t.blue, t.alpha),
                        authored_lengths: u32::from(shared.authored_lengths == Some(true)),
                        face_clearance: source.face.clearance(&meshes),
                    },
                })
            });
            *slot = Some(
                commands
                    .spawn((
                        Layer,
                        mesh.clone(),
                        skin.clone(),
                        MeshMaterial3d(mat.clone()),
                        tag,
                        Transform::default(),
                        Visibility::Inherited,
                        Aabb::from_min_max(Vec3::splat(-3.1), Vec3::splat(3.1)),
                        bevy::picking::Pickable::IGNORE,
                        ChildOf(entity),
                    ))
                    .id(),
            );
        }
        if source.layers != spawned {
            source.layers = spawned;
        }
    }
}

#[cfg(test)]
#[test]
fn shell_tags_shadow_policy_and_distance_budget_work() {
    let tag = layer_tag(113, 7, 0.5).0;
    assert_eq!(
        (tag & 255, (tag >> 8) & 15, (tag >> 12) & 255, fade_at(FULL_DISTANCE), fade_at(END_DISTANCE)),
        (113, 8, 128, 1., 0.)
    );
    let mut world = World::new();
    assert!(
        world.spawn(Layer).contains::<NotShadowCaster>()
            && !ShellExtension::enable_shadows()
            && !ShellExtension::enable_prepass()
    );
    for lod in [0, 1, 2] {
        for n in [
            COAT_MATERIAL_NAMES[0],
            COAT_MATERIAL_NAMES[1],
            details::NOSE,
            details::CORNEA,
            "Norn Panda | Mouth and ivory",
            "Norn Panda | Whiskers",
        ] {
            assert!(!accepts_primitive(lod, n));
        }
    }
    let c = [8_f32, 18., 5., 7., 4.].map(|d| (d * d, world.spawn_empty().id()));
    assert!(closest_coats(c.into_iter()) == [c[4], c[2]] && closest_coats(c.into_iter().rev()) == [c[4], c[2]]);
    let active = |d| layer_fades(d).into_iter().filter(|&f| f > 0.).count();
    assert_eq!(
        (active(4.0), active(HALF_LAYER_DISTANCE), active(END_DISTANCE - 0.25), active(END_DISTANCE), active(25.0)),
        (8, 4, 4, 0, 0)
    );
}
