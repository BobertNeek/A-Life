//! Close-up fur volume over the authored coat. Shells reuse the posed skin
//! and its textures, with layer, wetness and distance fade in the mesh tag.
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
    fn around(bounds: Option<Aabb>, padding: Vec3) -> Self {
        bounds.map_or(
            Self {
                center: Vec4::ZERO,
                radii: Vec4::ONE,
            },
            |bounds| Self {
                center: Vec3::from(bounds.center).extend(1.),
                radii: (Vec3::from(bounds.half_extents) + padding).extend(0.),
            },
        )
    }
}

#[derive(Clone)]
pub(super) struct FaceMeshes {
    pub(super) nose: Option<Handle<Mesh>>,
    pub(super) corneas: Option<Handle<Mesh>>,
}

impl FaceMeshes {
    fn clearance(&self, meshes: &Assets<Mesh>) -> [FurClearance; 3] {
        let nose = self
            .nose
            .as_ref()
            .and_then(|mesh| meshes.get(mesh))
            .and_then(MeshAabb::compute_aabb);
        let eye_padding = Vec3::new(0.030, 0.028, 0.053);
        let mut eye_bounds = [None; 2];
        let corneas = self.corneas.as_ref().and_then(|handle| {
            let mesh = meshes.get(handle)?;
            let positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()?;
            Some((mesh.compute_aabb()?, positions))
        });
        if let Some((bounds, positions)) = corneas {
            // Both corneas share one primitive in the authored pose.
            let mut min = [Vec3::splat(f32::INFINITY); 2];
            let mut max = [Vec3::splat(f32::NEG_INFINITY); 2];
            for position in positions {
                let p = Vec3::from_array(*position);
                let eye = usize::from(p.x > bounds.center.x);
                min[eye] = min[eye].min(p);
                max[eye] = max[eye].max(p);
            }
            eye_bounds = std::array::from_fn(|eye| {
                min[eye]
                    .is_finite()
                    .then(|| Aabb::from_min_max(min[eye], max[eye]))
            });
        }
        [
            FurClearance::around(nose, Vec3::new(0.026, 0.025, 0.053)),
            FurClearance::around(eye_bounds[0], eye_padding),
            FurClearance::around(eye_bounds[1], eye_padding),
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
        Self {
            root,
            coat,
            face,
            layers: [None; LAYERS],
        }
    }
}

#[derive(Component)]
#[require(NotShadowCaster)]
struct Layer;

pub(super) fn accepts_primitive(_lod: usize, _name: &str) -> bool {
    // Norn Panda carries sculpted, rigged, spring-driven alpha-cutout fur cards
    // ("Norn Panda | Masked fur"), so layered fur shells are unnecessary overdraw.
    false
}

pub(super) fn install(app: &mut App, flow: Handle<Image>, thinness_and_length: Handle<Image>) {
    app.add_plugins(MaterialPlugin::<Shell>::default())
        .insert_resource(Shared {
            flow,
            thinness_and_length,
            authored_lengths: None,
            shells: BTreeMap::new(),
        })
        .add_systems(PostUpdate, update.after(super::fur::update_wetness));
}

fn layer_tag(wetness: u32, layer: usize, fade: f32) -> MeshTag {
    MeshTag(wetness | (((layer + 1) as u32) << 8) | (((fade * 255.).round() as u32) << 12))
}

fn fade_at(distance: f32) -> f32 {
    1. - island::atmosphere::smooth(FULL_DISTANCE, END_DISTANCE, distance)
}

fn layer_fades(distance: f32) -> [f32; LAYERS] {
    let fade = fade_at(distance);
    let alternate = fade
        * (1.
            - island::atmosphere::smooth(HALF_LAYER_DISTANCE - 1., HALF_LAYER_DISTANCE, distance));
    std::array::from_fn(|layer| if layer % 2 == 0 { alternate } else { fade })
}

fn closest_coats(
    candidates: impl Iterator<Item = (f32, Entity)>,
) -> [(f32, Entity); CLOSEST_COATS] {
    let limit = END_DISTANCE * END_DISTANCE;
    let mut closest = [(limit, Entity::PLACEHOLDER); CLOSEST_COATS];
    for candidate in candidates.filter(|(squared, _)| *squared < limit) {
        let index = closest.partition_point(|other| *other <= candidate);
        if index < CLOSEST_COATS {
            closest[index..].rotate_right(1);
            closest[index] = candidate;
        }
    }
    closest
}

#[allow(
    clippy::too_many_arguments,
    reason = "Separate ECS accesses avoid mutating source meshes"
)]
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
    let Some(camera) = cameras.iter().next() else {
        return;
    };
    let eye = island::viewing_eye(
        camera.0,
        camera.1,
        terrain.as_ref().map(|t| t.0.surface().as_ref()),
    );
    if shared.authored_lengths.is_none() {
        let Some(image) = images.get(&shared.thinness_and_length) else {
            return;
        };
        // The original thinness PNG was grayscale. Its RGBA expansion has the
        // same red and green, unlike the independently authored length mask.
        let authored = image.data.as_ref().is_some_and(|pixels| {
            matches!(
                image.texture_descriptor.format,
                TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb
            ) && pixels
                .chunks_exact(4)
                .any(|pixel| pixel[1] > 1 && pixel[1] != pixel[0])
        });
        shared.authored_lengths = Some(authored);
    }
    let shared = &mut *shared;
    let closest = closest_coats(sources.iter().filter_map(|(entity, _, _, _, source)| {
        let pose = roots.get(source.root).ok()?;
        let offset = pose.translation - eye;
        (offset.dot(*camera.0.forward()) >= -0.5).then(|| (offset.length_squared(), entity))
    }));
    for (entity, mesh, skin, wetness, mut source) in &mut sources {
        let distance = closest
            .iter()
            .find(|(_, nearest)| *nearest == entity)
            .map_or(END_DISTANCE, |(squared, _)| squared.sqrt());
        if distance >= END_DISTANCE && source.layers == [None; LAYERS] {
            continue;
        }
        let mut spawned = source.layers;
        for (layer, (slot, fade)) in spawned.iter_mut().zip(layer_fades(distance)).enumerate() {
            if fade <= 0. {
                if let Some(id) = slot.take() {
                    commands.entity(id).try_despawn();
                }
                continue;
            }
            let tag = layer_tag(wetness.0, layer, fade);
            if let Some(mut current) = slot.and_then(|id| layers.get_mut(id).ok()) {
                current.set_if_neq(tag);
                continue;
            }
            let Some(coat) = standard.get(&source.coat) else {
                continue;
            };
            let Some(dye) = coat.base_color_texture.as_ref() else {
                continue;
            };
            let material = shared.shells.entry(source.coat.id()).or_insert_with(|| {
                let tint = coat.base_color.to_linear();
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
                        pigment: Vec4::new(tint.red, tint.green, tint.blue, tint.alpha),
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
                        MeshMaterial3d(material.clone()),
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
fn shell_tags_keep_wetness_layer_and_fade_independent() {
    let tag = layer_tag(113, 7, 0.5).0;
    assert_eq!(tag & 255, 113);
    assert_eq!((tag >> 8) & 15, 8);
    assert_eq!((tag >> 12) & 255, 128);
    assert_eq!(fade_at(FULL_DISTANCE), 1.);
    assert_eq!(fade_at(END_DISTANCE), 0.);
}

#[cfg(test)]
#[test]
fn shell_layers_cannot_cast_shadows_and_stay_off_when_masked_fur_cards_are_used() {
    let mut world = World::new();
    assert!(world.spawn(Layer).contains::<NotShadowCaster>());
    assert!(!ShellExtension::enable_shadows());
    assert!(!ShellExtension::enable_prepass());
    for lod in [0, 1, 2] {
        for name in [
            COAT_MATERIAL_NAMES[0],
            COAT_MATERIAL_NAMES[1],
            details::NOSE,
            details::CORNEA,
            "Norn Panda | Mouth and ivory",
            "Norn Panda | Whiskers",
        ] {
            assert!(!accepts_primitive(lod, name), "lod {lod} {name}");
        }
    }
}

#[cfg(test)]
#[test]
fn shell_budget_caps_the_two_nearest_coats_and_drops_to_four_then_zero_layers() {
    let mut world = World::new();
    let candidates =
        [8_f32, 18., 5., 7., 4.].map(|distance| (distance * distance, world.spawn_empty().id()));
    assert_eq!(
        closest_coats(candidates.into_iter()),
        [candidates[4], candidates[2]]
    );
    assert_eq!(
        closest_coats(candidates.into_iter().rev()),
        [candidates[4], candidates[2]]
    );
    let active = |distance| {
        layer_fades(distance)
            .into_iter()
            .filter(|&fade| fade > 0.)
            .count()
    };
    assert_eq!(active(4.0), 8);
    assert_eq!(active(HALF_LAYER_DISTANCE), 4);
    assert_eq!(active(END_DISTANCE - 0.25), 4);
    assert_eq!(active(END_DISTANCE), 0);
    assert_eq!(active(25.0), 0);
}
