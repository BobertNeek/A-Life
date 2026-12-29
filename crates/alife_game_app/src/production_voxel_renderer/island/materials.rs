//! Display-only sky, water and authored prop materials driven by island climate.
use super::*;
use alife_world::ISLAND_DAY_TICKS;
use bevy::{
    asset::RenderAssetUsages,
    camera::{
        visibility::{NoFrustumCulling, VisibilityRange},
        Hdr,
    },
    color::Mix,
    image::ImageSampler,
    mesh::MeshVertexBufferLayoutRef,
    pbr::{Material, MaterialPipeline, MaterialPipelineKey, MaterialPlugin},
    render::render_resource::{
        AsBindGroup, Extent3d, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError, TextureDimension,
        TextureFormat,
    },
    shader::{Shader, ShaderDefVal, ShaderRef},
};

#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
pub(super) struct SkyLight {
    horizon: Vec4,
    zenith: Vec4,
    key_color: Vec4,
    key_direction: Vec4,
    weather: Vec4,
}

impl SkyLight {
    fn needs_update(&self, next: &Self) -> bool {
        if self.key_direction.distance_squared(next.key_direction) >= 0.000025 {
            return true;
        }
        let w = next.weather.zw();
        if self.weather.zw() == w {
            self.horizon.distance_squared(next.horizon) >= 0.000025
        } else {
            [Vec2::ZERO, Vec2::X, Vec2::Y].contains(&w) || (self.weather.zw() - w).abs().max_element() >= 1. / 64.
        }
    }
}

pub(in crate::production_voxel_renderer) fn install(app: &mut App) {
    app.add_plugins((
        MaterialPlugin::<Sky>::default(),
        MaterialPlugin::<Water>::default(),
        MaterialPlugin::<falls::Torrent>::default(),
    ));
    app.add_observer(register_bank_depth);
    rain::install(app);
    foliage::install(app);
    terrain_layers::install(app);
    illumination::install(app);
    sanctuary_render::install(app);
    super::opening::install(app);
    shoreline::install(app);
    hearthling::install_fur(app);
    app.add_systems(Last, refresh_range_indices).add_systems(PostUpdate, update_glow.after(super::atmosphere::sync));
    let _shader = app.world().resource::<AssetServer>().load("shaders/island_sky_light.wesl");
    app.insert_resource(SkyLibrary { _shader });
}

fn refresh_range_indices(
    changed: Query<(), Changed<VisibilityRange>>,
    mut removed: RemovedComponents<VisibilityRange>,
    mut ranged: Query<&mut Mesh3d, With<VisibilityRange>>,
) {
    if removed.read().count() > 0 || !changed.is_empty() {
        for mut m in &mut ranged {
            m.set_changed();
        }
    }
}

#[derive(Resource)]
struct SkyLibrary {
    _shader: Handle<Shader>,
}
// Dual-stage island shaders that neither sample shadows nor read Bevy's
// projection-specific depth helpers compile to identical WGSL across both
// camera projections. Dropping unused view/shadow defs lets ShaderCache reuse
// the compiled module for both projections while keeping vertex and fragment
// defs identical within each pipeline.
pub(super) fn strip_unshadowed_view_shader_defs(descriptor: &mut RenderPipelineDescriptor) {
    let strip = |defs: &mut Vec<ShaderDefVal>| {
        defs.retain(|def| {
            !matches!(
                def,
                ShaderDefVal::Bool(name, _)
                    if matches!(
                        name.as_ref(),
                        "VIEW_PROJECTION_PERSPECTIVE"
                            | "VIEW_PROJECTION_ORTHOGRAPHIC"
                            | "VIEW_PROJECTION_NONSTANDARD"
                            | "SHADOW_FILTER_METHOD_HARDWARE_2X2"
                            | "SHADOW_FILTER_METHOD_GAUSSIAN"
                            | "SHADOW_FILTER_METHOD_TEMPORAL"
                    )
            )
        });
    };
    strip(&mut descriptor.vertex.shader_defs);
    if let Some(fragment) = &mut descriptor.fragment {
        strip(&mut fragment.shader_defs);
    }
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct Sky {
    #[uniform(0)]
    light: SkyLight,
}
impl Material for Sky {
    fn vertex_shader() -> ShaderRef {
        "shaders/island_sky.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "shaders/island_sky.wesl".into()
    }
    fn enable_shadows() -> bool {
        false
    }
    fn enable_prepass() -> bool {
        false
    }
    fn specialize(
        _: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        strip_unshadowed_view_shader_defs(descriptor);
        Ok(())
    }
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub(super) struct Water {
    #[uniform(0)]
    light: SkyLight,
    #[uniform(1)]
    bounds: Vec4,
    #[uniform(2)]
    kind: u32,
    #[texture(3)]
    #[sampler(4)]
    heights: Handle<Image>,
    #[texture(5)]
    #[sampler(6)]
    edge: Option<Handle<Image>>,
    #[texture(7)]
    #[sampler(8)]
    detail: Option<Handle<Image>>,
    #[uniform(9)]
    has_detail: u32,
    #[uniform(10)]
    quality: u32,
    #[texture(11)]
    #[sampler(12)]
    waves: Handle<Image>,
}
impl Material for Water {
    fn fragment_shader() -> ShaderRef {
        "shaders/island_water.wesl".into()
    }
    fn alpha_mode(&self) -> AlphaMode {
        if self.kind == 0 {
            AlphaMode::Opaque
        } else {
            AlphaMode::Blend
        }
    }
    fn enable_shadows() -> bool {
        false
    }
    fn enable_prepass() -> bool {
        false
    }
}
impl Water {
    pub(super) fn bind_surface_detail(&mut self, edge: Option<Handle<Image>>, detail: Option<Handle<Image>>) {
        (self.edge, self.has_detail, self.detail) = (edge, u32::from(detail.is_some()), detail);
    }
}

#[derive(Resource)]
pub(super) struct IslandMaterials {
    pub(super) heights: Handle<Image>,
    pub(super) bounds: Vec4,
    sky: Handle<Sky>,
    waters: [Handle<Water>; 4],
    torrent: Handle<falls::Torrent>,
    light: Option<SkyLight>,
    emitters: Vec<Handle<Gltf>>,
    water_quality: u32,
}
impl IslandMaterials {
    pub(super) fn puddle(&self) -> Handle<Water> {
        self.waters[3].clone()
    }
    pub(super) fn freshwater(&self, wf: bool) -> Handle<Water> {
        self.waters[1 + usize::from(wf)].clone()
    }
}

type GlowMaterial = (&'static str, f32, f32);
const GLOW_ART: &[(&str, &[GlowMaterial])] = &[
    ("sanctuary/hearth_pavilion", &[("Cinder", 0.40, 1.)]),
    ("sanctuary/volcanic_emberstone", &[("MagmaCrust", 0.62, 0.70), ("LavaCore", 0.83, 1.), ("LiveCoals", 0.75, 1.)]),
    ("props/camp_lantern", &[("AmberGlass", 0.12, 1.16)]),
    ("props/egg_incubator_cradle", &[("AmberGlass", 0.12, 0.32)]),
    ("props/lantern_pear", &[("OrchardPear", 0.16, 1.37)]),
];

fn register_bank_depth(
    added: On<Add<MeshMaterial3d<Water>>>,
    materials: Option<Res<IslandMaterials>>,
    island: Option<Res<IslandAssets>>,
    mut parts: Query<(&MeshMaterial3d<Water>, &mut Mesh3d)>,
    transforms: bevy::transform::helper::TransformHelper,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let (Some(mats), Some(island), Ok((mat, mut h))) = (materials, island, parts.get_mut(added.entity)) else { return };
    if mat.0 != mats.waters[1] {
        return;
    }
    let (Some(src), Ok(pose)) = (meshes.get(&h.0), transforms.compute_global_transform(added.entity)) else { return };
    if let Some(m) = river_depth_mesh(src, &pose, &island.surface) {
        h.0 = meshes.add(m);
    }
}

fn river_depth_mesh(source: &Mesh, pose: &GlobalTransform, surface: &alife_world::TerrainSurface) -> Option<Mesh> {
    use bevy::mesh::VertexAttributeValues::{Float32x3, Float32x4};
    let Float32x3(pos) = source.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()? else { return None };
    let mut mesh = source.clone();
    let Float32x4(cols) = mesh.try_attribute_mut(Mesh::ATTRIBUTE_COLOR).ok()? else { return None };
    if pos.len() != cols.len() {
        return None;
    }
    for (pt, col) in pos.iter().zip(cols) {
        let p = pose.transform_point(Vec3::from_array(*pt));
        let depth = p.y - surface.bed_height(p.x, p.z)?;
        if col[3] != 1.0 || !depth.is_finite() {
            return None;
        }
        col[3] = -1.0 - depth.max(0.0);
    }
    mesh.asset_usage = RenderAssetUsages::RENDER_WORLD;
    Some(mesh)
}

fn read_water_quality(world: &World) -> u32 {
    use crate::player_settings::QualityLevel as Q;
    world.get_resource::<super::super::settings_runtime::GraphicsQualityRuntime>().map_or(2, |g| {
        match g.water_quality {
            Q::Low => 0,
            Q::Medium => 1,
            Q::High => 2,
            Q::Ultra => 3,
        }
    })
}

pub(super) fn spawn(world: &mut World, terrain: &alife_world::TerrainSurface, sea_size: Vec2, sea_center: Vec3) {
    let heights = world.resource_mut::<Assets<Image>>().add(terrain_heights(terrain));
    let bounds = Vec4::new(
        terrain.origin_x - terrain.spacing * 0.5,
        terrain.origin_z - terrain.spacing * 0.5,
        terrain.width as f32 * terrain.spacing,
        terrain.depth as f32 * terrain.spacing,
    );
    foliage::start(world, heights.clone(), bounds);
    let (wq, waves) = (read_water_quality(world), world.resource_mut::<Assets<Image>>().add(waves::texture()));
    let waters = {
        let mut wa = world.resource_mut::<Assets<Water>>();
        std::array::from_fn(|k| {
            wa.add(Water {
                light: default(),
                heights: heights.clone(),
                bounds,
                kind: k as u32,
                edge: None,
                detail: None,
                has_detail: 0,
                quality: wq,
                waves: waves.clone(),
            })
        })
    };
    let torrent =
        world.resource_mut::<Assets<falls::Torrent>>().add(falls::Torrent { light: default(), waves, quality: wq });
    falls::spawn(world, torrent.clone());
    let sky = world.resource_mut::<Assets<Sky>>().add(Sky { light: default() });
    let (sky_m, sea_m) = {
        let mut m = world.resource_mut::<Assets<Mesh>>();
        (m.add(Rectangle::new(2., 2.)), m.add(Plane3d::default().mesh().size(sea_size.x, sea_size.y)))
    };
    world.spawn((
        Name::new("Island atmosphere dome"),
        Mesh3d(sky_m),
        MeshMaterial3d(sky.clone()),
        NoFrustumCulling,
        NotShadowCaster,
        bevy::picking::Pickable::IGNORE,
        Fvr04ProductionRuntimeSceneRoot,
    ));
    world.spawn((
        Name::new("Island ocean"),
        Mesh3d(sea_m),
        MeshMaterial3d(waters[0].clone()),
        Transform::from_translation(sea_center),
        NotShadowCaster,
        bevy::picking::Pickable::IGNORE,
        Fvr04ProductionRuntimeSceneRoot,
    ));
    let emitters = GLOW_ART
        .iter()
        .map(|(p, _)| world.resource::<AssetServer>().load(format!("landscape/island-v2/{p}.glb")))
        .collect();
    world.insert_resource(IslandMaterials {
        heights,
        bounds,
        sky,
        waters,
        torrent,
        light: None,
        emitters,
        water_quality: wq,
    });
}

fn terrain_heights(surface: &alife_world::TerrainSurface) -> Image {
    let mut data = Vec::with_capacity(surface.width * surface.depth * 4);
    for row in 0..surface.depth {
        for col in 0..surface.width {
            let (x, z) =
                (surface.origin_x + col as f32 * surface.spacing, surface.origin_z + row as f32 * surface.spacing);
            let bed = surface.bed_height(x, z).unwrap_or(-24.);
            let [hi, lo] = (((bed + 128.) * 128.).clamp(0., 65_535.) as u16).to_be_bytes();
            let dry =
                surface.sample(x, z).is_some_and(|(h, [dx, dz])| bed > 0.72 && h <= bed && dx * dx + dz * dz < 1.12);
            data.extend_from_slice(&[hi, lo, if dry { 255 } else { 0 }, 255]);
        }
    }
    for row in alife_world::island_dressing::island_dressing() {
        let radius = match row.kind.as_str() {
            "hearth_pavilion" => 5.5,
            "ancient_mother_tree" => 8.0,
            "hearth_oak" | "river_willow" | "autumn_maple" => 5.0,
            "highland_pine" | "silver_birch" | "coastal_cypress" => 3.8,
            "mossy_boulder_a" | "mossy_boulder_b" | "lineage_shrine" => 2.8,
            "garden_bed_wood" | "woven_nest_bed" => 1.8,
            n if n.ends_with("_tree") => 3.0,
            _ => continue,
        } * row.scale;
        let (x, z, r) = (
            (row.position[0] - surface.origin_x) / surface.spacing,
            (row.position[2] - surface.origin_z) / surface.spacing,
            radius / surface.spacing,
        );
        for j in (z - r).max(0.) as usize..=((z + r) as usize).min(surface.depth - 1) {
            for i in (x - r).max(0.) as usize..=((x + r) as usize).min(surface.width - 1) {
                let d2 = ((i as f32 - x).powi(2) + (j as f32 - z).powi(2)) / (r * r);
                let a = &mut data[(j * surface.width + i) * 4 + 3];
                *a = (*a).min((255.0 * (1.0 - (1.0 - d2).max(0.).powi(2))) as u8);
            }
        }
    }
    let mut img = Image::new(
        Extent3d { width: surface.width as u32, height: surface.depth as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    img.sampler = ImageSampler::linear();
    img
}

pub(super) fn mark_banks(
    images: &mut Assets<Image>,
    mat: &IslandMaterials,
    water: &super::water_surface::BakedWater,
    surface: &alife_world::TerrainSurface,
) {
    let Some(mut image) = images.get_mut(&mat.heights) else { return };
    let Some(data) = image.data.as_mut() else { return };
    for (cell, px) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        if px[2] == 0 {
            continue;
        }
        let level = water.height(Vec2::new(
            surface.origin_x + (cell % surface.width) as f32 * surface.spacing,
            surface.origin_z + (cell / surface.width) as f32 * surface.spacing,
        ));
        if level.is_finite() {
            px[2] = (255.0
                * super::atmosphere::smooth(
                    -0.04,
                    0.48,
                    u16::from_be_bytes([px[0], px[1]]) as f32 / 128. - 128. - level,
                )) as u8;
        }
    }
}

pub(super) fn sync(world: &mut World, tick_of_day: u32, rain_mist: Vec2, horizon: Color, sun: Color, direction: Vec3) {
    use crate::player_settings::QualityLevelWithOff as Q;
    let orbit = (tick_of_day as f32 / ISLAND_DAY_TICKS as f32 - 0.25) * std::f32::consts::TAU;
    let (day, twi, [rain, mist]) = (
        super::atmosphere::smooth(-0.15, 0.23, orbit.sin()),
        (1. - super::atmosphere::smooth(0.02, 0.42, orbit.sin().abs()))
            * super::atmosphere::smooth(-0.25, 0.03, orbit.sin()),
        rain_mist.to_array(),
    );
    let zenith = Color::srgb(0.025, 0.037, 0.145)
        .mix(&Color::srgb(0.22, 0.43, 0.69), day)
        .mix(&Color::srgb(0.30, 0.28, 0.56), twi * 0.74)
        .mix(&Color::srgb(0.22, 0.28, 0.37), rain);
    let impacts =
        world.get_resource::<super::super::settings_runtime::GraphicsQualityRuntime>().map_or(1., |g| {
            match g.effects_quality {
                Q::Off | Q::Low => 0.,
                Q::Medium => 0.6,
                Q::High => 1.,
            }
        });
    let cv = |c: Color| {
        let l = c.to_linear();
        Vec4::new(l.red, l.green, l.blue, l.alpha)
    };
    let light = SkyLight {
        horizon: cv(horizon),
        zenith: cv(zenith),
        key_color: cv(sun),
        key_direction: direction.normalize().extend(impacts),
        weather: Vec4::new(day, twi, rain, mist),
    };
    let wq = read_water_quality(world);
    let Some(prev) = world.get_resource::<IslandMaterials>() else { return };
    let (qc, lc) = (prev.water_quality != wq, prev.light.is_none_or(|old| old.needs_update(&light)));
    if !qc && !lc {
        return;
    }
    let (sky, waters, torrent) = (prev.sky.clone(), prev.waters.clone(), prev.torrent.clone());
    let mut res = world.resource_mut::<IslandMaterials>();
    if qc {
        res.water_quality = wq;
    }
    if lc {
        res.light = Some(light);
    }
    if let Some(mut f) = world.resource_mut::<Assets<falls::Torrent>>().get_mut(&torrent) {
        if qc {
            f.quality = wq;
        }
        if lc {
            f.light = light;
        }
    }
    if lc {
        if let Some(mut s) = world.resource_mut::<Assets<Sky>>().get_mut(&sky) {
            s.light = light;
        }
    }
    let mut wa = world.resource_mut::<Assets<Water>>();
    for w in waters {
        if let Some(mut a) = wa.get_mut(&w) {
            if qc {
                a.quality = wq;
            }
            if lc {
                a.light = light;
            }
        }
    }
}

fn update_glow(
    island: Option<Res<IslandMaterials>>,
    gltfs: Option<Res<Assets<Gltf>>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut authored: Local<BTreeMap<AssetId<StandardMaterial>, LinearRgba>>,
    mut pbr: GltfMaterials,
) {
    let (Some(island), Some(gltfs)) = (island, gltfs) else { return };
    let Some(light) = island.light else { return };
    let dark = 1. - light.weather.x * (1. - 0.40 * light.weather.y);
    for (handle, (path, recipes)) in island.emitters.iter().zip(GLOW_ART) {
        let Some(gltf) = gltfs.get(handle) else { continue };
        if let Some((n, r, mt)) = match *path {
            "props/camp_lantern" => Some(("Iron", 1., 0.62)),
            "props/egg_incubator_cradle" => Some(("AmberGlass", 1.35, 1.)),
            "props/lantern_pear" => Some(("OrchardPear", 1.28, 1.)),
            _ => None,
        } {
            if let Some(id) = gltf.named_materials.get(n) {
                let id = pbr.standard(id);
                if materials.get(id).is_some_and(|m| {
                    m.metallic_roughness_texture.is_some() && (m.perceptual_roughness != r || m.metallic != mt)
                }) {
                    if let Some(mut m) = materials.get_mut(id) {
                        (m.perceptual_roughness, m.metallic) = (r, mt);
                    }
                }
            }
        }
        for &(mat_name, dl, ev) in *recipes {
            let Some(id) = gltf.named_materials.get(mat_name) else { continue };
            let id = pbr.standard(id);
            let Some(mat) = materials.get(id) else { continue };
            let (orig, k) = (*authored.entry(id.id()).or_insert(mat.emissive), dl + dark * (ev - dl));
            let glow = LinearRgba::rgb(orig.red * k, orig.green * k, orig.blue * k);
            if mat.emissive != glow {
                if let Some(mut m) = materials.get_mut(id) {
                    m.emissive = glow;
                }
            }
        }
    }
}

pub(super) fn enable_hdr(e: &mut EntityWorldMut) {
    illumination::enable(e);
    use bevy::post_process::bloom::{Bloom, BloomPrefilter};
    e.insert((
        Hdr,
        Bloom {
            intensity: 0.095,
            low_frequency_boost: 0.31,
            prefilter: BloomPrefilter { threshold: 1.25, threshold_softness: 0.66 },
            ..Bloom::NATURAL
        },
    ));
}
pub(super) fn disable_hdr(e: &mut EntityWorldMut) {
    illumination::disable(e);
    e.remove::<(Hdr, bevy::post_process::bloom::Bloom)>();
}

#[cfg(test)]
pub(in crate::production_voxel_renderer) fn filter_terrain_texture(img: &mut Image) {
    filter_terrain_texture_with_anisotropy(img, 8);
}

pub(in crate::production_voxel_renderer) fn filter_terrain_texture_with_anisotropy(image: &mut Image, aniso: u16) {
    use bevy::image::{ImageFilterMode, ImageSamplerDescriptor};
    let d = &mut image.texture_descriptor;
    if d.mip_level_count == 1
        && matches!(d.format, TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb)
        && d.size.depth_or_array_layers == 1
    {
        if let Some(bytes) = image.data.as_mut() {
            let (mut w, mut h, mut prev) = (d.size.width as usize, d.size.height as usize, 0);
            while w > 1 || h > 1 {
                let (nw, nh, start, right, below) =
                    ((w / 2).max(1), (h / 2).max(1), bytes.len(), usize::from(w > 1) * 4, usize::from(h > 1) * w * 4);
                bytes.reserve(nw * nh * 4);
                for y in 0..nh {
                    for x in 0..nw {
                        let a = prev + (2 * y * w + 2 * x) * 4;
                        for c in 0..4 {
                            let i = a + c;
                            bytes.push(
                                ((u16::from(bytes[i])
                                    + u16::from(bytes[i + right])
                                    + u16::from(bytes[i + below])
                                    + u16::from(bytes[i + right + below])
                                    + 2)
                                    / 4) as u8,
                            );
                        }
                    }
                }
                (w, h, prev) = (nw, nh, start);
                d.mip_level_count += 1;
            }
        }
    }
    let mut s = match &image.sampler {
        ImageSampler::Descriptor(e) => e.clone(),
        ImageSampler::Default => ImageSamplerDescriptor::linear(),
    };
    (s.mag_filter, s.min_filter, s.mipmap_filter, s.anisotropy_clamp) =
        (ImageFilterMode::Linear, ImageFilterMode::Linear, ImageFilterMode::Linear, aniso.clamp(1, 16));
    image.sampler = ImageSampler::Descriptor(s);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sky_updates_river_depth_bridge_bed_and_mip_generation() {
        let pal =
            |w: Vec2| SkyLight { weather: Vec4::new(1., 0., w.x, w.y), horizon: w.extend(0.).extend(1.), ..default() };
        let mut up = pal(Vec2::ZERO);
        for end in [Vec2::X, Vec2::Y, Vec2::ZERO] {
            let (start, mut writes) = (up.weather.zw(), 0);
            for f in 1..=300 {
                let next = pal(start.lerp(end, atmosphere::smooth(0., 1., f as f32 / 300.)));
                if up.needs_update(&next) {
                    up = next;
                    writes += 1;
                }
                assert!((up.weather.zw() - next.weather.zw()).abs().max_element() < 1. / 64.);
            }
            assert!((1..=64).contains(&writes) && up.weather.zw() == end && !up.needs_update(&pal(end)));
        }
        let terrain = alife_world::island_v2_terrain();
        let surf = terrain.surface();
        let mut src = Mesh::new(bevy::mesh::PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[40.039555, 17.962975, 0.6645557]]);
        assert!(river_depth_mesh(&src, &GlobalTransform::IDENTITY, surf).is_none());
        let color = [0.2, 0.4, 0.6, 1.0];
        src.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![color]);
        let col0 = |m: &Mesh| {
            let bevy::mesh::VertexAttributeValues::Float32x4(c) = m.attribute(Mesh::ATTRIBUTE_COLOR).unwrap() else {
                panic!()
            };
            c[0]
        };
        for lift in [0.0, 0.5] {
            let pk = col0(&river_depth_mesh(&src, &GlobalTransform::from_translation(Vec3::Y * lift), surf).unwrap());
            assert!(pk[..3] == color[..3] && (pk[3] + 1.0 + lift).abs() < 0.0001);
        }
        assert_eq!(col0(&src), color);
        let map = terrain_heights(surf);
        let bytes = map.data.as_deref().unwrap();
        let (col, row) = (
            ((15.0 - surf.origin_x) / surf.spacing).round() as usize,
            ((130.0 - surf.origin_z) / surf.spacing).round() as usize,
        );
        let (x, z) = (surf.origin_x + col as f32 * surf.spacing, surf.origin_z + row as f32 * surf.spacing);
        let (bed, off) = (surf.bed_height(x, z).unwrap(), (row * surf.width + col) * 4);
        assert!(
            surf.height(x, z).unwrap() > bed + 1.
                && ((u16::from_be_bytes([bytes[off], bytes[off + 1]]) as f32 / 128. - 128.) - bed).abs() <= 1. / 128.
                && bytes[off + 2] == 0
        );
        let px = [41, 63, 127, 255].repeat(8);
        let mut tex = Image::new(
            Extent3d { width: 4, height: 2, depth_or_array_layers: 1 },
            TextureDimension::D2,
            px.clone(),
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::RENDER_WORLD,
        );
        filter_terrain_texture(&mut tex);
        assert_eq!(
            (tex.texture_descriptor.mip_level_count, tex.data.as_deref().unwrap()),
            (3, [41, 63, 127, 255].repeat(11).as_slice())
        );
        filter_terrain_texture(&mut tex);
        assert_eq!(
            (tex.texture_descriptor.mip_level_count, &tex.data.as_deref().unwrap()[..px.len()]),
            (3, px.as_slice())
        );

        let make_desc = |proj: &'static str, shadow: &'static str| {
            let defs = vec![
                ShaderDefVal::from("DISTANCE_FOG"),
                ShaderDefVal::from(proj),
                ShaderDefVal::from(shadow),
                ShaderDefVal::UInt("MATERIAL_BIND_GROUP".into(), 3),
            ];
            RenderPipelineDescriptor {
                vertex: bevy::render::render_resource::VertexState { shader_defs: defs.clone(), ..default() },
                fragment: Some(bevy::render::render_resource::FragmentState { shader_defs: defs, ..default() }),
                ..default()
            }
        };
        let mut persp = make_desc("VIEW_PROJECTION_PERSPECTIVE", "SHADOW_FILTER_METHOD_HARDWARE_2X2");
        let mut ortho = make_desc("VIEW_PROJECTION_ORTHOGRAPHIC", "SHADOW_FILTER_METHOD_GAUSSIAN");
        let mut ultra = make_desc("VIEW_PROJECTION_NONSTANDARD", "SHADOW_FILTER_METHOD_TEMPORAL");
        strip_unshadowed_view_shader_defs(&mut persp);
        strip_unshadowed_view_shader_defs(&mut ortho);
        strip_unshadowed_view_shader_defs(&mut ultra);
        assert_eq!(persp.vertex.shader_defs, ortho.vertex.shader_defs);
        assert_eq!(persp.vertex.shader_defs, ultra.vertex.shader_defs);
        assert_eq!(persp.vertex.shader_defs, persp.fragment.as_ref().unwrap().shader_defs);
        assert_eq!(persp.fragment.as_ref().unwrap().shader_defs, ortho.fragment.as_ref().unwrap().shader_defs);
        assert_eq!(persp.fragment.as_ref().unwrap().shader_defs, ultra.fragment.as_ref().unwrap().shader_defs);
        assert_eq!(
            persp.vertex.shader_defs,
            vec![ShaderDefVal::from("DISTANCE_FOG"), ShaderDefVal::UInt("MATERIAL_BIND_GROUP".into(), 3)]
        );
    }
}
