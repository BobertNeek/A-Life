//! Display-only sky and water driven by the island's authoritative climate.
use super::*;
use alife_world::{IslandClimate, IslandWeather, ISLAND_DAY_TICKS};
use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::NoFrustumCulling,
    image::ImageSampler,
    pbr::{Material, MaterialPlugin},
    render::{
        alpha::AlphaMode,
        render_resource::{AsBindGroup, Extent3d, ShaderType, TextureDimension, TextureFormat},
        view::Hdr,
    },
    shader::{Shader, ShaderRef},
};

#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
pub(super) struct SkyLight {
    horizon: Vec4,
    zenith: Vec4,
    key_color: Vec4,
    key_direction: Vec4,
    // Daylight, twilight, overcast, mist.
    weather: Vec4,
}

pub(in crate::production_voxel_renderer) fn install(app: &mut App) {
    app.add_plugins((
        MaterialPlugin::<Sky>::default(),
        MaterialPlugin::<Water>::default(),
        MaterialPlugin::<falls::Torrent>::default(),
    ));
    rain::install(app);
    foliage::install(app);
    terrain_layers::install(app);
    illumination::install(app);
    sanctuary_render::install(app);
    shoreline::install(app);
    hearthling::install_fur(app);
    app.add_systems(
        bevy::prelude::PostUpdate,
        update_glow.after(super::atmosphere::sync),
    );
    let shader = app
        .world()
        .resource::<AssetServer>()
        .load("shaders/island_sky_light.wgsl");
    app.insert_resource(SkyLibrary { _shader: shader });
}

#[derive(Resource)]
struct SkyLibrary {
    _shader: Handle<Shader>,
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct Sky {
    #[uniform(0)]
    light: SkyLight,
}

impl Material for Sky {
    fn vertex_shader() -> ShaderRef {
        "shaders/island_sky.wgsl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "shaders/island_sky.wgsl".into()
    }
    fn enable_shadows() -> bool {
        false
    }
    fn enable_prepass() -> bool {
        false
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
        "shaders/island_water.wgsl".into()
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

struct Emission {
    material: &'static str,
    daylight: f32,
    evening: f32,
}

const GLOW_ART: &[(&str, &[Emission])] = &[
    (
        "sanctuary/hearth_pavilion",
        &[Emission {
            material: "Cinder",
            daylight: 0.40,
            evening: 1.,
        }],
    ),
    (
        "sanctuary/volcanic_emberstone",
        &[
            Emission {
                material: "LavaCore",
                daylight: 0.83,
                evening: 1.,
            },
            Emission {
                material: "LiveCoals",
                daylight: 0.75,
                evening: 1.,
            },
        ],
    ),
    (
        "props/camp_lantern",
        &[Emission {
            material: "AmberGlass",
            daylight: 0.12,
            evening: 1.3,
        }],
    ),
    (
        "props/egg_incubator_cradle",
        &[Emission {
            material: "AmberGlass",
            daylight: 0.32,
            evening: 0.42,
        }],
    ),
    (
        "props/lantern_pear",
        &[Emission {
            material: "OrchardPear",
            daylight: 0.16,
            evening: 1.37,
        }],
    ),
];

impl IslandMaterials {
    pub(super) fn puddle(&self) -> Handle<Water> {
        self.waters[3].clone()
    }

    pub(super) fn freshwater(&self, waterfall: bool) -> Handle<Water> {
        self.waters[1 + usize::from(waterfall)].clone()
    }
}

impl Water {
    pub(super) fn bind_surface_detail(
        &mut self,
        edge: Option<Handle<Image>>,
        detail: Option<Handle<Image>>,
    ) {
        self.edge = edge;
        self.has_detail = u32::from(detail.is_some());
        self.detail = detail;
    }
}

pub(super) fn spawn(
    world: &mut World,
    terrain: &alife_world::TerrainSurface,
    sea_size: Vec2,
    sea_center: Vec3,
) {
    let heights = world
        .resource_mut::<Assets<Image>>()
        .add(terrain_heights(terrain));
    let bounds = Vec4::new(
        terrain.origin_x - terrain.spacing * 0.5,
        terrain.origin_z - terrain.spacing * 0.5,
        terrain.width as f32 * terrain.spacing,
        terrain.depth as f32 * terrain.spacing,
    );
    foliage::start(world, heights.clone(), bounds);
    let water_quality = world
        .get_resource::<super::super::settings_runtime::GraphicsQualityRuntime>()
        .map_or(2_u32, |g| match g.water_quality {
            crate::player_settings::QualityLevel::Low => 0,
            crate::player_settings::QualityLevel::Medium => 1,
            crate::player_settings::QualityLevel::High => 2,
            crate::player_settings::QualityLevel::Ultra => 3,
        });
    let waves = world.resource_mut::<Assets<Image>>().add(waves::texture());
    let mut water_assets = world.resource_mut::<Assets<Water>>();
    let waters = std::array::from_fn(|kind| {
        water_assets.add(Water {
            light: default(),
            heights: heights.clone(),
            bounds,
            kind: kind as u32,
            edge: None,
            detail: None,
            has_detail: 0,
            quality: water_quality,
            waves: waves.clone(),
        })
    });
    let torrent = world
        .resource_mut::<Assets<falls::Torrent>>()
        .add(falls::Torrent {
            light: default(),
            waves,
            quality: water_quality,
        });
    falls::spawn(world, torrent.clone());
    let sky = world
        .resource_mut::<Assets<Sky>>()
        .add(Sky { light: default() });
    let mut meshes = world.resource_mut::<Assets<Mesh>>();
    let sky_mesh = meshes.add(Rectangle::new(2., 2.));
    let sea_mesh = meshes.add(Plane3d::default().mesh().size(sea_size.x, sea_size.y));
    world.spawn((
        Name::new("Island atmosphere dome"),
        Mesh3d(sky_mesh),
        MeshMaterial3d(sky.clone()),
        NoFrustumCulling,
        NotShadowCaster,
        bevy::picking::Pickable::IGNORE,
        Fvr04ProductionRuntimeSceneRoot,
    ));
    world.spawn((
        Name::new("Island ocean"),
        Mesh3d(sea_mesh),
        MeshMaterial3d(waters[0].clone()),
        Transform::from_translation(sea_center),
        NotShadowCaster,
        bevy::picking::Pickable::IGNORE,
        Fvr04ProductionRuntimeSceneRoot,
    ));
    let server = world.resource::<AssetServer>();
    let emitters = GLOW_ART
        .iter()
        .map(|(path, _)| server.load(format!("landscape/island-v2/{path}.glb")))
        .collect();
    world.insert_resource(IslandMaterials {
        heights,
        bounds,
        sky,
        waters,
        torrent,
        light: None,
        emitters,
        water_quality,
    });
}

fn terrain_heights(surface: &alife_world::TerrainSurface) -> Image {
    let mut data = Vec::with_capacity((surface.width * surface.depth * 4) as usize);
    for row in 0..surface.depth {
        for col in 0..surface.width {
            let x = surface.origin_x + col as f32 * surface.spacing;
            let z = surface.origin_z + row as f32 * surface.spacing;
            // Water depth and foliage placement need the bare river bed.
            // The walkable surface includes the arch of the wooden bridge.
            let bed = surface.bed_height(x, z).unwrap_or(-24.);
            let packed = ((bed + 128.) * 128.).clamp(0., 65_535.) as u16;
            let [hi, lo] = packed.to_be_bytes();
            let dry = surface.sample(x, z).is_some_and(|(height, [dx, dz])| {
                bed > 0.72 && height <= bed && dx * dx + dz * dz < 1.12
            });
            data.extend_from_slice(&[hi, lo, if dry { 255 } else { 0 }, 255]);
        }
    }
    // The spare channel carries a soft footprint for static scenery. Bake once
    // in the height grid so soil and grass agree even beyond shadow cascades.
    for row in alife_world::island_dressing::island_dressing() {
        let radius = match row.kind.as_str() {
            "hearth_pavilion" => 5.5,
            "ancient_mother_tree" => 8.0,
            "hearth_oak" | "river_willow" | "autumn_maple" => 5.0,
            "highland_pine" | "silver_birch" | "coastal_cypress" => 3.8,
            "mossy_boulder_a" | "mossy_boulder_b" | "lineage_shrine" => 2.8,
            "garden_bed_wood" | "woven_nest_bed" => 1.8,
            name if name.ends_with("_tree") => 3.0,
            _ => continue,
        } * row.scale;
        let x = (row.position[0] - surface.origin_x) / surface.spacing;
        let z = (row.position[2] - surface.origin_z) / surface.spacing;
        let r = radius / surface.spacing;
        for j in (z - r).max(0.) as usize..=((z + r) as usize).min(surface.depth - 1) {
            for i in (x - r).max(0.) as usize..=((x + r) as usize).min(surface.width - 1) {
                let d2 = ((i as f32 - x).powi(2) + (j as f32 - z).powi(2)) / (r * r);
                let open = 1.0 - (1.0 - d2).max(0.).powi(2);
                let alpha = &mut data[(j * surface.width + i) * 4 + 3];
                *alpha = (*alpha).min((255.0 * open) as u8);
            }
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: surface.width as u32,
            height: surface.depth as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::linear();
    image
}

// Reuse the water triangles projected during scene registration. A positive
// altitude alone cannot distinguish dry grass from a high mountain lake.
pub(super) fn mark_banks(
    images: &mut Assets<Image>,
    material: &IslandMaterials,
    water: &super::water_surface::BakedWater,
    surface: &alife_world::TerrainSurface,
) {
    let Some(data) = images
        .get_mut(&material.heights)
        .and_then(|image| image.data.as_mut())
    else {
        return;
    };
    for (cell, pixel) in data.chunks_exact_mut(4).enumerate() {
        if pixel[2] == 0 {
            continue;
        }
        let x = surface.origin_x + (cell % surface.width) as f32 * surface.spacing;
        let z = surface.origin_z + (cell / surface.width) as f32 * surface.spacing;
        let at = Vec2::new(x, z);
        let level = water.height(at);
        if level.is_finite() {
            let ground = u16::from_be_bytes([pixel[0], pixel[1]]) as f32 / 128.0 - 128.0;
            pixel[2] = (255.0 * super::atmosphere::smooth(-0.04, 0.48, ground - level)) as u8;
        }
    }
}

pub(super) fn sync(
    world: &mut World,
    climate: IslandClimate,
    horizon: Color,
    sun: Color,
    direction: Vec3,
) {
    use bevy::color::Mix;

    let orbit =
        (climate.tick_of_day as f32 / ISLAND_DAY_TICKS as f32 - 0.25) * std::f32::consts::TAU;
    let day = super::atmosphere::smooth(-0.15, 0.23, orbit.sin());
    let twilight = (1. - super::atmosphere::smooth(0.02, 0.42, orbit.sin().abs()))
        * super::atmosphere::smooth(-0.25, 0.03, orbit.sin());
    let rain = if climate.weather == IslandWeather::Rain {
        1.
    } else {
        0.
    };
    let mist = if climate.weather == IslandWeather::Mist {
        1.
    } else {
        0.
    };
    let zenith = Color::srgb(0.025, 0.037, 0.145)
        .mix(&Color::srgb(0.22, 0.43, 0.69), day)
        .mix(&Color::srgb(0.30, 0.28, 0.56), twilight * 0.74)
        .mix(&Color::srgb(0.22, 0.28, 0.37), rain);
    // The spare directional component controls rain impacts in the water shader.
    let impacts = world
        .get_resource::<super::super::settings_runtime::GraphicsQualityRuntime>()
        .map_or(1., |g| match g.effects_quality {
            crate::player_settings::QualityLevelWithOff::Off
            | crate::player_settings::QualityLevelWithOff::Low => 0.,
            crate::player_settings::QualityLevelWithOff::Medium => 0.6,
            crate::player_settings::QualityLevelWithOff::High => 1.,
        });
    let light = SkyLight {
        horizon: color_vec(horizon),
        zenith: color_vec(zenith),
        key_color: color_vec(sun),
        key_direction: direction.normalize().extend(impacts),
        weather: Vec4::new(day, twilight, rain, mist),
    };
    let water_quality = world
        .get_resource::<super::super::settings_runtime::GraphicsQualityRuntime>()
        .map_or(2_u32, |g| match g.water_quality {
            crate::player_settings::QualityLevel::Low => 0,
            crate::player_settings::QualityLevel::Medium => 1,
            crate::player_settings::QualityLevel::High => 2,
            crate::player_settings::QualityLevel::Ultra => 3,
        });
    let Some(previous) = world.get_resource::<IslandMaterials>() else {
        return;
    };
    if previous.water_quality != water_quality {
        let waters = previous.waters.clone();
        let torrent = previous.torrent.clone();
        if let Some(falls) = world
            .resource_mut::<Assets<falls::Torrent>>()
            .get_mut(&torrent)
        {
            falls.quality = water_quality;
        }
        world.resource_mut::<IslandMaterials>().water_quality = water_quality;
        let mut materials = world.resource_mut::<Assets<Water>>();
        for water in waters {
            if let Some(asset) = materials.get_mut(&water) {
                asset.quality = water_quality;
            }
        }
    }
    let Some(previous) = world.get_resource::<IslandMaterials>() else {
        return;
    };
    // Waves and clouds use the render clock. Rebind the palette only when the
    // ecological clock crosses a visible lighting threshold.
    if previous.light.is_some_and(|old| {
        old.weather.zw() == light.weather.zw()
            && old.key_direction.distance_squared(light.key_direction) < 0.000025
            && old.horizon.distance_squared(light.horizon) < 0.000025
    }) {
        return;
    }
    let sky = previous.sky.clone();
    let waters = previous.waters.clone();
    let torrent = previous.torrent.clone();
    if let Some(falls) = world
        .resource_mut::<Assets<falls::Torrent>>()
        .get_mut(&torrent)
    {
        falls.light = light;
    }
    world.resource_mut::<IslandMaterials>().light = Some(light);
    if let Some(asset) = world.resource_mut::<Assets<Sky>>().get_mut(&sky) {
        asset.light = light;
    }
    let mut materials = world.resource_mut::<Assets<Water>>();
    for water in waters {
        if let Some(asset) = materials.get_mut(&water) {
            asset.light = light;
        }
    }
}

fn update_glow(
    island: Option<Res<IslandMaterials>>,
    gltfs: Option<Res<Assets<Gltf>>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut authored: Local<BTreeMap<AssetId<StandardMaterial>, LinearRgba>>,
) {
    let (Some(island), Some(gltfs)) = (island, gltfs) else {
        return;
    };
    let Some(light) = island.light else {
        return;
    };
    let dark = (1. - light.weather.x).max(light.weather.y * 0.82);
    for (handle, (_, recipes)) in island.emitters.iter().zip(GLOW_ART) {
        let Some(gltf) = gltfs.get(handle) else {
            continue;
        };
        for recipe in *recipes {
            let Some(id) = gltf.named_materials.get(recipe.material) else {
                continue;
            };
            let intensity = recipe.daylight + dark * (recipe.evening - recipe.daylight);
            let Some(material) = materials.get(id) else {
                continue;
            };
            let original = authored.entry(id.id()).or_insert(material.emissive);
            let glow = LinearRgba::rgb(
                original.red * intensity,
                original.green * intensity,
                original.blue * intensity,
            );
            if materials
                .get(id)
                .is_some_and(|material| material.emissive != glow)
            {
                if let Some(material) = materials.get_mut(id) {
                    material.emissive = glow;
                }
            }
        }
    }
}

fn color_vec(color: Color) -> Vec4 {
    let l = color.to_linear();
    Vec4::new(l.red, l.green, l.blue, l.alpha)
}

pub(super) fn enable_hdr(entity: &mut EntityWorldMut) {
    illumination::enable(entity);
    use bevy::post_process::bloom::{Bloom, BloomPrefilter};
    entity.insert((
        Hdr,
        Bloom {
            intensity: 0.095,
            low_frequency_boost: 0.31,
            prefilter: BloomPrefilter {
                threshold: 1.25,
                threshold_softness: 0.66,
            },
            ..Bloom::NATURAL
        },
    ));
}

pub(super) fn disable_hdr(entity: &mut EntityWorldMut) {
    illumination::disable(entity);
    entity.remove::<(Hdr, bevy::post_process::bloom::Bloom)>();
}

#[cfg(test)]
pub(in crate::production_voxel_renderer) fn filter_terrain_texture(image: &mut Image) {
    filter_terrain_texture_with_anisotropy(image, 8);
}

pub(in crate::production_voxel_renderer) fn filter_terrain_texture_with_anisotropy(
    image: &mut Image,
    anisotropy_clamp: u16,
) {
    use bevy::image::{ImageFilterMode, ImageSamplerDescriptor};
    let clamp = anisotropy_clamp.clamp(1, 16);
    let descriptor = &mut image.texture_descriptor;
    if descriptor.mip_level_count == 1
        && matches!(
            descriptor.format,
            TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb
        )
        && descriptor.size.depth_or_array_layers == 1
    {
        if let Some(bytes) = image.data.as_mut() {
            let mut width = descriptor.size.width as usize;
            let mut height = descriptor.size.height as usize;
            let mut previous = 0;
            while width > 1 || height > 1 {
                let next_width = (width / 2).max(1);
                let next_height = (height / 2).max(1);
                let start = bytes.len();
                bytes.reserve(next_width * next_height * 4);
                for y in 0..next_height {
                    for x in 0..next_width {
                        let a = previous + (2 * y * width + 2 * x) * 4;
                        let right = usize::from(width > 1) * 4;
                        let below = usize::from(height > 1) * width * 4;
                        for channel in 0..4 {
                            let i = a + channel;
                            let sum = u16::from(bytes[i])
                                + u16::from(bytes[i + right])
                                + u16::from(bytes[i + below])
                                + u16::from(bytes[i + right + below]);
                            bytes.push(((sum + 2) / 4) as u8);
                        }
                    }
                }
                width = next_width;
                height = next_height;
                previous = start;
                descriptor.mip_level_count += 1;
            }
        }
    }
    let mut sampler = match &image.sampler {
        ImageSampler::Descriptor(existing) => existing.clone(),
        ImageSampler::Default => ImageSamplerDescriptor::linear(),
    };
    sampler.mag_filter = ImageFilterMode::Linear;
    sampler.min_filter = ImageFilterMode::Linear;
    sampler.mipmap_filter = ImageFilterMode::Linear;
    sampler.anisotropy_clamp = clamp;
    image.sampler = ImageSampler::Descriptor(sampler);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grass_and_water_follow_the_bed_below_the_walkable_bridge() {
        let terrain = alife_world::island_v2_terrain();
        let surface = terrain.surface();
        let map = terrain_heights(surface);
        let bytes = map.data.as_deref().unwrap();
        let col = ((15.0 - surface.origin_x) / surface.spacing).round() as usize;
        let row = ((130.0 - surface.origin_z) / surface.spacing).round() as usize;
        let x = surface.origin_x + col as f32 * surface.spacing;
        let z = surface.origin_z + row as f32 * surface.spacing;
        let bed = surface.bed_height(x, z).unwrap();
        assert!(surface.height(x, z).unwrap() > bed + 1.);
        let offset = (row * surface.width + col) * 4;
        let elevation = u16::from_be_bytes([bytes[offset], bytes[offset + 1]]) as f32 / 128. - 128.;
        assert!((elevation - bed).abs() <= 1. / 128.);
        assert_eq!(bytes[offset + 2], 0, "grass on the deck");
    }

    #[test]
    fn terrain_mips_preserve_base_pixels_and_handle_rectangular_textures() {
        let pixels = [41, 63, 127, 255].repeat(8);
        let mut texture = Image::new(
            Extent3d {
                width: 4,
                height: 2,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            pixels.clone(),
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::RENDER_WORLD,
        );
        filter_terrain_texture(&mut texture);
        assert_eq!(texture.texture_descriptor.mip_level_count, 3);
        assert_eq!(
            texture.data.as_deref().unwrap(),
            &[41, 63, 127, 255].repeat(11)
        );
        filter_terrain_texture(&mut texture);
        assert_eq!(&texture.data.as_deref().unwrap()[..pixels.len()], pixels);
        assert_eq!(texture.texture_descriptor.mip_level_count, 3);
    }
}
