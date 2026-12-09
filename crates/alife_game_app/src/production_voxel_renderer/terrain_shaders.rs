//! Display-only WGSL material extensions for the island world:
//! - SDF-driven shoreline wave propagation + hexagonal stochastic water ripples.
//! - Hexagonal stochastic terrain detail + startup-baked heightfield horizon AO.
//! - Lightweight vertex wind sway for chunk-batched groundcover.

use bevy::{
    asset::{Asset, RenderAssetUsages},
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    prelude::*,
    render::render_resource::{AsBindGroup, Extent3d, ShaderType, TextureDimension, TextureFormat},
    shader::ShaderRef,
};

use crate::Fvr05ProductionUxStateResource;

pub(crate) const WATER_SDF_MAX_DEPTH_M: f32 = 14.0;
pub(crate) const WATER_SDF_MAX_DIST_M: f32 = 64.0;
pub(crate) const TERRAIN_AO_SIZE: u32 = 256;

const ISLAND_WATER_SHADER_PATH: &str = "shaders/island_water.wgsl";
const ISLAND_TERRAIN_SHADER_PATH: &str = "shaders/island_terrain.wgsl";
const GROUNDCOVER_WIND_SHADER_PATH: &str = "shaders/groundcover_wind.wgsl";

pub(crate) type IslandWaterMaterial = ExtendedMaterial<StandardMaterial, IslandWaterExtension>;
pub(crate) type IslandTerrainMaterial = ExtendedMaterial<StandardMaterial, IslandTerrainExtension>;
pub(crate) type GroundcoverWindMaterial =
    ExtendedMaterial<StandardMaterial, GroundcoverWindExtension>;

#[derive(ShaderType, Debug, Clone, Copy, PartialEq)]
pub(crate) struct IslandWaterUniform {
    /// xy = shore field world origin XZ, zw = shore field world span XZ.
    pub origin_span: Vec4,
    /// x = animation phase (radians), y = wave normal strength, z = ripple normal strength, w = ripple freq (1/m).
    pub wave_params: Vec4,
    /// rgb = linear whitewater foam color, a = max foam opacity.
    pub foam_color: Vec4,
    /// x = max depth norm (m), y = max shore dist norm (m), z = river flow drift speed, w = reserved.
    pub field_params: Vec4,
}

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub(crate) struct IslandWaterExtension {
    #[uniform(100)]
    pub params: IslandWaterUniform,
    #[texture(101)]
    #[sampler(102)]
    pub shore_sdf: Handle<Image>,
    #[texture(103)]
    #[sampler(104)]
    pub ripple_normal: Handle<Image>,
}

impl MaterialExtension for IslandWaterExtension {
    fn fragment_shader() -> ShaderRef {
        ISLAND_WATER_SHADER_PATH.into()
    }
}

#[derive(ShaderType, Debug, Clone, Copy, PartialEq)]
pub(crate) struct IslandTerrainUniform {
    /// xy = island heightfield world origin XZ, zw = island heightfield world span XZ.
    pub origin_span: Vec4,
    /// x = detail repeat frequency (1/m), y = AO strength, z = turf grain strength, w = detail flags (1=albedo, 2=normal).
    pub detail_params: Vec4,
}

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub(crate) struct IslandTerrainExtension {
    #[uniform(100)]
    pub params: IslandTerrainUniform,
    #[texture(101)]
    #[sampler(102)]
    pub terrain_ao: Handle<Image>,
    #[texture(103)]
    #[sampler(104)]
    pub detail_albedo: Handle<Image>,
    #[texture(105)]
    #[sampler(106)]
    pub detail_normal: Handle<Image>,
}

impl MaterialExtension for IslandTerrainExtension {
    fn fragment_shader() -> ShaderRef {
        ISLAND_TERRAIN_SHADER_PATH.into()
    }
}

#[derive(ShaderType, Debug, Clone, Copy, PartialEq)]
pub(crate) struct GroundcoverWindUniform {
    /// x = wind phase (radians), y = tip sway amplitude (m), z = spatial gust frequency, w = reserved.
    pub params: Vec4,
}

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub(crate) struct GroundcoverWindExtension {
    #[uniform(100)]
    pub params: GroundcoverWindUniform,
}

impl MaterialExtension for GroundcoverWindExtension {
    fn vertex_shader() -> ShaderRef {
        GROUNDCOVER_WIND_SHADER_PATH.into()
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }
}

/// Tracks live extended-material handles whose GPU phase advances when unpaused.
#[derive(Resource, Default)]
pub(crate) struct IslandShaderPhaseState {
    pub water: Option<Handle<IslandWaterMaterial>>,
    pub groundcover: Option<Handle<GroundcoverWindMaterial>>,
    pub water_phase: f32,
    pub wind_phase: f32,
}

pub(crate) fn install_plugins(app: &mut App, dry_run: bool) {
    if dry_run {
        app.init_resource::<Assets<IslandWaterMaterial>>()
            .init_resource::<Assets<IslandTerrainMaterial>>()
            .init_resource::<Assets<GroundcoverWindMaterial>>();
    } else {
        app.add_plugins((
            MaterialPlugin::<IslandWaterMaterial>::default(),
            MaterialPlugin::<IslandTerrainMaterial>::default(),
            MaterialPlugin::<GroundcoverWindMaterial>::default(),
        ));
    }
    app.init_resource::<IslandShaderPhaseState>()
        .add_systems(Update, advance_island_shader_phases);
}

fn advance_phase(current: f32, delta_seconds: f32, speed: f32, rate: f32, paused: bool) -> f32 {
    if paused {
        return current;
    }
    (current + delta_seconds.max(0.0) * speed.max(0.0) * rate) % (std::f32::consts::TAU * 64.0)
}

fn advance_island_shader_phases(
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    mut state: ResMut<IslandShaderPhaseState>,
    mut water_materials: Option<ResMut<Assets<IslandWaterMaterial>>>,
    mut groundcover_materials: Option<ResMut<Assets<GroundcoverWindMaterial>>>,
) {
    let paused = ux.as_ref().is_some_and(|ux| ux.settings.paused);
    if paused {
        return;
    }
    let speed = ux.as_ref().map(|ux| ux.animation_speed).unwrap_or(1.0);
    let dt = time.delta_secs();
    if dt <= 0.0 || speed <= 0.0 {
        return;
    }
    let state = &mut *state;
    if let (Some(handle), Some(materials)) = (state.water.as_ref(), water_materials.as_mut()) {
        state.water_phase = advance_phase(state.water_phase, dt, speed, 0.85, false);
        if let Some(mat) = materials.get_mut(handle) {
            mat.extension.params.wave_params.x = state.water_phase;
        }
    }
    if let (Some(handle), Some(materials)) =
        (state.groundcover.as_ref(), groundcover_materials.as_mut())
    {
        state.wind_phase = advance_phase(state.wind_phase, dt, speed, 1.35, false);
        if let Some(mat) = materials.get_mut(handle) {
            mat.extension.params.params.x = state.wind_phase;
        }
    }
}

pub(crate) fn fallback_pixel_image(rgba: [u8; 4], srgb: bool) -> Image {
    let mut image = Image::new_uninit(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        if srgb {
            TextureFormat::Rgba8UnormSrgb
        } else {
            TextureFormat::Rgba8Unorm
        },
        RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(rgba.to_vec());
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..default()
    });
    image
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Returns `(world_origin_xz, world_span_xz)` for a heightfield surface.
pub(crate) fn surface_world_bounds(surface: &alife_world::TerrainSurface) -> (Vec2, Vec2) {
    let origin = Vec2::new(surface.origin_x, surface.origin_z);
    let span = Vec2::new(
        (surface.width.saturating_sub(1) as f32 * surface.spacing).max(1.0),
        (surface.depth.saturating_sub(1) as f32 * surface.spacing).max(1.0),
    );
    (origin, span)
}

/// Bakes a compact 256x256 heightfield terrain map at startup:
/// - `R`: horizon-angle ambient occlusion (`0.40..1.0`)
/// - `G`: local curvature / cavity (`0.0..1.0`, 0.5 = flat)
/// - `B`: meadow turf mask (`0.0..1.0`) for distant micro-detail continuity
/// - `A`: low-frequency organic macro variation (`0.0..1.0`)
pub(crate) fn bake_terrain_ao_image(surface: &alife_world::TerrainSurface) -> Image {
    let size = TERRAIN_AO_SIZE as usize;
    let (origin, span) = surface_world_bounds(surface);
    let step_x = span.x / (size - 1).max(1) as f32;
    let step_z = span.y / (size - 1).max(1) as f32;

    let mut heights = vec![0.0_f32; size * size];
    for y in 0..size {
        let wz = origin.y + y as f32 * step_z;
        for x in 0..size {
            let wx = origin.x + x as f32 * step_x;
            heights[y * size + x] = surface.height(wx, wz).unwrap_or(-12.0);
        }
    }

    // 8 azimuth unit directions + 5 exponentially spaced horizon march steps.
    const DIRS: [(f32, f32); 8] = [
        (1.0, 0.0),
        (0.707_106_77, 0.707_106_77),
        (0.0, 1.0),
        (-0.707_106_77, 0.707_106_77),
        (-1.0, 0.0),
        (-0.707_106_77, -0.707_106_77),
        (0.0, -1.0),
        (0.707_106_77, -0.707_106_77),
    ];
    const RADII: [f32; 5] = [1.0, 2.0, 4.0, 8.0, 16.0];

    let mut data = Vec::with_capacity(size * size * 4);
    for y in 0..size {
        let wz = origin.y + y as f32 * step_z;
        for x in 0..size {
            let wx = origin.x + x as f32 * step_x;
            let h = heights[y * size + x];

            let mut occlusion_sum = 0.0_f32;
            for (dx, dz) in DIRS {
                let mut max_sin_elev = 0.0_f32;
                for r in RADII {
                    let sx = (x as f32 + dx * r).round() as isize;
                    let sy = (y as f32 + dz * r).round() as isize;
                    if sx < 0 || sy < 0 || sx >= size as isize || sy >= size as isize {
                        continue;
                    }
                    let sh = heights[sy as usize * size + sx as usize];
                    let dh = sh - h;
                    if dh > 0.0 {
                        let dist_m = ((dx * r * step_x).powi(2) + (dz * r * step_z).powi(2)).sqrt();
                        let sin_elev = dh / (dh * dh + dist_m * dist_m).sqrt().max(1.0e-4);
                        if sin_elev > max_sin_elev {
                            max_sin_elev = sin_elev;
                        }
                    }
                }
                occlusion_sum += max_sin_elev;
            }
            let mean_occlusion = occlusion_sum / DIRS.len() as f32;
            let ao = (1.0 - mean_occlusion * 0.68).clamp(0.40, 1.0);

            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(size - 1);
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(size - 1);
            let h_xm = heights[y * size + xm];
            let h_xp = heights[y * size + xp];
            let h_ym = heights[ym * size + x];
            let h_yp = heights[yp * size + x];
            let avg_neighbors = 0.25 * (h_xm + h_xp + h_ym + h_yp);
            let laplacian = h - avg_neighbors;
            let cavity = (0.5 + (laplacian * 0.14).clamp(-0.5, 0.5)).clamp(0.0, 1.0);

            let gx = (h_xp - h_xm) / ((xp - xm).max(1) as f32 * step_x);
            let gz = (h_yp - h_ym) / ((yp - ym).max(1) as f32 * step_z);
            let slope = gx.hypot(gz);
            let turf_mask = smoothstep(2.5, 8.0, h)
                * (1.0 - smoothstep(85.0, 130.0, h))
                * (1.0 - smoothstep(0.42, 0.82, slope));

            let macro_raw = (wx * 0.029 + wz * 0.017).sin() * 0.5
                + (wx * 0.011 - wz * 0.023 + 1.4).cos() * 0.35
                + (wx * 0.067 + wz * 0.059).sin() * 0.15;
            let macro_var = (macro_raw * 0.5 + 0.5).clamp(0.0, 1.0);

            data.push((ao * 255.0).round() as u8);
            data.push((cavity * 255.0).round() as u8);
            data.push((turf_mask * 255.0).round() as u8);
            data.push((macro_var * 255.0).round() as u8);
        }
    }

    let mut image = Image::new_uninit(
        Extent3d {
            width: TERRAIN_AO_SIZE,
            height: TERRAIN_AO_SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(data);
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..default()
    });
    image
}

/// Packs normalized water depth (`R`), normalized shore distance (`G`), and unit inward
/// shore direction (`B`, `A`) from the already-computed shore depth/distance grids.
pub(crate) fn build_water_sdf_image(
    ground: &[Option<f32>],
    distances: &[f32],
    src_size: usize,
    dst_size: u32,
) -> Image {
    let dst = dst_size as usize;
    let block = (src_size / dst).max(1);
    let mut depths = vec![0.0_f32; dst * dst];
    let mut dists = vec![WATER_SDF_MAX_DIST_M; dst * dst];

    for y in 0..dst {
        for x in 0..dst {
            let mut depth_sum = 0.0_f32;
            let mut dist_sum = 0.0_f32;
            let mut count = 0.0_f32;
            for by in 0..block {
                let sy = (y * block + by).min(src_size - 1);
                for bx in 0..block {
                    let sx = (x * block + bx).min(src_size - 1);
                    let idx = sy * src_size + sx;
                    let d = (-ground[idx].unwrap_or(-WATER_SDF_MAX_DEPTH_M)).max(0.0);
                    let sd = distances[idx].min(WATER_SDF_MAX_DIST_M);
                    depth_sum += d;
                    dist_sum += sd;
                    count += 1.0;
                }
            }
            depths[y * dst + x] = depth_sum / count;
            dists[y * dst + x] = dist_sum / count;
        }
    }

    let mut data = Vec::with_capacity(dst * dst * 4);
    for y in 0..dst {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(dst - 1);
        for x in 0..dst {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(dst - 1);
            let depth_norm = (depths[y * dst + x] / WATER_SDF_MAX_DEPTH_M).clamp(0.0, 1.0);
            let dist_norm = (dists[y * dst + x] / WATER_SDF_MAX_DIST_M).clamp(0.0, 1.0);

            // Negated distance gradient points inward toward dry land (wave travel direction).
            let gx = -(dists[y * dst + xp] - dists[y * dst + xm]);
            let gz = -(dists[yp * dst + x] - dists[ym * dst + x]);
            let len = gx.hypot(gz);
            let (dx, dz) = if len > 1.0e-4 {
                (gx / len, gz / len)
            } else {
                (0.0, 1.0)
            };

            data.push((depth_norm * 255.0).round() as u8);
            data.push((dist_norm * 255.0).round() as u8);
            data.push(((dx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
            data.push(((dz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }

    let mut image = Image::new_uninit(
        Extent3d {
            width: dst_size,
            height: dst_size,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(data);
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..default()
    });
    image
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bowl_surface() -> alife_world::TerrainSurface {
        // 17x17 bowl: center is a 24m deep valley, perimeter is raised rim.
        let n = 17;
        let mut heights = Vec::with_capacity(n * n);
        for z in 0..n {
            for x in 0..n {
                let dx = x as f32 - 8.0;
                let dz = z as f32 - 8.0;
                let r = dx.hypot(dz);
                heights.push((r * 3.5).min(28.0));
            }
        }
        alife_world::TerrainSurface::from_data(alife_world::TerrainData {
            width: n,
            depth: n,
            origin_x: -32.0,
            origin_z: -32.0,
            spacing: 4.0,
            heights,
            obstacles: vec![],
            water_level: None,
        })
        .unwrap()
    }

    #[test]
    fn baked_terrain_ao_darkens_valleys_relative_to_open_rims() {
        let surface = bowl_surface();
        let image = bake_terrain_ao_image(&surface);
        let data = image.data.as_ref().unwrap();
        assert_eq!(image.width(), TERRAIN_AO_SIZE);
        assert_eq!(image.height(), TERRAIN_AO_SIZE);
        assert_eq!(data.len(), (TERRAIN_AO_SIZE * TERRAIN_AO_SIZE * 4) as usize);

        let sample_ao =
            |x: usize, y: usize| data[(y * TERRAIN_AO_SIZE as usize + x) * 4] as f32 / 255.0;
        let center_ao = sample_ao(128, 128);
        let rim_ao = sample_ao(8, 8);
        assert!(
            center_ao < rim_ao - 0.15,
            "expected valley center AO ({center_ao}) to be noticeably darker than open rim ({rim_ao})"
        );
        assert!(center_ao >= 0.39 && rim_ao <= 1.0);
    }

    #[test]
    fn baked_terrain_ao_runs_cleanly_on_shipping_island_heightfield() {
        let terrain = alife_world::island_terrain();
        let image = bake_terrain_ao_image(terrain.surface());
        let data = image.data.as_ref().unwrap();
        let min_ao = data.chunks_exact(4).map(|px| px[0]).min().unwrap();
        let max_ao = data.chunks_exact(4).map(|px| px[0]).max().unwrap();
        let any_turf = data.chunks_exact(4).any(|px| px[2] > 200);
        assert!(min_ao < 220 && max_ao >= 250, "ao range {min_ao}..{max_ao}");
        assert!(any_turf, "expected meadow turf mask on island slopes");
    }

    #[test]
    fn water_sdf_points_inward_toward_dry_land() {
        // 16x16 grid: right half (x >= 8) is dry land, left half is water.
        let src = 16;
        let mut ground = Vec::with_capacity(src * src);
        let mut distances = Vec::with_capacity(src * src);
        for _y in 0..src {
            for x in 0..src {
                if x >= 8 {
                    ground.push(Some(2.0));
                    distances.push(0.0);
                } else {
                    ground.push(Some(-((8 - x) as f32)));
                    distances.push((8 - x) as f32 * 4.0);
                }
            }
        }
        let sdf = build_water_sdf_image(&ground, &distances, src, 16);
        let data = sdf.data.as_ref().unwrap();
        // At (x=4, y=8), dry land is to the right (+X), so grad_x > 0 (> 128).
        let px = &data[(8 * 16 + 4) * 4..(8 * 16 + 4) * 4 + 4];
        let dir_x = (px[2] as f32 / 255.0) * 2.0 - 1.0;
        let dir_z = (px[3] as f32 / 255.0) * 2.0 - 1.0;
        assert!(
            dir_x > 0.85,
            "expected +X inward shore vector, got ({dir_x}, {dir_z})"
        );
        assert!(
            dir_z.abs() < 0.15,
            "expected near-zero Z gradient, got {dir_z}"
        );
    }

    #[test]
    fn shader_phase_respects_pause_and_speed() {
        let p1 = advance_phase(0.5, 0.25, 2.0, 0.85, false);
        assert!((p1 - 0.925).abs() < 1e-5);
        assert_eq!(advance_phase(p1, 10.0, 5.0, 0.85, true), p1);
    }

    #[test]
    fn island_shader_assets_exist_under_production_asset_root() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
        for rel in [
            ISLAND_WATER_SHADER_PATH,
            ISLAND_TERRAIN_SHADER_PATH,
            GROUNDCOVER_WIND_SHADER_PATH,
        ] {
            let full = root.join(rel);
            let source = std::fs::read_to_string(&full)
                .unwrap_or_else(|err| panic!("missing shader {}: {err}", full.display()));
            assert!(!source.trim().is_empty(), "empty shader {}", full.display());
        }
    }
}
