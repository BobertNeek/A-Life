//! Procedural seamless 192x192 PBR textures + embedded triplanar surface & volumetric fur-shell shaders.
//!
//! Zero external image or shader files are required on disk, making `bevy_ferracotta`
//! cleanly drop-in for any Bevy 0.18 project.

use std::collections::HashMap;
use std::f32::consts::TAU;

use bevy::{
    asset::{load_internal_asset, uuid_handle, RenderAssetUsages},
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    prelude::*,
    render::{
        alpha::AlphaMode,
        render_resource::{AsBindGroup, Extent3d, TextureDimension, TextureFormat},
    },
    shader::{Shader, ShaderRef},
};
use ferracotta_core::{CoatAppearance, SurfaceTexture};

pub const SURFACE_SHADER_HANDLE: Handle<Shader> = uuid_handle!("9f43b2a8-1154-4c6e-91da-27a0f8c10101");
pub const FUR_SHELL_SHADER_HANDLE: Handle<Shader> = uuid_handle!("9f43b2a8-1154-4c6e-91da-27a0f8c10102");

pub const FUR_SHELL_LAYERS: u32 = 20;

pub type CreatureSurfaceMaterial = ExtendedMaterial<StandardMaterial, CreatureSurfaceExtension>;
pub type CreatureFurShellMaterial = ExtendedMaterial<StandardMaterial, CreatureFurShellExtension>;

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct CreatureSurfaceExtension {
    #[texture(100)]
    #[sampler(101)]
    pub detail_tex: Handle<Image>,
    /// `(tiling_scale, bump_strength, velvet_rim, iridescence)`
    #[uniform(102)]
    pub params: Vec4,
}

impl MaterialExtension for CreatureSurfaceExtension {
    fn fragment_shader() -> ShaderRef {
        SURFACE_SHADER_HANDLE.into()
    }
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct CreatureFurShellExtension {
    #[texture(100)]
    #[sampler(101)]
    pub strand_tex: Handle<Image>,
    /// `(max_fur_length_m, tiling_freq, gravity_droop, total_layers)`
    #[uniform(102, visibility(vertex, fragment))]
    pub fur_params: Vec4,
    /// `(feather_mode, tip_lightness, velvet_rim, density)`
    #[uniform(103, visibility(fragment))]
    pub fur_style: Vec4,
    /// Up to 8 face-feature clearance spheres `(center.x, center.y, center.z, radius)`.
    #[uniform(104, visibility(vertex))]
    pub face_clearance: [Vec4; 8],
}

impl MaterialExtension for CreatureFurShellExtension {
    fn vertex_shader() -> ShaderRef {
        FUR_SHELL_SHADER_HANDLE.into()
    }

    fn fragment_shader() -> ShaderRef {
        FUR_SHELL_SHADER_HANDLE.into()
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }
}

/// Pre-synthesized seamless procedural PBR textures for every `SurfaceTexture` + fur/feather shells.
#[derive(Resource)]
pub struct CreatureTextureLibrary {
    pub detail_maps: HashMap<SurfaceTexture, Handle<Image>>,
    pub fur_strand_map: Handle<Image>,
    pub feather_strand_map: Handle<Image>,
    pub eye_gloss_material: Handle<StandardMaterial>,
    pub keratin_material: Handle<StandardMaterial>,
    pub wet_nose_material: Handle<StandardMaterial>,
    pub slime_gloss_material: Handle<StandardMaterial>,
    pub glow_bulb_material: Handle<StandardMaterial>,
}

pub fn install_surface_materials(app: &mut App) {
    load_internal_asset!(app, SURFACE_SHADER_HANDLE, "shaders/creature_surface.wgsl", Shader::from_wgsl);
    load_internal_asset!(app, FUR_SHELL_SHADER_HANDLE, "shaders/creature_fur_shell.wgsl", Shader::from_wgsl);

    app.add_plugins((
        MaterialPlugin::<CreatureSurfaceMaterial>::default(),
        MaterialPlugin::<CreatureFurShellMaterial>::default(),
    ))
    .add_systems(PreStartup, init_texture_library);
}

fn init_texture_library(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut std_materials: ResMut<Assets<StandardMaterial>>,
) {
    let mut detail_maps = HashMap::new();
    for surface in SurfaceTexture::ALL {
        let img = generate_surface_detail_image(surface, 192);
        detail_maps.insert(surface, images.add(img));
    }

    let fur_strand_map = images.add(generate_strand_height_image(256, false));
    let feather_strand_map = images.add(generate_strand_height_image(256, true));

    let eye_gloss_material = std_materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.45,
        metallic: 0.0,
        reflectance: 0.27,
        ..default()
    });
    let keratin_material = std_materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.34,
        metallic: 0.05,
        reflectance: 0.55,
        ..default()
    });
    let wet_nose_material = std_materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.28,
        metallic: 0.02,
        reflectance: 0.62,
        ..default()
    });
    let slime_gloss_material = std_materials.add(StandardMaterial {
        base_color: Color::srgba(1.0, 1.0, 1.0, 0.86),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.05,
        metallic: 0.04,
        reflectance: 0.92,
        ..default()
    });
    let glow_bulb_material = std_materials.add(StandardMaterial {
        base_color: Color::WHITE,
        emissive: LinearRgba::new(1.8, 2.2, 1.4, 1.0),
        perceptual_roughness: 0.18,
        ..default()
    });

    commands.insert_resource(CreatureTextureLibrary {
        detail_maps,
        fur_strand_map,
        feather_strand_map,
        eye_gloss_material,
        keratin_material,
        wet_nose_material,
        slime_gloss_material,
        glow_bulb_material,
    });
}

/// Build a configured triplanar PBR surface material for a creature's coat.
pub fn create_surface_material(
    coat: &CoatAppearance,
    lib: &CreatureTextureLibrary,
    materials: &mut Assets<CreatureSurfaceMaterial>,
) -> Handle<CreatureSurfaceMaterial> {
    let detail_tex = lib.detail_maps.get(&coat.surface).cloned().expect("all SurfaceTexture maps initialized");

    let (roughness, metallic, tiling, bump, velvet, irid) = match coat.surface {
        SurfaceTexture::Fur => {
            ((0.68 + coat.fur_fluff * 0.24).clamp(0.45, 0.96), 0.0, 4.2, 0.13, 0.42 + coat.fur_fluff * 0.35, 0.0)
        }
        SurfaceTexture::Woolly => {
            ((0.80 + coat.fur_fluff * 0.16).clamp(0.60, 0.98), 0.0, 5.2, 0.48, 0.55 + coat.fur_fluff * 0.35, 0.0)
        }
        SurfaceTexture::Scales => (0.28, 0.08, 4.8, 0.55, 0.08, 0.22),
        SurfaceTexture::SmoothSkin => (0.32, 0.02, 3.6, 0.16, 0.18, 0.05),
        SurfaceTexture::Slime => (0.06, 0.05, 3.4, 0.28, 0.22, 0.45),
        SurfaceTexture::Chitin => (0.16, 0.22, 3.2, 0.42, 0.06, 0.68),
        SurfaceTexture::Feathery => (0.62, 0.02, 4.5, 0.36, 0.48, 0.14),
        SurfaceTexture::Pebbled => (0.72, 0.02, 4.4, 0.52, 0.12, 0.0),
        SurfaceTexture::Bark => (0.86, 0.0, 3.8, 0.64, 0.08, 0.0),
        SurfaceTexture::Terracotta => (0.674, 0.0, 1.25, 0.178, -0.84, 0.0),
        SurfaceTexture::Crystal => (0.09, 0.35, 3.6, 0.62, 0.04, 0.85),
    };

    materials.add(CreatureSurfaceMaterial {
        base: StandardMaterial { base_color: Color::WHITE, perceptual_roughness: roughness, metallic, ..default() },
        extension: CreatureSurfaceExtension { detail_tex, params: Vec4::new(tiling, bump, velvet, irid) },
    })
}

/// Build the shared volumetric fur/feather shell material when the coat calls for 3D fur volume.
pub fn create_fur_shell_material(
    coat: &CoatAppearance,
    face_clearance: [Vec4; 8],
    lib: &CreatureTextureLibrary,
    materials: &mut Assets<CreatureFurShellMaterial>,
) -> Option<Handle<CreatureFurShellMaterial>> {
    let (feather_mode, loft_mult, tiling_base) = match coat.surface {
        SurfaceTexture::Fur => (0.0, 0.50, 7.5),
        SurfaceTexture::Woolly => (0.0, 0.91, 4.8),
        SurfaceTexture::Feathery => (1.0, 0.98, 4.0),
        _ => return None,
    };
    if coat.fur_fluff < 0.06 {
        return None;
    }

    let strand_tex = if feather_mode > 0.5 { lib.feather_strand_map.clone() } else { lib.fur_strand_map.clone() };

    // Keep regular fur short enough to reveal shoulders and ankles.
    let max_len = (0.012 + coat.fur_fluff * 0.030) * loft_mult;
    let tiling = tiling_base;
    let droop = if feather_mode > 0.5 { 0.72 } else { 0.44 + coat.fur_fluff * 0.26 };
    let density = (0.52 + coat.fur_fluff * 0.42).clamp(0.32, 0.94);

    Some(materials.add(CreatureFurShellMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            alpha_mode: AlphaMode::Blend,
            double_sided: true,
            cull_mode: None,
            ..default()
        },
        extension: CreatureFurShellExtension {
            strand_tex,
            fur_params: Vec4::new(max_len, tiling, droop, FUR_SHELL_LAYERS as f32),
            fur_style: Vec4::new(feather_mode, 0.58, 0.92, density),
            face_clearance,
        },
    }))
}

fn repeat_linear_sampler() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        address_mode_w: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..default()
    })
}

/// Deterministic tileable hash in `[0, 1]` on a periodic integer lattice `(period, period)`.
#[inline]
fn hash2_periodic(ix: i32, iy: i32, period: i32, seed: u32) -> f32 {
    let x = ix.rem_euclid(period) as u32;
    let y = iy.rem_euclid(period) as u32;
    let mut h = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(2_246_822_519));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0x00FF_FFFF) as f32 / 16_777_215.0
}

/// Seamless tileable value noise at integer frequency `freq`.
fn tileable_noise(u: f32, v: f32, freq: i32, seed: u32) -> f32 {
    let fx = u * freq as f32;
    let fy = v * freq as f32;
    let ix = fx.floor() as i32;
    let iy = fy.floor() as i32;
    let tx = fx - ix as f32;
    let ty = fy - iy as f32;
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);

    let n00 = hash2_periodic(ix, iy, freq, seed);
    let n10 = hash2_periodic(ix + 1, iy, freq, seed);
    let n01 = hash2_periodic(ix, iy + 1, freq, seed);
    let n11 = hash2_periodic(ix + 1, iy + 1, freq, seed);

    let a = n00 + (n10 - n00) * sx;
    let b = n01 + (n11 - n01) * sx;
    a + (b - a) * sy
}

/// Seamless tileable Worley (cellular) distance F1 in `[0, 1]`.
fn tileable_worley(u: f32, v: f32, freq: i32, seed: u32) -> f32 {
    cellular_distance(u, v, freq, freq, seed, false)
}

// Independent integer periods keep stretched fibers seamless on both axes.
fn cellular_distance(u: f32, v: f32, cols: i32, rows: i32, seed: u32, faceted: bool) -> f32 {
    let fx = u * cols as f32;
    let fy = v * rows as f32;
    let ix = fx.floor() as i32;
    let iy = fy.floor() as i32;
    let mut best = 10.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let hy = cy.rem_euclid(rows);
            let ox = hash2_periodic(cx, hy, cols, seed);
            let oy = hash2_periodic(cx, hy, cols, seed.wrapping_add(73));
            let px = cx as f32 + ox - fx;
            let py = cy as f32 + oy - fy;
            let d2 = if faceted {
                // Octagonal pyramids give flat faces and sharp changes in slope.
                let d = px.abs().max(py.abs()).max((px.abs() + py.abs()) * std::f32::consts::FRAC_1_SQRT_2);
                d * d
            } else {
                px * px + py * py
            };
            best = best.min(d2);
        }
    }
    best.sqrt().clamp(0.0, 1.0)
}

/// Generate a seamless RGBA8 micro-detail map:
/// `R = height/AO`, `G = roughness`, `B = normal_x`, `A = normal_y`.
fn generate_surface_detail_image(surface: SurfaceTexture, size: usize) -> Image {
    let mut heights = vec![0.0f32; size * size];
    let mut rough = vec![0.5f32; size * size];

    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let idx = y * size + x;
            let (h, r) = match surface {
                SurfaceTexture::Fur => {
                    // Combed anisotropic fur strands flowing along V.
                    let fine = tileable_noise(u * 4.0, v, 16, 11);
                    let lock = tileable_noise(u * 2.0, v, 8, 29);
                    let streak = fine * 0.71 + lock * 0.29;
                    let clump = tileable_noise(u, v, 6, 47);
                    let h = (streak * 0.72 + clump * 0.28).clamp(0.0, 1.0);
                    let r = (0.72 - h * 0.22).clamp(0.3, 0.95);
                    (h, r)
                }
                SurfaceTexture::Scales => {
                    // Overlapping diamond/hexagonal reptile scales.
                    let cols = 10.0;
                    let rows = 10.0;
                    let sy = v * rows;
                    let row = sy.floor() as i32;
                    let shift = if row & 1 == 0 { 0.0 } else { 0.5 };
                    let sx = (u * cols + shift).fract() - 0.5;
                    let ly = sy.fract();
                    let dome = 1.0 - (sx * sx * 3.4 + (ly - 0.55) * (ly - 0.55) * 2.1).sqrt();
                    let ridge = (dome * 1.45).clamp(0.0, 1.0);
                    let micro = tileable_noise(u, v, 24, 91) * 0.12;
                    let h = (ridge * 0.88 + micro).clamp(0.0, 1.0);
                    let r = (0.75 - ridge * 0.55).clamp(0.12, 0.9);
                    (h, r)
                }
                SurfaceTexture::SmoothSkin => {
                    // Subtle organic skin pores + soft dermal grain.
                    let macro_n = tileable_noise(u, v, 8, 101);
                    let pores = tileable_worley(u, v, 28, 137);
                    let h = (0.65 + (macro_n - 0.5) * 0.28 - (1.0 - pores).powf(3.0) * 0.26).clamp(0.0, 1.0);
                    let r = (0.45 + (1.0 - h) * 0.35).clamp(0.15, 0.85);
                    (h, r)
                }
                SurfaceTexture::Chitin => {
                    // Glossy segmented carapace ridges + fine micro-pits.
                    let bands = ((v * 6.0 * TAU).sin() * 0.5 + 0.5).powf(0.55);
                    let bevel = ((u * 4.0 * TAU).cos() * 0.5 + 0.5) * 0.18;
                    let pits = tileable_worley(u, v, 20, 199);
                    let h = (bands * 0.68 + bevel + pits * 0.14).clamp(0.0, 1.0);
                    let r = (0.35 - bands * 0.22 + (1.0 - pits) * 0.18).clamp(0.08, 0.75);
                    (h, r)
                }
                SurfaceTexture::Feathery => {
                    // Layered V-chevron plumage barbs.
                    let cols = 8.0;
                    let rows = 8.0;
                    let sy = v * rows;
                    let row = sy.floor() as i32;
                    let shift = if row & 1 == 0 { 0.0 } else { 0.5 };
                    let lx = (u * cols + shift).fract() - 0.5;
                    let ly = sy.fract();
                    let barb = (((lx.abs() * 14.0 + ly * 7.0) * TAU).sin() * 0.5 + 0.5) * 0.35;
                    let quill = (1.0 - (lx.abs() * 18.0).min(1.0)) * 0.35;
                    let shape = (1.0 - (lx * lx * 3.8 + (ly - 0.4) * (ly - 0.4) * 1.9).sqrt()).clamp(0.0, 1.0);
                    let h = (shape * 0.62 + barb * shape + quill * shape).clamp(0.0, 1.0);
                    let r = (0.76 - shape * 0.24).clamp(0.32, 0.92);
                    (h, r)
                }
                SurfaceTexture::Woolly => {
                    // Curly dense fleece curls via layered Worley puffs.
                    let curl1 = 1.0 - tileable_worley(u, v, 16, 61);
                    let curl2 = 1.0 - tileable_worley(u + 0.13, v + 0.29, 28, 79);
                    let h = (curl1 * 0.62 + curl2 * 0.38).clamp(0.0, 1.0);
                    let r = (0.86 - h * 0.14).clamp(0.55, 0.98);
                    (h, r)
                }
                SurfaceTexture::Slime => {
                    // Glossy rippling gel with tiny suspended bubbles & wet specular highlights.
                    let ripple = ((v * 7.0 * TAU + tileable_noise(u, v, 6, 151) * 3.0).sin() * 0.5 + 0.5) * 0.55;
                    let bubbles = (1.0 - tileable_worley(u, v, 18, 167)).powf(2.2) * 0.45;
                    let h = (ripple + bubbles).clamp(0.0, 1.0);
                    let r = (0.14 - h * 0.08).clamp(0.03, 0.25);
                    (h, r)
                }
                SurfaceTexture::Bark => {
                    // Deep vertical fibrous bark furrows.
                    let warp = tileable_noise(u, v, 6, 331) * 0.35;
                    let furrow = ((u * 14.0 * TAU + warp * TAU).sin() * 0.5 + 0.5).powf(0.65);
                    let grain = tileable_noise(u * 3.0, v, 18, 349);
                    let h = (furrow * 0.72 + grain * 0.28).clamp(0.0, 1.0);
                    let r = (0.94 - h * 0.18).clamp(0.62, 0.98);
                    (h, r)
                }
                SurfaceTexture::Crystal => {
                    // Sharp Voronoi crystalline facets with specular gleam.
                    let w = cellular_distance(u, v, 10, 10, 401, true);
                    let h = (1.0 - w * 1.18).max(0.0);
                    let r = (0.18 - h * 0.10).clamp(0.04, 0.35);
                    (h, r)
                }
                SurfaceTexture::Terracotta => {
                    // Broad changes in the fired slip, fine sand and scattered grog.
                    let slip = tileable_noise(u, v, 7, 873);
                    let grit = tileable_noise(u, v, 69, 499);
                    let pore = hash2_periodic(x as i32, y as i32, size as i32, 879);
                    let pit = (1. - pore * 30.).max(0.);
                    let fleck = (pore * 48. - 47.).max(0.);
                    let h = 0.254 + 0.26 * slip + 0.235 * grit - pit * 0.78 + fleck * 0.42;
                    (h, 0.51 + 0.14 * grit + 0.16 * pit)
                }
                SurfaceTexture::Pebbled => {
                    // Leathery pebble-hide / elephant/dino cells.
                    let w1 = tileable_worley(u, v, 14, 241);
                    let w2 = tileable_worley(u, v, 28, 311);
                    let pebble = (1.0 - w1 * 1.15).clamp(0.0, 1.0).powf(0.65);
                    let crack = (1.0 - w2).clamp(0.0, 1.0) * 0.18;
                    let h = (pebble * 0.82 + crack).clamp(0.0, 1.0);
                    let r = (0.88 - pebble * 0.30).clamp(0.35, 0.96);
                    (h, r)
                }
            };
            heights[idx] = h;
            rough[idx] = r;
        }
    }

    // Derive seamless periodic Sobel tangent gradients from the height field.
    let mut data = vec![0u8; size * size * 4];
    for y in 0..size {
        let ym = (y + size - 1) % size;
        let yp = (y + 1) % size;
        for x in 0..size {
            let xm = (x + size - 1) % size;
            let xp = (x + 1) % size;
            let dx = (heights[y * size + xp] - heights[y * size + xm]) * 2.4;
            let dy = (heights[yp * size + x] - heights[ym * size + x]) * 2.4;

            let idx = (y * size + x) * 4;
            data[idx] = (heights[y * size + x] * 255.0).clamp(0.0, 255.0) as u8;
            data[idx + 1] = (rough[y * size + x] * 255.0).clamp(0.0, 255.0) as u8;
            data[idx + 2] = ((-dx * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            data[idx + 3] = ((-dy * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
        }
    }

    let mut image = Image::new(
        Extent3d { width: size as u32, height: size as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    image.sampler = repeat_linear_sampler();
    image
}

/// Generate a seamless directional fur-lock / feather-plume map for the 20-layer volumetric shells:
/// - `R`: tapered hair-lock + combed guard-hair height `[0..1]`
/// - `G`: rich per-lock tonal variation `[0..1]`
/// - `B`: cross-lock slope normal tilt `[-1..1] -> [0..1]` for crisp 3D front-facing tuft relief
/// - `A`: macro clump envelope `[0..1]` for deep crevices between locks
fn generate_strand_height_image(size: usize, feathers: bool) -> Image {
    let mut data = vec![0u8; size * size * 4];
    for y in 0..size {
        let v = y as f32 / size as f32;
        for x in 0..size {
            let u = x as f32 / size as f32;
            let (strand, tone, slope, clump) = if feathers {
                let cols = 10.0;
                let rows = 10.0;
                let sy = v * rows;
                let row = sy.floor() as i32;
                let shift = if row & 1 == 0 { 0.0 } else { 0.5 };
                let lx = (u * cols + shift).fract() - 0.5;
                let ly = sy.fract();
                let plume = (1.0 - (lx * lx * 4.2 + (ly - 0.45) * (ly - 0.45) * 2.0).sqrt()).clamp(0.0, 1.0);
                let n = tileable_noise(u, v, 18, 503);
                let barb_val = ((lx.abs() * 12.0 + ly * 6.0) * TAU).sin() * 0.5 + 0.5;
                let slope_x = (0.5 - lx * 1.4).clamp(0.0, 1.0);
                (
                    (plume * 0.82 + n * 0.18).clamp(0.0, 1.0),
                    (0.55 + (n - 0.5) * 0.55 + barb_val * 0.20).clamp(0.0, 1.0),
                    slope_x,
                    plume,
                )
            } else {
                // Overlapping combed animal fur locks: wide sculpted roots tapering cleanly to pointed tips!
                let mut best_lock = 0.0f32;
                let mut best_slope = 0.5f32;
                let mut best_tone = 0.5f32;
                // Two staggered grids of elongated overlapping fur locks (macro + mid scale).
                for &(cols, rows, seed, weight) in &[(16i32, 7i32, 701u32, 1.0f32), (28, 11, 809, 0.84)] {
                    let fx = u * cols as f32;
                    let fy = v * rows as f32;
                    let ix = fx.floor() as i32;
                    let iy = fy.floor() as i32;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let cx = ix + dx;
                            let cy = iy + dy;
                            let hy = cy.rem_euclid(rows);
                            let ox = hash2_periodic(cx, hy, cols, seed);
                            let oy = hash2_periodic(cx, hy, cols, seed.wrapping_add(73));
                            let cell_tone = hash2_periodic(cx, hy, cols, seed.wrapping_add(197));
                            let cell_len = 0.78 + 0.36 * hash2_periodic(cx, hy, cols, seed.wrapping_add(311));
                            let sway = (hash2_periodic(cx, hy, cols, seed.wrapping_add(443)) - 0.5) * 0.28;

                            // Signed offset from lock root center: ly in [-0.45..+0.95] flows along V.
                            let ly = (fy - (cy as f32 + oy)) / cell_len;
                            let lx = (fx - (cx as f32 + ox)) - sway * ly.clamp(-0.3, 1.0);
                            if !(-0.42..=0.96).contains(&ly) {
                                continue;
                            }
                            let along = ((ly + 0.42) / 1.38).clamp(0.0, 1.0);
                            // Teardrop width tapers smoothly to a fine pointed tip at along -> 1.0.
                            let half_w = (0.58
                                * (1.0 - along * 0.86)
                                * (0.45 + 0.55 * (along * std::f32::consts::PI).sin().sqrt()))
                            .max(0.04);
                            let dist_x = lx / half_w;
                            if dist_x.abs() < 1.0 {
                                let cross_arch = (1.0 - dist_x * dist_x).sqrt();
                                let tip_fade = (1.0 - along).powf(0.42);
                                let root_fade = (along * 3.5).min(1.0);
                                let h = (cross_arch * tip_fade * root_fade * weight).clamp(0.0, 1.0);
                                if h > best_lock {
                                    best_lock = h;
                                    best_slope = (0.5 - dist_x * 0.48).clamp(0.0, 1.0);
                                    best_tone = cell_tone;
                                }
                            }
                        }
                    }
                }
                // Fine silky guard-hair striations running lengthwise along each lock.
                let warp = (tileable_noise(u, v, 8, 919) - 0.5) * 0.085;
                let fine_fibers = 1.0 - cellular_distance((u + warp).rem_euclid(1.0), v, 87, 12, 643, false);
                let strand_h =
                    (best_lock * 0.42 + fine_fibers.powf(1.35) * (0.79 + 0.21 * best_lock) * 0.74).clamp(0.0, 1.0);
                (strand_h, 0.42 * best_tone + 0.58 * fine_fibers, best_slope, best_lock)
            };

            let idx = (y * size + x) * 4;
            data[idx] = (strand * 255.0).clamp(0.0, 255.0) as u8;
            data[idx + 1] = (tone * 255.0).clamp(0.0, 255.0) as u8;
            data[idx + 2] = (slope * 255.0).clamp(0.0, 255.0) as u8;
            data[idx + 3] = (clump * 255.0).clamp(0.0, 255.0) as u8;
        }
    }

    let mut image = Image::new(
        Extent3d { width: size as u32, height: size as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    image.sampler = repeat_linear_sampler();
    image
}
