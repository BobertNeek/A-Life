//! Recognizable food shapes for the canonical island recipes.
use super::*;
use alife_world::FoodVariety;
use bevy::mesh::PrimitiveTopology;
use std::collections::HashMap;

#[derive(Default)]
pub(in crate::production_voxel_renderer) struct Catalogue(HashMap<FoodVariety, Handle<Mesh>>);

impl Catalogue {
    pub(super) fn get(&mut self, variety: FoodVariety, meshes: &mut Assets<Mesh>) -> Handle<Mesh> {
        self.0
            .entry(variety)
            .or_insert_with(|| meshes.add(model(variety)))
            .clone()
    }
}

fn model(variety: FoodVariety) -> Mesh {
    use FoodVariety::*;
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    let mut positions = Vec::<[f32; 3]>::new();
    let mut indices = Vec::new();
    let mut colors = Vec::new();
    let mut shape = |profile: &[[f32; 2]], center: Vec3, scale: Vec3, lobes: f32, striped: bool| {
        let start = positions.len() as u32;
        let sides = 16;
        for &[y, r] in profile {
            for i in 0..sides {
                let theta = i as f32 * std::f32::consts::TAU / sides as f32;
                let radius = r * (1. + lobes * (theta * 5.).cos());
                positions.push(
                    (center + Vec3::new(radius * theta.cos(), y, radius * theta.sin()) * scale)
                        .to_array(),
                );
                let band = if striped && (i / 2) % 2 == 0 {
                    0.68
                } else {
                    1.
                };
                let tone = if y > 0.28 && variety == HearthAcorn {
                    0.51
                } else {
                    band
                };
                colors.push([tone, tone, tone, 1.]);
            }
        }
        for row in 0..profile.len() as u32 - 1 {
            for i in 0..sides {
                let a = start + row * sides + i;
                let b = start + row * sides + (i + 1) % sides;
                indices.extend([a, a + sides, b, b, a + sides, b + sides]);
            }
        }
    };
    let round = [
        [-0.79, 0.02],
        [-0.67, 0.43],
        [-0.36, 0.68],
        [0.04, 0.72],
        [0.40, 0.62],
        [0.68, 0.41],
        [0.74, 0.02],
    ];
    let single = Vec3::ONE;
    let zero = Vec3::ZERO;
    match variety {
        LanternPear | SunFig => shape(
            &[
                [-0.79, 0.05],
                [-0.66, 0.49],
                [-0.38, 0.71],
                [0., 0.63],
                [0.32, 0.38],
                [0.60, 0.24],
                [0.71, 0.16],
                [0.79, 0.04],
                [0.95, 0.035],
            ],
            zero,
            single,
            if variety == SunFig { 0.046 } else { 0.015 },
            false,
        ),
        GoldenPeach | Fruit => shape(&round, zero, single, 0.036, false),
        HoneyMelon => shape(&round, zero, Vec3::new(1.02, 1., 1.22), 0.055, true),
        SweetRoot | Root => shape(
            &[
                [-0.79, 0.015],
                [-0.50, 0.12],
                [0., 0.31],
                [0.55, 0.43],
                [0.69, 0.27],
                [0.76, 0.12],
                [0.95, 0.025],
            ],
            zero,
            single,
            0.04,
            false,
        ),
        LotusBulb => {
            for z in [-0.48, 0., 0.44] {
                shape(
                    &round,
                    Vec3::new(0., -0.20, z),
                    Vec3::splat(0.75),
                    0.03,
                    false,
                );
            }
        }
        Sunberry | MeadowSeed | Seed | SalveMoss => {
            let moss = variety == SalveMoss;
            for (i, (x, z)) in [
                (-0.43, 0.2),
                (0.0, -0.42),
                (0.41, 0.21),
                (0.05, 0.41),
                (0., 0.),
            ]
            .into_iter()
            .enumerate()
            {
                let y = if i == 4 { 0.20 } else { -0.30 };
                shape(
                    &round,
                    Vec3::new(x, y, z),
                    Vec3::new(0.58, if moss { 0.53 } else { 0.66 }, 0.56),
                    if moss { 0.25 } else { 0.045 },
                    false,
                );
            }
        }
        HearthAcorn => shape(
            &[
                [-0.79, 0.01],
                [-0.59, 0.40],
                [-0.15, 0.50],
                [0.24, 0.52],
                [0.31, 0.59],
                [0.52, 0.56],
                [0.67, 0.30],
                [0.79, 0.04],
            ],
            zero,
            single,
            0.04,
            false,
        ),
        PineNut => shape(&round, zero, Vec3::new(0.82, 1., 0.60), 0.05, true),
        GoldenChantrelle => shape(
            &[
                [-0.79, 0.02],
                [-0.72, 0.24],
                [-0.30, 0.20],
                [0.14, 0.30],
                [0.44, 0.62],
                [0.72, 0.76],
                [0.68, 0.49],
                [0.34, 0.08],
                [0.32, 0.0],
            ],
            zero,
            single,
            0.13,
            false,
        ),
        VenomPuffShroom => shape(
            &[
                [-0.79, 0.03],
                [-0.70, 0.26],
                [-0.38, 0.22],
                [0.17, 0.20],
                [0.24, 0.64],
                [0.47, 0.63],
                [0.74, 0.42],
                [0.92, 0.08],
                [0.94, 0.0],
            ],
            zero,
            single,
            0.10,
            true,
        ),
        AlpineStarBerry => shape(&round, zero, single, 0.22, false),
        SpoiledFood => shape(
            &round,
            Vec3::new(0., -0.38, 0.),
            Vec3::new(0.92, 0.52, 0.92),
            0.24,
            true,
        ),
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    mesh.compute_smooth_normals();
    mesh
}
