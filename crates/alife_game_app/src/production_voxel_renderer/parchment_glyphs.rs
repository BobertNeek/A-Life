//! Small stroke icons for sanctuary controls and measured needs.
use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

type Stroke = &'static [(f32, f32)];

const GLYPHS: &[(&str, &[Stroke])] = &[
    (
        "Thirst",
        &[&[
            (12., 3.),
            (8., 9.),
            (5.5, 14.),
            (5.5, 17.),
            (8., 20.),
            (12., 21.),
            (16., 20.),
            (18.5, 17.),
            (18.5, 14.),
            (16., 9.),
            (12., 3.),
        ]],
    ),
    (
        "Warmth",
        &[
            &[
                (10., 14.),
                (10., 5.),
                (11., 3.),
                (13., 3.),
                (14., 5.),
                (14., 14.),
                (16., 16.),
                (16., 19.),
                (14., 21.),
                (10., 21.),
                (8., 19.),
                (8., 16.),
                (10., 14.),
            ],
            &[(12., 9.), (12., 18.)],
        ],
    ),
    (
        "Mood",
        &[
            &[
                (12., 2.5),
                (17., 3.8),
                (20.2, 7.2),
                (21.5, 12.),
                (20.2, 16.8),
                (17., 20.2),
                (12., 21.5),
                (7., 20.2),
                (3.8, 16.8),
                (2.5, 12.),
                (3.8, 7.2),
                (7., 3.8),
                (12., 2.5),
            ],
            &[(8., 8.5), (8., 10.)],
            &[(16., 8.5), (16., 10.)],
            &[
                (7.5, 14.),
                (9., 15.8),
                (12., 16.8),
                (15., 15.8),
                (16.5, 14.),
            ],
        ],
    ),
    (
        "Follow",
        &[
            &[(8., 4.), (4., 4.), (4., 8.)],
            &[(16., 4.), (20., 4.), (20., 8.)],
            &[(4., 16.), (4., 20.), (8., 20.)],
            &[(20., 16.), (20., 20.), (16., 20.)],
            &[(9., 12.), (12., 9.), (15., 12.), (12., 15.), (9., 12.)],
        ],
    ),
    (
        "Sun",
        &[
            &[
                (12., 7.),
                (15.5, 8.5),
                (17., 12.),
                (15.5, 15.5),
                (12., 17.),
                (8.5, 15.5),
                (7., 12.),
                (8.5, 8.5),
                (12., 7.),
            ],
            &[(12., 2.), (12., 4.)],
            &[(12., 20.), (12., 22.)],
            &[(2., 12.), (4., 12.)],
            &[(20., 12.), (22., 12.)],
            &[(5., 5.), (6.5, 6.5)],
            &[(17.5, 17.5), (19., 19.)],
            &[(5., 19.), (6.5, 17.5)],
            &[(17.5, 6.5), (19., 5.)],
        ],
    ),
    (
        "Moon",
        &[&[
            (16., 3.),
            (11., 3.),
            (6., 6.),
            (4., 11.),
            (4., 15.),
            (7., 19.),
            (12., 21.),
            (17., 20.),
            (21., 16.),
            (16., 16.),
            (12., 13.),
            (11., 9.),
            (12., 6.),
            (16., 3.),
        ]],
    ),
    (
        "Weather",
        &[&[
            (4., 17.),
            (3., 15.),
            (4., 12.),
            (8., 11.),
            (10., 7.),
            (13., 6.),
            (17., 8.),
            (18., 11.),
            (21., 12.),
            (22., 15.),
            (20., 17.),
            (4., 17.),
        ]],
    ),
    (
        "Map",
        &[
            &[
                (3., 6.),
                (9., 3.),
                (15., 6.),
                (21., 3.),
                (21., 18.),
                (15., 21.),
                (9., 18.),
                (3., 21.),
                (3., 6.),
            ],
            &[(9., 3.), (9., 18.)],
            &[(15., 6.), (15., 21.)],
        ],
    ),
    (
        "Menu",
        &[
            &[(4., 6.), (20., 6.)],
            &[(4., 12.), (20., 12.)],
            &[(4., 18.), (20., 18.)],
        ],
    ),
];

pub(super) fn load(world: &mut World) -> impl Iterator<Item = (&'static str, Handle<Image>)> + '_ {
    GLYPHS.iter().map(move |&(name, strokes)| {
        (
            name,
            world
                .resource_mut::<Assets<Image>>()
                .add(rasterize(strokes)),
        )
    })
}

fn rasterize(strokes: &[Stroke]) -> Image {
    const SIZE: u32 = 48;
    let extent = Extent3d {
        width: SIZE,
        height: SIZE,
        depth_or_array_layers: 1,
    };
    let edges: Vec<_> = strokes
        .iter()
        .flat_map(|stroke| stroke.windows(2))
        .map(|points| {
            let from = Vec2::from(points[0]);
            (from, Vec2::from(points[1]) - from)
        })
        .collect();
    let mut data = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let pixel = (Vec2::new(x as f32, y as f32) + Vec2::splat(0.5)) / 2.;
            let distance = edges
                .iter()
                .map(|(from, edge)| {
                    let projection =
                        ((pixel - from).dot(*edge) / edge.length_squared()).clamp(0., 1.);
                    pixel.distance(*from + projection * edge)
                })
                .fold(f32::INFINITY, f32::min);
            let coverage = ((1.15 - distance) * 2.).clamp(0., 1.);
            data.extend_from_slice(&[255, 255, 255, (coverage * 255.) as u8]);
        }
    }
    Image::new(
        extent,
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}
