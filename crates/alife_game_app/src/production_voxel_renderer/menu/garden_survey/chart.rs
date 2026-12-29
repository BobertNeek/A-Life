//! A local survey, not a fabricated island: both axes use the same scale and the
//! relief samples the current world's surface. Crowded marks are never relocated.
use super::*;
use alife_world::{orchard::OrchardStage, TerrainSurface};
use image::{Rgba, RgbaImage};
const W: u32 = 288;
const H: u32 = 216;
const PAPER: [u8; 3] = [245, 239, 225];
const INK: [u8; 3] = [90, 70, 52];
const PORCELAIN: [u8; 3] = [253, 237, 194];
// When the full extent would stack pins, keep the whole garden in a
// strip on the left and show the selected neighbourhood at picking scale.
// The land and the click targets use exactly the same two projections.
const STRIP: f32 = 84.;
const SIZE: Vec2 = Vec2::new(W as f32, H as f32);
const PIN_SPACING: f32 = 26.;
fn point(t: VoxelTileCoord) -> Vec2 {
    Vec2::new(t.x as f32 + 0.5, t.z as f32 + 0.5)
}

#[derive(Clone, Copy)]
struct MapBounds {
    center: Vec2,
    units: f32,
    origin: Vec2,
}
impl MapBounds {
    fn position(self, pixel: Vec2) -> Vec2 {
        self.center + (pixel - self.origin) * self.units
    }
    fn project(self, p: Vec2) -> Vec2 {
        (p - self.center) / self.units + self.origin
    }
    fn pin(self, tile: VoxelTileCoord) -> IVec2 {
        self.project(point(tile)).round().as_ivec2()
    }
}

struct SurveyMap {
    detail: MapBounds,
    overview: Option<MapBounds>,
}
impl SurveyMap {
    fn new(plots: &[(VoxelTileCoord, OrchardStage)], selected: Option<VoxelTileCoord>) -> Self {
        let Some(&(first, _)) = plots.first() else {
            return Self { detail: MapBounds { center: Vec2::ZERO, units: 1., origin: SIZE * 0.5 }, overview: None };
        };
        let points = || plots.iter().map(|(t, _)| point(*t));
        let bounds = |(lo, hi): (Vec2, Vec2), p| (lo.min(p), hi.max(p));
        let (lo, hi) = points().fold((point(first), point(first)), bounds);
        let center = (lo + hi) * 0.5;
        let units = ((hi - lo) / (SIZE - 68.)).max_element().max(0.02);
        let closest = points()
            .enumerate()
            .flat_map(|(i, p)| points().take(i).map(move |q| p.distance(q)))
            .fold(f32::INFINITY, f32::min);
        if closest >= units * PIN_SPACING {
            return Self { detail: MapBounds { center, units, origin: SIZE * 0.5 }, overview: None };
        }
        let extent = Vec2::new(STRIP, SIZE.y);
        let overview =
            MapBounds { center, units: ((hi - lo) / (extent - 36.)).max_element().max(0.02), origin: extent * 0.5 };
        // Prefer a stable centre for a group of beds, so a click on the
        // next bed won't shift the map. Always leave the selected pin room.
        let anchor = point(selected.unwrap_or(first));
        let units = (closest / PIN_SPACING).clamp(0.02, 0.125);
        let span = (SIZE - Vec2::X * STRIP - 44.) * units;
        let (lo, hi) = points().filter(|p| (*p - anchor).abs().cmple(span).all()).fold((anchor, anchor), bounds);
        let detail = MapBounds { center: (lo + hi) * 0.5, units, origin: (SIZE + Vec2::X * STRIP) * 0.5 };
        Self { detail, overview: Some(overview) }
    }

    fn at(&self, x: f32) -> MapBounds {
        if x < STRIP {
            self.overview.unwrap_or(self.detail)
        } else {
            self.detail
        }
    }

    fn detailed_pin(&self, tile: VoxelTileCoord) -> Option<IVec2> {
        let pin = self.detail.pin(tile);
        let left = if self.overview.is_some() { STRIP } else { 0. };
        let p = pin.as_vec2();
        (p.x >= left + 16. && p.x <= SIZE.x - 16. && p.y >= 16. && p.y <= SIZE.y - 16.).then_some(pin)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Hit {
    pub tile: VoxelTileCoord,
    pub uv: Vec2,
    pub overview: bool,
}

pub(super) fn pick(
    plots: &[(VoxelTileCoord, OrchardStage)],
    selected: Option<VoxelTileCoord>,
    normalized: Vec2,
) -> Option<Hit> {
    let map = SurveyMap::new(plots, selected);
    let p = (normalized + Vec2::splat(0.5)) * SIZE;
    let overview = map.overview.filter(|_| p.x < STRIP);
    plots
        .iter()
        .filter_map(|(tile, _)| {
            let (pos, radius) =
                if let Some(view) = overview { (view.pin(*tile), 10.) } else { (map.detailed_pin(*tile)?, 13.) };
            let distance = p.distance_squared(pos.as_vec2());
            (distance <= radius * radius).then_some((distance, *tile, pos))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, tile, pos)| Hit {
            tile,
            // Centre the overlay on the painted texel, without changing the hit test.
            uv: (pos.as_vec2() + Vec2::splat(0.5)) / SIZE,
            overview: overview.is_some(),
        })
}

fn rgba(c: [u8; 3]) -> Rgba<u8> {
    Rgba([c[0], c[1], c[2], 255])
}
fn shade(base: [u8; 3], value: f32) -> [u8; 3] {
    base.map(|n| (n as f32 + value).clamp(0., 255.) as u8)
}
fn dab(im: &mut RgbaImage, x: i32, y: i32, c: [u8; 3]) {
    if (0..W as i32).contains(&x) && (0..H as i32).contains(&y) {
        im.put_pixel(x as u32, y as u32, rgba(c));
    }
}
fn disc(im: &mut RgbaImage, x: i32, y: i32, r: i32, c: [u8; 3]) {
    for j in -r..=r {
        for i in -r..=r {
            if i * i + j * j <= r * r {
                dab(im, x + i, y + j, c);
            }
        }
    }
}
fn locator(im: &mut RgbaImage, all: MapBounds, detail: MapBounds) {
    for y in 6..H as i32 - 6 {
        dab(im, STRIP as i32 - 1, y, INK);
        dab(im, STRIP as i32, y, PAPER);
    }
    // The frame on the overview is the ground shown in the close-up.
    let middle = all.project(detail.center);
    let half = (SIZE - Vec2::X * STRIP) * (0.5 * detail.units / all.units);
    let lo = (middle - half).floor().max(Vec2::new(9., 8.)).as_ivec2();
    let hi = (middle + half).ceil().min(Vec2::new(STRIP - 4., SIZE.y - 9.)).as_ivec2();
    for (d, ink) in [(1, INK), (0, PORCELAIN)] {
        for x in lo.x - d..=hi.x + d {
            dab(im, x, lo.y - d, ink);
            dab(im, x, hi.y + d, ink);
        }
        for y in lo.y - d..=hi.y + d {
            dab(im, lo.x - d, y, ink);
            dab(im, hi.x + d, y, ink);
        }
    }
}

pub(super) fn draw(
    surface: Option<&TerrainSurface>,
    plots: &[(VoxelTileCoord, OrchardStage)],
    selected: Option<VoxelTileCoord>,
) -> Image {
    let map = SurveyMap::new(plots, selected);
    let mut im = relief(surface, &map);
    if let Some(all) = map.overview {
        locator(&mut im, all, map.detail);
    }
    // North needle and a fine instrument border. Neither implies an unobserved path.
    for y in 6..H - 6 {
        for x in [7, W - 8] {
            im.put_pixel(x, y, rgba([184, 173, 155]));
        }
    }
    for x in 7..W - 7 {
        for y in [6, H - 7] {
            im.put_pixel(x, y, rgba([184, 173, 155]));
        }
    }
    let needle = if map.overview.is_some() { STRIP as i32 + 16 } else { 22 };
    for y in 0_i32..14 {
        let wing = (y / 3).min(3);
        for x in -wing..=wing {
            dab(&mut im, needle + x, 14 + y, if x < 0 { [172, 183, 154] } else { PORCELAIN });
        }
    }
    for (tile, stage) in
        plots.iter().filter(|(t, _)| Some(*t) != selected).chain(plots.iter().filter(|(t, _)| Some(*t) == selected))
    {
        let color = match stage {
            OrchardStage::Seed => [207, 158, 100],
            OrchardStage::Bud => [143, 214, 161],
            OrchardStage::Bloom => [247, 229, 197],
            OrchardStage::Ripe => [255, 162, 77],
        };
        if let Some(all) = map.overview {
            let IVec2 { x, y } = all.pin(*tile);
            if Some(*tile) == selected {
                disc(&mut im, x, y, 5, PORCELAIN);
            }
            disc(&mut im, x, y, 3, INK);
            disc(&mut im, x, y, 1, color);
        }
        let Some(IVec2 { x, y }) = map.detailed_pin(*tile) else { continue };
        disc(&mut im, x, y, 8, INK);
        match stage {
            OrchardStage::Seed => disc(&mut im, x, y + 2, 3, color),
            OrchardStage::Bud => {
                disc(&mut im, x - 3, y - 2, 3, color);
                disc(&mut im, x + 3, y - 4, 3, color);
                for d in -1..=4 {
                    dab(&mut im, x, y + d, color);
                }
            }
            OrchardStage::Bloom => {
                for (dx, dy) in [(-4, 0), (4, 0), (0, -4), (0, 4)] {
                    disc(&mut im, x + dx, y + dy, 3, color);
                }
                disc(&mut im, x, y, 2, [224, 162, 76]);
            }
            OrchardStage::Ripe => {
                disc(&mut im, x - 2, y + 2, 4, color);
                disc(&mut im, x + 3, y - 2, 3, color);
                disc(&mut im, x + 2, y - 5, 2, [144, 199, 141]);
            }
        }
        if Some(*tile) == selected {
            for k in 0..8 {
                for (dx, dy) in [(1, 1), (-1, 1), (1, -1), (-1, -1)] {
                    dab(&mut im, x + dx * (12 - k), y + dy * 10, PORCELAIN);
                    dab(&mut im, x + dx * 12, y + dy * (10 - k), PORCELAIN);
                }
            }
        }
    }
    Image::from_dynamic(image::DynamicImage::ImageRgba8(im), true, RenderAssetUsages::default())
}

fn relief(surface: Option<&TerrainSurface>, map: &SurveyMap) -> RgbaImage {
    RgbaImage::from_fn(W, H, |x, y| {
        let survey = map.at(x as f32);
        let p = survey.position(Vec2::new(x as f32, y as f32));
        let (tone, relief) = surface.and_then(|s| s.sample(p.x, p.y)).map_or((PAPER, 0.), |(h, g)| {
            // Spaced contour intervals express actual elevation, not walkability.
            let interval = (survey.units * 18.).max(0.22);
            let edge = (h / interval).rem_euclid(1.);
            let contour = (1. - (edge - 0.5).abs() * 13.).max(0.);
            ([180, 191, 147], (-g[0] - g[1] * 0.55).clamp(-1., 1.) * 13. - contour * 13.)
        });
        let (gx, gy) = ((x + 20) % 28, (y + 22) % 28);
        let grid = if (gx == 0 && gy < 3) || (gy == 0 && gx < 3) { 13. } else { 0. };
        rgba(shade(tone, relief + grid))
    })
}

#[cfg(feature = "gpu-runtime")]
pub(in crate::production_voxel_renderer::menu) fn overview(surface: &TerrainSurface) -> Image {
    let span = Vec2::new((surface.width - 1) as f32, (surface.depth - 1) as f32) * surface.spacing;
    let survey = MapBounds {
        origin: SIZE * 0.5,
        center: Vec2::new(surface.origin_x, surface.origin_z) + span * 0.5,
        units: (span.x / (W - 16) as f32).max(span.y / (H - 16) as f32),
    };
    Image::from_dynamic(
        image::DynamicImage::ImageRgba8(relief(Some(surface), &SurveyMap { detail: survey, overview: None })),
        true,
        RenderAssetUsages::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plots(tiles: &[(i32, i32)]) -> Vec<(VoxelTileCoord, OrchardStage)> {
        tiles.iter().map(|&(x, z)| (VoxelTileCoord::new(x, z), OrchardStage::Seed)).collect()
    }

    fn aim(pixel: IVec2) -> Vec2 {
        pixel.as_vec2() / SIZE - Vec2::splat(0.5)
    }

    fn check_pin(
        beds: &[(VoxelTileCoord, OrchardStage)],
        selected: Option<VoxelTileCoord>,
        tile: VoxelTileCoord,
        pixel: IVec2,
        overview: bool,
    ) {
        let hit = pick(beds, selected, aim(pixel)).unwrap();
        assert_eq!(hit.tile, tile);
        assert_eq!(hit.overview, overview);
        assert_eq!(hit.uv, (pixel.as_vec2() + Vec2::splat(0.5)) / SIZE);
    }

    #[test]
    fn island_orchard_and_distant_new_seeds_are_individually_selectable() {
        let beds = plots(&[
            (100, 182),
            (101, 187),
            (115, 86),
            (116, 83),
            (116, 89),
            (119, 82),
            (119, 86),
            (119, 89),
            (122, 83),
            (122, 86),
            (122, 89),
            (125, 83),
            (125, 86),
            (125, 89),
        ]);
        let (near, far) = beds.split_at(2);
        for (group, other) in [(near, far), (far, near)] {
            let first = SurveyMap::new(&beds, Some(group[0].0));
            for &(current, _) in group {
                let selected = Some(current);
                let map = SurveyMap::new(&beds, selected);
                let all = map.overview.unwrap();
                assert_eq!(map.detail.center, first.detail.center);
                for &(tile, _) in group {
                    let pixel = map.detailed_pin(tile).expect("whole neighbourhood in view");
                    check_pin(&beds, selected, tile, pixel, false);
                    assert!(map.detail.position(pixel.as_vec2()).distance(point(tile)) <= map.detail.units);
                    for &(next, _) in group {
                        if next != tile {
                            assert!(pixel.as_vec2().distance(map.detail.pin(next).as_vec2()) >= 25.);
                        }
                    }
                }
                for &(tile, _) in other {
                    assert!(map.detailed_pin(tile).is_none());
                    check_pin(&beds, selected, tile, all.pin(tile), true);
                }
                assert_eq!(pick(&beds, selected, aim(IVec2::new(42, 108))), None);
            }
        }
    }

    #[test]
    fn overlapping_overview_targets_change_at_the_nearest_pin_boundary() {
        let beds = plots(&[(100, 182), (119, 86), (122, 86)]);
        let selected = Some(beds[0].0);
        let all = SurveyMap::new(&beds, selected).overview.unwrap();
        let [left, right] = [beds[1].0, beds[2].0].map(|tile| all.pin(tile).as_vec2());
        assert!(left.distance(right) < 10.);
        let middle = (left + right) * 0.5;
        for (dx, i, pin) in [(-0.25, 1, left), (0.25, 2, right)] {
            let cursor = (middle + Vec2::X * dx) / SIZE - Vec2::splat(0.5);
            let hit = pick(&beds, selected, cursor).unwrap();
            assert_eq!(hit.tile, beds[i].0);
            assert_eq!(hit.uv, (pin + Vec2::splat(0.5)) / SIZE);
            assert!(hit.overview);
        }
    }

    #[test]
    fn a_small_garden_uses_the_whole_panel_without_an_inset() {
        let beds = plots(&[(5, -2), (7, -3), (-2, 0)]);
        for n in 0..=beds.len() {
            let beds = &beds[..n];
            let map = SurveyMap::new(beds, None);
            assert!(map.overview.is_none());
            for &(tile, _) in beds {
                check_pin(beds, None, tile, map.detailed_pin(tile).unwrap(), false);
            }
            assert_eq!(pick(beds, None, aim(IVec2::ZERO)), None);
        }
    }
}
