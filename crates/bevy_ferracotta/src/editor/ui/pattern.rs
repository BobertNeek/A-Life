//! Draw the identifying feature of each marking at swatch scale. Sampling
//! the front of a sphere misses both the back saddle and the eye anchors.
use super::*;

pub(super) struct Preview {
    pattern: CoatPattern,
    coat: Vec3,
    ink: Vec3,
    pale: Vec3,
}

#[test]
fn every_marking_remains_distinct_on_a_monochrome_coat() {
    for gray in [0, 128, 255] {
        let icons = CoatPattern::ALL.map(|p| ball(&Art::Pattern(p, [[gray; 3]; 3])));
        for (i, a) in icons.iter().enumerate() {
            for (j, b) in icons[..i].iter().enumerate() {
                // All three channels match in grayscale, so sample one per pixel.
                let changed = a.iter().zip(b).step_by(4).filter(|(x, y)| x.abs_diff(**y) > 25).count();
                assert!(changed > 500, "{:?} resembles {:?} at {gray}", CoatPattern::ALL[i], CoatPattern::ALL[j]);
            }
        }
    }
}

impl Preview {
    pub fn new(pattern: CoatPattern, colors: [[u8; 3]; 3]) -> Self {
        let [mut coat, mut ink, mut pale] = colors.map(|rgb| Vec3::from_array(rgb.map(f32::from)) / 255.);
        // Keep a readable light and dark tone even on monochrome creatures.
        // Only the thumbnails use this adjustment.
        let luma = |c: Vec3| c.dot(Vec3::new(0.21, 0.72, 0.07));
        let v = luma(coat);
        if v < 0.42 {
            coat = coat.lerp(Vec3::ONE, (0.42 - v) / (1. - v));
        }
        if (luma(ink) - luma(coat)).abs() < 0.32 {
            ink *= (luma(coat) - 0.32) / luma(ink).max(0.001);
        }
        pale = pale.lerp(Vec3::ONE, 0.65);
        Self { pattern, coat, ink, pale }
    }

    pub fn color(&self, x: f32, y: f32) -> Vec3 {
        let Self { pattern, coat, ink, pale } = *self;
        let edge = |d: f32| (0.5 - d * 23.).clamp(0., 1.);
        let u = x.abs();
        match pattern {
            CoatPattern::Solid => coat,
            CoatPattern::BellyFade => {
                let bib = (0.5 + (0.17 - y - 0.86 * x * x) * 3.5).clamp(0., 1.);
                coat.lerp(ink, y.max(0.) * 0.65).lerp(pale, bib)
            }
            CoatPattern::Striped => {
                // Three curved, tapering tiger stripes.
                let t = x - 0.34 * y + 0.10 * y * y;
                let d = t.abs().min((t.abs() - 0.59).abs());
                coat.lerp(ink, edge(d - 0.125 - 0.065 * y))
            }
            CoatPattern::Spotted => {
                let spots = [
                    (-0.48, 0.50, 0.19),
                    (0.21, 0.65, 0.18),
                    (0.66, 0.13, 0.20),
                    (-0.02, 0.05, 0.24),
                    (-0.70, -0.10, 0.18),
                    (0.37, -0.53, 0.22),
                    (-0.36, -0.58, 0.17),
                ];
                let mut mark: f32 = 0.;
                for (cx, cy, radius) in spots {
                    mark = mark.max(edge(Vec2::new(x - cx, y - cy).length() - radius));
                }
                coat.lerp(ink, mark)
            }
            CoatPattern::Saddle => {
                let hem = 0.39 - 0.68 * (1. - (u / 0.72).powi(4)).max(0.).sqrt();
                coat.lerp(ink, edge(hem - y))
            }
            CoatPattern::Banded => {
                let d = (y + 0.10 - 0.24 * x * x).abs();
                coat.lerp(ink, edge((d - 0.40).abs() - 0.15))
            }
            CoatPattern::Dappled => {
                let mottling =
                    (9. * x + (5. * y).sin()).sin() * (10. * y - 3. * x).cos() + 0.42 * (17. * x + 14. * y).sin();
                coat.lerp(ink, (-mottling * 1.8).clamp(0., 1.)).lerp(pale, (mottling * 1.8).clamp(0., 1.))
            }
            CoatPattern::Mask => {
                // A band across both eyes with a narrow bridge and two light openings.
                let dx = u - 0.41;
                let dy = y - 0.04 - 0.34 * dx;
                let band = dy.abs() - 0.43 + 1.32 * dx * dx;
                let eye = (dx / 0.22).powi(2) + (dy / 0.13).powi(2);
                coat.lerp(ink.min(Vec3::splat(0.25)), edge(band)).lerp(pale, edge((eye - 1.) * 0.08))
            }
        }
    }
}
