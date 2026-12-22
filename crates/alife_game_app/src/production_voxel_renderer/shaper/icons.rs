//! Monochrome island tools drawn with the Studio icon renderer.
use super::*;
use bevy_ferracotta::editor::{IconSet, StudioIconPen, StudioIcons};

pub(super) fn image(key: &str) -> Image {
    let mut p = StudioIconPen::default();
    match key {
        "hearth_pavilion" => {
            p.fill("M 3 29 L 17 20 L 28 7 L 36 7 L 47 20 L 61 29 L 61 32 L 3 32 Z M 20 26 L 30 14 L 26 26 Z M 44 26 L 34 14 L 38 26 Z");
            p.line("M 12 37 L 12 54 M 52 37 L 52 54 M 5 56 L 59 56", 5.);
            p.line("M 22 49 L 22 39 L 42 39 L 42 49", 4.);
        }
        "lineage_shrine" => {
            p.fill("M 9 21 L 32 5 L 55 21 Z M 13 26 L 20 26 L 20 50 L 13 50 Z M 44 26 L 51 26 L 51 50 L 44 50 Z M 6 53 L 58 53 L 58 59 L 6 59 Z M 32 25 L 40 37 L 32 48 L 24 37 Z");
        }
        "egg_incubator_cradle" => {
            p.fill("M 22 6 L 42 6 L 42 12 L 22 12 Z M 24 15 L 40 15 C 41 25 57 24 57 53 L 7 53 C 7 24 23 25 24 15 Z M 19 49 L 19 43 C 19 25 45 25 45 43 L 45 49 Z");
            p.fill("M 32 35 C 33 40 42 45 34 49 L 29 49 Q 22 46 32 35 Z");
            p.line("M 5 57 L 59 57", 4.);
        }
        "celestial_sundial_ring" => {
            p.ring(32., 33., 23., 5.);
            p.line("M 32 6 L 32 15 M 5 33 L 14 33 M 50 33 L 59 33 M 32 51 L 32 60", 4.);
            p.fill("M 19 44 L 39 17 L 33 38 L 46 44 Z");
        }
        "wind_chime_arch" => {
            p.line("M 11 56 L 11 17 M 53 56 L 53 17 M 4 13 Q 32 6 60 13 M 20 16 L 20 31 M 32 16 L 32 42 M 44 16 L 44 28", 4.);
            p.line("M 20 25 L 20 39 M 32 29 L 32 50 M 44 22 L 44 35", 7.);
        }
        "rope_swing" => {
            p.line("M 4 55 L 15 10 L 49 10 L 60 55 M 8 10 L 56 10", 5.);
            p.line("M 22 12 L 22 42 M 42 12 L 42 42", 3.);
            p.line("M 18 44 Q 32 49 46 44", 6.);
        }
        "wooden_bridge" => {
            p.line("M 5 35 Q 32 10 59 35 M 5 48 Q 32 23 59 48 M 10 24 L 10 51 M 54 24 L 54 51 M 32 18 L 32 34", 5.);
        }
        "stepping_stones" => {
            p.fill("M 5 49 Q 9 35 31 43 Q 42 59 15 59 Z M 31 31 Q 41 17 57 26 L 56 35 Q 43 42 31 35 Z M 14 10 Q 28 2 39 12 L 34 19 L 16 19 Z");
        }
        "woven_nest_bed" => {
            p.fill("M 4 30 Q 32 48 60 30 Q 55 57 32 57 Q 9 57 4 30 Z");
            p.line("M 6 25 Q 32 10 58 25 Q 32 40 6 25 Z", 4.);
        }
        "camp_lantern" => {
            p.ring(32., 12., 7., 4.);
            p.line("M 12 23 L 21 17 L 43 17 L 52 23 Z M 16 25 L 18 51 L 46 51 L 48 25 M 12 56 L 52 56", 5.);
            p.fill("M 32 29 Q 45 47 32 47 Q 19 47 32 29 Z");
        }
        "singing_stone_plate" => {
            p.line("M 19 42 L 19 16 L 49 9 L 49 35 M 20 23 L 48 16 M 5 56 L 59 56", 5.);
            p.dot(14., 43., 8.);
            p.dot(44., 36., 8.);
        }
        "trail_cairn" => {
            p.fill("M 5 48 L 16 40 L 45 40 L 59 49 L 55 57 L 6 57 Z M 13 31 L 25 22 L 43 22 L 50 35 L 15 35 Z M 24 17 L 29 6 L 39 6 L 44 17 Z");
        }
        "Brick" => p.fill("M 5 10 L 30 10 L 30 22 L 5 22 Z M 34 10 L 59 10 L 59 22 L 34 22 Z M 5 26 L 15 26 L 15 38 L 5 38 Z M 19 26 L 45 26 L 45 38 L 19 38 Z M 49 26 L 59 26 L 59 38 L 49 38 Z M 5 42 L 30 42 L 30 54 L 5 54 Z M 34 42 L 59 42 L 59 54 L 34 54 Z"),
        "Stone" => p.fill("M 5 24 L 13 11 L 31 7 L 29 26 L 16 32 Z M 36 7 L 57 13 L 59 28 L 49 35 L 34 26 Z M 5 29 L 16 37 L 25 57 L 6 53 Z M 20 36 L 31 30 L 46 39 L 43 56 L 30 57 Z M 50 39 L 59 33 L 58 54 L 47 56 Z"),
        "Sand" => {
            p.line("M 4 39 Q 20 20 42 36 M 24 46 Q 43 27 60 38 M 6 53 L 58 53", 5.);
            for (x, y) in [(22., 15.), (32., 22.), (42., 12.), (51., 23.)] {
                p.dot(x, y, 2.8);
            }
        }
        "Raise" | "Lower" => {
            p.line("M 4 47 Q 32 21 60 47 M 5 55 L 59 55", 5.);
            p.line(if key == "Raise" { "M 20 19 L 32 7 L 44 19 M 32 8 L 32 28" } else { "M 20 17 L 32 29 L 44 17 M 32 7 L 32 28" }, 5.);
        }
        "Level" => p.line("M 5 34 L 59 34 M 12 45 L 52 45 M 32 7 L 32 24 M 23 16 L 32 25 L 41 16", 5.),
        "Smooth" => p.line("M 4 45 Q 22 25 33 36 Q 49 47 60 33 M 5 55 L 59 55 M 7 21 L 17 11 L 47 11 L 57 21 Z", 5.),
        "Ramp" => p.line("M 6 50 L 55 12 L 55 50 Z", 5.),
        "Terrace" => p.line("M 5 51 L 19 51 L 19 38 L 32 38 L 32 25 L 45 25 L 45 12 L 59 12", 6.),
        "Spring" => {
            p.line("M 6 50 Q 32 60 58 50 M 32 42 L 32 9 M 25 39 Q 14 13 5 29 M 39 39 Q 50 13 59 29", 5.);
            p.dot(32., 9., 4.);
        }
        "Drain" => p.line("M 6 12 Q 32 20 58 12 M 12 23 Q 32 30 52 23 M 32 35 L 32 57 M 20 45 L 32 57 L 44 45", 5.),
        "meadow_seed_grass" => {
            p.line("M 32 57 L 32 16 M 32 47 L 17 37 M 32 34 L 17 24 M 32 47 L 47 37 M 32 34 L 47 24 M 32 21 L 32 8", 8.);
        }
        "marsh_reeds" => {
            p.line("M 19 52 L 19 23 M 43 52 L 43 15 M 5 54 Q 19 49 32 54 Q 45 59 59 54", 4.);
            p.line("M 19 29 L 19 15 M 43 21 L 43 7", 10.);
        }
        "Grass" => p.fill("M 11 56 Q 13 31 3 19 Q 21 24 24 43 Q 24 15 39 6 Q 33 21 36 44 Q 44 21 61 19 Q 49 33 49 56 Z"),
        "mixed" => {
            p.fill("M 21 4 L 7 23 L 14 23 L 2 44 L 18 44 L 18 57 L 24 57 L 24 44 L 32 44 Q 24 32 33 21 Z");
            p.dot(46., 31., 14.);
            p.line("M 46 39 L 46 56 M 12 57 L 55 57", 5.);
        }
        "silver_birch" => {
            p.fill("M 14 32 Q 14 16 31 3 Q 50 17 50 32 Q 50 47 36 47 L 35 36 L 43 25 L 34 30 L 32 17 L 29 30 L 21 25 L 29 37 L 28 47 Q 14 47 14 32 Z");
            p.line("M 32 42 L 32 57 M 23 57 L 41 57", 5.);
        }
        "autumn_maple" => {
            p.fill("M 32 3 L 40 17 L 48 12 L 44 29 L 58 24 L 55 34 L 62 37 L 43 47 L 44 52 L 34 49 L 34 61 L 30 61 L 30 49 L 20 52 L 21 47 L 2 37 L 9 34 L 6 24 L 20 29 L 16 12 L 24 17 Z");
        }
        "river_willow" => {
            p.fill("M 4 45 C 5 -9 59 -9 60 45 L 54 45 Q 50 17 48 49 L 42 49 Q 41 19 32 25 Q 23 19 22 49 L 16 49 Q 14 17 10 45 Z");
            p.line("M 32 22 L 32 57 M 23 57 L 41 57", 6.);
        }
        "coastal_cypress" => {
            p.fill("M 32 3 Q 59 51 32 51 Q 5 51 32 3 Z");
            p.line("M 32 43 L 32 57 M 22 57 L 42 57", 5.);
        }
        "highland_pine" => p.fill("M 32 4 L 15 23 L 23 23 L 10 37 L 20 37 L 6 51 L 28 51 L 28 60 L 36 60 L 36 51 L 58 51 L 44 37 L 54 37 L 41 23 L 49 23 Z"),
        "lantern_pear_tree" => {
            p.fill("M 32 18 C 44 18 40 28 49 37 C 68 68 -4 68 15 37 C 24 28 20 18 32 18 Z M 17 42 Q 18 51 27 52 L 27 48 Q 22 46 22 42 Z");
            p.line("M 32 19 Q 32 11 40 5", 5.);
            p.fill("M 29 14 Q 15 16 13 4 Q 25 3 29 14 Z");
        }
        "golden_peach_tree" => {
            p.fill("M 31 58 C -8 45 3 8 30 20 Q 46 34 33 50 Q 51 38 38 19 C 65 10 67 46 31 58 Z M 32 15 Q 36 0 54 5 Q 49 16 32 15 Z");
        }
        "sun_fig_tree" => {
            p.line("M 33 5 C 31 21 12 25 12 41 C 12 63 52 63 52 41 C 52 25 39 26 33 5 Z", 5.);
            p.fill("M 32 24 C 65 58 1 58 32 24 Z");
        }
        "hearth_oak" => {
            p.line("M 32 57 L 32 32 M 23 57 L 41 57", 6.);
            p.fill("M 13 44 C 1 44 1 27 12 24 C 10 14 19 10 23 12 C 27 2 43 3 44 15 Q 55 16 53 26 C 64 29 62 44 51 44 Z M 29 44 L 29 37 L 17 26 L 29 31 L 32 20 L 35 31 L 47 26 L 35 37 L 35 44 Z");
        }
        "lotus_pad_bloom" => {
            p.fill("M 32 6 Q 16 23 32 43 Q 48 23 32 6 Z M 26 45 Q 11 44 4 18 Q 16 18 26 45 Z M 38 45 Q 53 44 60 18 Q 48 18 38 45 Z");
            p.line("M 8 50 Q 32 60 56 50", 5.);
        }
        "wildflower_patch" => {
            for i in 0..6 {
                let a = i as f32 * std::f32::consts::TAU / 6.;
                p.dot(32. + a.cos() * 18., 32. + a.sin() * 18., 8.);
            }
            p.dot(32., 32., 6.);
        }
        "honey_melon_vine" => {
            p.ring(32., 36., 21., 5.);
            p.line("M 32 14 Q 26 6 18 6 M 30 17 Q 13 35 30 55 M 34 17 Q 51 35 34 55", 5.);
        }
        "sunberry_bush" => {
            p.dot(19., 39., 11.);
            p.dot(42., 43., 12.);
            p.fill("M 32 29 Q 5 25 10 9 Q 29 8 32 29 Q 38 4 56 9 Q 56 25 32 29 Z");
        }
        "sweet_root_tuft" => {
            p.fill("M 10 58 Q 12 39 24 24 Q 40 12 44 33 Q 37 47 10 58 Z");
            p.line("M 39 22 L 53 8 M 35 19 L 35 7 M 44 28 L 57 28", 6.);
        }
        "woodland_fern" => {
            p.line("M 13 58 L 52 6 M 22 46 L 13 30 M 31 34 L 24 18 M 41 22 L 36 9 M 22 46 L 40 48 M 31 34 L 49 36 M 41 22 L 55 23", 6.);
        }
        "salve_moss_cushion" => {
            p.fill("M 3 49 Q 4 33 15 34 Q 14 18 29 20 Q 41 10 49 32 Q 61 28 61 49 Z M 29 26 L 35 26 L 35 32 L 41 32 L 41 38 L 35 38 L 35 44 L 29 44 L 29 38 L 23 38 L 23 32 L 29 32 Z");
        }
        "coastal_shrub" => {
            p.fill("M 8 51 Q -3 36 13 31 Q 7 14 23 18 Q 38 0 45 22 Q 56 19 53 34 Q 69 42 54 51 Z M 30 51 L 30 45 L 17 33 L 29 38 L 32 24 L 35 38 L 47 33 L 34 45 L 34 51 Z");
        }
        "sprout" => {
            p.fill("M 30 39 Q 5 38 5 16 Q 28 16 30 39 Z M 33 32 Q 33 5 59 5 Q 59 31 33 32 Z");
            p.line("M 32 36 L 32 54 M 14 55 L 50 55", 5.);
        }
        _ => return StudioIcons::image(IconSet::Neutral, key).expect("registered Studio control"),
    }
    p.image()
}
