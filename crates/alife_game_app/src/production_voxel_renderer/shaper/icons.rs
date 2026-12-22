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
        "Grass" => p.fill("M 11 56 Q 13 31 3 19 Q 21 24 24 43 Q 24 15 39 6 Q 33 21 36 44 Q 44 21 61 19 Q 49 33 49 56 Z"),
        "sprout" => {
            p.fill("M 30 39 Q 5 38 5 16 Q 28 16 30 39 Z M 33 32 Q 33 5 59 5 Q 59 31 33 32 Z");
            p.line("M 32 36 L 32 54 M 14 55 L 50 55", 5.);
        }
        _ => return StudioIcons::image(IconSet::Neutral, key).expect("registered Studio control"),
    }
    p.image()
}
