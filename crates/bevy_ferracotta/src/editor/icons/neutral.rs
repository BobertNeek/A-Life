//! An unbranded alternative for marks that otherwise feature Kilnivore.
use super::Pen;

pub(super) fn portrait(p: &mut Pen, name: &str) {
    match name {
        "gallery" | "card" => {
            p.line("M 6 9 L 58 9 L 58 55 L 6 55 Z", 5.);
            p.dot(21., 23., 5.);
            p.fill("M 7 51 L 24 31 L 33 38 L 43 27 L 57 45 L 57 54 L 7 54 Z");
            if name == "card" {
                p.dot(56., 9., 7.);
            }
        }
        "parent_left" | "parent_right" | "head" => {
            let x = if name == "head" { 32. } else { 24. };
            p.dot(x, 21., 13.);
            if name == "head" {
                p.fill("M 9 55 C 9 32 55 32 55 55 Z");
            } else {
                p.fill("M 3 55 C 3 32 45 32 45 55 Z");
                p.line("M 51 10 L 51 26 M 43 18 L 59 18", 5.);
                if name == "parent_right" {
                    p.mirrored();
                }
            }
        }
        _ => {
            p.ring(32., 32., 25., 4.5);
            if name == "tired" {
                p.line("M 24 42 L 40 42 M 16 25 L 28 25 M 36 25 L 48 25", 4.);
                return;
            }
            p.dot(23., 26., 3.5);
            p.dot(41., 26., 3.5);
            match name {
                "sing" => p.ring(32., 41., 6., 3.),
                "afraid" => p.line("M 22 46 Q 32 34 42 46 M 17 18 L 23 14 M 41 14 L 47 18", 3.5),
                "hungry" => p.line("M 20 40 Q 31 53 45 37 M 29 45 L 35 51 L 39 44", 4.),
                "idle" => p.line("M 25 41 Q 32 44 39 41", 4.),
                _ => p.line("M 19 37 Q 32 54 45 37", 4.5),
            }
        }
    }
}

pub(super) fn family(p: &mut Pen, name: &str) {
    match name {
        "baby" => p.fill("M 12 32 C 15 17 25 5 32 5 Q 45 6 52 32 L 44 27 L 38 33 L 32 27 L 25 33 L 19 27 Z M 12 37 L 19 33 L 25 39 L 32 33 L 38 39 L 44 33 L 52 37 Q 53 58 32 58 Q 11 58 12 37 Z"),
        "adult" => {
            p.ring(32.,22.,15.,5.5);
            p.line("M 32 37 L 32 57 M 21 48 L 43 48",5.5);
        }
        "male" => {
            p.ring(24.,39.,16.,5.5);
            p.line("M 36 27 L 55 8 M 37 8 L 55 8 L 55 26",5.5);
        }
        "expecting" => {
            p.ring(32.,32.,25.,4.);
            p.fill("M 32 48 C 5 29 24 14 32 25 C 40 14 59 29 32 48 Z");
        }
        _ => {
            p.dot(29.,10.,7.);
            p.line("M 24 23 L 19 39 L 10 55 M 19 39 L 31 45 L 33 56 M 24 23 L 34 32 L 49 32 M 45 32 Q 51 21 51 36 L 51 56",5.5);
        }
    }
}
