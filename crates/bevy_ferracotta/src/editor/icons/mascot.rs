//! Kilnivore as a small, single-ink mark. Broad ears, two hooks and a short
//! rounded jaw read even when the head occupies only half of a toolbar icon.
use super::{Pen, Transform};
use tiny_skia::BlendMode;

impl Pen {
    fn cut(&mut self, draw: impl FnOnce(&mut Self)) {
        self.1.blend_mode = BlendMode::DestinationOut;
        draw(self);
        self.1.blend_mode = BlendMode::SourceOver;
    }

    fn stamp(&mut self, x: f32, y: f32, width: f32, paint: impl FnOnce(&mut Self)) {
        let prev = self.2;
        let k = width / 64.;
        self.2 = prev.pre_concat(Transform::from_row(k, 0., 0., k, x, y));
        paint(self);
        self.2 = prev;
    }

    fn head(&mut self, expression: &str) {
        self.fill("M 2 11 Q 0 6 5 8 L 21 16 Q 23 10 17 5 Q 26 4 29 14 L 35 14 Q 38 4 47 5 Q 41 10 43 16 L 59 8 Q 64 6 62 11 Q 59 31 50 36 C 50 47 41 55 32 55 C 23 55 14 47 14 36 Q 5 31 2 11 Z");
        self.cut(|p| {
            if expression != "small" {
                p.fill("M 7 15 Q 8 25 14 30 Q 12 22 19 21 Z M 57 15 Q 56 25 50 30 Q 52 22 45 21 Z");
            }
            match expression {
                "happy" => p.line("M 20 31 Q 24 23 28 31 M 36 31 Q 40 23 44 31", 3.8),
                "tired" => p.line("M 19 30 L 27 32 M 37 32 L 45 30", 4.5),
                "idle" | "afraid" | "baby" => {
                    let r = if expression == "idle" { 3.6 } else { 5. };
                    p.dot(23., 29., r);
                    p.dot(41., 29., r);
                }
                _ => p.fill("M 18 24 Q 25 24 29 33 Q 18 35 18 24 Z M 46 24 Q 39 24 35 33 Q 46 35 46 24 Z"),
            }
            match expression {
                "small" => {}
                "afraid" | "sing" => p.dot(32., 43., 5.6),
                "tired" => p.line("M 26 43 L 38 43", 3.8),
                "idle" => p.line("M 25 40 Q 32 44 39 40", 3.8),
                "happy" | "hungry" => p.fill("M 20 37 Q 32 40 44 37 Q 41 48 32 48 Q 23 48 20 37 Z"),
                _ => p.line("M 20 39 Q 32 48 44 38", 3.6),
            }
        });
        match expression {
            "hungry" => self.fill("M 31 46 Q 37 36 40 44 L 39 49 L 31 49 Z"),
            "afraid" => self.line("M 17 20 L 24 17 M 40 17 L 47 20", 3.),
            _ => {}
        }
    }
}

pub(super) fn portrait(p: &mut Pen, name: &str) {
    match name {
        "parent_left" | "parent_right" => {
            p.stamp(0., 10., 49., |p| p.head("head"));
            p.line("M 54 4 L 54 18 M 47 11 L 61 11", 5.);
            if name == "parent_right" {
                p.mirrored();
            }
        }
        "gallery" | "card" => {
            p.line("M 5 8 L 59 8 L 59 56 L 5 56 Z", 5.);
            p.stamp(11., 13., 42., |p| p.head("head"));
            if name == "card" {
                p.dot(56., 9., 7.);
            }
        }
        _ => p.head(name),
    }
}

pub(super) fn family(p: &mut Pen, name: &str) {
    if name == "baby" {
        p.stamp(4., -1., 56., |p| p.head("baby"));
        p.cut(|p| p.fill("M 8 33 L 21 39 L 32 33 L 43 39 L 56 33 L 56 55 L 8 55 Z"));
        p.fill("M 10 39 L 21 44 L 32 38 L 43 44 L 54 39 Q 53 61 32 61 Q 11 61 10 39 Z");
        return;
    }
    // A curled tail and a negative kiln opening keep the stage glyphs
    // recognizable without depending on the current creature or coat.
    p.fill("M 30 53 C -4 56 0 28 12 30 Q 21 31 17 40 Q 14 32 10 37 C 8 43 17 46 30 42 Z");
    p.fill("M 28 29 Q 18 33 20 43 L 25 41 Q 20 49 25 54 L 20 58 Q 19 61 24 61 L 33 61 L 35 56 L 43 56 L 45 61 L 55 61 Q 59 60 55 57 L 52 54 Q 57 48 53 40 L 60 44 Q 60 34 50 29 Z");
    if name == "expecting" {
        p.dot(39., 43., 18.);
    }
    p.stamp(21., 1., 42., |p| p.head("small"));
    if name == "expecting" {
        p.cut(|p| p.fill("M 39 54 C 15 38 34 31 39 39 C 44 31 63 38 39 54 Z"));
        p.fill("M 10 25 C -6 11 5 4 10 12 C 15 4 26 11 10 25 Z");
    } else {
        p.cut(|p| p.fill("M 32 51 L 32 46 C 32 35 46 35 46 46 L 46 51 Z"));
    }
    match name {
        "adult" => {
            p.ring(10., 10., 6.5, 4.);
            p.line("M 10 17 L 10 25 M 5 22 L 15 22", 4.);
        }
        "male" => {
            p.ring(10., 17., 6.5, 4.);
            p.line("M 15 12 L 20 4 M 13 4 L 20 4 L 20 11", 4.);
        }
        "elder" => {
            p.line("M 4 13 C 4 3 19 2 16 13 L 12 24", 5.);
            p.fill("M 30 29 L 39 33 L 49 29 L 39 45 Z");
        }
        _ => {}
    }
}

pub(super) fn action(p: &mut Pen, name: &str, branded: bool) {
    let running = name == "run" || name == "test";
    let x = if running { 41. } else { 32. };
    if name == "test" {
        p.line("M 4 18 L 20 18 M 9 10 L 17 10", 3.5);
    }
    let (limbs, body) = match name {
        "run" | "test" => {
            ("M 11 33 L 23 24 L 37 23 L 48 33 L 58 25 M 37 23 L 26 36 L 44 39 L 37 56 M 26 36 L 18 47 L 5 47", 30.)
        }
        "walk" => {
            ("M 10 35 L 23 24 L 34 23 L 43 33 L 52 31 M 33 22 L 28 36 L 40 44 L 43 56 M 28 36 L 25 44 L 12 54", 31.)
        }
        "wave" => ("M 8 9 L 13 27 L 31 23 L 43 26 L 51 38 M 32 22 L 32 37 L 44 57 M 32 37 L 21 57", 32.),
        "grab" => ("M 55 17 L 47 25 L 34 24 L 45 34 L 57 34 M 32 22 L 28 37 L 40 56 M 28 37 L 17 56", 30.),
        "jump" => ("M 8 9 L 21 25 L 43 25 L 56 9 M 32 24 L 34 39 L 46 45 L 43 56 M 34 39 L 17 50", 33.),
        "dance" => ("M 8 8 L 19 24 L 35 24 L 46 32 L 55 21 M 30 24 L 36 37 L 50 53 M 36 37 L 20 38 L 13 50", 34.),
        _ => ("M 8 28 L 22 23 L 38 23 L 54 28 M 32 23 L 32 37 L 45 55 M 32 37 L 21 55", 32.),
    };
    p.line(limbs, 7.);
    if branded {
        p.dot(body, 31., 9.5);
        p.stamp(x - 15., -1., 30., |p| p.head("small"));
    } else {
        p.dot(x, 10., 7.);
    }
}
