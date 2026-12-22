//! Original 64-unit vector silhouettes. Rasterize once at 2x so the buttons
//! stay sharp at native and high DPI without a platform icon font.
use tiny_skia::{FillRule, LineCap, LineJoin, Paint, Path, PathBuilder, Pixmap, Stroke, Transform};
mod mascot;
mod neutral;
mod pack;
use super::IconSet;
pub(super) use pack::{Cache, Skin};
pub use pack::{StudioIcons, ICON_NAMES};

/// Draw a host control using Studio's 64-unit silhouette grid. Paths are
/// trusted, space-separated absolute M, L, Q, C and Z commands.
pub struct Pen(Pixmap, Paint<'static>, Transform);

impl Default for Pen {
    fn default() -> Self {
        Self::new()
    }
}

impl Pen {
    pub fn image(self) -> bevy::prelude::Image {
        super::ui::image(128, 128, self.output())
    }
    fn new() -> Self {
        let mut paint = Paint { anti_alias: true, ..Default::default() };
        paint.set_color_rgba8(255, 255, 255, 255);
        Self(Pixmap::new(128, 128).unwrap(), paint, Transform::from_scale(2., 2.))
    }
    fn draw(&mut self, path: Path, width: f32) {
        let tr = self.2;
        if width > 0. {
            self.0.stroke_path(
                &path,
                &self.1,
                &Stroke { width, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Default::default() },
                tr,
                None,
            );
        } else {
            self.0.fill_path(&path, &self.1, FillRule::EvenOdd, tr, None);
        }
    }
    pub fn dot(&mut self, x: f32, y: f32, r: f32) {
        self.draw(PathBuilder::from_circle(x, y, r).unwrap(), 0.);
    }
    pub fn ring(&mut self, x: f32, y: f32, r: f32, width: f32) {
        self.draw(PathBuilder::from_circle(x, y, r).unwrap(), width);
    }
    pub fn fill(&mut self, s: &str) {
        self.path(s, 0.);
    }
    pub fn line(&mut self, s: &str, w: f32) {
        self.path(s, w);
    }
    // Only absolute commands in our built-in silhouettes are accepted.
    fn path(&mut self, s: &str, w: f32) {
        let mut p = PathBuilder::new();
        let mut words = s.split_ascii_whitespace();
        while let Some(cmd) = words.next() {
            let mut n = || words.next().unwrap().parse::<f32>().unwrap();
            match cmd {
                "M" => p.move_to(n(), n()),
                "L" => p.line_to(n(), n()),
                "C" => p.cubic_to(n(), n(), n(), n(), n(), n()),
                "Q" => p.quad_to(n(), n(), n(), n()),
                "Z" => p.close(),
                _ => unreachable!("bad glyph token {cmd}"),
            }
        }
        self.draw(p.finish().unwrap(), w);
    }
    fn mirrored(&mut self) {
        let pixels = self.0.data_mut();
        for row in pixels.as_chunks_mut::<{ 128 * 4 }>().0 {
            for i in 0..64 {
                for c in 0..4 {
                    row.swap(i * 4 + c, (127 - i) * 4 + c);
                }
            }
        }
    }
    fn output(self) -> Vec<u8> {
        let mut pixels = self.0.take();
        // Bevy filters straight-alpha masks. Keep the transparent texels
        // white too so downsampling never adds a dark rim to a glyph.
        for p in pixels.as_chunks_mut::<4>().0 {
            p[..3].fill(255);
        }
        pixels
    }
}

fn glyph(name: &str, set: IconSet) -> Vec<u8> {
    let branded = set == IconSet::Kilnivore;
    let mut p = Pen::new();
    match name{
        "head" | "parent_left" | "parent_right" | "gallery" | "card" | "afraid" | "happy" | "idle" | "tired" | "hungry" | "sing" => if branded {mascot::portrait(&mut p, name)} else {neutral::portrait(&mut p,name)},
        "rename"=>{
            p.fill("M 8 42 L 40 10 L 53 23 L 21 55 L 5 59 Z M 12 43 L 10 53 L 20 51 Z M 44 6 Q 49 1 54 6 L 58 10 Q 63 15 57 20 Z");
            p.line("M 34 56 L 57 56",5.);
        }
        "help"=>{
            p.line("M 18 22 C 18 4 47 4 47 21 C 47 32 32 31 32 40",7.);
            p.dot(32.,52.,4.3);
        }
        "arm"=>p.fill("M 7 46 L 16 14 L 25 6 L 38 11 L 33 21 L 24 21 L 21 36 Q 29 28 36 34 Q 47 20 56 34 L 58 49 Q 33 64 7 46 Z"),
        "torso" if !branded => p.fill("M 22 6 Q 32 13 42 6 L 58 17 L 52 31 L 44 27 L 42 42 L 47 55 Q 32 61 17 55 L 22 42 L 20 27 L 12 31 L 6 17 Z"),
        "torso"=>p.fill("M 23 7 L 41 7 Q 40 12 47 15 Q 60 22 60 33 L 51 32 C 59 53 44 57 32 57 C 20 57 5 53 13 32 L 4 33 Q 4 22 17 15 Q 24 12 23 7 Z M 19 46 L 19 36 C 19 16 45 16 45 36 L 45 46 Z"),
        "all_parts"=>{
            for y in [7,25,43] {
                for x in [7,25,43] {
                    let rect=tiny_skia::Rect::from_xywh(x as f32,y as f32,14.,14.).unwrap();
                    p.draw(PathBuilder::from_rect(rect),0.);
                }
            }
        }
        "shelf"=>{
            p.line("M 6 27 L 32 11 L 58 27 L 32 42 Z M 7 37 L 32 52 L 57 37 M 7 47 L 32 61 L 57 47",4.);
            p.fill("M 21 25 L 33 18 L 44 25 L 33 32 Z");
        }
        "keep"=>{
            p.line("M 19 22 L 31 34 L 43 22 M 31 7 L 31 34 M 8 35 L 8 48 L 32 58 L 53 48 L 53 35 M 8 35 L 32 45 L 53 35",5.);
        }
        "open"=>p.fill("M 5 20 L 5 16 Q 5 11 10 11 L 24 11 L 30 17 L 53 17 Q 58 17 58 21 L 58 23 L 5 23 Z M 6 27 L 58 27 Q 62 27 60 32 L 56 50 Q 55 54 51 54 L 12 54 Q 8 54 8 50 L 3 31 Q 2 27 6 27 Z"),
        "save"=>p.fill("M 12 6 L 46 6 L 57 17 L 57 53 Q 57 58 51 58 L 12 58 Q 7 58 7 52 L 7 11 Q 7 6 12 6 Z M 18 9 L 18 25 L 45 25 L 45 9 L 39 9 L 39 20 L 32 20 L 32 9 Z M 17 54 L 17 34 L 47 34 L 47 54 Z"),
        "import"|"export"=>{
            p.line("M 8 40 L 8 52 L 56 52 L 56 40",7.);
            p.fill(if name=="import"{"M 27 6 L 37 6 L 37 26 L 49 26 L 32 44 L 15 26 L 27 26 Z"}else{"M 27 41 L 37 41 L 37 22 L 49 22 L 32 4 L 15 22 L 27 22 Z"});
        }
        "export_model"=>{
            p.line("M 10 39 L 10 51 L 52 51 L 52 39 M 15 26 L 25 14 L 34 28 L 48 17",4.);
            p.dot(15.,26.,6.);p.dot(25.,14.,5.);p.dot(34.,28.,5.);p.dot(48.,17.,6.);
            p.line("M 34 29 L 34 40",5.);
        }
        "glb"=>{
            p.line("M 7 18 L 32 5 L 57 18 L 57 46 L 32 59 L 7 46 Z M 8 18 L 32 31 L 56 18 M 32 31 L 32 58 M 20 12 L 44 24",4.5);
        }
        "undo"|"redo"=>{
            p.fill("M 3 24 L 24 6 L 24 17 C 50 15 64 28 51 55 C 53 32 41 27 24 29 L 24 41 Z");
            if name=="redo"{p.mirrored()}
        }
        "photo"=>{
            p.fill("M 10 16 L 20 16 L 24 9 L 40 9 L 45 16 L 55 16 Q 60 16 60 22 L 60 49 Q 60 55 54 55 L 10 55 Q 4 55 4 49 L 4 22 Q 4 16 10 16 Z M 32 20 C 12 20 12 50 32 50 C 52 50 52 20 32 20 Z");
            p.dot(32.,35.,10.);
        }
        "hand"=>{
            p.fill("M 17 55 C 12 44 9 36 5 29 C 3 22 9 19 14 26 L 21 32 L 21 12 C 21 5 27 5 27 11 L 28 27 L 33 6 C 35 1 41 2 40 8 L 36 28 L 45 10 C 49 5 54 9 51 15 L 42 32 L 54 20 C 59 16 63 21 59 26 L 47 40 C 42 46 45 51 35 58 Q 26 62 17 55 Z");
        }
        "select"=>p.fill("M 11 5 L 55 35 L 36 36 L 47 55 L 37 60 L 26 40 L 12 53 Z"),
        "erase"=>{p.line("M 7 39 L 37 8 L 57 28 L 32 54 L 21 54 Z M 22 54 L 58 54 M 19 28 L 38 47",5.);}
        "down"=>p.line("M 10 22 L 32 44 L 54 22",6.),
        "up"=>p.line("M 10 42 L 32 20 L 54 42",6.),
        "brush"=>{
            p.fill("M 26 32 L 50 6 Q 57 -1 61 6 Q 63 9 58 15 L 34 39 Z M 21 36 L 31 45 Q 28 61 3 59 C 15 54 6 42 21 36 Z");
            p.line("M 24 36 L 32 43",3.);
        }
        "paw"=>p.fill("M 8 45 Q 9 37 20 31 Q 32 23 44 31 Q 55 37 56 45 C 58 60 43 55 32 54 C 21 55 6 60 8 45 Z M 6 15 Q 20 14 21 26 C 19 36 3 34 6 15 Z M 32 3 C 11 31 53 31 32 3 Z M 58 15 Q 44 14 43 26 C 45 36 61 34 58 15 Z"),
        "ear"=>p.fill("M 3 11 Q 17 15 26 23 Q 34 30 27 52 C 14 47 5 34 3 11 Z M 9 21 Q 12 35 22 40 Q 17 29 27 30 Z M 61 11 Q 47 15 38 23 Q 30 30 37 52 C 50 47 59 34 61 11 Z M 55 21 Q 52 35 42 40 Q 47 29 37 30 Z"),
        "mouth"=>{
            p.fill("M 4 23 Q 32 52 60 23 Q 58 51 32 52 Q 6 51 4 23 Z");
            p.fill("M 12 33 Q 13 19 18 12 Q 23 22 23 39 Z M 52 33 Q 51 19 46 12 Q 41 22 41 39 Z");
            p.line("M 4 18 Q 32 37 60 18",3.5);
        }
        "eye"=>{
            p.line("M 3 34 Q 29 -5 61 29 Q 35 66 3 34 Z",4.);
            p.fill("M 32 16 C 10 16 10 48 32 48 C 54 48 54 16 32 16 Z M 32 21 C 18 21 18 43 32 43 C 46 43 46 21 32 21 Z");
            p.dot(27.,26.,5.);
        }
        "nose"=>p.fill("M 5 30 C 4 9 60 9 59 30 Q 58 38 43 45 Q 32 54 21 45 Q 6 38 5 30 Z M 13 30 Q 24 23 27 41 Q 9 36 13 30 Z M 51 30 Q 40 23 37 41 Q 55 36 51 30 Z"),
        "leg"=>p.fill("M 27 4 Q 44 5 52 12 L 39 25 L 42 39 Q 30 47 26 58 L 10 57 L 4 60 Q 8 49 19 51 L 30 37 L 21 20 Z"),
        "horn"=>p.fill("M 4 8 Q 27 14 29 51 Q 19 56 6 51 C 12 40 16 23 4 8 Z M 60 8 Q 37 14 35 51 Q 45 56 58 51 C 52 40 48 23 60 8 Z M 12 42 L 25 38 L 25 42 Z M 52 42 L 39 38 L 39 42 Z"),
        "shell"=>p.fill("M 30 52 L 23 12 Q 32 4 41 12 L 34 52 Z M 26 50 L 11 20 Q 12 14 20 13 Z M 38 50 L 44 13 Q 52 14 53 20 Z M 23 50 Q -5 38 8 23 Z M 41 50 Q 69 38 56 23 Z M 21 51 Q 32 55 43 51 L 46 56 L 18 56 Z"),
        "wing"=>p.fill("M 5 47 Q 17 48 20 33 C 23 16 42 21 61 7 Q 57 23 35 25 L 59 23 Q 55 34 34 33 L 53 39 Q 47 45 31 41 L 42 49 Q 37 54 25 47 L 30 55 Q 23 57 18 49 L 18 56 Q 8 55 5 47 Z"),
        "tail"=>p.fill("M 8 55 Q 5 43 11 34 C 29 46 54 38 48 21 C 43 10 30 13 30 26 C 20 18 28 3 42 5 C 67 8 64 40 44 51 Q 28 61 8 55 Z"),
        "drop"=>p.fill("M 5 21 C 6 7 55 6 59 19 Q 60 24 53 26 C 48 30 57 45 50 45 C 43 45 50 28 43 28 C 34 28 39 44 37 53 C 36 61 27 61 28 52 C 30 39 30 27 23 28 C 16 29 24 43 16 44 C 9 43 18 31 10 27 Q 4 26 5 21 Z"),
        "move"=>{
            p.line("M 32 9 L 32 55 M 9 32 L 55 32",4.5);
            p.fill("M 32 2 L 23 15 L 41 15 Z M 32 62 L 23 49 L 41 49 Z M 2 32 L 15 23 L 15 41 Z M 62 32 L 49 23 L 49 41 Z");
        }
        "rotate"|"spin"=>{
            p.line("M 8 26 Q 20 0 52 19 M 56 38 Q 43 64 12 45",5.5);
            p.fill("M 56 7 L 58 28 L 37 25 Z M 8 57 L 6 36 L 27 39 Z");
        }
        "scale"=>p.line("M 10 38 L 10 54 L 26 54 M 10 54 L 28 36 M 38 10 L 54 10 L 54 26 M 54 10 L 36 28",6.),
        "cube"|"body"=>p.line("M 32 5 L 56 19 L 56 46 L 32 59 L 8 46 L 8 19 Z M 8 19 L 32 32 L 56 19 M 32 32 L 32 59",4.5),
        "mirror"|"sides"=>{
            p.fill("M 3 32 L 23 15 L 23 49 Z");
            if name=="mirror"{p.fill("M 61 32 L 41 15 L 41 49 Z");}
            p.line("M 32 5 L 32 11 M 32 21 L 32 27 M 32 37 L 32 43 M 32 53 L 32 59",4.);
        }
        "morph"|"spine"|"chain"=>{
            let points:&[(f32,f32)]=if name=="morph"{p.line("M 13 43 L 18 14 L 46 9 L 55 36 L 36 54 Z",3.);
                &[(13.,43.),(18.,14.),(46.,9.),(55.,36.),(36.,54.)]}
            else{p.line("M 19 54 L 33 40 L 25 23 L 46 8",5.);&[(19.,54.),(33.,40.),(25.,23.),(46.,8.)]};
            for &(x,y) in points{p.dot(x,y,6.);}
        }
        "clone"=>p.line("M 23 23 L 56 23 L 56 56 L 23 56 Z M 14 41 L 8 41 L 8 8 L 41 8 L 41 14",5.),
        "trash"=>{p.line("M 9 16 L 55 16 M 24 9 L 40 9 M 15 23 L 19 55 L 45 55 L 49 23 M 27 28 L 28 46 M 37 28 L 36 46",5.);}
        "plus"|"minus"=>{
            p.line("M 12 32 L 52 32",6.);
            if name=="plus"{p.line("M 32 12 L 32 52",6.);}
        }
        "close"=>p.line("M 12 12 L 52 52 M 52 12 L 12 52",6.),
        "back"|"next"=>{
            p.line("M 41 10 L 19 32 L 41 54",7.);
            if name=="next"{p.mirrored();}
        }
        "random"=>{
            p.line("M 13 9 L 51 9 Q 56 9 56 15 L 56 49 Q 56 55 51 55 L 13 55 Q 8 55 8 49 L 8 15 Q 8 9 13 9 Z",4.5);
            for (x,y) in [(20.,20.),(44.,20.),(32.,32.),(20.,44.),(44.,44.)]{p.dot(x,y,4.5);}
        }
        "baby" | "adult" | "male" | "elder" | "expecting" => if branded {mascot::family(&mut p, name)} else {neutral::family(&mut p,name)},
        "serpent"=>p.line("M 6 49 C 58 60 7 31 28 29 C 60 25 29 6 54 11",8.),
        "breed"|"love"=>{
            p.fill("M 32 56 C -11 26 10 -7 32 17 C 54 -7 75 26 32 56 Z");
            if name=="breed"{p.dot(32.,9.,4.);}
        }
        "dna"=>{
            p.line("M 18 6 C 16 29 49 34 46 58 M 46 6 C 49 29 16 34 18 58 M 19 11 L 45 11 M 24 20 L 40 20 M 24 44 L 40 44 M 19 53 L 45 53",4.);
        }
        "palette"=>{
            p.fill("M 31 57 C -5 57 -3 8 32 6 C 59 5 71 40 46 38 Q 33 36 39 49 Q 43 57 31 57 Z M 13 30 C 6 30 6 40 13 40 C 20 40 20 30 13 30 Z M 21 17 C 14 17 14 27 21 27 C 28 27 28 17 21 17 Z M 35 12 C 28 12 28 22 35 22 C 42 22 42 12 35 12 Z M 49 20 C 42 20 42 30 49 30 C 56 30 56 20 49 20 Z");
        }
        "wet"=>{
            p.fill("M 32 3 Q 54 28 52 39 C 51 66 12 66 11 39 Q 10 27 32 3 Z M 20 35 Q 20 49 32 49 Q 17 42 20 35 Z");
        }
        "belly"=>{p.ring(32.,32.,24.,4.);p.fill("M 20 36 C 20 53 44 53 44 36 C 44 27 20 27 20 36 Z");}
        "pick"=>{p.line("M 8 56 L 16 39 L 38 17 L 47 26 L 25 48 Z M 30 12 L 52 34 M 44 20 L 55 9",5.);}
        "comb"=>p.line("M 11 49 L 51 9 L 57 15 L 17 55 Z M 18 41 L 7 30 M 26 33 L 15 22 M 34 25 L 23 14 M 42 17 L 31 6",4.),
        "fur"=>p.line("M 10 56 Q 8 36 14 22 M 22 56 Q 22 30 30 10 M 34 56 Q 36 32 44 14 M 46 56 Q 50 38 56 26",5.),
        "thicker"=>{
            p.line("M 32 11 L 32 53",13.);
            p.line("M 14 24 L 6 32 L 14 40 M 50 24 L 58 32 L 50 40",4.);
        }
        "thinner"=>{
            p.line("M 32 11 L 32 53",5.);
            p.line("M 11 24 L 19 32 L 11 40 M 53 24 L 45 32 L 53 40",4.);
        }
        "trim"=>{p.ring(14.,46.,8.,4.);p.ring(40.,49.,8.,4.);p.line("M 19 40 L 53 9 M 36 42 L 16 9",4.);}
        "clear"=>p.line("M 7 40 L 37 8 L 56 26 L 29 55 L 23 55 Z M 17 31 L 37 49 M 30 55 L 56 55",5.),
        "spots"=>{for (x,y,r) in [(18.,18.,9.),(42.,12.,4.),(46.,32.,10.),(12.,39.,5.),(28.,49.,9.),(48.,51.,5.)]{p.dot(x,y,r);}}
        "pause"=>p.fill("M 13 10 L 26 10 L 26 54 L 13 54 Z M 38 10 L 51 10 L 51 54 L 38 54 Z"),
        "play"=>p.fill("M 16 7 L 56 32 L 16 57 Z"),
        "walk" | "run" | "wave" | "dance" | "jump" | "grab" | "pose" | "test" => mascot::action(&mut p, name, branded),
        "inspect" => {
            p.ring(26., 26., 18., 5.);
            p.line("M 40 40 L 56 56", 8.);
        }
        "curious" => {
            p.line("M 6 35 Q 30 7 58 35 Q 33 63 6 35 Z M 6 21 Q 12 13 23 11", 4.5);
            p.dot(38., 34., 9.);
        }
        "sleep"=>{
            p.fill("M 39 6 C 18 30 40 50 58 40 C 47 70 3 58 6 30 Q 10 5 39 6 Z");
            p.fill("M 49 8 L 52 17 L 60 19 L 52 22 L 49 30 L 46 22 L 38 19 L 46 17 Z");
        }
        "rest"=>p.line("M 6 17 L 6 50 M 6 41 L 58 41 L 58 50 M 14 32 L 22 32 M 31 31 L 53 31",6.),
        "hurt"=>p.line("M 32 4 L 37 20 L 54 10 L 47 26 L 61 32 L 45 38 L 53 55 L 36 44 L 30 60 L 25 44 L 10 52 L 18 36 L 3 31 L 18 25 L 12 11 L 27 20 Z",3.),
        "sun"=>{p.ring(32.,32.,13.,4.);p.line("M 32 4 L 32 11 M 32 53 L 32 60 M 4 32 L 11 32 M 53 32 L 60 32 M 12 12 L 17 17 M 47 47 L 52 52 M 12 52 L 17 47 M 47 17 L 52 12",4.);}
        "mountain"=>p.fill("M 3 52 L 26 10 L 39 31 L 46 22 L 62 52 Z M 18 32 L 26 21 L 33 32 L 26 29 Z"),
        "frame"=>p.line("M 7 23 L 7 8 L 22 8 M 42 8 L 57 8 L 57 23 M 57 41 L 57 56 L 42 56 M 22 56 L 7 56 L 7 41",5.),
        "size"=>{p.ring(32.,32.,22.,4.);p.dot(32.,32.,9.);}
        "water"=>p.line("M 5 24 Q 16 14 26 24 Q 36 34 46 24 Q 51 19 59 21 M 5 43 Q 16 33 26 43 Q 36 53 46 43 Q 51 38 59 40",5.),
        "target"=>{p.ring(32.,32.,24.,4.);p.ring(32.,32.,14.,4.);p.dot(32.,32.,6.);}
        "cross"=>p.line("M 8 15 L 19 15 L 44 49 L 56 49 M 8 49 L 19 49 L 44 15 L 56 15 M 46 7 L 56 15 L 46 23 M 46 41 L 56 49 L 46 57",4.),
        "spark"=>p.fill("M 27 3 C 28 26 36 30 55 32 C 38 33 29 39 27 60 C 24 40 19 35 3 32 C 18 30 25 23 27 3 Z M 51 1 L 54 11 L 63 14 L 54 17 L 51 26 L 48 17 L 39 14 L 48 11 Z"),
        "sound"=>p.line("M 6 23 L 16 23 L 28 12 L 28 52 L 16 41 L 6 41 Z M 38 22 Q 48 32 38 42 M 46 13 Q 64 32 46 51",4.5),
        "check"=>p.line("M 9 32 L 25 48 L 55 14",7.),
        _=>{debug_assert!(false,"unknown icon {name}");p.ring(32.,32.,21.,5.);}
    }
    p.output()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icons_distinct_for_wet_belly_and_fur_comb() {
        let alpha = |name| glyph(name, IconSet::Kilnivore).chunks(4).map(|p| p[3]).collect::<Vec<_>>();
        for (a, b) in [("wet", "belly"), ("fur", "comb")] {
            assert!(ICON_NAMES.contains(&a) && ICON_NAMES.contains(&b));
            assert_ne!(alpha(a), alpha(b), "{a} and {b} share a mask");
        }
    }
}
