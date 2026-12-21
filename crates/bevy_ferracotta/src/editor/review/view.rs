//! Orthographic import preview. The nearest source triangle at each pixel
//! is also the one selected by the brush, including at occluding edges.
use super::*;
use ferracotta_core::{BakedMesh, ImportMode};

struct Camera {
    angles: Vec2,
    zoom: f32,
    pan: Vec2,
}

pub(super) struct View {
    surface: BakedMesh,
    start: f32,
    camera: Camera,
    pub size: UVec2,
    rgba: Vec<u8>,
    ids: Vec<u32>,
    /// Projected corners of each source triangle, for depth painting.
    tris: Vec<[Vec2; 3]>,
    /// Theme colors baked into `rgba` and selection tint. A theme change re-renders.
    backdrop: Option<[Vec3; 4]>,
    pub dirty: bool,
    pub handle: Option<Handle<Image>>,
}

impl View {
    pub fn new(draft: &ImportDraft) -> Self {
        let coat = CoatAppearance { primary_rgb: [255; 3], pattern: CoatPattern::Solid, belly_patch: 0., ..default() };
        let mut surface = draft.mesh().bake(&[], &coat);
        // Keep even a zero-area face's number in the picking buffer. A mesh
        // that failed to bake has no positions for those indices to name.
        if !surface.positions.is_empty() {
            surface.indices = draft.mesh().triangles.iter().flatten().copied().collect();
        }
        let start = if draft.plan().mode == ImportMode::Part { 0.0 } else { std::f32::consts::PI };
        let mut this = Self {
            surface,
            start,
            camera: Camera { angles: Vec2::ZERO, zoom: 1., pan: Vec2::ZERO },
            size: UVec2::ZERO,
            rgba: vec![],
            ids: vec![],
            tris: vec![],
            backdrop: None,
            dirty: true,
            handle: None,
        };
        this.reset();
        this
    }

    pub fn reset(&mut self) {
        self.camera = Camera { angles: Vec2::new(self.start + 0.34, 0.09), zoom: 1., pan: Vec2::ZERO };
        self.size = UVec2::ZERO;
    }
    pub fn orbit(&mut self, delta: Vec2) {
        self.camera.angles.x += delta.x * 0.009;
        self.camera.angles.y = (self.camera.angles.y + delta.y * 0.009).clamp(-1.57, 1.57);
        self.size = UVec2::ZERO;
    }
    pub fn pan(&mut self, delta: Vec2) {
        self.camera.pan = (self.camera.pan + delta).clamp(Vec2::splat(-3.), Vec2::splat(3.));
        self.size = UVec2::ZERO;
    }
    pub fn zoom(&mut self, steps: f32, around: Vec2) {
        if !steps.is_finite() || !around.is_finite() {
            return;
        }
        let old = self.camera.zoom;
        self.camera.zoom = (old * 1.16f32.powf(steps)).clamp(0.35, 9.);
        // Match pan(), so a later middle-drag does not snap the view.
        self.camera.pan =
            (around - (around - self.camera.pan) * (self.camera.zoom / old)).clamp(Vec2::splat(-3.), Vec2::splat(3.));
        self.size = UVec2::ZERO;
    }
    #[cfg(test)]
    pub fn camera(&self) -> (f32, Vec2) {
        (self.camera.zoom, self.camera.pan)
    }

    pub fn project(&mut self, size: Vec2, style: &StudioTheme) {
        let extent = (size * (1400. / size.max_element()).min(1.6)).round().max(Vec2::splat(8.)).as_uvec2();
        let backdrop = [theme::v(style.ink), theme::v(style.halo), theme::v(style.accent), theme::v(style.highlight)];
        if extent == self.size && self.backdrop == Some(backdrop) {
            return;
        }
        self.size = extent;
        self.backdrop = Some(backdrop);
        let wh = extent.as_vec2();
        let w = extent.x as usize;
        let h = extent.y as usize;
        let angle = self.camera.angles;
        let mut preview = thumbnail::Preview::default();
        let q = Quat::from_euler(EulerRot::XYZ, angle.y, angle.x, 0.);
        preview.add(&self.surface, Transform::IDENTITY, q);
        let (a, b) = (Vec3::from_array(self.surface.bounds_min), Vec3::from_array(self.surface.bounds_max));
        let center = q * ((a + b) * 0.5);
        let scale = wh.min_element() * 0.84 * self.camera.zoom / (b - a).max_element().max(0.00001);
        let offset = (wh * (Vec2::splat(0.5) + self.camera.pan)).extend(0.);
        for p in &mut preview.points {
            *p = (*p - center) * Vec3::new(scale, -scale, scale) + offset;
        }
        self.tris = preview.triangles.iter().map(|tri| tri.map(|i| preview.points[i].xy())).collect();
        self.rgba.resize(w * h * 4, 0);
        for (i, pixel) in self.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let uv = Vec2::new((i % w) as f32, (i / w) as f32) / wh;
            let diffuse = (1. - uv.distance_squared(Vec2::new(0.50, 0.46)) * 2.6).max(0.).powi(3);
            let shadow = (1. - ((uv - Vec2::new(0.5, 0.91)) * Vec2::new(3.7, 19.)).length_squared()).max(0.).powi(3);
            let c = theme::v(style.ink).lerp(theme::v(style.halo), diffuse * 0.72) * (1. - 0.7 * shadow);
            pixel.copy_from_slice(&[c.x as u8, c.y as u8, c.z as u8, 255]);
        }
        self.ids.resize(w * h, u32::MAX);
        self.ids.fill(u32::MAX);
        preview.rasterize(w, h, &mut self.rgba, &mut self.ids);
        self.dirty = true;
    }

    pub fn pick(&self, uv: Vec2) -> Option<usize> {
        // `as u32` saturates a negative or NaN coordinate onto pixel 0.
        if !uv.is_finite() || !uv.cmpge(Vec2::ZERO).all() || !uv.cmplt(Vec2::ONE).all() {
            return None;
        }
        let p = (uv * self.size.as_vec2()).as_uvec2();
        if !p.cmplt(self.size).all() {
            return None;
        }
        let id = self.ids[(p.y * self.size.x + p.x) as usize];
        (id != u32::MAX).then_some(id as usize)
    }

    /// Brush a continuous segment, even if the pointer crossed several
    /// triangles between frames. Only opt-in depth painting reaches the back.
    pub fn stroke(&self, range: [Vec2; 2], radius: f32, through: bool, mut paint: impl FnMut(usize)) {
        let wh = self.size.as_vec2();
        let [a, b] = range.map(|v| v * wh);
        let d = b - a;
        let den = d.length_squared().max(1e-7);
        let inside = |p: Vec2| {
            let nearest = a + d * ((p - a).dot(d) / den).clamp(0., 1.);
            p.distance_squared(nearest) <= radius * radius
        };
        if through {
            // A large face can span the brush with its centroid outside.
            // Test the centroid, the corners and the brush inside the face.
            let contains = |[p, q, r]: [Vec2; 3], x: Vec2| {
                let side = |u: Vec2, v: Vec2| (v - u).perp_dot(x - u);
                let (s, t, w) = (side(p, q), side(q, r), side(r, p));
                (s >= 0. && t >= 0. && w >= 0.) || (s <= 0. && t <= 0. && w <= 0.)
            };
            for (i, &tri) in self.tris.iter().enumerate() {
                let center = (tri[0] + tri[1] + tri[2]) / 3.;
                if inside(center) || tri.iter().any(|&p| inside(p)) || contains(tri, a) || contains(tri, b) {
                    paint(i);
                }
            }
        }
        let lo = (a.min(b) - radius).max(Vec2::ZERO).as_uvec2();
        let hi = (a.max(b) + radius + 1.).min(wh).as_uvec2();
        for y in lo.y..hi.y {
            for x in lo.x..hi.x {
                let id = self.ids[(y * self.size.x + x) as usize];
                // The rasterizer samples pixel centers.
                if id != u32::MAX && inside(Vec2::new(x as f32 + 0.5, y as f32 + 0.5)) {
                    paint(id as usize)
                }
            }
        }
    }

    pub fn texture(
        &mut self,
        images: &mut Assets<Image>,
        plan: &ImportPlan,
        selected: usize,
        style: &StudioTheme,
    ) -> Handle<Image> {
        if self.dirty || self.handle.is_none() {
            let mut pixels = self.rgba.clone();
            if plan.mode == ImportMode::Creature {
                let w = self.size.x as usize;
                let group = |i: usize| plan.assignments.get(self.ids[i] as usize).copied().unwrap_or(255) as usize;
                for (i, p) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let g = group(i);
                    if g == 255 {
                        continue;
                    }
                    let lit = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
                    let lum = lit.dot(Vec3::new(0.27, 0.63, 0.10)) / 255.;
                    let x = i % w;
                    let edge = g == selected
                        && i >= w
                        && i + w < self.ids.len()
                        && x > 0
                        && x + 1 < w
                        && [i - 1, i + 1, i - w, i + w].iter().any(|&j| group(j) != g);
                    let c = if g == selected {
                        if edge {
                            theme::v(style.highlight)
                        } else {
                            theme::v(style.accent) * lum.max(0.20) + Vec3::splat((lum - 0.88).max(0.) * 230.)
                        }
                    } else {
                        lit * 0.87
                    };
                    p[..3].copy_from_slice(&c.to_array().map(|x| x as u8));
                }
            }
            let mut pixels = Some(pixels);
            let reused = self.handle.as_ref().and_then(|h| images.get_mut(h)).is_some_and(|mut img| {
                let sz = img.texture_descriptor.size;
                if sz.width == self.size.x && sz.height == self.size.y {
                    img.data = pixels.take();
                    true
                } else {
                    false
                }
            });
            if !reused {
                self.handle = Some(images.add(ui::image(self.size.x, self.size.y, pixels.unwrap())));
            }
            self.dirty = false;
        }
        self.handle.as_ref().unwrap().clone()
    }
}
