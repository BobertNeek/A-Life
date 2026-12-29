//! One visual layout drives both drawing and hit testing, including on
//! resized, high-DPI windows.
use super::StudioAction as Act;
use super::ToolCommand as Cmd;
use super::*;
use crate::CreatureExpression;
use bevy::{
    asset::RenderAssetUsages,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use std::collections::HashMap;
use tools::FileAction;
mod layout;
mod material;
mod pattern;
use layout::layout;
use theme::{mix, rgb};

#[derive(Resource, Default, Clone)]
pub struct StudioFonts {
    pub regular: Handle<Font>,
    pub bold: Handle<Font>,
}

pub fn install_fonts(mut library: ResMut<Assets<Font>>, mut fonts: ResMut<StudioFonts>) {
    let mut load = |data: &[u8]| library.add(Font::from_bytes(data.to_vec()));
    fonts.regular = load(include_bytes!("fonts/FiraSans-Regular.ttf"));
    fonts.bold = load(include_bytes!("fonts/FiraSans-Bold.ttf"));
}

#[derive(Default, Resource)]
pub(super) struct Hud {
    root: Option<Entity>,
    cells: Vec<Entity>,
    help: Option<&'static str>,
    items: Vec<Cell>,
    hover: Option<usize>,
    flyout_until: f32,
    wheel: f32,
    suppress_hover: bool,
    color_drag: Option<Art>,
    color_source: [u8; 3],
    changed: f32,
    carried: Option<(Entity, String)>,
    tip: Option<Entity>,
    tip_text: String,
    tip_font: f32,
    message: Option<(String, f32, bool)>,
    pub(super) host_notice: Option<String>,
}

pub(super) fn scroll(
    mut hud: ResMut<Hud>,
    mut state: ResMut<StudioState>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut wheel: MessageReader<MouseWheel>,
) {
    let scroll = scaling::wheel_lines(wheel.read());
    if state.active_tab == StudioTab::Sculpt
        && !state.tools.gallery
        && !state.tools.quick_help
        && !state.tools.confirm_autogen
        && !state.tools.hidden
        && state.tools.import.is_none()
        && !state.left(&mouse_buttons).held
    {
        if let Some(page) = hud.scroll_parts(scroll) {
            state.browse_parts(page);
        }
    }
}

impl Hud {
    /// Only intercept a wheel gesture within the paged tray. Accumulate
    /// fractional trackpad scroll, using the same destinations as the buttons.
    pub(super) fn scroll_parts(&mut self, lines: f32) -> Option<usize> {
        let inside = self.hover.and_then(|i| self.items.get(i)).is_some_and(|c| {
            matches!(c.action, Some(Act::SelectPart(_) | Act::Tool(Cmd::Browse(_))))
                || c.shape == Shape::Panel
                    && self
                        .items
                        .iter()
                        .any(|p| matches!(p.action, Some(Act::SelectPart(_))) && c.rect.contains(p.rect.center()))
        });
        if !inside {
            self.wheel = 0.;
            return None;
        }
        if lines == 0. {
            return None;
        }
        if self.wheel.signum() != lines.signum() {
            self.wheel = 0.;
        }
        self.wheel += lines;
        if self.wheel.abs() < 0.9 {
            return None;
        }
        self.wheel = 0.;
        let arrow = if lines < 0. { "next" } else { "back" };
        self.items.iter().find_map(|c| match c.action {
            Some(Act::Tool(Cmd::Browse(page))) if c.art == Some(Art::Glyph(arrow)) => Some(page),
            _ => None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Art {
    Glyph(&'static str),
    Part(String),
    Ball(usize),
    Surface(SurfaceTexture, [u8; 3]),
    FinishSample(SurfaceTexture, [u8; 3]),
    Label(String),
    Meter(String, u16),
    Influence,
    Pattern(CoatPattern, [[u8; 3]; 3]),
    Plan(usize),
    Swatch([u8; 3]),
    Spectrum,
    Value,
    Portrait(Handle<Image>),
    Name(String),
    Prompt { title: String, body: String },
    Choice { icon: &'static str, label: String },
}
impl Art {
    // Keep short labels inside the swatch. Tooltips show each full name.
    fn swatch_label(&self) -> Option<&'static str> {
        match self {
            Self::Surface(SurfaceTexture::Terracotta, _) => Some("Clay"),
            Self::Surface(SurfaceTexture::Metal, _) => Some("Metal"),
            Self::Surface(surface, _) => Some(surface.label()),
            Self::Pattern(CoatPattern::BellyFade, _) => Some("Belly"),
            Self::Pattern(pattern, _) => Some(pattern.label()),
            _ => None,
        }
    }
}

#[derive(Default, Resource)]
pub(super) struct Artwork(HashMap<Art, Handle<Image>>);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    Panel,
    Bubble,
    Category,
    Button,
    Tile,
    Flat,
    Divider,
    Scrim,
}
#[derive(Clone, Debug, PartialEq)]
struct Cell {
    rect: Rect,
    shape: Shape,
    art: Option<Art>,
    action: Option<Act>,
    tip: String,
    active: bool,
}

pub(super) fn image(width: u32, height: u32, pixels: Vec<u8>) -> Image {
    Image::new(
        Extent3d { width, height, depth_or_array_layers: 1 },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    )
}

fn wheel(uv: Vec2, value: f32) -> [u8; 3] {
    let p = uv * 2. - Vec2::ONE;
    let hue = (-p.y).atan2(p.x).to_degrees().rem_euclid(360.);
    let c = Srgba::from(Color::hsv(hue, p.length().min(1.), value));
    [c.red, c.green, c.blue].map(|v| (v * 255.).round() as u8)
}

fn ball(a: &Art) -> Vec<u8> {
    let marking = match a {
        Art::Pattern(p, colors) => Some(pattern::Preview::new(*p, *colors)),
        Art::Ball(i) => {
            let c = COAT_THEMES[*i].coat;
            Some(pattern::Preview::new(c.pattern, [c.primary_rgb, c.secondary_rgb, c.accent_rgb]))
        }
        _ => None,
    };
    let mut pixels = Vec::with_capacity(128 * 128 * 4);
    for j in 0..128 {
        for i in 0..128 {
            let u = i as f32 / 127.;
            let v = j as f32 / 127.;
            if matches!(a, Art::Spectrum | Art::Value) {
                pixels.extend(if *a == Art::Value { [(u * 255.) as u8; 3] } else { wheel(Vec2::new(u, v), 1.) });
                pixels.push(if *a == Art::Spectrum && (Vec2::new(u, v) * 2. - Vec2::ONE).length() > 1. {
                    0
                } else {
                    255
                });
                continue;
            }
            let x = u * 2. - 1.;
            let y = 1. - v * 2.;
            let h = 1. - x * x - y * y;
            if h <= 0.02 {
                pixels.extend([0; 4]);
                continue;
            }
            let z = h.sqrt();
            let n = Vec3::new(x, y, z);
            let color = if let Some(preview) = &marking {
                preview.color(x, y)
            } else if let Art::Swatch(c) = a {
                Vec3::from_array(c.map(f32::from)) / 255.
            } else {
                unreachable!("only color swatches and patterns use ball shading");
            };
            let diffuse = n.dot(Vec3::new(-0.45, 0.72, 0.52));
            let light = if marking.is_some() { 0.84 + 0.23 * diffuse } else { 1. };
            let glint =
                n.dot(Vec3::new(-0.30, 0.45, 0.84)).max(0.).powi(37) * if marking.is_some() { 0.15 } else { 0.36 };
            for c in color.to_array() {
                pixels.push((255. * (c * light + glint)).clamp(0., 255.) as u8);
            }
            pixels.push(255);
        }
    }
    pixels
}

impl Artwork {
    fn handle(
        &mut self,
        key: &Art,
        registry: &CreaturePartRegistry,
        shelf: &library::Shelf,
        images: &mut Assets<Image>,
    ) -> Handle<Image> {
        if let Art::Portrait(handle) = key {
            return handle.clone();
        }
        if self.0.len() > 320 {
            self.0.clear();
        }
        self.0
            .entry(key.clone())
            .or_insert_with(|| {
                let rgba = match key {
                    Art::Glyph(_) | Art::Name(_) | Art::Prompt { .. } | Art::Choice { .. } => {
                        unreachable!("text and glyph cells do not use the artwork image cache")
                    }
                    Art::Part(id) if shelf.item(id).is_some() => thumbnail::recipe(shelf.item(id).unwrap(), 128),
                    Art::Part(id) => registry
                        .catalog
                        .get(id)
                        .map(|desc| thumbnail::part(desc, 128))
                        .unwrap_or_else(|| vec![0; 128 * 128 * 4]),
                    Art::Plan(i) => {
                        let bp = files::starter(*i);
                        thumbnail::portrait(&bp, 128, None)
                    }
                    Art::Surface(surface, tint) | Art::FinishSample(surface, tint) => material::pixels(*surface, *tint),
                    _ => ball(key),
                };
                images.add(image(128, 128, rgba))
            })
            .clone()
    }
}

fn shortcuts(tab: StudioTab, tools: Option<&Tools>) -> String {
    let game = tools.and_then(|t| t.shelf.game.as_deref());
    let mode = match tab {
        StudioTab::Sculpt => "BUILD    Drag or click a part. Esc cancels.\nPlacing a part   Wheel to resize, middle drag to turn\nMove   Drag parts, joints, or spine\nBody   Spine, limbs and joints  (B)\nRotate  (R)   Resize  (S)   Reshape  (M)\nSymmetry  (X)   Flip  (Ctrl F)   Scale  ([ / ])\nBody tool:  Insert / Delete  Add or remove a vertebra\nCtrl D  Duplicate   Ctrl P  Save part\nSpark  Copy, separate or join",
        StudioTab::Paint if game.is_some_and(|m| m.rules.palette.is_some()) =>
            "PAINT\nChoose which color to change in the top row.\nPick a replacement from the tray below.",
        StudioTab::Paint => "PAINT\nColors   Wheel, brightness and hex (Enter to apply)\nMaterials   Size, depth, gloss, roughness and wear\nPatterns   Presets, direction, width and spacing\nBrushes   Drag on the body. Swap edits the other color.\nLayers   Pick a row. Eye hides it. Arrows move it.\n[  Smaller brush      ]  Larger brush\nUse Part Finish to recolor a part.",
        StudioTab::TestDrive => "TEST DRIVE\nClick a destination or use WASD.\nShift  Run     Space  Jump     P  Pause",
    };
    if let Some(menu) = game {
        let tabs =
            [(StudioTab::Sculpt, "1  Build"), (StudioTab::Paint, "2  Paint"), (StudioTab::TestDrive, "3  Test Drive")]
                .into_iter()
                .filter(|(t, _)| menu.rules.tab(*t))
                .map(|(_, s)| s)
                .collect::<Vec<_>>()
                .join("     ");
        let accept = tools.and_then(|t| t.accept_tip.as_deref()).unwrap_or("Enter  Use this creature");
        return format!("{mode}\n\nRight drag to orbit. F to frame.\nWhen free, middle drag to pan. Scroll to zoom.\n{tabs}\n\n{accept}\nF1, Esc or click to close");
    }
    let pause = if tab == StudioTab::TestDrive { "" } else { "   Space/P  Pause" };
    format!("{mode}\n\nRight drag to orbit. F to frame.\nWhen free, middle drag to pan. Scroll to zoom.{pause}\n1  Build     2  Paint     3  Test Drive     G  Gallery\n\nCtrl Z  Undo     Ctrl Y / Ctrl Shift Z  Redo\nCtrl O  Open     Ctrl S  Save JSON     Ctrl Shift S  Save Card\nCtrl I  Import   Ctrl E  Blend   Ctrl Shift E  GLB   F12  Photo\n\nF1, Esc or click to close")
}

const HELP_PAD: Vec2 = Vec2::new(24., 16.);

/// Place the pinned shortcut card so every line stays on screen: widen to
/// the longest line first, then shrink the font until the wrapped text fits.
fn help_box(text: &str, size: Vec2, s: f32) -> (Vec2, Vec2, f32) {
    let room = (size - Vec2::splat(12.)).max(Vec2::new(80., 40.));
    let mut f = (14.5 * s).clamp(12., 22.);
    loop {
        let glyph = f * 0.58;
        let longest = text.lines().map(|l| l.chars().count()).max().unwrap_or(0) as f32;
        let w = (longest * glyph + HELP_PAD.x).min(room.x);
        let inner = (w - HELP_PAD.x).max(glyph);
        let lines: f32 = text.lines().map(|l| (l.chars().count() as f32 * glyph / inner).ceil().max(1.)).sum();
        let h = lines * f * 1.2 + HELP_PAD.y;
        if h <= room.y || f <= 6. {
            let x = (size.x - w - 16. * s).max(6.);
            let y = (84. * s).min(size.y - h - 6.).max(6.);
            return (Vec2::new(x, y), Vec2::new(w, h.min(room.y)), f);
        }
        f = (f * 0.92).max(6.);
    }
}

fn outline(s: f32, lit: bool) -> f32 {
    (s * if lit { 2.45 } else { 1.35 }).max(1.)
}

/// Art drawn inside a cell. Sized against the thick hover/active border so
/// the image never collides with the rim in either state.
fn art_size(key: &Art, shape: Shape, r: Rect, s: f32) -> Vec2 {
    let fraction = match key {
        Art::Glyph(_) if shape == Shape::Flat => 0.72,
        Art::Glyph(_) => 0.63,
        Art::Swatch(_) => 0.83,
        _ => 0.93,
    };
    let side = match key {
        Art::Value | Art::Spectrum => r.size(),
        _ if key.swatch_label().is_some() => Vec2::splat((r.height() - 18. * s).min(r.width()).max(0.)),
        _ => Vec2::splat(r.width().min(r.height())),
    };
    let inner = (r.size() - Vec2::splat(2. * outline(s, true))).max(Vec2::ZERO);
    (side * fraction).min(inner)
}

/// Map a slider press to the gradient actually drawn, not the cell rim.
fn slider_uv(item: &Cell, s: f32, cursor: Vec2) -> Vec2 {
    let key = item.art.as_ref().unwrap_or(&Art::Value);
    let drawn = art_size(key, item.shape, item.rect, s).max(Vec2::ONE);
    ((cursor - (item.rect.center() - drawn * 0.5)) / drawn).clamp(Vec2::ZERO, Vec2::ONE)
}

impl Hud {
    fn tip_origin(&self, size: Vec2, pos: Vec2, tip: Vec2, notice: bool, trash: bool) -> Vec2 {
        // Keep the sculpt target visible. Button labels and the drop
        // target cue still belong next to the pointer.
        if !trash && (notice || (self.hover.is_none() && self.help.is_some())) {
            notice_origin(size, pos, tip, &self.items)
        } else {
            tip_origin(size, pos, tip, &self.items)
        }
    }

    /// Dropping a dragged part here removes it: only the rendered parts tray
    /// panel, never its header buttons or empty space beside a small tray.
    /// Without a laid-out HUD (headless drivers) keep the classic left strip.
    pub(super) fn over_trash(&self, cursor: Vec2, size: Vec2) -> bool {
        if self.items.is_empty() {
            let s = scale(size);
            return (16. * s..=292. * s).contains(&cursor.x) && (cursor.y - size.y * 0.5).abs() < 264. * s;
        }
        trash_zone(&self.items, cursor)
    }
}

fn trash_zone(items: &[Cell], cursor: Vec2) -> bool {
    let part = |c: &Cell| matches!(c.action, Some(Act::SelectPart(_)));
    let tray = items.iter().any(|p| {
        p.shape == Shape::Panel
            && p.rect.contains(cursor)
            && items.iter().any(|c| part(c) && p.rect.contains(c.rect.center()))
    });
    tray && !items.iter().any(|c| c.action.is_some() && !part(c) && c.rect.contains(cursor))
}

// Sculpt hints share the confirmation slot below the mode tabs. Keep
// clearance within the eight-unit gap below the tabs on compact windows.
fn notice_origin(size: Vec2, pos: Vec2, tip: Vec2, items: &[Cell]) -> Vec2 {
    let s = scale(size);
    let pad = Vec2::splat((8. * s).min(6.));
    let x = (size.x - tip.x) * 0.5;
    let inset = 86. * s;
    for y in [inset, size.y - inset - tip.y] {
        let p = Vec2::new(x, y);
        let bounds = Rect::from_corners(p - pad, p + tip + pad);
        if bounds.min.min_element() >= 0.
            && bounds.max.cmple(size).all()
            && !bounds.contains(pos)
            && !items.iter().any(|c| c.action.is_some() && !bounds.intersect(c.rect).is_empty())
        {
            return p;
        }
    }
    tip_origin(size, pos, tip, items)
}

// Prefer the nearby clear space. Clamping a tooltip to the right edge
// used to cover the very next tool in the column.
fn tip_origin(size: Vec2, pos: Vec2, tip: Vec2, items: &[Cell]) -> Vec2 {
    let pad = Vec2::splat(6.);
    let limit = (size - tip - pad).max(pad);
    let at = |x, y| Vec2::new(x, y).clamp(pad, limit);
    let left = pos.x - tip.x - 20.;
    let right = pos.x + 20.;
    let below = pos.y + 24.;
    let above = pos.y - tip.y - 22.;
    // Wide rig panels can fill the first four choices. Try the inner
    // edge of the same panel before jumping across the creature.
    let inset = 310. * scale(size);
    let rails = if pos.x > size.x * 0.5 { [size.x - inset - tip.x, inset] } else { [inset, size.x - inset - tip.x] };
    let mut best = (f32::INFINITY, Vec2::ZERO);
    for p in [
        at(right, below),
        at(left, below),
        at(right, above),
        at(left, above),
        at(size.x - 180. * scale(size) - tip.x, below),
        at(rails[0], pos.y - tip.y * 0.5),
        at(rails[1], pos.y - tip.y * 0.5),
        at(pos.x - tip.x * 0.5, 96. * scale(size)),
        at(pos.x - tip.x * 0.5, size.y - 96. * scale(size) - tip.y),
    ] {
        let bounds = Rect::from_corners(p - pad, p + tip + pad);
        if bounds.contains(pos) {
            continue;
        }
        let mut area = 0.;
        for item in items.iter().filter(|cell| cell.action.is_some()) {
            let overlap = bounds.intersect(item.rect).size();
            area += overlap.x * overlap.y;
        }
        if area == 0. {
            return p;
        }
        if area < best.0 {
            best = (area, p);
        }
    }
    if best.0.is_finite() {
        best.1
    } else {
        at(right, below)
    }
}

pub(super) fn scale(size: Vec2) -> f32 {
    (size.x / 1280.).min(size.y / 760.).clamp(0.34, 2.5)
}

pub(super) fn input(
    mut hud: ResMut<Hud>,
    ViewportControls { mut state, mut history, mouse_buttons: buttons, windows, keys }: ViewportControls,
    mut bank: ResMut<StudioFormBank>,
    time: Res<Time<Real>>,
    mut subject: Query<(&mut CreatureBlueprintComponent, &mut CreatureAnimationDriver), With<StudioCreatureRoot>>,
) {
    let (Ok(window), Ok((mut bp, mut driver))) = (windows.single(), subject.single_mut()) else { return };
    if bank.is_changed() || history.context.is_none() {
        history.sync(&bank);
    }
    let Some(cursor) = state.cursor(window).filter(|_| window.focused) else {
        // Cursor left or the window lost focus: drop every hover-driven state.
        state.tools.over_ui = false;
        hud.hover = None;
        hud.suppress_hover = false;
        hud.color_drag = None;
        state.tools.category_open = false;
        return;
    };
    let pointer::Left { press: click, held, released } = state.left(&buttons);
    if state.tools.quick_help && click {
        // Closing help must not place, delete, or select whatever is behind it.
        state.tools.quick_help = false;
        state.tools.over_ui = true;
        hud.color_drag = None;
        // Restart the hover delay so the tooltip under the card cannot flash.
        hud.changed = time.elapsed_secs();
        return;
    }
    if state.tools.category_open && keys.just_pressed(KeyCode::Escape) {
        hud.suppress_hover = true;
    }
    let hover = hud.items.iter().rposition(|item| item.rect.contains(cursor));
    let modal = state.tools.gallery
        || state.tools.import.is_some()
        || state.tools.quick_help
        || state.tools.confirm_autogen
        || state.tools.rig.prompt.is_some()
        || state.tools.rig.field.is_some();
    if state.tools.rig.open && !modal {
        if click {
            state.tools.rig.slider = hover.and_then(|i| {
                let item = &hud.items[i];
                if let Some(Act::Tool(Cmd::Rig(rigging::Action::Slide(f)))) = &item.action {
                    Some((*f, item.rect, true))
                } else {
                    None
                }
            });
        }
        if let Some((field, rect, first)) = state.tools.rig.slider.take() {
            state.tools.over_ui = true;
            let pad = 10. * scale(window.size());
            let frac = (cursor.x - rect.min.x - pad) / (rect.width() - 2. * pad);
            let value = if field == rigging::Field::Seconds {
                (frac.clamp(0., 1.) * state.tools.rig.timeline(&bp.blueprint) * 1000.).round() / 1000.
            } else {
                rigging::Workspace::measure(field, frac)
            };
            let changed = rigging::change_field(&mut state.tools, &mut history, &mut bp, field, value, first);
            if held && !released {
                state.tools.rig.slider = Some((field, rect, first && !changed));
            }
            return;
        }
    }
    if !held && !released || modal || !window.focused {
        hud.color_drag = None;
    }
    if click && !modal {
        hud.color_source = paint_target(&state, &bp.blueprint).unwrap_or(state.tools.paint);
        hud.color_drag =
            hover.and_then(|i| hud.items[i].art.clone()).filter(|a| matches!(a, Art::Spectrum | Art::Value));
    }
    let trigger = hover.is_some_and(|i| hud.items[i].action == Some(Act::Tool(Cmd::Categories)));
    let now = time.elapsed_secs();
    if !trigger {
        hud.suppress_hover = false;
    }
    // Keep the narrow gap between the selected category and the popup
    // traversable even at low frame rates. Do not open while carrying a part.
    let bubble = hud.items.iter().find(|c| c.shape == Shape::Bubble);
    let inside = bubble.is_some_and(|c| c.rect.contains(cursor));
    let bridge = bubble.is_some_and(|c| {
        cursor.x >= c.rect.min.x - 12. * scale(window.size())
            && cursor.x < c.rect.min.x
            && (cursor.y - c.rect.min.y).abs() <= 78. * scale(window.size())
    });
    if modal || state.tools.hidden || state.active_tab != StudioTab::Sculpt {
        state.tools.category_open = false;
    } else if trigger && !hud.suppress_hover && !held && state.placing_part_id.is_none() {
        state.tools.category_open = true;
        hud.flyout_until = now + 0.18;
    } else if state.tools.category_open {
        if inside || bridge || trigger {
            hud.flyout_until = now + 0.18;
        } else if click || now > hud.flyout_until {
            state.tools.category_open = false;
        }
        if buttons.just_pressed(MouseButton::Right) {
            state.tools.category_open = false;
            hud.suppress_hover = true;
        }
    }
    state.tools.over_ui = hover.is_some() || bridge || modal;
    if hover != hud.hover {
        hud.hover = hover;
        hud.changed = time.elapsed_secs();
    }
    // Hold the slider that received the press. A quick drag can end past
    // either edge or over the other strip without ever landing on the edge.
    let slider = hud.color_drag.is_some() && (held || released) && !modal;
    let item = if slider {
        state.tools.over_ui = true;
        hud.items.iter().find(|c| c.art == hud.color_drag)
    } else {
        hover.and_then(|i| hud.items.get(i))
    };
    let Some(item) = item else { return };
    let Some(mut action) = item.action.clone() else { return };
    if slider {
        let uv = slider_uv(item, scale(window.size()), cursor);
        // Preserve hue even if a brightness drag passes through black.
        let rgb = hud.color_source;
        let rgb = if item.art == Some(Art::Value) {
            let peak = rgb.into_iter().max().unwrap_or(255);
            if peak == 0 {
                [(255. * uv.x) as u8; 3]
            } else {
                rgb.map(|v| (v as f32 * 255. * uv.x / peak as f32) as u8)
            }
        } else {
            let peak = rgb.into_iter().max().unwrap_or(255);
            wheel(uv, if peak == 0 { 1. } else { peak as f32 / 255. })
        };
        if !click {
            if released {
                state.tools.kit.remember(rgb);
            }
            if paint_target(&state, &bp.blueprint).is_some_and(|current| current != rgb) {
                paint_color(&mut state, &mut bp, &mut history, rgb, false);
            }
            return;
        }
        action = Act::Tool(Cmd::SetColor(rgb));
    } else if !click {
        return;
    }
    state.tools.kit.hex = None;
    state.tools.category_open = false;
    if matches!(action, Act::Tool(Cmd::Categories)) {
        hud.flyout_until = now + 0.18;
    }
    if matches!(action, Act::SelectPart(_)) {
        state.tools.palette_start = Some(cursor);
    }
    apply_studio_action(&action, &mut state, &mut bank, &mut history, &mut bp, &mut driver);
}

fn colors(t: &StudioTheme, item: &Cell, hover: bool) -> (Color, Color, Color) {
    if hover && item.action.is_some() {
        return (rgb(t.highlight), rgb(t.hover), rgb(mix(t.ink, t.hover, 0.46)));
    }
    if item.active {
        return (rgb(t.accent), rgb(t.active), rgb(mix(t.ink, t.active, 0.47)));
    }
    match item.shape {
        Shape::Scrim => (Color::NONE, rgb(t.ink).with_alpha(0.66), rgb(t.ink).with_alpha(0.84)),
        Shape::Panel | Shape::Bubble => (rgb(t.rim), rgb(t.panel).with_alpha(0.97), rgb(t.ink).with_alpha(0.97)),
        Shape::Button => (rgb(t.rim), rgb(t.button), rgb(t.recess)),
        Shape::Tile => (rgb(t.border), rgb(t.button), rgb(t.recess)),
        Shape::Divider => (Color::NONE, rgb(t.rim), rgb(t.border)),
        _ => (Color::NONE, Color::NONE, Color::NONE),
    }
}

// Narrow highlights on the top and bottom of the bevel keep the outer
// banks legible without a texture or a custom shader on each control.
fn bevel(edge: Color) -> BorderGradient {
    let stop = |k, y| ColorStop::new(edge.mix(&Color::WHITE, k).with_alpha(edge.alpha()), percent(y));
    BorderGradient::from(LinearGradient::new(
        LinearGradient::TO_BOTTOM,
        vec![stop(0.31, 0.), stop(0.05, 12.), stop(0., 80.), stop(0.17, 100.)],
    ))
}

fn position(r: Rect) -> Node {
    Node {
        position_type: PositionType::Absolute,
        left: px(r.min.x),
        top: px(r.min.y),
        width: px(r.width()),
        height: px(r.height()),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render(
    mut commands: Commands,
    mut hud: ResMut<Hud>,
    mut artwork: ResMut<Artwork>,
    mut skin: icons::Skin,
    fonts: Res<StudioFonts>,
    mut images: ResMut<Assets<Image>>,
    mut state: ResMut<StudioState>,
    bank: Res<StudioFormBank>,
    registry: Res<CreaturePartRegistry>,
    time: Res<Time<Real>>,
    windows: Query<&Window>,
    subject: Query<(&CreatureBlueprintComponent, &CreatureAnimationDriver), With<StudioCreatureRoot>>,
    camera: Query<Entity, With<StudioCamera>>,
    mut tooltip: Query<&mut Node>,
    mut prev_hover: Local<Option<usize>>,
) {
    let (Ok(window), Ok((bp, driver))) = (windows.single(), subject.single()) else { return };
    let Ok(camera) = camera.single() else { return };
    let size = window.size();
    let s = scale(size);
    let items =
        if state.tools.hidden { Vec::new() } else { layout(size, &state, &bank, &registry, &bp.blueprint, driver) };
    let theme = *skin.theme;
    if hud.items != items || skin.changed() {
        hud.hover = state.cursor(window).and_then(|p| items.iter().rposition(|c| c.rect.contains(p)));
        *prev_hover = hud.hover;
        hud.cells.clear();
        if let Some(e) = hud.root.take() {
            commands.entity(e).try_despawn();
        }
        let root = commands
            .spawn((
                Node { width: percent(100), height: percent(100), ..default() },
                game::Owned,
                UiTargetCamera(camera),
                GlobalZIndex(20),
                Pickable::IGNORE,
            ))
            .id();
        hud.root = Some(root);
        for (i, cell) in items.iter().enumerate() {
            let r = cell.rect;
            let hover = hud.hover == Some(i);
            let (stroke, a, b) = colors(&theme, cell, hover);
            let rim = outline(s, cell.active || hover);
            let radius = match cell.shape {
                Shape::Button | Shape::Category => r.height() / 2.,
                Shape::Panel | Shape::Bubble => (s * 23.).min(r.height() * 0.5),
                Shape::Tile | Shape::Flat => s * 12.,
                Shape::Divider => s,
                Shape::Scrim => 0.,
            };
            let border =
                if cell.shape == Shape::Divider || matches!(cell.art, Some(Art::Prompt { .. })) { 0. } else { rim };
            let mut node = Node {
                border: UiRect::all(px(border)),
                border_radius: BorderRadius::all(px(radius)),
                overflow: if cell.art.is_some() { Overflow::clip() } else { Overflow::visible() },
                ..position(r)
            };
            if matches!(cell.art, Some(Art::Prompt { .. })) {
                node.flex_direction = FlexDirection::Column;
                node.align_items = AlignItems::FlexStart;
                node.justify_content = JustifyContent::Center;
                node.row_gap = px(6. * s);
            } else if matches!(cell.art, Some(Art::Choice { .. })) {
                node.column_gap = px(10. * s);
            } else if cell.art.as_ref().and_then(Art::swatch_label).is_some() {
                node.flex_direction = FlexDirection::Column;
            }
            let mut e = commands.spawn((
                node,
                BackgroundGradient::from(LinearGradient::new(
                    LinearGradient::TO_BOTTOM,
                    vec![ColorStop::new(a, percent(0)), ColorStop::new(b, percent(100))],
                )),
                bevel(stroke),
                ChildOf(root),
                Pickable::IGNORE,
            ));
            if cell.active && theme.glow > 0 {
                e.insert(BoxShadow::new(
                    rgb(theme.accent).with_alpha(f32::from(theme.glow) / 255.),
                    px(0),
                    px(0),
                    px(s * 1.5),
                    px(s * 11.),
                ));
            } else if matches!(cell.shape, Shape::Panel | Shape::Bubble | Shape::Button) {
                e.insert(BoxShadow::new(Color::srgba(0., 0., 0., 0.53), px(0), px(5. * s), px(0), px(10. * s)));
            }
            let parent = e.id();
            hud.cells.push(parent);
            if matches!(cell.art, Some(Art::Influence)) {
                e.insert(BackgroundGradient::from(LinearGradient::new(
                    LinearGradient::TO_RIGHT,
                    (0..=4)
                        .map(|i| ColorStop::new(rgb(rigging::heat_color(i as f32 / 4.)), percent(i as f32 * 25.)))
                        .collect::<Vec<_>>(),
                )));
            } else if let Some(Art::Meter(label, level)) = &cell.art {
                let length = (r.width() - 22. * s).max(1.);
                let active = length * f32::from(*level) / 1000.;
                for (left, width, height, tint) in [
                    (10. * s, length, 3. * s, rgb(theme.ink)),
                    (10. * s, active, 3. * s, rgb(theme.accent)),
                    (6. * s + active, 8. * s, 8. * s, rgb(theme.text)),
                ] {
                    commands.spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: px(left),
                            bottom: px(8. * s - height * 0.5),
                            width: px(width),
                            height: px(height),
                            border_radius: BorderRadius::MAX,
                            ..default()
                        },
                        BackgroundColor(tint),
                        Pickable::IGNORE,
                        ChildOf(parent),
                    ));
                }
                commands.spawn((
                    Text::new(label.clone()),
                    TextFont::from(fonts.bold.clone()).with_font_size(15. * s),
                    TextColor(rgb(theme.text)),
                    Node { margin: UiRect::bottom(px(9. * s)), ..default() },
                    Pickable::IGNORE,
                    ChildOf(parent),
                ));
            } else if let Some(Art::Label(value)) = &cell.art {
                commands.spawn((
                    Text::new(value.clone()),
                    TextFont::from(fonts.bold.clone()).with_font_size(16. * s),
                    TextColor(rgb(theme.text)),
                    Pickable::IGNORE,
                    ChildOf(parent),
                ));
            } else if let Some(Art::Name(value)) = &cell.art {
                commands.spawn((
                    Text::new(value.clone()),
                    TextFont::from(fonts.regular.clone()).with_font_size(21. * s),
                    TextColor(rgb(theme.text)),
                    Pickable::IGNORE,
                    ChildOf(parent),
                ));
            } else if let Some(Art::Prompt { title, body }) = &cell.art {
                commands.spawn((
                    Text::new(title.clone()),
                    TextFont::from(fonts.bold.clone()).with_font_size(22. * s),
                    TextColor(rgb(theme.text)),
                    Pickable::IGNORE,
                    ChildOf(parent),
                ));
                commands.spawn((
                    Text::new(body.clone()),
                    TextFont::from(fonts.regular.clone()).with_font_size(16. * s),
                    TextColor(rgb(theme.text)),
                    Node { max_width: px(r.width()), ..default() },
                    Pickable::IGNORE,
                    ChildOf(parent),
                ));
            } else if let Some(Art::Choice { icon, label }) = &cell.art {
                let side = 24. * s;
                commands.spawn((
                    skin.node(icon, rgb(theme.text), &mut images),
                    Node { width: px(side), height: px(side), ..default() },
                    Pickable::IGNORE,
                    ChildOf(parent),
                ));
                commands.spawn((
                    Text::new(label.clone()),
                    TextFont::from(fonts.bold.clone()).with_font_size(17. * s),
                    TextColor(rgb(theme.text)),
                    Pickable::IGNORE,
                    ChildOf(parent),
                ));
            } else if let Some(key) = &cell.art {
                let mut art = match key {
                    Art::Glyph(name) => skin.node(name, rgb(theme.text), &mut images),
                    Art::Part(id) if state.tools.shelf.item(id).is_none() && registry.catalog.get(id).is_none() => {
                        skin.node("cube", rgb(theme.text), &mut images)
                    }
                    _ => ImageNode::new(artwork.handle(key, &registry, &state.tools.shelf, &mut images)),
                };
                if matches!(key, Art::Value) {
                    art.image_mode = bevy::ui::widget::NodeImageMode::Stretch;
                    if let Some([r, g, b]) = paint_target(&state, &bp.blueprint) {
                        let hsv = Hsva::from(Color::srgb_u8(r, g, b));
                        art.color = Color::hsv(hsv.hue, hsv.saturation, 1.);
                    }
                }
                let drawn = art_size(key, cell.shape, r, s);
                commands.spawn((
                    art,
                    Node {
                        width: px(drawn.x),
                        height: px(drawn.y),
                        margin: UiRect::right(px(if cell.shape == Shape::Category { 39. * s } else { 0. })),
                        ..default()
                    },
                    Pickable::IGNORE,
                    ChildOf(parent),
                ));
                if let Some(label) = key.swatch_label() {
                    commands.spawn((
                        Text::new(label),
                        TextFont::from(fonts.bold.clone()).with_font_size(13. * s),
                        TextColor(rgb(theme.text)),
                        Pickable::IGNORE,
                        ChildOf(parent),
                    ));
                }
                if matches!(key, Art::Spectrum | Art::Value) {
                    if let Some([r, g, b]) = paint_target(&state, &bp.blueprint) {
                        let hsv = Hsva::from(Color::srgb_u8(r, g, b));
                        let angle = -hsv.hue.to_radians();
                        let offset = if *key == Art::Spectrum {
                            Vec2::from_angle(angle) * hsv.saturation * drawn.x * 0.5
                        } else {
                            Vec2::X * (hsv.value - 0.5) * drawn.x
                        };
                        let side = 13. * s;
                        commands.spawn((
                            Node {
                                position_type: PositionType::Absolute,
                                left: px((cell.rect.width() - side) * 0.5 + offset.x - border),
                                top: px((cell.rect.height() - side) * 0.5 + offset.y - border),
                                width: px(side),
                                height: px(side),
                                border: UiRect::all(px(2. * s)),
                                border_radius: BorderRadius::MAX,
                                ..default()
                            },
                            BorderColor::all(Color::WHITE),
                            BackgroundColor(Color::srgb_u8(r, g, b)),
                            Pickable::IGNORE,
                            ChildOf(parent),
                        ));
                    }
                }
                if cell.shape == Shape::Category {
                    // The chevron belongs to the pill, so the whole capsule is one
                    // hit target with one hover frame.
                    let k = r.height() / 72.;
                    let side = 32. * k;
                    commands.spawn((
                        skin.node("next", rgb(theme.text), &mut images),
                        Node {
                            position_type: PositionType::Absolute,
                            right: px((10. * k - border).max(0.)),
                            top: px(((r.height() - side) * 0.5 - border).max(0.)),
                            width: px(side),
                            height: px(side),
                            ..default()
                        },
                        Pickable::IGNORE,
                        ChildOf(parent),
                    ));
                }
            }
        }
        hud.items = items;
    } else if *prev_hover != hud.hover {
        // Keep the menu hierarchy and loaded art stable as the cursor moves.
        for index in [*prev_hover, hud.hover].into_iter().flatten() {
            if let (Some(cell), Some(&entity)) = (hud.items.get(index), hud.cells.get(index)) {
                let lit = hud.hover == Some(index);
                let (border, top, bottom) = colors(&theme, cell, lit);
                if cell.shape != Shape::Divider {
                    if let Ok(mut node) = tooltip.get_mut(entity) {
                        node.border = UiRect::all(px(outline(s, cell.active || lit)));
                    }
                }
                commands.entity(entity).insert((
                    bevel(border),
                    BackgroundGradient::from(LinearGradient::new(
                        LinearGradient::TO_BOTTOM,
                        vec![ColorStop::new(top, percent(0)), ColorStop::new(bottom, percent(100))],
                    )),
                ));
            }
        }
        *prev_hover = hud.hover;
    }
    // The preview is a separate entity. Moving it never rebuilds the tray
    // or rerasterizes a saved mesh, and it cannot intercept a drop.
    let carried = state.placing_part_id.as_ref().filter(|_| {
        state.hover_snap.is_none()
            && !state.tools.hidden
            && !state.tools.over_ui
            && state.active_tab == StudioTab::Sculpt
            && state.cursor(window).is_some()
    });
    if let Some((e, id)) = &hud.carried {
        if carried != Some(id) {
            commands.entity(*e).try_despawn();
            hud.carried = None;
        }
    }
    if let (Some(id), Some(pos)) = (carried, state.cursor(window)) {
        let side = 60. * s.clamp(0.5, 1.6);
        let x = (if pos.x + side + 30. < size.x { pos.x + 22. } else { pos.x - side - 22. }).max(4.);
        let y = (pos.y - side - 12.).max(4.);
        if let Some((e, _)) = &hud.carried {
            if let Ok(mut n) = tooltip.get_mut(*e) {
                n.left = px(x);
                n.top = px(y);
                n.width = px(side);
                n.height = px(side);
            }
        } else if let Some(key) = hud.items.iter().find_map(|c| match &c.action {
            Some(Act::SelectPart(key)) if key == id => c.art.as_ref(),
            _ => None,
        }) {
            let handle = artwork.handle(key, &registry, &state.tools.shelf, &mut images);
            let entity = commands
                .spawn((
                    Node {
                        position_type: PositionType::Absolute,
                        left: px(x),
                        top: px(y),
                        width: px(side),
                        height: px(side),
                        border: UiRect::all(px(1.8)),
                        border_radius: BorderRadius::all(px(12. * s)),
                        ..default()
                    },
                    ImageNode::new(handle).with_color(Color::WHITE.with_alpha(0.76)),
                    BackgroundColor(rgb(theme.ink).with_alpha(0.81)),
                    BorderColor::all(rgb(theme.rim)),
                    Pickable::IGNORE,
                    UiTargetCamera(camera),
                    GlobalZIndex(42),
                    game::Owned,
                ))
                .id();
            hud.carried = Some((entity, id.clone()));
        }
    }
    let now = time.elapsed_secs();
    if state.tools.help != hud.help {
        hud.help = state.tools.help;
        hud.changed = now;
    }
    if let Some(message) = hud.host_notice.take() {
        hud.message = Some((message, now + 8., true));
    } else if let Some(message) = state.tools.notice.take() {
        hud.message = Some((message, now + 3.8, false));
    }
    let pinned = state.tools.quick_help && !state.tools.hidden;
    let notice = hud.message.as_ref().filter(|(_, until, _)| now < *until);
    // A host instruction must remain visible even during a sculpt drag.
    let text = if let Some((message, _, true)) = notice.filter(|_| !pinned) {
        message.clone()
    } else if state.tools.hidden
        || state.dragging_limb_joint.is_some()
        || state.scale_drag.is_some()
        || state.tools.drag.is_some()
        || state.dragging_node.is_some()
        || (state.tools.category_open
            && hud
                .hover
                .is_some_and(|i| hud.items.get(i).is_some_and(|c| c.action == Some(Act::Tool(Cmd::Categories)))))
    {
        String::new()
    } else if pinned && state.tools.rig.open {
        rigging::help(&state.tools.rig, &bp.blueprint)
    } else if pinned {
        shortcuts(state.active_tab, Some(&state.tools))
    } else if state.tools.trash {
        "Release to remove this part".into()
    } else if let Some((m, ..)) = notice {
        m.clone()
    } else if now - hud.changed > 0.24 {
        hud.hover
            .and_then(|i| hud.items.get(i))
            .map(|item| item.tip.clone())
            .or_else(|| rigging::hover_tip(&state.tools.rig, &bp.blueprint))
            .or_else(|| state.tools.help.map(String::from))
            .unwrap_or_default()
    } else {
        String::new()
    };
    #[cfg(target_os = "macos")]
    let text = text.replace("Ctrl", "Cmd");
    let f = (14.5 * s).clamp(12., 22.);
    let pos = state.cursor(window).unwrap_or(size * 0.5);
    let width =
        (text.chars().count() as f32 * f * 0.61 + 22.).clamp(88., (size.x * 0.52).max(88.).min(350. * s.max(1.)));
    let lines = (text.chars().count() as f32 * f * 0.58 / (width - 22.)).ceil().max(1.);
    let tip_size = Vec2::new(width, lines * f * 1.4 + 18.);
    let Vec2 { x, y } = if text.is_empty() || pinned {
        Vec2::ZERO
    } else {
        hud.tip_origin(size, pos, tip_size, notice.is_some(), state.tools.trash)
    };
    let (x, y, width, f) = if pinned {
        let (at, card, font) = help_box(&text, size, s);
        (at.x, at.y, card.x, font)
    } else {
        (x, y, width, f)
    };
    let room = if pinned { (size.y - y - 6.).max(24.) } else { size.y };
    if hud.tip_text != text || skin.changed() || hud.tip_font != f {
        if let Some(e) = hud.tip.take() {
            commands.entity(e).try_despawn();
        }
        hud.tip_font = f;
        if !text.is_empty() {
            hud.tip = Some(
                commands
                    .spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: px(x),
                            top: px(y),
                            max_width: px(width),
                            max_height: px(room),
                            overflow: Overflow::clip(),
                            padding: UiRect::axes(px(11), px(7)),
                            border: UiRect::all(px(1)),
                            border_radius: BorderRadius::all(px(9)),
                            ..default()
                        },
                        BackgroundColor(rgb(theme.ink)),
                        BorderColor::all(rgb(theme.rim)),
                        game::Owned,
                        UiTargetCamera(camera),
                        GlobalZIndex(50),
                        Pickable::IGNORE,
                    ))
                    .with_child((
                        Text::new(text.clone()),
                        TextFont::from(fonts.regular.clone()).with_font_size(f),
                        TextColor(rgb(theme.text)),
                        Pickable::IGNORE,
                    ))
                    .id(),
            );
        }
        hud.tip_text = text;
    } else if let Some(e) = hud.tip {
        if let Ok(mut n) = tooltip.get_mut(e) {
            n.left = px(x);
            n.top = px(y);
            n.max_width = px(width);
            n.max_height = px(room);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::tests::{pointer, pointer_fixture};

    fn cells(w: &World, size: Vec2) -> Vec<Cell> {
        let bank = w.resource::<StudioFormBank>();
        layout(size, w.resource::<StudioState>(), bank, w.resource::<CreaturePartRegistry>(), &bank.female, &default())
    }

    #[test]
    fn accept_tip_belongs_only_to_the_successful_opening() {
        use game::tests::{begin_session, finish_session, start};
        let mut app = crate::editor::tests::test_app();
        let mut template = StudioTemplate::default();
        template.rules.alternate_accept = Some(("Copy".into(), "Make a copy".into()));
        template.install_with_cards(&mut app).unwrap();
        let w = app.world_mut();
        w.insert_resource(CreaturePartRegistry::starter());
        let check = |w: &mut World, tip: Option<&str>| {
            // Simulate the HUD consuming the notice before the player hovers.
            assert_eq!(w.resource_mut::<StudioState>().tools.notice.take().as_deref(), tip);
            let state = w.resource::<StudioState>();
            let help = shortcuts(state.active_tab, Some(&state.tools));
            assert!(help.contains(tip.unwrap_or("Enter  Use this creature")));
            for size in [Vec2::new(480., 320.), Vec2::new(1280., 760.)] {
                let items = cells(w, size);
                let hover = |cmd| items.iter().find(|c| c.action == Some(Act::Tool(cmd))).unwrap().tip.as_str();
                assert_eq!(
                    hover(Cmd::Finish(true)),
                    tip.unwrap_or("Apply and return • Enter • Export a card to keep a copy")
                );
                assert_eq!(hover(Cmd::FinishAlternate), "Make a copy");
            }
        };
        let tip = "Update slot 7 with the checkmark or Enter";
        let mut session = w.resource_mut::<StudioSession>();
        session.edit_with_accept_tip(CreatureBlueprint::default(), Some(tip.into())).unwrap();
        assert!(session.edit_with_accept_tip(CreatureBlueprint::default(), Some("Wrong slot".into())).is_err());
        begin_session(w);
        check(w, Some(tip));
        w.resource_mut::<StudioSession>().cancel();
        finish_session(w);
        let mut session = w.resource_mut::<StudioSession>();
        assert!(matches!(session.take_result(), Some(StudioOutcome::Cancelled)));
        let mut invalid = CreatureBlueprint::default();
        invalid.name.clear();
        assert!(session.edit_with_accept_tip(invalid, Some("Rejected".into())).is_err());
        assert!(!session.is_open());
        start(w);
        check(w, None);
    }

    #[test]
    fn sculpt_hint_stays_below_tabs_and_off_the_edit_target() {
        let bank = StudioFormBank::new(CreatureBlueprint::preset_kilnivore());
        let registry = CreaturePartRegistry::starter();
        let state = StudioState::initial(PathBuf::new());
        for (w, h) in [(1920., 1080.), (960., 600.), (480., 320.), (360., 640.)] {
            let size = Vec2::new(w, h);
            let s = scale(size);
            let items = layout(size, &state, &bank, &registry, &bank.female, &default());
            let mut hud = Hud { items, help: Some("Click to shape"), ..default() };
            // Allow for wrapping at the maximum tooltip width.
            let tip = Vec2::new((w * 0.52).min(350. * s.max(1.)), 2.8 * (14.5 * s).clamp(12., 22.) + 18.);
            let center = size * 0.5;
            let at = hud.tip_origin(size, center, tip, false, false);
            let rect = Rect::from_corners(at, at + tip);
            assert_eq!(at, hud.tip_origin(size, center + size * 0.1, tip, false, false));
            assert!(rect.min.y >= 78. * s && rect.max.y < h * 0.3, "{size}: {rect:?}");
            assert!(!hud.items.iter().any(|c| c.action.is_some() && !rect.intersect(c.rect).is_empty()));
            hud.hover = Some(0);
            assert_eq!(hud.tip_origin(size, center, tip, false, false), tip_origin(size, center, tip, &hud.items));
        }
    }

    #[test]
    fn opening_a_card_keeps_the_face_and_tools_clear_as_the_cursor_moves() {
        let (app, _, _, _) = pointer_fixture();
        for size in [Vec2::new(1920., 1080.), Vec2::new(1280., 760.), Vec2::new(960., 600.)] {
            let items = cells(app.world(), size);
            let tip = Vec2::new(190., 36.) * scale(size);
            let center = size * 0.5;
            let at = notice_origin(size, center, tip, &items);
            assert_eq!(at, notice_origin(size, center + Vec2::new(27., 28.), tip, &items));
            let rect = Rect::from_corners(at, at + tip);
            assert!(rect.max.y < size.y * 0.25, "{size}: {rect:?}");
            assert!(!items.iter().any(|c| c.action.is_some() && !rect.intersect(c.rect).is_empty()));
            let cursor = rect.center();
            let away = notice_origin(size, cursor, tip, &items);
            assert!(!Rect::from_corners(away, away + tip).contains(cursor));
        }
    }

    #[test]
    fn quick_help_fits_viewport_and_updates_font_on_resize() {
        let sizes = [(480., 320.), (360., 640.), (640., 480.), (1280., 760.), (1920., 1080.)].map(Vec2::from);
        for tab in [StudioTab::Sculpt, StudioTab::Paint, StudioTab::TestDrive] {
            let text = shortcuts(tab, None);
            for size in sizes {
                let (at, card, f) = help_box(&text, size, scale(size));
                assert!(f >= 6. && at.min_element() >= 0., "{tab:?} {size}");
                assert!(at.x + card.x <= size.x && at.y + card.y <= size.y, "{tab:?} {size}: {at} {card}");
                let inner = card.x - HELP_PAD.x;
                let lines: f32 =
                    text.lines().map(|l| (l.chars().count() as f32 * f * 0.58 / inner).ceil().max(1.)).sum();
                assert!(lines * f * 1.2 + HELP_PAD.y <= size.y - at.y + 0.01, "{tab:?} {size} clips");
            }
            // The rebuild is keyed on the font, so a resize rescales the text.
            let small = help_box(&text, sizes[0], scale(sizes[0])).2;
            let large = help_box(&text, sizes[4], scale(sizes[4])).2;
            assert!(large > small, "{tab:?}");
        }
    }

    #[test]
    fn wheel_marker_points_to_the_selected_hue() {
        for [r, g, b] in [[255, 0, 0], [0, 255, 0], [0, 0, 255], [171, 73, 38], [118, 118, 171], [85; 3]] {
            let hsv = Hsva::from(Color::srgb_u8(r, g, b));
            let uv = Vec2::splat(0.5) + Vec2::from_angle(-hsv.hue.to_radians()) * hsv.saturation * 0.5;
            assert_eq!(wheel(uv, hsv.value), [r, g, b]);
        }
    }

    #[test]
    fn slider_uv_matches_drawn_gradient_rect() {
        let cell = |w: f32, h: f32, art| Cell {
            rect: Rect::new(100., 50., 100. + w, 50. + h),
            shape: Shape::Tile,
            art: Some(art),
            action: None,
            tip: String::new(),
            active: false,
        };
        for art in [Art::Value, Art::Spectrum] {
            let c = cell(249., 34., art);
            let drawn = art_size(c.art.as_ref().unwrap(), c.shape, c.rect, 1.);
            let left = c.rect.center() - drawn * 0.5;
            assert!(slider_uv(&c, 1., left + 0.01).x < 0.001);
            assert!(slider_uv(&c, 1., left + drawn - 0.01).x > 0.999);
            assert_eq!(slider_uv(&c, 1., c.rect.min), Vec2::ZERO);
        }
        // Value: the visible ends give black and full brightness.
        let c = cell(249., 34., Art::Value);
        let drawn = art_size(&Art::Value, c.shape, c.rect, 1.);
        let ends = [c.rect.center().x - drawn.x * 0.5 - 0.01, c.rect.center().x + drawn.x * 0.5 + 0.01]
            .map(|x| (255. * slider_uv(&c, 1., Vec2::new(x, c.rect.center().y)).x) as u8);
        assert_eq!(ends, [0, 255]);
        for s in [0.34, 1., 2.5] {
            for (w, h, art) in [
                (61., 57., Art::Surface(SurfaceTexture::Fur, [170, 80, 60])),
                (46., 45., Art::Ball(0)),
                (61., 62., Art::Pattern(CoatPattern::Solid, [[150, 100, 90]; 3])),
                (249., 34., Art::Value),
            ] {
                let c = cell(w * s, h * s, art);
                let inner = c.rect.size() - Vec2::splat(2. * outline(s, true));
                let drawn = art_size(c.art.as_ref().unwrap(), c.shape, c.rect, s);
                assert!(drawn.cmple(inner + 1e-4).all(), "{w}x{h} at {s}: {drawn} > {inner}");
            }
        }
    }

    #[test]
    fn trash_drop_zone_excludes_header_and_matches_game_tray() {
        let (mut app, _, _, _) = pointer_fixture();
        let w = app.world_mut();
        w.resource_mut::<StudioState>().active_part_category = "Eyes".into();
        for size in [Vec2::new(1280., 760.), Vec2::new(480., 320.), Vec2::new(1920., 1080.)] {
            let items = cells(w, size);
            let tile = items.iter().find(|c| matches!(c.action, Some(Act::SelectPart(_)))).unwrap();
            assert!(trash_zone(&items, tile.rect.center()), "{size}");
            for c in items.iter().filter(|c| c.action.is_some() && !matches!(c.action, Some(Act::SelectPart(_)))) {
                assert!(!trash_zone(&items, c.rect.center()), "{size}: {} deletes", c.tip);
            }
            let header = items.iter().find(|c| c.shape == Shape::Category).unwrap();
            assert!(!trash_zone(&items, Vec2::new(header.rect.max.x - 2., header.rect.center().y)));
        }
        // A one-slot game tray is far smaller than the old fixed strip.
        let s = scale(Vec2::new(1280., 760.));
        let rect = |x: f32, y: f32, w: f32, h: f32| Rect::new(x * s, y * s, (x + w) * s, (y + h) * s);
        let cell = |r, shape, action| Cell { rect: r, shape, art: None, action, tip: String::new(), active: false };
        let game = [
            cell(rect(16., 327., 106., 105.), Shape::Panel, None),
            cell(rect(30., 341., 79., 76.), Shape::Tile, Some(Act::SelectPart("slot".into()))),
        ];
        assert!(trash_zone(&game, rect(30., 341., 79., 76.).center()));
        assert!(!trash_zone(&game, Vec2::new(200., 380.) * s));
        assert!(!trash_zone(&game, Vec2::new(60., 200.) * s));
    }

    #[test]
    fn focus_loss_and_cursor_leave_cleanup() {
        let (mut app, win, _, _) = pointer_fixture();
        let w = app.world_mut();
        w.init_resource::<Time<Real>>();
        let sys = w.register_system(input);
        let center = Vec2::new(640., 380.);
        w.resource_mut::<StudioState>().tools.category_open = true;
        {
            let mut hud = w.resource_mut::<Hud>();
            hud.color_drag = Some(Art::Value);
            hud.hover = Some(0);
        }
        w.get_mut::<Window>(win).unwrap().focused = false;
        pointer(w, win, center, true);
        w.run_system(sys).unwrap();
        let hud = w.resource::<Hud>();
        assert!(hud.color_drag.is_none() && hud.hover.is_none());
        assert!(!w.resource::<StudioState>().tools.category_open);
        // Cursor leaving the window clears the same state.
        w.get_mut::<Window>(win).unwrap().focused = true;
        w.resource_mut::<Hud>().color_drag = Some(Art::Spectrum);
        w.resource_mut::<StudioState>().tools.category_open = true;
        pointer(w, win, center, false);
        w.get_mut::<Window>(win).unwrap().set_cursor_position(None);
        w.run_system(sys).unwrap();
        assert!(w.resource::<Hud>().color_drag.is_none());
        assert!(!w.resource::<StudioState>().tools.category_open);
        // Dismissing quick help restarts the tooltip delay.
        w.resource_mut::<StudioState>().tools.quick_help = true;
        w.resource_mut::<Time<Real>>().advance_by(std::time::Duration::from_millis(500));
        pointer(w, win, center, true);
        w.run_system(sys).unwrap();
        let now = w.resource::<Time<Real>>().elapsed_secs();
        assert!(!w.resource::<StudioState>().tools.quick_help);
        assert!(now > 0.);
        assert_eq!(w.resource::<Hud>().changed, now);
    }

    #[test]
    fn shortcuts_match_bound_keys_and_modal_tooltips() {
        assert!(!shortcuts(StudioTab::TestDrive, None).contains("Space/P"));
        for tab in [StudioTab::Sculpt, StudioTab::Paint] {
            let text = shortcuts(tab, None);
            assert!(text.contains("Space/P  Pause"));
            for key in ["Ctrl O", "Ctrl Y", "Ctrl Shift Z"] {
                assert!(text.contains(key), "{tab:?} omits {key}");
            }
        }
        assert!(shortcuts(StudioTab::Sculpt, None).contains("Body tool:  Insert / Delete"));
        let (mut app, _, _, _) = pointer_fixture();
        let w = app.world_mut();
        w.resource_mut::<StudioState>().tools.gallery = true;
        let size = Vec2::new(1280., 760.);
        assert!(!cells(w, size).iter().any(|c| c.tip.contains("Ctrl Shift S")));
        w.resource_mut::<StudioState>().tools.gallery = false;
        for tab in [StudioTab::Sculpt, StudioTab::Paint, StudioTab::TestDrive] {
            w.resource_mut::<StudioState>().active_tab = tab;
            for c in cells(w, size) {
                assert!(!c.tip.contains("switch to the paintbrush"), "{}", c.tip);
                assert!(!["Pained", "Energized", "Neutral"].iter().any(|e| c.tip.contains(e)), "{}", c.tip);
            }
        }
    }
}
