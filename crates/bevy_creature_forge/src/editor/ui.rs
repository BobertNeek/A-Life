//! One visual layout drives both drawing and hit testing, including on
//! resized, high-DPI windows. No labels are drawn outside the tooltip.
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
use layout::layout;

#[derive(Default, Resource)]
pub(super) struct Hud {
    root: Option<Entity>,
    cells: Vec<Entity>,
    help: Option<&'static str>,
    items: Vec<Cell>,
    hover: Option<usize>,
    color_drag: Option<Art>,
    changed: f32,
    tip: Option<Entity>,
    tip_text: String,
    message: Option<(String, f32)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Art {
    Glyph(&'static str),
    Part(String),
    Ball(usize),
    Surface(usize),
    Pattern(usize),
    Plan(usize),
    Swatch([u8; 3]),
    Spectrum,
    Value,
    Portrait(Handle<Image>),
}
#[derive(Default, Resource)]
pub(super) struct Artwork(HashMap<Art, Handle<Image>>);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    Panel,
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

fn palette(h: f32, s: f32, v: f32) -> [u8; 3] {
    let hue = h * 6.;
    [0., 4., 2.].map(|phase| {
        let k = (hue + phase) % 6.;
        (255. * v * (1. - s * (k.min(4. - k).clamp(0., 1.)))).round() as u8
    })
}

fn ball(a: &Art) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(128 * 128 * 4);
    for j in 0..128 {
        for i in 0..128 {
            let u = i as f32 / 127.;
            let v = j as f32 / 127.;
            if matches!(a, Art::Spectrum | Art::Value) {
                pixels.extend(if *a == Art::Value { [(u * 255.) as u8; 3] } else { palette(u, 1. - v, 1.) });
                pixels.push(255);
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
            let mut coat = COAT_THEMES[0].coat;
            let mut variation = 1.;
            match a {
                Art::Ball(idx) => coat = COAT_THEMES[*idx].coat,
                Art::Surface(idx) => {
                    coat.surface = SurfaceTexture::ALL[*idx];
                    coat.primary_rgb = [
                        [231, 137, 70],
                        [204, 202, 217],
                        [69, 182, 161],
                        [209, 155, 140],
                        [53, 196, 100],
                        [96, 119, 154],
                        [107, 195, 225],
                        [135, 122, 114],
                        [160, 96, 48],
                        [184, 107, 233],
                    ][*idx];
                    coat.pattern = CoatPattern::Solid;
                    coat.belly_patch = 0.;
                    let a = x * 19.;
                    let b = y * 18.;
                    variation = match coat.surface {
                        SurfaceTexture::SmoothSkin => 1.,
                        SurfaceTexture::Fur => 1. + 0.18 * (a * 5. + b.sin()).sin(),
                        SurfaceTexture::Woolly => 1. + 0.16 * (a * 2. + b.sin() * 4.).cos() * (b * 2.).cos(),
                        SurfaceTexture::Scales => 1. + 0.24 * (b + 1.9 * a.cos()).sin(),
                        SurfaceTexture::Bark => 1. + 0.28 * (a + b.sin()).sin(),
                        SurfaceTexture::Slime => 1. + 0.20 * (a * 0.45 + b.sin()).cos(),
                        _ => 1. + 0.19 * (a.cos() * b.sin()),
                    };
                }
                Art::Pattern(i) => {
                    coat.pattern = CoatPattern::ALL[*i];
                    coat.belly_patch = if *i == 1 { 0.9 } else { 0. };
                    coat.marking_density = 0.86;
                }
                _ => {}
            }
            let mut rgba =
                creature_forge_core::evaluate_coat_color(&coat, [x * 0.23, y * 0.53, -z * 0.21], [x, y, -z], 1. - v);
            if let Art::Swatch(c) = a {
                rgba = [c[0] as f32 / 255., c[1] as f32 / 255., c[2] as f32 / 255., 1.];
            }
            let light =
                if matches!(a, Art::Swatch(_)) { 1. } else { 0.72 + 0.44 * n.dot(Vec3::new(-0.45, 0.72, 0.52)) };
            let glint = n.dot(Vec3::new(-0.30, 0.45, 0.84)).max(0.).powi(37) * 0.36;
            for c in &rgba[..3] {
                pixels.push((255. * (c * light * variation + glint)).clamp(0., 255.) as u8);
            }
            pixels.push(255);
        }
    }
    pixels
}

impl Artwork {
    fn handle(&mut self, key: &Art, registry: &CreaturePartRegistry, images: &mut Assets<Image>) -> Handle<Image> {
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
                    Art::Glyph(name) => icons::glyph(name),
                    Art::Part(id) => registry
                        .catalog
                        .get(id)
                        .map(|desc| thumbnail::part(desc, 128))
                        .unwrap_or_else(|| icons::glyph("cube")),
                    Art::Plan(i) => {
                        let bp = files::starter(*i);
                        thumbnail::portrait(&bp, 128, false)
                    }
                    _ => ball(key),
                };
                images.add(image(128, 128, rgba))
            })
            .clone()
    }
}

pub(super) fn scale(size: Vec2) -> f32 {
    (size.x / 1280.).min(size.y / 760.).clamp(0.34, 2.5)
}

pub(super) fn input(
    mut hud: ResMut<Hud>,
    ViewportControls { mut state, mut history, mouse_buttons: buttons, windows, .. }: ViewportControls,
    mut bank: ResMut<StudioFormBank>,
    time: Res<Time<Real>>,
    mut subject: Query<(&mut CreatureBlueprintComponent, &mut CreatureAnimationDriver), With<StudioCreatureRoot>>,
) {
    let (Ok(window), Ok((mut bp, mut driver))) = (windows.single(), subject.single_mut()) else { return };
    if bank.is_changed() || history.context.is_none() {
        history.sync(&bank);
    }
    let Some(cursor) = window.cursor_position() else {
        state.tools.over_ui = false;
        hud.hover = None;
        return;
    };
    let hover = hud.items.iter().rposition(|item| item.rect.contains(cursor));
    if !buttons.pressed(MouseButton::Left) {
        hud.color_drag = None;
    }
    if buttons.just_pressed(MouseButton::Left) {
        hud.color_drag =
            hover.and_then(|i| hud.items[i].art.clone()).filter(|a| matches!(a, Art::Spectrum | Art::Value));
    }
    state.tools.over_ui = hover.is_some() || state.tools.gallery;
    if hover != hud.hover {
        hud.hover = hover;
        hud.changed = time.elapsed_secs();
    }
    let Some(item) = hover.and_then(|i| hud.items.get(i)) else { return };
    let Some(mut action) = item.action.clone() else { return };
    if hud.color_drag.is_some() && item.art == hud.color_drag && buttons.pressed(MouseButton::Left) {
        let uv = (cursor - item.rect.min) / item.rect.size();
        let rgb = state.tools.paint;
        let rgb = if item.art == Some(Art::Value) {
            let peak = rgb.into_iter().max().unwrap_or(255);
            if peak == 0 {
                [(255. * uv.x) as u8; 3]
            } else {
                rgb.map(|v| (v as f32 * 255. * uv.x / peak as f32) as u8)
            }
        } else {
            palette(uv.x, 1. - uv.y, 1.)
        };
        if !buttons.just_pressed(MouseButton::Left) {
            state.tools.paint = rgb;
            if state.tools.brush.is_none() {
                paint_color(&state, &mut bp, rgb);
            }
            return;
        }
        action = Act::Tool(Cmd::SetColor(rgb));
    } else if !buttons.just_pressed(MouseButton::Left) {
        return;
    }
    if matches!(action, Act::SelectPart(_)) {
        state.tools.palette_start = Some(cursor);
    }
    apply_studio_action(&action, &mut state, &mut bank, &mut history, &mut bp, &mut driver);
}

fn colors(item: &Cell, hover: bool) -> (Color, Color, Color) {
    let rgb = Color::srgb_u8;
    if hover && item.action.is_some() {
        return (rgb(254, 197, 100), rgb(86, 68, 44), rgb(38, 45, 49));
    }
    if item.active {
        return (rgb(92, 255, 224), rgb(19, 115, 110), rgb(6, 64, 72));
    }
    match item.shape {
        Shape::Scrim => (Color::NONE, Color::srgba(0.008, 0.032, 0.072, 0.66), Color::srgba(0.008, 0.026, 0.062, 0.81)),
        Shape::Panel => {
            (rgb(49, 90, 128), Color::srgba(0.074, 0.16, 0.249, 0.97), Color::srgba(0.016, 0.07, 0.121, 0.97))
        }
        Shape::Tile | Shape::Button => (rgb(44, 82, 118), rgb(26, 55, 82), rgb(8, 26, 45)),
        Shape::Divider => (Color::NONE, rgb(52, 133, 173), rgb(28, 63, 90)),
        _ => (Color::NONE, Color::NONE, Color::NONE),
    }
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
    mut images: ResMut<Assets<Image>>,
    mut state: ResMut<StudioState>,
    bank: Res<StudioFormBank>,
    registry: Res<CreaturePartRegistry>,
    time: Res<Time<Real>>,
    windows: Query<&Window>,
    subject: Query<(&CreatureBlueprintComponent, &CreatureAnimationDriver), With<StudioCreatureRoot>>,
    mut tooltip: Query<&mut Node>,
    mut prev_hover: Local<Option<usize>>,
) {
    let (Ok(window), Ok((bp, driver))) = (windows.single(), subject.single()) else { return };
    let size = window.size();
    let s = scale(size);
    let items =
        if state.tools.hidden { Vec::new() } else { layout(size, &state, &bank, &registry, &bp.blueprint, driver) };
    if hud.items != items {
        *prev_hover = hud.hover;
        hud.cells.clear();
        if let Some(e) = hud.root.take() {
            commands.entity(e).try_despawn();
        }
        let root = commands
            .spawn((
                Node { width: percent(100), height: percent(100), ..default() },
                GlobalZIndex(20),
                Pickable::IGNORE,
            ))
            .id();
        hud.root = Some(root);
        for (i, cell) in items.iter().enumerate() {
            let r = cell.rect;
            let hover = hud.hover == Some(i);
            let (stroke, a, b) = colors(cell, hover);
            let outline = if cell.active || hover { 2.35 } else { 1.65 };
            let radius = match cell.shape {
                Shape::Button => r.height() / 2.,
                Shape::Panel => (s * 23.).min(r.height() * 0.5),
                Shape::Tile | Shape::Flat => s * 12.,
                Shape::Divider => s,
                Shape::Scrim => 0.,
            };
            let border = if cell.shape == Shape::Divider { 0. } else { (s * outline).max(1.) };
            let mut e = commands.spawn((
                Node { border: UiRect::all(px(border)), border_radius: BorderRadius::all(px(radius)), ..position(r) },
                BackgroundGradient::from(LinearGradient::new(
                    LinearGradient::TO_BOTTOM,
                    vec![ColorStop::new(a, percent(0)), ColorStop::new(b, percent(100))],
                )),
                BorderColor::all(stroke),
                ChildOf(root),
                Pickable::IGNORE,
            ));
            if cell.active {
                e.insert(BoxShadow::new(Color::srgba(0.1, 0.97, 0.81, 0.27), px(0), px(0), px(0), px(s * 10.)));
            } else if matches!(cell.shape, Shape::Panel | Shape::Button) {
                e.insert(BoxShadow::new(Color::srgba(0., 0., 0., 0.34), px(0), px(5. * s), px(0), px(10. * s)));
            }
            let parent = e.id();
            hud.cells.push(parent);
            if let Some(key) = &cell.art {
                let handle = artwork.handle(key, &registry, &mut images);
                let fraction = match key {
                    Art::Glyph(_) => {
                        if cell.shape == Shape::Flat {
                            0.72
                        } else {
                            0.63
                        }
                    }
                    Art::Swatch(_) => 0.83,
                    _ => 0.93,
                };
                let w = if matches!(key, Art::Value | Art::Spectrum) { r.width() } else { r.width().min(r.height()) };
                let h = if matches!(key, Art::Value | Art::Spectrum) { r.height() } else { w };
                commands.spawn((
                    ImageNode::new(handle),
                    Node { width: px(w * fraction), height: px(h * fraction), ..default() },
                    Pickable::IGNORE,
                    ChildOf(parent),
                ));
            }
        }
        hud.items = items;
    } else if *prev_hover != hud.hover {
        // Keep the menu hierarchy and loaded art stable as the cursor moves.
        for index in [*prev_hover, hud.hover].into_iter().flatten() {
            if let (Some(cell), Some(&entity)) = (hud.items.get(index), hud.cells.get(index)) {
                let (border, top, bottom) = colors(cell, hud.hover == Some(index));
                commands.entity(entity).insert((
                    BorderColor::all(border),
                    BackgroundGradient::from(LinearGradient::new(
                        LinearGradient::TO_BOTTOM,
                        vec![ColorStop::new(top, percent(0)), ColorStop::new(bottom, percent(100))],
                    )),
                ));
            }
        }
        *prev_hover = hud.hover;
    }
    let now = time.elapsed_secs();
    if state.tools.help != hud.help {
        hud.help = state.tools.help;
        hud.changed = now;
    }
    if let Some(message) = state.tools.notice.take() {
        hud.message = Some((message, now + 3.8));
    }
    let text = if state.tools.hidden {
        String::new()
    } else if state.tools.trash {
        "Release to remove this part".into()
    } else if let Some((m, _)) = hud.message.as_ref().filter(|(_, until)| now < *until) {
        m.clone()
    } else if now - hud.changed > 0.24 {
        hud.hover
            .and_then(|i| hud.items.get(i))
            .map(|item| item.tip.clone())
            .or_else(|| state.tools.help.map(String::from))
            .unwrap_or_default()
    } else {
        String::new()
    };
    let f = (14.5 * s).clamp(12., 22.);
    let pos = window.cursor_position().unwrap_or(size * 0.5);
    let width =
        (text.chars().count() as f32 * f * 0.61 + 22.).clamp(88., (size.x * 0.52).max(88.).min(350. * s.max(1.)));
    let x = (pos.x + 17.).min(size.x - width - 7.).max(4.);
    let y = if pos.y < size.y - 112. { pos.y + 24. } else { (pos.y - 92.).max(4.) };
    if hud.tip_text != text {
        if let Some(e) = hud.tip.take() {
            commands.entity(e).try_despawn();
        }
        if !text.is_empty() {
            hud.tip = Some(
                commands
                    .spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: px(x),
                            top: px(y),
                            max_width: px(width),
                            padding: UiRect::axes(px(11), px(7)),
                            border: UiRect::all(px(1)),
                            border_radius: BorderRadius::all(px(9)),
                            ..default()
                        },
                        BackgroundColor(Color::srgb_u8(8, 25, 39)),
                        BorderColor::all(Color::srgb_u8(95, 202, 196)),
                        GlobalZIndex(50),
                        Pickable::IGNORE,
                    ))
                    .with_child((
                        Text::new(text.clone()),
                        TextFont { font_size: f, ..default() },
                        TextColor(Color::srgb_u8(255, 245, 219)),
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
        }
    }
}
