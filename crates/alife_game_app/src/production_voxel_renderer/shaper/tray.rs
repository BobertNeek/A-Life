use super::*;
use bevy_ferracotta::{StudioSession, StudioTheme};

const EARTH: &[Brush] = &[
    Brush::Raise,
    Brush::Lower,
    Brush::Level,
    Brush::Smooth,
    Brush::Ramp,
    Brush::Terrace,
    Brush::Scoop,
    Brush::Pour,
    Brush::Water,
    Brush::Spring,
    Brush::Drain,
    Brush::Restore,
];
const PATHS: &[Brush] = &[Brush::Soil, Brush::Stone, Brush::Sand, Brush::Grass, Brush::Restore];
pub(super) fn pages(tab: Tab) -> usize {
    match tab {
        Tab::Build => STRUCTURES.len(),
        Tab::Grow => FLORA.len() + 1,
        Tab::Paths => PATHS.len(),
        Tab::Sculpt => EARTH.len(),
    }
    .div_ceil(6)
}
pub(super) fn name(kind: &str) -> String {
    let title = match kind {
        "hearth_pavilion" => "Pavilion",
        "egg_incubator_cradle" => "Clay cradle",
        "lineage_shrine" => "Shrine",
        "celestial_sundial_ring" => "Sundial",
        "wind_chime_arch" => "Chime arch",
        "rope_swing" => "Swing",
        "wooden_bridge" => "Bridge",
        "stepping_stones" => "Steps",
        "woven_nest_bed" => "Nest",
        "camp_lantern" => "Lantern",
        "singing_stone_plate" => "Song stone",
        "trail_cairn" => "Cairn",
        "lantern_pear_tree" => "Lantern pear",
        "golden_peach_tree" => "Peach",
        "sun_fig_tree" => "Sun fig",
        "sweet_root_tuft" => "Sweet root",
        "salve_moss_cushion" => "Salve moss",
        "meadow_seed_grass" => "Seed grass",
        "lotus_pad_bloom" => "Lotus",
        "wildflower_patch" => "Wildflowers",
        "honey_melon_vine" => "Melon",
        "sunberry_bush" => "Sunberry",
        s => s,
    };
    let mut s = title.replace('_', " ");
    s[0..1].make_ascii_uppercase();
    s
}
#[derive(Clone, PartialEq)]
pub(super) struct Tile {
    pub rect: Rect,
    pub action: Option<Action>,
    label: String,
    lit: bool,
    icon: Option<usize>,
}
pub(super) fn layout(t: &Tray, size: Vec2) -> Vec<Tile> {
    let mut tiles = vec![];
    if !t.open {
        return vec![Tile {
            rect: Rect::new(size.x - 144., size.y - 141., size.x - 20., size.y - 106.),
            action: Some(Action::Toggle),
            label: "Shaper    F9".into(),
            lit: false,
            icon: None,
        }];
    }
    let scale = ((size.x - 12.) / 836.).min((size.y - 8.) / 226.).clamp(0.35, 1.);
    let origin = Vec2::new((size.x - 836. * scale) * 0.5, size.y - 224. * scale);
    let mut add = |x, y, w, h, label: String, action, lit, icon| {
        tiles.push(Tile {
            rect: Rect::from_corners(origin + Vec2::new(x, y) * scale, origin + Vec2::new(x + w, y + h) * scale),
            action,
            label,
            lit,
            icon,
        })
    };
    add(0., 0., 836., 214., String::new(), None, false, None);
    add(8., 8., 108., 31., "S H A P E R".into(), None, true, None);
    for (i, (label, tab)) in
        [("Buildings", Tab::Build), ("Paths", Tab::Paths), ("Grow", Tab::Grow), ("Sculpt", Tab::Sculpt)]
            .into_iter()
            .enumerate()
    {
        add(120. + i as f32 * 112., 8., 108., 31., label.into(), Some(Action::Tab(tab)), tab == t.tab, None);
    }
    for (i, (label, a)) in
        [("Undo", Action::Undo), ("Redo", Action::Redo), ("Close", Action::Toggle)].into_iter().enumerate()
    {
        add(594. + i as f32 * 79., 8., 75., 31., label.into(), Some(a), false, None);
    }
    for j in 0..6 {
        let i = t.page * 6 + j;
        let (label, tool) = match t.tab {
            Tab::Build => (name(STRUCTURES[i]), Tool::Build(i)),
            Tab::Grow if i <= FLORA.len() => {
                (if i == 0 { "Woodland".into() } else { name(FLORA[i - 1]) }, Tool::Grow(i))
            }
            Tab::Grow => break,
            Tab::Sculpt | Tab::Paths => {
                let Some(&b) = (if t.tab == Tab::Paths { PATHS } else { EARTH }).get(i) else { break };
                (
                    match b {
                        Brush::Soil => "Clay".into(),
                        Brush::Restore => "Restore".into(),
                        _ => format!("{b:?}"),
                    },
                    Tool::Brush(b),
                )
            }
        };
        add(
            12. + j as f32 * 118.,
            46.,
            114.,
            82.,
            label,
            Some(Action::Tool(tool)),
            t.tool == tool,
            Some(match t.tab {
                Tab::Build => i,
                Tab::Paths if i == 4 => 23,
                Tab::Paths => 24 + i,
                Tab::Sculpt => 12 + i,
                Tab::Grow if matches!(i, 7..=12) => 29,
                Tab::Grow => 28,
            }),
        );
    }
    if pages(t.tab) > 1 {
        add(724., 46., 100., 82., format!("More  {}/{}", t.page + 1, pages(t.tab)), Some(Action::Page), false, None);
    }
    let controls = if t.tab == Tab::Build {
        vec![
            ("Move".into(), Action::Tool(Tool::Move), t.tool == Tool::Move),
            ("Copy".into(), Action::Tool(Tool::Copy), t.tool == Tool::Copy),
            ("Dissolve".into(), Action::Tool(Tool::Remove), t.tool == Tool::Remove),
            ("Turn -".into(), Action::Turn(-1.), false),
            ("Turn +".into(), Action::Turn(1.), false),
            ("15 deg".into(), Action::Snap, t.snap),
            ("Grid".into(), Action::Grid, t.grid),
            ("Repeat".into(), Action::Repeat, t.repeat),
        ]
    } else {
        let grow = t.tab == Tab::Grow;
        vec![
            ("Size -".into(), Action::Radius(-1.), false),
            (format!("{:.1} m  +", t.radius), Action::Radius(1.), false),
            ((if grow { "Density -" } else { "Power -" }).into(), Action::Power(-1.), false),
            (format!("{:.0}%  +", 100. * t.power), Action::Power(1.), false),
            if grow {
                ("Uproot".into(), Action::Erase, t.erase)
            } else {
                (format!("Soft  {:.0}%", 100. * t.soft), Action::Soft, false)
            },
            ("Grid".into(), Action::Grid, t.grid),
        ]
    };
    let w = 816. / controls.len() as f32;
    for (i, (label, a, lit)) in controls.into_iter().enumerate() {
        add(12. + i as f32 * w, 136., w - 4., 34., label, Some(a), lit, None);
    }
    let help = match t.tab {
        Tab::Build => "Click to form   /   Hold to fire quickly   /   R to turn   /   Right click to cancel".into(),
        Tab::Grow => "Paint to sprout   /   Hold to grow   /   Shift to uproot".into(),
        Tab::Paths => "Drag to lay a path   /   Shift to restore   /   [ ] to resize".into(),
        Tab::Sculpt => format!(
            "Clay in hand  {:.1} m3     /     {} ",
            t.clay,
            match t.tool {
                Tool::Brush(Brush::Ramp) => "Click both ends of a ramp",
                Tool::Brush(Brush::Scoop) => "Hold to scoop, Shift to pour",
                _ => "Drag to shape   /   [ ] to resize",
            }
        ),
    };
    add(10., 176., 816., 31., if t.status.is_empty() { help } else { t.status.clone() }, None, false, None);
    tiles
}

#[derive(Resource, Default)]
struct Display {
    atlas: Handle<Image>,
    tools: Handle<Image>,
    root: Option<Entity>,
    tiles: Vec<Tile>,
    hover: Option<usize>,
}
pub(super) fn draw(world: &mut World) {
    let Some(win) = world.query_filtered::<&Window, With<PrimaryWindow>>().iter(world).next() else { return };
    let visible = world.get_resource::<creature_grounding::SelectedTerrain>().is_some_and(|t| island::is_v2(&t.0))
        && !world.get_resource::<StudioSession>().is_some_and(StudioSession::is_open)
        && !world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state);
    let scale = world.get_resource::<bevy::ui::UiScale>().map_or(1., |s| s.0);
    let t = world.resource::<Tray>();
    let tiles = if visible { layout(t, Vec2::new(win.width(), win.height()) / scale) } else { vec![] };
    let hover = win
        .cursor_position()
        .and_then(|p| tiles.iter().rposition(|b| b.rect.contains(p / scale) && b.action.is_some()));
    if world.get_resource::<Display>().is_some_and(|d| d.tiles == tiles && d.hover == hover)
        || (!visible && !world.contains_resource::<Display>())
    {
        return;
    }
    let mut d = world.remove_resource::<Display>().unwrap_or_else(|| Display {
        tools: care_dock::decode_png(world, include_bytes!("../../../assets/care/shaper-tools.png")),
        atlas: care_dock::decode_png(world, include_bytes!("../../../assets/care/shaper.png")),
        ..default()
    });
    if let Some(e) = d.root.take() {
        let _ = world.despawn(e);
    }
    let p = StudioTheme::kiln();
    let rgb = |[r, g, b]: [u8; 3]| Color::srgb_u8(r, g, b);
    if !tiles.is_empty() {
        let root = world
            .spawn((
                Node { position_type: PositionType::Absolute, width: percent(100), height: percent(100), ..default() },
                GlobalZIndex(440),
                Pickable::IGNORE,
            ))
            .id();
        d.root = Some(root);
        for (i, b) in tiles.iter().enumerate() {
            let panel = b.action.is_none();
            let text = if b.lit || hover == Some(i) {
                p.highlight
            } else if panel {
                p.muted
            } else {
                p.text
            };
            let edge = if b.lit || hover == Some(i) {
                p.accent
            } else if i == 0 {
                p.rim
            } else {
                p.border
            };
            let (top, base) = if panel {
                (p.panel, p.ink)
            } else if b.lit {
                (p.active, p.hover)
            } else if hover == Some(i) {
                (p.hover, p.button)
            } else {
                (p.button, p.recess)
            };
            let scale = (b.rect.height() / 32.).min(1.);
            let node = world
                .spawn((
                    Node {
                        position_type: PositionType::Absolute,
                        left: px(b.rect.min.x),
                        top: px(b.rect.min.y),
                        width: px(b.rect.width()),
                        height: px(b.rect.height()),
                        border: UiRect::all(px(if panel && i != 0 {
                            0.
                        } else if b.lit {
                            2.
                        } else {
                            1.
                        })),
                        border_radius: BorderRadius::all(px(if i == 0 { 13. } else { 7. })),
                        flex_direction: FlexDirection::Column,
                        align_items: AlignItems::Center,
                        justify_content: JustifyContent::Center,
                        ..default()
                    },
                    BorderColor::all(rgb(edge)),
                    BackgroundGradient::from(LinearGradient::new(
                        LinearGradient::TO_BOTTOM,
                        vec![ColorStop::new(rgb(top), percent(0)), ColorStop::new(rgb(base), percent(100))],
                    )),
                    ChildOf(root),
                    Pickable::IGNORE,
                ))
                .id();
            if let Some(index) = b.icon {
                let (atlas, id, columns, side) =
                    if index < 6 { (&d.atlas, index, 3, 512.) } else { (&d.tools, index - 6, 6, 256.) };
                let a = Vec2::new((id % columns) as f32, (id / columns) as f32) * side;
                // The first row of the tools sheet extends slightly below its nominal tile.
                let (lo, hi) = if index < 6 {
                    (0., 512.)
                } else {
                    match id / 6 {
                        0 => (0., 277.),
                        1 => (23., 253.),
                        2 => (0., 249.),
                        _ => (0., 256.),
                    }
                };
                let h = 0.71 * b.rect.height();
                world.spawn((
                    Node { width: px(h), height: px(h), border_radius: BorderRadius::all(px(10.)), ..default() },
                    ImageNode {
                        rect: Some(Rect::from_corners(a + Vec2::new(0., lo), a + Vec2::new(side, hi))),
                        ..ImageNode::new(atlas.clone())
                    },
                    Pickable::IGNORE,
                    ChildOf(node),
                ));
            }
            if !b.label.is_empty() {
                let fs = (14. * scale)
                    .min((b.rect.width() - 4.) / (b.label.len() as f32 * 0.57))
                    .min(if b.icon.is_some() { b.rect.height() * 0.18 } else { 16. });
                world.spawn((
                    Text::new(b.label.clone()),
                    TextColor(rgb(text)),
                    TextFont { font_size: bevy::text::FontSize::Px(fs), ..default() },
                    ChildOf(node),
                    Pickable::IGNORE,
                ));
            }
        }
    }
    d.tiles = tiles;
    d.hover = hover;
    world.insert_resource(d);
}
