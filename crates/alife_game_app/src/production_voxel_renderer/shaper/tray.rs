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
        "egg_incubator_cradle" => "Kiln",
        "studio" => "Studio",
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
#[derive(Clone, Copy, PartialEq)]
enum Style {
    Panel,
    CardRow,
    Mode,
    Item,
    Button,
    Round,
    Caption,
    Hint,
}
#[derive(Clone, PartialEq)]
pub(super) struct Tile {
    pub rect: Rect,
    pub action: Option<Action>,
    style: Style,
    label: String,
    icon: &'static str,
    lit: bool,
    tip: &'static str,
}
fn brush(b: Brush) -> (&'static str, &'static str) {
    match b {
        Brush::Soil => ("Brick", "Brick"),
        Brush::Stone => ("Stone", "Stone"),
        Brush::Grass => ("Grass", "Grass"),
        Brush::Sand => ("Sand", "Sand"),
        Brush::Restore => ("Restore", "erase"),
        Brush::Raise => ("Raise", "Raise"),
        Brush::Lower => ("Lower", "Lower"),
        Brush::Ramp => ("Ramp", "Ramp"),
        Brush::Smooth => ("Smooth", "Smooth"),
        Brush::Level => ("Level", "Level"),
        Brush::Terrace => ("Terrace", "Terrace"),
        Brush::Scoop => ("Scoop", "grab"),
        Brush::Pour => ("Pour", "hand"),
        Brush::Water => ("Water", "drop"),
        Brush::Spring => ("Spring", "Spring"),
        Brush::Drain => ("Drain", "Drain"),
    }
}

// Paging changes the visible cards, but the previous tool still owns the next island click.
fn selection(t: &Tray) -> String {
    let label = match t.tool {
        Tool::Build(i) if t.picked.is_some() => return format!("Moving {}", name(STRUCTURES[i])),
        Tool::Build(i) => name(STRUCTURES[i]),
        Tool::Grow(i) => {
            let plant = if i == 0 { "Mixed".into() } else { name(FLORA[i - 1]) };
            if t.erase || t.alternate {
                return if i == 0 { "Uproot all plants".into() } else { format!("Uproot {plant}") };
            }
            plant
        }
        Tool::Brush(Brush::Restore) if t.tab == Tab::Paths => "Erase".into(),
        Tool::Brush(b) => brush(b).0.into(),
        Tool::Move => "Move".into(),
        Tool::Copy => "Copy".into(),
        Tool::Remove => "Remove".into(),
    };
    format!("{label} selected")
}

fn build_hint(t: &Tray) -> String {
    let action = match t.tool {
        Tool::Move => "Click a building to move it.",
        Tool::Remove => "Click a building to remove it.",
        Tool::Copy => "Click a building to copy it.",
        _ if t.picked.is_some() => "Click ground to set. Esc cancels.",
        _ => "Click ground to place. Hold to build faster.",
    };
    format!("{}\n{action}", selection(t))
}

fn hover_hint(t: &Tray, tile: &Tile) -> Option<String> {
    // Cards without a tooltip previously left the Grow receipt and its landing marker visible.
    if tile.tip.is_empty() && t.tending.is_some() {
        return None;
    }
    match tile.action? {
        Action::Page | Action::Previous => Some(format!("{} / {}", selection(t), tile.tip)),
        Action::Tool(_) if tile.style == Style::Item && !tile.lit => {
            let active = selection(t);
            let target = &tile.label;
            Some(if tile.tip.is_empty() {
                format!("{active}\nClick to select {target}")
            } else {
                format!("{active} / Click for {target}\n{}", tile.tip)
            })
        }
        Action::Tool(_) if tile.lit && tile.style == Style::Item && t.tab == Tab::Build => Some(build_hint(t)),
        Action::Tool(_) if tile.style == Style::Item && !tile.tip.is_empty() => {
            Some(format!("{}\n{}", selection(t), tile.tip))
        }
        _ if !tile.tip.is_empty() => Some(tile.tip.into()),
        _ => None,
    }
}

fn sculpt_hint(t: &Tray, active: Brush) -> String {
    let action = match active {
        Brush::Raise => "Drag to raise the ground.".into(),
        Brush::Lower => "Drag to lower the ground.".into(),
        Brush::Level => "Drag to match the starting height.".into(),
        Brush::Smooth => "Drag to soften bumps.".into(),
        Brush::Terrace => "Drag to form 2 m steps.".into(),
        Brush::Pour if t.clay <= 0. => "Pour needs clay.".into(),
        Brush::Scoop | Brush::Pour => {
            let load = if t.clay > 0. && t.clay < 0.1 { "<0.1".into() } else { format!("{:.1}", t.clay) };
            let effect = if active == Brush::Scoop { "Scoop digs up clay" } else { "Pour raises ground" };
            format!("{effect} / {load} m³ held")
        }
        Brush::Water => "Drag to add water.".into(),
        Brush::Spring => "Spring keeps adding water.".into(),
        Brush::Drain => "Drain clears water and springs.".into(),
        Brush::Restore => return "Reset ground, paths and water.".into(),
        _ => return "Drag to sculpt. [ and ] resize.".into(),
    };
    // Releasing Shift returns to the selected card, including Spring after Drain.
    match t.tool.modified(!t.alternate) {
        Tool::Brush(other) if other != active => {
            let key = if t.alternate { "Release Shift" } else { "Shift" };
            format!("{action}\n{key} for {}", brush(other).0)
        }
        _ => format!("{action}\n[ and ] resize."),
    }
}

const WIDTH: f32 = 720.;
const PORTRAIT_SIZE: Vec2 = Vec2::new(95., 76.);
// Back to front, in portrait coordinates (center x, top, height).
const MIXED: [(&str, f32, f32, f32); 3] =
    [("highland_pine", 28., 0., 70.), ("autumn_maple", 66., 11., 56.), ("wildflower_patch", 47.5, 40., 36.)];

fn single_portrait(action: Option<Action>) -> Option<&'static str> {
    match action? {
        Action::Tool(Tool::Build(i)) => Some(STRUCTURES[i]),
        Action::Tool(Tool::Grow(i)) if i > 0 => Some(FLORA[i - 1]),
        _ => None,
    }
}
const HEIGHT: f32 = 231.;
fn factor(size: Vec2) -> f32 {
    ((size.x - 12.) / WIDTH).min((size.y - 10.) / HEIGHT).clamp(0.3, 1.)
}

impl Tending {
    fn caption(&self, held: bool) -> Option<String> {
        if self.plants.is_empty() {
            return None;
        }
        if self.dry {
            let status = self.root.as_ref().map_or_else(
                || "Pond plants need water".to_owned(),
                |root| format!("{} / Dry at {}%", root.name, self.percent),
            );
            return Some(format!("{status}\nSculpt / Water or Spring"));
        }
        if let Some(drop) = self.dropped {
            use FoodVariety::*;
            let outcome = match drop.variety {
                HearthAcorn => "Acorn dropped",
                LanternPear | GoldenPeach | SunFig | Sunberry | HoneyMelon => "Fruit dropped",
                _ => "Food dropped",
            };
            return Some(if self.percent == 100 {
                let hint = if held { "Release" } else { "Esc then drag" };
                format!("{outcome} / {hint}")
            } else {
                let hint = if held { "Keep holding" } else { "Hold to speed up" };
                format!("{outcome} / {}% / {hint}", self.percent)
            });
        }
        if let Some(root) = &self.root {
            return Some(if self.percent < 100 {
                let hint = if held { "Keep holding" } else { "Hold to tend" };
                format!("{} / {}% grown\n{hint}", root.name, self.percent)
            } else if let Some(landing) = root.loose {
                let hint = if held { "Release" } else { "Esc then drag" };
                format!("{} / Fully grown\n{} / {hint}", root.name, care_dock::food_name(landing.variety))
            } else {
                format!("{} / Fully grown", root.name)
            });
        }
        let mut text = if self.planted == 0 { String::new() } else { format!("Planted {} / ", self.planted) };
        if self.percent == 100 {
            text.push_str(if held { "Grown here / Release" } else { "Fully grown here" });
        } else {
            let hint = if held { "Keep holding" } else { "Hold to speed up" };
            text.push_str(&format!("{}% grown here / {hint}", self.percent));
        }
        Some(text)
    }
}

#[cfg(test)]
pub(super) fn hint(t: &Tray) -> String {
    hint_at(t, Vec2::new(1920., 1080.))
}

#[cfg(test)]
pub(super) fn hint_at(t: &Tray, size: Vec2) -> String {
    layout(t, size).into_iter().find(|b| b.style == Style::Hint).unwrap().label
}

// A compact satchel extends across the corner shortcut. The same decision
// must exclude its hit area before the dock receives the mouse press.
pub(super) fn interactive_layout(t: &Tray, size: Vec2, dock: Option<&care_dock::State>) -> Vec<Tile> {
    if !t.open && dock.is_some_and(care_dock::State::picker_open) {
        return Vec::new();
    }
    layout(t, size)
}

#[derive(bevy::ecs::system::SystemParam)]
pub(in crate::production_voxel_renderer) struct WheelInput<'w, 's> {
    tray: Option<ResMut<'w, Tray>>,
    ui: Option<Res<'w, bevy::ui::UiScale>>,
    hand: Option<Res<'w, god_hand::HandInteraction>>,
    kiln: Option<Res<'w, hearthling::ferracotta::kiln::Kiln>>,
    studio: Option<Res<'w, StudioSession>>,
    scroll: Local<'s, Option<(Tab, f64, f32)>>,
}

impl WheelInput<'_, '_> {
    pub(in crate::production_voxel_renderer) fn capture(
        &mut self,
        window: &Window,
        dock: Option<&care_dock::State>,
        lines: f32,
        pixel: bool,
    ) -> bool {
        let Some(t) = self.tray.as_deref_mut() else { return false };
        let Some(at) = window.cursor_position() else { return false };
        if self.hand.as_ref().is_some_and(|h| h.held.is_some())
            || self.kiln.as_ref().is_some_and(|k| k.active())
            || self.studio.as_deref().is_some_and(StudioSession::is_open)
        {
            return false;
        }
        let scale = self.ui.as_ref().map_or(1., |s| s.0);
        let layout = interactive_layout(t, window.size() / scale, dock);
        // Keep the whole card row scrollable. On the last page, the cursor
        // often stays where a full page had an item (e.g. Pavilion → Cairn).
        let hit = |b: &Tile| b.rect.contains(at / scale);
        let previous = self.scroll.take();
        if !layout.iter().any(|b| b.style == Style::CardRow && hit(b))
            || pages(t.tab) == 1
            || !lines.is_finite()
            || !t.wheel_idle
        {
            return layout.iter().any(hit);
        }
        // A touchpad can send dozens of samples, including inertia, per swipe.
        // Accumulate one logical line and latch until quiet or direction reversal.
        if pixel || lines.abs() < 1. {
            let now = t.last_update.unwrap_or_default();
            let prior = previous
                .filter(|&(tab, last, sum)| tab == t.tab && now - last < 0.2 && sum.signum() == lines.signum())
                .map_or(0., |(_, _, sum)| sum);
            let sum = (prior + lines).clamp(-1., 1.);
            *self.scroll = Some((t.tab, now, sum));
            if prior.abs() == 1. || sum.abs() < 1. {
                return true;
            }
        }
        t.act(if lines > 0. { Action::Previous } else { Action::Page });
        true
    }
}

const WIDTH_TIP: &str = "Brush width   [  ]";

#[cfg(test)]
impl Tray {
    pub(in crate::production_voxel_renderer) fn shortcut_for_test(&self, size: Vec2) -> Rect {
        assert!(!self.open);
        layout(self, size).into_iter().find(|tile| tile.action == Some(Action::Toggle)).unwrap().rect
    }

    pub(in crate::production_voxel_renderer) fn open_for_card_test(
        world: &mut World,
        size: Vec2,
        paths: bool,
    ) -> Vec<Rect> {
        let mut tray = Self::default();
        tray.act(Action::Toggle);
        if paths {
            tray.act(Action::Tab(Tab::Paths));
        }
        let tiles = layout(&tray, size).into_iter().map(|tile| tile.rect).collect();
        world.insert_resource(tray);
        tiles
    }
}

impl Tray {
    fn picture_extension(&self) -> f32 {
        if matches!(self.tab, Tab::Build | Tab::Grow) {
            44.
        } else {
            0.
        }
    }

    pub(in crate::production_voxel_renderer) fn open_origin(&self, size: Vec2) -> Option<Vec2> {
        self.open.then(|| {
            let scale = factor(size);
            Vec2::new((size.x - WIDTH * scale) * 0.5, size.y - (187. + self.picture_extension()) * scale - 12.)
        })
    }
}

pub(super) fn layout(t: &Tray, size: Vec2) -> Vec<Tile> {
    use Style::*;
    let Some(origin) = t.open_origin(size) else {
        let (label, extra) = match t.toggle_key {
            "Unbound" => ("Shaper".to_owned(), 0.),
            key => (format!("Shaper    {key}"), 8. * key.len().saturating_sub(2) as f32),
        };
        // This same rectangle handles painting, the wheel and the physical
        // press. A shortcut over a reading must not steal the player's click.
        let mut rect = Rect::new(size.x - 146. - extra, size.y - 141., size.x - 20., size.y - 105.);
        let mut label = label;
        for panel in t.readings.into_iter().flatten() {
            if rect.intersect(panel).is_empty() {
                continue;
            }
            rect.min.x = panel.max.x + 8.;
            if rect.width() < 36. {
                // Extremely narrow screens can fit the button above stacked
                // readings, or expose it again once the drawer is closed.
                let y = t.readings.into_iter().flatten().map(|r| r.min.y).fold(rect.min.y, f32::min) - 8.;
                if y < 104. {
                    return Vec::new();
                }
                rect = Rect::new(size.x - 146. - extra, y - 36., size.x - 20., y);
                break;
            }
            label = if rect.width() >= 94. {
                "Shaper".to_owned()
            } else if t.toggle_key != "Unbound" && rect.width() >= 44. + t.toggle_key.len() as f32 * 8. {
                t.toggle_key.to_owned()
            } else {
                rect.min.x = rect.max.x - 36.;
                String::new()
            };
        }
        return vec![Tile {
            rect,
            action: Some(Action::Toggle),
            style: Round,
            label,
            icon: "mountain",
            lit: false,
            tip: "",
        }];
    };
    let scale = factor(size);
    let extra = t.picture_extension();
    let mut tiles = vec![];
    let mut add = |x, y, w, h, style, label: &str, icon, action, lit, tip| {
        tiles.push(Tile {
            rect: {
                let top = if y >= 138. { y + extra } else { y };
                let height = if y == 53. || y == 60. { h + extra } else { h };
                Rect::from_corners(origin + Vec2::new(x, top) * scale, origin + Vec2::new(x + w, top + height) * scale)
            },
            action,
            style,
            label: label.into(),
            lit,
            icon,
            tip,
        })
    };
    add(0., 0., 46., 46., Round, "", "undo", Some(Action::Undo), false, "Undo   Ctrl+Z");
    add(54., 0., 46., 46., Round, "", "redo", Some(Action::Redo), false, "Redo   Ctrl+Y");
    add(122., 0., 476., 46., Panel, "", "", None, false, "");
    for (i, (tab, label, icon)) in [
        (Tab::Build, "Buildings", "hearth_pavilion"),
        (Tab::Paths, "Paths", "Brick"),
        (Tab::Grow, "Grow", "sprout"),
        (Tab::Sculpt, "Sculpt", "mountain"),
    ]
    .into_iter()
    .enumerate()
    {
        add(128. + 117. * i as f32, 5., 113., 36., Mode, label, icon, Some(Action::Tab(tab)), t.tab == tab, "");
    }
    add(674., 0., 46., 46., Round, "", "close", Some(Action::Toggle), false, "Close Shaper");
    let page_count = pages(t.tab);
    let mut items = vec![];
    for i in t.page * 6..t.page * 6 + 6 {
        let item = match t.tab {
            Tab::Build => {
                let Some(&k) = STRUCTURES.get(i) else { break };
                (name(k), k, Tool::Build(i))
            }
            Tab::Grow if i == 0 => ("Mixed".into(), "mixed", Tool::Grow(0)),
            Tab::Grow => {
                let Some(&k) = FLORA.get(i - 1) else { break };
                (name(k), k, Tool::Grow(i))
            }
            Tab::Paths | Tab::Sculpt => {
                let Some(&b) = (if t.tab == Tab::Paths { PATHS } else { EARTH }).get(i) else { break };
                let (label, icon) =
                    if t.tab == Tab::Paths && b == Brush::Restore { ("Erase", "erase") } else { brush(b) };
                (label.into(), icon, Tool::Brush(b))
            }
        };
        items.push(item);
    }
    let width = if page_count > 1 { 720. } else { 564. };
    let x = (WIDTH - width) * 0.5;
    add(x, 53., width, 78., CardRow, "", "", None, false, "");
    if page_count > 1 {
        add(6., 60., 40., 64., Button, "", "back", Some(Action::Previous), false, "Previous page");
        add(674., 60., 40., 64., Button, "", "next", Some(Action::Page), false, "Next page");
        add(605., 5., 63., 36., Panel, &format!("{} / {}", t.page + 1, page_count), "", None, false, "");
    }
    let start = (WIDTH - items.len() as f32 * 104.) * 0.5;
    for (i, (label, icon, tool)) in items.into_iter().enumerate() {
        let tip = match icon {
            "hearth_pavilion" => "Shelter with a warm hearth.",
            "studio" => "Place a Studio to shape clay balls",
            "wind_chime_arch" => "Roll a ball into the arch to ring it.",
            "wooden_bridge" => "For a crossing, set both ends on land.",
            "woven_nest_bed" => "A warm nest shelters a clay ball.",
            "camp_lantern" => "Warms nearby creatures at dusk and night.",
            "singing_stone_plate" => "Lead a creature onto it to play a note.",
            "rope_swing" => "Roll a ball into the swing.",
            "egg_incubator_cradle" => "Place a Kiln to awaken a creature",
            "mixed" => "Picks a random plant for each spot.",
            "Ramp" => "Click two ends to grade the ground between them.",
            "erase" if t.tab == Tab::Paths => "Remove only the path. Keep slopes and water.",
            "erase" => "Reset the ground, paths and water here.",
            "Brick" | "Stone" => "Laying this path clears plants and small rocks.",
            "hearth_oak" => "Mature oaks can drop hearth acorns.",
            "highland_pine" => "Mature pines can drop pine nuts.",
            "lantern_pear_tree" => "Mature trees can drop lantern pears.",
            "golden_peach_tree" => "Mature trees can drop golden peaches.",
            "sun_fig_tree" => "Mature trees can drop sun figs.",
            "sunberry_bush" => "Grown bushes can drop sunberries.",
            "honey_melon_vine" => "Grown vines can drop honey melons.",
            "sweet_root_tuft" => "Grown tufts can drop sweet roots.",
            "salve_moss_cushion" => "Grown cushions can drop salve moss.",
            "meadow_seed_grass" => "Grown grass can drop meadow seeds.",
            "lotus_pad_bloom" => "Plant in water for lotus bulbs.",
            "marsh_reeds" => "Plant in water.",
            _ => "",
        };
        add(
            start + i as f32 * 104. + 2.,
            60.,
            100.,
            64.,
            Item,
            &label,
            icon,
            Some(Action::Tool(tool)),
            tool == t.tool,
            tip,
        );
    }
    let hint = match t.tab {
        Tab::Build => build_hint(t),
        Tab::Paths if t.tool == Tool::Brush(Brush::Restore) => "Erase paths. Slopes and water stay.".into(),
        Tab::Paths if t.alternate => "Erase paths. Release Shift to lay a path.".into(),
        Tab::Paths => "Drag to lay a path. Shift erases paths.".into(),
        Tab::Grow => {
            let kind = match t.tool {
                Tool::Grow(i) if i > 0 => FLORA[i - 1],
                _ => "mixed",
            };
            if t.erase || t.alternate {
                let target = if kind == "mixed" { "all plants".into() } else { name(kind) };
                format!("Uproot {target}   /   Drag to remove")
            } else {
                let site = if matches!(kind, "marsh_reeds" | "lotus_pad_bloom") { " in water" } else { "" };
                format!("Click to plant{site}. Hold to speed growth.\n{}   /   Shift to uproot", name(kind))
            }
        }
        Tab::Sculpt => match t.tool.modified(t.alternate) {
            Tool::Brush(Brush::Ramp) => match (t.ramp, t.pointer) {
                (None, _) => "Click where the ramp starts.".into(),
                (Some(start), Some(end)) if start.xz() != end.xz() => {
                    let change = end.y - start.y;
                    let grade = if change.abs() < 0.05 {
                        "Level".to_owned()
                    } else {
                        format!("{} {:.1} m", if change < 0. { "Down" } else { "Up" }, change.abs())
                    };
                    format!("{grade}   /   Click to finish\nEsc cancels the ramp")
                }
                _ => "Click the other end. Esc cancels.".into(),
            },
            Tool::Brush(b) => sculpt_hint(t, b),
            _ => "Drag to sculpt. [ and ] resize.".into(),
        },
    };
    add(0., 138., 720., 49., Panel, "", "", None, false, "");
    if t.tab == Tab::Build {
        for (i, (a, icon, label, tip, lit)) in [
            (Action::Tool(Tool::Move), "move", "", "Move", t.tool == Tool::Move),
            (Action::Tool(Tool::Copy), "clone", "", "Copy", t.tool == Tool::Copy),
            (Action::Tool(Tool::Remove), "trash", "", "Remove   Delete", t.tool == Tool::Remove),
            (Action::Turn(-1.), "rotate", "", "Rotate left   Shift+R", false),
            (Action::Turn(1.), "rotate", "", "Rotate right   R", false),
            (Action::Snap, "", "15°", "Snap rotation and kiln alignment", t.snap),
            (Action::Grid, "all_parts", "", "Snap to grid   G", t.grid),
            (Action::Repeat, "", "Repeat", "Place multiple copies", t.repeat),
        ]
        .into_iter()
        .enumerate()
        {
            add(7. + i as f32 * 43., 144., if i == 7 { 65. } else { 39. }, 37., Button, label, icon, Some(a), lit, tip);
        }
    } else if t.tab == Tab::Paths || t.tool == Tool::Brush(Brush::Restore) {
        // A finish covers the whole brush. Paint strength and softness have
        // no effect on laying or erasing it, or on a full terrain reset.
        let tip = WIDTH_TIP;
        add(8., 146., 76., 33., Caption, "Width", "", None, false, "");
        add(84., 146., 33., 33., Button, "", "minus", Some(Action::Radius(-1.)), false, tip);
        add(117., 146., 76., 33., Caption, &format!("{:.1} m", 2. * t.radius), "", None, false, "");
        add(193., 146., 33., 33., Button, "", "plus", Some(Action::Radius(1.)), false, tip);
        add(246., 144., 148., 37., Button, "Snap to grid", "all_parts", Some(Action::Grid), t.grid, "Snap to grid   G");
    } else {
        let grow = t.tab == Tab::Grow;
        for (x, caption, down, up) in [
            (7., format!("{:.1} m", 2. * t.radius), Action::Radius(-1.), Action::Radius(1.)),
            (139., format!("{:.0}%", 100. * t.power), Action::Power(-1.), Action::Power(1.)),
        ] {
            if matches!(down, Action::Power(_)) && t.tool == Tool::Brush(Brush::Ramp) {
                let span = t.ramp.zip(t.pointer).map_or_else(
                    || "Two clicks".to_owned(),
                    |(from, to)| format!("Span {:.1} m", from.xz().distance(to.xz())),
                );
                add(x, 146., 122., 33., Caption, &span, "", None, false, "");
                continue;
            }
            let tip = if x < 10. {
                WIDTH_TIP
            } else if grow {
                "Plant density"
            } else {
                "Brush strength"
            };
            add(x, 146., 31., 33., Button, "", "minus", Some(down), false, tip);
            add(x + 31., 146., 60., 33., Caption, &caption, "", None, false, "");
            add(x + 91., 146., 31., 33., Button, "", "plus", Some(up), false, tip);
        }
        if grow {
            add(
                266.,
                144.,
                87.,
                37.,
                Button,
                "Uproot",
                "",
                Some(Action::Erase),
                t.erase || t.alternate,
                "Toggle uprooting or hold Shift.",
            );
        } else {
            add(
                266.,
                144.,
                87.,
                37.,
                Button,
                &format!("Soft  {:.0}%", t.soft * 100.),
                "",
                Some(Action::Soft),
                false,
                "Brush edge softness",
            );
        }
        add(358., 144., 39., 37., Button, "", "all_parts", Some(Action::Grid), t.grid, "Snap to grid   G");
    }
    let message = t.tending.as_ref().and_then(|g| g.caption(t.down)).unwrap_or_else(|| {
        // A later segment can still change the path, even after button-up
        // while the worker owns the world. Success clears the earlier status.
        let pending_path = (t.down || t.release.is_some()) && path_noop(&t.status);
        if t.picked.is_some()
            && matches!(t.tool, Tool::Build(_))
            && matches!(t.preview, Some((_, false)))
            && !t.status.is_empty()
        {
            format!("{}\n{}", selection(t), t.status)
        } else if !t.status.is_empty() && !pending_path {
            t.status.clone()
        } else if t.down && t.tend_only {
            "Release to finish tending".into()
        } else {
            hint
        }
    });
    let dropped = t.tending.as_ref().and_then(Tending::landing).is_some();
    add(404., 143., 306., 39., Hint, &message, "", None, dropped, "");
    tiles
}

#[derive(Resource, Default)]
pub(super) struct Display {
    pub(super) portraits: std::collections::BTreeMap<&'static str, Handle<Image>>,
    icons: std::collections::BTreeMap<&'static str, Handle<Image>>,
    root: Option<Entity>,
    landing: Option<Landing>,
    pub(super) tiles: Vec<Tile>,
    pub(super) dock_top: Option<f32>,
    hover: Option<usize>,
}

impl Display {
    fn spawn_mixed(&self, world: &mut World, card: Entity, scale: f32) {
        // Only the trees' transparent side margins extend beyond the frame.
        let frame = world
            .spawn((
                Node {
                    width: px(PORTRAIT_SIZE.x * scale),
                    height: px(PORTRAIT_SIZE.y * scale),
                    overflow: Overflow::clip(),
                    ..default()
                },
                Pickable::IGNORE,
                ChildOf(card),
            ))
            .id();
        for (kind, center, top, height) in MIXED {
            let width = height * PORTRAIT_SIZE.x / PORTRAIT_SIZE.y;
            world.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: px((center - width * 0.5) * scale),
                    top: px(top * scale),
                    width: px(width * scale),
                    height: px(height * scale),
                    ..default()
                },
                ImageNode::new(self.portraits[kind].clone()),
                Pickable::IGNORE,
                ChildOf(frame),
            ));
        }
    }
}

pub(super) fn draw(world: &mut World) {
    let Some(win) = world.query_filtered::<&Window, With<PrimaryWindow>>().iter(world).next() else { return };
    let visible = world.get_resource::<creature_grounding::SelectedTerrain>().is_some_and(|t| island::is_v2(&t.0))
        && !world.get_resource::<hearthling::ferracotta::kiln::Kiln>().is_some_and(|w| w.active())
        && !world.get_resource::<StudioSession>().is_some_and(StudioSession::is_open)
        && !world.get_resource::<god_hand::HandInteraction>().is_some_and(|h| h.held.is_some())
        && !world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state);
    let ui = world.get_resource::<bevy::ui::UiScale>().map_or(1., |s| s.0);
    let size = win.size() / ui;
    let cursor = win.cursor_position();
    if world.resource::<Tray>().landing().is_some_and(|drop| !visible || !landing::available(world, drop)) {
        let mut t = world.resource_mut::<Tray>();
        t.handoff = None;
        if let Some(g) = &mut t.tending {
            g.dropped = None;
            if let Some(root) = &mut g.root {
                root.loose = None;
            }
        }
    }
    let t = world.resource::<Tray>();
    let scale = if t.open { factor(size) } else { 1. };
    let mut tiles = if visible { interactive_layout(t, size, world.get_resource()) } else { vec![] };
    let hover = cursor.and_then(|p| tiles.iter().rposition(|b| b.rect.contains(p / ui) && b.action.is_some()));
    if let Some(tip) = hover.and_then(|i| hover_hint(t, &tiles[i])) {
        if let Some(h) = tiles.iter_mut().find(|b| b.style == Style::Hint) {
            h.label = tip;
            h.lit = false;
        }
    }
    // The open tray owns the receipt. After closing, only the passive tag remains.
    let landing = if t.open {
        t.tending
            .as_ref()
            .and_then(Tending::landing)
            .filter(|_| t.tab == Tab::Grow && !t.block && tiles.iter().any(|b| b.style == Style::Hint && b.lit))
    } else {
        t.landing()
    };
    let dock_top = (!t.open && landing.is_some()).then(|| care_dock::occupied_top(world, size));
    if world
        .get_resource::<Display>()
        .is_some_and(|d| d.tiles == tiles && d.hover == hover && d.landing == landing && d.dock_top == dock_top)
        || (!visible && !world.contains_resource::<Display>())
    {
        return;
    }
    let mut d = world.remove_resource::<Display>().unwrap_or_default();
    // Hold the catalog while the island is open. Loading on page changes
    // could leave empty cards and the Pavilion shares a name with a tab icon.
    if d.portraits.is_empty() {
        let server = world.resource::<AssetServer>();
        for &kind in STRUCTURES.iter().chain(FLORA) {
            d.portraits.insert(kind, server.load(format!("care/shaper/{kind}.png")));
        }
    }
    if let Some(e) = d.root.take() {
        let _ = world.despawn(e);
    }
    let p = world.get_resource::<StudioTheme>().copied().unwrap_or_else(StudioTheme::kiln);
    let fonts = world.get_resource::<bevy_ferracotta::editor::StudioFonts>().cloned().unwrap_or_default();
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
        if let Some(drop) = landing {
            landing::spawn(world, root, drop);
        }
        for (i, b) in tiles.iter().enumerate() {
            use Style::*;
            let hot = hover == Some(i);
            let raised = matches!(b.style, Panel | CardRow | Round);
            let flat = matches!(b.style, Caption | Hint);
            let edge = if b.lit || (hot && b.style != Item) {
                p.accent
            } else if raised || hot {
                p.rim
            } else {
                p.border
            };
            let (from, to) = if b.lit {
                (p.active, p.hover)
            } else if hot {
                (p.hover, p.button)
            } else if raised {
                (p.panel, p.ink)
            } else {
                (p.button, p.recess)
            };
            let color = rgb(if b.lit || hot {
                p.highlight
            } else if b.style == Hint {
                p.muted
            } else {
                p.text
            });
            let radius = match b.style {
                Round => 24.,
                Panel | CardRow => 16.,
                _ => 7.,
            };
            let mut entity = world.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: px(b.rect.min.x),
                    top: px(b.rect.min.y),
                    width: px(b.rect.width()),
                    height: px(b.rect.height()),
                    border: UiRect::all(px(1.)),
                    border_radius: BorderRadius::all(px(radius * scale)),
                    flex_direction: if b.style == Item { FlexDirection::Column } else { FlexDirection::Row },
                    column_gap: px(7. * scale),
                    row_gap: px(2. * scale),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::Center,
                    ..default()
                },
                ChildOf(root),
                Pickable::IGNORE,
            ));
            if !flat && (raised || b.style == Item || hot || b.lit) {
                entity.insert((
                    BorderColor::all(rgb(edge)),
                    BackgroundGradient::from(LinearGradient::new(
                        LinearGradient::TO_BOTTOM,
                        vec![ColorStop::new(rgb(from), percent(0)), ColorStop::new(rgb(to), percent(100))],
                    )),
                ));
            }
            if b.lit && !flat {
                entity.insert(BoxShadow::new(
                    rgb(p.accent).with_alpha(f32::from(p.glow) / 255.),
                    px(0),
                    px(0),
                    px(1.5 * scale),
                    px(11. * scale),
                ));
            } else if raised {
                entity.insert(BoxShadow::new(
                    Color::srgba(0., 0., 0., 0.53),
                    px(0),
                    px(4. * scale),
                    px(0),
                    px(10. * scale),
                ));
            }
            let node = entity.id();
            if b.action == Some(Action::Tool(Tool::Grow(0))) {
                d.spawn_mixed(world, node, scale);
            } else if !b.icon.is_empty() {
                let model = single_portrait(b.action);
                let handle = if let Some(kind) = model {
                    &d.portraits[kind]
                } else {
                    d.icons
                        .entry(b.icon)
                        .or_insert_with(|| world.resource_mut::<Assets<Image>>().add(icons::image(b.icon)))
                };
                let h = scale
                    * match b.style {
                        Item if model.is_some() => PORTRAIT_SIZE.y,
                        Item => 33.,
                        Round if b.label.is_empty() => 23.,
                        Button => 19.,
                        _ => 21.,
                    };
                let flip_x = matches!(b.action,Some(Action::Turn(d))if d<0.);
                world.spawn((
                    Node {
                        width: px(if model.is_some() { PORTRAIT_SIZE.x * scale } else { h }),
                        height: px(h),
                        ..default()
                    },
                    ImageNode {
                        color: if model.is_some() { Color::WHITE } else { color },
                        flip_x,
                        ..ImageNode::new(handle.clone())
                    },
                    Pickable::IGNORE,
                    ChildOf(node),
                ));
            }
            if !b.label.is_empty() {
                let font = if matches!(b.style, Hint | Caption) { fonts.regular.clone() } else { fonts.bold.clone() };
                let fs = scale
                    * match b.style {
                        Hint if b.label.len() > 43 => 12.,
                        Item => 13.,
                        _ => 14.,
                    };
                world.spawn((
                    Text::new(b.label.clone()),
                    TextColor(color),
                    TextFont::from(font).with_font_size(fs),
                    TextLayout::justify(Justify::Center),
                    ChildOf(node),
                    Pickable::IGNORE,
                ));
            }
        }
    }
    d.landing = landing;
    d.dock_top = dock_top;
    d.tiles = tiles;
    d.hover = hover;
    world.insert_resource(d);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hovering(t: &Tray, size: Vec2, action: Action) -> String {
        let tiles = layout(t, size);
        let tile = tiles.iter().find(|b| b.action == Some(action)).unwrap();
        let h = tiles.iter().find(|b| b.style == Style::Hint).unwrap();
        assert!(h.rect.min.cmpge(Vec2::ZERO).all() && h.rect.max.cmple(size).all());
        hover_hint(t, tile).unwrap()
    }

    #[test]
    fn browsing_keeps_the_building_until_another_card_is_chosen() {
        for size in [Vec2::new(540., 360.), Vec2::new(640., 360.), Vec2::new(1920., 1080.)] {
            let mut t = Tray { open: true, ..default() };
            let studio = Action::Tool(Tool::Build(3));
            assert_eq!(
                hovering(&t, size, studio),
                "Pavilion selected / Click for Studio\nPlace a Studio to shape clay balls"
            );
            t.act(studio);
            assert!(hovering(&t, size, studio).starts_with("Studio selected\nClick ground to place"));
            t.act(Action::Page);
            assert_eq!(hovering(&t, size, Action::Page), "Studio selected / Next page");
            assert_eq!(hovering(&t, size, Action::Previous), "Studio selected / Previous page");
            let swing = Action::Tool(Tool::Build(6));
            assert_eq!(hovering(&t, size, swing), "Studio selected / Click for Swing\nRoll a ball into the swing.");
            assert!(hint(&t).starts_with("Studio selected\n"));
            t.act(swing);
            assert!(hovering(&t, size, swing).starts_with("Swing selected\n"));
            t.picked = Some(42);
            t.act(Action::Previous);
            assert!(hovering(&t, size, studio).starts_with("Moving Swing / Click for Studio"));
            assert!(hint(&t).starts_with("Moving Swing\nClick ground to set"));
            t.status = "Overlaps another structure".into();
            assert_eq!(hint(&t), t.status);
        }
    }

    #[test]
    fn hovering_a_card_distinguishes_the_selected_tool_and_preserves_its_target() {
        let size = Vec2::new(540., 360.);
        let mut t = Tray { open: true, ..default() };
        t.act(Action::Tool(Tool::Remove));
        assert_eq!(
            hovering(&t, size, Action::Tool(Tool::Build(0))),
            "Remove selected / Click for Pavilion\nShelter with a warm hearth."
        );
        t.act(Action::Tab(Tab::Grow));
        let maple = Action::Tool(Tool::Grow(3));
        assert_eq!(hovering(&t, size, maple), "Mixed selected\nClick to select Autumn maple");
        t.act(maple);
        t.act(Action::Erase);
        t.act(Action::Page);
        assert_eq!(hovering(&t, size, Action::Previous), "Uproot Autumn maple / Previous page");
        t.act(Action::Tab(Tab::Sculpt));
        t.act(Action::Page);
        assert_eq!(hovering(&t, size, Action::Page), "Raise selected / Next page");
        t.act(Action::Tab(Tab::Paths));
        t.act(Action::Tool(Tool::Brush(Brush::Restore)));
        assert!(
            hovering(&t, size, Action::Tool(Tool::Brush(Brush::Stone))).starts_with("Erase selected / Click for Stone")
        );
    }

    #[test]
    fn unchanged_paths_report_only_after_the_last_segment_and_survive_shift_release() {
        for (shift, reason) in [(true, "No path here"), (false, "Path already here")] {
            let mut app = input_tests::path_app(86., true);
            let mut t = app.world_mut().resource_mut::<Tray>();
            t.alternate = shift;
            t.down = true;
            let guide = hint(&t);
            t.rejected(reason);
            assert_eq!(hint(&t), guide);
            t.down = false;
            t.release = Some(Vec3::X);
            assert_eq!(hint(&t), guide);
            t.release = None;
            assert_eq!(hint(&t), reason);
            app.update();
            let t = app.world().resource::<Tray>();
            assert!(!t.alternate);
            assert_eq!(hint(t), reason);
        }
    }

    #[test]
    fn switching_brush_tabs_keeps_the_same_width_on_the_dial() {
        let mut tray = Tray { open: true, ..default() };
        for (step, width) in [(0., "2.8 m"), (1., "3.8 m"), (-100., "1.5 m"), (100., "48.0 m")] {
            tray.act(Action::Tab(Tab::Paths));
            tray.act(Action::Radius(step));
            for tab in [Tab::Paths, Tab::Grow, Tab::Sculpt] {
                tray.act(Action::Tab(tab));
                for size in [Vec2::new(640., 360.), Vec2::new(1920., 1080.)] {
                    let tiles = layout(&tray, size);
                    assert!(tiles.iter().any(|tile| tile.label == width));
                    assert_eq!(tiles.iter().filter(|tile| tile.tip == WIDTH_TIP).count(), 2);
                }
            }
            // Broaden or shrink a terrain stroke, then resume the same path.
            tray.act(Action::Radius(if step > 0. { -1. } else { 1. }));
            tray.act(Action::Tab(Tab::Paths));
            assert!(layout(&tray, Vec2::new(1280., 720.)).iter().any(|tile| tile.label == width));
        }
    }

    #[test]
    fn paths_show_the_full_swath_and_distinguish_erasing_from_resetting() {
        let mut t = Tray { open: true, ..default() };
        t.act(Action::Tab(Tab::Paths));
        for size in [Vec2::new(640., 360.), Vec2::new(1920., 1080.)] {
            let tiles = layout(&t, size);
            assert!(tiles.iter().any(|b| b.label == "2.8 m"));
            assert!(tiles.iter().any(|b| b.label == "Width"));
            assert!(tiles.iter().any(|b| b.label == "Erase" && b.tip.contains("only the path")));
            assert!(!tiles.iter().any(|b| matches!(b.action, Some(Action::Power(_) | Action::Soft))));
            assert!(tiles.iter().any(|b| b.action == Some(Action::Grid)));
        }
        assert!(hint(&t).contains("Shift erases paths"));
        t.act(Action::Tool(Tool::Brush(Brush::Restore)));
        assert!(hint(&t).contains("Slopes and water stay"));
        t.act(Action::Tab(Tab::Sculpt));
        t.act(Action::Tool(Tool::Brush(Brush::Restore)));
        assert!(hint(&t).contains("ground, paths and water"));
    }

    #[test]
    fn sculpt_hints_show_the_active_effect_and_the_other_shift_state() {
        use Brush::*;
        let mut t = Tray { open: true, tab: Tab::Sculpt, clay: 12.5, ..default() };
        for (selected, shifted, effect, held_effect) in [
            (Raise, Lower, "raise the ground", "lower the ground"),
            (Lower, Raise, "lower the ground", "raise the ground"),
            (Scoop, Pour, "digs up clay", "raises ground"),
            (Pour, Scoop, "raises ground", "digs up clay"),
            (Water, Drain, "add water", "clears water and springs"),
            (Spring, Drain, "keeps adding water", "clears water and springs"),
            (Drain, Water, "clears water and springs", "add water"),
        ] {
            t.tool = Tool::Brush(selected);
            for (held, action, key, other) in
                [(false, effect, "Shift", shifted), (true, held_effect, "Release Shift", selected)]
            {
                t.alternate = held;
                for size in [Vec2::new(540., 360.), Vec2::new(1920., 1080.)] {
                    let h = layout(&t, size).into_iter().find(|b| b.style == Style::Hint).unwrap();
                    assert!(h.rect.min.cmpge(Vec2::ZERO).all() && h.rect.max.cmple(size).all());
                    let (first, second) = h.label.split_once('\n').unwrap();
                    assert!(first.contains(action), "{}", h.label);
                    assert_eq!(second, format!("{key} for {}", brush(other).0));
                    if matches!(selected, Scoop | Pour) {
                        assert!(first.contains("12.5 m³ held"));
                    }
                }
            }
        }
    }

    #[test]
    fn pour_distinguishes_empty_from_a_small_load_even_when_shifted() {
        let mut t = Tray { open: true, tab: Tab::Sculpt, tool: Tool::Brush(Brush::Pour), ..default() };
        assert_eq!(hint(&t), "Pour needs clay.\nShift for Scoop");
        t.tool = Tool::Brush(Brush::Scoop);
        t.alternate = true;
        assert_eq!(hint(&t), "Pour needs clay.\nRelease Shift for Scoop");
        t.clay = 0.01;
        assert!(hint(&t).contains("Pour raises ground / <0.1 m³ held"));
    }

    #[test]
    fn shift_keeps_single_action_hints_and_only_restore_advertises_reset() {
        let mut t = Tray { open: true, tab: Tab::Sculpt, ..default() };
        for b in [Brush::Level, Brush::Smooth, Brush::Terrace, Brush::Ramp, Brush::Restore] {
            t.tool = Tool::Brush(b);
            t.alternate = false;
            let text = hint(&t);
            t.alternate = true;
            assert_eq!(hint(&t), text);
            assert!(!text.contains("Shift"));
            assert_eq!(text.contains("Reset"), b == Brush::Restore);
        }
    }

    #[test]
    fn ramp_displays_its_span_in_place_of_the_paint_strength() {
        let tray = Tray {
            open: true,
            tab: Tab::Sculpt,
            tool: Tool::Brush(Brush::Ramp),
            ramp: Some(Vec3::ZERO),
            pointer: Some(Vec3::new(6., 1.2, 0.)),
            ..default()
        };
        for size in [Vec2::new(640., 360.), Vec2::new(1920., 1080.)] {
            let controls = layout(&tray, size);
            assert!(controls.iter().any(|b| b.label == "Span 6.0 m"));
            assert!(controls.iter().all(|b| !matches!(b.action, Some(Action::Power(_)))));
        }

        let grade = hint(&tray);
        assert!(grade.starts_with("Up 1.2 m"));
        assert_eq!(hint(&Tray { alternate: true, ..tray }), grade);
    }

    #[test]
    fn mixed_groups_distinct_cached_portraits_in_one_scaled_frame() {
        let mut world = World::new();
        let mut images = Assets::<Image>::default();
        let mut display = Display::default();
        for (kind, ..) in MIXED {
            assert!(FLORA.contains(&kind), "uncached portrait {kind}");
            display.portraits.insert(kind, images.add(Image::default()));
        }
        assert_eq!(display.portraits.len(), 3);
        for scale in [1., factor(Vec2::new(540., 360.))] {
            let card = world.spawn_empty().id();
            display.spawn_mixed(&mut world, card, scale);
            let children = world.get::<Children>(card).unwrap();
            assert_eq!(children.len(), 1);
            let frame = children[0];
            let node = world.get::<Node>(frame).unwrap();
            assert_eq!((node.width, node.height), (Val::Px(95. * scale), Val::Px(76. * scale)));
            let layers = world.get::<Children>(frame).unwrap();
            assert_eq!(layers.len(), MIXED.len());
            for (i, (kind, ..)) in MIXED.into_iter().enumerate() {
                let entity = layers[i];
                assert_eq!(world.get::<ImageNode>(entity).unwrap().image, display.portraits[kind]);
                let pick = world.get::<Pickable>(entity).unwrap();
                assert!(!pick.is_hoverable && !pick.should_block_lower);
            }
        }
    }

    #[test]
    fn grow_explains_planting_and_speed_before_tending() {
        let mut t = Tray { open: true, tab: Tab::Grow, ..default() };
        for i in 0..=FLORA.len() {
            t.tool = Tool::Grow(i);
            let kind = if i == 0 { "mixed" } else { FLORA[i - 1] };
            let text = hint(&t);
            assert!(text.contains("Click to plant") && text.contains("Hold to speed growth"));
            assert!(text.contains("Shift to uproot") && text.contains(&name(kind)));
            assert_eq!(text.contains("in water"), matches!(kind, "marsh_reeds" | "lotus_pad_bloom"));
            assert_eq!(text.lines().count(), 2);
        }
        t.tool = Tool::Grow(0);
        t.alternate = true;
        assert_eq!(hint(&t), "Uproot all plants   /   Drag to remove");
    }

    #[test]
    fn grow_drop_cue_uses_the_existing_hint_at_both_widths() {
        let mut t = Tray { open: true, tab: Tab::Grow, tool: Tool::Grow(0), down: true, ..default() };
        t.tending = Some(Tending {
            planted: 128,
            plants: vec![1],
            dropped: Some(Landing {
                plant: 1,
                id: WorldEntityId(2),
                variety: FoodVariety::HearthAcorn,
                at: Vec3f::ZERO,
            }),
            percent: 100,
            ..default()
        });
        for size in [Vec2::new(1920., 1080.), Vec2::new(540., 360.)] {
            let tiles = layout(&t, size);
            let h = tiles.iter().find(|b| b.style == Style::Hint).unwrap();
            let maple = tiles.iter().find(|b| b.action == Some(Action::Tool(Tool::Grow(3)))).unwrap();
            assert!(hover_hint(&t, maple).is_none());
            assert_eq!(h.label, "Acorn dropped / Release");
            assert!(h.lit);
            assert!(h.rect.min.cmpge(Vec2::ZERO).all() && h.rect.max.cmple(size).all());
        }
    }

    #[test]
    fn shaper_button_matches_the_active_binding_and_hides_an_empty_shortcut() {
        let size = Vec2::new(1280., 720.);
        for (key, label) in [("F9", "Shaper    F9"), ("NumEnter", "Shaper    NumEnter"), ("Unbound", "Shaper")] {
            let t = Tray { toggle_key: key, ..Default::default() };
            let menu = layout(&t, size);
            assert_eq!(menu[0].label, label);
            assert_eq!(menu[0].action, Some(Action::Toggle));
            assert!(menu[0].rect.width() >= 126.);
        }
    }

    #[test]
    fn browsing_shows_what_to_do_with_a_finished_build_or_a_ripe_plant() {
        let size = Vec2::new(540., 360.);
        let mut t = Tray { open: true, ..default() };
        for (kind, hint) in [
            ("wind_chime_arch", "Roll a ball"),
            ("camp_lantern", "dusk"),
            ("woven_nest_bed", "clay ball"),
            ("wooden_bridge", "crossing"),
        ] {
            let i = STRUCTURES.iter().position(|&k| k == kind).unwrap();
            t.page = i / 6;
            let text = hovering(&t, size, Action::Tool(Tool::Build(i)));
            assert!(text.starts_with("Pavilion selected") && text.contains(hint), "{text}");
            if kind == "wooden_bridge" {
                assert!(text.contains("both ends on land"));
            }
        }
        t.act(Action::Tab(Tab::Grow));
        for (kind, hint) in [
            ("honey_melon_vine", "honey melons"),
            ("meadow_seed_grass", "meadow seeds"),
            ("lotus_pad_bloom", "water for lotus bulbs"),
        ] {
            let i = 1 + FLORA.iter().position(|&k| k == kind).unwrap();
            t.page = i / 6;
            assert!(hovering(&t, size, Action::Tool(Tool::Grow(i))).contains(hint));
        }
    }

    #[test]
    fn menu_names_and_icons_match_each_tool() {
        let mut t = Tray::default();
        t.act(Action::Toggle);
        assert_eq!(name("egg_incubator_cradle"), "Kiln");
        assert_eq!(name("studio"), "Studio");
        assert_eq!(brush(Brush::Soil).0, "Brick");
        for tab in [Tab::Build, Tab::Paths, Tab::Sculpt, Tab::Grow] {
            t.act(Action::Tab(tab));
            t.act(Action::Previous);
            assert_eq!(t.page, pages(tab) - 1);
            for _ in 0..pages(tab) {
                let list = layout(&t, Vec2::new(1024., 720.));
                for b in list.iter().filter(|b| !b.icon.is_empty()) {
                    if b.action == Some(Action::Tool(Tool::Grow(0))) {
                        assert_eq!(b.label, "Mixed");
                        assert!(single_portrait(b.action).is_none());
                        assert!(b.tip.contains("random"));
                        continue;
                    }
                    if let Some(kind) = single_portrait(b.action) {
                        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                            .join(format!("assets/care/shaper/{kind}.png"));
                        assert!(path.is_file(), "{}", path.display());
                        continue;
                    }
                    let img = icons::image(b.icon);
                    assert!(img.data.unwrap().as_chunks::<4>().0.iter().any(|c| c[3] > 0), "{}", b.icon);
                }
                t.act(Action::Page);
            }
        }
    }
}
