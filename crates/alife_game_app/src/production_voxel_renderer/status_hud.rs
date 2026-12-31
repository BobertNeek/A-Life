//! Selected Hearthling readout, sanctuary controls, and evidence-backed alerts.
use super::{
    hud_skin as skin,
    ui_kit::{
        paint_surface, set_a11y_desc, set_a11y_disabled, set_a11y_hidden, set_a11y_label, set_a11y_toggled,
        set_image_if_changed, set_inherited_vis, set_shown, set_text_if_changed, set_width_pct_if_changed, spawn_child,
        UiPointer,
    },
    *,
};
use crate::player_settings::{BindableKey, GameAction as GA};
use accesskit::{Action as AccessibleAction, Role};
use alife_world::HeadlessWorld;
use bevy::{
    a11y::{AccessibilityNode, ActionRequest},
    ecs::message::MessageCursor,
    prelude::*,
    ui::{BorderColor, FocusPolicy, UiRect},
};

const DAY_TICKS: u64 = 19_200;
const PORTRAIT_FOV: f32 = 32_f32.to_radians();
const CARD_WIDTH: f32 = 262.0;
const CARD_HEIGHT: f32 = 166.0;
const BIO_WIDTH: f32 = 268.0;
const BIO_HEIGHT: f32 = 198.0;
const BIO_HINT: &str = "0–1  Hover: ID";
const URGENT: f32 = 0.8;

mod guide;
mod locator;
#[cfg(feature = "production-voxel-frontend")]
mod portrait;
#[cfg(feature = "production-voxel-frontend")]
pub(super) use portrait::PortraitRigs;
#[cfg(feature = "production-voxel-frontend")]
pub(super) mod workshop;
#[cfg(feature = "production-voxel-frontend")]
pub(super) use workshop::show_studio_ball;

#[derive(Clone, Copy, Debug, Component, PartialEq, Eq)]
pub(super) enum Quantity {
    Hunger,
    Energy,
    Warmth,
    Health,
    Mood,
}
const QUANTITIES: [Quantity; 5] =
    [Quantity::Hunger, Quantity::Energy, Quantity::Warmth, Quantity::Health, Quantity::Mood];

impl Quantity {
    const fn label(self) -> &'static str {
        ["Hunger", "Energy", "Warmth", "Health", "Mood"][self as usize]
    }
    const fn meter_label(self) -> &'static str {
        if matches!(self, Self::Hunger) {
            "Fullness"
        } else {
            self.label()
        }
    }
    fn value(self, row: &WorldOrganismPresentationRow) -> Option<f32> {
        let m = normalized(match self {
            Self::Hunger => row.biochemistry.homeostasis.drives.hunger,
            Self::Energy => row.body.energy,
            Self::Health => row.body.health,
            Self::Warmth => row.island_vitals?.warmth,
            Self::Mood => row.island_vitals?.mood,
        })?;
        Some(if self == Self::Hunger { 1.0 - m } else { m })
    }
    fn fill(fullness: f32) -> Color {
        match 1.0 - fullness {
            v if v >= 0.8 => skin::CORAL,
            v if v >= 0.65 => skin::AMBER,
            _ => skin::SAGE,
        }
    }
}

fn normalized(v: f32) -> Option<f32> {
    (v.is_finite() && (0.0..=1.0).contains(&v)).then_some(v)
}

pub(super) fn urgent_need(row: &WorldOrganismPresentationRow) -> Option<(Quantity, f32)> {
    if !valid_row(row.world_entity_id, row.organism_id, row) {
        return None;
    }
    let pain = normalized(row.biochemistry.homeostasis.drives.pain).unwrap_or(0.0);
    [Quantity::Hunger, Quantity::Warmth, Quantity::Health]
        .into_iter()
        .filter_map(|need| {
            let def = need.value(row).map_or(0.0, |f| 1.0 - f);
            let sev = if need == Quantity::Health { def.max(pain) } else { def };
            (sev >= URGENT).then_some((need, sev))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

pub(super) fn valid_row(stable_id: WorldEntityId, organism_id: OrganismId, row: &WorldOrganismPresentationRow) -> bool {
    stable_id.is_valid()
        && organism_id.is_valid()
        && row.world_entity_id == stable_id
        && row.organism_id == organism_id
        && row.object.id == stable_id
        && row.object.kind == WorldObjectKind::Agent
        && row.object.organism_id == Some(organism_id)
        && !row.object.consumed
        && row.lifecycle.is_alive()
}

macro_rules! markers { ($($name:ident),+ $(,)?) => { $(#[derive(Component)] struct $name;)+ }; }
markers!(
    Card,
    Strip,
    Alert,
    Day,
    Daylight,
    WeatherGlyph,
    WeatherBadge,
    WeatherTip,
    PhaseTip,
    PauseLabel,
    PauseIcon,
    Stage,
    Age,
    SleepBadge,
    NameText,
    AlertName,
    AlertTip,
    AlertTipPanel,
    Portrait,
    AlertIcon,
    BioLensDrawer,
    BioLensHeader,
    BioLensMaturity,
    BioLensPlasticity,
    BioLensDetail,
);
#[derive(Component)]
pub(super) struct PortraitCamera(Option<Entity>);
#[derive(Component)]
pub(crate) struct RenameButton;
#[derive(Component)]
struct PlaybackTip(Control);
#[derive(Component)]
struct Fill(Quantity);
#[derive(Component)]
struct Unknown(Quantity);
#[derive(Component)]
struct Meter(Quantity);
#[derive(Component)]
struct BioLensCell(BioChannel);
#[derive(Component)]
struct BioLensFill(BioChannel);
#[derive(Component)]
struct BioLensValue(BioChannel);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BioChannel {
    Pain,
    Fear,
    Repro,
    Hunger,
    Fatigue,
    Curiosity,
    Lonely,
    Boredom,
    Atp,
    Adrenaline,
    Cortisol,
    Dopamine,
    Oxytocin,
    Serotonin,
    Temp,
}
// n266 is inactive; keep longer labels on the left and temperature stress on the last row.
const BIO_CHANNELS: [BioChannel; 15] = [
    BioChannel::Pain,
    BioChannel::Fear,
    BioChannel::Repro,
    BioChannel::Hunger,
    BioChannel::Fatigue,
    BioChannel::Curiosity,
    BioChannel::Lonely,
    BioChannel::Boredom,
    BioChannel::Atp,
    BioChannel::Adrenaline,
    BioChannel::Cortisol,
    BioChannel::Dopamine,
    BioChannel::Oxytocin,
    BioChannel::Serotonin,
    BioChannel::Temp,
];

impl BioChannel {
    const fn label(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Pain => ("Pain", "n257", "Drive"),
            Self::Fear => ("Fear", "n260", "Drive"),
            Self::Temp => ("Temperature stress", "n258", "Stress"),
            Self::Hunger => ("Hunger", "n256", "Drive"),
            Self::Fatigue => ("Fatigue", "n259", "Drive"),
            Self::Repro => ("Mating drive", "n264", "Drive"),
            Self::Lonely => ("Loneliness", "n261", "Drive"),
            Self::Curiosity => ("Curiosity", "n262", "Drive"),
            Self::Boredom => ("Boredom", "n265", "Drive"),
            Self::Atp => ("Brain fuel (ATP)", "n263", "Fuel"),
            Self::Adrenaline => ("Adrenaline", "n267", "Hormone"),
            Self::Cortisol => ("Cortisol", "n268", "Hormone"),
            Self::Dopamine => ("Dopamine", "n269", "Hormone"),
            Self::Oxytocin => ("Oxytocin", "n270", "Hormone"),
            Self::Serotonin => ("Serotonin", "n271", "Hormone"),
        }
    }
    fn reading(self, value: Option<f32>) -> String {
        match value {
            Some(0.0) => "0.00".to_owned(),
            Some(v) => format!("{v:.2}"),
            None => "N/A".to_owned(),
        }
    }
    fn value(self, row: &WorldOrganismPresentationRow) -> Option<f32> {
        let (d, h) = (&row.biochemistry.homeostasis.drives, &row.biochemistry.homeostasis.hormones);
        normalized(match self {
            Self::Pain => d.pain,
            Self::Fear => d.fear,
            Self::Temp => d.temperature_stress,
            Self::Hunger => d.hunger,
            Self::Fatigue => d.fatigue,
            Self::Repro => d.reproductive_drive,
            Self::Lonely => d.loneliness,
            Self::Curiosity => d.curiosity,
            Self::Boredom => d.extension[0],
            Self::Atp => d.brain_atp,
            Self::Adrenaline => h.adrenaline,
            Self::Cortisol => h.cortisol,
            Self::Dopamine => h.dopamine,
            Self::Oxytocin => h.oxytocin,
            Self::Serotonin => h.serotonin,
        })
    }
    fn band_color(self, v: f32) -> Color {
        match self {
            Self::Atp => {
                if v < 0.15 {
                    skin::CORAL
                } else if v < 0.35 {
                    skin::AMBER
                } else {
                    skin::SAGE
                }
            }
            Self::Dopamine | Self::Oxytocin | Self::Serotonin => {
                if v >= 0.55 {
                    skin::SAGE
                } else if v >= 0.25 {
                    skin::AMBER
                } else {
                    skin::SEAM
                }
            }
            _ => {
                if v >= 0.80 {
                    skin::CORAL
                } else if v >= 0.55 {
                    skin::AMBER
                } else if v >= 0.25 {
                    skin::BRONZE
                } else {
                    skin::SAGE
                }
            }
        }
    }
}

struct BioLensSnapshot {
    header: String,
    maturity: String,
    period: String,
    description: String,
    values: [Option<f32>; BIO_CHANNELS.len()],
}
impl BioLensSnapshot {
    fn new(row: &WorldOrganismPresentationRow) -> Self {
        let header = format!("Bio-Lens {}", super::ui_kit::tier_badge(row.genome.foundation.brain_class_id));
        let dev = row.biochemistry.development;
        let maturity = format!("Development {:.0}%", dev.maturation.clamp(0.0, 1.0) * 100.0);
        let (period, bias) = if dev.critical_period_active {
            (format!("Critical period {:+.2}", dev.critical_period_plasticity_bias), " plasticity bias")
        } else {
            ("No critical period".to_owned(), "")
        };
        let description = format!("{header}. {maturity}. {period}{bias}.");
        Self { header, maturity, period, description, values: BIO_CHANNELS.map(|ch| ch.value(row)) }
    }
}

#[derive(Clone, Copy, Debug, Component, PartialEq, Eq)]
pub(crate) enum Control {
    Find,
    Follow,
    Talk,
    Family,
    Next,
    BioLens,
    Urgent,
    Pause,
    Speed(crate::ProductionRunMode),
    Map,
    Garden,
    Photos,
    Help,
    Guide(guide::Page),
    GuideUp,
    GuideDown,
    FindGift,
    FindOffer(WorldEntityId),
    FindListener(WorldEntityId, OrganismId, u64),
    FindRecipient(WorldEntityId, WorldEntityId, OrganismId),
    FindAwake(WorldEntityId, OrganismId, u64),
    #[cfg(feature = "production-voxel-frontend")]
    FindStation(workshop::Station),
    #[cfg(feature = "production-voxel-frontend")]
    FindDraft,
    #[cfg(feature = "production-voxel-frontend")]
    NextDraft,
    #[cfg(feature = "production-voxel-frontend")]
    FindKiln(Entity),
    CloseGuide,
    Menu,
}

#[derive(Default, Resource)]
pub(crate) struct HudInput {
    pub(crate) action: Option<Control>,
    pub(super) pointer: bool,
    pub(super) urgent: Option<WorldEntityId>,
    pub(super) bio_lens_open: bool,
    pub(super) held: bool,
    #[cfg(feature = "production-voxel-frontend")]
    kiln_press: bool,
    pub(super) deferred_panel: Option<Control>,
    page: guide::Page,
    reader: MessageCursor<ActionRequest>,
}

#[derive(Resource)]
struct Icons(BTreeMap<&'static str, Handle<Image>>);

#[derive(Resource, Default, PartialEq)]
struct HudSyncCache {
    day_num: u64,
    phase: &'static str,
    weather: &'static str,
    card_desc: String,
    alert_key: Option<AlertKey>,
    shortcut_sig: [&'static str; 12],
    playback: Option<(bool, [Option<BindableKey>; PLAYBACK.len()])>,
}

#[derive(PartialEq)]
struct AlertKey {
    id: WorldEntityId,
    organism: OrganismId,
    tracking: alife_world::PhysicalTrackingKey,
    name: String,
    need: Quantity,
    reason: &'static str,
    asleep: bool,
    pavilion: bool,
    basket: bool,
    dock_hidden: bool,
    paused: bool,
    hints: bool,
}

fn health_reason(row: &WorldOrganismPresentationRow) -> &'static str {
    let pain = normalized(row.biochemistry.homeostasis.drives.pain).is_some_and(|p| p >= URGENT);
    let low = Quantity::Health.value(row).is_some_and(|h| 1.0 - h >= URGENT);
    match (low, pain) {
        (true, true) => "Low health and high pain",
        (false, true) => "High pain",
        (true, false) => "Low health",
        _ => "",
    }
}

fn built_pavilion(village: &alife_world::Village) -> bool {
    village.pieces.iter().any(|(id, p)| p.kind == "hearth_pavilion" && !village.forming.contains_key(id))
}

fn most_urgent<'a>(
    frame: &'a LiveBrainPresentationFrame,
    live: Option<&HeadlessWorld>,
) -> Option<(&'a WorldOrganismPresentationRow, String, Quantity)> {
    frame
        .organisms()
        .filter_map(|row| {
            let (need, severity) = urgent_need(row)?;
            let id = row.world_entity_id;
            if frame.object(id) != Some(&row.object)
                || live.is_some_and(|w| {
                    w.tick() != frame.authoritative_world_tick
                        || w.entity(id).is_none_or(|o| o.tracking_key != row.object.tracking_key)
                })
            {
                return None;
            }
            Some((row, selected_name(live, id, row.organism_id, Some(row))?, need, severity))
        })
        .max_by(|a, b| a.3.total_cmp(&b.3).then_with(|| b.0.world_entity_id.raw().cmp(&a.0.world_entity_id.raw())))
        .map(|(row, name, need, _)| (row, name, need))
}

impl AlertKey {
    fn guidance(&self, food: &str, resume: &str) -> String {
        let mut text = String::new();
        if self.paused {
            text.push_str("Paused. Resume");
            append_binding(&mut text, resume);
            text.push_str(".\n");
        }
        if self.asleep {
            text.push_str("Asleep. ");
        }
        match self.need {
            Quantity::Hunger if self.dock_hidden && self.basket => {
                text.push_str("Show the care dock, then use the apple to place food nearby.")
            }
            Quantity::Hunger if !self.basket => {
                text.push_str("Place food nearby");
                append_binding(&mut text, food);
                text.push('.');
            }
            Quantity::Hunger => {
                text.push_str("Open the apple");
                append_binding(&mut text, food);
                text.push_str(" and choose food to place nearby.");
            }
            Quantity::Warmth | Quantity::Health if self.asleep => text.push_str(if self.need == Quantity::Warmth {
                "Check for dry shelter. Wait until awake to lead."
            } else {
                "Check for hazards and let them rest."
            }),
            Quantity::Warmth => text.push_str(if self.pavilion {
                "Hold the right mouse button to lead toward a pavilion hearth."
            } else {
                "Hold the right mouse button to lead to dry shelter."
            }),
            Quantity::Health => text.push_str("Check for hazards. Hold the right mouse button to lead away if needed."),
            _ => {}
        }
        text
    }
}

fn append_binding(text: &mut String, key: &str) {
    if key != "Unbound" {
        text.push_str(" (");
        text.push_str(key);
        text.push(')');
    }
}

const PLAYBACK: [(Control, GA, &str); 5] = {
    use crate::ProductionRunMode::*;
    [
        (Control::Pause, GA::PlayPause, "Pause"),
        (Control::Speed(OneX), GA::Speed1x, "1x"),
        (Control::Speed(TwoX), GA::Speed2x, "2x"),
        (Control::Speed(FourX), GA::Speed4x, "4x"),
        (Control::Speed(MaxSpeed), GA::SpeedMax, "Max"),
    ]
};

const EMBEDDED: &[(&str, &[u8])] = &[
    ("Hunger", include_bytes!("../../../../assets/ui/status_hud/hunger.png")),
    ("Energy", include_bytes!("../../../../assets/ui/status_hud/energy.png")),
    ("Health", include_bytes!("../../../../assets/ui/status_hud/familiarity.png")),
    ("Portrait", include_bytes!("../../../../assets/ui/kinship/cameo.png")),
    ("Talk", include_bytes!("../../../../assets/ui/care_dock/speech.png")),
    ("Family", include_bytes!("../../../../assets/ui/kinship/family.png")),
    ("Next", include_bytes!("../../../../assets/ui/kinship/next.png")),
    ("Pause", include_bytes!("../../../../assets/ui/status_hud/paused.png")),
    ("Resume", include_bytes!("../../../../assets/ui/status_hud/playing.png")),
    ("Garden", include_bytes!("../../../../assets/ui/orchard/sow.png")),
    ("Photos", include_bytes!("../../../../assets/ui/field_camera/shutter.png")),
];

fn set_text<M: Component>(world: &mut World, value: &str) {
    for mut text in world.query_filtered::<&mut Text, With<M>>().iter_mut(world) {
        set_text_if_changed(&mut text, value);
    }
}
fn set_icon<M: Component>(world: &mut World, img: &Handle<Image>, color: Option<Color>) {
    for mut icon in world.query_filtered::<&mut ImageNode, With<M>>().iter_mut(world) {
        set_image_if_changed(&mut icon, img);
        if let Some(c) = color.filter(|&c| icon.color != c) {
            icon.color = c;
        }
    }
}
fn set_desc<M: Component>(world: &mut World, desc: Option<&str>) {
    for mut acc in world.query_filtered::<&mut AccessibilityNode, With<M>>().iter_mut(world) {
        set_a11y_desc(&mut acc, desc);
    }
}
fn spawn_label(world: &mut World, parent: Entity, marker: impl Bundle, text: &str, size: f32) {
    world.spawn((marker, skin::text(text, size), TextLayout::no_wrap(), ChildOf(parent)));
}
fn spawn_fill<M: Component>(world: &mut World, track: Entity, marker: M, radius: f32) {
    spawn_child(
        world,
        track,
        (
            marker,
            Node {
                position_type: PositionType::Absolute,
                left: px(0),
                width: percent(0),
                height: percent(100),
                ..skin::border(0.0, radius)
            },
            BackgroundColor(skin::SAGE),
            skin::decoration(),
        ),
    );
}

fn root(world: &mut World, marker: impl Component, node: Node, role: Role, label: &str) -> Entity {
    world
        .spawn((
            marker,
            node,
            UiPointer::None,
            FocusPolicy::Block,
            skin::label(role, label),
            BorderColor::all(skin::BRONZE),
            BackgroundColor(skin::PANEL),
            skin::shadow(),
            GlobalZIndex(60),
        ))
        .id()
}

fn control(
    world: &mut World,
    parent: Entity,
    icons: &Icons,
    action: Control,
    (label, accessible): (&str, &str),
    width: f32,
    below: bool,
) -> Entity {
    let entity = spawn_child(
        world,
        parent,
        (
            action,
            skin::button(width, 26.0),
            UiPointer::None,
            FocusPolicy::Block,
            skin::label(Role::Button, accessible),
            BackgroundColor(skin::WELL),
            BorderColor::all(Color::NONE),
        ),
    );
    if let Some(image) = icons.0.get(label) {
        let icon = spawn_child(world, entity, skin::icon(image.clone(), 16.0));
        if action == Control::Pause {
            world.entity_mut(icon).insert(PauseIcon);
        }
    } else if label != "Urgent" {
        spawn_child(world, entity, skin::text(label, 13.0));
    }
    let tip = skin::tooltip(world, entity, if action == Control::Help { "Field guide" } else { label }, below);
    if matches!(action, Control::Pause | Control::Speed(_)) {
        world.entity_mut(tip).insert(PlaybackTip(action));
    }
    entity
}

fn divider(world: &mut World, parent: Entity) {
    spawn_child(
        world,
        parent,
        (Node { width: px(1), height: px(19), ..default() }, BackgroundColor(skin::SEAM), skin::decoration()),
    );
}

pub(super) fn spawn(world: &mut World) {
    world.init_resource::<HudInput>();
    world.init_resource::<HudSyncCache>();
    world.init_resource::<Assets<Image>>();
    let mut icons = Icons(EMBEDDED.iter().map(|&(n, b)| (n, care_dock::decode_png(world, b))).collect());
    icons.0.extend(super::parchment_glyphs::load(world));

    let top_row = world
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: px(12),
                right: px(12),
                top: px(12),
                flex_wrap: FlexWrap::Wrap,
                align_items: AlignItems::FlexStart,
                column_gap: px(8),
                row_gap: px(8),
                ..default()
            },
            FocusPolicy::Pass,
            Pickable::IGNORE,
        ))
        .id();

    let strip = root(
        world,
        Strip,
        Node {
            max_width: percent(100),
            min_height: px(40),
            flex_wrap: FlexWrap::Wrap,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            column_gap: px(2),
            row_gap: px(4),
            padding: UiRect::axes(px(8), px(4)),
            ..skin::border(2.0, 12.0)
        },
        Role::Toolbar,
        "Sanctuary",
    );
    world.entity_mut(strip).insert(ChildOf(top_row));
    spawn_label(world, strip, Day, "Day 1", 14.0);

    for (image, hint) in [("Sun", "Time"), ("Weather", "Weather")] {
        let is_weather = image == "Weather";
        let lbl = if is_weather { "Weather unknown" } else { hint };
        let badge = spawn_child(
            world,
            strip,
            (
                skin::button(25.0, 26.0),
                UiPointer::None,
                bevy::picking::Pickable { should_block_lower: false, ..default() },
                skin::label(Role::Image, lbl),
            ),
        );
        let glyph =
            ImageNode::new(icons.0[image].clone()).with_color(if is_weather { skin::SEAM } else { skin::BRONZE });
        let entity =
            spawn_child(world, badge, (glyph, Node { width: px(17), height: px(17), ..default() }, skin::decoration()));
        let tip = skin::tooltip(world, badge, lbl, true);
        if is_weather {
            world.entity_mut(entity).insert(WeatherGlyph);
            world.entity_mut(badge).insert(WeatherBadge);
            world.entity_mut(tip).insert(WeatherTip);
        } else {
            world.entity_mut(entity).insert(Daylight);
            world.entity_mut(tip).insert(PhaseTip);
        }
    }
    divider(world, strip);
    for (action, _, label) in PLAYBACK {
        let button = control(world, strip, &icons, action, (label, label), strip_width(action, false), true);
        if action == Control::Pause {
            world.get_mut::<Node>(button).unwrap().column_gap = px(4);
            spawn_label(world, button, PauseLabel, label, 13.0);
        }
    }
    divider(world, strip);
    for (act, lbl, acc) in [
        (Control::Map, "Map", "Island map. M."),
        (Control::Family, "Family", "Family tree. Y."),
        (Control::Garden, "Garden", "Garden survey. F6."),
        (Control::Photos, "Photos", "Open photo album. Take a photo with F5."),
        (Control::Help, "?", "Open or close the field guide. F1."),
        (Control::Menu, "Menu", "Open player menu. Escape."),
    ] {
        control(world, strip, &icons, act, (lbl, acc), 28.0, true);
    }

    // Selected Creature Card
    let card = root(
        world,
        Card,
        Node {
            position_type: PositionType::Absolute,
            bottom: px(12),
            left: px(12),
            width: px(CARD_WIDTH),
            height: px(CARD_HEIGHT),
            padding: UiRect::all(px(8)),
            row_gap: px(5),
            flex_direction: FlexDirection::Column,
            ..skin::border(2.0, 11.0)
        },
        Role::Group,
        "Selected creature",
    );
    let header = spawn_child(
        world,
        card,
        (
            skin::label(Role::Group, "Creature identity"),
            Node { height: px(38), align_items: AlignItems::Center, column_gap: px(5), ..default() },
        ),
    );
    let find = spawn_child(
        world,
        header,
        (
            Control::Find,
            skin::button(36., 36.),
            UiPointer::None,
            FocusPolicy::Block,
            skin::label(Role::Button, "Find selected creature. Home."),
            BackgroundColor(skin::WELL),
            BorderColor::all(skin::SEAM),
        ),
    );
    spawn_child(world, find, (Portrait, skin::icon(icons.0["Portrait"].clone(), 33.0)));
    skin::tooltip(world, find, "Find", false);
    let rename = spawn_child(
        world,
        header,
        (
            RenameButton,
            skin::label(Role::Button, "Rename selected creature. F2."),
            UiPointer::None,
            FocusPolicy::Block,
            Node { flex_grow: 1.0, min_width: px(0), height: px(36), align_items: AlignItems::Center, ..default() },
        ),
    );
    spawn_child(
        world,
        rename,
        (
            NameText,
            skin::text("", 15.0),
            TextLayout::no_wrap(),
            Node { max_width: percent(100), overflow: Overflow::clip_x(), ..default() },
        ),
    );
    skin::tooltip(world, rename, "Rename", false);
    let life = spawn_child(
        world,
        header,
        Node {
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::Center,
            flex_shrink: 0.0,
            row_gap: px(1),
            ..default()
        },
    );
    let stage = spawn_child(
        world,
        life,
        (
            Node { padding: UiRect::axes(px(6), px(2)), ..skin::border(1.0, 8.0) },
            BackgroundColor(skin::WELL),
            BorderColor::all(skin::SEAM),
        ),
    );
    spawn_label(world, stage, Stage, "—", 12.0);
    spawn_label(world, life, Age, "—", 12.0);

    for pair in QUANTITIES.chunks(2) {
        let row = spawn_child(
            world,
            card,
            (skin::label(Role::Group, "Creature needs"), Node { height: px(20), column_gap: px(8), ..default() }),
        );
        for &q in pair {
            let meter = spawn_child(
                world,
                row,
                (
                    Meter(q),
                    skin::label(Role::Meter, q.meter_label()),
                    UiPointer::None,
                    bevy::picking::Pickable { should_block_lower: false, ..default() },
                    Node { width: px(117), column_gap: px(4), align_items: AlignItems::Center, ..default() },
                ),
            );
            spawn_child(world, meter, skin::icon(icons.0[q.label()].clone(), 13.0));
            spawn_label(world, meter, (), q.meter_label(), 12.0);
            let track = spawn_child(
                world,
                meter,
                (
                    Node {
                        width: px(39),
                        height: px(8),
                        margin: UiRect::left(Val::Auto),
                        align_items: AlignItems::Center,
                        justify_content: JustifyContent::Center,
                        ..skin::border(1.0, 4.0)
                    },
                    BorderColor::all(skin::SEAM),
                    skin::decoration(),
                ),
            );
            spawn_fill(world, track, Fill(q), 3.0);
            spawn_child(world, track, (Unknown(q), skin::text("—", 9.0)));
            skin::tooltip(world, meter, q.meter_label(), false);
        }
        if pair == [Quantity::Mood] {
            let badge = spawn_child(
                world,
                row,
                (
                    SleepBadge,
                    Visibility::Hidden,
                    Node {
                        margin: UiRect::left(Val::Auto),
                        padding: UiRect::horizontal(px(8)),
                        align_items: AlignItems::Center,
                        column_gap: px(4),
                        ..skin::border(1.0, 8.0)
                    },
                    BackgroundColor(skin::WELL),
                    BorderColor::all(skin::SEAM),
                    skin::decoration(),
                ),
            );
            spawn_child(world, badge, skin::icon(icons.0["Moon"].clone(), 13.0));
            spawn_label(world, badge, (), "Asleep", 12.0);
        }
    }
    let footer = spawn_child(
        world,
        card,
        (
            skin::label(Role::Toolbar, "Creature controls"),
            Node {
                align_items: AlignItems::End,
                justify_content: JustifyContent::SpaceBetween,
                flex_grow: 1.0,
                border: UiRect::top(px(1)),
                ..default()
            },
            BorderColor::all(skin::SEAM),
        ),
    );
    for (act, lbl, acc) in [
        (Control::Follow, "Follow", "Follow selected creature. F."),
        (Control::Talk, "Talk", "Open speech composer. Enter."),
        (Control::Family, "Family", "Family tree. Y."),
        (Control::Next, "Next", "Next creature. Tab."),
        (Control::BioLens, "Bio", "Toggle Bio-Lens neurochemical drawer."),
    ] {
        let btn = control(world, footer, &icons, act, (lbl, acc), 42.0, false);
        world.entity_mut(btn).insert(BorderColor::all(skin::SEAM));
    }

    // Bio-Lens Drawer
    let bio_drawer = root(
        world,
        BioLensDrawer,
        Node {
            position_type: PositionType::Absolute,
            display: Display::None,
            bottom: px(12),
            left: px(CARD_WIDTH + 20.0),
            width: px(BIO_WIDTH),
            height: px(BIO_HEIGHT),
            padding: UiRect::all(px(4)),
            flex_direction: FlexDirection::Column,
            ..skin::border(2.0, 11.0)
        },
        Role::Group,
        "Bio-Lens · Drives, brain fuel and hormones",
    );
    world.entity_mut(bio_drawer).insert(Visibility::Hidden);
    let mut line = |h: i32| {
        spawn_child(
            world,
            bio_drawer,
            Node {
                height: px(h),
                padding: UiRect::horizontal(px(1)),
                column_gap: px(4),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceBetween,
                ..default()
            },
        )
    };
    let (heading, detail) = (line(18), line(16));
    spawn_label(world, heading, BioLensHeader, "", 13.0);
    spawn_label(world, heading, BioLensMaturity, "", 11.0);
    spawn_label(world, detail, BioLensPlasticity, "", 11.0);
    spawn_label(world, detail, BioLensDetail, BIO_HINT, 11.0);
    for pair in BIO_CHANNELS.chunks(2) {
        let row = spawn_child(
            world,
            bio_drawer,
            Node { flex_grow: 1., flex_basis: px(0), min_height: px(0), column_gap: px(6), ..default() },
        );
        for (&ch, width) in pair.iter().zip([146, 104]) {
            let (name, id, kind) = ch.label();
            let cell = spawn_child(
                world,
                row,
                (
                    BioLensCell(ch),
                    UiPointer::None,
                    FocusPolicy::Block,
                    skin::label(Role::Group, format!("{name} · {id} · {kind}")),
                    Node {
                        width: if pair.len() == 1 { percent(100) } else { px(width) },
                        column_gap: px(4),
                        padding: UiRect { left: px(1), right: px(1), bottom: px(4), ..default() },
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    BackgroundColor(Color::NONE),
                ),
            );
            spawn_label(world, cell, (), name, 11.0);
            let track = spawn_child(
                world,
                cell,
                (
                    Node {
                        position_type: PositionType::Absolute,
                        left: px(0),
                        bottom: px(1),
                        width: percent(100),
                        height: px(3),
                        ..skin::border(0.0, 2.0)
                    },
                    BackgroundColor(skin::WELL),
                    skin::decoration(),
                ),
            );
            spawn_fill(world, track, BioLensFill(ch), 2.0);
            spawn_label(world, cell, BioLensValue(ch), "—", 11.0);
        }
    }

    // Urgent Alert Pill
    let alert = root(
        world,
        Alert,
        Node {
            height: px(38),
            max_width: px(180),
            padding: UiRect::axes(px(8), px(4)),
            column_gap: px(6),
            align_items: AlignItems::Center,
            ..skin::border(2.0, 10.0)
        },
        Role::Button,
        "Urgent creature",
    );
    world.entity_mut(alert).insert((
        ChildOf(top_row),
        Control::Urgent,
        Visibility::Hidden,
        BorderColor::all(skin::CORAL),
    ));
    spawn_child(world, alert, skin::icon(icons.0["Portrait"].clone(), 21.0));
    spawn_child(
        world,
        alert,
        (
            AlertName,
            skin::text("", 14.0),
            TextLayout::no_wrap(),
            Node { min_width: px(0), max_width: px(103), overflow: Overflow::clip_x(), ..default() },
        ),
    );
    spawn_child(world, alert, (AlertIcon, skin::icon(icons.0["Health"].clone(), 17.0)));
    let tip = skin::tooltip(world, alert, "", true);
    let panel = world.get::<ChildOf>(tip).unwrap().parent();
    world.entity_mut(tip).insert((
        AlertTip,
        TextLayout::linebreak(bevy::text::LineBreak::WordOrCharacter),
        Node { width: percent(100), min_width: px(0), ..default() },
    ));
    world.entity_mut(panel).insert(AlertTipPanel);

    world.entity_mut(card).insert(Visibility::Hidden);
    world.insert_resource(icons);
    guide::spawn(world);
    locator::spawn(world);
}

fn alert_current(world: &mut World, id: WorldEntityId) -> bool {
    let Some(key) = world.get_resource::<HudSyncCache>().and_then(|c| c.alert_key.as_ref()) else { return false };
    let live = world.get_non_send::<BrainRuntime>().map(|r| r.runtime.world());

    let Some((row, _, need)) = world.get_resource::<PresentationFrames>().and_then(|f| most_urgent(&f.current, live))
    else {
        return false;
    };
    if id != key.id
        || row.world_entity_id != id
        || row.organism_id != key.organism
        || row.object.tracking_key != key.tracking
        || need != key.need
    {
        return false;
    }
    let organism = key.organism;
    matching_alert_root(world, id, organism)
}

fn matching_alert_root(world: &mut World, id: WorldEntityId, organism: OrganismId) -> bool {
    let mut roots = world.query::<(&CreatureAssemblyRoot, &VoxelCreatureMarker)>();
    let mut matches = roots.iter(world).filter(|(root, _)| root.stable_id == id);
    matches.next().is_some_and(|(root, marker)| root.organism_id == organism && marker.stable_id == id)
        && matches.next().is_none()
}

pub(crate) fn collect_input(world: &mut World) {
    let blocked = world.get_resource::<PlayState>().is_some_and(|s| s.debug_mode)
        || world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state)
        || world.query_filtered::<&Window, With<PrimaryWindow>>().iter(world).next().is_some_and(|w| !w.focused);
    let blocked = blocked || world.get_resource::<ConversationLineageUi>().is_some_and(|s| s.blocks_world_shortcuts());
    let (down, fresh) = {
        let m = world.resource::<ButtonInput<MouseButton>>();
        (m.pressed(MouseButton::Left), m.just_pressed(MouseButton::Left))
    };
    let pointer = world
        .query_filtered::<(&UiPointer, &InheritedVisibility), Or<(
            With<Card>,
            With<BioLensDrawer>,
            With<BioLensCell>,
            With<Strip>,
            With<Alert>,
            With<Control>,
            With<RenameButton>,
            With<guide::Panel>,
        )>>()
        .iter(world)
        .any(|(i, v)| v.get() && *i != UiPointer::None);
    let controls: Vec<_> = world
        .query::<(Entity, &Control, &UiPointer, &InheritedVisibility)>()
        .iter(world)
        .filter(|(_, _, _, v)| v.get())
        .map(|(e, a, i, _)| (e, *a, *i))
        .collect();
    world.resource_scope(|world, mut input: Mut<HudInput>| {
        let help_open = |w: &World| w.get_resource::<PlayState>().is_some_and(|ux| ux.show_help);
        #[cfg(feature = "production-voxel-frontend")]
        let has_notice =
            |w: &mut World| w.query_filtered::<Entity, With<shaper::notice::Notice>>().iter(w).next().is_some();
        let mut action = input.deferred_panel.take().filter(|_| !blocked);
        if action.is_none() && !blocked && fresh && !input.held {
            action = controls.iter().find_map(|(_, a, i)| (*i == UiPointer::Pressed).then_some(*a));
        }
        if let Some(messages) = world.get_resource::<Messages<ActionRequest>>() {
            for req in input.reader.read(messages) {
                if !blocked && action.is_none() && req.0.action == AccessibleAction::Click {
                    action = controls.iter().find_map(|(e, a, _)| (e.to_bits() == req.0.target_node.0).then_some(*a));
                }
            }
        }
        input.held = down && (input.held || (!blocked && fresh && pointer));
        input.pointer = !blocked && (pointer || action.is_some()) || input.held;
        if input.urgent.is_some()
            && (action == Some(Control::Urgent)
                || world.get_resource::<ButtonInput<KeyCode>>().is_some_and(|k| k.get_just_pressed().next().is_some())
                || world
                    .get_resource::<settings_runtime::GamepadWorldInput>()
                    .is_some_and(|p| !p.just_pressed.is_empty()))
        {
            input.urgent = input.urgent.filter(|&id| !blocked && !station_open(world) && alert_current(world, id));
        }
        if action == Some(Control::Urgent) && input.urgent.is_none() {
            action = None;
        }
        #[cfg(feature = "production-voxel-frontend")]
        if input.kiln_press && !down {
            input.pointer |= world.resource::<ButtonInput<MouseButton>>().just_released(MouseButton::Left);
            input.kiln_press = false;
        }
        if let Some(Control::FindOffer(id)) = action {
            let current = world.get_resource::<care_dock::State>().and_then(|dock| dock.active_offer(world));
            action =
                (current == Some(id) && ordinary_world_input(world) && !help_open(world)).then_some(Control::FindGift);
        }
        if let Some(control @ (Control::FindRecipient(..) | Control::FindAwake(..))) = action {
            input.action = None;
            #[cfg(feature = "production-voxel-frontend")]
            if has_notice(world) {
                return;
            }
            if let Some(owner) = world.get_non_send::<BrainRuntime>() {
                let live = owner.runtime.world();
                let ready = match control {
                    Control::FindAwake(..) => care_dock::State::awake_ready(world, live, control),
                    _ => care_dock::State::recipient_ready(world, live, control),
                };
                if ready {
                    focus_recipient(world, control);
                }
            }
            return;
        }
        if let Some(Control::FindListener(id, organism, _)) = action {
            let current = world.get_resource::<care_dock::State>().and_then(|dock| dock.active_listener(world));
            let live = world.get_non_send::<BrainRuntime>().map(|r| r.runtime.world());
            if current != action || (live.is_some() && selected_name(live, id, organism, None).is_none()) {
                action = None;
            }
            #[cfg(feature = "production-voxel-frontend")]
            if has_notice(world) {
                action = None;
            }
        }
        #[cfg(feature = "production-voxel-frontend")]
        if let Some(Control::FindKiln(notice)) = action {
            input.kiln_press = input.held;
            input.action = None;
            if ordinary_world_input(world) {
                shaper::notice::find_kiln(world, notice);
            }
            return;
        }
        #[cfg(feature = "production-voxel-frontend")]
        if let Some(request @ (Control::FindStation(_) | Control::FindDraft | Control::NextDraft)) = action {
            input.action = None;
            if input.page == guide::Page::Island && help_open(world) && ordinary_world_input(world) {
                match request {
                    Control::FindStation(station) => workshop::find(world, station),
                    Control::FindDraft => workshop::find_draft(world),
                    Control::NextDraft => workshop::next_draft(world),
                    _ => unreachable!(),
                }
            }
            return;
        }
        if !blocked && help_open(world) {
            guide::scroll(world, &mut action);
        }
        match action {
            Some(Control::BioLens) => {
                input.bio_lens_open = !input.bio_lens_open;
                input.action = None;
            }
            Some(Control::Guide(page)) => {
                input.page = page;
                input.action = None;
            }
            Some(Control::Help | Control::CloseGuide) => {
                if let Some(mut ux) = world.get_resource_mut::<PlayState>() {
                    ux.show_help = action == Some(Control::Help) && !ux.show_help;
                }
                input.action = None;
            }
            _ => input.action = action,
        }
    });
}

pub(super) fn recipient_tile(world: &mut World, control: Control) -> Option<VoxelTileCoord> {
    let (Control::FindRecipient(_, id, organism) | Control::FindAwake(id, organism, _)) = control else { return None };
    world
        .query::<(&CreatureAssemblyRoot, &VoxelCreatureMarker)>()
        .iter(world)
        .find(|(r, m)| r.stable_id == id && m.stable_id == id && r.organism_id == organism)
        .map(|(_, m)| m.tile)
}

pub(super) fn focus_recipient(world: &mut World, control: Control) {
    let (Control::FindRecipient(_, id, _) | Control::FindAwake(id, _, _)) = control else { return };
    let Some(tile) = recipient_tile(world, control) else { return };
    world.resource_mut::<VoxelSelection>().selected = Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        tile: Some(tile),
        chunk: VoxelChunkCoord::for_tile(16, tile),
    });
    *world.resource_mut::<CreatureFollow>() = CreatureFollow { enabled: true, target_stable_id: Some(id) };
    if world.get_resource::<creature_grounding::SelectedTerrain>().is_some_and(|t| island::is_v2(&t.0)) {
        for mut projection in world.query_filtered::<&mut Projection, With<VoxelCamera>>().iter_mut(world) {
            camera_navigation::frame_creature(&mut projection);
        }
    }
}

fn selected_name(
    canonical: Option<&HeadlessWorld>,
    stable_id: WorldEntityId,
    organism_id: OrganismId,
    row: Option<&WorldOrganismPresentationRow>,
) -> Option<String> {
    if let Some(canonical) = canonical {
        let (obj, rec) = (canonical.entity(stable_id)?, canonical.organism_registry().get(organism_id)?);
        return (stable_id.is_valid()
            && organism_id.is_valid()
            && obj.id == stable_id
            && obj.kind == WorldObjectKind::Agent
            && obj.organism_id == Some(organism_id)
            && !obj.consumed
            && rec.world_entity_id() == stable_id
            && rec.lifecycle().is_alive())
        .then(|| obj.label.clone());
    }
    row.filter(|r| valid_row(stable_id, organism_id, r)).map(|r| r.object.label.clone())
}

fn sync_playback_labels(world: &mut World, paused: bool) {
    let settings = world.get_resource::<super::settings_runtime::PlayerSettingsState>();
    let keys = PLAYBACK.map(|(_, action, _)| {
        let slot = settings.map_or_else(|| action.default_slot(), |s| s.live_preview().kbm.slot_for(action));
        slot.primary.or(slot.secondary)
    });
    let signature = Some((paused, keys));
    if world.resource::<HudSyncCache>().playback == signature {
        return;
    }
    world.resource_mut::<HudSyncCache>().playback = signature;
    let action = if paused { "Resume" } else { "Pause" };
    set_text::<PauseLabel>(world, action);
    let glyph = world.resource::<Icons>().0[action].clone();
    set_icon::<PauseIcon>(world, &glyph, None);
    let labels = std::array::from_fn::<_, { PLAYBACK.len() }, _>(|i| {
        let (control, _, speed) = PLAYBACK[i];
        let mut label = if control == Control::Pause {
            action.to_owned()
        } else if paused {
            format!("{speed} on resume")
        } else {
            format!("Set {speed}")
        };
        if let Some(key) = keys[i] {
            append_binding(&mut label, key.label());
        }
        (control, label)
    });
    let label = |control: &Control| labels.iter().find(|(c, _)| c == control).map(|(_, text)| text.as_str());
    for (PlaybackTip(control), mut tip) in world.query::<(&PlaybackTip, &mut Text)>().iter_mut(world) {
        if let Some(text) = label(control) {
            set_text_if_changed(&mut tip, text);
        }
    }
    for (control, mut acc) in world.query::<(&Control, &mut AccessibilityNode)>().iter_mut(world) {
        if let Some(text) = label(control) {
            acc.set_label(text);
            if *control == Control::Pause {
                acc.set_description(if paused { "Paused" } else { "Playing" });
            }
        }
    }
}

fn strip_width(control: Control, compact: bool) -> f32 {
    match control {
        Control::Pause => 78.0,
        Control::Speed(crate::ProductionRunMode::MaxSpeed) => 34.0,
        _ if compact => 20.0,
        _ => 27.0,
    }
}

fn sync_strip(world: &mut World, size: Vec2, inset: Vec2) -> Option<Entity> {
    let margin = Vec2::splat(12.0) + inset;
    let available = size.x - 2.0 * margin.x;
    let compact = available < 730.0;
    let alert_limit = px((available - 448.0).clamp(96.0, 180.0));
    let (strip, parent, mut node) =
        world.query_filtered::<(Entity, &ChildOf, &mut Node), With<Strip>>().iter_mut(world).next()?;
    let (row_entity, strip_hidden) = (parent.parent(), node.display == Display::None);
    let (gap, pad) = (px(if compact { 1.0 } else { 2.0 }), UiRect::axes(px(if compact { 4.0 } else { 8.0 }), px(4.0)));
    if node.column_gap != gap || node.padding != pad {
        (node.column_gap, node.padding) = (gap, pad);
    }
    let mut row = world.get_mut::<Node>(row_entity)?;
    let (side, top) = (px(margin.x), px(margin.y));
    if (row.left, row.right, row.top) != (side, side, top) {
        (row.left, row.right, row.top) = (side, side, top);
    }
    for (control, p, mut n) in world.query::<(&Control, &ChildOf, &mut Node)>().iter_mut(world) {
        if p.parent() == strip {
            let width = px(strip_width(*control, compact));
            if n.width != width {
                n.width = width;
            }
        } else if *control == Control::Urgent {
            let left = if compact && !strip_hidden { Val::Auto } else { px(0) };
            if (n.max_width, n.margin.left) != (alert_limit, left) {
                (n.max_width, n.margin.left) = (alert_limit, left);
            }
        }
    }
    for mut tip in world.query_filtered::<&mut Node, With<AlertTipPanel>>().iter_mut(world) {
        let (width, left, right) = (
            px(available.clamp(0., 238.)),
            if strip_hidden { px(0) } else { Val::Auto },
            if strip_hidden { Val::Auto } else { px(0) },
        );
        if (tip.width, tip.left, tip.right) != (width, left, right) {
            (tip.width, tip.left, tip.right) = (width, left, right);
        }
    }
    Some(strip)
}

fn sync_panels(
    world: &mut World,
    size: Vec2,
    debug: bool,
    card_visible: bool,
    card_bottom: f32,
    inset: Vec2,
    has_alert: bool,
) -> Option<Entity> {
    let (show_strip, show_card, bg_color, border_color) = if let Some(live) =
        world.get_resource::<super::settings_runtime::PlayerSettingsState>().map(|s| s.live_preview())
    {
        let op = f32::from(live.interface.hud_opacity_percent.clamp(25, 100)) / 100.0;
        (
            live.interface.show_status_bar,
            live.interface.show_creature_panel,
            skin::PANEL.with_alpha(skin::PANEL.alpha() * op),
            if live.accessibility.high_contrast_mode { skin::INK } else { skin::BRONZE },
        )
    } else {
        let hc = world.resource::<PlayState>().settings.preferences.high_contrast;
        (
            true,
            true,
            if hc { skin::PANEL.with_alpha(1.0) } else { skin::PANEL },
            if hc { skin::INK } else { skin::BRONZE },
        )
    };

    for (card, strip, mut node, mut vis, mut acc, mut int, mut bg, mut rim) in world
        .query_filtered::<(
            Has<Card>,
            Has<Strip>,
            &mut Node,
            &mut Visibility,
            &mut AccessibilityNode,
            &mut UiPointer,
            &mut BackgroundColor,
            &mut BorderColor,
        ), Or<(With<Card>, With<Strip>, With<Alert>)>>()
        .iter_mut(world)
    {
        if card || strip {
            bg.set_if_neq(BackgroundColor(bg_color));
            rim.set_if_neq(BorderColor::all(border_color));
        }
        let (active, enabled) = if card {
            let (left, bottom) = (px(12.0 + inset.x), px(card_bottom));
            if (node.left, node.bottom) != (left, bottom) {
                (node.left, node.bottom) = (left, bottom);
            }
            (card_visible, show_card)
        } else if strip {
            (!debug, show_strip)
        } else {
            (!debug && has_alert, true)
        };
        let show = active && enabled;
        set_shown(&mut node, &mut vis, show);
        set_a11y_hidden(&mut acc, !show);
        if !active {
            int.set_if_neq(UiPointer::None);
        }
    }
    sync_strip(world, size, inset)
}

pub(super) fn sync(world: &mut World) {
    world.init_resource::<HudSyncCache>();
    let ux = world.resource::<PlayState>();
    let (debug, paused, speed) = (ux.debug_mode, ux.settings.paused, ux.settings.playback_mode());
    let selected = world
        .resource::<VoxelSelection>()
        .selected
        .filter(|r| r.kind == StableVoxelRefKind::Creature)
        .and_then(|r| r.stable_id);
    let follow = world.get_resource::<CreatureFollow>().is_some_and(|f| f.enabled && f.target_stable_id == selected);
    let frame = world.get_resource::<PresentationFrames>().map(|f| &f.current);
    let canonical = world.get_non_send::<BrainRuntime>().map(|r| r.runtime.world());

    let tick = frame.map_or(alife_core::Tick::new(0), |f| f.authoritative_world_tick);
    let row = selected.and_then(|id| frame?.organism(id)).filter(|r| valid_row(r.world_entity_id, r.organism_id, r));
    let name = row.and_then(|r| selected_name(canonical, r.world_entity_id, r.organism_id, Some(r)));
    let values = QUANTITIES.map(|q| row.and_then(|r| q.value(r)));
    let bio_lens_open = world.resource::<HudInput>().bio_lens_open;
    let bio_snapshot = row.filter(|_| bio_lens_open).map(BioLensSnapshot::new);
    let (stage, age) = row.map_or(("—", "—".to_string()), |r| stage_and_age(r, tick));
    let asleep = row.is_some_and(|r| r.body.sleeping);
    let settings = world.get_resource::<settings_runtime::PlayerSettingsState>().map(|s| s.live_preview());
    let show_creature_panel = settings.is_none_or(|s| s.interface.show_creature_panel);
    let alert = frame.and_then(|f| most_urgent(f, canonical)).map(|(r, name, need)| AlertKey {
        id: r.world_entity_id,
        organism: r.organism_id,
        tracking: r.object.tracking_key,
        name,
        need,
        reason: if need == Quantity::Health { health_reason(r) } else { "" },
        asleep: r.body.sleeping,
        pavilion: need == Quantity::Warmth
            && canonical
                .and_then(HeadlessWorld::island_dressing_state)
                .and_then(|d| d.village.as_deref())
                .is_some_and(built_pavilion),
        dock_hidden: settings.is_some_and(|s| !s.interface.show_care_dock),
        basket: need == Quantity::Hunger
            && world.get_resource::<creature_grounding::SelectedTerrain>().is_some_and(|t| island::is_v2(&t.0)),
        paused,
        hints: settings.is_none_or(|s| s.gameplay.contextual_hints),
    });
    let target = alert.as_ref().filter(|a| matching_alert_root(world, a.id, a.organism)).map(|a| a.id);
    world.resource_mut::<HudInput>().urgent = target;

    let size = menu::ui_layout_size(world);
    let (dock, inset) = (care_dock::dock_size(size), care_dock::safe_inset(world, size));
    #[cfg(feature = "production-voxel-frontend")]
    let tray = world.get_resource::<shaper::Tray>().and_then(|t| t.open_origin(size));
    #[cfg(not(feature = "production-voxel-frontend"))]
    let tray: Option<Vec2> = None;
    let (gap, card_right) = (tray.map_or((size.x - dock.x) * 0.5, |o| o.x), inset.x + CARD_WIDTH + 12.);
    let (stack_card, stack_bio) = (gap < card_right + 8., bio_lens_open && gap < card_right + 8. + BIO_WIDTH + 8.);
    let above = if stack_card || stack_bio {
        let top = care_dock::occupied_top(world, size);
        size.y - tray.map_or(top, |o| top.min(o.y)) + 8.
    } else {
        0.
    };
    let card_bottom = if stack_card { above } else { 12. + inset.y };
    let (bio_left, bio_bottom) = if card_right + 8. + BIO_WIDTH <= size.x - inset.x - 12. {
        (card_right + 8., if stack_bio { above } else { card_bottom })
    } else {
        (inset.x + 12., card_bottom + CARD_HEIGHT + 8.)
    };
    let hide_hud = debug || station_open(world);
    let card_visible = !hide_hud && name.is_some() && size.y >= card_bottom + CARD_HEIGHT + 55. + inset.y;
    let bio_height = (size.y - bio_bottom - 55. - inset.y).min(BIO_HEIGHT);
    let bio_visible = card_visible
        && bio_lens_open
        && bio_height >= CARD_HEIGHT
        && size.x >= bio_left + BIO_WIDTH + inset.x
        && show_creature_panel;
    let strip = sync_panels(world, size, hide_hud, card_visible, card_bottom, inset, alert.is_some());
    let (guide_open, guide_pages) = guide::sync(world, size, hide_hud);
    let guide_page = world.resource::<HudInput>().page;
    #[cfg(feature = "production-voxel-frontend")]
    let drafts = if guide_open && guide_page == guide::Page::Island { workshop::draft_count(world) } else { 0 };

    let show_card = card_visible && show_creature_panel;
    let card = show_card
        .then(|| Rect::new(inset.x + 12., size.y - card_bottom - CARD_HEIGHT, card_right, size.y - card_bottom));
    let mut bio = bio_visible
        .then(|| Rect::new(bio_left, size.y - bio_bottom - bio_height, bio_left + BIO_WIDTH, size.y - bio_bottom));
    let notice = care_dock::fit_notice(world, size, card, &mut bio);
    let bio_visible = bio.is_some();

    // Bio-Lens Drawer
    let mut closing = false;
    for (mut node, mut vis, mut acc, mut pointer) in world
        .query_filtered::<(&mut Node, &mut Visibility, &mut AccessibilityNode, &mut UiPointer), With<BioLensDrawer>>()
        .iter_mut(world)
    {
        if !bio_visible && *vis != Visibility::Hidden {
            closing = true;
            pointer.set_if_neq(UiPointer::None);
        }
        set_shown(&mut node, &mut vis, bio_visible);
        if let Some(bio) = bio_snapshot.as_ref().filter(|_| bio_visible) {
            set_a11y_desc(&mut acc, Some(bio.description.as_str()));
        }
        if bio_visible && node.height != px(bio_height) {
            node.height = px(bio_height);
        }
        let (b, left) = (px(bio_bottom), px(bio_left));
        if (node.bottom, node.left) != (b, left) {
            (node.bottom, node.left) = (b, left);
        }
        set_a11y_hidden(&mut acc, !bio_visible);
    }
    if closing || bio_visible {
        let mut detail = None;
        for (cell, mut pointer, inherited, mut bg) in
            world.query::<(&BioLensCell, &mut UiPointer, &InheritedVisibility, &mut BackgroundColor)>().iter_mut(world)
        {
            if closing {
                pointer.set_if_neq(UiPointer::None);
            }
            let hovered = inherited.get() && *pointer != UiPointer::None;
            if hovered {
                let (_, id, kind) = cell.0.label();
                let missing = bio_snapshot.as_ref().is_some_and(|bio| bio.values[cell.0 as usize].is_none());
                detail = Some(format!("{id} · {}", if missing { "No data" } else { kind }));
            }
            bg.set_if_neq(BackgroundColor(if hovered { skin::HOVER } else { Color::NONE }));
        }
        set_text::<BioLensDetail>(world, detail.as_deref().unwrap_or(BIO_HINT));
    }
    if let Some(bio) = bio_snapshot.filter(|_| bio_visible) {
        set_text::<BioLensHeader>(world, &bio.header);
        set_text::<BioLensMaturity>(world, &bio.maturity);
        set_text::<BioLensPlasticity>(world, &bio.period);
        for (fill, mut node, mut color) in
            world.query::<(&BioLensFill, &mut Node, &mut BackgroundColor)>().iter_mut(world)
        {
            let v = bio.values[fill.0 as usize];
            set_width_pct_if_changed(&mut node, v.unwrap_or(0.0) * 100.0);
            color.set_if_neq(BackgroundColor(v.map_or(skin::SEAM, |x| fill.0.band_color(x))));
        }
        let readings = BIO_CHANNELS.map(|ch| ch.reading(bio.values[ch as usize]));
        for (label, mut text) in world.query::<(&BioLensValue, &mut Text)>().iter_mut(world) {
            set_text_if_changed(&mut text, &readings[label.0 as usize]);
        }
        for (cell, mut acc) in world.query::<(&BioLensCell, &mut AccessibilityNode)>().iter_mut(world) {
            set_a11y_desc(&mut acc, Some(readings[cell.0 as usize].as_str()));
        }
    }
    sync_portrait(world, selected.filter(|_| card_visible));
    #[cfg(feature = "production-voxel-frontend")]
    if let Some(mut t) = world.get_resource_mut::<shaper::Tray>() {
        if t.readings != [card, bio] {
            t.readings = [card, bio];
        }
    }
    locator::sync(world, selected.zip(name.as_deref()).filter(|_| show_card && !guide_open), size, [card, bio, notice]);

    // Day, Phase & Weather (change-guarded)
    let climate = island::atmosphere::world_climate(world);
    let day_num = climate.map_or(tick.raw() / DAY_TICKS + 1, |c| c.day);
    let minute = (tick.raw() % DAY_TICKS * 1_440 / DAY_TICKS + 510) % 1_440;
    let phase = match climate.map(|c| c.phase()) {
        Some(alife_world::DayPhase::Dawn) => "Dawn",
        Some(alife_world::DayPhase::Day) => "Day",
        Some(alife_world::DayPhase::Dusk) => "Dusk",
        Some(alife_world::DayPhase::Night) => "Night",
        None if (330..1170).contains(&minute) => "Day",
        None => "Night",
    };
    let (weather, weather_glyph) = match climate.map(|c| c.weather) {
        Some(alife_world::IslandWeather::Clear) => ("Clear", "Clear"),
        Some(alife_world::IslandWeather::Breeze) => ("Breeze", "Breeze"),
        Some(alife_world::IslandWeather::Rain) => ("Rain", "Rain"),
        Some(alife_world::IslandWeather::Mist) => ("Mist", "Mist"),
        None => ("Weather unknown", "Weather"),
    };
    let climate_changed = {
        let mut cache = world.resource_mut::<HudSyncCache>();
        let changed = (cache.day_num, cache.phase, cache.weather) != (day_num, phase, weather);
        if changed {
            (cache.day_num, cache.phase, cache.weather) = (day_num, phase, weather);
        }
        changed
    };
    if climate_changed {
        let day = format!("Day {day_num}");
        set_text::<Day>(world, &day);
        set_text::<PhaseTip>(world, phase);
        set_text::<WeatherTip>(world, weather);
        set_desc::<Strip>(world, Some(&format!("{day}. {phase}. {weather}.")));
        let (daylight, weather_icon) = {
            let icons = &world.resource::<Icons>().0;
            (icons[if phase == "Night" { "Moon" } else { "Sun" }].clone(), icons[weather_glyph].clone())
        };
        set_icon::<Daylight>(world, &daylight, None);
        set_icon::<WeatherGlyph>(world, &weather_icon, Some(if climate.is_some() { skin::INK } else { skin::SEAM }));
        for mut badge in world.query_filtered::<&mut AccessibilityNode, With<WeatherBadge>>().iter_mut(world) {
            badge.set_label(weather);
        }
    }

    for mut vis in world.query_filtered::<&mut Visibility, With<SleepBadge>>().iter_mut(world) {
        set_inherited_vis(&mut vis, card_visible && asleep);
    }
    let card_desc =
        if card_visible { format!("{stage}. {age}.{}", if asleep { " Asleep." } else { "" }) } else { String::new() };
    if world.resource::<HudSyncCache>().card_desc != card_desc {
        set_desc::<Card>(world, (!card_desc.is_empty()).then_some(card_desc.as_str()));
        world.resource_mut::<HudSyncCache>().card_desc = card_desc;
    }
    set_text::<Stage>(world, stage);
    set_text::<Age>(world, &age);
    set_text::<NameText>(world, name.as_deref().unwrap_or(""));
    sync_playback_labels(world, paused);

    let kl = |a: GA, def: &'static str| {
        world.get_resource::<super::settings_runtime::PlayerSettingsState>().map_or(def, |s| s.first_key_label(a))
    };
    let binding = |a: GA| {
        let s = a.default_slot();
        kl(a, s.primary.or(s.secondary).map_or("Unbound", BindableKey::label))
    };
    let shortcuts = [
        binding(GA::UrgentCreature),
        kl(GA::OpenMap, "M"),
        kl(GA::OpenFamily, "Y"),
        kl(GA::GardenSurvey, "F6"),
        kl(GA::PhotoShutter, "F5"),
        kl(GA::FollowToggle, "F"),
        kl(GA::OpenSpeech, "Enter"),
        kl(GA::NextCreature, "Tab"),
        kl(GA::FindCreature, "Home"),
        kl(GA::ToggleHelp, "F1"),
        binding(GA::PlaceFood),
        binding(GA::PlayPause),
    ];
    let shortcuts_changed = {
        let mut cache = world.resource_mut::<HudSyncCache>();
        let changed = cache.shortcut_sig != shortcuts;
        if changed {
            cache.shortcut_sig = shortcuts;
        }
        changed
    };

    let has_alert = alert.is_some();
    if let Some(key) = alert {
        if shortcuts_changed || world.resource::<HudSyncCache>().alert_key.as_ref() != Some(&key) {
            set_text::<AlertName>(world, &key.name);
            let handle = world.resource::<Icons>().0[key.need.label()].clone();
            set_icon::<AlertIcon>(world, &handle, Some(skin::CORAL));
            let mut title = format!("Urgent {}", key.need.label());
            if !key.reason.is_empty() {
                title.push_str(" · ");
                title.push_str(key.reason);
            }
            title.push_str(". Select");
            append_binding(&mut title, shortcuts[0]);
            let label = format!("{}. {title}", key.name);
            let advice = key.hints.then(|| key.guidance(shortcuts[10], shortcuts[11]));
            set_text::<AlertTip>(world, &advice.as_ref().map_or_else(String::new, |a| format!("{title}\n{a}")));
            for mut n in world.query_filtered::<&mut AccessibilityNode, With<Alert>>().iter_mut(world) {
                n.set_label(label.as_str());
                set_a11y_desc(&mut n, advice.as_deref());
            }
            world.resource_mut::<HudSyncCache>().alert_key = Some(key);
        }
    } else if world.resource::<HudSyncCache>().alert_key.is_some() {
        set_text::<AlertTip>(world, "");
        set_text::<AlertName>(world, "");
        for mut n in world.query_filtered::<&mut AccessibilityNode, With<Alert>>().iter_mut(world) {
            n.set_label("Urgent creature");
            n.clear_description();
        }
        world.resource_mut::<HudSyncCache>().alert_key = None;
    }

    for (fill, mut node, mut color) in world.query::<(&Fill, &mut Node, &mut BackgroundColor)>().iter_mut(world) {
        let v = values[fill.0 as usize];
        set_width_pct_if_changed(&mut node, v.unwrap_or(0.0) * 100.0);
        if let Some(v) = v {
            color.set_if_neq(BackgroundColor(Quantity::fill(v)));
        }
    }
    for (u, mut vis) in world.query::<(&Unknown, &mut Visibility)>().iter_mut(world) {
        set_inherited_vis(&mut vis, values[u.0 as usize].is_none());
    }
    for (m, mut acc) in world.query::<(&Meter, &mut AccessibilityNode)>().iter_mut(world) {
        set_a11y_hidden(&mut acc, !card_visible);
        if let Some(v) = values[m.0 as usize] {
            acc.set_numeric_value(f64::from(v));
            acc.set_min_numeric_value(0.0);
            acc.set_max_numeric_value(1.0);
            acc.clear_value();
        } else {
            acc.clear_numeric_value();
            acc.set_value("Unknown");
        }
    }

    for (ctrl, i, mut color, mut acc, mut border, parent) in world
        .query::<(&Control, &UiPointer, &mut BackgroundColor, &mut AccessibilityNode, &mut BorderColor, Option<&ChildOf>)>()
        .iter_mut(world)
    {
        if shortcuts_changed {
            let lbl = match ctrl {
                Control::Map => Some(("Island map.", shortcuts[1])),
                Control::Family => Some(("Family tree.", shortcuts[2])),
                Control::Garden => Some(("Garden survey.", shortcuts[3])),
                Control::Photos => Some(("Open photo album. Take a photo with", shortcuts[4])),
                Control::Follow => Some(("Follow selected creature.", shortcuts[5])),
                Control::Talk => Some(("Open speech composer.", shortcuts[6])),
                Control::Next => Some(("Next creature.", shortcuts[7])),
                Control::Find => Some(("Find selected creature.", shortcuts[8])),
                Control::Help => Some(("Open or close the field guide.", shortcuts[9])),
                _ => None,
            };
            if let Some((prefix, key)) = lbl { acc.set_label(format!("{prefix} {key}.")); }
        }
        let in_strip = parent.is_some_and(|p| Some(p.parent()) == strip);
        let visible = match ctrl {
            Control::Find | Control::Follow | Control::Talk | Control::Next | Control::BioLens => card_visible,
            Control::Guide(_) | Control::CloseGuide => guide_open,
            Control::GuideUp | Control::GuideDown => {
                set_a11y_disabled(&mut acc, !guide_pages.can_move(*ctrl));
                guide_pages.visible()
            }
            Control::FindGift => guide_open && guide_page == guide::Page::Care,
            Control::FindOffer(_) | Control::FindListener(..) | Control::FindRecipient(..) | Control::FindAwake(..) => !acc.is_hidden(),
            #[cfg(feature = "production-voxel-frontend")] Control::FindStation(_) => guide_open && guide_page == guide::Page::Island,
            #[cfg(feature = "production-voxel-frontend")] Control::FindDraft => drafts > 0,
            #[cfg(feature = "production-voxel-frontend")] Control::NextDraft => drafts > 1,
            Control::Family => (in_strip && !debug) || (parent.is_some() && card_visible),
            Control::Urgent => true,
            _ => !debug,
        };
        if *ctrl != Control::Urgent { set_a11y_hidden(&mut acc, !visible); }
        let active = match ctrl {
            Control::Pause => paused, Control::Speed(m) => speed == *m, Control::Follow => follow,
            Control::Help => guide_open, Control::Guide(page) => *page == guide_page, Control::BioLens => bio_lens_open, _ => false,
        };
        if matches!(ctrl, Control::Pause | Control::Speed(_) | Control::Follow | Control::BioLens | Control::Help | Control::Guide(_)) {
            set_a11y_toggled(&mut acc, active);
        }
        let at_end = matches!(ctrl, Control::GuideUp | Control::GuideDown) && acc.is_disabled();
        let bg = if at_end || (*ctrl == Control::Urgent && *i == UiPointer::None) { skin::PANEL }
            else if !active && *i == UiPointer::None && in_strip { Color::NONE }
            else { skin::button_color(*i, active) };
        let rim = match ctrl {
            Control::Urgent => skin::CORAL,
            _ if at_end => Color::NONE,
            _ if active => skin::AMBER,
            _ if in_strip => Color::NONE,
            _ => skin::SEAM,
        };
        paint_surface(&mut color, &mut border, bg, rim);
    }
    for mut acc in world.query_filtered::<&mut AccessibilityNode, With<RenameButton>>().iter_mut(world) {
        set_a11y_hidden(&mut acc, !card_visible);
        if card_visible {
            set_a11y_label(&mut acc, &format!("Rename {}. F2.", name.as_deref().unwrap_or("creature")));
        }
    }
    apply_player_settings(world, hide_hud, has_alert, strip);
}

fn apply_player_settings(world: &mut World, debug: bool, has_alert: bool, strip: Option<Entity>) {
    let Some(settings) = world.get_resource::<super::settings_runtime::PlayerSettingsState>() else { return };
    let live = settings.live_preview();
    let show_corner = !debug && live.interface.show_status_bar && live.interface.show_corner_buttons;
    let (cb_mode, cb_amt) = (
        live.accessibility.colorblind_mode,
        f32::from(live.accessibility.colorblind_intensity_percent.min(100)) / 100.0,
    );

    for (ctrl, mut node, mut vis, mut acc, parent) in world
        .query::<(&Control, &mut Node, &mut Visibility, &mut AccessibilityNode, Option<&ChildOf>)>()
        .iter_mut(world)
    {
        if parent.is_some_and(|p| Some(p.parent()) == strip)
            && matches!(ctrl, Control::Menu | Control::Photos | Control::Garden | Control::Map | Control::Help)
        {
            set_shown(&mut node, &mut vis, show_corner);
            set_a11y_hidden(&mut acc, !show_corner);
        }
    }
    if cb_mode != crate::player_settings::ColorblindMode::Off && cb_amt > 0.0 {
        let cb = |c: Color| {
            let s = c.to_srgba();
            let t = crate::player_settings::transform_color_rgb([s.red, s.green, s.blue], cb_mode, cb_amt);
            Color::srgba(t[0], t[1], t[2], s.alpha)
        };
        for mut bg in world.query_filtered::<&mut BackgroundColor, With<Fill>>().iter_mut(world) {
            if bg.0 != Color::NONE {
                bg.set_if_neq(BackgroundColor(cb(bg.0)));
            }
        }
        if has_alert {
            let shifted = cb(skin::CORAL);
            for mut icon in world.query_filtered::<&mut ImageNode, With<AlertIcon>>().iter_mut(world) {
                icon.color = shifted;
            }
        }
    }
}

fn stage_and_age(row: &WorldOrganismPresentationRow, tick: alife_core::Tick) -> (&'static str, String) {
    if let Some(due) = row.pregnancy_due {
        let secs = due.raw().saturating_sub(tick.raw()).div_ceil(u64::from(alife_core::WORLD_TICKS_PER_SECOND));
        return ("Pregnant", if secs == 0 { "Due now".into() } else { format!("Due in {secs}s") });
    }
    let age = alife_core::Tick::new(tick.raw().saturating_sub(row.birth_tick.raw()));
    (hearthling::stage_name(row, tick).unwrap_or("—"), format!("Day {}", age.raw() / DAY_TICKS + 1))
}

pub(super) fn navigation_input_allowed(dock: Option<Res<care_dock::State>>, hud: Option<Res<HudInput>>) -> bool {
    match hud.and_then(|i| i.action) {
        Some(Control::Find | Control::Follow | Control::Next | Control::Urgent) => true,
        Some(Control::FindListener(..)) => true,
        None if dock.as_ref().is_some_and(|s| s.passive_toolbar_hover && !s.tools_suspended) => true,
        _ => care_dock::world_input_allowed(dock),
    }
}

#[cfg(test)]
#[path = "status_hud/tests.rs"]
mod tests;

pub(super) fn spawn_portrait(world: &mut World) {
    use bevy::{camera::RenderTarget, render::render_resource::TextureFormat};
    let texture = world.resource_mut::<Assets<Image>>().add(Image::new_target_texture(
        128,
        128,
        TextureFormat::Rgba8UnormSrgb,
        None,
    ));
    world.spawn((
        Name::new("Selected Hearthling portrait"),
        PortraitCamera(None),
        Camera3d::default(),
        bevy::render::view::NoIndirectDrawing,
        Camera {
            is_active: false,
            order: -3,
            clear_color: bevy::camera::ClearColorConfig::Custom(skin::WELL),
            ..default()
        },
        RenderTarget::Image(texture.clone().into()),
        Projection::Perspective(PerspectiveProjection { fov: PORTRAIT_FOV, near: 0.08, far: 2.6, ..default() }),
        AmbientLight { color: Color::srgb_u8(255, 236, 201), brightness: 720.0, ..default() },
        Msaa::Off,
    ));
    for mut icon in world.query_filtered::<&mut ImageNode, With<Portrait>>().iter_mut(world) {
        icon.image = texture.clone();
        icon.color = Color::WHITE;
    }
}

pub(super) fn isolate_portrait(
    parents: Query<&ChildOf>,
    mut portraits: Query<(&PortraitCamera, &Camera, &mut bevy::camera::visibility::VisibleEntities)>,
) {
    for (camera, cam, mut visible) in &mut portraits {
        if !cam.is_active {
            continue;
        }
        let Some(root) = camera.0 else {
            visible.clear_all();
            continue;
        };
        for entities in visible.entities.values_mut() {
            entities.retain(|&e| e == root || parents.iter_ancestors(e).any(|ancestor| ancestor == root));
        }
    }
}

fn sync_portrait(world: &mut World, selected: Option<WorldEntityId>) {
    let subject = selected.and_then(|id| {
        let entity = world.get_resource::<BevyEntityMap>()?.bevy_entity(id)?;
        (world.get::<CreatureAssemblyRoot>(entity)?.stable_id == id).then_some(entity)
    });
    for mut portrait in world.query::<&mut PortraitCamera>().iter_mut(world) {
        if portrait.0 != subject {
            portrait.0 = subject;
        }
    }
}

// Throttle portrait redraws to ~10 Hz while preserving the last rendered portrait texture.
pub(super) fn frame_portrait(
    roots: Query<(&Transform, Option<&super::hearthling::HearthlingVisual>), Without<PortraitCamera>>,
    #[cfg(feature = "production-voxel-frontend")] rigs: PortraitRigs,
    mut cameras: Query<(&PortraitCamera, &mut Camera, &mut Transform, &mut Projection)>,
    mut cadence: Local<(Option<Entity>, u32)>,
) {
    const PORTRAIT_REDRAW_INTERVAL: u32 = 6;
    for (portrait, mut cam, mut pose, mut projection) in &mut cameras {
        let changed = cadence.0 != portrait.0;
        if changed {
            (cadence.0, cadence.1) = (portrait.0, 0);
        }
        let framing = portrait.0.and_then(|entity| {
            let (tf, visual) = roots.get(entity).ok()?;
            #[cfg(feature = "production-voxel-frontend")]
            if let Some(shot) = rigs.ferracotta(entity, *tf) {
                return Some(shot);
            }
            let scale = visual.map_or(1.0, super::hearthling::HearthlingVisual::portrait_scale);
            let center = tf.translation + Vec3::Y * (0.92 * scale);
            let shot = Transform::from_translation(center + tf.rotation * (Vec3::new(0.24, 0.08, 1.15) * scale))
                .looking_at(center, Vec3::Y);
            Some((shot, 0.08, 2.6))
        });
        let render_now = framing.is_some() && (changed || cadence.1 == 0);
        if framing.is_some() {
            cadence.1 = (cadence.1 + 1) % PORTRAIT_REDRAW_INTERVAL;
        }
        if cam.is_active != render_now {
            cam.is_active = render_now;
        }
        if render_now {
            if let Some((f, near, far)) = framing {
                pose.set_if_neq(f);
                if matches!(&*projection, Projection::Perspective(lens) if lens.near != near || lens.far != far) {
                    if let Projection::Perspective(lens) = &mut *projection {
                        (lens.near, lens.far) = (near, far);
                    }
                }
            }
        }
    }
}
