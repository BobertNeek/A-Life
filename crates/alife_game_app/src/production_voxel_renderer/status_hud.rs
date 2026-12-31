//! Selected Hearthling readout, sanctuary controls, and evidence-backed alerts.
use super::{
    hud_skin as skin,
    ui_kit::{set_display_if_changed, set_text_if_changed, set_width_pct_if_changed},
    *,
};
use crate::player_settings::BindableKey;
use crate::production_voxel_renderer::ui_kit::UiPointer;
use accesskit::{Action as AccessibleAction, Role};
use alife_world::{HeadlessWorld, PlayerCareKind, PlayerCareReceipt, PlayerFamiliarity, PresentationEvidence};
use bevy::{
    a11y::{AccessibilityNode, ActionRequest},
    ecs::message::MessageCursor,
    prelude::*,
    ui::{BorderColor, FocusPolicy, UiRect},
};

const DAY_TICKS: u64 = 19_200;
const PORTRAIT_FOV: f32 = 32_f32.to_radians();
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
const CARD_WIDTH: f32 = 262.0;
const CARD_HEIGHT: f32 = 166.0;
const BIO_WIDTH: f32 = 268.0;
const BIO_HEIGHT: f32 = 198.0;
const BIO_HINT: &str = "0–1  Hover: ID";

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
    // Alerts name the urgent drive, but every meter fills as the resident
    // gets better. A high green bar means a full stomach.
    const fn meter_label(self) -> &'static str {
        match self {
            Self::Hunger => "Fullness",
            _ => self.label(),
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

const URGENT: f32 = 0.8;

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

pub(super) fn debug_care_line(care: &PresentationEvidence<PlayerCareReceipt>) -> String {
    match care {
        PresentationEvidence::Unknown => "care: unknown (no receipt recorded)".into(),
        PresentationEvidence::Observed { value, .. } => {
            let label = value
                .kinds
                .iter()
                .map(|k| match k {
                    PlayerCareKind::Pet => "Petted",
                    PlayerCareKind::Praise => "Praised",
                    PlayerCareKind::Scold => "Scolded",
                    PlayerCareKind::Slap => "Slapped",
                })
                .collect::<Vec<_>>()
                .join(" and ");
            let mut ch = Vec::new();
            if value.kinds.contains(PlayerCareKind::Praise) {
                ch.push(format!("praise {:.2} to {:.2}", value.praise_signal_before, value.praise_signal_after));
            }
            if value.kinds.contains(PlayerCareKind::Pet) {
                ch.push(format!("loneliness {:.2} to {:.2}", value.loneliness_before, value.loneliness_after));
            }
            let applied = format!("{label}, applied at tick {}", value.applied_tick.raw());
            if ch.is_empty() {
                applied
            } else {
                format!("{applied}, whole-tick snapshots: {}", ch.join(", "))
            }
        }
    }
}

pub(super) fn debug_familiarity_line(f: &PresentationEvidence<PlayerFamiliarity>) -> String {
    match f {
        PresentationEvidence::Unknown => "familiarity: unknown (no interaction history)".into(),
        PresentationEvidence::Observed { value, .. } => format!(
            "familiarity: {} ({:.2}, {} interactions, last at tick {})",
            value.band().label(),
            value.value,
            value.interactions,
            value.last_interaction_tick.raw()
        ),
    }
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

#[derive(Component)]
struct Card;
#[derive(Component)]
struct Strip;
#[derive(Component)]
struct Alert;
#[derive(Component)]
struct Day;
#[derive(Component)]
struct Daylight;
#[derive(Component)]
struct WeatherGlyph;
#[derive(Component)]
struct WeatherBadge;
#[derive(Component)]
struct WeatherTip;
#[derive(Component)]
struct PhaseTip;
#[derive(Component)]
struct PauseLabel;
#[derive(Component)]
struct PauseIcon;
#[derive(Component)]
struct PlaybackTip(Control);
#[derive(Component)]
struct Stage;
#[derive(Component)]
struct Age;
#[derive(Component)]
struct SleepBadge;
#[derive(Component)]
struct NameText;
#[derive(Component)]
struct AlertName;
#[derive(Component)]
struct AlertTip;
#[derive(Component)]
struct AlertTipPanel;
#[derive(Component)]
struct Portrait;
#[derive(Component)]
pub(super) struct PortraitCamera(Option<Entity>);
#[derive(Component)]
struct AlertIcon;
#[derive(Component)]
struct Fill(Quantity);
#[derive(Component)]
struct Unknown(Quantity);
#[derive(Component)]
struct Meter(Quantity);
#[derive(Component)]
pub(crate) struct RenameButton;
#[derive(Component)]
struct BioLensDrawer;
#[derive(Component)]
struct BioLensHeader;
#[derive(Component)]
struct BioLensMaturity;
#[derive(Component)]
struct BioLensPlasticity;
#[derive(Component)]
struct BioLensDetail;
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

// n266 is inactive and has no live reading.
// Keep longer labels on the left and give temperature stress the last row.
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
    // Contract input IDs follow neither display order nor homeostasis lane order.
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
            Some(0.0) => "0.00".to_owned(), // Signed zero is also a valid normalized reading.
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
        let tier = super::ui_kit::tier_badge(row.genome.foundation.brain_class_id);
        let header = format!("Bio-Lens {tier}");
        let dev = row.biochemistry.development;
        let maturity = format!("Development {:.0}%", dev.maturation.clamp(0.0, 1.0) * 100.0);
        // A closed (or not yet open) learning window says nothing about the creature's life stage.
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
    #[cfg(feature = "gpu-runtime")]
    FindGift,
    #[cfg(feature = "gpu-runtime")]
    FindOffer(WorldEntityId),
    #[cfg(feature = "gpu-runtime")]
    FindListener(WorldEntityId, OrganismId, u64),
    #[cfg(feature = "gpu-runtime")]
    FindRecipient(WorldEntityId, WorldEntityId, OrganismId),
    #[cfg(feature = "gpu-runtime")]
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

/// Change-detection cache so unchanged HUD frames avoid string formatting and AccessKit churn.
#[derive(Resource, Default, PartialEq)]
struct HudSyncCache {
    day_num: u64,
    phase: &'static str,
    weather: &'static str,
    strip_desc: String,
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
            let name = selected_name(live, id, row.organism_id, Some(row))?;
            Some((row, name, need, severity))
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
                text.push_str("Show the care dock, then use the apple to place food nearby.");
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
            Quantity::Warmth | Quantity::Health if self.asleep => {
                text.push_str(if self.need == Quantity::Warmth {
                    "Check for dry shelter. Wait until awake to lead."
                } else {
                    "Check for hazards and let them rest."
                });
            }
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

const PLAYBACK: [(Control, crate::player_settings::GameAction, &str); 5] = {
    use crate::player_settings::GameAction::*;
    use crate::ProductionRunMode::*;
    [
        (Control::Pause, PlayPause, "Pause"),
        (Control::Speed(OneX), Speed1x, "1x"),
        (Control::Speed(TwoX), Speed2x, "2x"),
        (Control::Speed(FourX), Speed4x, "4x"),
        (Control::Speed(MaxSpeed), SpeedMax, "Max"),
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
    let entity = world
        .spawn((
            action,
            skin::button(width, 26.0),
            ChildOf(parent),
            UiPointer::None,
            FocusPolicy::Block,
            skin::label(Role::Button, accessible),
            BackgroundColor(skin::WELL),
            BorderColor::all(Color::NONE),
        ))
        .id();
    if let Some(image) = icons.0.get(label) {
        let mut icon = world.spawn((skin::icon(image.clone(), 16.0), ChildOf(entity)));
        if action == Control::Pause {
            icon.insert(PauseIcon);
        }
    } else if label != "Urgent" {
        world.spawn((skin::text(label, 13.0), ChildOf(entity)));
    }
    let tip = skin::tooltip(world, entity, if action == Control::Help { "Field guide" } else { label }, below);
    if matches!(action, Control::Pause | Control::Speed(_)) {
        world.entity_mut(tip).insert(PlaybackTip(action));
    }
    entity
}

fn divider(world: &mut World, parent: Entity) {
    world.spawn((
        Node { width: Val::Px(1.0), height: Val::Px(19.0), ..default() },
        BackgroundColor(skin::SEAM),
        skin::decoration(),
        ChildOf(parent),
    ));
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
                left: Val::Px(12.0),
                right: Val::Px(12.0),
                top: Val::Px(12.0),
                flex_wrap: FlexWrap::Wrap,
                align_items: AlignItems::FlexStart,
                column_gap: Val::Px(8.0),
                row_gap: Val::Px(8.0),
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
            max_width: Val::Percent(100.0),
            min_height: Val::Px(40.0),
            flex_wrap: FlexWrap::Wrap,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            column_gap: Val::Px(2.0),
            row_gap: Val::Px(4.0),
            padding: UiRect::axes(Val::Px(8.0), Val::Px(4.0)),
            ..skin::border(2.0, 12.0)
        },
        Role::Toolbar,
        "Sanctuary",
    );
    world.entity_mut(strip).insert(ChildOf(top_row));
    world.spawn((Day, skin::text("Day 1", 14.0), TextLayout::no_wrap(), ChildOf(strip)));

    for (image, hint) in [("Sun", "Time"), ("Weather", "Weather")] {
        let lbl = if image == "Weather" { "Weather unknown" } else { hint };
        let badge = world
            .spawn((
                skin::button(25.0, 26.0),
                UiPointer::None,
                bevy::picking::Pickable { should_block_lower: false, ..default() },
                skin::label(Role::Image, lbl),
                ChildOf(strip),
            ))
            .id();
        let glyph = ImageNode::new(icons.0[image].clone()).with_color(if image == "Weather" {
            skin::SEAM
        } else {
            skin::BRONZE
        });
        let entity = world
            .spawn((
                glyph,
                Node { width: Val::Px(17.0), height: Val::Px(17.0), ..default() },
                skin::decoration(),
                ChildOf(badge),
            ))
            .id();
        let tip = skin::tooltip(world, badge, lbl, true);
        if image == "Sun" {
            world.entity_mut(entity).insert(Daylight);
            world.entity_mut(tip).insert(PhaseTip);
        } else {
            world.entity_mut(entity).insert(WeatherGlyph);
            world.entity_mut(badge).insert(WeatherBadge);
            world.entity_mut(tip).insert(WeatherTip);
        }
    }
    divider(world, strip);
    for (action, _, label) in PLAYBACK {
        let button = control(world, strip, &icons, action, (label, label), strip_width(action, false), true);
        if action == Control::Pause {
            world.get_mut::<Node>(button).unwrap().column_gap = Val::Px(4.0);
            world.spawn((PauseLabel, skin::text(label, 13.0), TextLayout::no_wrap(), ChildOf(button)));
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
            bottom: Val::Px(12.0),
            left: Val::Px(12.0),
            width: Val::Px(CARD_WIDTH),
            height: Val::Px(CARD_HEIGHT),
            padding: UiRect::all(Val::Px(8.0)),
            row_gap: Val::Px(5.0),
            flex_direction: FlexDirection::Column,
            ..skin::border(2.0, 11.0)
        },
        Role::Group,
        "Selected creature",
    );
    let header = world
        .spawn((
            skin::label(Role::Group, "Creature identity"),
            Node { height: Val::Px(38.0), align_items: AlignItems::Center, column_gap: Val::Px(5.0), ..default() },
            ChildOf(card),
        ))
        .id();
    let find = world
        .spawn((
            Control::Find,
            skin::button(36., 36.),
            UiPointer::None,
            FocusPolicy::Block,
            skin::label(Role::Button, "Find selected creature. Home."),
            BackgroundColor(skin::WELL),
            BorderColor::all(skin::SEAM),
            ChildOf(header),
        ))
        .id();
    world.spawn((Portrait, skin::icon(icons.0["Portrait"].clone(), 33.0), ChildOf(find)));
    skin::tooltip(world, find, "Find", false);
    let rename = world
        .spawn((
            RenameButton,
            skin::label(Role::Button, "Rename selected creature. F2."),
            UiPointer::None,
            FocusPolicy::Block,
            Node {
                flex_grow: 1.0,
                min_width: Val::Px(0.0),
                height: Val::Px(36.0),
                align_items: AlignItems::Center,
                ..default()
            },
            ChildOf(header),
        ))
        .id();
    world.spawn((
        NameText,
        skin::text("", 15.0),
        TextLayout::no_wrap(),
        Node { max_width: Val::Percent(100.0), overflow: Overflow::clip_x(), ..default() },
        ChildOf(rename),
    ));
    skin::tooltip(world, rename, "Rename", false);
    // A pregnancy countdown used to squeeze even a default founder name
    // down to its first five letters. Stack the stage and time in one column.
    let life = world
        .spawn((
            Node {
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                flex_shrink: 0.0,
                row_gap: Val::Px(1.0),
                ..default()
            },
            ChildOf(header),
        ))
        .id();
    let stage = world
        .spawn((
            Node { padding: UiRect::axes(Val::Px(6.0), Val::Px(2.0)), ..skin::border(1.0, 8.0) },
            BackgroundColor(skin::WELL),
            BorderColor::all(skin::SEAM),
            ChildOf(life),
        ))
        .id();
    world.spawn((Stage, skin::text("—", 12.0), TextLayout::no_wrap(), ChildOf(stage)));
    world.spawn((Age, skin::text("—", 12.0), TextLayout::no_wrap(), ChildOf(life)));

    for pair in QUANTITIES.chunks(2) {
        let row = world
            .spawn((
                skin::label(Role::Group, "Creature needs"),
                Node { height: Val::Px(20.0), column_gap: Val::Px(8.0), ..default() },
                ChildOf(card),
            ))
            .id();
        for &q in pair {
            let meter = world
                .spawn((
                    Meter(q),
                    skin::label(Role::Meter, q.meter_label()),
                    UiPointer::None,
                    bevy::picking::Pickable { should_block_lower: false, ..default() },
                    Node {
                        width: Val::Px(117.0),
                        column_gap: Val::Px(4.0),
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    ChildOf(row),
                ))
                .id();
            world.spawn((skin::icon(icons.0[q.label()].clone(), 13.0), ChildOf(meter)));
            world.spawn((skin::text(q.meter_label(), 12.0), TextLayout::no_wrap(), ChildOf(meter)));
            let track = world
                .spawn((
                    Node {
                        width: Val::Px(39.0),
                        height: Val::Px(8.0),
                        margin: UiRect::left(Val::Auto),
                        align_items: AlignItems::Center,
                        justify_content: JustifyContent::Center,
                        ..skin::border(1.0, 4.0)
                    },
                    BorderColor::all(skin::SEAM),
                    skin::decoration(),
                    ChildOf(meter),
                ))
                .id();
            world.spawn((
                Fill(q),
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.0),
                    width: Val::Percent(0.0),
                    height: Val::Percent(100.0),
                    ..skin::border(0.0, 3.0)
                },
                BackgroundColor(skin::SAGE),
                skin::decoration(),
                ChildOf(track),
            ));
            world.spawn((Unknown(q), skin::text("—", 9.0), ChildOf(track)));
            skin::tooltip(world, meter, q.meter_label(), false);
        }
        // Use the spare cell beside Mood so the name and life stage keep their full width.
        if pair == [Quantity::Mood] {
            let badge = world
                .spawn((
                    SleepBadge,
                    Visibility::Hidden,
                    Node {
                        margin: UiRect::left(Val::Auto),
                        padding: UiRect::horizontal(Val::Px(8.0)),
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(4.0),
                        ..skin::border(1.0, 8.0)
                    },
                    BackgroundColor(skin::WELL),
                    BorderColor::all(skin::SEAM),
                    skin::decoration(),
                    ChildOf(row),
                ))
                .id();
            world.spawn((skin::icon(icons.0["Moon"].clone(), 13.0), ChildOf(badge)));
            world.spawn((skin::text("Asleep", 12.0), TextLayout::no_wrap(), ChildOf(badge)));
        }
    }
    let footer = world
        .spawn((
            skin::label(Role::Toolbar, "Creature controls"),
            Node {
                align_items: AlignItems::End,
                justify_content: JustifyContent::SpaceBetween,
                flex_grow: 1.0,
                border: UiRect::top(Val::Px(1.0)),
                ..default()
            },
            BorderColor::all(skin::SEAM),
            ChildOf(card),
        ))
        .id();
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

    // Bio-Lens
    let bio_drawer = root(
        world,
        BioLensDrawer,
        Node {
            position_type: PositionType::Absolute,
            display: Display::None,
            bottom: Val::Px(12.0),
            left: Val::Px(CARD_WIDTH + 20.0),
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
    let mut line = |height: i32| {
        world
            .spawn((
                Node {
                    height: px(height),
                    padding: UiRect::horizontal(px(1)),
                    column_gap: px(4),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::SpaceBetween,
                    ..default()
                },
                ChildOf(bio_drawer),
            ))
            .id()
    };
    let heading = line(18);
    let detail = line(16);
    world.spawn((BioLensHeader, skin::text("", 13.0), TextLayout::no_wrap(), ChildOf(heading)));
    world.spawn((BioLensMaturity, skin::text("", 11.0), TextLayout::no_wrap(), ChildOf(heading)));
    world.spawn((BioLensPlasticity, skin::text("", 11.0), TextLayout::no_wrap(), ChildOf(detail)));
    world.spawn((BioLensDetail, skin::text(BIO_HINT, 11.0), TextLayout::no_wrap(), ChildOf(detail)));
    for pair in BIO_CHANNELS.chunks(2) {
        let row = world
            .spawn((
                Node { flex_grow: 1., flex_basis: px(0), min_height: px(0), column_gap: px(6), ..default() },
                ChildOf(bio_drawer),
            ))
            .id();
        // At 11 px, allow up to 7 px per character for a 16/10-character
        // label, a four-character reading, a gap and two insets.
        for (&ch, width) in pair.iter().zip([146, 104]) {
            let (name, id, kind) = ch.label();
            let cell = world
                .spawn((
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
                    ChildOf(row),
                ))
                .id();
            world.spawn((skin::text(name, 11.0), TextLayout::no_wrap(), ChildOf(cell)));
            let track = world
                .spawn((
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
                    ChildOf(cell),
                ))
                .id();
            world.spawn((
                BioLensFill(ch),
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.0),
                    width: Val::Percent(0.0),
                    height: Val::Percent(100.0),
                    ..skin::border(0.0, 2.0)
                },
                BackgroundColor(skin::SAGE),
                skin::decoration(),
                ChildOf(track),
            ));
            world.spawn((BioLensValue(ch), skin::text("—", 11.0), TextLayout::no_wrap(), ChildOf(cell)));
        }
    }

    // Urgent Alert Pill
    let alert = root(
        world,
        Alert,
        Node {
            height: Val::Px(38.0),
            max_width: Val::Px(180.0),
            padding: UiRect::axes(Val::Px(8.0), Val::Px(4.0)),
            column_gap: Val::Px(6.0),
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
    world.spawn((skin::icon(icons.0["Portrait"].clone(), 21.0), ChildOf(alert)));
    world.spawn((
        AlertName,
        skin::text("", 14.0),
        TextLayout::no_wrap(),
        Node { min_width: px(0), max_width: px(103), overflow: Overflow::clip_x(), ..default() },
        ChildOf(alert),
    ));
    world.spawn((AlertIcon, skin::icon(icons.0["Health"].clone(), 17.0), ChildOf(alert)));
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

// Navigation consumes the ID for keyboard and gamepad too. Recheck the displayed
// resident before routing any of them, never substituting a new winner for a click.
fn alert_current(world: &mut World, id: WorldEntityId) -> bool {
    let Some(key) = world.get_resource::<HudSyncCache>().and_then(|c| c.alert_key.as_ref()) else {
        return false;
    };
    #[cfg(feature = "gpu-runtime")]
    let live = world.get_non_send::<ProductionGpuBrainRuntimeResource>().map(|r| r.runtime.world());
    #[cfg(not(feature = "gpu-runtime"))]
    let live = None;
    let Some((row, _, need)) =
        world.get_resource::<LiveBrainPresentationFrameResource>().and_then(|f| most_urgent(&f.current, live))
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
    let mut roots = world.query::<(&ProductionCreatureAssemblyRoot, &Fvr03ProductionVoxelCreatureMarker)>();
    let mut matches = roots.iter(world).filter(|(root, _)| root.stable_id == id);
    matches.next().is_some_and(|(root, marker)| root.organism_id == organism && marker.stable_id == id)
        && matches.next().is_none()
}

pub(crate) fn collect_input(world: &mut World) {
    let blocked = world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|s| s.debug_mode)
        || world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state)
        || world.query_filtered::<&Window, With<PrimaryWindow>>().iter(world).next().is_some_and(|w| !w.focused);
    #[cfg(feature = "gpu-runtime")]
    let blocked = blocked
        || world.get_resource::<ProductionConversationLineageUiState>().is_some_and(|s| s.blocks_world_shortcuts());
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
            // The button has gone away. Its release still belongs to the HUD.
            input.pointer |= world.resource::<ButtonInput<MouseButton>>().just_released(MouseButton::Left);
            input.kiln_press = false;
        }
        #[cfg(feature = "gpu-runtime")]
        if let Some(Control::FindOffer(id)) = action {
            // Capture even a stale press, but never let it find a different gift.
            let current = world.get_resource::<care_dock::State>().and_then(|dock| dock.active_offer(world));
            action = (current == Some(id)
                && ordinary_world_input(world)
                && world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|ux| !ux.show_help))
            .then_some(Control::FindGift);
        }
        #[cfg(feature = "gpu-runtime")]
        if let Some(control @ (Control::FindRecipient(..) | Control::FindAwake(..))) = action {
            input.action = None;
            // Keep even a stale press captured. Never defer it to a later world.
            #[cfg(feature = "production-voxel-frontend")]
            if world.query_filtered::<Entity, With<shaper::notice::Notice>>().iter(world).next().is_some() {
                return;
            }
            if let Some(owner) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() {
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
        #[cfg(feature = "gpu-runtime")]
        if let Some(Control::FindListener(id, organism, _)) = action {
            // Keep the press captured even if the caption or live body changed before input.
            let current = world.get_resource::<care_dock::State>().and_then(|dock| dock.active_listener(world));
            let live = world.get_non_send::<ProductionGpuBrainRuntimeResource>().map(|r| r.runtime.world());
            if current != action || (live.is_some() && selected_name(live, id, organism, None).is_none()) {
                action = None;
            }
            #[cfg(feature = "production-voxel-frontend")]
            if world.query_filtered::<Entity, With<shaper::notice::Notice>>().iter(world).next().is_some() {
                action = None;
            }
        }
        #[cfg(feature = "production-voxel-frontend")]
        if let Some(Control::FindKiln(notice)) = action {
            // Even an expired shortcut owns the press. Never replay it on a later frame.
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
            if input.page == guide::Page::Island
                && world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|ux| ux.show_help)
                && ordinary_world_input(world)
            {
                match request {
                    Control::FindStation(station) => workshop::find(world, station),
                    Control::FindDraft => workshop::find_draft(world),
                    Control::NextDraft => workshop::next_draft(world),
                    _ => unreachable!(),
                }
            }
            return;
        }
        if !blocked && world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|ux| ux.show_help) {
            guide::scroll(world, &mut action);
        }
        if action == Some(Control::BioLens) {
            input.bio_lens_open = !input.bio_lens_open;
            input.action = None;
        } else if let Some(Control::Guide(page)) = action {
            input.page = page;
            input.action = None;
        } else if matches!(action, Some(Control::Help | Control::CloseGuide)) {
            if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
                ux.show_help = action == Some(Control::Help) && !ux.show_help;
            }
            input.action = None;
        } else {
            input.action = action;
        }
    });
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn recipient_tile(world: &mut World, control: Control) -> Option<VoxelTileCoord> {
    let (Control::FindRecipient(_, id, organism) | Control::FindAwake(id, organism, _)) = control else {
        return None;
    };
    // Generic Find can fall back to the first resident. These buttons promise a specific body.
    world
        .query::<(&ProductionCreatureAssemblyRoot, &Fvr03ProductionVoxelCreatureMarker)>()
        .iter(world)
        .find(|(r, m)| r.stable_id == id && m.stable_id == id && r.organism_id == organism)
        .map(|(_, m)| m.tile)
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn focus_recipient(world: &mut World, control: Control) {
    let (Control::FindRecipient(_, id, _) | Control::FindAwake(id, _, _)) = control else { return };
    let Some(tile) = recipient_tile(world, control) else { return };
    world.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        tile: Some(tile),
        chunk: VoxelChunkCoord::for_tile(16, tile),
    });
    *world.resource_mut::<Fvr04ProductionCreatureFollowResource>() =
        Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: Some(id) };
    if world.get_resource::<creature_grounding::SelectedTerrain>().is_some_and(|t| island::is_v2(&t.0)) {
        for mut projection in
            world.query_filtered::<&mut Projection, With<Fvr03ProductionVoxelCamera>>().iter_mut(world)
        {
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
        let obj = canonical.entity(stable_id)?;
        let rec = canonical.organism_registry().get(organism_id)?;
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

fn set_text<M: Component>(world: &mut World, value: &str) {
    for mut text in world.query_filtered::<&mut Text, With<M>>().iter_mut(world) {
        set_text_if_changed(&mut text, value);
    }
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
    // The symbol and verb both describe what a click will do.
    let glyph = world.resource::<Icons>().0[action].clone();
    for mut icon in world.query_filtered::<&mut ImageNode, With<PauseIcon>>().iter_mut(world) {
        if icon.image != glyph {
            icon.image = glyph.clone();
        }
    }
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
            label.push_str(" (");
            label.push_str(key.label());
            label.push(')');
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

// Reserve the longer caption even while running so a click never moves the next target.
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
    // Leave the urgent pill room on the first row, above the care notice.
    let available = size.x - 2.0 * margin.x;
    // Allow for the day counter growing to four digits, plus the 8px gap before the alert.
    let compact = available < 730.0;
    let alert_limit = Val::Px((available - 448.0).clamp(96.0, 180.0));
    let (strip, parent, mut node) =
        world.query_filtered::<(Entity, &ChildOf, &mut Node), With<Strip>>().iter_mut(world).next()?;
    let row = parent.parent();
    let strip_hidden = node.display == Display::None;
    let gap = Val::Px(if compact { 1.0 } else { 2.0 });
    let pad = UiRect::axes(Val::Px(if compact { 4.0 } else { 8.0 }), Val::Px(4.0));
    if node.column_gap != gap || node.padding != pad {
        node.column_gap = gap;
        node.padding = pad;
    }
    let mut row = world.get_mut::<Node>(row)?;
    let (side, top) = (Val::Px(margin.x), Val::Px(margin.y));
    if row.left != side || row.right != side || row.top != top {
        row.left = side;
        row.right = side;
        row.top = top;
    }
    for (control, p, mut n) in world.query::<(&Control, &ChildOf, &mut Node)>().iter_mut(world) {
        if p.parent() == strip {
            let width = Val::Px(strip_width(*control, compact));
            if n.width != width {
                n.width = width;
            }
        } else if *control == Control::Urgent {
            // A wrapped pill still needs room to its left for the right-aligned tip.
            let left = if compact && !strip_hidden { Val::Auto } else { px(0) };
            if n.max_width != alert_limit || n.margin.left != left {
                n.max_width = alert_limit;
                n.margin.left = left;
            }
        }
    }
    for mut tip in world.query_filtered::<&mut Node, With<AlertTipPanel>>().iter_mut(world) {
        let width = px(available.clamp(0., 238.));
        let (left, right) = if strip_hidden { (px(0), Val::Auto) } else { (Val::Auto, px(0)) };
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
        let hc = world.resource::<Fvr05ProductionUxStateResource>().settings.preferences.high_contrast;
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
            if card {
                let left = Val::Px(12.0 + inset.x);
                if node.left != left {
                    node.left = left;
                }
            }
        }
        let (active, enabled) = if card {
            let bottom = Val::Px(card_bottom);
            if node.bottom != bottom {
                node.bottom = bottom;
            }
            (card_visible, show_card)
        } else if strip {
            (!debug, show_strip)
        } else {
            (!debug && has_alert, true)
        };
        let show = active && enabled;
        vis.set_if_neq(if show { Visibility::Inherited } else { Visibility::Hidden });
        set_display_if_changed(&mut node, if show { Display::Flex } else { Display::None });
        if acc.is_hidden() == show {
            if show {
                acc.clear_hidden();
            } else {
                acc.set_hidden();
            }
        }
        if !active {
            int.set_if_neq(UiPointer::None);
        }
    }
    sync_strip(world, size, inset)
}

pub(super) fn sync(world: &mut World) {
    world.init_resource::<HudSyncCache>();
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let (debug, paused, speed) = (ux.debug_mode, ux.settings.paused, ux.settings.playback_mode());
    let selected = world
        .resource::<Fvr03ProductionVoxelSelectionResource>()
        .selected
        .filter(|r| r.kind == StableVoxelRefKind::Creature)
        .and_then(|r| r.stable_id);
    let follow = world
        .get_resource::<Fvr04ProductionCreatureFollowResource>()
        .is_some_and(|f| f.enabled && f.target_stable_id == selected);
    let frame = world.get_resource::<LiveBrainPresentationFrameResource>().map(|f| &f.current);
    #[cfg(feature = "gpu-runtime")]
    let canonical = world.get_non_send::<ProductionGpuBrainRuntimeResource>().map(|r| r.runtime.world());
    #[cfg(not(feature = "gpu-runtime"))]
    let canonical = None;
    let tick = frame.map_or(alife_core::Tick::new(0), |f| f.authoritative_world_tick);
    let row = selected.and_then(|id| frame?.organism(id)).filter(|r| valid_row(r.world_entity_id, r.organism_id, r));
    let name = row.and_then(|r| selected_name(canonical, r.world_entity_id, r.organism_id, Some(r)));
    let values = QUANTITIES.map(|q| row.and_then(|r| q.value(r)));
    let bio_lens_open = world.resource::<HudInput>().bio_lens_open;
    let bio_snapshot = row.filter(|_| bio_lens_open).map(BioLensSnapshot::new);
    let (stage, age) = row.map_or(("—", "—".to_string()), |r| stage_and_age(r, tick));
    let asleep = row.is_some_and(|r| r.body.sleeping);
    let settings = world.get_resource::<settings_runtime::PlayerSettingsState>().map(|s| s.live_preview());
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
    // Camera-only shortcuts between ticks read this ID without running collect_input.
    let target = alert.as_ref().filter(|a| matching_alert_root(world, a.id, a.organism)).map(|a| a.id);
    world.resource_mut::<HudInput>().urgent = target;

    let size = menu::ui_layout_size(world);
    let dock = care_dock::dock_size(size);
    let inset = care_dock::safe_inset(world, size);
    // Shaper replaces the care dock. Use the same corner as the hit targets,
    // including the taller picture rows on Buildings and Grow.
    #[cfg(feature = "production-voxel-frontend")]
    let tray = world.get_resource::<shaper::Tray>().and_then(|t| t.open_origin(size));
    #[cfg(not(feature = "production-voxel-frontend"))]
    let tray: Option<Vec2> = None;
    let gap = tray.map_or((size.x - dock.x) * 0.5, |origin| origin.x);
    let card_right = inset.x + CARD_WIDTH + 12.;
    let stack_card = gap < card_right + 8.;
    let stack_bio = bio_lens_open && gap < card_right + 8. + BIO_WIDTH + 8.;
    let above = if stack_card || stack_bio {
        let top = care_dock::occupied_top(world, size);
        size.y - tray.map_or(top, |origin| top.min(origin.y)) + 8.
    } else {
        0.
    };
    let card_bottom = if stack_card { above } else { 12. + inset.y };
    let beside = card_right + 8. + BIO_WIDTH <= size.x - inset.x - 12.;
    let (bio_left, bio_bottom) = if beside {
        (card_right + 8., if stack_bio { above } else { card_bottom })
    } else {
        (inset.x + 12., card_bottom + CARD_HEIGHT + 8.)
    };
    let hide_hud = debug || station_open(world);
    let card_visible = !hide_hud && name.is_some() && size.y >= card_bottom + CARD_HEIGHT + 55. + inset.y;
    // Let the eight rows share the remaining space on short, scaled HUDs.
    let bio_height = (size.y - bio_bottom - 55. - inset.y).min(BIO_HEIGHT);
    let bio_visible = card_visible
        && bio_lens_open
        && bio_height >= CARD_HEIGHT
        && size.x >= bio_left + BIO_WIDTH + inset.x
        && world
            .get_resource::<settings_runtime::PlayerSettingsState>()
            .is_none_or(|s| s.live_preview().interface.show_creature_panel);
    let strip = sync_panels(world, size, hide_hud, card_visible, card_bottom, inset, alert.is_some());
    let (guide_open, guide_pages) = guide::sync(world, size, hide_hud);
    let guide_page = world.resource::<HudInput>().page;
    #[cfg(feature = "production-voxel-frontend")]
    let drafts = if guide_open && guide_page == guide::Page::Island { workshop::draft_count(world) } else { 0 };

    // Use the panels that made it into this frame, including the compact
    // drawer and the card stacked above a picker. A hidden panel reserves nothing.
    let show_card = card_visible
        && world
            .get_resource::<settings_runtime::PlayerSettingsState>()
            .is_none_or(|s| s.live_preview().interface.show_creature_panel);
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
        set_display_if_changed(&mut node, if bio_visible { Display::Flex } else { Display::None });
        if let Some(bio) = bio_snapshot.as_ref().filter(|_| bio_visible) {
            if acc.description() != Some(bio.description.as_str()) {
                acc.set_description(bio.description.as_str());
            }
        }
        let b = Val::Px(bio_bottom);
        let left = px(bio_left);
        if bio_visible && node.height != px(bio_height) {
            node.height = px(bio_height);
        }
        if node.bottom != b || node.left != left {
            node.bottom = b;
            node.left = left;
        }
        vis.set_if_neq(if bio_visible { Visibility::Inherited } else { Visibility::Hidden });
        if acc.is_hidden() == bio_visible {
            if bio_visible {
                acc.clear_hidden();
            } else {
                acc.set_hidden();
            }
        }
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
        // skin::text is decorative. Expose readings through their named groups too.
        let readings = BIO_CHANNELS.map(|ch| ch.reading(bio.values[ch as usize]));
        for (label, mut text) in world.query::<(&BioLensValue, &mut Text)>().iter_mut(world) {
            set_text_if_changed(&mut text, &readings[label.0 as usize]);
        }
        for (cell, mut acc) in world.query::<(&BioLensCell, &mut AccessibilityNode)>().iter_mut(world) {
            let reading = readings[cell.0 as usize].as_str();
            if acc.description() != Some(reading) {
                acc.set_description(reading);
            }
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

    // Day, Phase & Weather (change-guarded!)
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
        if cache.day_num != day_num || cache.phase != phase || cache.weather != weather {
            cache.day_num = day_num;
            cache.phase = phase;
            cache.weather = weather;
            true
        } else {
            false
        }
    };
    if climate_changed {
        let day = format!("Day {day_num}");
        set_text::<Day>(world, &day);
        set_text::<PhaseTip>(world, phase);
        set_text::<WeatherTip>(world, weather);
        let strip_desc = format!("{day}. {phase}. {weather}.");
        for mut desc in world.query_filtered::<&mut AccessibilityNode, With<Strip>>().iter_mut(world) {
            desc.set_description(strip_desc.as_str());
        }
        let icons = &world.resource::<Icons>().0;
        let daylight = icons[if phase == "Night" { "Moon" } else { "Sun" }].clone();
        let weather_icon = icons[weather_glyph].clone();
        for mut icon in world.query_filtered::<&mut ImageNode, With<Daylight>>().iter_mut(world) {
            if icon.image != daylight {
                icon.image = daylight.clone();
            }
        }
        for mut icon in world.query_filtered::<&mut ImageNode, With<WeatherGlyph>>().iter_mut(world) {
            if icon.image != weather_icon {
                icon.image = weather_icon.clone();
            }
            icon.color = if climate.is_some() { skin::INK } else { skin::SEAM };
        }
        for mut badge in world.query_filtered::<&mut AccessibilityNode, With<WeatherBadge>>().iter_mut(world) {
            badge.set_label(weather);
        }
    }

    for mut vis in world.query_filtered::<&mut Visibility, With<SleepBadge>>().iter_mut(world) {
        vis.set_if_neq(if card_visible && asleep { Visibility::Inherited } else { Visibility::Hidden });
    }
    let card_desc = if card_visible {
        let sleep = if asleep { " Asleep." } else { "" };
        format!("{stage}. {age}.{sleep}")
    } else {
        String::new()
    };
    if world.resource::<HudSyncCache>().card_desc != card_desc {
        for mut desc in world.query_filtered::<&mut AccessibilityNode, With<Card>>().iter_mut(world) {
            if card_desc.is_empty() {
                desc.clear_description();
            } else {
                desc.set_description(card_desc.as_str());
            }
        }
        world.resource_mut::<HudSyncCache>().card_desc = card_desc;
    }
    set_text::<Stage>(world, stage);
    set_text::<Age>(world, &age);
    set_text::<NameText>(world, name.as_deref().unwrap_or(""));

    sync_playback_labels(world, paused);

    // Shortcut labels (only update AccessKit labels when keybinds change!)
    use crate::player_settings::GameAction as GA;
    let kl = |a: GA, def: &'static str| {
        world.get_resource::<super::settings_runtime::PlayerSettingsState>().map_or(def, |s| s.first_key_label(a))
    };
    let binding = |a: GA| {
        let slot = a.default_slot();
        kl(a, slot.primary.or(slot.secondary).map_or("Unbound", BindableKey::label))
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
        if cache.shortcut_sig != shortcuts {
            cache.shortcut_sig = shortcuts;
            true
        } else {
            false
        }
    };

    let has_alert = alert.is_some();
    if let Some(key) = alert {
        if shortcuts_changed || world.resource::<HudSyncCache>().alert_key.as_ref() != Some(&key) {
            set_text::<AlertName>(world, &key.name);
            let handle = world.resource::<Icons>().0[key.need.label()].clone();
            for mut img in world.query_filtered::<&mut ImageNode, With<AlertIcon>>().iter_mut(world) {
                if img.image != handle {
                    img.image = handle.clone();
                }
                img.color = skin::CORAL;
            }
            let mut title = format!("Urgent {}", key.need.label());
            if !key.reason.is_empty() {
                title.push_str(" · ");
                title.push_str(key.reason);
            }
            title.push_str(". Select");
            append_binding(&mut title, shortcuts[0]);
            let label = format!("{}. {title}", key.name);
            let advice = key.hints.then(|| key.guidance(shortcuts[10], shortcuts[11]));
            let tip = advice.as_ref().map_or_else(String::new, |a| format!("{title}\n{a}"));
            set_text::<AlertTip>(world, &tip);
            for mut n in world.query_filtered::<&mut AccessibilityNode, With<Alert>>().iter_mut(world) {
                n.set_label(label.as_str());
                if let Some(advice) = &advice {
                    n.set_description(advice.as_str());
                } else {
                    n.clear_description();
                }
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
        vis.set_if_neq(if values[u.0 as usize].is_some() { Visibility::Hidden } else { Visibility::Inherited });
    }
    for (m, mut acc) in world.query::<(&Meter, &mut AccessibilityNode)>().iter_mut(world) {
        if acc.is_hidden() == card_visible {
            if card_visible {
                acc.clear_hidden();
            } else {
                acc.set_hidden();
            }
        }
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
                Control::Map => Some(format!("Island map. {}.", shortcuts[1])),
                Control::Family => Some(format!("Family tree. {}.", shortcuts[2])),
                Control::Garden => Some(format!("Garden survey. {}.", shortcuts[3])),
                Control::Photos => Some(format!("Open photo album. Take a photo with {}.", shortcuts[4])),
                Control::Follow => Some(format!("Follow selected creature. {}.", shortcuts[5])),
                Control::Talk => Some(format!("Open speech composer. {}.", shortcuts[6])),
                Control::Next => Some(format!("Next creature. {}.", shortcuts[7])),
                Control::Find => Some(format!("Find selected creature. {}.", shortcuts[8])),
                Control::Help => Some(format!("Open or close the field guide. {}.", shortcuts[9])),
                _ => None,
            };
            if let Some(l) = lbl { acc.set_label(l); }
        }
        let visible = match ctrl {
            Control::Find | Control::Follow | Control::Talk | Control::Next | Control::BioLens => card_visible,
            Control::Guide(_) | Control::CloseGuide => guide_open,
            Control::GuideUp | Control::GuideDown => {
                let enabled = guide_pages.can_move(*ctrl);
                if acc.is_disabled() == enabled {
                    if enabled { acc.clear_disabled(); } else { acc.set_disabled(); }
                }
                guide_pages.visible()
            }
            #[cfg(feature = "gpu-runtime")]
            Control::FindGift => guide_open && guide_page == guide::Page::Care,
            // The care notice owns these buttons, including accessibility while covered.
            #[cfg(feature = "gpu-runtime")]
            Control::FindOffer(_) | Control::FindListener(..) | Control::FindRecipient(..) | Control::FindAwake(..) => !acc.is_hidden(),
            #[cfg(feature = "production-voxel-frontend")]
            Control::FindStation(_) => guide_open && guide_page == guide::Page::Island,
            #[cfg(feature = "production-voxel-frontend")]
            Control::FindDraft => drafts > 0,
            #[cfg(feature = "production-voxel-frontend")]
            Control::NextDraft => drafts > 1,
            Control::Family => parent.is_some_and(|p| Some(p.parent()) == strip && !debug || card_visible),
            Control::Urgent => true,
            _ => !debug,
        };
        if *ctrl != Control::Urgent && acc.is_hidden() == visible {
            if visible { acc.clear_hidden(); } else { acc.set_hidden(); }
        }
        let active = match ctrl {
            Control::Pause => paused,
            Control::Speed(m) => speed == *m,
            Control::Follow => follow,
            Control::Help => guide_open,
            Control::Guide(page) => *page == guide_page,
            Control::BioLens => bio_lens_open,
            _ => false,
        };
        if matches!(ctrl, Control::Pause | Control::Speed(_) | Control::Follow | Control::BioLens | Control::Help | Control::Guide(_)) {
            let toggled = if active { accesskit::Toggled::True } else { accesskit::Toggled::False };
            if acc.toggled() != Some(toggled) {
                acc.set_toggled(toggled);
            }
        }
        let at_end = matches!(ctrl, Control::GuideUp | Control::GuideDown) && acc.is_disabled();
        let bg = if at_end || (*ctrl == Control::Urgent && *i == UiPointer::None) { skin::PANEL } else if !active && *i == UiPointer::None && parent.is_some_and(|p| Some(p.parent()) == strip) { Color::NONE } else { skin::button_color(*i, active) };
        color.set_if_neq(BackgroundColor(bg));
        let rim = match ctrl {
            Control::Urgent => skin::CORAL,
            _ if at_end => Color::NONE,
            _ if active => skin::AMBER,
            _ if parent.is_some_and(|p| Some(p.parent()) == strip) => Color::NONE,
            _ => skin::SEAM,
        };
        border.set_if_neq(BorderColor::all(rim));
    }
    for mut acc in world.query_filtered::<&mut AccessibilityNode, With<RenameButton>>().iter_mut(world) {
        if card_visible {
            acc.clear_hidden();
            acc.set_label(format!("Rename {}. F2.", name.as_deref().unwrap_or("creature")));
        } else if !acc.is_hidden() {
            acc.set_hidden();
        }
    }
    apply_player_settings(world, hide_hud, has_alert, strip);
}

fn apply_player_settings(world: &mut World, debug: bool, has_alert: bool, strip: Option<Entity>) {
    let Some(settings) = world.get_resource::<super::settings_runtime::PlayerSettingsState>() else { return };
    let live = settings.live_preview();
    let show_corner = !debug && live.interface.show_status_bar && live.interface.show_corner_buttons;
    let cb_mode = live.accessibility.colorblind_mode;
    let cb_amt = f32::from(live.accessibility.colorblind_intensity_percent.min(100)) / 100.0;

    for (ctrl, mut node, mut vis, mut acc, parent) in world
        .query::<(&Control, &mut Node, &mut Visibility, &mut AccessibilityNode, Option<&ChildOf>)>()
        .iter_mut(world)
    {
        if parent.is_some_and(|p| Some(p.parent()) == strip)
            && matches!(ctrl, Control::Menu | Control::Photos | Control::Garden | Control::Map | Control::Help)
        {
            set_display_if_changed(&mut node, if show_corner { Display::Flex } else { Display::None });
            vis.set_if_neq(if show_corner { Visibility::Inherited } else { Visibility::Hidden });
            if acc.is_hidden() == show_corner {
                if show_corner {
                    acc.clear_hidden();
                } else {
                    acc.set_hidden();
                }
            }
        }
    }
    if cb_mode != crate::player_settings::ColorblindMode::Off && cb_amt > 0.0 {
        for mut bg in world.query_filtered::<&mut BackgroundColor, With<Fill>>().iter_mut(world) {
            if bg.0 != Color::NONE {
                let c = bg.0.to_srgba();
                let s = crate::player_settings::transform_color_rgb([c.red, c.green, c.blue], cb_mode, cb_amt);
                bg.set_if_neq(BackgroundColor(Color::srgba(s[0], s[1], s[2], c.alpha)));
            }
        }
        if has_alert {
            let u = skin::CORAL.to_srgba();
            let s = crate::player_settings::transform_color_rgb([u.red, u.green, u.blue], cb_mode, cb_amt);
            for mut icon in world.query_filtered::<&mut ImageNode, With<AlertIcon>>().iter_mut(world) {
                icon.color = Color::srgb(s[0], s[1], s[2]);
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
        #[cfg(feature = "gpu-runtime")]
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

// Only edit the thumbnail's visible set. The same animated meshes retain
// their normal scene visibility, lights and Studio / Kiln render layers.
pub(super) fn isolate_portrait(
    parents: Query<&ChildOf>,
    mut portraits: Query<(&PortraitCamera, &mut bevy::camera::visibility::VisibleEntities)>,
) {
    for (camera, mut visible) in &mut portraits {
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
        let root = world.get::<ProductionCreatureAssemblyRoot>(entity)?;
        (root.stable_id == id).then_some(entity)
    });
    for mut portrait in world.query::<&mut PortraitCamera>().iter_mut(world) {
        if portrait.0 != subject {
            portrait.0 = subject;
        }
    }
}

// The HUD selects the subject in Update. Read the completed pose alongside
// follow in PostUpdate, before Bevy propagates the cameras for this frame.
pub(super) fn frame_portrait(
    roots: Query<(&Transform, Option<&super::hearthling::HearthlingVisual>), Without<PortraitCamera>>,
    #[cfg(feature = "production-voxel-frontend")] rigs: PortraitRigs,
    mut cameras: Query<(&PortraitCamera, &mut Camera, &mut Transform, &mut Projection)>,
) {
    for (portrait, mut cam, mut pose, mut projection) in &mut cameras {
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
        if cam.is_active != framing.is_some() {
            cam.is_active = framing.is_some();
        }
        if let Some((f, near, far)) = framing {
            pose.set_if_neq(f);
            if matches!(&*projection, Projection::Perspective(lens) if lens.near != near || lens.far != far) {
                if let Projection::Perspective(lens) = &mut *projection {
                    lens.near = near;
                    lens.far = far;
                }
            }
        }
    }
}
