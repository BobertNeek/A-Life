//! Selected Hearthling readout, sanctuary controls, and evidence-backed alerts.
use super::{parchment as paper, *};
use accesskit::{Action as AccessibleAction, Role};
use alife_world::{
    HeadlessWorld, PlayerCareKind, PlayerCareReceipt, PlayerFamiliarity, PresentationEvidence,
};
use bevy::{
    a11y::{AccessibilityNode, ActionRequest},
    ecs::message::MessageCursor,
    prelude::*,
    ui::{BorderColor, FocusPolicy, UiRect},
};

const DAY_TICKS: u64 = 19_200;
const CARD_WIDTH: f32 = 248.;
const CARD_HEIGHT: f32 = 158.;

#[derive(Clone, Copy, Debug, Component, PartialEq, Eq)]
enum Quantity {
    Hunger,
    Energy,
    Warmth,
    Health,
    Mood,
}
const QUANTITIES: [Quantity; 5] = [
    Quantity::Hunger,
    Quantity::Energy,
    Quantity::Warmth,
    Quantity::Health,
    Quantity::Mood,
];

impl Quantity {
    fn label(self) -> &'static str {
        match self {
            Self::Hunger => "Hunger",
            Self::Energy => "Energy",
            Self::Warmth => "Warmth",
            Self::Health => "Health",
            Self::Mood => "Mood",
        }
    }

    fn value(self, row: &WorldOrganismPresentationRow) -> Option<f32> {
        let measured = normalized(match self {
            Self::Hunger => row.biochemistry.homeostasis.drives.hunger,
            Self::Energy => row.body.energy,
            Self::Health => row.body.health,
            Self::Warmth => row.island_vitals?.warmth,
            Self::Mood => row.island_vitals?.mood,
        })?;
        Some(if self == Self::Hunger {
            1. - measured
        } else {
            measured
        })
    }

    fn fill(fullness: f32) -> Color {
        match 1. - fullness {
            v if v >= 0.8 => paper::CORAL,
            v if v >= 0.65 => paper::AMBER,
            _ => paper::SAGE,
        }
    }
}

fn normalized(value: f32) -> Option<f32> {
    (value.is_finite() && (0.0..=1.0).contains(&value)).then_some(value)
}

pub(super) fn urgent_need(row: &WorldOrganismPresentationRow) -> Option<(&'static str, f32)> {
    if !valid_row(row.world_entity_id, row.organism_id, row) {
        return None;
    }
    let pain = normalized(row.biochemistry.homeostasis.drives.pain).unwrap_or(0.);
    [Quantity::Hunger, Quantity::Warmth, Quantity::Health]
        .into_iter()
        .filter_map(|need| {
            let deficit = need.value(row).map_or(0., |fullness| 1. - fullness);
            let severity = if need == Quantity::Health {
                deficit.max(pain)
            } else {
                deficit
            };
            (severity >= 0.8).then_some((need.label(), severity))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

/// DEBUG-ONLY inspector line for the selected creature's last observed
/// player care. Never wired into the user-facing HUD: the game shows the
/// creature's response (a nod or flinch, and its own word above it), not
/// ticks and decimals. One kind shows only its kind-relevant channel:
/// praise and scold move the praise signal, pet and slap move loneliness.
/// A mixed set names every kind and shows both channels — the debug line
/// is where the exact set lives. No receipt is UNKNOWN, never a definite
/// absence — a save from before receipts existed reads exactly the same
/// way, so the line says "unknown" and never "none yet" or "felt nothing".
pub(super) fn debug_care_line(care: &PresentationEvidence<PlayerCareReceipt>) -> String {
    match care {
        PresentationEvidence::Unknown => "care: unknown (no receipt recorded)".to_string(),
        PresentationEvidence::Observed { value, .. } => {
            let words: Vec<&str> = value
                .kinds
                .iter()
                .map(|kind| match kind {
                    PlayerCareKind::Pet => "Petted",
                    PlayerCareKind::Praise => "Praised",
                    PlayerCareKind::Scold => "Scolded",
                    PlayerCareKind::Slap => "Slapped",
                })
                .collect();
            let label = words.join(" and ");
            let mut channels = Vec::new();
            if value.kinds.contains(PlayerCareKind::Praise) {
                channels.push(format!(
                    "praise {:.2} to {:.2}",
                    value.praise_signal_before, value.praise_signal_after
                ));
            }
            if value.kinds.contains(PlayerCareKind::Pet) {
                channels.push(format!(
                    "loneliness {:.2} to {:.2}",
                    value.loneliness_before, value.loneliness_after
                ));
            }
            let applied = format!("{label}, applied at tick {}", value.applied_tick.raw());
            // These are whole-tick observations, not isolated causal effects
            // of player care. The receipt does not measure the negative
            // channels (disapproval/fear or damage/pain), so do not substitute
            // praise or loneliness as a scold/slap response.
            if channels.is_empty() {
                applied
            } else {
                format!("{applied}, whole-tick snapshots: {}", channels.join(", "))
            }
        }
    }
}
/// DEBUG-ONLY inspector line for the selected creature's familiarity.
/// Never wired into the user-facing HUD: the game shows the disposition
/// (the creature's resting head and ears, and its meter), not the band
/// and decimals. No record is UNKNOWN, never a definite absence — a save
/// from before familiarity existed reads exactly the same way, so the
/// line says "unknown" and never "stranger".
pub(super) fn debug_familiarity_line(
    familiarity: &PresentationEvidence<PlayerFamiliarity>,
) -> String {
    match familiarity {
        PresentationEvidence::Unknown => {
            "familiarity: unknown (no interaction history)".to_string()
        }
        PresentationEvidence::Observed { value, .. } => {
            format!(
                "familiarity: {} ({:.2}, {} interactions, last at tick {})",
                value.band().label(),
                value.value,
                value.interactions,
                value.last_interaction_tick.raw()
            )
        }
    }
}
fn valid_row(
    stable_id: WorldEntityId,
    organism_id: OrganismId,
    row: &WorldOrganismPresentationRow,
) -> bool {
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
struct Stage;
#[derive(Component)]
struct Age;
#[derive(Component)]
struct NameText;
#[derive(Component)]
struct AlertName;
#[derive(Component)]
struct Portrait;
#[derive(Component)]
struct PortraitCamera;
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
struct BioLensPlasticity;
#[derive(Component)]
struct BioLensFill(BioChannel);
#[derive(Component)]
struct BioLensValue(BioChannel);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BioChannel {
    Pain,
    Fear,
    Temp,
    Hunger,
    Fatigue,
    Repro,
    Lonely,
    Curiosity,
    Boredom,
    Atp,
    Ext1Retired,
    Adrenaline,
    Cortisol,
    Dopamine,
    Oxytocin,
    Serotonin,
}

const BIO_CHANNELS: [BioChannel; 16] = [
    BioChannel::Pain,
    BioChannel::Fear,
    BioChannel::Temp,
    BioChannel::Hunger,
    BioChannel::Fatigue,
    BioChannel::Repro,
    BioChannel::Lonely,
    BioChannel::Curiosity,
    BioChannel::Boredom,
    BioChannel::Atp,
    BioChannel::Ext1Retired,
    BioChannel::Adrenaline,
    BioChannel::Cortisol,
    BioChannel::Dopamine,
    BioChannel::Oxytocin,
    BioChannel::Serotonin,
];

impl BioChannel {
    const fn label(self) -> &'static str {
        match self {
            Self::Pain => "n257 Pain",
            Self::Fear => "n260 Fear",
            Self::Temp => "n258 Temp",
            Self::Hunger => "n256 Hung",
            Self::Fatigue => "n259 Fatg",
            Self::Repro => "n264 Repr",
            Self::Lonely => "n261 Lone",
            Self::Curiosity => "n262 Curi",
            Self::Boredom => "n265 Bore",
            Self::Atp => "n263 ATP",
            Self::Ext1Retired => "n266 Ret",
            Self::Adrenaline => "n267 Adrn",
            Self::Cortisol => "n268 Cort",
            Self::Dopamine => "n269 Dopa",
            Self::Oxytocin => "n270 Oxy",
            Self::Serotonin => "n271 Sero",
        }
    }

    fn value(self, row: &WorldOrganismPresentationRow) -> Option<f32> {
        let d = &row.biochemistry.homeostasis.drives;
        let h = &row.biochemistry.homeostasis.hormones;
        let raw = match self {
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
            Self::Ext1Retired => return None,
            Self::Adrenaline => h.adrenaline,
            Self::Cortisol => h.cortisol,
            Self::Dopamine => h.dopamine,
            Self::Oxytocin => h.oxytocin,
            Self::Serotonin => h.serotonin,
        };
        normalized(raw)
    }

    fn band_color(self, value: f32) -> Color {
        match self {
            Self::Ext1Retired => paper::STONE,
            Self::Atp => {
                if value < 0.15 {
                    paper::CORAL
                } else if value < 0.35 {
                    paper::AMBER
                } else {
                    paper::SAGE
                }
            }
            Self::Dopamine | Self::Oxytocin | Self::Serotonin => {
                if value >= 0.55 {
                    paper::SAGE
                } else if value >= 0.25 {
                    paper::AMBER
                } else {
                    paper::STONE
                }
            }
            _ => {
                if value >= 0.80 {
                    paper::CORAL
                } else if value >= 0.55 {
                    paper::AMBER
                } else if value >= 0.25 {
                    paper::WALNUT
                } else {
                    paper::SAGE
                }
            }
        }
    }
}

fn bio_lens_plasticity_summary(row: &WorldOrganismPresentationRow) -> String {
    let dev = row.biochemistry.development;
    if dev.critical_period_active {
        format!(
            "Critical Period (+{:.2} bias · mat {:.0}%)",
            dev.critical_period_plasticity_bias,
            (dev.maturation.clamp(0.0, 1.0)) * 100.0
        )
    } else {
        format!(
            "Adult Stabilized (mat {:.0}%)",
            (dev.maturation.clamp(0.0, 1.0)) * 100.0
        )
    }
}

#[derive(Clone, Copy, Debug, Component, PartialEq, Eq)]
pub(crate) enum Control {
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
    Menu,
}
#[derive(Default, Resource)]
pub(crate) struct HudInput {
    pub(crate) action: Option<Control>,
    pub(super) pointer: bool,
    pub(super) urgent: Option<WorldEntityId>,
    pub(super) bio_lens_open: bool,
    pub(super) held: bool,
    pub(super) deferred_panel: Option<Control>,
    reader: MessageCursor<ActionRequest>,
}
#[derive(Resource)]
struct Icons(BTreeMap<&'static str, Handle<Image>>);

const EMBEDDED: &[(&str, &[u8])] = &[
    (
        "Hunger",
        include_bytes!("../../../../assets/ui/status_hud/hunger.png"),
    ),
    (
        "Energy",
        include_bytes!("../../../../assets/ui/status_hud/energy.png"),
    ),
    (
        "Health",
        include_bytes!("../../../../assets/ui/status_hud/familiarity.png"),
    ),
    (
        "Portrait",
        include_bytes!("../../../../assets/ui/kinship/cameo.png"),
    ),
    (
        "Talk",
        include_bytes!("../../../../assets/ui/care_dock/speech.png"),
    ),
    (
        "Family",
        include_bytes!("../../../../assets/ui/kinship/family.png"),
    ),
    (
        "Next",
        include_bytes!("../../../../assets/ui/kinship/next.png"),
    ),
    (
        "Pause",
        include_bytes!("../../../../assets/ui/status_hud/paused.png"),
    ),
    (
        "Garden",
        include_bytes!("../../../../assets/ui/orchard/sow.png"),
    ),
    (
        "Photos",
        include_bytes!("../../../../assets/ui/field_camera/shutter.png"),
    ),
];

fn root(world: &mut World, marker: impl Component, node: Node, role: Role, label: &str) -> Entity {
    world
        .spawn((
            marker,
            node,
            Interaction::None,
            FocusPolicy::Block,
            paper::label(role, label),
            BorderColor::all(paper::WALNUT),
            BackgroundColor(paper::PAPER),
            GlobalZIndex(60),
        ))
        .id()
}

fn control(
    world: &mut World,
    parent: Entity,
    icons: &Icons,
    action: Control,
    label: &str,
    accessible: &str,
    width: f32,
    below: bool,
) -> Entity {
    let entity = world
        .spawn((
            action,
            paper::button(width, 26.),
            ChildOf(parent),
            Interaction::None,
            FocusPolicy::Block,
            paper::label(Role::Button, accessible),
            BackgroundColor(paper::WELL),
            BorderColor::all(Color::NONE),
        ))
        .id();
    if let Some(image) = icons.0.get(label) {
        world.spawn((paper::icon(image.clone(), 16.), ChildOf(entity)));
    } else if label != "Urgent" {
        world.spawn((paper::text(label, 13.), ChildOf(entity)));
    }
    paper::tooltip(world, entity, label, below);
    entity
}

fn divider(world: &mut World, parent: Entity) {
    world.spawn((
        Node {
            width: Val::Px(1.),
            height: Val::Px(19.),
            ..default()
        },
        BackgroundColor(paper::STONE),
        paper::decoration(),
        ChildOf(parent),
    ));
}

pub(super) fn spawn(world: &mut World) {
    world.init_resource::<HudInput>();
    world.init_resource::<Assets<Image>>();
    let mut icons = Icons(
        EMBEDDED
            .iter()
            .map(|&(name, bytes)| (name, care_dock::decode_png(world, bytes)))
            .collect(),
    );
    icons.0.extend(super::parchment_glyphs::load(world));

    // Only the painted panels should intercept the hand. Let flex layout
    // measure the day label and controls, then wrap a separate urgent alert.
    let top_row = world
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(12.),
                right: Val::Px(12.),
                top: Val::Px(12.),
                flex_wrap: FlexWrap::Wrap,
                align_items: AlignItems::FlexStart,
                column_gap: Val::Px(8.),
                row_gap: Val::Px(8.),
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
            max_width: Val::Percent(100.),
            min_height: Val::Px(40.),
            flex_wrap: FlexWrap::Wrap,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            column_gap: Val::Px(2.),
            row_gap: Val::Px(4.),
            padding: UiRect::axes(Val::Px(8.), Val::Px(4.)),
            ..paper::border(2., 12.)
        },
        Role::Toolbar,
        "Sanctuary",
    );
    world.entity_mut(strip).insert(ChildOf(top_row));
    world.spawn((
        Day,
        paper::text("Day 1", 14.),
        TextLayout::new_with_no_wrap(),
        ChildOf(strip),
    ));
    for (image, hint) in [("Sun", "Time"), ("Weather", "Weather")] {
        let badge = world
            .spawn((
                paper::button(25., 26.),
                Interaction::None,
                FocusPolicy::Pass,
                paper::label(
                    Role::Image,
                    if image == "Weather" {
                        "Weather unknown"
                    } else {
                        hint
                    },
                ),
                ChildOf(strip),
            ))
            .id();
        let mut glyph = ImageNode::new(icons.0[image].clone());
        glyph.color = if image == "Weather" {
            paper::STONE
        } else {
            paper::WALNUT
        };
        let entity = world
            .spawn((
                glyph,
                Node {
                    width: Val::Px(17.),
                    height: Val::Px(17.),
                    ..default()
                },
                paper::decoration(),
                ChildOf(badge),
            ))
            .id();
        if image == "Sun" {
            world.entity_mut(entity).insert(Daylight);
        } else {
            world.entity_mut(entity).insert(WeatherGlyph);
            world.entity_mut(badge).insert(WeatherBadge);
        }
        let tip = paper::tooltip(
            world,
            badge,
            if image == "Weather" {
                "Weather unknown"
            } else {
                hint
            },
            true,
        );
        if image == "Sun" {
            world.entity_mut(tip).insert(PhaseTip);
        } else {
            world.entity_mut(tip).insert(WeatherTip);
        }
    }
    divider(world, strip);
    use crate::ProductionRunMode::{FourX, OneX, TwoX};
    for (action, label, accessible, w) in [
        (Control::Pause, "Pause", "Pause or resume. Space.", 26.),
        (Control::Speed(OneX), "1x", "Normal speed. 1.", 26.),
        (Control::Speed(TwoX), "2x", "Double speed. 2.", 26.),
        (Control::Speed(FourX), "4x", "Quadruple speed. 4.", 26.),
    ] {
        control(world, strip, &icons, action, label, accessible, w, true);
    }
    divider(world, strip);
    for (action, label, accessible) in [
        (Control::Map, "Map", "Island map. M."),
        (Control::Family, "Family", "Family tree. Y."),
        (Control::Garden, "Garden", "Garden survey. F6."),
        (
            Control::Photos,
            "Photos",
            "Open photo album. Take a photo with F5.",
        ),
        (Control::Menu, "Menu", "Open player menu. Escape."),
    ] {
        control(world, strip, &icons, action, label, accessible, 28., true);
    }

    let card = root(
        world,
        Card,
        Node {
            position_type: PositionType::Absolute,
            bottom: Val::Px(12.),
            left: Val::Px(12.),
            width: Val::Px(CARD_WIDTH),
            height: Val::Px(CARD_HEIGHT),
            padding: UiRect::all(Val::Px(8.)),
            row_gap: Val::Px(5.),
            flex_direction: FlexDirection::Column,
            ..paper::border(2., 11.)
        },
        Role::Group,
        "Selected creature",
    );
    let header = world
        .spawn((
            paper::label(Role::Group, "Creature identity"),
            Node {
                height: Val::Px(30.),
                align_items: AlignItems::Center,
                column_gap: Val::Px(5.),
                ..default()
            },
            ChildOf(card),
        ))
        .id();
    world.spawn((
        Portrait,
        paper::icon(icons.0["Portrait"].clone(), 28.),
        ChildOf(header),
    ));
    let rename = world
        .spawn((
            RenameButton,
            paper::label(Role::Button, "Rename selected creature. F2."),
            Interaction::None,
            FocusPolicy::Block,
            Node {
                flex_grow: 1.,
                min_width: Val::Px(0.),
                max_width: Val::Px(102.),
                height: Val::Px(28.),
                align_items: AlignItems::Center,
                ..default()
            },
            ChildOf(header),
        ))
        .id();
    world.spawn((
        NameText,
        paper::text("", 15.),
        TextLayout::new_with_no_wrap(),
        Node {
            max_width: Val::Percent(100.),
            overflow: Overflow::clip_x(),
            ..default()
        },
        ChildOf(rename),
    ));
    paper::tooltip(world, rename, "Rename", true);
    let stage = world
        .spawn((
            Node {
                padding: UiRect::axes(Val::Px(6.), Val::Px(2.)),
                ..paper::border(1., 8.)
            },
            BackgroundColor(paper::WELL),
            BorderColor::all(paper::STONE),
            ChildOf(header),
        ))
        .id();
    world.spawn((
        Stage,
        paper::text("—", 12.),
        TextLayout::new_with_no_wrap(),
        ChildOf(stage),
    ));
    world.spawn((
        Age,
        paper::text("—", 12.),
        TextLayout::new_with_no_wrap(),
        ChildOf(header),
    ));

    for pair in QUANTITIES.chunks(2) {
        let row = world
            .spawn((
                paper::label(Role::Group, "Creature needs"),
                Node {
                    height: Val::Px(20.),
                    column_gap: Val::Px(8.),
                    ..default()
                },
                ChildOf(card),
            ))
            .id();
        for &quantity in pair {
            let meter = world
                .spawn((
                    Meter(quantity),
                    paper::label(Role::Meter, quantity.label()),
                    Interaction::None,
                    FocusPolicy::Pass,
                    Node {
                        width: Val::Px(110.),
                        column_gap: Val::Px(4.),
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    ChildOf(row),
                ))
                .id();
            world.spawn((
                paper::icon(icons.0[quantity.label()].clone(), 13.),
                ChildOf(meter),
            ));
            world.spawn((
                paper::text(quantity.label(), 12.),
                TextLayout::new_with_no_wrap(),
                ChildOf(meter),
            ));
            let track = world
                .spawn((
                    Node {
                        width: Val::Px(39.),
                        height: Val::Px(8.),
                        margin: UiRect::left(Val::Auto),
                        align_items: AlignItems::Center,
                        justify_content: JustifyContent::Center,
                        ..paper::border(1., 4.)
                    },
                    BorderColor::all(paper::STONE),
                    paper::decoration(),
                    ChildOf(meter),
                ))
                .id();
            world.spawn((
                Fill(quantity),
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.),
                    width: Val::Percent(0.),
                    height: Val::Percent(100.),
                    ..paper::border(0., 3.)
                },
                BackgroundColor(paper::SAGE),
                paper::decoration(),
                ChildOf(track),
            ));
            world.spawn((Unknown(quantity), paper::text("—", 9.), ChildOf(track)));
            paper::tooltip(world, meter, quantity.label(), false);
        }
    }
    let footer = world
        .spawn((
            paper::label(Role::Toolbar, "Creature controls"),
            Node {
                align_items: AlignItems::End,
                justify_content: JustifyContent::SpaceBetween,
                flex_grow: 1.,
                border: UiRect::top(Val::Px(1.)),
                ..default()
            },
            BorderColor::all(paper::STONE),
            ChildOf(card),
        ))
        .id();
    for (action, label, accessible) in [
        (Control::Follow, "Follow", "Follow selected creature. F."),
        (Control::Talk, "Talk", "Open speech composer. Enter."),
        (Control::Family, "Family", "Family tree. Y."),
        (Control::Next, "Next", "Next creature. Tab."),
        (
            Control::BioLens,
            "Bio",
            "Toggle Bio-Lens neurochemical drawer.",
        ),
    ] {
        let button = control(world, footer, &icons, action, label, accessible, 42., false);
        world
            .entity_mut(button)
            .insert(BorderColor::all(paper::STONE));
    }

    let bio_drawer = root(
        world,
        BioLensDrawer,
        Node {
            position_type: PositionType::Absolute,
            display: Display::None,
            bottom: Val::Px(12.),
            left: Val::Px(CARD_WIDTH + 20.),
            width: Val::Px(268.),
            padding: UiRect::all(Val::Px(8.)),
            row_gap: Val::Px(4.),
            flex_direction: FlexDirection::Column,
            ..paper::border(2., 11.)
        },
        Role::Group,
        "Bio-Lens neurochemical bus",
    );
    world.entity_mut(bio_drawer).insert(Visibility::Hidden);
    world.spawn((
        BioLensHeader,
        paper::text("Bio-Lens · N2048", 13.),
        TextLayout::new_with_no_wrap(),
        ChildOf(bio_drawer),
    ));
    world.spawn((
        BioLensPlasticity,
        paper::text("—", 11.),
        TextLayout::new_with_no_wrap(),
        ChildOf(bio_drawer),
    ));
    for pair in BIO_CHANNELS.chunks(2) {
        let row = world
            .spawn((
                Node {
                    height: Val::Px(16.),
                    column_gap: Val::Px(8.),
                    align_items: AlignItems::Center,
                    ..default()
                },
                ChildOf(bio_drawer),
            ))
            .id();
        for &channel in pair {
            let cell = world
                .spawn((
                    Node {
                        width: Val::Px(120.),
                        column_gap: Val::Px(4.),
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    ChildOf(row),
                ))
                .id();
            world.spawn((
                paper::text(channel.label(), 10.),
                TextLayout::new_with_no_wrap(),
                ChildOf(cell),
            ));
            let track = world
                .spawn((
                    Node {
                        width: Val::Px(32.),
                        height: Val::Px(6.),
                        margin: UiRect::left(Val::Auto),
                        ..paper::border(1., 3.)
                    },
                    BorderColor::all(paper::STONE),
                    paper::decoration(),
                    ChildOf(cell),
                ))
                .id();
            world.spawn((
                BioLensFill(channel),
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.),
                    width: Val::Percent(0.),
                    height: Val::Percent(100.),
                    ..paper::border(0., 2.)
                },
                BackgroundColor(paper::SAGE),
                paper::decoration(),
                ChildOf(track),
            ));
            world.spawn((
                BioLensValue(channel),
                paper::text("—", 10.),
                TextLayout::new_with_no_wrap(),
                ChildOf(cell),
            ));
        }
    }

    let alert = root(
        world,
        Alert,
        Node {
            height: Val::Px(38.),
            max_width: Val::Px(180.),
            padding: UiRect::axes(Val::Px(8.), Val::Px(4.)),
            column_gap: Val::Px(6.),
            align_items: AlignItems::Center,
            ..paper::border(2., 10.)
        },
        Role::Button,
        "Urgent creature",
    );
    world.entity_mut(alert).insert((
        ChildOf(top_row),
        Control::Urgent,
        Visibility::Hidden,
        BorderColor::all(paper::CORAL),
    ));
    world.spawn((
        paper::icon(icons.0["Portrait"].clone(), 21.),
        ChildOf(alert),
    ));
    world.spawn((
        AlertName,
        paper::text("", 14.),
        TextLayout::new_with_no_wrap(),
        Node {
            max_width: Val::Px(103.),
            overflow: Overflow::clip_x(),
            ..default()
        },
        ChildOf(alert),
    ));
    world.spawn((
        AlertIcon,
        paper::icon(icons.0["Health"].clone(), 17.),
        ChildOf(alert),
    ));
    paper::tooltip(world, alert, "Urgent", true);
    world.entity_mut(card).insert(Visibility::Hidden);
    world.insert_resource(icons);
}

pub(crate) fn collect_input(world: &mut World) {
    let blocked = world
        .get_resource::<Fvr05ProductionUxStateResource>()
        .is_some_and(|state| state.debug_mode)
        || world
            .get_resource::<menu::MenuState>()
            .is_some_and(menu::captures_input_state)
        || world
            .query_filtered::<&Window, With<PrimaryWindow>>()
            .iter(world)
            .next()
            .is_some_and(|window| !window.focused);
    #[cfg(feature = "gpu-runtime")]
    let blocked = blocked
        || world
            .get_resource::<ProductionConversationLineageUiState>()
            .is_some_and(|state| state.blocks_world_shortcuts());
    let mouse = world.resource::<ButtonInput<MouseButton>>();
    let down = mouse.pressed(MouseButton::Left);
    let fresh = mouse.just_pressed(MouseButton::Left);
    let pointer = world
        .query_filtered::<(&Interaction, &InheritedVisibility), Or<(
            With<Card>,
            With<BioLensDrawer>,
            With<Strip>,
            With<Alert>,
            With<Control>,
            With<RenameButton>,
        )>>()
        .iter(world)
        .any(|(i, v)| v.get() && *i != Interaction::None);
    let controls: Vec<_> = world
        .query::<(Entity, &Control, &Interaction, &InheritedVisibility)>()
        .iter(world)
        .filter(|(_, _, _, v)| v.get())
        .map(|(e, a, i, _)| (e, *a, *i))
        .collect();
    world.resource_scope(|world, mut input: Mut<HudInput>| {
        // A panel click can arrive while the worker owns the live world.
        // Consume it once, after rechecking focus and modal ownership.
        let mut action = input.deferred_panel.take().filter(|_| !blocked);
        if action.is_none() && !blocked && fresh && !input.held {
            action = controls.iter().find_map(|(_, action, interaction)| {
                (*interaction == Interaction::Pressed).then_some(*action)
            });
        }
        if let Some(messages) = world.get_resource::<bevy::ecs::message::Messages<ActionRequest>>()
        {
            for request in input.reader.read(messages) {
                if !blocked && action.is_none() && request.0.action == AccessibleAction::Click {
                    action = controls.iter().find_map(|(entity, action, _)| {
                        (entity.to_bits() == request.0.target.0).then_some(*action)
                    });
                }
            }
        }
        input.held = down && (input.held || (!blocked && fresh && pointer));
        input.pointer = !blocked && (pointer || action.is_some()) || input.held;
        if action == Some(Control::BioLens) {
            input.bio_lens_open = !input.bio_lens_open;
            input.action = None;
        } else {
            input.action = action;
        }
    });
}

fn selected_name(
    canonical: Option<&HeadlessWorld>,
    stable_id: WorldEntityId,
    organism_id: OrganismId,
    row: Option<&WorldOrganismPresentationRow>,
) -> Option<String> {
    if let Some(canonical) = canonical {
        let object = canonical.entity(stable_id)?;
        let record = canonical.organism_registry().get(organism_id)?;
        return (stable_id.is_valid()
            && organism_id.is_valid()
            && object.id == stable_id
            && object.kind == WorldObjectKind::Agent
            && object.organism_id == Some(organism_id)
            && !object.consumed
            && record.world_entity_id() == stable_id
            && record.lifecycle().is_alive())
        .then(|| object.label.clone());
    }
    row.filter(|row| valid_row(stable_id, organism_id, row))
        .map(|row| row.object.label.clone())
}

fn set_text<M: Component>(world: &mut World, value: &str) {
    for mut text in world.query_filtered::<&mut Text, With<M>>().iter_mut(world) {
        if text.0 != value {
            text.0 = value.to_owned();
        }
    }
}

fn sync_strip(world: &mut World, size: Vec2, inset: Vec2) -> Option<Entity> {
    let margin = Vec2::splat(12.) + inset;
    // Leave space for a multi-digit day before switching to the wider buttons.
    let compact = size.x - 2. * margin.x < 400.;
    let (strip, parent, mut node) = world
        .query_filtered::<(Entity, &ChildOf, &mut Node), With<Strip>>()
        .iter_mut(world)
        .next()?;
    let row = parent.parent();
    let gap = Val::Px(if compact { 1. } else { 2. });
    let padding = UiRect::axes(Val::Px(if compact { 4. } else { 8. }), Val::Px(4.));
    if node.column_gap != gap || node.padding != padding {
        node.column_gap = gap;
        node.padding = padding;
    }
    let mut row = world.get_mut::<Node>(row)?;
    let side = Val::Px(margin.x);
    let top = Val::Px(margin.y);
    if row.left != side || row.right != side || row.top != top {
        row.left = side;
        row.right = side;
        row.top = top;
    }
    let width = Val::Px(if compact { 20. } else { 27. });
    for (parent, mut node) in world
        .query_filtered::<(&ChildOf, &mut Node), With<Control>>()
        .iter_mut(world)
    {
        if parent.parent() == strip && node.width != width {
            node.width = width;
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
    has_alert: bool,
) -> Option<Entity> {
    let settings = world
        .get_resource::<super::settings_runtime::PlayerSettingsState>()
        .map(|s| s.live_preview());
    let (show_strip, show_card, inset, background, border) = if let Some(live) = settings {
        let safe_area = f32::from(live.display.safe_area_percent.clamp(85, 100));
        let opacity = f32::from(live.interface.hud_opacity_percent.clamp(25, 100)) / 100.0;
        (
            live.interface.show_status_bar,
            live.interface.show_creature_panel,
            Some(size * (((100.0 - safe_area) * 0.5) * 0.01)),
            paper::PAPER.with_alpha(paper::PAPER.alpha() * opacity),
            if live.accessibility.high_contrast_mode {
                Color::WHITE
            } else {
                paper::WALNUT
            },
        )
    } else {
        let contrast = world
            .resource::<Fvr05ProductionUxStateResource>()
            .settings
            .preferences
            .high_contrast;
        let background = if contrast {
            paper::PAPER.with_alpha(1.)
        } else {
            paper::PAPER
        };
        let border = if contrast { paper::INK } else { paper::WALNUT };
        (true, true, None, background, border)
    };

    // Writing a Node dirties its layout tree. Resolve the safe area and panel
    // preferences before comparing with the previous frame's final geometry.
    for (
        card,
        strip,
        mut node,
        mut visibility,
        mut accessibility,
        mut interaction,
        mut bg,
        mut rim,
    ) in world
        .query_filtered::<(
            Has<Card>,
            Has<Strip>,
            &mut Node,
            &mut Visibility,
            &mut AccessibilityNode,
            &mut Interaction,
            &mut BackgroundColor,
            &mut BorderColor,
        ), Or<(With<Card>, With<Strip>, With<Alert>)>>()
        .iter_mut(world)
    {
        if card || strip {
            bg.set_if_neq(BackgroundColor(background));
            rim.set_if_neq(BorderColor::all(border));
            if let Some(inset) = inset.filter(|_| card) {
                let left = Val::Px(12.0 + inset.x);
                if node.left != left {
                    node.left = left;
                }
            }
        }
        let (active, enabled) = if card {
            let bottom = Val::Px(card_bottom + inset.map_or(0.0, |v| v.y));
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
        visibility.set_if_neq(if show {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        let display = if show { Display::Flex } else { Display::None };
        if node.display != display {
            node.display = display;
        }
        if accessibility.is_hidden() == show {
            if show {
                accessibility.clear_hidden();
            } else {
                accessibility.set_hidden();
            }
        }
        // A settings override only hides the panel. Preserve the input reset
        // when the panel itself is inactive, regardless of the override.
        if !active {
            interaction.set_if_neq(Interaction::None);
        }
    }
    sync_strip(world, size, inset.unwrap_or_default())
}

pub(super) fn sync(world: &mut World) {
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let (debug, paused, speed) = (
        ux.debug_mode,
        ux.settings.paused,
        ux.settings.playback_mode(),
    );
    let selected = world
        .resource::<Fvr03ProductionVoxelSelectionResource>()
        .selected
        .filter(|r| r.kind == StableVoxelRefKind::Creature)
        .and_then(|r| r.stable_id);
    let follow = world
        .get_resource::<Fvr04ProductionCreatureFollowResource>()
        .is_some_and(|follow| follow.enabled && follow.target_stable_id == selected);
    let frame = world
        .get_resource::<LiveBrainPresentationFrameResource>()
        .map(|f| &f.current);
    #[cfg(feature = "gpu-runtime")]
    let canonical = world
        .get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
        .map(|r| r.runtime.world());
    #[cfg(not(feature = "gpu-runtime"))]
    let canonical = None;
    let tick = frame.map_or(alife_core::Tick::new(0), |f| f.authoritative_world_tick);
    let row = selected
        .and_then(|id| frame?.organism(id))
        .filter(|row| valid_row(row.world_entity_id, row.organism_id, row));
    let name = row
        .and_then(|row| selected_name(canonical, row.world_entity_id, row.organism_id, Some(row)));
    let values = QUANTITIES.map(|quantity| row.and_then(|row| quantity.value(row)));
    let bio_lens_open = world.resource::<HudInput>().bio_lens_open;
    let bio_snapshot = bio_lens_open.then(|| {
        row.map(|row| {
            let tier = crate::founder_promotion::tier_badge(row.genome.foundation.brain_class_id);
            (
                format!("Bio-Lens · {tier} (n256–n271)"),
                bio_lens_plasticity_summary(row),
                BIO_CHANNELS.map(|channel| channel.value(row)),
            )
        })
    });
    let (stage, age) = row.map_or(("—", "—".to_string()), |row| stage_and_age(row, tick));
    let alert = frame
        .into_iter()
        .flat_map(LiveBrainPresentationFrame::organisms)
        .filter_map(|row| {
            let (need, severity) = urgent_need(row)?;
            let name = selected_name(canonical, row.world_entity_id, row.organism_id, Some(row))?;
            Some((row.world_entity_id, name, need, severity))
        })
        .max_by(|a, b| a.3.total_cmp(&b.3).then_with(|| b.0.raw().cmp(&a.0.raw())));
    world.resource_mut::<HudInput>().urgent = alert.as_ref().map(|a| a.0);
    let size = menu::ui_layout_size(world);
    let dock = care_dock::dock_size(size);
    let card_bottom = if (size.x - dock.x) / 2. < CARD_WIDTH + 20. {
        (size.y - care_dock::occupied_top(world, size) + 8.).max(20. + dock.y)
    } else {
        12.
    };
    let card_visible = !debug && name.is_some() && size.y >= card_bottom + CARD_HEIGHT + 55.;
    let bio_visible = card_visible && bio_lens_open;
    let strip = sync_panels(
        world,
        size,
        debug,
        card_visible,
        card_bottom,
        alert.is_some(),
    );
    for (mut node, mut vis, mut acc) in world
        .query_filtered::<(&mut Node, &mut Visibility, &mut AccessibilityNode), With<BioLensDrawer>>()
        .iter_mut(world)
    {
        let display = if bio_visible {
            Display::Flex
        } else {
            Display::None
        };
        if node.display != display {
            node.display = display;
        }
        let bottom = Val::Px(card_bottom);
        if node.bottom != bottom {
            node.bottom = bottom;
        }
        vis.set_if_neq(if bio_visible {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if bio_visible {
            acc.clear_hidden();
        } else {
            acc.set_hidden();
        }
    }
    if bio_visible {
        if let Some(Some((header, plasticity, bio_values))) = bio_snapshot {
            set_text::<BioLensHeader>(world, &header);
            set_text::<BioLensPlasticity>(world, &plasticity);
            for (fill, mut node, mut color) in world
                .query::<(&BioLensFill, &mut Node, &mut BackgroundColor)>()
                .iter_mut(world)
            {
                let value = bio_values[fill.0 as usize];
                let width = Val::Percent(value.unwrap_or(0.) * 100.);
                if node.width != width {
                    node.width = width;
                }
                let next_color = value.map_or(paper::STONE, |v| fill.0.band_color(v));
                color.set_if_neq(BackgroundColor(next_color));
            }
            for (label, mut text) in world.query::<(&BioLensValue, &mut Text)>().iter_mut(world) {
                let next = match (label.0, bio_values[label.0 as usize]) {
                    (BioChannel::Ext1Retired, _) => "ret".to_owned(),
                    (_, Some(v)) => format!("{v:.2}"),
                    (_, None) => "—".to_owned(),
                };
                if text.0 != next {
                    text.0 = next;
                }
            }
        }
    }
    sync_portrait(world, selected.filter(|_| card_visible));
    let climate = island::atmosphere::world_climate(world);
    let day = format!(
        "Day {}",
        climate.map_or(tick.raw() / DAY_TICKS + 1, |c| c.day)
    );
    set_text::<Day>(world, &day);
    // Day one opens at 08:30. Match the published daylight window in island time.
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
    set_text::<PhaseTip>(world, phase);
    set_text::<WeatherTip>(world, weather);
    for mut description in world
        .query_filtered::<&mut AccessibilityNode, With<Strip>>()
        .iter_mut(world)
    {
        description.set_description(format!("{day}. {phase}. {weather}."));
    }
    if card_visible {
        for mut description in world
            .query_filtered::<&mut AccessibilityNode, With<Card>>()
            .iter_mut(world)
        {
            description.set_description(format!("{stage}. {age}."));
        }
    }
    let icons = &world.resource::<Icons>().0;
    let daylight = icons[if phase == "Night" { "Moon" } else { "Sun" }].clone();
    let weather_icon = icons[weather_glyph].clone();
    for mut icon in world
        .query_filtered::<&mut ImageNode, With<Daylight>>()
        .iter_mut(world)
    {
        if icon.image != daylight {
            icon.image = daylight.clone();
        }
    }
    for mut icon in world
        .query_filtered::<&mut ImageNode, With<WeatherGlyph>>()
        .iter_mut(world)
    {
        if icon.image != weather_icon {
            icon.image = weather_icon.clone();
        }
        icon.color = if climate.is_some() {
            paper::INK
        } else {
            paper::STONE
        };
    }
    for mut badge in world
        .query_filtered::<&mut AccessibilityNode, With<WeatherBadge>>()
        .iter_mut(world)
    {
        badge.set_label(weather);
    }

    set_text::<Stage>(world, stage);
    set_text::<Age>(world, &age);
    set_text::<NameText>(world, name.as_deref().unwrap_or(""));
    let has_alert = alert.is_some();
    let key_label = |action: crate::player_settings::GameAction, default: &'static str| {
        world
            .get_resource::<super::settings_runtime::PlayerSettingsState>()
            .map_or(default, |s| s.first_key_label(action))
    };
    let urgent_key = key_label(crate::player_settings::GameAction::UrgentCreature, "N");
    let pause_key = key_label(crate::player_settings::GameAction::PlayPause, "Space");
    let one_x_key = key_label(crate::player_settings::GameAction::Speed1x, "1");
    let two_x_key = key_label(crate::player_settings::GameAction::Speed2x, "2");
    let four_x_key = key_label(crate::player_settings::GameAction::Speed4x, "4");
    let map_key = key_label(crate::player_settings::GameAction::OpenMap, "M");
    let family_key = key_label(crate::player_settings::GameAction::OpenFamily, "Y");
    let garden_key = key_label(crate::player_settings::GameAction::GardenSurvey, "F6");
    let shutter_key = key_label(crate::player_settings::GameAction::PhotoShutter, "F5");
    let follow_key = key_label(crate::player_settings::GameAction::FollowToggle, "F");
    let talk_key = key_label(crate::player_settings::GameAction::OpenSpeech, "Enter");
    let next_key = key_label(crate::player_settings::GameAction::NextCreature, "Tab");
    if let Some((_, name, need, _)) = alert {
        set_text::<AlertName>(world, &name);
        let handle = world.resource::<Icons>().0[need].clone();
        for mut image in world
            .query_filtered::<&mut ImageNode, With<AlertIcon>>()
            .iter_mut(world)
        {
            if image.image != handle {
                image.image = handle.clone();
            }
            image.color = paper::CORAL;
        }
        for mut node in world
            .query_filtered::<&mut AccessibilityNode, With<Alert>>()
            .iter_mut(world)
        {
            node.set_label(format!("{name}. Urgent {need}. {urgent_key}."));
        }
    }
    for (fill, mut node, mut color) in world
        .query::<(&Fill, &mut Node, &mut BackgroundColor)>()
        .iter_mut(world)
    {
        let value = values[fill.0 as usize];
        let width = Val::Percent(value.unwrap_or(0.) * 100.);
        if node.width != width {
            node.width = width;
        }
        if let Some(value) = value {
            color.set_if_neq(BackgroundColor(Quantity::fill(value)));
        }
    }
    for (unknown, mut visible) in world.query::<(&Unknown, &mut Visibility)>().iter_mut(world) {
        visible.set_if_neq(if values[unknown.0 as usize].is_some() {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        });
    }
    for (meter, mut accessible) in world
        .query::<(&Meter, &mut AccessibilityNode)>()
        .iter_mut(world)
    {
        if card_visible {
            accessible.clear_hidden();
        } else {
            accessible.set_hidden();
        }
        if let Some(value) = values[meter.0 as usize] {
            accessible.set_numeric_value(f64::from(value));
            accessible.set_min_numeric_value(0.);
            accessible.set_max_numeric_value(1.);
            accessible.clear_value();
        } else {
            accessible.clear_numeric_value();
            accessible.set_value("Unknown");
        }
    }
    for (control, i, mut color, mut accessible, mut border, parent) in world
        .query::<(
            &Control,
            &Interaction,
            &mut BackgroundColor,
            &mut AccessibilityNode,
            &mut BorderColor,
            Option<&ChildOf>,
        )>()
        .iter_mut(world)
    {
        match control {
            Control::Pause => accessible.set_label(format!("Pause or resume. {pause_key}.")),
            Control::Speed(crate::ProductionRunMode::OneX) => {
                accessible.set_label(format!("Normal speed. {one_x_key}."))
            }
            Control::Speed(crate::ProductionRunMode::TwoX) => {
                accessible.set_label(format!("Double speed. {two_x_key}."))
            }
            Control::Speed(crate::ProductionRunMode::FourX) => {
                accessible.set_label(format!("Quadruple speed. {four_x_key}."))
            }
            Control::Map => accessible.set_label(format!("Island map. {map_key}.")),
            Control::Family => accessible.set_label(format!("Family tree. {family_key}.")),
            Control::Garden => accessible.set_label(format!("Garden survey. {garden_key}.")),
            Control::Photos => accessible.set_label(format!(
                "Open photo album. Take a photo with {shutter_key}."
            )),
            Control::Follow => {
                accessible.set_label(format!("Follow selected creature. {follow_key}."))
            }
            Control::Talk => accessible.set_label(format!("Open speech composer. {talk_key}.")),
            Control::Next => accessible.set_label(format!("Next creature. {next_key}.")),
            _ => {}
        }
        let visible = match control {
            Control::Follow | Control::Talk | Control::Next | Control::BioLens => card_visible,
            Control::Family => {
                parent.is_some_and(|p| Some(p.parent()) == strip && !debug || card_visible)
            }
            Control::Urgent => true,
            _ => !debug,
        };
        if *control != Control::Urgent {
            if visible {
                accessible.clear_hidden();
            } else {
                accessible.set_hidden();
            }
        }
        let active = match control {
            Control::Pause => paused,
            Control::Speed(mode) => !paused && speed == *mode,
            Control::Follow => follow,
            Control::BioLens => bio_lens_open,
            _ => false,
        };
        if matches!(
            control,
            Control::Pause | Control::Speed(_) | Control::Follow | Control::BioLens
        ) {
            accessible.set_toggled(if active {
                accesskit::Toggled::True
            } else {
                accesskit::Toggled::False
            });
        }
        let background = if *control == Control::Urgent && *i == Interaction::None {
            paper::PAPER
        } else {
            paper::button_color(*i, active)
        };
        color.set_if_neq(BackgroundColor(background));
        let rim = match control {
            Control::Urgent => paper::CORAL,
            _ if active => paper::AMBER,
            _ if parent.is_some_and(|p| Some(p.parent()) == strip) => Color::NONE,
            _ => paper::STONE,
        };
        border.set_if_neq(BorderColor::all(rim));
    }
    for mut accessible in world
        .query_filtered::<&mut AccessibilityNode, With<RenameButton>>()
        .iter_mut(world)
    {
        if card_visible {
            accessible.clear_hidden();
            accessible.set_label(format!(
                "Rename {}. F2.",
                name.as_deref().unwrap_or("creature")
            ));
        } else {
            accessible.set_hidden();
        }
    }
    apply_player_settings(world, debug, has_alert, strip);
}

fn apply_player_settings(world: &mut World, debug: bool, has_alert: bool, strip: Option<Entity>) {
    let Some(settings) = world.get_resource::<super::settings_runtime::PlayerSettingsState>()
    else {
        return;
    };
    let live = settings.live_preview();
    let show_corner =
        !debug && live.interface.show_status_bar && live.interface.show_corner_buttons;
    let cb_mode = live.accessibility.colorblind_mode;
    let cb_intensity = f32::from(live.accessibility.colorblind_intensity_percent.min(100)) / 100.0;

    for (control, mut node, mut vis, mut acc, parent) in world
        .query::<(
            &Control,
            &mut Node,
            &mut Visibility,
            &mut AccessibilityNode,
            Option<&ChildOf>,
        )>()
        .iter_mut(world)
    {
        if parent.is_some_and(|p| Some(p.parent()) == strip)
            && matches!(
                control,
                Control::Menu | Control::Photos | Control::Garden | Control::Map
            )
        {
            let display = if show_corner {
                Display::Flex
            } else {
                Display::None
            };
            if node.display != display {
                node.display = display;
            }
            vis.set_if_neq(if show_corner {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            });
            if show_corner {
                acc.clear_hidden();
            } else {
                acc.set_hidden();
            }
        }
    }

    if cb_mode != crate::player_settings::ColorblindMode::Off && cb_intensity > 0.0 {
        for mut fill_bg in world
            .query_filtered::<&mut BackgroundColor, With<Fill>>()
            .iter_mut(world)
        {
            if fill_bg.0 != Color::NONE {
                let srgba = fill_bg.0.to_srgba();
                let shifted = crate::player_settings::transform_color_rgb(
                    [srgba.red, srgba.green, srgba.blue],
                    cb_mode,
                    cb_intensity,
                );
                fill_bg.set_if_neq(BackgroundColor(Color::srgba(
                    shifted[0],
                    shifted[1],
                    shifted[2],
                    srgba.alpha,
                )));
            }
        }
        if has_alert {
            let u = paper::CORAL.to_srgba();
            let shifted = crate::player_settings::transform_color_rgb(
                [u.red, u.green, u.blue],
                cb_mode,
                cb_intensity,
            );
            for mut icon in world
                .query_filtered::<&mut ImageNode, With<AlertIcon>>()
                .iter_mut(world)
            {
                icon.color = Color::srgb(shifted[0], shifted[1], shifted[2]);
            }
        }
    }
}

fn stage_and_age(
    row: &WorldOrganismPresentationRow,
    tick: alife_core::Tick,
) -> (&'static str, String) {
    if let Some(due) = row.pregnancy_due {
        let seconds = due
            .raw()
            .saturating_sub(tick.raw())
            .div_ceil(u64::from(alife_core::WORLD_TICKS_PER_SECOND));
        return (
            "Pregnant",
            if seconds == 0 {
                "Due now".to_owned()
            } else {
                format!("Due in {seconds}s")
            },
        );
    }
    let age = alife_core::Tick::new(tick.raw().saturating_sub(row.birth_tick.raw()));
    let label = hearthling::stage_name(row, tick).unwrap_or("—");
    (label, format!("Day {}", age.raw() / DAY_TICKS + 1))
}

pub(super) fn navigation_input_allowed(
    dock: Option<Res<care_dock::State>>,
    hud: Option<Res<HudInput>>,
) -> bool {
    hud.is_some_and(|input| {
        matches!(
            input.action,
            Some(Control::Follow | Control::Next | Control::Urgent)
        )
    }) || care_dock::world_input_allowed(dock)
}

#[cfg(test)]
#[path = "status_hud/tests.rs"]
mod tests;

pub(super) fn spawn_portrait(world: &mut World) {
    use bevy::{camera::RenderTarget, render::render_resource::TextureFormat};
    let texture = world
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            128,
            128,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    world.spawn((
        Name::new("Selected Hearthling portrait"),
        PortraitCamera,
        Camera3d::default(),
        Camera {
            is_active: false,
            order: -3,
            clear_color: bevy::camera::ClearColorConfig::Custom(paper::WELL),
            ..default()
        },
        RenderTarget::Image(texture.clone().into()),
        Projection::Perspective(PerspectiveProjection {
            fov: 32_f32.to_radians(),
            near: 0.08,
            far: 2.6,
            ..default()
        }),
        AmbientLight {
            color: paper::PAPER,
            brightness: 720.,
            ..default()
        },
        Msaa::Off,
    ));
    for mut icon in world
        .query_filtered::<&mut ImageNode, With<Portrait>>()
        .iter_mut(world)
    {
        icon.image = texture.clone();
        icon.color = Color::WHITE;
    }
}

fn sync_portrait(world: &mut World, selected: Option<WorldEntityId>) {
    let framing = selected.and_then(|id| {
        let entity = world.get_resource::<BevyEntityMap>()?.bevy_entity(id)?;
        let root = world.get::<ProductionCreatureAssemblyRoot>(entity)?;
        let transform = world.get::<Transform>(entity)?;
        let scale = world
            .get::<super::hearthling::HearthlingVisual>(entity)
            .map_or(1.0, super::hearthling::HearthlingVisual::portrait_scale);
        (root.stable_id == id).then(|| {
            let center = transform.translation + Vec3::Y * (0.92 * scale);
            let offset = transform.rotation * (Vec3::new(0.24, 0.08, 1.15) * scale);
            Transform::from_translation(center + offset).looking_at(center, Vec3::Y)
        })
    });
    for (mut camera, mut pose) in world
        .query_filtered::<(&mut Camera, &mut Transform), With<PortraitCamera>>()
        .iter_mut(world)
    {
        if camera.is_active != framing.is_some() {
            camera.is_active = framing.is_some();
        }
        if let Some(framing) = framing {
            pose.set_if_neq(framing);
        }
    }
}
