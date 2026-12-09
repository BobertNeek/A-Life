//! Wordless selected-creature identity, physiology, possession and playback readout.
//! Icon meters show measured quantities, not seven interchangeable needs or health scores.
use super::*;
use alife_world::{
    HeadlessWorld, PlayerCareKind, PlayerCareReceipt, PlayerFamiliarity, PresentationEvidence,
    WorldObject,
};
use bevy::a11y::AccessibilityNode;
use bevy::image::{CompressedImageFormats, ImageSampler, ImageType};
use bevy::prelude::*;
use bevy::ui::{BorderColor, BorderRadius, FocusPolicy, UiRect};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Component)]
enum Quantity {
    Hunger,
    Energy,
    Fatigue,
    Calm,
    SleepPressure,
    PraiseSignal,
    Familiarity,
}
const QUANTITIES: [Quantity; 7] = [
    Quantity::Hunger,
    Quantity::Energy,
    Quantity::Fatigue,
    Quantity::Calm,
    Quantity::SleepPressure,
    Quantity::PraiseSignal,
    Quantity::Familiarity,
];
impl Quantity {
    fn name(self) -> &'static str {
        match self {
            Self::Hunger => "hunger",
            Self::Energy => "energy",
            Self::Fatigue => "fatigue",
            Self::Calm => "calm",
            Self::SleepPressure => "sleep",
            Self::PraiseSignal => "praise",
            Self::Familiarity => "familiarity",
        }
    }
    fn accessible_name(self) -> &'static str {
        match self {
            Self::Hunger => "Hunger",
            Self::Energy => "Energy",
            Self::Fatigue => "Fatigue",
            Self::Calm => "Calm",
            Self::SleepPressure => "Sleep pressure",
            Self::PraiseSignal => "Praise signal",
            Self::Familiarity => "Familiarity",
        }
    }
    fn value(self, row: &WorldOrganismPresentationRow) -> Option<f32> {
        // Familiarity is history, not physiology: the row carries the
        // decayed record, or nothing when the creature has no history.
        // The meter maps [-1, 1] to [0, 1] (wary empty, stranger half,
        // trusting full); unknown stays unknown, never a midpoint.
        let h = &row.biochemistry.homeostasis;
        let raw = match self {
            Self::Hunger => h.drives.hunger,
            Self::Energy => row.biochemistry.body.energy,
            Self::Fatigue => h.drives.fatigue,
            Self::Calm => h.drives.fear,
            Self::SleepPressure => h.hormones.sleep_pressure,
            Self::PraiseSignal => h.hormones.extension[0],
            Self::Familiarity => {
                return match row.familiarity {
                    PresentationEvidence::Observed { value, .. } => {
                        normalized((value.value + 1.0) * 0.5)
                    }
                    PresentationEvidence::Unknown => None,
                }
            }
        };
        // Validate before transformation: malformed fear must not become apparent calm.
        normalized(raw).map(|value| {
            if self == Self::Calm {
                1.0 - value
            } else {
                value
            }
        })
    }
    fn warning(self, value: f32) -> bool {
        match self {
            Self::Hunger | Self::Fatigue | Self::SleepPressure => value >= 0.65,
            Self::Energy | Self::Calm => value <= 0.35,
            Self::PraiseSignal | Self::Familiarity => false,
        }
    }
    fn meter_color(self, value: f32) -> Color {
        if self.warning(value) {
            Color::srgb(0.96, 0.63, 0.28)
        } else if matches!(self, Self::Hunger | Self::Fatigue | Self::SleepPressure) {
            Color::srgb(0.65, 0.76, 0.82)
        } else {
            Color::srgb(0.42, 0.83, 0.71)
        }
    }
}
fn normalized(value: f32) -> Option<f32> {
    (value.is_finite() && (0.0..=1.0).contains(&value)).then_some(value)
}

#[derive(Debug, Clone, PartialEq)]
struct Readout {
    stable_id: u64,
    name: Option<String>,
    values: [Option<f32>; 7],
    holding_food: bool,
}
impl Readout {
    fn from_row<'a>(
        stable_id: WorldEntityId,
        organism_id: OrganismId,
        row: Option<&WorldOrganismPresentationRow>,
        objects: impl IntoIterator<Item = &'a WorldObject>,
    ) -> Self {
        let row = row.filter(|row| valid_row(stable_id, organism_id, row));
        Self {
            stable_id: stable_id.raw(),
            name: row.map(|row| row.object.label.clone()),
            values: QUANTITIES.map(|quantity| row.and_then(|row| quantity.value(row))),
            // Possession is physical ownership, never a nearby fruit or a motor intention.
            holding_food: row.is_some()
                && objects.into_iter().any(|object| {
                    object.kind == WorldObjectKind::Food
                        && !object.consumed
                        && object.carried_by == Some(organism_id)
                }),
        }
    }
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
struct HudDecoration;
#[derive(Component)]
struct HudRoot;
#[derive(Component)]
struct Identity;
#[derive(Component)]
struct IdentityHeader;
#[derive(Component)]
struct CrestBar(u32);
#[derive(Component)]
struct CreatureName;
/// Pointer and accessibility entry point for the shared naming composer.
#[derive(Component)]
pub(crate) struct RenameButton;
/// Explicit header actions are the only HUD nodes allowed to intercept a click.
#[derive(Component)]
struct SelectionAction;
#[derive(Component)]
struct HeldFood;
#[derive(Component)]
struct QuantityGrid;
#[derive(Component)]
struct QuantityIcon;
#[derive(Component)]
struct MeterTrack(Quantity);
#[derive(Component)]
struct MeterFill(Quantity);
#[derive(Component)]
struct Unknown(Quantity);
#[derive(Component)]
struct Warning(Quantity);
#[derive(Component)]
struct Count;
#[derive(Component)]
struct StatusRoot;
#[derive(Component)]
struct Playback;
#[derive(Resource)]
struct Icons(BTreeMap<&'static str, Handle<Image>>);
const PANEL: Color = ink::GLASS;
const CARD: Color = ink::WELL;
const INK: Color = ink::PORCELAIN;
const URGENT_INK: Color = Color::srgb(0.96, 0.72, 0.32);
const HEADER_HEIGHT: f32 = 36.0;
// The panel is exactly wide enough for seven meter cards in one row:
// seven 52px cards plus six 8px gaps is 412px, plus 12px padding and
// 6px border. Widening it (rather than wrapping to two rows) keeps the
// selection panel fitting above the care dock at 640x360.
const PANEL_WIDTH: f32 = 430.0;
const EMBEDDED: [(&str, &[u8]); 14] = [
    (
        "holding_food",
        include_bytes!("../../../../assets/ui/status_hud/holding_food.png"),
    ),
    (
        "hunger",
        include_bytes!("../../../../assets/ui/status_hud/hunger.png"),
    ),
    (
        "energy",
        include_bytes!("../../../../assets/ui/status_hud/energy.png"),
    ),
    (
        "fatigue",
        include_bytes!("../../../../assets/ui/status_hud/fatigue.png"),
    ),
    (
        "calm",
        include_bytes!("../../../../assets/ui/status_hud/calm.png"),
    ),
    (
        "sleep",
        include_bytes!("../../../../assets/ui/status_hud/sleep.png"),
    ),
    (
        "praise",
        include_bytes!("../../../../assets/ui/status_hud/praise.png"),
    ),
    (
        "familiarity",
        include_bytes!("../../../../assets/ui/status_hud/familiarity.png"),
    ),
    (
        "selection",
        include_bytes!("../../../../assets/ui/status_hud/selection.png"),
    ),
    (
        "population",
        include_bytes!("../../../../assets/ui/status_hud/population.png"),
    ),
    (
        "playing",
        include_bytes!("../../../../assets/ui/status_hud/playing.png"),
    ),
    (
        "paused",
        include_bytes!("../../../../assets/ui/status_hud/paused.png"),
    ),
    (
        "fast",
        include_bytes!("../../../../assets/ui/status_hud/fast.png"),
    ),
    (
        "warning",
        include_bytes!("../../../../assets/ui/status_hud/warning.png"),
    ),
];
use crate::production_voxel_renderer::sanctuary_ink::{self as ink, bevel};
fn accessible(role: accesskit::Role, label: &str) -> AccessibilityNode {
    let mut node = accesskit::Node::new(role);
    node.set_label(label);
    // The final layout/visibility reconciliation exposes only visible HUD nodes.
    node.set_hidden();
    AccessibilityNode(node)
}
fn decorative() -> (HudDecoration, AccessibilityNode) {
    (
        HudDecoration,
        accessible(accesskit::Role::GenericContainer, ""),
    )
}
fn icon(world: &mut World, parent: Entity, handle: Handle<Image>, size: f32) -> Entity {
    world
        .spawn((
            ImageNode::new(handle),
            decorative(),
            Node {
                width: Val::Px(size),
                height: Val::Px(size),
                flex_shrink: 0.0,
                ..default()
            },
            ChildOf(parent),
        ))
        .id()
}
pub(super) fn spawn(world: &mut World) {
    if !world.contains_resource::<Assets<Image>>() {
        world.init_resource::<Assets<Image>>();
    }
    let mut handles = BTreeMap::new();
    for (name, bytes) in EMBEDDED {
        let image = Image::from_buffer(
            bytes,
            ImageType::Extension("png"),
            CompressedImageFormats::NONE,
            true,
            ImageSampler::linear(),
            RenderAssetUsages::default(),
        )
        .expect("embedded HUD PNG is validated by CPU tests");
        handles.insert(name, world.resource_mut::<Assets<Image>>().add(image));
    }
    let image = |name| handles.get(name).unwrap().clone();
    let status = world
        .spawn((
            Name::new("Rendered creature count and playback"),
            StatusRoot,
            accessible(
                accesskit::Role::Group,
                "Rendered creatures: 0. Playback: playing",
            ),
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(16.0),
                top: Val::Px(16.0),
                height: Val::Px(48.0),
                padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
                border: UiRect::all(Val::Px(3.0)),
                border_radius: BorderRadius::all(Val::Px(16.0)),
                column_gap: Val::Px(8.0),
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(PANEL),
            bevel(true),
            GlobalZIndex(30),
        ))
        .id();
    let herd = icon(world, status, image("population"), 26.0);
    world.entity_mut(herd).insert((Count, V0PlayerStatusChip));
    let playback = icon(world, status, image("playing"), 22.0);
    world.entity_mut(playback).insert(Playback);
    let root = world
        .spawn((
            Name::new("Selected creature physiology readout"),
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(16.0),
                top: Val::Px(76.0),
                width: Val::Px(PANEL_WIDTH),
                padding: UiRect::all(Val::Px(6.0)),
                border: UiRect::all(Val::Px(3.0)),
                border_radius: BorderRadius::all(Val::Px(18.0)),
                row_gap: Val::Px(4.0),
                flex_direction: FlexDirection::Column,
                ..default()
            },
            BackgroundColor(PANEL),
            bevel(true),
            GlobalZIndex(30),
            HudRoot,
            accessible(accesskit::Role::Group, "Selected creature"),
            V0PlayerCreaturePanel,
            Visibility::Hidden,
        ))
        .id();
    let identity = world
        .spawn((
            Name::new("Actual selected stable identity, no portrait"),
            IdentityHeader,
            accessible(accesskit::Role::GenericContainer, ""),
            Node {
                width: Val::Percent(100.0),
                height: Val::Px(HEADER_HEIGHT),
                flex_shrink: 0.0,
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                ..default()
            },
            ChildOf(root),
        ))
        .id();
    icon(world, identity, image("selection"), 16.0);
    let crest = world
        .spawn((
            CreatureName,
            accessible(accesskit::Role::Image, "Individual crest"),
            Node {
                height: Val::Px(24.0),
                flex_grow: 1.0,
                align_items: AlignItems::Center,
                column_gap: Val::Px(4.0),
                ..default()
            },
            ChildOf(identity),
        ))
        .id();
    world.spawn((
        Identity,
        accessible(accesskit::Role::Image, "Individual"),
        Node {
            width: Val::Px(15.0),
            height: Val::Px(15.0),
            border_radius: BorderRadius::all(Val::Percent(50.0)),
            ..default()
        },
        BackgroundColor(INK),
        ChildOf(crest),
    ));
    // The asymmetric profile is readable even without hue discrimination.
    for slot in 0..5 {
        world.spawn((
            CrestBar(slot),
            decorative(),
            BackgroundColor(INK),
            Node {
                width: Val::Px(4.0),
                border_radius: BorderRadius::all(Val::Px(2.0)),
                ..default()
            },
            ChildOf(crest),
        ));
    }
    let held_food = icon(world, identity, image("holding_food"), 22.0);
    world.entity_mut(held_food).insert((
        Name::new("Selected creature holds unconsumed food"),
        HeldFood,
        Visibility::Hidden,
    ));
    #[cfg(feature = "gpu-runtime")]
    {
        let family =
            crate::production_conversation_lineage_ui::kinship::open_button(world, identity);
        world
            .entity_mut(family)
            .insert((SelectionAction, Visibility::Hidden, bevel(true)));
        let mut node = world.get_mut::<AccessibilityNode>(family).unwrap();
        node.set_disabled();
        node.set_hidden();
    }
    let mut rename_accessibility = accesskit::Node::new(accesskit::Role::Button);
    rename_accessibility.set_label("Name selected creature");
    rename_accessibility.add_action(accesskit::Action::Click);
    rename_accessibility.set_disabled();
    rename_accessibility.set_hidden();
    let rename = world
        .spawn((
            Name::new("Name selected creature"),
            RenameButton,
            SelectionAction,
            Interaction::None,
            Node {
                width: Val::Px(36.0),
                height: Val::Px(36.0),
                flex_shrink: 0.0,
                border: UiRect::all(Val::Px(2.0)),
                border_radius: BorderRadius::all(Val::Px(10.0)),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                ..default()
            },
            BackgroundColor(CARD),
            bevel(true),
            Visibility::Hidden,
            AccessibilityNode(rename_accessibility),
            ChildOf(identity),
        ))
        .id();
    // A pencil built from native UI shapes needs no font glyph or image asset.
    let pencil = world
        .spawn((
            Node {
                width: Val::Px(18.0),
                height: Val::Px(6.0),
                flex_shrink: 0.0,
                align_items: AlignItems::Center,
                ..default()
            },
            UiTransform::from_rotation(Rot2::degrees(-45.0)),
            ChildOf(rename),
        ))
        .id();
    for (width, height, color) in [
        (3.0, 6.0, Color::srgb(0.78, 0.56, 0.43)),
        (11.0, 6.0, INK),
        (4.0, 3.0, Color::srgb(0.42, 0.83, 0.71)),
    ] {
        world.spawn((
            Node {
                width: Val::Px(width),
                height: Val::Px(height),
                flex_shrink: 0.0,
                ..default()
            },
            BackgroundColor(color),
            ChildOf(pencil),
        ));
    }
    let grid = world
        .spawn((
            QuantityGrid,
            accessible(accesskit::Role::GenericContainer, ""),
            Node {
                width: Val::Percent(100.0),
                column_gap: Val::Px(8.0),
                row_gap: Val::Px(6.0),
                flex_wrap: FlexWrap::Wrap,
                ..default()
            },
            ChildOf(root),
        ))
        .id();
    for quantity in QUANTITIES {
        let card = world
            .spawn((
                Name::new(format!("{} measured quantity", quantity.name())),
                quantity,
                accessible(accesskit::Role::Meter, quantity.accessible_name()),
                Node {
                    position_type: PositionType::Relative,
                    width: Val::Px(52.0),
                    height: Val::Px(68.0),
                    flex_shrink: 0.0,
                    border: UiRect::all(Val::Px(2.0)),
                    border_radius: BorderRadius::all(Val::Px(13.0)),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::Center,
                    row_gap: Val::Px(8.0),
                    ..default()
                },
                BackgroundColor(CARD),
                bevel(false),
                ChildOf(grid),
            ))
            .id();
        let quantity_icon = icon(world, card, image(quantity.name()), 32.0);
        world.entity_mut(quantity_icon).insert(QuantityIcon);
        let track = world
            .spawn((
                Node {
                    width: Val::Px(38.0),
                    height: Val::Px(5.0),
                    border_radius: BorderRadius::all(Val::Px(2.5)),
                    ..default()
                },
                BackgroundColor(Color::srgb(0.17, 0.24, 0.27)),
                MeterTrack(quantity),
                ChildOf(card),
            ))
            .id();
        world.spawn((
            Node {
                width: Val::Percent(0.0),
                height: Val::Percent(100.0),
                border_radius: BorderRadius::all(Val::Px(2.5)),
                ..default()
            },
            BackgroundColor(Color::srgb(0.42, 0.83, 0.71)),
            MeterFill(quantity),
            ChildOf(track),
        ));
        world.spawn((
            Node {
                position_type: PositionType::Absolute,
                bottom: Val::Px(4.0),
                width: Val::Px(7.0),
                height: Val::Px(7.0),
                border: UiRect::all(Val::Px(1.5)),
                border_radius: BorderRadius::all(Val::Percent(50.0)),
                ..default()
            },
            BorderColor::all(Color::srgb(0.65, 0.75, 0.80)),
            Unknown(quantity),
            decorative(),
            ChildOf(card),
        ));
        world.spawn((
            ImageNode::new(image("warning")),
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(0.0),
                right: Val::Px(0.0),
                width: Val::Px(12.0),
                height: Val::Px(12.0),
                ..default()
            },
            Visibility::Hidden,
            Warning(quantity),
            decorative(),
            ChildOf(card),
        ));
    }
    // Begin passive. Only the explicit header actions become interactive for a known selection.
    let mut pending = vec![status, root];
    while let Some(entity) = pending.pop() {
        if let Some(children) = world.get::<Children>(entity) {
            pending.extend(children.iter());
        }
        world
            .entity_mut(entity)
            .insert((bevy::picking::Pickable::IGNORE, FocusPolicy::Pass));
    }
    world.insert_resource(Icons(handles));
}
fn set_readout(world: &mut World, readout: Option<&Readout>, debug: bool) {
    for mut visibility in world
        .query_filtered::<&mut Visibility, With<StatusRoot>>()
        .iter_mut(world)
    {
        *visibility = if debug {
            Visibility::Hidden
        } else {
            Visibility::Visible
        };
    }
    for mut visible in world
        .query_filtered::<&mut Visibility, With<HudRoot>>()
        .iter_mut(world)
    {
        let next = if readout.is_some() && !debug {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if *visible != next {
            *visible = next;
        }
    }
    let id = readout.map(|r| r.stable_id);
    // Fold all 64 bits: late generations should not share the same five bars.
    let crest = ink::Crest::new(id.unwrap_or(0));
    for (mut pigment, mut accessible) in world
        .query_filtered::<(&mut BackgroundColor, &mut AccessibilityNode), With<Identity>>()
        .iter_mut(world)
    {
        pigment.0 = crest.pigment();
        accessible.set_value(id.map_or_else(String::new, |id| format!("#{id}")));
    }
    for (bar, mut node) in world.query::<(&CrestBar, &mut Node)>().iter_mut(world) {
        node.height = Val::Px(crest.bar_height(bar.0));
    }
    let name = readout.and_then(|r| r.name.as_deref());
    for mut accessible in world
        .query_filtered::<&mut AccessibilityNode, With<CreatureName>>()
        .iter_mut(world)
    {
        accessible.set_label(name.unwrap_or(""));
    }
    for (
        rename,
        mut visible,
        mut pickable,
        mut focus,
        mut interaction,
        mut border,
        mut accessible,
    ) in world
        .query_filtered::<(
            Has<RenameButton>,
            &mut Visibility,
            &mut bevy::picking::Pickable,
            &mut FocusPolicy,
            &mut Interaction,
            &mut BorderColor,
            &mut AccessibilityNode,
        ), With<SelectionAction>>()
        .iter_mut(world)
    {
        if let Some(name) = name.filter(|_| !debug) {
            *visible = Visibility::Inherited;
            *pickable = bevy::picking::Pickable::default();
            *focus = FocusPolicy::Block;
            if rename {
                accessible.set_label(format!("Name {name}"));
            }
            accessible.clear_disabled();
            accessible.clear_hidden();
        } else {
            *visible = Visibility::Hidden;
            *pickable = bevy::picking::Pickable::IGNORE;
            *focus = FocusPolicy::Pass;
            *interaction = Interaction::None;
            if rename {
                accessible.set_label("Name selected creature");
            }
            accessible.set_disabled();
            accessible.set_hidden();
        }
        *border = bevel(*interaction != Interaction::Pressed);
    }
    for mut accessible in world
        .query_filtered::<&mut AccessibilityNode, With<HudRoot>>()
        .iter_mut(world)
    {
        if readout.is_some_and(|readout| readout.holding_food) {
            accessible.set_description("Holding unconsumed food");
        } else {
            accessible.clear_description();
        }
    }
    let values = readout.map_or([None; 7], |r| r.values);
    for mut visibility in world
        .query_filtered::<&mut Visibility, With<HeldFood>>()
        .iter_mut(world)
    {
        *visibility = if readout.is_some_and(|readout| readout.holding_food) {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }
    let value = |quantity| values[QUANTITIES.iter().position(|q| *q == quantity).unwrap()];
    for (quantity, mut accessible) in world
        .query::<(&Quantity, &mut AccessibilityNode)>()
        .iter_mut(world)
    {
        accessible.set_min_numeric_value(0.0);
        accessible.set_max_numeric_value(100.0);
        if let Some(amount) = value(*quantity) {
            // Match the visible width's f32 conversion, rather than exposing
            // an independently calculated or extrapolated physiology reading.
            let percent = amount * 100.0;
            accessible.set_numeric_value(f64::from(percent));
            accessible.set_value(format!("{percent:.0}%"));
            if quantity.warning(amount) {
                accessible.set_description("Warning");
            } else {
                accessible.clear_description();
            }
        } else {
            accessible.clear_numeric_value();
            accessible.set_value("Unknown");
            accessible.clear_description();
        }
    }
    for (fill, mut node, mut color) in world
        .query::<(&MeterFill, &mut Node, &mut BackgroundColor)>()
        .iter_mut(world)
    {
        let amount = value(fill.0);
        let width = Val::Percent(amount.unwrap_or(0.0) * 100.0);
        if node.width != width {
            node.width = width;
        }
        let next = amount.map_or(Color::NONE, |v| fill.0.meter_color(v));
        if color.0 != next {
            color.0 = next;
        }
    }
    for (track, mut visible) in world
        .query::<(&MeterTrack, &mut Visibility)>()
        .iter_mut(world)
    {
        *visible = if value(track.0).is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }
    for (unknown, mut visible) in world.query::<(&Unknown, &mut Visibility)>().iter_mut(world) {
        *visible = if value(unknown.0).is_none() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }
    for (warning, mut visible) in world.query::<(&Warning, &mut Visibility)>().iter_mut(world) {
        *visible = if value(warning.0).is_some_and(|v| warning.0.warning(v)) {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }
}
fn apply_layout(world: &mut World, size: Vec2) {
    let width = (size.x - 32.0).clamp(0.0, PANEL_WIDTH);
    for mut node in world
        .query_filtered::<&mut Node, With<HudRoot>>()
        .iter_mut(world)
    {
        if node.width != Val::Px(width) {
            node.width = Val::Px(width);
        }
    }
    let short = size.y < 300.0;
    for mut node in world
        .query_filtered::<&mut Node, With<Quantity>>()
        .iter_mut(world)
    {
        node.height = Val::Px(if short { 48.0 } else { 68.0 });
        node.row_gap = Val::Px(if short { 4.0 } else { 8.0 });
    }
    for mut node in world
        .query_filtered::<&mut Node, With<QuantityIcon>>()
        .iter_mut(world)
    {
        let size = Val::Px(if short { 24.0 } else { 32.0 });
        node.width = size;
        node.height = size;
    }
}
fn selected_readout(world: &World, stable_id: WorldEntityId) -> Readout {
    let identity = world
        .get_resource::<BevyEntityMap>()
        .and_then(|map| map.bevy_entity(stable_id))
        .and_then(|entity| {
            let root = world.get::<ProductionCreatureAssemblyRoot>(entity)?;
            let visual = world.get::<Fvr04ProductionCreatureVisualMarker>(entity)?;
            (root.stable_id == stable_id
                && visual.stable_id == stable_id
                && root.organism_id == visual.organism_id)
                .then_some(root.organism_id)
        });
    let frame = world.get_resource::<LiveBrainPresentationFrameResource>();
    let row = frame.and_then(|frame| frame.current.organism(stable_id));
    identity.map_or(
        Readout {
            stable_id: stable_id.raw(),
            name: None,
            values: [None; 7],
            holding_food: false,
        },
        |organism_id| {
            let mut readout = Readout::from_row(
                stable_id,
                organism_id,
                row,
                frame.into_iter().flat_map(|frame| frame.current.objects()),
            );
            #[cfg(feature = "gpu-runtime")]
            let canonical = world
                .get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
                .map(|runtime| runtime.runtime.world());
            #[cfg(not(feature = "gpu-runtime"))]
            let canonical = None;
            readout.name = selected_name(canonical, stable_id, organism_id, row);
            readout
        },
    )
}
fn selected_name(
    canonical: Option<&HeadlessWorld>,
    stable_id: WorldEntityId,
    organism_id: OrganismId,
    row: Option<&WorldOrganismPresentationRow>,
) -> Option<String> {
    if let Some(canonical) = canonical {
        // Names are world metadata and can change while presentation is paused.
        // An available runtime is authoritative even when its target is absent.
        let object = canonical.entity(stable_id)?;
        let record = canonical.organism_registry().get(organism_id)?;
        return (stable_id.is_valid()
            && organism_id.is_valid()
            && object.id == stable_id
            && object.kind == WorldObjectKind::Agent
            && object.organism_id == Some(organism_id)
            && !object.consumed
            && record.world_entity_id() == stable_id
            && record.organism_id() == organism_id
            && record.lifecycle().is_alive())
        .then(|| object.label.clone());
    }
    row.filter(|row| valid_row(stable_id, organism_id, row))
        .map(|row| row.object.label.clone())
}
fn count_urgent_creatures(frame: Option<&LiveBrainPresentationFrameResource>) -> usize {
    let Some(frame) = frame else {
        return 0;
    };
    frame
        .current
        .organisms()
        .filter(|row| {
            !row.object.consumed
                && row.lifecycle.is_alive()
                && (QUANTITIES
                    .into_iter()
                    .any(|q| q.value(row).is_some_and(|v| q.warning(v))))
        })
        .count()
}
fn set_status(world: &mut World, count: usize, paused: bool, fast: bool) {
    let playback = if paused {
        "paused"
    } else if fast {
        "fast"
    } else {
        "playing"
    };
    for mut accessible in world
        .query_filtered::<&mut AccessibilityNode, With<StatusRoot>>()
        .iter_mut(world)
    {
        accessible.set_label(format!("Rendered creatures: {count}. Playback: {playback}"));
        accessible.clear_description();
    }
    let handle = world.resource::<Icons>().0[if paused {
        "paused"
    } else if fast {
        "fast"
    } else {
        "playing"
    }]
    .clone();
    for mut image in world
        .query_filtered::<&mut ImageNode, With<Playback>>()
        .iter_mut(world)
    {
        if image.image != handle {
            image.image = handle.clone();
        }
    }
    for mut herd in world
        .query_filtered::<&mut ImageNode, With<Count>>()
        .iter_mut(world)
    {
        herd.color = if count == 0 {
            Color::srgb(0.37, 0.43, 0.42)
        } else {
            INK
        };
    }
}
fn set_urgent_status(world: &mut World, urgent_count: usize) {
    if urgent_count > 0 {
        for mut herd in world
            .query_filtered::<&mut ImageNode, With<Count>>()
            .iter_mut(world)
        {
            herd.color = URGENT_INK;
        }
    }
    for mut accessible in world
        .query_filtered::<&mut AccessibilityNode, With<StatusRoot>>()
        .iter_mut(world)
    {
        if urgent_count > 0 {
            accessible.set_description(format!("Urgent care needed: {urgent_count}"));
        } else {
            accessible.clear_description();
        }
    }
}
fn panel_bottom(size: Vec2) -> f32 {
    let width = (size.x - 32.0).clamp(0.0, PANEL_WIDTH);
    let columns = ((width - 18.0 + 8.0) / 60.0).floor().max(1.0) as usize;
    let rows = QUANTITIES.len().div_ceil(columns);
    76.0 + 18.0
        + HEADER_HEIGHT
        + 4.0
        + rows as f32 * if size.y < 300.0 { 48.0 } else { 68.0 }
        + (rows - 1) as f32 * 6.0
}
fn adapt_bottom_controls_visibility(world: &mut World, size: Vec2, selected_visible: bool) {
    let occupied_top = care_dock::occupied_top(world, size);
    if occupied_top < 72.0 {
        for mut visible in world
            .query_filtered::<&mut Visibility, With<StatusRoot>>()
            .iter_mut(world)
        {
            *visible = Visibility::Hidden;
        }
    }
    if selected_visible && panel_bottom(size) + 8.0 > occupied_top {
        for mut visible in world
            .query_filtered::<&mut Visibility, With<HudRoot>>()
            .iter_mut(world)
        {
            *visible = Visibility::Hidden;
        }
    }

    sync_accessibility_visibility(world);
}
fn sync_accessibility_visibility(world: &mut World) {
    let roots = world
        .query_filtered::<Entity, Or<(With<HudRoot>, With<StatusRoot>)>>()
        .iter(world)
        .collect::<Vec<_>>();
    let mut pending = roots
        .into_iter()
        .map(|entity| (entity, true))
        .collect::<Vec<_>>();
    while let Some((entity, parent_visible)) = pending.pop() {
        let visible =
            parent_visible && world.get::<Visibility>(entity) != Some(&Visibility::Hidden);
        if let Some(children) = world.get::<Children>(entity) {
            pending.extend(children.iter().map(|child| (child, visible)));
        }
        let decorative = world.get::<HudDecoration>(entity).is_some();
        if let Some(mut accessible) = world.get_mut::<AccessibilityNode>(entity) {
            if visible && !decorative {
                accessible.clear_hidden();
            } else {
                accessible.set_hidden();
            }
        }
    }
}
pub(super) fn sync(world: &mut World) {
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let debug = ux.debug_mode;
    let paused = ux.settings.paused;
    let fast = ux.settings.playback_mode() != crate::ProductionRunMode::OneX;
    let count = world
        .resource::<Fvr03ProductionVoxelSceneResource>()
        .creature_render_count;
    let selected = world
        .resource::<Fvr03ProductionVoxelSelectionResource>()
        .selected
        .filter(|r| r.kind == StableVoxelRefKind::Creature)
        .and_then(|r| r.stable_id);
    let readout = selected
        .filter(|_| !debug)
        .map(|stable_id| selected_readout(world, stable_id));
    set_readout(world, readout.as_ref(), debug);
    set_status(world, count, paused, fast);
    let urgent_count =
        count_urgent_creatures(world.get_resource::<LiveBrainPresentationFrameResource>());
    set_urgent_status(world, urgent_count);
    let size = world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .next()
        .map_or(Vec2::new(1280.0, 720.0), |window| {
            Vec2::new(window.width(), window.height())
        });
    apply_layout(world, size);
    adapt_bottom_controls_visibility(world, size, readout.is_some() && !debug);
    apply_player_settings(world, size, debug, urgent_count);
}

fn apply_player_settings(world: &mut World, size: Vec2, debug: bool, urgent_count: usize) {
    let Some((
        show_status_bar,
        show_creature_panel,
        hud_opacity,
        safe_area_pct,
        cb_mode,
        cb_intensity,
        high_contrast,
    )) = world
        .get_resource::<super::settings_runtime::PlayerSettingsState>()
        .map(|s| {
            let live = s.live_preview();
            (
                live.interface.show_status_bar,
                live.interface.show_creature_panel,
                f32::from(live.interface.hud_opacity_percent.clamp(25, 100)) / 100.0,
                live.display.safe_area_percent.clamp(85, 100),
                live.accessibility.colorblind_mode,
                f32::from(live.accessibility.colorblind_intensity_percent.min(100)) / 100.0,
                live.accessibility.high_contrast_mode,
            )
        })
    else {
        return;
    };

    let inset_x = ((100.0 - f32::from(safe_area_pct)) * 0.5) * 0.01 * size.x;
    let inset_y = ((100.0 - f32::from(safe_area_pct)) * 0.5) * 0.01 * size.y;
    let panel_bg = PANEL.with_alpha(PANEL.alpha() * hud_opacity);
    let panel_border = if high_contrast {
        BorderColor::all(Color::WHITE)
    } else {
        ink::bevel(true)
    };

    for (mut node, mut vis, mut acc, mut bg, mut border) in world
        .query_filtered::<(
            &mut Node,
            &mut Visibility,
            &mut AccessibilityNode,
            &mut BackgroundColor,
            &mut BorderColor,
        ), With<StatusRoot>>()
        .iter_mut(world)
    {
        node.left = Val::Px(16.0 + inset_x);
        node.top = Val::Px(16.0 + inset_y);
        bg.0 = panel_bg;
        *border = panel_border;
        if !show_status_bar {
            *vis = Visibility::Hidden;
            acc.set_hidden();
        }
    }

    for (mut node, mut vis, mut acc, mut bg, mut border) in world
        .query_filtered::<(
            &mut Node,
            &mut Visibility,
            &mut AccessibilityNode,
            &mut BackgroundColor,
            &mut BorderColor,
        ), With<HudRoot>>()
        .iter_mut(world)
    {
        node.left = Val::Px(16.0 + inset_x);
        node.top = Val::Px(72.0 + inset_y);
        bg.0 = panel_bg;
        *border = panel_border;
        if debug || !show_creature_panel {
            *vis = Visibility::Hidden;
            acc.set_hidden();
        }
    }

    if cb_mode != crate::player_settings::ColorblindMode::Off && cb_intensity > 0.0 {
        for mut fill_bg in world
            .query_filtered::<&mut BackgroundColor, With<MeterFill>>()
            .iter_mut(world)
        {
            if fill_bg.0 != Color::NONE {
                let srgba = fill_bg.0.to_srgba();
                let shifted = crate::player_settings::transform_color_rgb(
                    [srgba.red, srgba.green, srgba.blue],
                    cb_mode,
                    cb_intensity,
                );
                fill_bg.0 = Color::srgba(shifted[0], shifted[1], shifted[2], srgba.alpha);
            }
        }
        if urgent_count > 0 {
            let u = URGENT_INK.to_srgba();
            let shifted = crate::player_settings::transform_color_rgb(
                [u.red, u.green, u.blue],
                cb_mode,
                cb_intensity,
            );
            for mut herd in world
                .query_filtered::<&mut ImageNode, With<Count>>()
                .iter_mut(world)
            {
                herd.color = Color::srgb(shifted[0], shifted[1], shifted[2]);
            }
        }
    }
}

#[cfg(test)]
#[path = "status_hud/data_tests.rs"]
mod data_tests;
