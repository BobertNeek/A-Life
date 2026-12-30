//! Fired-clay player care controls. Feedback distinguishes queued care, physical
//! placement, and rejection; queued stimuli do not establish a creature response.
use super::{
    hud_skin as skin,
    ui_kit::{set_display_if_changed, set_text_if_changed},
    *,
};
use crate::production_voxel_renderer::ui_kit::UiPointer;
use accesskit::{Action as AccessibleAction, Role};
use bevy::a11y::{AccessibilityNode, ActionRequest};
use bevy::ecs::message::MessageCursor;
use bevy::image::{CompressedImageFormats, ImageSampler, ImageType};
use bevy::prelude::*;
use bevy::ui::{BorderColor, FocusPolicy, UiRect};

mod notice;
pub(super) use notice::fit_notice;
mod satchel;
#[cfg(feature = "gpu-runtime")]
pub(super) use satchel::{food_detail, food_name};

/// Full-colour reliefs are independent of the small, tintable feedback marks
/// projected above a creature. Upload the baked meshes once per scene.
#[derive(Resource)]
struct Reliefs(BTreeMap<&'static str, Handle<Image>>);
#[derive(Component)]
pub(super) struct ReliefKey;

fn load_reliefs(world: &mut World) -> Reliefs {
    macro_rules! fired {
        ($($name:literal),+ $(,)?) => {
            [$(($name, decode_png(world, include_bytes!(concat!("../../../../assets/ui/ceramic/", $name, ".png"))))),+]
        };
    }
    Reliefs(BTreeMap::from(fired!(
        "food", "touch", "toy", "roll", "praise", "scold", "slap", "speech", "satchel", "tool", "clay", "sow", "water",
        "watch", "pick", "offer", "return",
    )))
}

pub(super) fn relief(world: &World, key: &str) -> Handle<Image> {
    world.resource::<Reliefs>().0[key].clone()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Component)]
pub(super) enum Action {
    Food,
    Pet,
    Toy,
    Praise,
    Scold,
    Slap,
    Speech,
}
pub(super) const ACTIONS: [Action; 7] =
    [Action::Food, Action::Pet, Action::Toy, Action::Praise, Action::Scold, Action::Slap, Action::Speech];

impl Action {
    fn index(self) -> usize {
        self as usize
    }
    pub(super) fn icon(self) -> &'static str {
        ["food", "touch", "toy", "praise", "scold", "slap", "speech"][self as usize]
    }
    fn label(self) -> &'static str {
        ["Food placement", "Pet", "Toy", "Praise", "Scold", "Slap", "Speech"][self as usize]
    }
    fn binding(self) -> crate::player_settings::GameAction {
        use crate::player_settings::GameAction as GA;
        [GA::PlaceFood, GA::Pet, GA::OfferToy, GA::Praise, GA::Scold, GA::Slap, GA::OpenSpeech][self as usize]
    }
    fn accessible_label(self, key: &str, ball: bool) -> String {
        let label = match self {
            Self::Food => "Place food near a creature or on selected ground.",
            Self::Pet => "Pet.",
            Self::Toy if ball => "Roll this ball toward its chime table.",
            Self::Toy => "Offer a toy to a selected creature, or roll a selected ball toward its chime table.",
            Self::Praise => "Praise.",
            Self::Scold => "Scold.",
            Self::Slap => "Slap. Can hurt even a sleeping creature.",
            Self::Speech => "Open speech composer.",
        };
        if key == "Unbound" {
            label.to_owned()
        } else if matches!(self, Self::Pet | Self::Praise | Self::Scold | Self::Slap) {
            format!("{label} {key}. With no creature selected, keys check under the pointer first, then the creature you follow.")
        } else {
            format!("{label} {key}.")
        }
    }
    pub(super) fn queued_status(self) -> String {
        format!("{} offered; queued stimulus, effect unconfirmed", self.label())
    }
}

#[cfg_attr(
    not(any(feature = "gpu-runtime", test)),
    expect(dead_code, reason = "The dock displays all outcomes, but only a live runtime can submit interactions.")
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Evidence {
    #[default]
    None,
    Queued,
    Received,
    Placed(WorldEntityId),
    Rolled(WorldEntityId),
    Asleep,
    Unnoticed,
    Rejected,
    NoToyAvailable,
    ToyNotPlaced,
    RollRejected,
    Unavailable,
}
impl Evidence {
    fn label(self) -> Option<&'static str> {
        match self {
            Self::Queued => Some("Queued"),
            Self::Received => Some("Received"),
            Self::Placed(_) => Some("Placed"),
            Self::Rolled(_) => Some("Rolled"),
            Self::Asleep => Some("Asleep"),
            Self::Unnoticed => Some("Not sensed"),
            Self::Rejected => Some("Rejected"),
            Self::NoToyAvailable => Some("Offer failed"),
            Self::ToyNotPlaced => Some("Not placed"),
            Self::RollRejected => Some("Roll failed"),
            Self::Unavailable => Some("Unavailable"),
            Self::None => None,
        }
    }
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub(super) enum Accessory {
    Garden,
}

#[cfg(feature = "gpu-runtime")]
#[derive(Clone, Copy)]
pub(super) struct HandFocus {
    pub guard: Option<StableVoxelObjectRef>,
    pub point: Vec2,
    pub gift: Option<WorldEntityId>,
}
#[cfg(feature = "gpu-runtime")]
impl HandFocus {
    pub(super) fn bed(t: VoxelTileCoord) -> Self {
        Self {
            guard: Some(super::orchard::selected_soil(t)),
            gift: None,
            point: Vec2::new(t.x as f32 + 0.5, t.z as f32 + 0.5),
        }
    }
}

#[derive(Resource, Default)]
pub(crate) struct State {
    pub(crate) tools_suspended: bool,
    notice: notice::Feedback,
    pending: Option<Action>,
    feed_open: bool,
    feed_focus: usize,
    feed_hover: Option<usize>,
    feed_aim: Option<StableVoxelObjectRef>,
    feed_choice: Option<alife_world::FoodVariety>,
    drawer: satchel::Drawer,
    garden_pending: bool,
    pub(super) last_gift: Option<WorldEntityId>,
    pub(super) garden_armed: bool,
    pub(super) garden_pointer: bool,
    garden_last_cursor: Option<Vec2>,
    #[cfg(feature = "gpu-runtime")]
    pub(super) garden_cursor: Option<VoxelTileCoord>,
    pub(super) garden_ground_click: bool,
    #[cfg(feature = "gpu-runtime")]
    pub(super) wick_pot: Option<super::orchard::WickPot>,
    #[cfg(feature = "gpu-runtime")]
    pub(super) wick_watch: Option<alife_world::orchard::OrchardBed>,
    #[cfg(feature = "gpu-runtime")]
    pub(super) wick_return: Option<super::orchard::WickReturn>,
    #[cfg(feature = "gpu-runtime")]
    pub(super) hand_focus: Option<HandFocus>,
    #[cfg(feature = "gpu-runtime")]
    pub(super) framing: Option<(HandFocus, f32)>,
    #[cfg(feature = "gpu-runtime")]
    pub(super) garden_effect: Option<(VoxelTileCoord, alife_world::orchard::OrchardReceipt)>,
    captured: bool,
    pub(super) passive_toolbar_hover: bool,
    release_gate: bool,
    pressed: [bool; 7],
    pub(crate) speech_opened: bool,
    accessible_reader: MessageCursor<ActionRequest>,
    selected: Option<StableVoxelObjectRef>,
    evidence: [Evidence; 7],
    awaiting_care: [Option<notice::AwaitingCare>; 7],
}

impl State {
    // Changing tools or moving to a gift must not replay a planting gesture,
    // basket target or inventory transfer at the new location.
    pub(super) fn put_away(&mut self) {
        self.pending = None;
        self.feed_open = false;
        self.feed_choice = None;
        self.feed_aim = None;
        self.garden_pending = false;
        self.garden_armed = false;
        self.garden_ground_click = false;
        self.garden_pointer = false;
        self.drawer.open = false;
        // A Find button can disappear before the camera handles this frame.
        // Keep the HUD's capture until collect_input samples the next input.
        self.speech_opened = false;
        #[cfg(feature = "gpu-runtime")]
        {
            self.garden_cursor = None;
            self.wick_pot = None;
            self.wick_watch = None;
            self.hand_focus = None;
            self.framing = None;
        }
    }

    #[cfg(feature = "gpu-runtime")]
    pub(super) fn blocks_hud_shortcuts(&self) -> bool {
        // Escape closes an open satchel even with the cursor over the island.
        self.captured || self.drawer.open || self.garden_armed || self.hand_focus.is_some()
    }

    #[cfg(feature = "production-voxel-frontend")]
    pub(super) fn owns_ground_press(&self) -> bool {
        self.drawer.open || self.garden_armed || self.feed_open || self.release_gate
    }

    // Both trays open directly above the care keys, where their hints normally sit.
    pub(super) fn picker_open(&self) -> bool {
        self.feed_open || self.drawer.open
    }
    pub(super) fn camera_keys_allowed(&self) -> bool {
        !self.feed_open
    }
    #[cfg(feature = "gpu-runtime")]
    pub(super) fn take_garden(&mut self) -> bool {
        std::mem::take(&mut self.garden_pending)
    }
    pub(super) fn found_creature(&mut self) {
        self.notice.found();
    }

    pub(super) fn take_pending(&mut self) -> Option<Action> {
        self.pending.take()
    }
    pub(super) fn take_feed_choice(&mut self) -> Option<(alife_world::FoodVariety, Option<StableVoxelObjectRef>)> {
        Some((self.feed_choice.take()?, self.feed_aim.take()))
    }
    pub(super) fn observe_selection(&mut self, selected: Option<StableVoxelObjectRef>) {
        let same_body = self.selected.zip(selected).is_some_and(|(old, new)| {
            old.kind == StableVoxelRefKind::Creature
                && old.kind == new.kind
                && old.stable_id.is_some()
                && old.stable_id == new.stable_id
        });
        if self.selected != selected && !same_body {
            self.evidence = [Evidence::None; 7];
            self.awaiting_care = [None; 7];
        }
        self.selected = selected;
    }
    pub(super) fn record(&mut self, action: Action, evidence: Evidence) {
        if let Evidence::Placed(id) | Evidence::Rolled(id) = evidence {
            self.last_gift = Some(id);
        }
        self.evidence[action.index()] = evidence;
        self.awaiting_care[action.index()] = None;
        self.notice.care(action, evidence);
    }
    #[cfg(feature = "gpu-runtime")]
    pub(super) fn garden_note(&mut self, text: impl Into<String>) {
        self.notice.show(text.into());
    }

    #[cfg(feature = "gpu-runtime")]
    pub(super) fn reset(&mut self) {
        let (captured, release_gate, pressed, speech_opened) =
            (self.captured, self.release_gate, self.pressed, self.speech_opened);
        let reader = std::mem::take(&mut self.accessible_reader);
        *self = Self { captured, release_gate, pressed, speech_opened, accessible_reader: reader, ..Self::default() };
    }
}

#[derive(Component)]
struct DockRoot;
#[derive(Component)]
struct Glyph(Action);
#[derive(Component)]
struct Marker(Action);
#[derive(Component)]
struct ErrorMarker;
#[derive(Component)]
struct Badge;
#[derive(Component)]
struct CareTooltip(Action);
#[derive(Component)]
struct Hotkey(crate::player_settings::GameAction);
#[derive(Component)]
struct FeedPicker;
#[derive(Component)]
struct DockPopup;
#[derive(Component)]
struct FeedHint;
#[derive(Component)]
struct FeedChoice(usize);
#[derive(Resource)]
struct Icons(BTreeMap<&'static str, Handle<Image>>);
#[derive(Resource, Default, PartialEq)]
struct DockLabelCache {
    keys: [&'static str; 9],
    ball: bool,
    button_target: Option<String>,
    retarget: bool,
    // None forces the first refresh, including when the button target changes.
    evidence: Option<[Option<&'static str>; 7]>,
}

fn accessible(role: Role, label: &str) -> AccessibilityNode {
    let mut node = accesskit::Node::new(role);
    node.set_label(label);
    AccessibilityNode(node)
}
fn decoration_accessibility() -> AccessibilityNode {
    let mut node = accessible(Role::Image, "");
    node.set_hidden();
    node
}

const HEIGHT: f32 = 78.0;
const BOTTOM: f32 = 12.0;
const WIDTH: f32 = 608.0;
const KEY: f32 = 62.0;
const CARE_LABELS: [&str; 7] = ["Feed", "Pet", "Toy", "Praise", "Scold", "Slap", "Talk"];
// These describe the fresh food, never a prediction of what an animal will choose.
const BASKET: [(&str, alife_world::FoodVariety, &str); 3] = [
    ("Pear", alife_world::FoodVariety::LanternPear, "Warming"),
    ("Root", alife_world::FoodVariety::SweetRoot, "Filling"),
    ("Seed", alife_world::FoodVariety::MeadowSeed, "Keeps well"),
];
const EMBEDDED: [(&str, &[u8]); 12] = [
    ("food", include_bytes!("../../../../assets/ui/care_dock/food.png")),
    ("touch", include_bytes!("../../../../assets/ui/care_dock/touch.png")),
    ("toy", include_bytes!("../../../../assets/ui/care_dock/toy.png")),
    ("roll", include_bytes!("../../../../assets/ui/care_dock/roll.png")),
    ("praise", include_bytes!("../../../../assets/ui/care_dock/praise.png")),
    ("speech", include_bytes!("../../../../assets/ui/care_dock/speech.png")),
    ("scold", include_bytes!("../../../../assets/ui/care_dock/scold.png")),
    ("slap", include_bytes!("../../../../assets/ui/care_dock/slap.png")),
    ("pending", include_bytes!("../../../../assets/ui/care_dock/pending.png")),
    ("failed", include_bytes!("../../../../assets/ui/care_dock/failed.png")),
    ("unavailable", include_bytes!("../../../../assets/ui/care_dock/unavailable.png")),
    ("placement", include_bytes!("../../../../assets/ui/care_dock/placement.png")),
];

pub(crate) fn dock_size(viewport: Vec2) -> Vec2 {
    let w = (viewport.x - 24.).clamp(248., WIDTH);
    Vec2::new(w, (key_width(w) + 16.).min(HEIGHT))
}

fn key_width(width: f32) -> f32 {
    ((width - 49.) / 9.).min(KEY)
}

fn key_face(image: Handle<Image>) -> impl Bundle {
    (
        ImageNode::new(image),
        Node { width: percent(100), height: percent(100), flex_shrink: 0., ..default() },
        skin::decoration(),
    )
}

fn key_frame() -> impl Bundle {
    (
        ReliefKey,
        UiPointer::None,
        FocusPolicy::Block,
        Node { border_radius: BorderRadius::all(px(13)), ..skin::button(KEY, KEY) },
        BackgroundColor(Color::NONE),
        BorderColor::all(Color::NONE),
    )
}
pub(super) fn safe_inset(world: &World, size: Vec2) -> Vec2 {
    let safe = world
        .get_resource::<super::settings_runtime::PlayerSettingsState>()
        .map_or(100, |s| s.live_preview().display.safe_area_percent.clamp(85, 100));
    size * (f32::from(100 - safe) * 0.005)
}

fn dock_bottom(world: &World, size: Vec2) -> f32 {
    BOTTOM + safe_inset(world, size).y
}
pub(crate) fn dock_top_from_bottom(world: &World, size: Vec2) -> f32 {
    dock_bottom(world, size) + dock_size(size).y
}

pub(super) fn spawn_accessory(
    world: &mut World,
    parent: Entity,
    accessory: Accessory,
    image: Handle<Image>,
    label: &'static str,
) -> (Entity, Entity) {
    let root =
        world.spawn((accessory, Name::new(label), key_frame(), skin::label(Role::Button, label), ChildOf(parent))).id();
    let icon = world.spawn((key_face(image), ChildOf(root))).id();
    hotkey_badge(world, root, crate::player_settings::GameAction::GardenTool);
    (root, icon)
}

fn hotkey_badge(world: &mut World, button: Entity, action: crate::player_settings::GameAction) {
    let key = action.default_slot().primary.map_or("", crate::player_settings::BindableKey::label);
    let badge = world
        .spawn((
            Badge,
            ChildOf(button),
            skin::decoration(),
            BackgroundColor(Color::srgba_u8(25, 15, 16, 241)),
            Node {
                position_type: PositionType::Absolute,
                bottom: px(-2),
                right: px(-1),
                min_width: px(14),
                justify_content: JustifyContent::Center,
                padding: UiRect::axes(px(3), px(1)),
                ..skin::border(0.0, 5.0)
            },
        ))
        .id();
    world.spawn((skin::text(key, 10.0), Hotkey(action), ChildOf(badge)));
}

fn spawn_feed_picker(world: &mut World, parent: Entity) {
    let picker = world
        .spawn((
            FeedPicker,
            DockPopup,
            GlobalZIndex(68),
            Name::new("Feed basket"),
            UiPointer::None,
            FocusPolicy::Block,
            skin::label(Role::Group, "Feed basket"),
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                bottom: percent(115),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                row_gap: px(5),
                padding: UiRect::all(Val::Px(5.0)),
                ..skin::border(1.5, 10.0)
            },
            BackgroundColor(skin::PANEL),
            BorderColor::all(skin::BRONZE),
            ChildOf(parent),
        ))
        .id();
    const RETARGET: &str = "No clear spot. Press Esc,\nclick open ground, then Feed.";
    let mut hint = skin::label(Role::Status, RETARGET);
    hint.set_live(accesskit::Live::Polite);
    hint.set_hidden();
    world.spawn((
        FeedHint,
        Text::new(RETARGET),
        TextColor(skin::IVORY),
        TextFont::from_font_size(14.),
        TextLayout::justify(Justify::Center),
        hint,
        Node { display: Display::None, ..default() },
        FocusPolicy::Pass,
        bevy::picking::Pickable::IGNORE,
        ChildOf(picker),
    ));
    let row = world
        .spawn((
            Node { column_gap: px(4), ..default() },
            FocusPolicy::Pass,
            bevy::picking::Pickable::IGNORE,
            ChildOf(picker),
        ))
        .id();
    for (idx, (label, _, detail)) in BASKET.into_iter().enumerate() {
        let mut description = skin::label(Role::Button, label);
        description.set_description(detail);
        let btn = world
            .spawn((
                FeedChoice(idx),
                UiPointer::None,
                FocusPolicy::Block,
                description,
                Node { flex_direction: FlexDirection::Column, border: UiRect::all(px(2)), ..skin::button(86., 48.) },
                BackgroundColor(skin::WELL),
                BorderColor::all(skin::SEAM),
                ChildOf(row),
            ))
            .id();
        world.spawn((skin::text(label, 15.0), ChildOf(btn)));
        world.spawn((skin::text(detail, 12.0), ChildOf(btn)));
    }
}

pub(super) fn decode_png(world: &mut World, bytes: &[u8]) -> Handle<Image> {
    let image = Image::from_buffer(
        bytes,
        ImageType::Extension("png"),
        CompressedImageFormats::NONE,
        true,
        ImageSampler::linear(),
        RenderAssetUsages::default(),
    )
    .expect("embedded Hand glyph");
    world.resource_mut::<Assets<Image>>().add(image)
}

pub(super) fn spawn(world: &mut World) {
    world.init_resource::<State>();
    world.init_resource::<DockLabelCache>();
    world.init_resource::<Assets<Image>>();
    let fired = load_reliefs(world);
    world.insert_resource(fired);
    let icons: BTreeMap<_, _> = EMBEDDED.into_iter().map(|(n, b)| (n, decode_png(world, b))).collect();
    let root = world
        .spawn((
            Name::new("Player care dock"),
            DockRoot,
            UiPointer::None,
            accessible(Role::Toolbar, "Player care"),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Px(WIDTH),
                height: Val::Px(HEIGHT),
                bottom: Val::Px(BOTTOM),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceBetween,
                padding: UiRect::axes(px(7), px(4)),
                ..skin::border(1.5, 18.0)
            },
            BackgroundColor(skin::PANEL),
            BorderColor::all(skin::BRONZE),
            skin::shadow(),
            BackgroundGradient::from(LinearGradient::new(
                LinearGradient::TO_BOTTOM,
                vec![
                    ColorStop::new(Color::srgba_u8(144, 86, 54, 102), percent(0)),
                    ColorStop::new(Color::srgba_u8(54, 34, 34, 25), percent(25)),
                    ColorStop::new(Color::srgba_u8(9, 4, 10, 106), percent(94)),
                    ColorStop::new(Color::srgba_u8(157, 78, 40, 105), percent(100)),
                ],
            )),
            GlobalZIndex(60),
            FocusPolicy::Block,
        ))
        .id();
    spawn_feed_picker(world, root);
    for (action, label) in ACTIONS.into_iter().zip(CARE_LABELS) {
        let key = world.get_resource::<settings_runtime::PlayerSettingsState>().map_or_else(
            || action.binding().default_slot().primary.map_or("Unbound", crate::player_settings::BindableKey::label),
            |s| s.first_key_label(action.binding()),
        );
        let button = world
            .spawn((
                Name::new(format!("Player {label}")),
                key_frame(),
                skin::label(Role::Button, action.accessible_label(key, false)),
                action,
                ChildOf(root),
            ))
            .id();
        world.spawn((Glyph(action), key_face(relief(world, action.icon())), ChildOf(button)));
        hotkey_badge(world, button, action.binding());
        let tip = skin::tooltip(world, button, label, false);
        world.entity_mut(tip).insert(CareTooltip(action));
        world.spawn((
            Marker(action),
            decoration_accessibility(),
            ImageNode::new(icons["unavailable"].clone()),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Px(10.0),
                height: Val::Px(10.0),
                left: Val::Px(2.0),
                top: Val::Px(2.0),
                ..default()
            },
            bevy::picking::Pickable::IGNORE,
            FocusPolicy::Pass,
            Visibility::Hidden,
            ChildOf(button),
        ));
    }
    world.spawn((
        ErrorMarker,
        decoration_accessibility(),
        ImageNode::new(icons["failed"].clone()).with_color(skin::CORAL),
        Node {
            position_type: PositionType::Absolute,
            width: Val::Px(14.0),
            height: Val::Px(14.0),
            right: Val::Px(0.0),
            top: Val::Px(-16.0),
            ..default()
        },
        Visibility::Hidden,
        bevy::picking::Pickable::IGNORE,
        FocusPolicy::Pass,
        ChildOf(root),
    ));
    super::orchard::spawn_tool(world, root);
    satchel::spawn(world, root);
    notice::spawn(world);
    #[cfg(feature = "gpu-runtime")]
    super::field_signs::glass::spawn(world);
    super::live_care_feedback::prepare_art(world, &icons);
    world.insert_resource(Icons(icons));
}

pub(crate) fn collect_input(world: &mut World) {
    if !ordinary_world_input(world) {
        // Hovering the closed Shaper button also captures a pointer for
        // one frame. Only an actual switch of tools clears the player's aim.
        if station_or_shaper_open(world) {
            // The station or Shaper now has its own input loop.
            let mut dock = world.resource_mut::<State>();
            dock.put_away();
            dock.captured = false;
            let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
            if ux.pending_food_move.is_some() {
                ux.pending_food_move = None;
            }
            if ux.show_help {
                ux.show_help = false;
            }
        }
        world.resource_mut::<State>().tools_suspended = true;
        return;
    }
    world.resource_mut::<State>().tools_suspended = false;
    let menu_blocked =
        world.get_resource::<menu::MenuState>().is_some_and(|s| menu::is_open(s) || menu::is_captured(s));
    #[cfg(feature = "gpu-runtime")]
    let conv_blocked = world
        .get_resource::<ProductionConversationLineageUiState>()
        .is_some_and(|s| s.blocks_dock_input(world, world.resource::<State>().feed_open));
    #[cfg(not(feature = "gpu-runtime"))]
    let conv_blocked = false;
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let debug = ux.debug_mode;
    let editing = ux.show_help || ux.pending_food_move.is_some() || world.resource::<State>().garden_armed;
    let (left_down, left_just, mouse_idle) = {
        let m = world.resource::<ButtonInput<MouseButton>>();
        let idle = m.get_pressed().next().is_none()
            && m.get_just_pressed().next().is_none()
            && m.get_just_released().next().is_none();
        (m.pressed(MouseButton::Left), m.just_pressed(MouseButton::Left), idle)
    };
    let mut pressed = [false; 7];
    for (a, i) in world.query::<(&Action, &UiPointer)>().iter(world) {
        pressed[a.index()] = *i == UiPointer::Pressed;
    }
    let visible_tools: Vec<_> = world
        .query::<(Entity, &Accessory, &UiPointer, &Visibility)>()
        .iter(world)
        .filter(|(_, _, _, v)| **v != Visibility::Hidden)
        .map(|(e, a, i, _)| (e.to_bits(), *a, *i))
        .collect();
    let release_gate = world.resource::<State>().release_gate;
    let prev_pressed = world.resource::<State>().pressed;
    let pointer_tool = (left_just && !release_gate)
        .then(|| visible_tools.iter().find_map(|(_, a, i)| (*i == UiPointer::Pressed).then_some(*a)))
        .flatten();
    let click_ptr =
        ACTIONS.into_iter().find(|a| left_just && !release_gate && pressed[a.index()] && !prev_pressed[a.index()]);
    let primary = world.query_filtered::<&Window, With<PrimaryWindow>>().iter(world).next();
    let cursor = primary.and_then(Window::cursor_position);
    let focused = primary.is_none_or(|w| w.focused);
    let blocked = menu_blocked || conv_blocked || debug || !focused || station_open(world);

    let controls: Vec<_> = world.query::<(Entity, &Action)>().iter(world).map(|(e, a)| (e.to_bits(), *a)).collect();
    let feed_was_open = world.resource::<State>().feed_open;
    let choices: Vec<_> = if feed_was_open {
        world.query::<(Entity, &FeedChoice, &UiPointer)>().iter(world).map(|(e, c, i)| (e.to_bits(), c.0, *i)).collect()
    } else {
        Vec::new()
    };
    let (accessible_click, accessible_tool, accessible_food) = world.resource_scope(|world, mut state: Mut<State>| {
        let (mut act, mut tool, mut food) = (None, None, None);
        if let Some(messages) = world.get_resource::<Messages<ActionRequest>>() {
            for req in state.accessible_reader.read(messages) {
                if !blocked && req.0.action == AccessibleAction::Click {
                    let t = req.0.target_node.0;
                    tool = visible_tools.iter().find_map(|(e, a, _)| (*e == t).then_some(*a)).or(tool);
                    act = controls.iter().find_map(|(e, a)| (*e == t).then_some(*a)).or(act);
                    food = choices.iter().find_map(|(e, c, _)| (*e == t).then_some(*c)).or(food);
                }
            }
        }
        (act, tool, food)
    });

    let hud = world.get_resource::<status_hud::HudInput>();
    let hud_pointer = hud.is_some_and(|i| i.pointer);
    let hud_talk = hud.is_some_and(|i| i.action == Some(status_hud::Control::Talk));
    let click = click_ptr.or(accessible_click).or(hud_talk.then_some(Action::Speech));
    // Storage mutates the live world immediately, before the composer can
    // consume the first letter. Keep the actual Talk click and pointer capture.
    #[cfg(feature = "gpu-runtime")]
    let opening_editor = !blocked
        && world.contains_resource::<ProductionConversationLineageUiState>()
        && (click == Some(Action::Speech)
            || (left_just && crate::production_conversation_lineage_ui::rename_pressed(world)));
    #[cfg(not(feature = "gpu-runtime"))]
    let opening_editor = false;
    let drawer = satchel::collect(world, blocked || opening_editor, left_just && !release_gate);
    let feed_enabled = world.get_resource::<creature_grounding::SelectedTerrain>().is_some_and(|t| island::is_v2(&t.0));
    let food_slot = world.get_resource::<settings_runtime::PlayerSettingsState>().map_or_else(
        || Action::Food.binding().default_slot(),
        |s| s.live_preview().kbm.slot_for(Action::Food.binding()),
    );
    let food_keys: Vec<KeyCode> = [food_slot.primary, food_slot.secondary]
        .into_iter()
        .flatten()
        .map(settings_runtime::bindable_to_keycode)
        .collect();
    let (feed_key, cancel_feed, prev_food, next_food, choose_food) =
        world.get_resource::<ButtonInput<KeyCode>>().map_or((false, false, false, false, false), |k| {
            (
                !ux_input::system_chord(k) && food_keys.iter().any(|&key| k.just_pressed(key)),
                k.just_pressed(KeyCode::Escape),
                k.just_pressed(KeyCode::ArrowLeft),
                k.just_pressed(KeyCode::ArrowRight),
                k.any_just_pressed([KeyCode::Enter, KeyCode::NumpadEnter]),
            )
        });
    let mut feed_click = (left_just && !release_gate)
        .then(|| choices.iter().find(|(_, _, i)| *i == UiPointer::Pressed).map(|(_, c, _)| *c))
        .flatten()
        .or(accessible_food);
    let mut toolbar_hover = false;
    let mut toolbar_press = false;
    for &pointer in world
        .query_filtered::<&UiPointer, Or<(With<Action>, With<DockRoot>)>>()
        .iter(world)
        .chain(visible_tools.iter().map(|(_, _, i)| i))
    {
        toolbar_hover |= pointer == UiPointer::Hovered;
        toolbar_press |= pointer == UiPointer::Pressed;
    }
    let other_pointer = toolbar_press
        || drawer.captured
        || hud_pointer
        || choices.iter().any(|(_, _, i)| *i != UiPointer::None)
        || (feed_was_open
            && world.query_filtered::<&UiPointer, With<FeedPicker>>().iter(world).any(|i| *i != UiPointer::None));
    let pointer = toolbar_hover || other_pointer;
    let toggle_feed = feed_enabled && !blocked && !opening_editor && (feed_key || click == Some(Action::Food));
    let feed_aim = (toggle_feed && feed_key)
        .then(|| world.get_resource::<Fvr03ProductionVoxelSelectionResource>().and_then(|s| s.hovered))
        .flatten();
    if feed_enabled && !blocked && (toggle_feed || feed_was_open) {
        if let Some(mut keys) = world.get_resource_mut::<ButtonInput<KeyCode>>() {
            if toggle_feed {
                for &k in &food_keys {
                    keys.clear_just_pressed(k);
                }
            }
            if feed_was_open {
                for k in
                    [KeyCode::Escape, KeyCode::ArrowLeft, KeyCode::ArrowRight, KeyCode::Enter, KeyCode::NumpadEnter]
                {
                    keys.clear_just_pressed(k);
                }
            }
        }
    }
    let engaged =
        world.get_resource::<god_hand::HandInteraction>().is_some_and(|h| h.held.is_some() || h.leading.is_some());
    let ground_click = left_just && !pointer;
    let tool = pointer_tool.or(accessible_tool).filter(|_| !blocked && click.is_none());
    let other_tool = opening_editor || tool.is_some() || click.is_some_and(|a| a != Action::Food);
    if !blocked && cancel_feed && !feed_was_open && !drawer.acted {
        if world.resource::<State>().garden_armed {
            world.resource_mut::<State>().put_away();
            world.resource_mut::<ButtonInput<KeyCode>>().clear_just_pressed(KeyCode::Escape);
        } else if world.resource::<Fvr05ProductionUxStateResource>().show_help {
            world.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
            world.resource_mut::<ButtonInput<KeyCode>>().clear_just_pressed(KeyCode::Escape);
        }
    }
    {
        let mut state = world.resource_mut::<State>();
        if !feed_enabled || blocked || cancel_feed || drawer.acted || other_tool || (ground_click && feed_was_open) {
            state.feed_open = false;
            state.feed_aim = None;
            state.feed_choice = None;
        } else if toggle_feed {
            state.feed_open = !feed_was_open;
            state.feed_focus = 0;
            state.feed_hover = None;
            state.feed_aim = feed_aim;
        } else if feed_was_open {
            // A stationary pointer must not steal focus back from the arrows.
            let hover = choices.iter().find_map(|(_, idx, i)| (*i != UiPointer::None).then_some(*idx));
            if state.feed_hover != hover {
                state.feed_hover = hover;
                if let Some(idx) = hover {
                    state.feed_focus = idx;
                }
            }
            if prev_food {
                state.feed_focus = (state.feed_focus + BASKET.len() - 1) % BASKET.len();
            }
            if next_food {
                state.feed_focus = (state.feed_focus + 1) % BASKET.len();
            }
            feed_click = feed_click.or(choose_food.then_some(state.feed_focus));
            if let Some(idx) = feed_click {
                state.feed_choice = Some(BASKET[idx].1);
                state.feed_open = false;
            }
        }
        state.speech_opened = false;
        state.garden_pending = tool == Some(Accessory::Garden);
        if state.garden_armed && cursor.zip(state.garden_last_cursor).is_some_and(|(a, b)| a != b) {
            state.garden_pointer = true;
        }
        state.garden_last_cursor = cursor;
        if blocked || click.is_some() || toggle_feed || drawer.acted {
            state.garden_armed = false;
            #[cfg(feature = "gpu-runtime")]
            {
                state.wick_pot = None;
                state.wick_watch = None;
            }
        }
        state.garden_ground_click = !blocked && state.garden_armed && ground_click;
        state.pressed = pressed;
        if !left_down {
            state.release_gate = false;
        }
        if !blocked && (click.is_some() || tool.is_some() || feed_click.is_some() || drawer.acted) && left_down {
            state.release_gate = true;
        }
        let command_capture =
            accessible_click.is_some() || tool.is_some() || feed_click.is_some() || feed_was_open || state.feed_open;
        state.captured = (!blocked && (pointer || command_capture)) || state.release_gate;
        // Closing the compact guide can reveal the dock under a stationary cursor.
        // Keep pointer capture for the hand and wheel, but leave creature shortcuts available.
        state.passive_toolbar_hover = toolbar_hover
            && !other_pointer
            && !blocked
            && !command_capture
            && !editing
            && !drawer.acted
            && !state.drawer.open
            && !engaged
            && mouse_idle;
        state.pending = if blocked {
            None
        } else if state.feed_choice.is_some() {
            Some(Action::Food)
        } else {
            click.filter(|&a| a != Action::Speech && !(a == Action::Food && feed_enabled))
        };
    }
    // Crossing the bar is part of dragging an object to the satchel. An
    // explicit care command still ends a conflicting carry or gesture.
    if !blocked
        && (!engaged || click.is_some() || tool.is_some() || toggle_feed)
        && (pointer || toggle_feed || click.is_some() || tool.is_some() || world.resource::<State>().release_gate)
    {
        god_hand::cancel_for_menu(world);
    }
    if !blocked && click == Some(Action::Speech) {
        #[cfg(feature = "gpu-runtime")]
        if let Some(mut conv) = world.get_resource_mut::<ProductionConversationLineageUiState>() {
            conv.open_player_speech_input();
            let mut dock = world.resource_mut::<State>();
            dock.speech_opened = true;
            dock.record(Action::Speech, Evidence::None);
        } else {
            unavailable_speech(world);
        }
        #[cfg(not(feature = "gpu-runtime"))]
        unavailable_speech(world);
    }
    if world.resource::<State>().captured {
        if let Some(mut wheel) = world.get_resource_mut::<Messages<bevy::input::mouse::MouseWheel>>() {
            wheel.clear();
        }
    }
}

fn unavailable_speech(world: &mut World) {
    world.resource_mut::<State>().record(Action::Speech, Evidence::Unavailable);
    let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
    ux.last_error = Some("GPU runtime unavailable".into());
    ux.last_action = "Speech unavailable".into();
}
pub(super) fn captures_input(state: Option<Res<State>>) -> bool {
    state.is_some_and(|s| s.captured)
}
pub(super) fn world_input_allowed(state: Option<Res<State>>) -> bool {
    !state.is_some_and(|s| s.captured)
}

// Dock capture skips world picking. The satchel still needs the last terrain
// hit, but it no longer describes what the pointer is hovering over.
pub(super) fn hovered_ground(state: Option<&State>, hand: &god_hand::HandInteraction) -> Option<Vec3> {
    hand.ground.filter(|_| !state.is_some_and(|s| s.captured))
}

pub(super) fn camera_keys_allowed(state: Option<Res<State>>) -> bool {
    state.is_none_or(|s| s.camera_keys_allowed())
}
#[cfg(any(feature = "gpu-runtime", test))]
pub(super) fn food_tile(selected: Option<StableVoxelObjectRef>) -> Option<VoxelTileCoord> {
    selected.and_then(|s| s.is_stable().then_some(s.tile).flatten())
}

#[cfg(any(feature = "gpu-runtime", test))]
fn care_target(
    world: &alife_world::HeadlessWorld,
    selected: Option<StableVoxelObjectRef>,
) -> Option<(OrganismId, Vec3f)> {
    let obj = selected?
        .stable_id
        .and_then(|id| world.entity(id))
        .filter(|o| !o.consumed && o.kind == WorldObjectKind::Agent)?;
    let org = obj.organism_id?;
    let rec = world.organism_registry().get(org)?;
    (rec.lifecycle().is_alive() && rec.world_entity_id() == obj.id).then_some((org, obj.position))
}

#[cfg(any(feature = "gpu-runtime", test))]
pub(super) fn contextual_target(
    action: Action,
    selected: Option<StableVoxelObjectRef>,
    pointed: Option<StableVoxelObjectRef>,
    followed: Option<WorldEntityId>,
    world: &alife_world::HeadlessWorld,
) -> Option<StableVoxelObjectRef> {
    let ground = |s: &StableVoxelObjectRef| {
        matches!(s.kind, StableVoxelRefKind::Tile | StableVoxelRefKind::Chunk | StableVoxelRefKind::Resource)
            && food_tile(Some(*s)).is_some()
    };
    if action == Action::Food {
        if let Some(pt) = pointed.filter(ground) {
            if tile_accepts_offering(world, pt.tile?) {
                return Some(pt);
            }
            // Fall back from a bogus hover only when the player has explicitly
            // selected a living creature; never silently redirect explicit
            // ground placement or unguided hover.
            care_target(world, selected)?;
        } else if let Some(pt) = selected.filter(ground) {
            return tile_accepts_offering(world, pt.tile?).then_some(pt);
        }
    }
    if action == Action::Toy {
        if let Some(ball) = selected
            .filter(|s| s.stable_id.is_some_and(|id| world.entity(id).is_some_and(|o| o.kind == WorldObjectKind::Ball)))
        {
            return Some(ball);
        }
    }
    let id = selected
        .filter(|s| s.kind == StableVoxelRefKind::Creature)
        .or_else(|| pointed.filter(|s| s.kind == StableVoxelRefKind::Creature))
        .and_then(|s| s.stable_id)
        .or(followed)?;
    let obj = world.entity(id)?;
    let rec = world.organism_registry().get(obj.organism_id?)?;
    if obj.consumed || obj.kind != WorldObjectKind::Agent || rec.world_entity_id() != id || !rec.lifecycle().is_alive()
    {
        return None;
    }
    let z = if world.terrain_binding().is_some() { obj.position.z } else { obj.position.y };
    let tile = if action == Action::Food {
        near_creature(obj.position.x, z, obj.body_yaw + obj.head_yaw)
            .find(|&t| clear_basket_spot(world, obj.position, t))?
    } else {
        VoxelTileCoord::new(obj.position.x.floor() as i32, z.floor() as i32)
    };
    Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        chunk: VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    })
}

// Match take_feed_choice and the dispatcher's live selection/follow. Only a
// keyboard opening remembers a pointer, and only until this basket closes.
#[cfg(any(feature = "gpu-runtime", test))]
fn food_destination(
    dock: &State,
    selected: Option<StableVoxelObjectRef>,
    followed: Option<WorldEntityId>,
    live: &alife_world::HeadlessWorld,
) -> Option<VoxelTileCoord> {
    let aim = if dock.feed_open { dock.feed_aim } else { None };
    food_tile(contextual_target(Action::Food, selected, aim, followed, live))
}

#[cfg(any(feature = "gpu-runtime", test))]
fn near_creature(x: f32, z: f32, yaw: f32) -> impl Iterator<Item = VoxelTileCoord> {
    [0.0, 0.8, -0.8, 1.6, -1.6].into_iter().map(move |offset| {
        let a = yaw + offset;
        VoxelTileCoord::new((x + a.cos() * 1.1).floor() as i32, (z + a.sin() * 1.1).floor() as i32)
    })
}

#[cfg(any(feature = "gpu-runtime", test))]
pub(super) fn harvest_tile(world: &alife_world::HeadlessWorld, id: WorldEntityId) -> Option<VoxelTileCoord> {
    let obj = world.entity(id)?;
    let z = if world.terrain().is_some() { obj.position.z } else { obj.position.y };
    near_creature(obj.position.x, z, obj.body_yaw + obj.head_yaw)
        .find(|&t| world.orchard_fruit_landing(id, t).is_some() && clear_food_approach(world, obj.position, t))
}

#[cfg(any(feature = "gpu-runtime", test))]
fn clear_basket_spot(world: &alife_world::HeadlessWorld, start: Vec3f, tile: VoxelTileCoord) -> bool {
    let end = Vec3f::new(tile.x as f32 + 0.5, start.y, tile.z as f32 + 0.5);
    tile_accepts_offering(world, tile)
        && world.food_offer_clears_fixtures(start, end)
        && clear_food_approach(world, start, tile)
}

// Only creature-directed offers need a clear approach. Both landings
// already check fixtures. The grounded sweep includes Kiln and hearth masonry.
#[cfg(any(feature = "gpu-runtime", test))]
fn clear_food_approach(world: &alife_world::HeadlessWorld, start: Vec3f, tile: VoxelTileCoord) -> bool {
    let (x, z) = (tile.x as f32 + 0.5, tile.z as f32 + 0.5);
    if world.terrain().is_none() {
        return world.route_segment_is_clear(start, Vec3f::new(x, z, 0.));
    }
    world.grounded_unladen_endpoint(start, Vec3f::new(x, start.y, z)).is_some()
}

#[cfg(any(feature = "gpu-runtime", test))]
fn tile_accepts_offering(world: &alife_world::HeadlessWorld, tile: VoxelTileCoord) -> bool {
    let (x, z) = (tile.x as f32 + 0.5, tile.z as f32 + 0.5);
    if world.terrain().is_some_and(|t| !t.walkable(x, z)) {
        return false;
    }
    world
        .object_snapshot_map()
        .values()
        .filter(|o| !o.consumed && matches!(o.kind, WorldObjectKind::Obstacle | WorldObjectKind::Hazard))
        .all(|o| {
            let d = if world.terrain().is_some() { o.position.z } else { o.position.y };
            (o.position.x - x).hypot(d - z) > o.radius + 0.20
        })
}

#[cfg(any(feature = "gpu-runtime", test))]
trait CarePort {
    fn world(&self) -> &alife_world::HeadlessWorld;
    fn food(&mut self, position: Vec3f) -> Result<WorldEntityId, GameAppShellError>;
    fn basket_food(
        &mut self,
        position: Vec3f,
        _variety: alife_world::FoodVariety,
    ) -> Result<WorldEntityId, GameAppShellError> {
        self.food(position)
    }
    fn toy(&mut self, organism: OrganismId) -> Result<WorldEntityId, GameAppShellError>;
    fn roll(&mut self, id: WorldEntityId, offset: [f32; 2]) -> Result<(), GameAppShellError>;
    fn care(
        &mut self,
        organism: OrganismId,
        source: Vec3f,
        kind: alife_world::PlayerInteractionV1,
    ) -> Result<alife_world::PlayerInteractionQueueOutcomeV1, GameAppShellError>;
}
#[cfg(feature = "gpu-runtime")]
impl CarePort for crate::GpuLiveBrainRuntime {
    fn world(&self) -> &alife_world::HeadlessWorld {
        self.world()
    }
    fn food(&mut self, pos: Vec3f) -> Result<WorldEntityId, GameAppShellError> {
        self.place_player_food(pos).map(|r| r.world_entity_id)
    }
    fn basket_food(&mut self, pos: Vec3f, v: alife_world::FoodVariety) -> Result<WorldEntityId, GameAppShellError> {
        self.place_player_food_variety(pos, v).map(|r| r.world_entity_id)
    }
    fn toy(&mut self, org: OrganismId) -> Result<WorldEntityId, GameAppShellError> {
        self.offer_player_play(org)
    }
    fn roll(&mut self, id: WorldEntityId, off: [f32; 2]) -> Result<(), GameAppShellError> {
        self.nudge_player_ball(id, off)
    }
    fn care(
        &mut self,
        org: OrganismId,
        src: Vec3f,
        k: alife_world::PlayerInteractionV1,
    ) -> Result<alife_world::PlayerInteractionQueueOutcomeV1, GameAppShellError> {
        self.provide_player_interaction_v1(org, src, k)
    }
}

#[cfg(any(feature = "gpu-runtime", test))]
fn dispatch_core_with_feed_and_source(
    port: &mut impl CarePort,
    action: Action,
    selected: Option<StableVoxelObjectRef>,
    feed: Option<alife_world::FoodVariety>,
    source_override: Option<Vec3f>,
) -> Result<Evidence, GameAppShellError> {
    if action == Action::Speech {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: "speech uses the conversation dispatcher".into(),
        });
    }
    if action == Action::Food {
        let tile = food_tile(selected).ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
            message: "select a visible terrain tile first".into(),
        })?;
        let pos = if port.world().terrain_binding().is_some() {
            Vec3f::new(tile.x as f32 + 0.5, 0.0, tile.z as f32 + 0.5)
        } else {
            Vec3f::new(tile.x as f32 + 0.5, tile.z as f32 + 0.5, 0.0)
        };
        return match feed {
            Some(v) => port.basket_food(pos, v),
            None => port.food(pos),
        }
        .map(Evidence::Placed);
    }
    if let Some(ball) = selected
        .and_then(|s| s.stable_id)
        .and_then(|id| port.world().entity(id))
        .filter(|o| action == Action::Toy && o.kind == WorldObjectKind::Ball)
    {
        let id = ball.id;
        let aim = toy_play::default_aim(port.world(), ball);
        return port.roll(id, aim.to_array()).map(|()| Evidence::Rolled(id));
    }
    let (organism, fallback_source) = care_target(port.world(), selected).ok_or_else(|| {
        GameAppShellError::InvalidProductionFrontend { message: "select a living creature first".into() }
    })?;
    if action == Action::Toy {
        return port.toy(organism).map(Evidence::Placed);
    }
    let kind = match action {
        Action::Pet => alife_world::PlayerInteractionV1::Pet,
        Action::Praise => alife_world::PlayerInteractionV1::Praise,
        Action::Scold => alife_world::PlayerInteractionV1::Scold,
        Action::Slap => alife_world::PlayerInteractionV1::Slap,
        _ => unreachable!(),
    };
    let source = source_override.unwrap_or(fallback_source);
    match port.care(organism, source, kind)? {
        alife_world::PlayerInteractionQueueOutcomeV1::Queued => Ok(Evidence::Queued),
        alife_world::PlayerInteractionQueueOutcomeV1::NoReceivedDose => {
            let asleep = port.world().organism_registry().get(organism).is_some_and(|r| r.biochemistry().body.sleeping);
            Ok(if asleep { Evidence::Asleep } else { Evidence::Unnoticed })
        }
    }
}

#[cfg(any(feature = "gpu-runtime", test))]
fn rejected_care(
    action: Action,
    selected: Option<StableVoxelObjectRef>,
    world: &alife_world::HeadlessWorld,
) -> Evidence {
    if action != Action::Toy {
        return Evidence::Rejected;
    }
    if selected
        .and_then(|s| s.stable_id)
        .and_then(|id| world.entity(id))
        .is_some_and(|o| o.kind == WorldObjectKind::Ball)
    {
        return Evidence::RollRejected;
    }
    let Some((recipient, _)) = care_target(world, selected) else { return Evidence::Rejected };
    // A free pool slot doesn't guarantee room for the ball and table.
    if world.can_offer_player_play(Some(recipient)) {
        Evidence::ToyNotPlaced
    } else {
        Evidence::NoToyAvailable
    }
}

#[cfg(test)]
fn dispatch_core_with_feed(
    port: &mut impl CarePort,
    action: Action,
    selected: Option<StableVoxelObjectRef>,
    feed: Option<alife_world::FoodVariety>,
) -> Result<Evidence, GameAppShellError> {
    dispatch_core_with_feed_and_source(port, action, selected, feed, None)
}

pub(super) fn requested_with_settings(
    action: Action,
    pointer: Option<Action>,
    keyboard: &ButtonInput<KeyCode>,
    debug: bool,
    settings: Option<&super::settings_runtime::PlayerSettingsState>,
) -> bool {
    action != Action::Speech
        && (pointer == Some(action)
            || (super::settings_runtime::is_action_just_pressed(settings, keyboard, action.binding())
                && (action == Action::Food || !debug)))
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn dispatch(
    action: Action,
    selected: Option<StableVoxelObjectRef>,
    ux: &mut Fvr05ProductionUxStateResource,
    runtime: Option<&mut crate::GpuLiveBrainRuntime>,
    frame: &mut LiveBrainPresentationFrameResource,
) -> Evidence {
    dispatch_with_feed_and_source(action, selected, None, None, ux, runtime, frame)
}

pub(super) fn dispatch_with_feed_and_source(
    action: Action,
    selected: Option<StableVoxelObjectRef>,
    feed: Option<alife_world::FoodVariety>,
    #[cfg(feature = "gpu-runtime")] source_override: Option<Vec3f>,
    ux: &mut Fvr05ProductionUxStateResource,
    #[cfg(feature = "gpu-runtime")] runtime: Option<&mut crate::GpuLiveBrainRuntime>,
    #[cfg(feature = "gpu-runtime")] frame: &mut LiveBrainPresentationFrameResource,
) -> Evidence {
    #[cfg(feature = "gpu-runtime")]
    {
        let Some(runtime) = runtime else {
            ux.last_error = Some("GPU runtime unavailable".into());
            ux.last_action = format!("{} unavailable", action.label());
            return Evidence::Unavailable;
        };
        match dispatch_core_with_feed_and_source(runtime, action, selected, feed, source_override) {
            Ok(evidence) => {
                frame.refresh_world_objects(runtime.world());
                ux.last_error = None;
                ux.last_action = match (action, evidence) {
                    (Action::Food, _) => "Food placed".into(),
                    (Action::Toy, Evidence::Rolled(_)) => "Ball nudged; no creature action inferred".into(),
                    (Action::Toy, _) => "Plaything offered; physical ball placed, creature response unconfirmed".into(),
                    (_, Evidence::Asleep) => "The creature was asleep".into(),
                    (_, Evidence::None | Evidence::Unnoticed) => format!("{} was not sensed", action.label()),
                    _ => action.queued_status(),
                };
                evidence
            }
            Err(error) => {
                ux.last_error = Some(error.to_string());
                ux.last_action = format!("{} rejected; world authority declined the request", action.label());
                rejected_care(action, selected, runtime.world())
            }
        }
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        let _ = (selected, feed);
        ux.last_error = Some("GPU runtime unavailable".into());
        ux.last_action = format!("{} unavailable", action.label());
        Evidence::Unavailable
    }
}

pub(super) fn occupied_top(world: &mut World, size: Vec2) -> f32 {
    let mut top = size.y - dock_top_from_bottom(world, size);
    // At high DPI the portrait sits above the dock. Leave the open picker
    // its measured height, including wrapped hints and extra satchel rows.
    if world.get_resource::<State>().is_some_and(State::picker_open) {
        let dock = dock_size(size);
        let bottom = dock_bottom(world, size);
        for (popup, layout) in world.query_filtered::<(&Node, &ComputedNode), With<DockPopup>>().iter(world) {
            if popup.display == Display::None {
                continue;
            }
            let offset = match popup.bottom {
                Val::Px(px) => px,
                Val::Percent(percent) => dock.y * percent * 0.01,
                _ => dock.y,
            };
            top = top.min(size.y - bottom - offset - layout.size().y * layout.inverse_scale_factor());
        }
    }
    if world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|u| u.last_error.is_some()) {
        top -= 16.0;
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(height) = crate::production_conversation_lineage_ui::speech_composer_height(world, size) {
        let bottom = crate::production_conversation_lineage_ui::speech_composer_bottom(world, size);
        top = top.min((size.y - bottom - height).max(0.0));
    }
    for (text, font, node, vis, computed) in world
        .query_filtered::<(&Text, &TextFont, &Node, &Visibility, Option<&ComputedNode>), With<V0PlayerControlStrip>>()
        .iter(world)
    {
        if *vis == Visibility::Hidden {
            continue;
        }
        let max_w = match node.max_width {
            Val::Percent(p) => size.x * p / 100.0,
            Val::Px(p) => p,
            _ => size.x - 32.0,
        };
        let pad: f32 =
            [node.padding.left, node.padding.right].iter().map(|v| if let Val::Px(p) = v { *p } else { 0.0 }).sum();
        let px = font.font_size.eval(size, default());
        let cols = ((max_w - pad).max(px) / px).floor().max(1.0) as usize;
        let lines: usize = text.0.split('\n').map(|l| l.chars().count().max(1).div_ceil(cols)).sum();
        let h = (lines as f32 * px * 1.3 + 20.0).max(computed.map_or(0.0, |n| n.size().y * n.inverse_scale_factor()));
        let bottom = match node.bottom {
            Val::Px(p) => p,
            _ => 92.0,
        };
        top = top.min((size.y - bottom - h).max(0.0));
    }
    top
}

pub(super) fn sync(world: &mut World) {
    world.init_resource::<DockLabelCache>();
    let selected = world.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
    world.resource_mut::<State>().observe_selection(selected);
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let (debug, error, help) = (ux.debug_mode, ux.last_error.is_some(), ux.show_help);
    let size = menu::ui_layout_size(world);
    let dock = dock_size(size);
    let (show_care_dock, hud_opacity, high_contrast, hints) = world
        .get_resource::<super::settings_runtime::PlayerSettingsState>()
        .map(|s| {
            let l = s.live_preview();
            (
                l.interface.show_care_dock,
                f32::from(l.interface.hud_opacity_percent.clamp(25, 100)) / 100.0,
                l.accessibility.high_contrast_mode,
                l.gameplay.contextual_hints,
            )
        })
        .unwrap_or((true, 1.0, false, true));
    #[cfg(feature = "gpu-runtime")]
    let conversation_blocked =
        world.get_resource::<ProductionConversationLineageUiState>().is_some_and(|c| c.blocks_world_shortcuts());
    #[cfg(not(feature = "gpu-runtime"))]
    let conversation_blocked = false;
    // Keyboard speech can open after collect_input. Close the higher satchel layer before this frame is drawn.
    if conversation_blocked && world.resource::<State>().drawer.open {
        world.resource_mut::<State>().drawer.open = false;
    }
    let safe_bottom = dock_bottom(world, size);
    let hidden = debug || (!show_care_dock && !world.resource::<State>().drawer.open) || station_open(world);
    #[cfg(feature = "production-voxel-frontend")]
    let hidden = hidden || world.get_resource::<super::shaper::Tray>().is_some_and(|t| t.active());
    let s = world.resource::<State>();
    let feed_open = s.feed_open
        && !conversation_blocked
        && !hidden
        && !s.drawer.open
        && !world.get_resource::<menu::MenuState>().is_some_and(|m| menu::is_open(m) || menu::is_captured(m));
    let feed_focus = s.feed_focus;
    let show_aim = feed_open && !s.tools_suspended && !help && hints;

    for mut n in world.query_filtered::<&mut Node, With<FeedPicker>>().iter_mut(world) {
        set_display_if_changed(&mut n, if feed_open { Display::Flex } else { Display::None });
    }
    for (c, i, mut fill, mut border) in
        world.query::<(&FeedChoice, &UiPointer, &mut BackgroundColor, &mut BorderColor)>().iter_mut(world)
    {
        let focused = c.0 == feed_focus;
        fill.set_if_neq(BackgroundColor(skin::button_color(*i, focused)));
        border.set_if_neq(BorderColor::all(if focused {
            if high_contrast {
                Color::WHITE
            } else {
                skin::AMBER
            }
        } else if *i != UiPointer::None {
            skin::IVORY
        } else {
            skin::SEAM
        }));
    }
    for (mut node, mut vis, mut acc, mut bg, mut border) in world.query_filtered::<(&mut Node, &mut Visibility, &mut AccessibilityNode, &mut BackgroundColor, &mut BorderColor), With<DockRoot>>().iter_mut(world) {
        let left = Val::Px(((size.x - dock.x) / 2.0).max(0.0));
        if node.width != Val::Px(dock.x) || node.left != left || node.bottom != Val::Px(safe_bottom) {
            node.width = Val::Px(dock.x); node.height = Val::Px(dock.y); node.left = left; node.bottom = Val::Px(safe_bottom);
        }
        bg.set_if_neq(BackgroundColor(skin::PANEL.with_alpha(skin::PANEL.alpha() * hud_opacity)));
        border.set_if_neq(BorderColor::all(if high_contrast { Color::WHITE } else { skin::BRONZE }));
        if acc.is_hidden() != hidden { if hidden { acc.set_hidden(); } else { acc.clear_hidden(); } }
        vis.set_if_neq(if hidden { Visibility::Hidden } else { Visibility::Inherited });
    }
    satchel::sync(world, dock, hidden);
    sync_keys(world, key_width(dock.x));

    #[cfg(feature = "gpu-runtime")]
    let selected_ball = world.get_non_send::<ProductionGpuBrainRuntimeResource>().and_then(|r| {
        let live = r.runtime.world();
        selected
            .and_then(|s| s.stable_id)
            .filter(|id| live.entity(*id).is_some_and(|o| o.kind == WorldObjectKind::Ball))
            .map(|id| live.can_roll_toy(id))
    });
    #[cfg(not(feature = "gpu-runtime"))]
    let selected_ball = None::<bool>;
    #[cfg(feature = "gpu-runtime")]
    let (availability, destination, button_target) = world
        .get_non_send::<ProductionGpuBrainRuntimeResource>()
        .map(|r| {
            let live = r.runtime.world();
            let followed = world
                .get_resource::<Fvr04ProductionCreatureFollowResource>()
                .filter(|f| f.enabled)
                .and_then(|f| f.target_stable_id);
            let care_creature = contextual_target(Action::Pet, selected, None, followed, live);
            let creature = care_creature.is_some();
            let recipient = care_creature.and_then(|c| care_target(live, Some(c))).map(|(org, _)| org);
            let free_toy = live.can_offer_player_play(recipient);
            let destination = food_destination(world.resource::<State>(), selected, followed, live);
            (
                [
                    destination.is_some(),
                    creature,
                    selected_ball.unwrap_or(creature && free_toy),
                    creature,
                    creature,
                    creature,
                    world.contains_resource::<ProductionConversationLineageUiState>(),
                ],
                destination,
                care_creature.and_then(|c| live.entity(c.stable_id?)).map(|o| o.label.as_str()),
            )
        })
        .unwrap_or(([false; 7], None, None));
    #[cfg(not(feature = "gpu-runtime"))]
    let (availability, destination, button_target) = ([false; 7], None::<VoxelTileCoord>, None::<&str>);

    // Dock clicks ignore world hover. A keyboard shortcut can reach a different creature.
    if world.resource::<DockLabelCache>().button_target.as_deref() != button_target {
        let name = button_target.map(str::to_owned);
        let mut cache = world.resource_mut::<DockLabelCache>();
        cache.button_target = name;
        cache.evidence = None;
    }

    // Reuse the availability probe. The world still resolves and validates
    // the request at choice time, including movement since the last frame.
    #[cfg(feature = "gpu-runtime")]
    island_feedback::sync_basket(world, destination.filter(|_| show_aim));
    let retarget = show_aim && destination.is_none();
    if world.resource::<DockLabelCache>().retarget != retarget {
        world.resource_mut::<DockLabelCache>().retarget = retarget;
        for (mut node, mut label) in
            world.query_filtered::<(&mut Node, &mut AccessibilityNode), With<FeedHint>>().iter_mut(world)
        {
            set_display_if_changed(&mut node, if retarget { Display::Flex } else { Display::None });
            if retarget {
                label.clear_hidden();
            } else {
                label.set_hidden();
            }
        }
    }
    let suppress_prompt = world.resource::<State>().feed_open && (!show_aim || destination.is_none());
    super::orchard::sync_tool(world, selected, debug);
    notice::sync(world, size, hidden || suppress_prompt);

    #[cfg_attr(not(feature = "gpu-runtime"), allow(unused_mut))]
    let mut evidence = world.resource::<State>().evidence;
    #[cfg(feature = "gpu-runtime")]
    if let Some(conv) = world.get_resource::<ProductionConversationLineageUiState>() {
        use crate::production_conversation_lineage_ui::SpeechInputCue;
        evidence[Action::Speech.index()] = match conv.speech_input_cue() {
            SpeechInputCue::Pending => Evidence::Queued,
            SpeechInputCue::Failed | SpeechInputCue::MissingSpot => Evidence::Rejected,
            SpeechInputCue::Unavailable => Evidence::Unavailable,
            SpeechInputCue::None => evidence[Action::Speech.index()],
        };
    }

    let toy_icon = relief(world, if selected_ball.is_some() { "roll" } else { "toy" });
    for (g, mut img) in world.query::<(&Glyph, &mut ImageNode)>().iter_mut(world) {
        if g.0 == Action::Toy && img.image != toy_icon {
            img.image = toy_icon.clone();
        }
    }

    // Change-guarded hotkey & AccessKit label sync
    let _ = world.try_resource_scope(|world, settings: Mut<settings_runtime::PlayerSettingsState>| {
        let cur_keys = std::array::from_fn(|i| {
            settings.first_key_label(match i {
                7 => crate::player_settings::GameAction::GardenTool,
                8 => crate::player_settings::GameAction::Inventory,
                _ => ACTIONS[i].binding(),
            })
        });
        let ball = selected_ball.is_some();
        let changed = {
            let mut c = world.resource_mut::<DockLabelCache>();
            if c.keys != cur_keys || c.ball != ball {
                c.keys = cur_keys;
                c.ball = ball;
                true
            } else {
                false
            }
        };
        if changed {
            for (hk, mut txt, mut font) in world.query::<(&Hotkey, &mut Text, &mut TextFont)>().iter_mut(world) {
                let k = settings.first_key_label(hk.0);
                let lbl = if k == "Unbound" { "" } else { k };
                if set_text_if_changed(&mut txt, lbl) {
                    font.font_size = bevy::text::FontSize::Px(if lbl.len() > 6 { 7.0 } else { 10.0 });
                }
            }
            for (act, mut node) in world.query::<(&Action, &mut AccessibilityNode)>().iter_mut(world) {
                let lbl = act.accessible_label(cur_keys[act.index()], ball);
                if node.label() != Some(lbl.as_str()) {
                    node.set_label(lbl);
                }
            }
        }
    });

    apply_feedback(world, availability, evidence, error, selected_ball);
    #[cfg(feature = "gpu-runtime")]
    super::field_signs::glass::sync(world, debug);
}

fn sync_keys(world: &mut World, width: f32) {
    let state = world.resource::<State>();
    let (feed, garden, drawer) = (state.feed_open, state.garden_armed, state.drawer.open);
    let reduced = world
        .get_resource::<settings_runtime::PlayerSettingsState>()
        .is_some_and(|s| s.live_preview().accessibility.reduced_motion);
    let ease = if reduced {
        1.
    } else {
        world.get_resource::<Time<bevy::time::Real>>().map_or(1., |t| 1. - (-27. * t.delta_secs()).exp())
    };
    for (action, garden_key, bag, pointer, mut node, mut border, mut tf) in world
        .query_filtered::<(
            Option<&Action>,
            Has<super::orchard::GardenTool>,
            Has<satchel::Bag>,
            &UiPointer,
            &mut Node,
            &mut BorderColor,
            &mut UiTransform,
        ), With<ReliefKey>>()
        .iter_mut(world)
    {
        if node.width != px(width) {
            node.width = px(width);
            node.height = px(width);
        }
        let lit = (feed && action == Some(&Action::Food)) || (garden_key && garden) || (bag && drawer);
        let (lift, scale, rim) = match *pointer {
            UiPointer::Pressed => (1.5, 0.93, skin::AMBER),
            UiPointer::Hovered => (-3., 1.045, skin::IVORY),
            _ if lit => (-1., 1., skin::AMBER),
            _ => (0., 1., Color::NONE),
        };
        border.set_if_neq(BorderColor::all(rim));
        let dest = if reduced { 1. } else { scale };
        let scale = tf.scale.x + (dest - tf.scale.x) * ease;
        let current = if let Val::Px(y) = tf.translation.y { y } else { 0. };
        let y = if reduced { 0. } else { current + (lift - current) * ease };
        tf.set_if_neq(UiTransform { scale: Vec2::splat(scale), translation: bevy::ui::Val2::px(0., y), ..default() });
    }
    for mut node in world.query_filtered::<&mut Node, With<Badge>>().iter_mut(world) {
        set_display_if_changed(&mut node, if width < 41. { Display::None } else { Display::Flex });
    }
}

fn apply_feedback(
    world: &mut World,
    availability: [bool; 7],
    evidence: [Evidence; 7],
    error: bool,
    selected_ball: Option<bool>,
) {
    world.resource_scope(|world, icons: Mut<Icons>| {
        for (marker, mut img, mut vis) in world.query::<(&Marker, &mut ImageNode, &mut Visibility)>().iter_mut(world) {
            let cue = match evidence[marker.0.index()] {
                Evidence::Rejected | Evidence::NoToyAvailable | Evidence::ToyNotPlaced | Evidence::RollRejected => {
                    Some(("failed", skin::CORAL))
                }
                Evidence::Unavailable | Evidence::Asleep | Evidence::Unnoticed => Some(("unavailable", skin::IVORY)),
                Evidence::Queued => Some(("pending", skin::AMBER)),
                Evidence::Received | Evidence::Placed(_) | Evidence::Rolled(_) => Some(("placement", skin::SAGE)),
                Evidence::None => None,
            };
            if let Some((k, color)) = cue {
                if img.image != icons.0[k] || img.color != color {
                    img.image = icons.0[k].clone();
                    img.color = color;
                }
            }
            vis.set_if_neq(if cue.is_some() { Visibility::Inherited } else { Visibility::Hidden });
        }
    });
    for (g, mut img) in world.query::<(&Glyph, &mut ImageNode)>().iter_mut(world) {
        let color = if availability[g.0.index()] { Color::WHITE } else { Color::srgb_u8(192, 183, 176) };
        if img.color != color {
            img.color = color;
        }
    }
    let mut ev_labels = evidence.map(Evidence::label);
    // A dimmed button needs a live explanation, not a fabricated failure marker.
    let toy = Action::Toy.index();
    let toy_hint = match selected_ball {
        Some(false) => Some("Roll unavailable"),
        None if !availability[toy] && world.resource::<DockLabelCache>().button_target.is_some() => {
            Some("No toy available")
        }
        _ => None,
    };
    ev_labels[toy] = toy_hint.or(ev_labels[toy]);
    if world.resource::<DockLabelCache>().evidence != Some(ev_labels) {
        let mut cache = world.resource_mut::<DockLabelCache>();
        let target_changed = cache.evidence.is_none();
        cache.evidence = Some(ev_labels);
        let target = cache.button_target.clone();
        for (tip, mut text) in world.query::<(&CareTooltip, &mut Text)>().iter_mut(world) {
            let i = tip.0.index();
            if let (Action::Toy, Some(hint)) = (tip.0, toy_hint) {
                set_text_if_changed(&mut text, hint);
                continue;
            }
            let lbl = match (tip.0, evidence[i]) {
                (Action::Food, Evidence::Placed(_)) => "Food placed".to_owned(),
                (Action::Scold | Action::Slap, _) => {
                    let risk = if tip.0 == Action::Slap { " (can hurt)" } else { "" };
                    // A previous shortcut may have targeted someone else.
                    let action = CARE_LABELS[i];
                    match (ev_labels[i], target.as_deref()) {
                        (Some(status), _) => format!("{action}{risk} · {status}"),
                        (_, Some(name)) if name.chars().count() > 12 => format!("{action} {name:.11}…{risk}"),
                        (_, Some(name)) => format!("{action} {name}{risk}"),
                        _ => format!("{action}{risk} · No target"),
                    }
                }
                _ => ev_labels[i].map_or_else(|| CARE_LABELS[i].to_string(), |v| format!("{} {v}", CARE_LABELS[i])),
            };
            set_text_if_changed(&mut text, &lbl);
        }
        if target_changed {
            let description = target.map_or_else(
                || "Select a creature for this button.".to_owned(),
                |name| format!("Button targets {name}."),
            );
            for (act, mut node) in world.query::<(&Action, &mut AccessibilityNode)>().iter_mut(world) {
                if matches!(act, Action::Pet | Action::Praise | Action::Scold | Action::Slap) {
                    node.set_description(description.as_str());
                }
            }
        }
    }
    for (act, mut node) in world.query::<(&Action, &mut AccessibilityNode)>().iter_mut(world) {
        let status = ev_labels[act.index()];
        if node.value() != status {
            if let Some(s) = status {
                node.set_value(s);
            } else {
                node.clear_value();
            }
        }
    }
    for mut vis in world.query_filtered::<&mut Visibility, With<ErrorMarker>>().iter_mut(world) {
        vis.set_if_neq(if error { Visibility::Inherited } else { Visibility::Hidden });
    }
}

#[cfg(test)]
#[path = "care_dock/tests/button_labels.rs"]
mod button_labels;
#[cfg(test)]
pub(crate) mod tests;
