//! Parchment player care controls. Feedback distinguishes queued care, physical
//! placement, and rejection; queued stimuli do not establish a creature response.
use super::{parchment as paper, *};
use accesskit::{Action as AccessibleAction, Role};
use bevy::a11y::{AccessibilityNode, ActionRequest};
use bevy::ecs::message::MessageCursor;
use bevy::image::{CompressedImageFormats, ImageSampler, ImageType};
use bevy::prelude::*;
use bevy::ui::{BorderColor, FocusPolicy, UiRect};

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
pub(super) const ACTIONS: [Action; 7] = [
    Action::Food,
    Action::Pet,
    Action::Toy,
    Action::Praise,
    Action::Scold,
    Action::Slap,
    Action::Speech,
];
impl Action {
    fn index(self) -> usize {
        self as usize
    }
    pub(super) fn icon(self) -> &'static str {
        match self {
            Self::Food => "food",
            // The pet glyph asset keeps its legacy filename.
            Self::Pet => "touch",
            Self::Toy => "toy",
            Self::Praise => "praise",
            Self::Scold => "scold",
            Self::Slap => "slap",
            Self::Speech => "speech",
        }
    }
    #[cfg(test)]
    pub(super) fn key(self) -> KeyCode {
        match self {
            Self::Food => KeyCode::KeyE,
            Self::Pet => KeyCode::KeyC,
            Self::Toy => KeyCode::KeyJ,
            Self::Praise => KeyCode::KeyK,
            // V is verbal (scold), B is blow (slap): bottom row, next to C.
            Self::Scold => KeyCode::KeyV,
            Self::Slap => KeyCode::KeyB,
            Self::Speech => KeyCode::Enter,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Food => "Food placement",
            Self::Pet => "Pet",
            Self::Toy => "Toy",
            Self::Praise => "Praise",
            Self::Scold => "Scold",
            Self::Slap => "Slap",
            Self::Speech => "Speech",
        }
    }
    fn binding(self) -> crate::player_settings::GameAction {
        use crate::player_settings::GameAction;
        match self {
            Self::Food => GameAction::PlaceFood,
            Self::Pet => GameAction::Pet,
            Self::Toy => GameAction::OfferToy,
            Self::Praise => GameAction::Praise,
            Self::Scold => GameAction::Scold,
            Self::Slap => GameAction::Slap,
            Self::Speech => GameAction::OpenSpeech,
        }
    }
    fn accessible_label(self) -> &'static str {
        match self {
            Self::Food => "Place food. Select ground first. E.",
            Self::Pet => "Offer a pet. Select a living creature first. C.",
            Self::Toy => "Offer a toy to a selected creature, or roll a selected ball toward its chime table. J.",
            Self::Praise => "Offer praise. Select a living creature first. K.",
            Self::Scold => "Offer a scold. Select a living creature first. V.",
            Self::Slap => "Offer a slap. Select a living creature first. B.",
            Self::Speech => "Open speech composer. Enter.",
        }
    }
    pub(super) fn queued_status(self) -> String {
        format!(
            "{} offered; queued stimulus, effect unconfirmed",
            self.label()
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Evidence {
    #[default]
    None,
    /// Accepted queue only. Its eventual effect is unconfirmed.
    Queued,
    /// The world API returned a physical food/ball identity, not a biological effect.
    Placed(WorldEntityId),
    Rolled(WorldEntityId),
    Rejected,
    Unavailable,
}
impl Evidence {
    fn label(self) -> Option<&'static str> {
        match self {
            Self::Queued => Some("Queued"),
            Self::Placed(_) => Some("Placed"),
            Self::Rolled(_) => Some("Rolled"),
            Self::Rejected => Some("Rejected"),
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
    pending: Option<Action>,
    feed_open: bool,
    feed_focus: usize,
    feed_aim: Option<StableVoxelObjectRef>,
    feed_choice: Option<alife_world::FoodVariety>,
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
    release_gate: bool,
    pressed: [bool; 7],
    pub(crate) speech_opened: bool,
    accessible_reader: MessageCursor<ActionRequest>,
    selected: Option<StableVoxelObjectRef>,
    evidence: [Evidence; 7],
}
impl State {
    /// Hovering the HUD only owns pointer input. The food picker also uses keys.
    pub(super) fn camera_keys_allowed(&self) -> bool {
        !self.feed_open
    }

    #[cfg(feature = "gpu-runtime")]
    pub(super) fn take_garden(&mut self) -> bool {
        std::mem::take(&mut self.garden_pending)
    }
    pub(super) fn take_pending(&mut self) -> Option<Action> {
        self.pending.take()
    }
    pub(super) fn take_feed_choice(
        &mut self,
    ) -> Option<(alife_world::FoodVariety, Option<StableVoxelObjectRef>)> {
        Some((self.feed_choice.take()?, self.feed_aim.take()))
    }
    pub(super) fn observe_selection(&mut self, selected: Option<StableVoxelObjectRef>) {
        if self.selected != selected {
            self.evidence = [Evidence::None; 7];
            self.selected = selected;
        }
    }
    pub(super) fn record(&mut self, action: Action, evidence: Evidence) {
        if let Evidence::Placed(id) | Evidence::Rolled(id) = evidence {
            self.last_gift = Some(id);
        }
        self.evidence[action.index()] = evidence;
    }
    pub(super) fn reset(&mut self) {
        self.pending = None;
        self.feed_open = false;
        self.feed_choice = None;
        self.feed_aim = None;
        self.garden_pending = false;
        self.last_gift = None;
        self.garden_armed = false;
        self.garden_ground_click = false;
        self.garden_pointer = false;
        self.garden_last_cursor = None;
        #[cfg(feature = "gpu-runtime")]
        {
            self.hand_focus = None;
            self.framing = None;
            self.garden_cursor = None;
            self.garden_effect = None;
            self.wick_pot = None;
            self.wick_watch = None;
            self.wick_return = None;
        }
        self.evidence = [Evidence::None; 7];
        self.selected = None;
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
#[derive(Resource)]
struct Icons(BTreeMap<&'static str, Handle<Image>>);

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

const HEIGHT: f32 = 54.;
const BOTTOM: f32 = 12.;
const WIDTH: f32 = 424.;

pub(crate) fn dock_size(viewport: Vec2) -> Vec2 {
    Vec2::new((viewport.x - 24.).clamp(272., WIDTH), HEIGHT)
}

fn dock_bottom(world: &World, size: Vec2) -> f32 {
    let safe = world
        .get_resource::<super::settings_runtime::PlayerSettingsState>()
        .map_or(100, |s| {
            s.live_preview().display.safe_area_percent.clamp(85, 100)
        });
    BOTTOM + f32::from(100 - safe) * 0.005 * size.y
}

pub(crate) fn dock_top_from_bottom(world: &World, size: Vec2) -> f32 {
    dock_bottom(world, size) + dock_size(size).y
}
const EMBEDDED: [(&str, &[u8]); 12] = [
    (
        "food",
        include_bytes!("../../../../assets/ui/care_dock/food.png"),
    ),
    (
        "touch",
        include_bytes!("../../../../assets/ui/care_dock/touch.png"),
    ),
    (
        "toy",
        include_bytes!("../../../../assets/ui/care_dock/toy.png"),
    ),
    (
        "roll",
        include_bytes!("../../../../assets/ui/care_dock/roll.png"),
    ),
    (
        "praise",
        include_bytes!("../../../../assets/ui/care_dock/praise.png"),
    ),
    (
        "speech",
        include_bytes!("../../../../assets/ui/care_dock/speech.png"),
    ),
    (
        "scold",
        include_bytes!("../../../../assets/ui/care_dock/scold.png"),
    ),
    (
        "slap",
        include_bytes!("../../../../assets/ui/care_dock/slap.png"),
    ),
    (
        "pending",
        include_bytes!("../../../../assets/ui/care_dock/pending.png"),
    ),
    (
        "failed",
        include_bytes!("../../../../assets/ui/care_dock/failed.png"),
    ),
    (
        "unavailable",
        include_bytes!("../../../../assets/ui/care_dock/unavailable.png"),
    ),
    (
        "placement",
        include_bytes!("../../../../assets/ui/care_dock/placement.png"),
    ),
];
pub(super) fn spawn_accessory(
    world: &mut World,
    parent: Entity,
    accessory: Accessory,
    image: Handle<Image>,
    label: &'static str,
) -> (Entity, Entity) {
    let root = world
        .spawn((
            accessory,
            Name::new(label),
            paper::button(46., 40.),
            Interaction::None,
            FocusPolicy::Block,
            paper::label(Role::Button, label),
            BackgroundColor(paper::WELL),
            BorderColor::all(paper::STONE),
            ChildOf(parent),
        ))
        .id();
    hotkey_badge(world, root, crate::player_settings::GameAction::GardenTool);
    paper::tooltip(world, root, "Plant", false);
    let icon = world.spawn((paper::icon(image, 22.), ChildOf(root))).id();
    (root, icon)
}

#[derive(Component)]
struct Hotkey(crate::player_settings::GameAction);

fn hotkey_badge(world: &mut World, button: Entity, action: crate::player_settings::GameAction) {
    let key = action
        .default_slot()
        .primary
        .map_or("", crate::player_settings::BindableKey::label);
    let badge = world
        .spawn((
            Badge,
            ChildOf(button),
            paper::decoration(),
            BackgroundColor(paper::PAPER),
            Node {
                position_type: PositionType::Absolute,
                bottom: Val::Px(1.),
                right: Val::Px(1.),
                padding: UiRect::axes(Val::Px(2.), Val::Px(0.)),
                ..paper::border(0., 3.)
            },
        ))
        .id();
    world.spawn((paper::text(key, 10.), Hotkey(action), ChildOf(badge)));
}

const CARE_LABELS: [&str; 7] = ["Feed", "Pet", "Toy", "Praise", "Scold", "Tap", "Talk"];

const BASKET: [(&str, alife_world::FoodVariety); 3] = [
    ("Pear", alife_world::FoodVariety::LanternPear),
    ("Root", alife_world::FoodVariety::SweetRoot),
    ("Seed", alife_world::FoodVariety::MeadowSeed),
];
#[derive(Component)]
struct FeedPicker;
#[derive(Component)]
struct FeedChoice(usize);

fn spawn_feed_picker(world: &mut World, parent: Entity) {
    let picker = world
        .spawn((
            FeedPicker,
            Name::new("Feed basket"),
            Interaction::None,
            FocusPolicy::Block,
            paper::label(Role::Group, "Feed basket"),
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                left: Val::Px(0.),
                bottom: Val::Px(54.),
                flex_direction: FlexDirection::Row,
                column_gap: Val::Px(4.),
                padding: UiRect::all(Val::Px(5.)),
                ..paper::border(1.5, 10.)
            },
            BackgroundColor(paper::PAPER),
            BorderColor::all(paper::WALNUT),
            ChildOf(parent),
        ))
        .id();
    for (index, (label, _)) in BASKET.into_iter().enumerate() {
        let button = world
            .spawn((
                FeedChoice(index),
                Button,
                FocusPolicy::Block,
                paper::label(Role::Button, label),
                paper::button(52., 31.),
                BackgroundColor(paper::WELL),
                BorderColor::all(paper::STONE),
                ChildOf(picker),
            ))
            .id();
        world.spawn((paper::text(label, 13.), ChildOf(button)));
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
    world.init_resource::<Assets<Image>>();
    let icons: BTreeMap<_, _> = EMBEDDED
        .into_iter()
        .map(|(name, bytes)| (name, decode_png(world, bytes)))
        .collect();
    let root = world
        .spawn((
            Name::new("Player care dock"),
            DockRoot,
            Interaction::None,
            accessible(Role::Toolbar, "Player care"),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Px(WIDTH),
                height: Val::Px(HEIGHT),
                bottom: Val::Px(BOTTOM),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceBetween,
                padding: UiRect::axes(Val::Px(6.), Val::Px(4.)),
                ..paper::border(2., 12.)
            },
            BackgroundColor(paper::PAPER),
            BorderColor::all(paper::WALNUT),
            GlobalZIndex(60),
            FocusPolicy::Block,
        ))
        .id();
    spawn_feed_picker(world, root);
    for (action, label) in ACTIONS.into_iter().zip(CARE_LABELS) {
        let button = world
            .spawn((
                Name::new(format!("Player {label}")),
                Interaction::None,
                FocusPolicy::Block,
                paper::label(Role::Button, action.accessible_label()),
                action,
                paper::button(46., 40.),
                BackgroundColor(paper::WELL),
                BorderColor::all(paper::STONE),
                ChildOf(root),
            ))
            .id();
        world.spawn((
            Glyph(action),
            paper::icon(icons[action.icon()].clone(), 23.),
            ChildOf(button),
        ));
        hotkey_badge(world, button, action.binding());
        let tip = paper::tooltip(world, button, label, false);
        world.entity_mut(tip).insert(CareTooltip(action));
        world.spawn((
            Marker(action),
            decoration_accessibility(),
            ImageNode::new(icons["unavailable"].clone()),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Px(10.),
                height: Val::Px(10.),
                left: Val::Px(2.),
                top: Val::Px(2.),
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
        ImageNode::new(icons["failed"].clone()).with_color(paper::CORAL),
        Node {
            position_type: PositionType::Absolute,
            width: Val::Px(14.),
            height: Val::Px(14.),
            right: Val::Px(0.),
            top: Val::Px(-16.),
            ..default()
        },
        Visibility::Hidden,
        bevy::picking::Pickable::IGNORE,
        FocusPolicy::Pass,
        ChildOf(root),
    ));
    super::orchard::spawn_tool(world, root);
    #[cfg(feature = "gpu-runtime")]
    super::field_signs::glass::spawn(world);
    super::live_care_feedback::prepare_art(world, &icons);
    world.insert_resource(Icons(icons));
}

/// Capture dock pointer input before menu and all world readers. Speech becomes
/// a real conversation capture before the menu's existing hand cancellation.
pub(crate) fn collect_input(world: &mut World) {
    let menu_blocked = world
        .get_resource::<menu::MenuState>()
        .is_some_and(|s| menu::is_open(s) || menu::is_captured(s));
    #[cfg(feature = "gpu-runtime")]
    let conversation_blocked = world
        .get_resource::<ProductionConversationLineageUiState>()
        .is_some_and(|s| s.blocks_world_shortcuts());
    #[cfg(not(feature = "gpu-runtime"))]
    let conversation_blocked = false;
    let debug = world
        .resource::<Fvr05ProductionUxStateResource>()
        .debug_mode;
    let left_down = world
        .resource::<ButtonInput<MouseButton>>()
        .pressed(MouseButton::Left);
    let pointer = world
        .query_filtered::<&Interaction, Or<(With<Action>, With<DockRoot>)>>()
        .iter(world)
        .any(|i| *i != Interaction::None);
    let mut pressed = [false; 7];
    for (action, interaction) in world.query::<(&Action, &Interaction)>().iter(world) {
        pressed[action.index()] = *interaction == Interaction::Pressed;
    }
    let visible_tools: Vec<_> = world
        .query::<(Entity, &Accessory, &Interaction, &Visibility)>()
        .iter(world)
        .filter(|(_, _, _, v)| **v != Visibility::Hidden)
        .map(|(e, a, i, _)| (e.to_bits(), *a, *i))
        .collect();
    let pointer = pointer
        || visible_tools
            .iter()
            .any(|(_, _, i)| *i != Interaction::None);
    let state = world.resource::<State>();
    let pointer_tool = (world
        .resource::<ButtonInput<MouseButton>>()
        .just_pressed(MouseButton::Left)
        && !state.release_gate)
        .then(|| {
            visible_tools
                .iter()
                .find_map(|(_, a, i)| (*i == Interaction::Pressed).then_some(*a))
        })
        .flatten();
    let click = ACTIONS.into_iter().find(|a| {
        world
            .resource::<ButtonInput<MouseButton>>()
            .just_pressed(MouseButton::Left)
            && !state.release_gate
            && pressed[a.index()]
            && !state.pressed[a.index()]
    });
    let cursor = world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .next()
        .and_then(Window::cursor_position);
    let focused = world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .next()
        .is_none_or(|window| window.focused);
    let blocked = menu_blocked || conversation_blocked || debug || !focused;
    // Drain even blocked/unknown requests, so a stale activation cannot become
    // care after returning from a menu, composer, debug view, or focus loss.
    let controls = world
        .query::<(Entity, &Action)>()
        .iter(world)
        .map(|(entity, action)| (entity.to_bits(), *action))
        .collect::<Vec<_>>();
    let feed_was_open = world.resource::<State>().feed_open;
    let choices = if feed_was_open {
        world
            .query::<(Entity, &FeedChoice, &Interaction)>()
            .iter(world)
            .map(|(entity, choice, interaction)| (entity.to_bits(), choice.0, *interaction))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let (accessible_click, accessible_tool, accessible_food) =
        world.resource_scope(|world, mut state: Mut<State>| {
            let mut action = None;
            let mut tool = None;
            let mut food = None;
            if let Some(messages) =
                world.get_resource::<bevy::ecs::message::Messages<ActionRequest>>()
            {
                for request in state.accessible_reader.read(messages) {
                    if !blocked && request.0.action == AccessibleAction::Click {
                        tool = visible_tools
                            .iter()
                            .find_map(|(e, a, _)| (*e == request.0.target.0).then_some(*a))
                            .or(tool);
                        action = controls
                            .iter()
                            .find_map(|(entity, action)| {
                                (*entity == request.0.target.0).then_some(*action)
                            })
                            .or(action);
                        food = choices
                            .iter()
                            .find_map(|(entity, choice, _)| {
                                (*entity == request.0.target.0).then_some(*choice)
                            })
                            .or(food);
                    }
                }
            }
            (action, tool, food)
        });
    let hud = world.get_resource::<status_hud::HudInput>();
    let hud_pointer = hud.is_some_and(|input| input.pointer);
    let hud_talk = hud.is_some_and(|input| input.action == Some(status_hud::Control::Talk));
    let feed_enabled = world
        .get_resource::<creature_grounding::SelectedTerrain>()
        .is_some_and(|terrain| island::is_v2(&terrain.0));
    let food_action = Action::Food.binding();
    let food_slot = world
        .get_resource::<settings_runtime::PlayerSettingsState>()
        .map_or_else(
            || food_action.default_slot(),
            |s| s.live_preview().kbm.slot_for(food_action),
        );
    let food_keys = [food_slot.primary, food_slot.secondary]
        .into_iter()
        .flatten()
        .map(settings_runtime::bindable_to_keycode);
    let (feed_key, cancel_feed, previous_food, next_food, choose_food) = world
        .get_resource::<ButtonInput<KeyCode>>()
        .map_or((false, false, false, false, false), |keys| {
            (
                food_keys.clone().any(|key| keys.just_pressed(key)),
                keys.just_pressed(KeyCode::Escape),
                keys.just_pressed(KeyCode::ArrowLeft),
                keys.just_pressed(KeyCode::ArrowRight),
                keys.any_just_pressed([KeyCode::Enter, KeyCode::NumpadEnter]),
            )
        });
    let mut feed_click = (world
        .resource::<ButtonInput<MouseButton>>()
        .just_pressed(MouseButton::Left)
        && !world.resource::<State>().release_gate)
        .then(|| {
            choices
                .iter()
                .find(|(_, _, i)| *i == Interaction::Pressed)
                .map(|(_, choice, _)| *choice)
        })
        .flatten()
        .or(accessible_food);
    let pointer = pointer
        || hud_pointer
        || choices.iter().any(|(_, _, i)| *i != Interaction::None)
        || (feed_was_open
            && world
                .query_filtered::<&Interaction, With<FeedPicker>>()
                .iter(world)
                .any(|i| *i != Interaction::None));
    let click = click
        .or(accessible_click)
        .or(hud_talk.then_some(Action::Speech));
    let toggle_feed = feed_enabled && !blocked && (feed_key || click == Some(Action::Food));
    let feed_aim = if toggle_feed && feed_key {
        world
            .get_resource::<Fvr03ProductionVoxelSelectionResource>()
            .and_then(|s| s.hovered)
    } else {
        None
    };
    if feed_enabled && !blocked && (toggle_feed || feed_was_open) {
        if let Some(mut keys) = world.get_resource_mut::<ButtonInput<KeyCode>>() {
            if toggle_feed {
                for key in food_keys {
                    keys.clear_just_pressed(key);
                }
            }
            if feed_was_open {
                for key in [
                    KeyCode::Escape,
                    KeyCode::ArrowLeft,
                    KeyCode::ArrowRight,
                    KeyCode::Enter,
                    KeyCode::NumpadEnter,
                ] {
                    keys.clear_just_pressed(key);
                }
            }
        }
    }
    let ground_click = world
        .resource::<ButtonInput<MouseButton>>()
        .just_pressed(MouseButton::Left)
        && !pointer;
    let tool = pointer_tool
        .or(accessible_tool)
        .filter(|_| !blocked && click.is_none());
    {
        let mut state = world.resource_mut::<State>();
        if !feed_enabled || blocked || cancel_feed || (ground_click && feed_was_open) {
            state.feed_open = false;
            state.feed_aim = None;
            state.feed_choice = None;
        } else if toggle_feed {
            state.feed_open = !feed_was_open;
            state.feed_focus = 0;
            state.feed_aim = feed_aim;
        } else if feed_was_open {
            if previous_food {
                state.feed_focus = (state.feed_focus + BASKET.len() - 1) % BASKET.len();
            }
            if next_food {
                state.feed_focus = (state.feed_focus + 1) % BASKET.len();
            }
            feed_click = feed_click.or(choose_food.then_some(state.feed_focus));
            if let Some(index) = feed_click {
                state.feed_choice = Some(BASKET[index].1);
                state.feed_open = false;
            }
        }
        state.speech_opened = false;
        state.garden_pending = tool == Some(Accessory::Garden);
        if state.garden_armed
            && cursor
                .zip(state.garden_last_cursor)
                .is_some_and(|(a, b)| a != b)
        {
            state.garden_pointer = true;
        }
        state.garden_last_cursor = cursor;
        if blocked || click.is_some() || toggle_feed {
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
        if !blocked && (click.is_some() || tool.is_some() || feed_click.is_some()) && left_down {
            state.release_gate = true;
        }
        state.captured = (!blocked
            && (pointer
                || accessible_click.is_some()
                || tool.is_some()
                || feed_click.is_some()
                || feed_was_open
                || state.feed_open))
            || state.release_gate;
        if !blocked {
            state.pending = if state.feed_choice.is_some() {
                Some(Action::Food)
            } else {
                click.filter(|a| *a != Action::Speech && !(*a == Action::Food && feed_enabled))
            };
        } else {
            state.pending = None;
        }
    }
    if !blocked
        && (pointer
            || toggle_feed
            || click.is_some()
            || tool.is_some()
            || world.resource::<State>().release_gate)
    {
        god_hand::cancel_for_menu(world);
    }
    if !blocked && click == Some(Action::Speech) {
        #[cfg(feature = "gpu-runtime")]
        if let Some(mut conversation) =
            world.get_resource_mut::<ProductionConversationLineageUiState>()
        {
            conversation.open_player_speech_input();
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
        if let Some(mut wheel) =
            world.get_resource_mut::<bevy::ecs::message::Messages<bevy::input::mouse::MouseWheel>>()
        {
            wheel.clear();
        }
    }
}
fn unavailable_speech(world: &mut World) {
    world
        .resource_mut::<State>()
        .record(Action::Speech, Evidence::Unavailable);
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

pub(super) fn camera_keys_allowed(state: Option<Res<State>>) -> bool {
    state.is_none_or(|s| s.camera_keys_allowed())
}

/// Food can be placed from any stable selection with a ground tile.
pub(super) fn food_tile(selected: Option<StableVoxelObjectRef>) -> Option<VoxelTileCoord> {
    selected.and_then(|s| s.is_stable().then_some(s.tile).flatten())
}
#[cfg(any(feature = "gpu-runtime", test))]
fn care_target(
    world: &alife_world::HeadlessWorld,
    selected: Option<StableVoxelObjectRef>,
) -> Option<(OrganismId, Vec3f)> {
    let object = selected?
        .stable_id
        .and_then(|id| world.entity(id))
        .filter(|o| !o.consumed && o.kind == WorldObjectKind::Agent)?;
    let organism = object.organism_id?;
    let record = world.organism_registry().get(organism)?;
    (record.lifecycle().is_alive() && record.world_entity_id() == object.id)
        .then_some((organism, object.position))
}

/// A dock press operates on the selected creature, or the one being followed.
/// Keyboard food placement instead honors the ground under the Hand. Never
/// retarget a rejected correction to some other creature.
#[cfg(any(feature = "gpu-runtime", test))]
pub(super) fn contextual_target(
    action: Action,
    selected: Option<StableVoxelObjectRef>,
    pointed: Option<StableVoxelObjectRef>,
    followed: Option<WorldEntityId>,
    world: &alife_world::HeadlessWorld,
) -> Option<StableVoxelObjectRef> {
    let ground = |s: &StableVoxelObjectRef| {
        matches!(
            s.kind,
            StableVoxelRefKind::Tile | StableVoxelRefKind::Chunk | StableVoxelRefKind::Resource
        ) && food_tile(Some(*s)).is_some()
    };
    if action == Action::Food {
        if let Some(point) = pointed.filter(ground).or_else(|| selected.filter(ground)) {
            return tile_accepts_offering(world, point.tile?, &world.object_snapshots())
                .then_some(point);
        }
    }
    if action == Action::Toy {
        if let Some(ball) = selected.filter(|s| {
            s.stable_id.is_some_and(|id| {
                world
                    .entity(id)
                    .is_some_and(|o| o.kind == WorldObjectKind::Ball)
            })
        }) {
            // Even a held ball stays the target: never turn a rejected shove into a new offer.
            return Some(ball);
        }
    }
    let id = selected
        .filter(|s| s.kind == StableVoxelRefKind::Creature)
        .or_else(|| pointed.filter(|s| s.kind == StableVoxelRefKind::Creature))
        .and_then(|s| s.stable_id)
        .or(followed)?;
    let object = world.entity(id)?;
    let organism = object.organism_id?;
    let record = world.organism_registry().get(organism)?;
    if object.consumed
        || object.kind != WorldObjectKind::Agent
        || record.world_entity_id() != id
        || !record.lifecycle().is_alive()
    {
        return None;
    }
    let z = if world.terrain_binding().is_some() {
        object.position.z
    } else {
        object.position.y
    };
    let yaw = object.body_yaw + object.head_yaw;
    let tile_at = |x: f32, z: f32| VoxelTileCoord::new(x.floor() as i32, z.floor() as i32);
    let tile = if action == Action::Food {
        let objects = world.object_snapshots();
        [0.0, 0.8, -0.8, 1.6, -1.6]
            .into_iter()
            .map(|offset| {
                let angle = yaw + offset;
                tile_at(object.position.x + angle.cos() * 1.1, z + angle.sin() * 1.1)
            })
            .find(|&tile| tile_accepts_offering(world, tile, &objects))?
    } else {
        tile_at(object.position.x, z)
    };
    Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        chunk: VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    })
}
/// The Hand cannot offer fruit under an obstacle or over impassable water.
#[cfg(any(feature = "gpu-runtime", test))]
fn tile_accepts_offering(
    world: &alife_world::HeadlessWorld,
    tile: VoxelTileCoord,
    objects: &[alife_world::WorldObject],
) -> bool {
    let (x, z) = (tile.x as f32 + 0.5, tile.z as f32 + 0.5);
    if world
        .terrain()
        .is_some_and(|terrain| !terrain.walkable(x, z))
    {
        return false;
    }
    objects
        .iter()
        .filter(|o| {
            !o.consumed && matches!(o.kind, WorldObjectKind::Obstacle | WorldObjectKind::Hazard)
        })
        .all(|o| {
            let depth = if world.terrain().is_some() {
                o.position.z
            } else {
                o.position.y
            };
            (o.position.x - x).hypot(depth - z) > o.radius + 0.20
        })
}

/// Runtime operations shared by keyboard, pointer, and CPU UI tests.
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
    fn food(&mut self, position: Vec3f) -> Result<WorldEntityId, GameAppShellError> {
        self.place_player_food(position).map(|r| r.world_entity_id)
    }
    fn basket_food(
        &mut self,
        position: Vec3f,
        variety: alife_world::FoodVariety,
    ) -> Result<WorldEntityId, GameAppShellError> {
        self.place_player_food_variety(position, variety)
            .map(|r| r.world_entity_id)
    }
    fn toy(&mut self, organism: OrganismId) -> Result<WorldEntityId, GameAppShellError> {
        self.offer_player_play(organism)
    }
    fn roll(&mut self, id: WorldEntityId, offset: [f32; 2]) -> Result<(), GameAppShellError> {
        self.roll_player_toy(id, offset)
    }
    fn care(
        &mut self,
        organism: OrganismId,
        source: Vec3f,
        kind: alife_world::PlayerInteractionV1,
    ) -> Result<alife_world::PlayerInteractionQueueOutcomeV1, GameAppShellError> {
        self.provide_player_interaction_v1(organism, source, kind)
    }
}
#[cfg(any(feature = "gpu-runtime", test))]
fn dispatch_core(
    port: &mut impl CarePort,
    action: Action,
    selected: Option<StableVoxelObjectRef>,
) -> Result<Evidence, GameAppShellError> {
    dispatch_core_with_feed(port, action, selected, None)
}

#[cfg(any(feature = "gpu-runtime", test))]
fn dispatch_core_with_feed(
    port: &mut impl CarePort,
    action: Action,
    selected: Option<StableVoxelObjectRef>,
    feed: Option<alife_world::FoodVariety>,
) -> Result<Evidence, GameAppShellError> {
    if action == Action::Speech {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: "speech uses the conversation dispatcher".into(),
        });
    }
    if action == Action::Food {
        let tile =
            food_tile(selected).ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
                message: "select a visible terrain tile first".into(),
            })?;
        let position = if port.world().terrain_binding().is_some() {
            Vec3f::new(tile.x as f32 + 0.5, 0.0, tile.z as f32 + 0.5)
        } else {
            Vec3f::new(tile.x as f32 + 0.5, tile.z as f32 + 0.5, 0.0)
        };
        return if let Some(variety) = feed {
            port.basket_food(position, variety).map(Evidence::Placed)
        } else {
            port.food(position).map(Evidence::Placed)
        };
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
    let (organism, source) = care_target(port.world(), selected).ok_or_else(|| {
        GameAppShellError::InvalidProductionFrontend {
            message: "select a living creature first".into(),
        }
    })?;
    if action == Action::Toy {
        return port.toy(organism).map(Evidence::Placed);
    }
    let kind = match action {
        Action::Pet => alife_world::PlayerInteractionV1::Pet,
        Action::Praise => alife_world::PlayerInteractionV1::Praise,
        Action::Scold => alife_world::PlayerInteractionV1::Scold,
        Action::Slap => alife_world::PlayerInteractionV1::Slap,
        _ => unreachable!("food, toy and speech return above"),
    };
    match port.care(organism, source, kind)? {
        alife_world::PlayerInteractionQueueOutcomeV1::Queued => Ok(Evidence::Queued),
        // No dose received (a zero-hearing scold): the world accepted the
        // input and did nothing with it. Nothing was queued, so nothing
        // is marked and no delivery is claimed.
        alife_world::PlayerInteractionQueueOutcomeV1::NoReceivedDose => Ok(Evidence::None),
    }
}
#[cfg(test)]
pub(super) fn requested(
    action: Action,
    pointer: Option<Action>,
    keyboard: &ButtonInput<KeyCode>,
    debug: bool,
) -> bool {
    action != Action::Speech
        && (pointer == Some(action)
            || (keyboard.just_pressed(action.key()) && (action == Action::Food || !debug)))
}

pub(super) fn requested_with_settings(
    action: Action,
    pointer: Option<Action>,
    keyboard: &ButtonInput<KeyCode>,
    debug: bool,
    settings: Option<&super::settings_runtime::PlayerSettingsState>,
) -> bool {
    if action == Action::Speech {
        return false;
    }
    if pointer == Some(action) {
        return true;
    }
    super::settings_runtime::is_action_just_pressed(settings, keyboard, action.binding())
        && (action == Action::Food || !debug)
}

/// The one frontend dispatcher used by E/C/J/K/V/B and real pointer controls.
pub(super) fn dispatch(
    action: Action,
    selected: Option<StableVoxelObjectRef>,
    ux: &mut Fvr05ProductionUxStateResource,
    #[cfg(feature = "gpu-runtime")] runtime: Option<&mut crate::GpuLiveBrainRuntime>,
    #[cfg(feature = "gpu-runtime")] frame: &mut LiveBrainPresentationFrameResource,
) -> Evidence {
    dispatch_with_feed(
        action,
        selected,
        None,
        ux,
        #[cfg(feature = "gpu-runtime")]
        runtime,
        #[cfg(feature = "gpu-runtime")]
        frame,
    )
}

pub(super) fn dispatch_with_feed(
    action: Action,
    selected: Option<StableVoxelObjectRef>,
    feed: Option<alife_world::FoodVariety>,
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
        let result = if feed.is_some() {
            dispatch_core_with_feed(runtime, action, selected, feed)
        } else {
            dispatch_core(runtime, action, selected)
        };
        match result {
            Ok(evidence) => {
                frame.refresh_world_objects(runtime.world());
                ux.last_error = None;
                ux.last_action = match (action, evidence) {
                    (Action::Food, _) => "Food placed".into(),
                    (Action::Toy, Evidence::Rolled(_)) => {
                        "Ball nudged; no creature action inferred".into()
                    }
                    (Action::Toy, _) => {
                        "Plaything offered; physical ball placed, creature response unconfirmed"
                            .into()
                    }
                    (_, Evidence::Queued) => action.queued_status(),
                    // NoReceivedDose matches no strip arm, so the strip shows
                    // nothing; the sentence is visible verbatim only in the
                    // debug panel. It is not an error: the world accepted
                    // the input and delivered no dose.
                    (_, Evidence::None) => {
                        format!("{} offered; no dose received", action.label())
                    }
                    (_, _) => action.queued_status(),
                };
                evidence
            }
            Err(error) => {
                ux.last_error = Some(error.to_string());
                ux.last_action = format!(
                    "{} rejected; world authority declined the request",
                    action.label()
                );
                Evidence::Rejected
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

/// Bottom controls retain priority over readouts in short viewports. The
/// composer budget conservatively includes its preserved typed-text wrapping.
pub(super) fn occupied_top(world: &mut World, size: Vec2) -> f32 {
    let mut top = size.y - dock_top_from_bottom(world, size);
    if world
        .get_resource::<Fvr05ProductionUxStateResource>()
        .is_some_and(|u| u.last_error.is_some())
    {
        top -= 16.0;
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(height) =
        crate::production_conversation_lineage_ui::speech_composer_height(world, size)
    {
        let bottom = crate::production_conversation_lineage_ui::speech_composer_bottom(world, size);
        top = top.min((size.y - bottom - height).max(0.0));
    }
    for (text, font, node, visibility, computed) in world
        .query_filtered::<(&Text, &TextFont, &Node, &Visibility, Option<&ComputedNode>), With<V0PlayerControlStrip>>()
        .iter(world)
    {
        if *visibility == Visibility::Hidden {
            continue;
        }
        let max_width = match node.max_width { Val::Percent(p) => size.x * p / 100.0, Val::Px(p) => p, _ => size.x - 32.0 };
        let padding = [node.padding.left, node.padding.right].iter().map(|v|if let Val::Px(p)=v {*p} else {0.0}).sum::<f32>();
        let width = (max_width - padding).max(font.font_size);
        let columns = (width / font.font_size).floor().max(1.0) as usize;
        let lines = text
            .0
            .split('\n')
            .map(|l| l.chars().count().max(1).div_ceil(columns))
            .sum::<usize>();
        let height = (lines as f32 * font.font_size * 1.3 + 20.0).max(computed.map_or(0.0, |n| n.size().y * n.inverse_scale_factor()));
        let bottom = match node.bottom {
            Val::Px(p) => p,
            _ => 92.0,
        };
        top = top.min((size.y - bottom - height).max(0.0));
    }
    top
}
pub(super) fn sync(world: &mut World) {
    let selected = world
        .resource::<Fvr03ProductionVoxelSelectionResource>()
        .selected;
    world.resource_mut::<State>().observe_selection(selected);
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let debug = ux.debug_mode;
    let error = ux.last_error.is_some();
    let size = menu::ui_layout_size(world);
    let dock = dock_size(size);
    let (show_care_dock, hud_opacity, high_contrast) = world
        .get_resource::<super::settings_runtime::PlayerSettingsState>()
        .map(|s| {
            let live = s.live_preview();
            (
                live.interface.show_care_dock,
                f32::from(live.interface.hud_opacity_percent.clamp(25, 100)) / 100.0,
                live.accessibility.high_contrast_mode,
            )
        })
        .unwrap_or((true, 1.0, false));
    let safe_bottom = dock_bottom(world, size);
    let hidden = debug || !show_care_dock;
    let (feed_open, feed_focus) = {
        let state = world.resource::<State>();
        (state.feed_open && !hidden, state.feed_focus)
    };
    for mut node in world
        .query_filtered::<&mut Node, With<FeedPicker>>()
        .iter_mut(world)
    {
        let display = if feed_open {
            Display::Flex
        } else {
            Display::None
        };
        if node.display != display {
            node.display = display;
        }
    }
    for (choice, interaction, mut fill, mut border) in world
        .query::<(
            &FeedChoice,
            &Interaction,
            &mut BackgroundColor,
            &mut BorderColor,
        )>()
        .iter_mut(world)
    {
        fill.set_if_neq(BackgroundColor(if *interaction == Interaction::Hovered {
            paper::HOVER
        } else {
            paper::WELL
        }));
        border.set_if_neq(BorderColor::all(if choice.0 == feed_focus {
            paper::WALNUT
        } else {
            paper::STONE
        }));
    }
    for (mut node, mut visible, mut accessible, mut bg, mut border) in world
        .query_filtered::<(
            &mut Node,
            &mut Visibility,
            &mut AccessibilityNode,
            &mut BackgroundColor,
            &mut BorderColor,
        ), With<DockRoot>>()
        .iter_mut(world)
    {
        let left = Val::Px(((size.x - dock.x) / 2.).max(0.));
        if node.width != Val::Px(dock.x) || node.left != left || node.bottom != Val::Px(safe_bottom)
        {
            node.width = Val::Px(dock.x);
            node.left = left;
            node.bottom = Val::Px(safe_bottom);
        }
        bg.set_if_neq(BackgroundColor(
            paper::PAPER.with_alpha(paper::PAPER.alpha() * hud_opacity),
        ));
        border.set_if_neq(if high_contrast {
            BorderColor::all(Color::WHITE)
        } else {
            BorderColor::all(paper::WALNUT)
        });
        if accessible.is_hidden() != hidden {
            if hidden {
                accessible.set_hidden();
            } else {
                accessible.clear_hidden();
            }
        }
        visible.set_if_neq(if hidden {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        });
    }
    let width = ((dock.x - 16.) / 8. - 2.).min(46.);
    for mut node in world
        .query_filtered::<&mut Node, Or<(With<Action>, With<super::orchard::GardenTool>)>>()
        .iter_mut(world)
    {
        if node.width != Val::Px(width) {
            node.width = Val::Px(width);
        }
    }
    #[cfg(feature = "gpu-runtime")]
    let selected_ball = world
        .get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
        .and_then(|r| {
            let live = r.runtime.world();
            selected
                .and_then(|s| s.stable_id)
                .filter(|id| {
                    live.entity(*id)
                        .is_some_and(|o| o.kind == WorldObjectKind::Ball)
                })
                .map(|id| live.can_roll_toy(id))
        });
    #[cfg(not(feature = "gpu-runtime"))]
    let selected_ball = None::<bool>;
    #[cfg(feature = "gpu-runtime")]
    let availability = world
        .get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
        .map(|r| {
            let live = r.runtime.world();
            let followed = world
                .get_resource::<Fvr04ProductionCreatureFollowResource>()
                .filter(|f| f.enabled)
                .and_then(|f| f.target_stable_id);
            let creature = contextual_target(Action::Pet, selected, None, followed, live).is_some();
            let free_toy = live
                .entity_id("player-plaything")
                .and_then(|id| live.entity(id))
                .is_none_or(|o| o.carried_by.is_none());
            [
                creature || food_tile(selected).is_some(),
                creature,
                selected_ball.unwrap_or(creature && free_toy),
                creature,
                creature,
                creature,
                world.contains_resource::<ProductionConversationLineageUiState>(),
            ]
        })
        .unwrap_or([false; 7]);
    #[cfg(not(feature = "gpu-runtime"))]
    let availability = [false; 7];
    #[cfg_attr(not(feature = "gpu-runtime"), allow(unused_mut))]
    let mut evidence = world.resource::<State>().evidence;
    #[cfg(feature = "gpu-runtime")]
    if let Some(conversation) = world.get_resource::<ProductionConversationLineageUiState>() {
        use crate::production_conversation_lineage_ui::SpeechInputCue;
        evidence[Action::Speech.index()] = match conversation.speech_input_cue() {
            SpeechInputCue::Pending => Evidence::Queued,
            SpeechInputCue::Failed => Evidence::Rejected,
            SpeechInputCue::Unavailable => Evidence::Unavailable,
            SpeechInputCue::None => evidence[Action::Speech.index()],
        };
    }
    let toy_icon = world.resource::<Icons>().0[if selected_ball.is_some() {
        "roll"
    } else {
        "toy"
    }]
    .clone();
    for (glyph, mut image) in world.query::<(&Glyph, &mut ImageNode)>().iter_mut(world) {
        if glyph.0 == Action::Toy && image.image != toy_icon {
            image.image = toy_icon.clone();
        }
    }
    let _ = world.try_resource_scope(
        |world, settings: Mut<settings_runtime::PlayerSettingsState>| {
            for (hotkey, mut text, mut font) in world
                .query::<(&Hotkey, &mut Text, &mut TextFont)>()
                .iter_mut(world)
            {
                let key = settings.first_key_label(hotkey.0);
                let label = if key == "Unbound" { "" } else { key };
                if text.0 != label {
                    text.0 = label.into();
                    font.font_size = if label.len() > 6 { 7. } else { 10. };
                }
            }
            for (action, mut node) in world
                .query::<(&Action, &mut AccessibilityNode)>()
                .iter_mut(world)
            {
                let base = if *action == Action::Toy && selected_ball.is_some() {
                    "Roll this ball toward its chime table."
                } else {
                    action.accessible_label().rsplit_once(' ').unwrap().0
                };
                let key = settings.first_key_label(action.binding());
                let label = format!("{base} {key}.");
                if node.label() != Some(label.as_str()) {
                    node.set_label(label);
                }
            }
        },
    );
    apply_feedback(world, availability, evidence, error);
    super::orchard::sync_tool(world, selected, debug);
    #[cfg(feature = "gpu-runtime")]
    super::field_signs::glass::sync(world, debug);
}
fn apply_feedback(
    world: &mut World,
    availability: [bool; 7],
    evidence: [Evidence; 7],
    error: bool,
) {
    world.resource_scope(|world, icons: Mut<Icons>| {
        for (marker, mut image, mut visible) in world
            .query::<(&Marker, &mut ImageNode, &mut Visibility)>()
            .iter_mut(world)
        {
            let cue = match evidence[marker.0.index()] {
                Evidence::Rejected => Some("failed"),
                Evidence::Unavailable => Some("unavailable"),
                Evidence::Queued => Some("pending"),
                Evidence::Placed(_) | Evidence::Rolled(_) => Some("placement"),
                Evidence::None => None,
            };
            if let Some(cue) = cue {
                let color = match cue {
                    "failed" => paper::CORAL,
                    "pending" => paper::AMBER,
                    "placement" => paper::SAGE,
                    _ => paper::STONE,
                };
                if image.image != icons.0[cue] || image.color != color {
                    image.image = icons.0[cue].clone();
                    image.color = color;
                }
            }
            visible.set_if_neq(if cue.is_some() {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            });
        }
    });
    for (glyph, mut image) in world.query::<(&Glyph, &mut ImageNode)>().iter_mut(world) {
        let color = if availability[glyph.0.index()] {
            paper::INK
        } else {
            paper::WALNUT
        };
        if image.color != color {
            image.color = color;
        }
    }
    for (tip, mut text) in world.query::<(&CareTooltip, &mut Text)>().iter_mut(world) {
        let index = tip.0.index();
        let action = CARE_LABELS[index];
        let label = evidence[index]
            .label()
            .map_or_else(|| action.to_string(), |value| format!("{action} {value}"));
        if text.0 != label {
            text.0 = label;
        }
    }
    for (action, interaction, mut background, mut node) in world
        .query::<(
            &Action,
            &Interaction,
            &mut BackgroundColor,
            &mut AccessibilityNode,
        )>()
        .iter_mut(world)
    {
        let status = evidence[action.index()].label();
        if node.value() != status {
            if let Some(status) = status {
                node.set_value(status);
            } else {
                node.clear_value();
            }
        }
        background.set_if_neq(BackgroundColor(paper::button_color(*interaction, false)));
    }
    for mut visible in world
        .query_filtered::<&mut Visibility, With<ErrorMarker>>()
        .iter_mut(world)
    {
        visible.set_if_neq(if error {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

#[cfg(test)]
#[path = "care_dock/tests.rs"]
pub(crate) mod tests;
