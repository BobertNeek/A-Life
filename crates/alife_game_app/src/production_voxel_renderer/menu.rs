//! A small modal player menu. Debug rails remain separate; world truth stays in runtime.
mod field_camera;
mod garden_survey;
pub(super) mod island_map;
pub(super) mod sanctuary;
use super::{
    parchment as paper,
    status_hud::{Control, HudInput},
    *,
};
use accesskit::{Action as AccessibleAction, Role};
use bevy::a11y::{AccessibilityNode, ActionRequest};
use bevy::ecs::message::MessageCursor;
use bevy::input::{keyboard::KeyboardInput, ButtonState};
use bevy::prelude::*;
use bevy::ui::BorderColor;
use bevy::ui::{BorderRadius, FocusPolicy, UiRect};
#[cfg(feature = "gpu-runtime")]
pub(crate) use sanctuary::{breed_eligible, promote_breed};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Screen {
    #[default]
    Closed,
    Main,
    Speed,
    Settings,
    Photos,
    Garden,
    Map,
    ConfirmLoad,
    Worlds,
    NewWorld,
    ConfirmDelete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Action {
    Open,
    Play,
    Continue,
    Worlds,
    NewWorld,
    Sanctuary(sanctuary::Control),
    Save,
    Load,
    ConfirmLoad,
    CancelLoad,
    Speed,
    Settings,
    Quit,
    Photos,
    Garden,
    Map,
    MapFilter(island_map::Filter),
    MapPin(island_map::Pin),
    VisitBed,
    FindSoil,
    NextBed,
    PreviousBed,
    Expose,
    Older,
    Newer,
    OneX,
    TwoX,
    FourX,
    Max,
    Focus,
    Back,
}

const MAIN: [(Action, &str); 11] = [
    (Action::Play, "Play"),
    (Action::Continue, "Continue"),
    (Action::Worlds, "Worlds"),
    (Action::NewWorld, "New"),
    (Action::Save, "Save"),
    (Action::Load, "Load"),
    (Action::Speed, "Speed"),
    (Action::Settings, "Settings"),
    (Action::Photos, "Photos"),
    (Action::Garden, "Garden"),
    (Action::Quit, "Quit"),
];
const GARDEN: [(Action, &str); 5] = [
    (Action::PreviousBed, "Previous planted bed"),
    (Action::NextBed, "Next planted bed"),
    (Action::VisitBed, "Visit the marked bed"),
    (Action::FindSoil, "Find soil for another planting"),
    (Action::Back, "Back"),
];
impl Screen {
    fn illustrated(self) -> bool {
        matches!(self, Self::Photos | Self::Garden)
    }
}
const PHOTOS: [(Action, &str); 4] = [
    (Action::Expose, "Take a field photograph"),
    (Action::Older, "Previous photograph"),
    (Action::Newer, "Next photograph"),
    (Action::Back, "Back"),
];
const SPEED: [(Action, &str); 5] = [
    (Action::OneX, "1x"),
    (Action::TwoX, "2x"),
    (Action::FourX, "4x"),
    (Action::Max, "Max"),
    (Action::Back, "Back"),
];
const MAP: [(Action, &str); 4] = [
    (
        Action::MapFilter(island_map::Filter::Creatures),
        "Creatures",
    ),
    (Action::MapFilter(island_map::Filter::Gardens), "Gardens"),
    (Action::MapFilter(island_map::Filter::Places), "Places"),
    (Action::Back, "Close"),
];
const CONFIRM_LOAD: [(Action, &str); 2] = [
    (Action::CancelLoad, "Cancel"),
    (Action::ConfirmLoad, "Load"),
];
const LOAD_WARNING: &str = "Load replaces this world.\nUnsaved changes are lost.";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum LoadPhase {
    #[default]
    Idle,
    Confirming,
    Queued,
    Applying,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoadAvailability {
    Ready,
    Busy,
    Unavailable,
}

impl LoadAvailability {
    fn error(self) -> Option<&'static str> {
        match self {
            Self::Ready => None,
            Self::Busy => Some("Wait for checkpoint publication before loading"),
            Self::Unavailable => Some("GPU runtime unavailable; load was not queued"),
        }
    }
}

#[derive(Debug, Default)]
struct InputOutcome {
    opening: bool,
    resume: Option<bool>,
    load_error: Option<&'static str>,
}

#[derive(Default, Resource)]
pub(crate) struct MenuState {
    screen: Screen,
    resume_on_close: bool,
    external_pause: bool,
    captured: bool,
    conversation_capture: bool,
    release_gate: bool,
    initialized: bool,
    selected: usize,
    map_pins: Vec<island_map::Pin>,
    map_action: Option<Action>,
    load_phase: LoadPhase,
    load_origin: Screen,
    pointer_confirm_armed: bool,
    last_cursor: Option<Vec2>,
    key_reader: MessageCursor<KeyboardInput>,
    accessible_reader: MessageCursor<ActionRequest>,
    accessible_action: Option<Action>,
    accessible_volume: Option<(usize, f32)>,
    pub(super) pending: Option<Action>,
    plate_action: Option<Action>,
    garden_action: Option<Action>,
    sanctuary_rows: Vec<(Action, &'static str)>,
    sanctuary_busy: bool,
    pub(super) slot_to_load: Option<PathBuf>,
    #[cfg(feature = "gpu-runtime")]
    quit: Option<QuitCheckpoint>,
}

#[cfg(feature = "gpu-runtime")]
#[derive(Debug)]
struct QuitCheckpoint {
    destination: PathBuf,
    tick: alife_core::Tick,
    started: std::time::Instant,
}

impl MenuState {
    pub(super) fn note_external_pause(&mut self) {
        self.resume_on_close = false;
        self.external_pause = true;
    }

    #[cfg(feature = "gpu-runtime")]
    pub(super) fn note_loaded_pause(&mut self, saved_paused: bool) {
        if self.screen != Screen::Closed && !self.external_pause {
            self.resume_on_close = !saved_paused;
        }
    }

    fn open(&mut self, was_paused: bool) {
        if self.screen != Screen::Closed {
            return;
        }
        self.screen = Screen::Main;
        self.resume_on_close = !was_paused;
        self.external_pause &= was_paused;
        self.selected = 0;
        self.captured = true;
    }
    fn close(&mut self, play: bool) -> bool {
        let resume = play || self.resume_on_close;
        self.screen = Screen::Closed;
        self.pending = None;
        self.load_phase = LoadPhase::Idle;
        self.pointer_confirm_armed = false;
        if play {
            self.external_pause = false;
        }
        self.release_gate = true;
        self.captured = true;
        resume
    }
    fn back(&mut self) {
        self.screen = Screen::Main;
        self.selected = 0;
    }
    fn rows(&self) -> &[(Action, &'static str)] {
        match self.screen {
            Screen::Main => &MAIN,
            Screen::Photos => &PHOTOS,
            Screen::Garden => &GARDEN,
            Screen::Map => &MAP,
            Screen::Speed => &SPEED,
            Screen::Settings | Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete => {
                &self.sanctuary_rows
            }
            Screen::ConfirmLoad => &CONFIRM_LOAD,
            Screen::Closed => &[],
        }
    }
    fn request_load(&mut self, paused: bool, availability: LoadAvailability) -> bool {
        if self.load_phase != LoadPhase::Idle || availability != LoadAvailability::Ready {
            return false;
        }
        self.load_origin = self.screen;
        if self.screen == Screen::Closed {
            self.open(paused);
        }
        self.screen = Screen::ConfirmLoad;
        self.load_phase = LoadPhase::Confirming;
        self.selected = 0;
        self.pending = None;
        self.release_gate = true;
        self.pointer_confirm_armed = false;
        self.captured = true;
        true
    }

    fn cancel_load(&mut self) -> Option<bool> {
        self.slot_to_load = None;
        self.pending = None;
        self.load_phase = LoadPhase::Idle;
        self.pointer_confirm_armed = false;
        self.release_gate = true;
        self.selected = 0;
        if self.load_origin == Screen::Closed {
            Some(self.close(false))
        } else {
            self.screen = self.load_origin;
            None
        }
    }

    #[cfg(feature = "gpu-runtime")]
    fn queue_confirmed_load(&mut self, availability: LoadAvailability) -> bool {
        if self.screen != Screen::ConfirmLoad
            || self.load_phase != LoadPhase::Confirming
            || self.release_gate
        {
            return false;
        }
        if availability != LoadAvailability::Ready {
            self.selected = 0;
            self.pointer_confirm_armed = false;
            self.release_gate = true;
            return false;
        }
        self.load_phase = LoadPhase::Queued;
        self.pending = None;
        true
    }

    #[cfg(feature = "gpu-runtime")]
    pub(super) fn begin_load_application(&mut self, available: bool) -> bool {
        if self.screen != Screen::ConfirmLoad || self.load_phase != LoadPhase::Queued {
            return false;
        }
        if !available {
            self.finish_load();
            return false;
        }
        self.load_phase = LoadPhase::Applying;
        true
    }

    #[cfg(feature = "gpu-runtime")]
    pub(super) fn finish_load(&mut self) {
        self.slot_to_load = None;
        self.load_phase = LoadPhase::Idle;
        self.pending = None;
        self.pointer_confirm_armed = false;
        self.release_gate = true;
        self.back();
    }

    fn busy(&self) -> bool {
        if self.sanctuary_busy || matches!(self.load_phase, LoadPhase::Queued | LoadPhase::Applying)
        {
            return true;
        }
        #[cfg(feature = "gpu-runtime")]
        if self.quit.is_some() {
            return true;
        }
        false
    }
    #[allow(
        clippy::too_many_arguments,
        reason = "One snapshot of the modal's input and readiness."
    )]
    fn input(
        &mut self,
        keyboard: &ButtonInput<KeyCode>,
        left_down: bool,
        left_pressed: bool,
        fresh_enter: bool,
        cursor: Option<Vec2>,
        confirm_hit: bool,
        clicks: &[(Screen, Action)],
        paused: bool,
        conversation_open: bool,
        availability: LoadAvailability,
    ) -> InputOutcome {
        let mut outcome = InputOutcome::default();
        // A request belongs to this snapshot only. Gated/busy requests cannot
        // become consent after the modal or publication state changes.
        self.plate_action = None;
        self.garden_action = None;
        let accessible_action = self.accessible_action.take();
        let gated = self.release_gate;
        if gated && !left_down && keyboard.get_pressed().next().is_none() {
            self.release_gate = false;
        }
        self.captured = self.screen != Screen::Closed || self.release_gate || self.busy();
        let conversation_capture = conversation_open
            || (self.screen == Screen::Closed
                && (keyboard.just_pressed(KeyCode::Enter)
                    || keyboard.just_pressed(KeyCode::NumpadEnter)
                    || keyboard.just_pressed(KeyCode::KeyY)));
        outcome.opening = conversation_capture && !self.conversation_capture;
        self.conversation_capture = conversation_capture;
        if !self.initialized {
            self.initialized = true;
            outcome.opening |= self.screen != Screen::Closed;
        }
        let moved = self
            .last_cursor
            .zip(cursor)
            .is_some_and(|(old, new)| old != new);
        self.last_cursor = cursor;
        if self.load_phase == LoadPhase::Confirming {
            if !confirm_hit || availability != LoadAvailability::Ready {
                self.pointer_confirm_armed = false;
            } else if !gated && !left_down && moved {
                self.pointer_confirm_armed = true;
            }
        }
        if conversation_open {
            return outcome;
        }
        // Escape wins even if a confirm click arrives on the same frame.
        if keyboard.just_pressed(KeyCode::Escape)
            && self.screen == Screen::ConfirmLoad
            && self.load_phase != LoadPhase::Applying
        {
            outcome.resume = self.cancel_load();
            return outcome;
        }
        if self.busy() || gated {
            return outcome;
        }
        let mut action = accessible_action.or_else(|| {
            clicks.iter().find_map(|&(screen, action)| {
                (screen == self.screen
                    && (action != Action::ConfirmLoad
                        || (self.pointer_confirm_armed && left_pressed && confirm_hit)))
                    .then_some(action)
            })
        });
        if let Some(action @ Action::Sanctuary(_)) = action {
            if let Some(index) = self.rows().iter().position(|row| row.0 == action) {
                self.selected = index;
            }
        }
        if self.screen == Screen::Map
            && (keyboard.just_pressed(KeyCode::Escape) || keyboard.just_pressed(KeyCode::KeyM))
        {
            outcome.resume = Some(self.close(false));
            return outcome;
        }
        if keyboard.just_pressed(KeyCode::Escape) {
            if self.screen == Screen::Closed {
                action = Some(Action::Open);
            } else if self.screen == Screen::Main {
                outcome.resume = Some(self.close(false));
                action = None;
            } else {
                action = Some(Action::Back);
            }
        } else if self.screen == Screen::Closed {
            if keyboard.just_pressed(KeyCode::F6) {
                action = Some(Action::Garden);
            } else if keyboard.just_pressed(KeyCode::F5) {
                action = Some(Action::Photos);
            } else if keyboard.just_pressed(KeyCode::KeyM) {
                action = Some(Action::Map);
            } else if keyboard.just_pressed(KeyCode::KeyL) {
                action = Some(Action::Load);
            }
        } else {
            let count = self.rows().len()
                + if self.screen == Screen::Map {
                    self.map_pins.len()
                } else {
                    0
                };
            let tab = keyboard.just_pressed(KeyCode::Tab);
            let reverse = keyboard.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
            let horizontal_control = self.rows().get(self.selected).is_some_and(|row| {
                matches!(row.0, Action::Sanctuary(sanctuary::Control::Volume(_)))
            });
            if count != 0
                && (keyboard.just_pressed(KeyCode::ArrowDown)
                    || (!horizontal_control && keyboard.just_pressed(KeyCode::ArrowRight))
                    || (tab && !reverse))
            {
                self.selected = (self.selected + 1) % count;
            }
            if count != 0
                && (keyboard.just_pressed(KeyCode::ArrowUp)
                    || (!horizontal_control && keyboard.just_pressed(KeyCode::ArrowLeft))
                    || (tab && reverse))
            {
                self.selected = (self.selected + count - 1) % count;
            }
            // Focus loss clears Bevy's held keys, so an OS repeat can look like a
            // new edge. Every row, including Play and Quit, needs a fresh press.
            if fresh_enter && keyboard.any_just_pressed([KeyCode::Enter, KeyCode::NumpadEnter]) {
                action = self.rows().get(self.selected).map(|row| row.0).or_else(|| {
                    self.map_pins
                        .get(self.selected.saturating_sub(self.rows().len()))
                        .copied()
                        .map(Action::MapPin)
                });
            }
            if matches!(
                self.screen,
                Screen::Main | Screen::Speed | Screen::Photos | Screen::Garden
            ) {
                if keyboard.just_pressed(KeyCode::KeyS) {
                    action = Some(Action::Save);
                }
                if keyboard.just_pressed(KeyCode::KeyL) {
                    action = Some(Action::Load);
                }
            }
        }
        match action {
            Some(Action::Open) => {
                self.open(paused);
                outcome.opening = true;
            }
            Some(Action::Load) => {
                if self.request_load(paused, availability) {
                    outcome.opening = true;
                    self.conversation_capture = false;
                } else {
                    outcome.load_error = availability.error();
                }
            }
            Some(Action::ConfirmLoad) => {
                if availability == LoadAvailability::Ready {
                    self.pending = Some(Action::ConfirmLoad);
                } else {
                    self.selected = 0;
                    self.pointer_confirm_armed = false;
                    self.release_gate = true;
                    outcome.load_error = availability.error();
                }
            }
            Some(Action::CancelLoad) => outcome.resume = self.cancel_load(),
            Some(Action::Play) => outcome.resume = Some(self.close(true)),
            Some(Action::Garden) => {
                if self.screen == Screen::Closed {
                    self.open(paused);
                    outcome.opening = true;
                }
                self.screen = Screen::Garden;
                self.selected = 0;
                self.garden_action = Some(Action::Garden);
            }
            Some(
                a @ (Action::PreviousBed | Action::NextBed | Action::VisitBed | Action::FindSoil),
            ) => {
                self.garden_action = Some(a);
            }
            Some(Action::Map) => {
                self.open(paused);
                outcome.opening = true;
                self.screen = Screen::Map;
                self.selected = 0;
            }
            Some(action @ (Action::MapFilter(_) | Action::MapPin(_))) => {
                self.map_action = Some(action);
            }
            Some(Action::Photos) => {
                if self.screen == Screen::Closed {
                    self.open(paused);
                    outcome.opening = true;
                }
                self.screen = Screen::Photos;
                self.selected = 0;
                self.plate_action = Some(Action::Photos);
            }
            Some(a @ (Action::Expose | Action::Older | Action::Newer)) => {
                self.plate_action = Some(a);
                self.captured = true;
            }
            Some(Action::Speed) => {
                self.screen = Screen::Speed;
                self.selected = 0;
            }
            Some(Action::Settings) => {
                self.screen = Screen::Settings;
                self.selected = 0;
            }
            Some(Action::Worlds) => {
                self.screen = Screen::Worlds;
                self.selected = 0;
            }
            Some(Action::NewWorld) => {
                self.screen = Screen::NewWorld;
                self.selected = 0;
            }
            Some(Action::Back) if self.screen == Screen::Map => {
                outcome.resume = Some(self.close(false))
            }
            Some(Action::Back) if self.screen == Screen::ConfirmDelete => {
                self.screen = Screen::Worlds;
                self.selected = 0;
                self.release_gate = true;
            }
            Some(Action::Back) => self.back(),
            Some(action) => self.pending = Some(action),
            None => {}
        }
        outcome
    }
}

pub(super) fn is_captured(state: &MenuState) -> bool {
    state.captured || state.conversation_capture
}

pub(crate) fn is_open(state: &MenuState) -> bool {
    state.screen != Screen::Closed || state.busy()
}

pub(crate) fn captures_input(state: Option<Res<MenuState>>) -> bool {
    state.is_some_and(|state| captures_input_state(&state))
}

pub(crate) fn captures_input_state(state: &MenuState) -> bool {
    state.captured || state.screen != Screen::Closed || state.busy()
}

pub(super) fn world_input_allowed(state: Option<Res<MenuState>>) -> bool {
    !state.is_some_and(|state| state.captured || is_open(&state) || state.conversation_capture)
}

#[derive(Component)]
struct MenuRoot(Screen);
#[derive(Component)]
struct MenuPanel(Screen);
#[derive(Component)]
struct SelectionLamp(Action);
#[derive(Component)]
struct MenuButton {
    screen: Screen,
    action: Action,
    index: usize,
}
#[derive(Component)]
struct Status;
#[derive(Component)]
struct LoadWarning;
pub(super) fn install(app: &mut App, summary: &ProductionVoxelLaunchSummary) {
    let mut state = MenuState::default();
    let shelf = sanctuary::Shelf::default();
    #[cfg(debug_assertions)]
    let mut shelf = shelf;
    // Recorded graphical performance keeps its existing uninterrupted launch path.
    if !summary.record_performance && !super::renderer_benchmark::enabled() {
        state.open(summary.ui_settings.paused);
    }
    #[cfg(debug_assertions)]
    if std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some() {
        match std::env::var("ALIFE_GRAPHICS_CAPTURE_MENU").as_deref() {
            Ok("worlds") => state.screen = Screen::NewWorld,
            Ok("settings") => {
                state.screen = Screen::Settings;
                shelf.show_audio();
            }
            Ok("kinship" | "play") => state.screen = Screen::Closed,
            _ => {}
        }
    }
    app.insert_resource(state);
    app.insert_resource(shelf);
    app.init_resource::<island_map::Atlas>();
    app.init_resource::<island_map::Glide>();
    spawn_ui(app.world_mut());
    field_camera::install(app);
    app.add_systems(
        Update,
        handle_input.in_set(ProductionVoxelPresentationSet::Input),
    )
    .add_systems(
        Update,
        (sync_ui, (adapt_layout, island_map::sync).after(sync_ui))
            .in_set(ProductionVoxelPresentationSet::RootReaders),
    );
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(
        Update,
        poll_quit
            .in_set(ProductionVoxelPresentationSet::Input)
            .after(handle_fvr05_production_ux_input)
            .after(apply_production_runtime_load)
            .before(ProductionVoxelPresentationSet::LiveGpuTick),
    );
}

fn panel_node() -> Node {
    Node {
        width: Val::Px(256.),
        padding: UiRect::all(Val::Px(14.)),
        border: UiRect::all(Val::Px(2.)),
        border_radius: BorderRadius::all(Val::Px(12.)),
        flex_direction: FlexDirection::Column,
        row_gap: Val::Px(10.0),
        ..default()
    }
}
fn button_node() -> Node {
    Node {
        width: Val::Px(216.0),
        height: Val::Px(46.0),
        flex_shrink: 0.0,
        border: UiRect::all(Val::Px(1.5)),
        border_radius: BorderRadius::all(Val::Px(8.)),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    }
}

fn accessible(role: Role, label: &str) -> AccessibilityNode {
    let mut node = accesskit::Node::new(role);
    node.set_label(label);
    // Presentation starts hidden until sync_ui selects the active page.
    node.set_hidden();
    if matches!(role, Role::Button | Role::Slider | Role::TextInput) {
        node.add_action(AccessibleAction::Click);
    } else if role == Role::Dialog {
        node.set_modal();
    }
    AccessibilityNode(node)
}

#[derive(Resource)]
struct MenuGlyphs {
    play: Handle<Image>,
    fast: Handle<Image>,
    pause: Handle<Image>,
    back: Handle<Image>,
    accept: Handle<Image>,
    warning: Handle<Image>,
    pending: Handle<Image>,
    saved: Handle<Image>,
    shutter: Handle<Image>,
    earlier: Handle<Image>,
    later: Handle<Image>,
    visit: Handle<Image>,
    sow: Handle<Image>,
}

impl MenuGlyphs {
    fn load(world: &mut World) -> Self {
        use bevy::image::{CompressedImageFormats, ImageSampler, ImageType};
        world.init_resource::<Assets<Image>>();
        let mut load = |png: &[u8]| {
            world.resource_mut::<Assets<Image>>().add(
                Image::from_buffer(
                    png,
                    ImageType::Extension("png"),
                    CompressedImageFormats::NONE,
                    true,
                    ImageSampler::linear(),
                    RenderAssetUsages::default(),
                )
                .expect("embedded menu glyph"),
            )
        };
        Self {
            visit: load(include_bytes!("../../../../assets/ui/orchard/return.png")),
            sow: load(include_bytes!("../../../../assets/ui/orchard/sow.png")),
            shutter: load(include_bytes!(
                "../../../../assets/ui/field_camera/shutter.png"
            )),
            earlier: load(include_bytes!("../../../../assets/ui/kinship/previous.png")),
            later: load(include_bytes!("../../../../assets/ui/kinship/next.png")),
            play: load(include_bytes!(
                "../../../../assets/ui/status_hud/playing.png"
            )),
            fast: load(include_bytes!("../../../../assets/ui/status_hud/fast.png")),
            pause: load(include_bytes!(
                "../../../../assets/ui/status_hud/paused.png"
            )),
            back: load(include_bytes!(
                "../../../../assets/ui/speech_composer/cancel.png"
            )),
            accept: load(include_bytes!(
                "../../../../assets/ui/speech_composer/send.png"
            )),
            warning: load(include_bytes!(
                "../../../../assets/ui/status_hud/warning.png"
            )),
            pending: load(include_bytes!(
                "../../../../assets/ui/care_dock/pending.png"
            )),
            saved: load(include_bytes!(
                "../../../../assets/ui/care_dock/placement.png"
            )),
        }
    }

    fn action(&self, action: Action) -> &Handle<Image> {
        match action {
            Action::Expose => &self.shutter,
            Action::Older | Action::PreviousBed => &self.earlier,
            Action::Newer | Action::NextBed => &self.later,
            Action::VisitBed => &self.visit,
            Action::FindSoil => &self.sow,
            Action::OneX => &self.play,
            Action::Max => &self.fast,
            Action::Focus => &self.pause,
            Action::ConfirmLoad => &self.accept,
            _ => &self.back,
        }
    }
}

fn spawn_ui(world: &mut World) {
    let glyphs = MenuGlyphs::load(world);
    world.init_resource::<garden_survey::Survey>();
    let specimens = garden_survey::Specimens::load(world);
    world.insert_resource(specimens);
    for (screen, rows) in [
        (Screen::Main, MAIN.as_slice()),
        (Screen::Speed, SPEED.as_slice()),
        (Screen::Photos, PHOTOS.as_slice()),
        (Screen::Garden, GARDEN.as_slice()),
        (Screen::Map, MAP.as_slice()),
        (Screen::ConfirmLoad, CONFIRM_LOAD.as_slice()),
    ] {
        world
            .spawn((
                Name::new("Menu modal"),
                MenuRoot(screen),
                Node {
                    position_type: PositionType::Absolute,
                    width: Val::Percent(100.0),
                    height: Val::Percent(100.0),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::Center,
                    ..default()
                },
                BackgroundColor(Color::srgba_u8(46, 35, 26, 82)),
                GlobalZIndex(100),
            ))
            .with_children(|root| {
                root.spawn((
                    MenuPanel(screen),
                    accessible(
                        Role::Dialog,
                        match screen {
                            Screen::Main => "Menu",
                            Screen::Speed => "Speed",
                            Screen::Photos => "Your field photographs",
                            Screen::Garden => "Map of your planted garden",
                            Screen::Map => "Island map",
                            Screen::ConfirmLoad => LOAD_WARNING,
                            _ => unreachable!(),
                        },
                    ),
                    panel_node(),
                    BackgroundColor(paper::PAPER),
                    BorderColor::all(paper::WALNUT),
                ))
                .with_children(|panel| {
                    if screen == Screen::Map {
                        island_map::mount(panel);
                        return;
                    }
                    if screen == Screen::Main {
                        panel.spawn((
                            paper::text("Sanctuary", 20.),
                            Node {
                                width: Val::Percent(100.),
                                margin: UiRect::bottom(Val::Px(3.)),
                                ..default()
                            },
                            TextLayout::new_with_justify(Justify::Center),
                        ));
                    }
                    if screen == Screen::Garden {
                        garden_survey::mount(panel, &glyphs.sow);
                    }
                    if screen == Screen::Photos {
                        field_camera::paper(panel, &glyphs.shutter);
                    }
                    if screen == Screen::ConfirmLoad {
                        panel.spawn((
                            Name::new(
                                "Load warning: current world replacement and unsaved changes",
                            ),
                            LoadWarning,
                            ImageNode::new(glyphs.warning.clone()).with_color(paper::CORAL),
                            accessible(Role::Image, LOAD_WARNING),
                            Node {
                                height: Val::Px(36.0),
                                width: Val::Px(36.0),
                                align_self: AlignSelf::Center,
                                flex_shrink: 0.0,
                                ..default()
                            },
                        ));
                        panel.spawn((
                            paper::text("Unsaved Changes", 16.),
                            TextLayout::new_with_justify(Justify::Center),
                        ));
                    }
                    for (index, (action, label)) in rows.iter().copied().enumerate() {
                        panel
                            .spawn((
                                Name::new(if action == Action::ConfirmLoad {
                                    "Load and discard unsaved changes".to_string()
                                } else {
                                    label.to_string()
                                }),
                                Interaction::None,
                                FocusPolicy::Block,
                                accessible(
                                    Role::Button,
                                    if action == Action::ConfirmLoad {
                                        "Load and discard unsaved changes"
                                    } else {
                                        label
                                    },
                                ),
                                MenuButton {
                                    screen,
                                    action,
                                    index,
                                },
                                button_node(),
                                BackgroundColor(paper::WELL),
                                BorderColor::all(paper::STONE),
                            ))
                            .with_children(|button| {
                                if matches!(
                                    action,
                                    Action::OneX
                                        | Action::TwoX
                                        | Action::FourX
                                        | Action::Max
                                        | Action::Focus
                                ) {
                                    button.spawn((
                                        SelectionLamp(action),
                                        Node {
                                            position_type: PositionType::Absolute,
                                            right: Val::Px(12.0),
                                            width: Val::Px(8.0),
                                            height: Val::Px(8.0),
                                            border_radius: BorderRadius::all(Val::Percent(50.0)),
                                            ..default()
                                        },
                                        BackgroundColor(paper::SAGE),
                                    ));
                                }
                                if !screen.illustrated() {
                                    button.spawn(paper::text(label, 16.));
                                } else {
                                    let mut icon = button.spawn((
                                        ImageNode::new(glyphs.action(action).clone())
                                            .with_color(paper::INK),
                                        Node {
                                            width: Val::Px(24.0),
                                            height: Val::Px(24.0),
                                            ..default()
                                        },
                                    ));
                                    if screen == Screen::Photos {
                                        icon.insert(field_camera::PlateControl(action));
                                    }
                                }
                            });
                    }
                    panel.spawn((
                        Status,
                        ImageNode::new(glyphs.pending.clone()),
                        Visibility::Hidden,
                        Node {
                            width: Val::Px(22.0),
                            height: Val::Px(22.0),
                            position_type: PositionType::Absolute,
                            bottom: Val::Px(-30.0),
                            align_self: AlignSelf::Center,
                            ..default()
                        },
                    ));
                });
            });
    }
    let controls: Vec<_> = world
        .query::<(Entity, &MenuButton)>()
        .iter(world)
        .map(|(entity, button)| (entity, button.action))
        .collect();
    for (entity, action) in controls {
        let label = match action {
            Action::PreviousBed => "Previous Bed",
            Action::NextBed => "Next Bed",
            Action::VisitBed => "Visit Bed",
            Action::FindSoil => "Find Soil",
            Action::Expose => "Take Photo",
            Action::Older => "Previous",
            Action::Newer => "Next",
            _ => continue,
        };
        paper::tooltip(world, entity, label, false);
    }
    world.insert_resource(glyphs);
}

fn load_availability(world: &World) -> LoadAvailability {
    #[cfg(feature = "gpu-runtime")]
    if let Some(runtime) = world.get_non_send_resource::<ProductionGpuBrainRuntimeResource>() {
        return runtime_load_availability(Some(&runtime.runtime));
    }
    LoadAvailability::Unavailable
}

#[cfg(feature = "gpu-runtime")]
fn runtime_load_availability(runtime: Option<&crate::GpuLiveBrainRuntime>) -> LoadAvailability {
    match runtime {
        Some(runtime) if runtime.persistence_idle_for_shutdown() => LoadAvailability::Ready,
        Some(_) => LoadAvailability::Busy,
        None => LoadAvailability::Unavailable,
    }
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn load_application_available(world: &World) -> bool {
    load_availability(world) == LoadAvailability::Ready
}

/// Runs before every world-input reader, including on the frame a modal closes.
pub(crate) fn handle_input(world: &mut World) {
    let availability = load_availability(world);
    handle_input_with_availability(world, availability);
}

fn handle_input_with_availability(world: &mut World, availability: LoadAvailability) {
    let before = world.resource::<MenuState>().screen;
    if world.contains_resource::<sanctuary::Shelf>() {
        sanctuary::prepare(world);
    }
    let mut keyboard = world.resource::<ButtonInput<KeyCode>>().clone();
    if world
        .resource::<Fvr05ProductionUxStateResource>()
        .debug_mode
    {
        keyboard.clear_just_pressed(KeyCode::KeyM);
    }
    let mouse = world.resource::<ButtonInput<MouseButton>>();
    let left_down = mouse.pressed(MouseButton::Left);
    let left_pressed = mouse.just_pressed(MouseButton::Left);
    #[cfg(feature = "gpu-runtime")]
    let conversation_open = world
        .get_resource::<ProductionConversationLineageUiState>()
        .is_some_and(|state| state.captures_menu_input());
    #[cfg(not(feature = "gpu-runtime"))]
    let conversation_open = false;
    let mut clicks = world
        .query::<(&MenuButton, Ref<Interaction>)>()
        .iter(world)
        .filter(|(_, interaction)| {
            interaction.is_changed() && **interaction == Interaction::Pressed
        })
        .map(|(button, _)| (button.screen, button.action))
        .collect::<Vec<_>>();
    if let Some(action) = world
        .get_resource::<HudInput>()
        .and_then(|input| match input.action {
            Some(Control::Menu) => Some(Action::Open),
            Some(Control::Garden) => Some(Action::Garden),
            Some(Control::Photos) => Some(Action::Photos),
            Some(Control::Map) => Some(Action::Map),
            _ => None,
        })
    {
        clicks.push((Screen::Closed, action));
    }
    let controls = world
        .query::<(Entity, &MenuButton)>()
        .iter(world)
        .map(|(entity, button)| (entity.to_bits(), button.screen, button.action))
        .collect::<Vec<_>>();
    let focused = world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .next()
        .is_none_or(|window| window.focused);
    world.resource_scope(|world, mut state: Mut<MenuState>| {
        let mut action = None;
        let mut volume = None;
        let screen_before = state.screen;
        if let Some(messages) = world.get_resource::<bevy::ecs::message::Messages<ActionRequest>>()
        {
            // Drain the whole batch even when blocked. Only controls on the
            // page visible before this batch can activate, never the next page.
            for request in state.accessible_reader.read(messages) {
                if focused
                    && !conversation_open
                    && screen_before == Screen::Settings
                    && matches!(
                        request.0.action,
                        AccessibleAction::Increment | AccessibleAction::Decrement
                    )
                {
                    volume = controls.iter().find_map(|(entity, screen, action)| {
                        if *entity != request.0.target.0 || *screen != screen_before {
                            return None;
                        }
                        let Action::Sanctuary(sanctuary::Control::Volume(bus)) = *action else {
                            return None;
                        };
                        Some((
                            bus,
                            if request.0.action == AccessibleAction::Increment {
                                0.05
                            } else {
                                -0.05
                            },
                        ))
                    });
                }
                if focused
                    && !conversation_open
                    && request.0.action == AccessibleAction::Click
                    && action.is_none()
                {
                    action = controls.iter().find_map(|(entity, screen, action)| {
                        (*entity == request.0.target.0 && *screen == screen_before)
                            .then_some(*action)
                    });
                }
            }
        }
        state.accessible_action = action;
        state.accessible_volume = volume;
    });
    let paused = {
        #[cfg(feature = "gpu-runtime")]
        if let Some(schedule) = world.get_resource::<ProductionGpuBrainTickScheduleResource>() {
            schedule.is_paused()
        } else {
            world
                .resource::<Fvr05ProductionUxStateResource>()
                .settings
                .paused
        }
        #[cfg(not(feature = "gpu-runtime"))]
        {
            world
                .resource::<Fvr05ProductionUxStateResource>()
                .settings
                .paused
        }
    };
    let cursor = world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .next()
        .and_then(Window::physical_cursor_position);
    let confirm_hit = cursor.is_some_and(|cursor| {
        world
            .query::<(&MenuButton, &ComputedNode, &bevy::ui::UiGlobalTransform)>()
            .iter(world)
            .any(|(button, node, transform)| {
                button.screen == Screen::ConfirmLoad
                    && button.action == Action::ConfirmLoad
                    && node.contains_point(*transform, cursor)
            })
    });
    let mut outcome = world.resource_scope(|world, mut state: Mut<MenuState>| {
        // Drain the whole batch so a second key cannot become later consent.
        let mut fresh_enter = false;
        if let Some(messages) = world.get_resource::<bevy::ecs::message::Messages<KeyboardInput>>()
        {
            for message in state.key_reader.read(messages) {
                fresh_enter |= matches!(message.key_code, KeyCode::Enter | KeyCode::NumpadEnter)
                    && keyboard.just_pressed(message.key_code)
                    && message.state == ButtonState::Pressed
                    && !message.repeat;
            }
        }
        state.input(
            &keyboard,
            left_down,
            left_pressed,
            fresh_enter,
            cursor,
            confirm_hit,
            &clicks,
            paused,
            conversation_open,
            availability,
        )
    });
    garden_survey::handle(world, &mut outcome, focused);
    island_map::handle(world, &mut outcome, focused, left_pressed, cursor);
    if world.contains_resource::<sanctuary::Shelf>() {
        sanctuary::handle(world, before, &keyboard, &mut outcome, availability);
    }
    #[cfg(feature = "gpu-runtime")]
    if before != world.resource::<MenuState>().screen
        && matches!(
            world.resource::<MenuState>().screen,
            Screen::Map | Screen::Photos
        )
        && world.contains_resource::<bevy::ecs::message::Messages<spatial_audio::Cue>>()
    {
        world.write_message(spatial_audio::Cue::interface(spatial_audio::Sound::Paper));
    }
    let InputOutcome {
        opening,
        resume,
        load_error,
    } = outcome;
    if let Some(error) = load_error {
        let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
        ux.last_error = Some(error.into());
        ux.last_action = "Load unavailable".into();
    }
    #[cfg(feature = "gpu-runtime")]
    if world.resource::<MenuState>().load_phase != LoadPhase::Queued {
        if let Some(mut request) = world.get_resource_mut::<ProductionRuntimeLoadRequest>() {
            request.take();
        }
    }
    if opening {
        world
            .resource_mut::<Fvr05ProductionUxStateResource>()
            .pending_food_move = None;
        god_hand::cancel_for_menu(world);
    }
    let modal = world.resource::<MenuState>().screen != Screen::Closed;
    #[cfg(feature = "gpu-runtime")]
    if let Some(mut schedule) = world.get_resource_mut::<ProductionGpuBrainTickScheduleResource>() {
        if modal {
            schedule.pause_for_menu();
        } else if resume == Some(true) && schedule.is_paused() {
            schedule.toggle_playback();
        }
    }
    if modal || resume.is_some() {
        world
            .resource_mut::<Fvr05ProductionUxStateResource>()
            .settings
            .paused = modal || resume == Some(false);
    }
    if world.resource::<MenuState>().captured || world.resource::<MenuState>().conversation_capture
    {
        if let Some(mut wheel) =
            world.get_resource_mut::<bevy::ecs::message::Messages<bevy::input::mouse::MouseWheel>>()
        {
            wheel.clear();
        }
    }
}

pub(super) fn save(
    ux: &mut Fvr05ProductionUxStateResource,
    #[cfg(feature = "gpu-runtime")] runtime: Option<&mut crate::GpuLiveBrainRuntime>,
) {
    // Never mask a settings-write failure with a later success, or present a source
    // snapshot as an authoritative save when the live GPU runtime is absent.
    ux.persist_ui_settings();
    if ux.last_error.is_some() {
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(runtime) = runtime {
        ux.write_gpu_runtime_save(false, runtime);
    } else {
        ux.last_error = Some("GPU runtime unavailable; save was not queued".into());
        ux.last_action = "Save failed".into();
    }
    #[cfg(not(feature = "gpu-runtime"))]
    ux.write_runtime_save(false);
}

pub(super) fn speed(
    mode: crate::ProductionRunMode,
    ux: &mut Fvr05ProductionUxStateResource,
    #[cfg(feature = "gpu-runtime")] schedule: Option<&mut ProductionGpuBrainTickScheduleResource>,
    record_performance: bool,
    modal: bool,
) {
    if mode == crate::ProductionRunMode::HeadlessMaxSpeed && record_performance {
        ux.last_error =
            Some("Finish graphical performance recording before entering headless mode".into());
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(schedule) = schedule {
        schedule.set_run_mode(mode);
        if mode == crate::ProductionRunMode::HeadlessMaxSpeed && !modal && schedule.is_paused() {
            schedule.toggle_playback();
        }
        ux.settings.paused = schedule.is_paused();
        ux.settings.run_mode = Some(mode);
        ux.last_error = None;
        ux.last_action = format!("Simulation: {}", mode.label());
    } else {
        ux.last_error = Some("Playback requires the GPU runtime".into());
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        let _ = modal;
        ux.last_error = Some("Playback requires the GPU runtime".into());
    }
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn queue_load(
    state: &mut MenuState,
    ux: &mut Fvr05ProductionUxStateResource,
    request: &mut ProductionRuntimeLoadRequest,
    runtime: Option<&crate::GpuLiveBrainRuntime>,
) {
    let availability = runtime_load_availability(runtime);
    if !state.queue_confirmed_load(availability) {
        if let Some(error) = availability.error() {
            ux.last_error = Some(error.into());
            ux.last_action = "Load unavailable".into();
        }
    } else if request.queue() {
        ux.last_error = None;
        ux.last_action = "Queued authoritative production runtime load".into();
    }
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn begin_quit(
    state: &mut MenuState,
    ux: &mut Fvr05ProductionUxStateResource,
    runtime: Option<&mut crate::GpuLiveBrainRuntime>,
) {
    if state.quit.is_some() {
        return;
    }
    let Some(runtime) = runtime else {
        ux.last_error = Some("GPU runtime unavailable; quit save was not queued".into());
        return;
    };
    let tick = runtime.world().tick();
    let destination = PathBuf::from(&ux.settings.runtime_save_path);
    save(ux, Some(runtime));
    if ux.last_error.is_none() {
        state.quit = Some(QuitCheckpoint {
            destination,
            tick,
            started: std::time::Instant::now(),
        });
    }
}

#[cfg(feature = "gpu-runtime")]
fn poll_quit(world: &mut World) {
    let Some(quit) = world.resource::<MenuState>().quit.as_ref() else {
        return;
    };
    let destination = quit.destination.clone();
    let tick = quit.tick;
    let timed_out = quit.started.elapsed() >= std::time::Duration::from_secs(60);
    let result = (|| -> Result<bool, String> {
        let mut runtime = world
            .get_non_send_resource_mut::<ProductionGpuBrainRuntimeResource>()
            .ok_or("GPU runtime unavailable during quit")?;
        runtime
            .runtime
            .poll_persistence_for_shutdown()
            .map_err(|error| error.to_string())?;
        if runtime.runtime.persistence_failed_for_shutdown() {
            return Err(runtime.runtime.persistence_shutdown_diagnostics());
        }
        if let crate::GpuManualCheckpointStatus::Failed { message, .. } =
            runtime.runtime.manual_checkpoint_status()
        {
            return Err(message.clone());
        }
        if quit_checkpoint_complete(
            runtime.runtime.manual_checkpoint_status(),
            &destination,
            tick,
            runtime.runtime.persistence_idle_for_shutdown(),
            runtime.runtime.persistence_failed_for_shutdown(),
        ) {
            return Ok(true);
        }
        if timed_out {
            return Err(format!(
                "Quit checkpoint timed out: {}",
                runtime.runtime.persistence_shutdown_diagnostics()
            ));
        }
        Ok(false)
    })();
    match result {
        Ok(true) => {
            world.write_message(AppExit::Success);
        }
        Ok(false) => {}
        Err(message) => {
            world.resource_mut::<MenuState>().quit = None;
            let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
            ux.last_error = Some(message);
            ux.last_action = "Quit save failed; window remains open".into();
        }
    }
}

#[cfg(feature = "gpu-runtime")]
fn quit_checkpoint_complete(
    status: &crate::GpuManualCheckpointStatus,
    destination: &std::path::Path,
    tick: alife_core::Tick,
    idle: bool,
    failed: bool,
) -> bool {
    idle && !failed
        && matches!(status, crate::GpuManualCheckpointStatus::Complete { destination: saved, checkpoint_tick } if saved == destination && *checkpoint_tick >= tick)
}

const FOCUSED_FILL: Color = Color::srgb_u8(244, 206, 147);
const HOVER_FILL: Color = Color::srgb_u8(237, 226, 204);
const RESTING_FILL: Color = Color::srgb_u8(243, 233, 215);

fn button_color(interaction: Interaction, selected: bool) -> Color {
    match (selected, interaction) {
        (true, _) => FOCUSED_FILL,
        (false, Interaction::Hovered | Interaction::Pressed) => HOVER_FILL,
        (false, Interaction::None) => RESTING_FILL,
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Bevy injects independent UI queries."
)]
fn sync_ui(
    state: Res<MenuState>,
    ux: Res<Fvr05ProductionUxStateResource>,
    mut roots: Query<(&MenuRoot, &mut Node)>,
    mut buttons: Query<(
        &MenuButton,
        &Interaction,
        &mut BackgroundColor,
        &mut BorderColor,
        Option<&sanctuary::SettingSelected>,
    )>,
    glyphs: Res<MenuGlyphs>,
    shelf: Option<Res<field_camera::Shelf>>,
    survey: Option<Res<garden_survey::Survey>>,
    mut statuses: Query<(&mut ImageNode, &mut Visibility), (With<Status>, Without<SelectionLamp>)>,
    mut lamps: Query<(&SelectionLamp, &mut Visibility)>,
    mut accessibility: Query<
        (
            Option<&MenuPanel>,
            Option<&MenuButton>,
            Option<&garden_survey::Relief>,
            &mut AccessibilityNode,
        ),
        Or<(
            With<MenuPanel>,
            With<MenuButton>,
            With<garden_survey::Relief>,
        )>,
    >,
) {
    let available = |action| {
        shelf.as_ref().is_none_or(|s| s.available(action))
            && survey.as_ref().is_none_or(|s| s.available(action))
    };
    for (panel, button, relief, mut node) in &mut accessibility {
        let screen = button
            .map(|button| button.screen)
            .or_else(|| panel.map(|panel| panel.0))
            .or_else(|| relief.map(|_| Screen::Garden));
        if screen == Some(state.screen) {
            node.clear_hidden();
        } else {
            node.set_hidden();
        }
        if let Some(button) = button {
            if state.busy()
                || state.conversation_capture
                || state.release_gate
                || !available(button.action)
            {
                node.set_disabled();
            } else {
                node.clear_disabled();
            }
            let active = match button.action {
                Action::OneX => Some(ux.settings.playback_mode() == crate::ProductionRunMode::OneX),
                Action::TwoX => Some(ux.settings.playback_mode() == crate::ProductionRunMode::TwoX),
                Action::FourX => {
                    Some(ux.settings.playback_mode() == crate::ProductionRunMode::FourX)
                }
                Action::Max => {
                    Some(ux.settings.playback_mode() == crate::ProductionRunMode::MaxSpeed)
                }
                Action::Focus => Some(ux.settings.pause_on_focus_loss),
                _ => None,
            };
            if let Some(active) = active {
                node.set_toggled(if active {
                    accesskit::Toggled::True
                } else {
                    accesskit::Toggled::False
                });
            }
        }
    }
    for (root, mut node) in &mut roots {
        let display = if root.0 == state.screen {
            Display::Flex
        } else {
            Display::None
        };
        if node.display != display {
            node.display = display;
        }
    }
    for (button, interaction, mut background, mut border, setting) in &mut buttons {
        if button.screen == Screen::Map {
            continue;
        }
        let selected = button.screen == state.screen
            && button.index == state.selected
            && state.screen != Screen::Closed;
        let color = if let Some(setting) = setting {
            *border = BorderColor::all(if selected || ux.settings.preferences.high_contrast {
                paper::INK
            } else {
                paper::STONE
            });
            let active = if button.action == Action::Focus {
                ux.settings.pause_on_focus_loss
            } else {
                setting.0
            };
            if active {
                Color::srgb_u8(215, 227, 198)
            } else {
                button_color(*interaction, false)
            }
        } else if available(button.action) {
            button_color(*interaction, selected)
        } else {
            RESTING_FILL
        };
        if background.0 != color {
            background.0 = color;
        }
    }
    for (lamp, mut visibility) in &mut lamps {
        let active = (lamp.0 == Action::OneX
            && ux.settings.playback_mode() == crate::ProductionRunMode::OneX)
            || lamp.0 == Action::TwoX
                && ux.settings.playback_mode() == crate::ProductionRunMode::TwoX
            || lamp.0 == Action::FourX
                && ux.settings.playback_mode() == crate::ProductionRunMode::FourX
            || (lamp.0 == Action::Max
                && ux.settings.playback_mode() == crate::ProductionRunMode::MaxSpeed)
            || (lamp.0 == Action::Focus && ux.settings.pause_on_focus_loss);
        let desired = if active {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if *visibility != desired {
            *visibility = desired;
        }
    }
    let status = if ux.last_error.is_some() {
        "Failed"
    } else if matches!(state.load_phase, LoadPhase::Queued | LoadPhase::Applying) {
        "Loading"
    } else if state.busy() || ux.last_action.starts_with("Queued exact") {
        "Saving"
    } else if ux.last_action.starts_with("Saved exact")
        || ux.last_action.starts_with("Saved production")
    {
        "Saved"
    } else if ux.last_action.starts_with("Queued authoritative") {
        "Loading"
    } else if ux.last_action.starts_with("Loaded authoritative") {
        "Loaded"
    } else {
        ""
    };
    for (mut glyph, mut visibility) in &mut statuses {
        *visibility = if status.is_empty() {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        };
        glyph.image = match status {
            "Failed" => &glyphs.warning,
            "Saved" | "Loaded" => &glyphs.saved,
            _ => &glyphs.pending,
        }
        .clone();
    }
}

fn apply_layout(world: &mut World, size: Vec2) {
    let bottom = 0.;
    let mut nodes = world.query::<(
        &mut Node,
        Option<&MenuRoot>,
        Option<&MenuPanel>,
        Option<&MenuButton>,
    )>();
    for (mut node, root, panel, button) in nodes.iter_mut(world) {
        if root.is_some_and(|root| root.0 != Screen::Closed) {
            if node.padding.bottom != Val::Px(bottom) {
                node.padding.bottom = Val::Px(bottom);
            }
        } else if let Some(panel) = panel {
            if matches!(
                panel.0,
                Screen::Worlds | Screen::NewWorld | Screen::Settings | Screen::ConfirmDelete
            ) {
                let padding = UiRect::all(Val::Px(if size.y < 300. { 7. } else { 21. }));
                let row_gap = Val::Px(if size.y < 300. { 6. } else { 14. });
                if node.padding != padding {
                    node.padding = padding;
                }
                if node.row_gap != row_gap {
                    node.row_gap = row_gap;
                }
                continue;
            }
            if panel.0.illustrated() {
                node.width = Val::Px(
                    (size.x - 24.)
                        .min((size.y - 154.).max(70.) * 16. / 9. + 36.)
                        .clamp(
                            if panel.0 == Screen::Garden {
                                270.
                            } else {
                                236.
                            },
                            640.,
                        ),
                );
                node.flex_direction = FlexDirection::Row;
                node.flex_wrap = FlexWrap::Wrap;
                node.justify_content = JustifyContent::Center;
                node.column_gap = Val::Px(6.);
                continue;
            }
            let wide = panel.0 == Screen::Main;
            if wide {
                let padding = UiRect::all(Val::Px(if size.y < 300. { 3. } else { 14. }));
                let row_gap = Val::Px(if size.y < 300. { 2. } else { 10. });
                if node.padding != padding {
                    node.padding = padding;
                }
                if node.row_gap != row_gap {
                    node.row_gap = row_gap;
                }
            }
            let width: f32 = if wide {
                344.
            } else if panel.0 == Screen::Map {
                (size.y - 105.).clamp(185., 870.)
            } else {
                256.
            };
            let width = width.min((size.x - 24.).max(188.));
            let direction = if wide {
                FlexDirection::Row
            } else {
                FlexDirection::Column
            };
            let wrap = if wide {
                FlexWrap::Wrap
            } else {
                FlexWrap::NoWrap
            };
            if node.width != Val::Px(width) {
                node.width = Val::Px(width);
            }
            if node.flex_direction != direction {
                node.flex_direction = direction;
            }
            if node.flex_wrap != wrap {
                node.flex_wrap = wrap;
            }
            if node.column_gap != Val::Px(10.0) {
                node.column_gap = Val::Px(10.0);
            }
        } else if let Some(button) = button {
            if matches!(
                button.screen,
                Screen::Worlds | Screen::NewWorld | Screen::Settings | Screen::ConfirmDelete
            ) {
                if !matches!(
                    button.action,
                    Action::Sanctuary(sanctuary::Control::Volume(_))
                ) {
                    let height = Val::Px(if size.y < 300. { 29. } else { 36. });
                    if node.height != height {
                        node.height = height;
                    }
                }
                continue;
            }
            if matches!(button.screen, Screen::Closed | Screen::Map) {
                continue;
            }
            if button.screen.illustrated() {
                node.width = Val::Px(42.);
                node.height = Val::Px(36.);
                continue;
            }
            node.height = Val::Px(if size.y < 300. { 32. } else { 46. });
            let width = if button.screen == Screen::Main {
                ((size.x - 24.).clamp(188., 344.) - 42.) * 0.5
            } else {
                216.
            };
            if node.width != Val::Px(width) {
                node.width = Val::Px(width);
            }
        }
    }
}

fn adapt_layout(world: &mut World) {
    let size = world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .next()
        .map_or(Vec2::new(1280.0, 720.0), |window| {
            Vec2::new(window.width(), window.height())
        });
    apply_layout(world, size);
}

#[cfg(test)]
#[path = "menu_load_tests.rs"]
mod load_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pointer_hover_keeps_a_distinct_fill_from_keyboard_focus() {
        assert_eq!(button_color(Interaction::None, true), FOCUSED_FILL);
        assert_eq!(button_color(Interaction::Hovered, true), FOCUSED_FILL);
        assert_eq!(button_color(Interaction::Hovered, false), HOVER_FILL);
        assert_eq!(button_color(Interaction::Pressed, false), HOVER_FILL);
        assert_ne!(FOCUSED_FILL, HOVER_FILL);
        assert_ne!(RESTING_FILL, HOVER_FILL);
    }

    #[test]
    fn either_speech_enter_captures_the_opening_frame_before_world_input() {
        for code in [KeyCode::Enter, KeyCode::NumpadEnter] {
            let mut state = MenuState::default();
            let mut keyboard = ButtonInput::default();
            keyboard.press(code);
            let outcome = state.input(
                &keyboard,
                false,
                false,
                true,
                None,
                false,
                &[],
                false,
                false,
                LoadAvailability::Unavailable,
            );
            assert!(outcome.opening);
            assert!(is_captured(&state));
            assert_eq!(state.screen, Screen::Closed);
            assert!(state.pending.is_none());
        }
    }
    #[test]
    fn escape_restores_only_menu_owned_pause_and_back_stays_modal() {
        for paused in [false, true] {
            let mut state = MenuState::default();
            state.open(paused);
            state.open(!paused);
            state.screen = Screen::Speed;
            state.back();
            assert_eq!(state.screen, Screen::Main);
            assert!(state.captured);
            assert_eq!(state.close(false), !paused);
            assert!(state.release_gate);
            assert!(state.captured);
        }
    }
    #[test]
    fn play_is_explicit_resume_and_discards_pending_menu_action() {
        let mut state = MenuState::default();
        state.open(true);
        state.pending = Some(Action::Save);
        assert!(state.close(true));
        assert_eq!(state.pending, None);
        assert_eq!(state.screen, Screen::Closed);
    }
    #[test]
    fn menu_ui_has_real_buttons_and_main_labels() {
        let mut world = World::new();
        spawn_ui(&mut world);
        let mut query = world.query::<(&MenuButton, &Node, &Children)>();
        let rows = query
            .iter(&world)
            .filter(|(button, _, _)| button.screen == Screen::Main)
            .map(|(button, node, children)| {
                assert_eq!(node.height, Val::Px(46.0));
                let label = children
                    .iter()
                    .find_map(|entity| world.get::<Text>(entity))
                    .unwrap();
                (button.index, label.0.clone())
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(
            rows.values().cloned().collect::<Vec<_>>(),
            MAIN.iter()
                .map(|(_, label)| label.to_string())
                .collect::<Vec<_>>()
        );
    }
    #[test]
    fn focus_loss_pause_is_not_owned_by_menu() {
        let mut state = MenuState::default();
        state.open(false);
        state.note_external_pause();
        assert!(!state.close(false));
    }
    #[test]
    fn input_gate_covers_modal_and_the_dismissal_frame() {
        let mut app = App::new();
        app.init_resource::<MenuState>();
        app.add_systems(
            Update,
            (|mut calls: ResMut<Calls>| {
                calls.0 += 1;
            })
            .run_if(world_input_allowed),
        );
        app.init_resource::<Calls>();
        app.update();
        assert_eq!(app.world().resource::<Calls>().0, 1);
        app.world_mut().resource_mut::<MenuState>().open(false);
        app.update();
        app.world_mut().resource_mut::<MenuState>().close(true);
        app.update();
        assert_eq!(app.world().resource::<Calls>().0, 1);
        app.world_mut().resource_mut::<MenuState>().captured = false;
        app.update();
        assert_eq!(app.world().resource::<Calls>().0, 2);
        app.world_mut()
            .resource_mut::<MenuState>()
            .conversation_capture = true;
        app.update();
        assert_eq!(app.world().resource::<Calls>().0, 2);
    }
    #[derive(Resource, Default)]
    struct Calls(usize);
    #[test]
    fn held_button_is_not_a_second_click_and_hidden_page_is_not_a_target() {
        let mut world = World::new();
        spawn_ui(&mut world);
        let button = world
            .query::<(Entity, &MenuButton)>()
            .iter(&world)
            .find(|(_, b)| b.screen == Screen::Main && b.action == Action::Save)
            .unwrap()
            .0;
        world.clear_trackers();
        world.entity_mut(button).insert(Interaction::Pressed);
        let clicked = |world: &mut World, screen| {
            world
                .query::<(&MenuButton, Ref<Interaction>)>()
                .iter(world)
                .filter(|(b, i)| {
                    b.screen == screen && i.is_changed() && **i == Interaction::Pressed
                })
                .count()
        };
        assert_eq!(clicked(&mut world, Screen::Main), 1);
        assert_eq!(clicked(&mut world, Screen::Speed), 0);
        world.clear_trackers();
        assert_eq!(clicked(&mut world, Screen::Main), 0);
    }
    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn loaded_pause_replaces_previous_world_pause_ownership() {
        for saved in [false, true] {
            let mut state = MenuState::default();
            state.open(!saved);
            state.note_loaded_pause(saved);
            assert_eq!(state.close(false), !saved);
            let mut state = MenuState::default();
            state.open(false);
            state.note_external_pause();
            state.note_loaded_pause(false);
            assert!(!state.close(false));
        }
    }
    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn quit_requires_exact_destination_current_tick_and_idle_without_failure() {
        let path = PathBuf::from("checkpoint.json");
        let tick = alife_core::Tick(7);
        let complete = crate::GpuManualCheckpointStatus::Complete {
            destination: path.clone(),
            checkpoint_tick: tick,
        };
        assert!(quit_checkpoint_complete(
            &complete, &path, tick, true, false
        ));
        assert!(!quit_checkpoint_complete(
            &complete, &path, tick, false, false
        ));
        assert!(!quit_checkpoint_complete(
            &complete, &path, tick, true, true
        ));
        assert!(!quit_checkpoint_complete(
            &complete,
            std::path::Path::new("other.json"),
            tick,
            true,
            false
        ));
        assert!(!quit_checkpoint_complete(
            &complete,
            &path,
            alife_core::Tick(8),
            true,
            false
        ));
        assert!(!quit_checkpoint_complete(
            &crate::GpuManualCheckpointStatus::Idle,
            &path,
            tick,
            true,
            false
        ));
        assert!(!quit_checkpoint_complete(
            &crate::GpuManualCheckpointStatus::Queued {
                destination: path.clone(),
                checkpoint_tick: tick,
            },
            &path,
            tick,
            true,
            false
        ));
        assert!(!quit_checkpoint_complete(
            &crate::GpuManualCheckpointStatus::Failed {
                destination: path.clone(),
                message: "disk".into()
            },
            &path,
            tick,
            true,
            false
        ));
    }
    #[test]
    fn bevy_cpu_layout_keeps_all_button_hit_bounds_inside_supported_viewports() {
        use bevy::app::{HierarchyPropagatePlugin, PostUpdate, PropagateSet};
        use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
        use bevy::ui::update::propagate_ui_target_cameras;
        use bevy::ui::{
            ui_layout_system, ui_surface::UiSurface, ComputedUiRenderTargetInfo,
            ComputedUiTargetCamera, UiGlobalTransform, UiScale,
        };
        let mut receipts = Vec::new();
        for size in [
            Vec2::new(1280.0, 720.0),
            Vec2::new(640.0, 360.0),
            Vec2::new(320.0, 480.0),
            Vec2::new(320.0, 240.0),
        ] {
            for screen in [
                Screen::Main,
                Screen::Speed,
                Screen::Settings,
                Screen::ConfirmLoad,
                Screen::Photos,
                Screen::Garden,
            ] {
                let mut app = App::new();
                app.add_plugins(HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(
                    PostUpdate,
                ));
                app.add_plugins(HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(
                    PostUpdate,
                ));
                app.init_resource::<UiScale>()
                    .init_resource::<UiSurface>()
                    .init_resource::<bevy::text::TextPipeline>()
                    .init_resource::<bevy::text::CosmicFontSystem>()
                    .init_resource::<bevy::text::SwashCache>();
                app.add_systems(
                    PostUpdate,
                    (ApplyDeferred, propagate_ui_target_cameras, ui_layout_system).chain(),
                );
                app.configure_sets(
                    PostUpdate,
                    PropagateSet::<ComputedUiTargetCamera>::default()
                        .after(propagate_ui_target_cameras)
                        .before(ui_layout_system),
                );
                app.configure_sets(
                    PostUpdate,
                    PropagateSet::<ComputedUiRenderTargetInfo>::default()
                        .after(propagate_ui_target_cameras)
                        .before(ui_layout_system),
                );
                app.world_mut().spawn((
                    Camera2d,
                    Camera {
                        computed: ComputedCameraValues {
                            target_info: Some(RenderTargetInfo {
                                physical_size: size.as_uvec2(),
                                scale_factor: 1.0,
                            }),
                            ..default()
                        },
                        viewport: Some(Viewport {
                            physical_size: size.as_uvec2(),
                            ..default()
                        }),
                        ..default()
                    },
                ));
                spawn_ui(app.world_mut());
                if screen == Screen::Settings {
                    app.insert_resource(MenuState {
                        screen,
                        ..default()
                    })
                    .insert_resource(load_tests::ux())
                    .init_resource::<sanctuary::Shelf>();
                    sanctuary::prepare(app.world_mut());
                }
                apply_layout(app.world_mut(), size);
                for (root, mut node) in app
                    .world_mut()
                    .query::<(&MenuRoot, &mut Node)>()
                    .iter_mut(app.world_mut())
                {
                    node.display = if root.0 == screen {
                        Display::Flex
                    } else {
                        Display::None
                    };
                }
                app.update();
                app.update();
                let world = app.world_mut();
                let rows=world.query::<(&MenuButton,&ComputedNode,&UiGlobalTransform)>().iter(world)
                    .filter(|(button,_,_)|button.screen==screen).map(|(button,node,transform)| {
                        let center=transform.affine().translation; let half=node.size()*0.5;
                        let min=center-half;let max=center+half;
                        let (min_w,target_h) = if screen == Screen::Settings {
                            (58., if size.y < 300. { 29. } else { 36. })
                        } else if screen.illustrated() {
                            (42.,36.)
                        } else if size.y < 300. {
                            (110.,32.)
                        } else {
                            (110.,46.)
                        };
                        assert!(node.size().x>=min_w && node.size().y==target_h,"{:?} invalid target {:?}",screen,node.size());
                        assert!(min.x>=0.0 && min.y>=0.0 && max.x<=size.x && max.y<=size.y,"{:?} {:?} outside {:?}: {:?} {:?}",screen,button.action,size,min,max);
                        assert!(node.contains_point(*transform,center));
                        assert!(!node.contains_point(*transform,max+Vec2::splat(1.0)));
                        serde_json::json!({"action":format!("{:?}",button.action),"min":[min.x,min.y],"max":[max.x,max.y],"center_hit":true})
                    }).collect::<Vec<_>>();
                if screen == Screen::ConfirmLoad {
                    let (node, transform) = world
                        .query_filtered::<(&ComputedNode, &UiGlobalTransform), With<LoadWarning>>()
                        .single(world)
                        .unwrap();
                    let center = transform.affine().translation;
                    let half = node.size() * 0.5;
                    assert_eq!(node.size(), Vec2::splat(36.0));
                    assert!(
                        center.x - half.x >= 0.0
                            && center.y - half.y >= 0.0
                            && center.x + half.x <= size.x
                            && center.y + half.y <= size.y
                    );
                }
                assert_eq!(
                    rows.len(),
                    match screen {
                        Screen::Main => MAIN.len(),
                        Screen::Photos => PHOTOS.len(),
                        Screen::Garden => GARDEN.len(),
                        Screen::Speed => SPEED.len(),
                        Screen::Map => MAP.len(),
                        Screen::Settings => 8,
                        Screen::ConfirmLoad => 2,
                        Screen::Closed
                        | Screen::Worlds
                        | Screen::NewWorld
                        | Screen::ConfirmDelete => 0,
                    }
                );
                receipts.push(serde_json::json!({"viewport":[size.x,size.y],"screen":format!("{:?}",screen),"buttons":rows}));
            }
        }
        for screens in receipts.as_chunks::<6>().0 {
            let load = |screen: usize, action: &str| {
                screens[screen]["buttons"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|row| row["action"] == action)
                    .unwrap()
            };
            let old = load(0, "Load");
            let confirm = load(3, "ConfirmLoad");
            let separated = (0..2).any(|axis| {
                old["max"][axis].as_f64().unwrap() <= confirm["min"][axis].as_f64().unwrap()
                    || confirm["max"][axis].as_f64().unwrap() <= old["min"][axis].as_f64().unwrap()
            });
            assert!(
                separated,
                "Load and confirm hit targets overlap: {:?}",
                screens[0]["viewport"]
            );
        }
        if let Ok(path) = std::env::var("ALIFE_MENU_CPU_HIT_BOUNDS") {
            fs::write(path, serde_json::to_vec_pretty(&receipts).unwrap()).unwrap();
        }
    }

    #[test]
    fn export_actual_menu_nodes_for_cpu_visual_fixture() {
        let Ok(path) = std::env::var("ALIFE_MENU_CPU_FIXTURE") else {
            return;
        };
        let mut world = World::new();
        spawn_ui(&mut world);
        fn px(v: Val) -> f32 {
            if let Val::Px(v) = v {
                v
            } else {
                panic!("fixture dimension must be px")
            }
        }
        fn color(c: Color) -> [f32; 4] {
            let c = c.to_srgba();
            [c.red, c.green, c.blue, c.alpha]
        }
        // Controlled fixture: first row focused, 1x selected, Autopause on.
        let mut buttons = world.query::<(&MenuButton, &mut BackgroundColor)>();
        for (button, mut color) in buttons.iter_mut(&mut world) {
            color.0 = button_color(Interaction::None, button.index == 0);
        }
        let mut fixtures = Vec::new();
        for size in [
            Vec2::new(1280.0, 720.0),
            Vec2::new(640.0, 360.0),
            Vec2::new(320.0, 480.0),
            Vec2::new(320.0, 240.0),
        ] {
            apply_layout(&mut world, size);
            for status_value in ["", "Failed"] {
                let panels = world.query::<(&MenuRoot, &Children)>().iter(&world)
            .filter(|(root, _)| root.0 != Screen::Closed).map(|(root, children)| {
                let panel = children[0]; let node = world.get::<Node>(panel).unwrap();
                let background = world.get::<BackgroundColor>(panel).unwrap(); let border = world.get::<BorderColor>(panel).unwrap();
                let rows = world.get::<Children>(panel).unwrap().iter().filter_map(|entity| {
                    let button = world.get::<MenuButton>(entity)?; let node = world.get::<Node>(entity)?;
                    let child = world.get::<Children>(entity)?.iter().find(|&child| world.get::<Text>(child).is_some());
                    let text = child.and_then(|id| world.get::<Text>(id));
                    Some(serde_json::json!({"index":button.index,"focused":button.index==0,"label":text.map(|t|t.0.as_str()).unwrap_or(""),"action":format!("{:?}",button.action),
                        "width":px(node.width),"height":px(node.height),"radius":px(node.border_radius.top_left),
                        "border":px(node.border.top),"background":color(world.get::<BackgroundColor>(entity).unwrap().0),
                        "top":color(world.get::<BorderColor>(entity).unwrap().top),"bottom":color(world.get::<BorderColor>(entity).unwrap().bottom),
                        "state":if button.action == Action::Focus {Some("On")} else {None},"active":button.action == Action::OneX,
                        "font_size":child.and_then(|id|world.get::<TextFont>(id)).map(|v|v.font_size).unwrap_or(0.0),"text_color":color(child.and_then(|id|world.get::<TextColor>(id)).map(|v|v.0).unwrap_or(Color::WHITE))}))
                }).collect::<Vec<_>>();
                serde_json::json!({"screen":format!("{:?}",root.0),"status":status_value,"status_font_size":16.0,"viewport":[size.x,size.y],"modal_background":color(world.get::<BackgroundColor>(world.get::<ChildOf>(panel).unwrap().parent()).unwrap().0),"root_bottom_padding":px(world.get::<Node>(world.get::<ChildOf>(panel).unwrap().parent()).unwrap().padding.bottom),"columns":if node.flex_direction == FlexDirection::Row {2} else {1},"width":px(node.width),"padding":px(node.padding.top),
                    "border":px(node.border.top),"radius":px(node.border_radius.top_left),"gap":px(node.row_gap),
                    "background":color(background.0),"top":color(border.top),"bottom":color(border.bottom),"rows":rows})
            }).collect::<Vec<_>>();
                assert_eq!(panels.len(), 7);
                fixtures.extend(panels);
            }
        }
        fs::write(path, serde_json::to_vec_pretty(&fixtures).unwrap()).unwrap();
    }
}
