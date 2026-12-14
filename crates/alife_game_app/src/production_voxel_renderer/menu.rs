//! A small modal player menu. Debug rails remain separate; world truth stays in runtime.
mod field_camera;
mod garden_survey;
pub(super) mod island_map;
pub(super) mod sanctuary;
pub(super) mod settings_ui;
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
    QuitFailed,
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
    DiscardAndQuit,
    Photos,
    Garden,
    Map,
    MapFilter(island_map::Filter),
    MapPin(island_map::Pin),
    MapCursor,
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

impl Action {
    fn requires_pointer_confirmation(self) -> bool {
        matches!(
            self,
            Self::ConfirmLoad | Self::DiscardAndQuit | Self::Sanctuary(sanctuary::Control::Remove)
        )
    }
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
    fn confirmation(self) -> bool {
        matches!(
            self,
            Self::ConfirmLoad | Self::QuitFailed | Self::ConfirmDelete
        )
    }

    fn cancels(self, action: Action) -> bool {
        matches!(
            (self, action),
            (Self::ConfirmLoad, Action::CancelLoad)
                | (Self::QuitFailed | Self::ConfirmDelete, Action::Back)
        )
    }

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
const MAP: [(Action, &str); 5] = [
    (
        Action::MapFilter(island_map::Filter::Creatures),
        "Creatures",
    ),
    (Action::MapFilter(island_map::Filter::Gardens), "Gardens"),
    (Action::MapFilter(island_map::Filter::Shelters), "Shelters"),
    (Action::MapFilter(island_map::Filter::Places), "Places"),
    (Action::Back, "Close"),
];
const CONFIRM_LOAD: [(Action, &str); 2] = [
    (Action::CancelLoad, "Cancel"),
    (Action::ConfirmLoad, "Load"),
];
const LOAD_WARNING: &str = "Load replaces this world.\nUnsaved changes are lost.";
const QUIT_WARNING: &str =
    "Couldn’t save your world.\nQuitting now will lose changes since your last save.";
const QUIT_FAILED: [(Action, &str); 3] = [
    (Action::Back, "Stay in game"),
    (Action::Quit, "Retry save and quit"),
    (Action::DiscardAndQuit, "Quit without saving"),
];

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
    discard_and_quit: bool,
    resume: Option<bool>,
    load_error: Option<&'static str>,
}

#[derive(Default, Resource)]
pub(crate) struct MenuState {
    screen: Screen,
    pub(super) deferred_shortcut: Option<Action>,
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
    delete_origin: Screen,
    pointer_confirm_armed: bool,
    nav_stick_held: bool,
    key_reader: MessageCursor<KeyboardInput>,
    accessible_reader: MessageCursor<ActionRequest>,
    accessible_action: Option<Action>,
    accessible_focus: Option<usize>,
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
    fn confirm_delete(&mut self) {
        self.delete_origin = self.screen;
        self.screen = Screen::ConfirmDelete;
        self.selected = 1; // Default to Back.
        self.pointer_confirm_armed = false;
        self.release_gate = true;
    }

    fn finish_delete(&mut self) {
        self.screen = self.delete_origin;
        self.selected = 0;
        self.pointer_confirm_armed = false;
        self.release_gate = true;
    }

    fn quit_failed(&mut self, message: &str) {
        eprintln!("Save on quit failed: {message}");
        #[cfg(feature = "gpu-runtime")]
        {
            self.quit = None;
        }
        self.screen = Screen::QuitFailed;
        self.selected = 0;
        self.pending = None;
        self.release_gate = true;
        self.pointer_confirm_armed = false;
    }
    #[cfg(test)]
    pub(super) fn open_for_settings_test(&mut self) {
        self.screen = Screen::Settings;
        self.captured = true;
        self.release_gate = false;
        self.initialized = true;
    }

    fn rows(&self) -> &[(Action, &'static str)] {
        match self.screen {
            Screen::Main => &MAIN,
            Screen::Photos => &PHOTOS,
            Screen::Garden => &GARDEN,
            Screen::Map => &MAP,
            Screen::Speed => &SPEED,
            Screen::Settings => &[],
            Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete => &self.sanctuary_rows,
            Screen::ConfirmLoad => &CONFIRM_LOAD,
            Screen::QuitFailed => &QUIT_FAILED,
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
}

#[derive(Default, Clone, Copy)]
struct MenuShortcuts {
    open_speech: bool,
    garden: bool,
    expose: bool,
    quick_save: bool,
    quick_load: bool,
    map_cursor: bool,
    editing_seed: bool,
    map: bool,
    gp_map: bool,
    gp_open: bool,
    gp_up: bool,
    gp_down: bool,
    gp_confirm: bool,
    gp_back: bool,
}

impl MenuShortcuts {
    #[cfg(test)]
    fn default_keyboard(keyboard: &ButtonInput<KeyCode>) -> Self {
        Self {
            open_speech: keyboard.just_pressed(KeyCode::Enter)
                || keyboard.just_pressed(KeyCode::NumpadEnter)
                || keyboard.just_pressed(KeyCode::KeyY),
            garden: keyboard.just_pressed(KeyCode::F6),
            expose: keyboard.just_pressed(KeyCode::F5),
            quick_save: keyboard.just_pressed(KeyCode::KeyS),
            quick_load: keyboard.just_pressed(KeyCode::KeyL),
            map_cursor: false,
            editing_seed: false,
            map: keyboard.just_pressed(KeyCode::KeyM),
            gp_map: false,
            gp_open: false,
            gp_up: false,
            gp_down: false,
            gp_confirm: false,
            gp_back: false,
        }
    }
}

impl MenuState {
    #[cfg(test)]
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
        self.input_with_shortcuts(
            keyboard,
            left_down,
            left_pressed,
            fresh_enter,
            cursor,
            confirm_hit,
            clicks,
            paused,
            conversation_open,
            availability,
            MenuShortcuts::default_keyboard(keyboard),
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "One snapshot of the modal's input, settings shortcuts, and readiness."
    )]
    fn input_with_shortcuts(
        &mut self,
        keyboard: &ButtonInput<KeyCode>,
        left_down: bool,
        left_pressed: bool,
        fresh_enter: bool,
        _cursor: Option<Vec2>,
        confirm_hit: bool,
        clicks: &[(Screen, Action)],
        paused: bool,
        conversation_open: bool,
        availability: LoadAvailability,
        shortcuts: MenuShortcuts,
    ) -> InputOutcome {
        let mut outcome = InputOutcome::default();
        // A request belongs to this snapshot only. Gated/busy requests cannot
        // become consent after the modal or publication state changes.
        self.plate_action = None;
        self.garden_action = None;
        let accessible_action = self.accessible_action.take();
        let accessible_focus = self.accessible_focus.take();
        let gated = self.release_gate;
        if gated && !left_down && keyboard.get_pressed().next().is_none() {
            self.release_gate = false;
        }
        self.captured = self.screen != Screen::Closed || self.release_gate || self.busy();
        let conversation_capture =
            conversation_open || (self.screen == Screen::Closed && shortcuts.open_speech);
        outcome.opening = conversation_capture && !self.conversation_capture;
        self.conversation_capture = conversation_capture;
        if !self.initialized {
            self.initialized = true;
            outcome.opening |= self.screen != Screen::Closed;
        }
        if self.screen.confirmation() {
            if !confirm_hit
                || (self.screen == Screen::ConfirmLoad && availability != LoadAvailability::Ready)
            {
                self.pointer_confirm_armed = false;
            } else if !gated && !left_down {
                self.pointer_confirm_armed = true;
            }
        }
        if conversation_open {
            return outcome;
        }
        // Escape wins even if a confirm click arrives on the same frame.
        if (keyboard.just_pressed(KeyCode::Escape) || shortcuts.gp_back)
            && self.screen == Screen::ConfirmLoad
            && self.load_phase != LoadPhase::Applying
        {
            outcome.resume = self.cancel_load();
            return outcome;
        }
        if self.busy() || gated {
            return outcome;
        }
        if self.screen == Screen::Settings {
            return outcome;
        }
        // Cancellation wins across input devices regardless of event order.
        let mut action = accessible_action;
        for &(screen, clicked) in clicks {
            if screen == self.screen
                && (action.is_none() || screen.cancels(clicked))
                && (!clicked.requires_pointer_confirmation()
                    || (self.pointer_confirm_armed && left_pressed && confirm_hit))
            {
                action = Some(clicked);
            }
        }
        if let Some(action @ Action::Sanctuary(_)) = action {
            if let Some(index) = self.rows().iter().position(|row| row.0 == action) {
                self.selected = index;
            }
        }
        if self.screen == Screen::Map
            && (keyboard.just_pressed(KeyCode::Escape)
                || shortcuts.map
                || shortcuts.gp_back
                || shortcuts.gp_map)
        {
            outcome.resume = Some(self.close(false));
            return outcome;
        }
        if keyboard.just_pressed(KeyCode::Escape)
            || shortcuts.gp_back
            || (self.screen == Screen::Main && shortcuts.gp_open)
        {
            if self.screen == Screen::Closed {
                if keyboard.just_pressed(KeyCode::Escape) {
                    action = Some(Action::Open);
                }
            } else if self.screen == Screen::Main {
                outcome.resume = Some(self.close(false));
                action = None;
            } else {
                action = Some(Action::Back);
            }
        } else if self.screen == Screen::Closed {
            if shortcuts.gp_open {
                action = Some(Action::Open);
            } else if shortcuts.garden {
                action = Some(Action::Garden);
            } else if shortcuts.expose {
                action = Some(Action::Expose);
            } else if shortcuts.map || shortcuts.gp_map {
                action = Some(Action::Map);
            } else if shortcuts.quick_load {
                action = Some(Action::Load);
            }
        } else if action.is_none() {
            let previous_row = self.selected;
            let count = self.rows().len()
                + if self.screen == Screen::Map {
                    self.map_pins.len()
                } else {
                    0
                };
            if let Some(focus_index) = accessible_focus.filter(|&i| i < count) {
                self.selected = focus_index;
            }
            let tab = keyboard.just_pressed(KeyCode::Tab);
            let reverse = keyboard.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
            let horizontal_control = self.rows().get(self.selected).is_some_and(|row| {
                matches!(row.0, Action::Sanctuary(sanctuary::Control::Volume(_)))
            });
            if (!shortcuts.editing_seed || tab)
                && count != 0
                && (keyboard.just_pressed(KeyCode::ArrowDown)
                    || shortcuts.gp_down
                    || (!horizontal_control && keyboard.just_pressed(KeyCode::ArrowRight))
                    || (tab && !reverse))
            {
                self.selected = (self.selected + 1) % count;
            }
            if (!shortcuts.editing_seed || tab)
                && count != 0
                && (keyboard.just_pressed(KeyCode::ArrowUp)
                    || shortcuts.gp_up
                    || (!horizontal_control && keyboard.just_pressed(KeyCode::ArrowLeft))
                    || (tab && reverse))
            {
                self.selected = (self.selected + count - 1) % count;
            }
            // Focus loss clears Bevy's held keys, so an OS repeat can look like a
            // new edge. Every row, including Play and Quit, needs a fresh press.
            let activate = (fresh_enter
                && keyboard.any_just_pressed([KeyCode::Enter, KeyCode::NumpadEnter]))
                || shortcuts.gp_confirm;
            // A new selection must be visible before Enter or the controller
            // can confirm it. An unarmed pointer press isn't consent either.
            if activate
                && (!self.screen.confirmation() || (self.selected == previous_row && !left_pressed))
            {
                if self.screen == Screen::Map
                    && shortcuts.map_cursor
                    && self.selected == previous_row
                {
                    action = Some(Action::MapCursor);
                } else {
                    action = self.rows().get(self.selected).map(|row| row.0).or_else(|| {
                        self.map_pins
                            .get(self.selected.saturating_sub(self.rows().len()))
                            .copied()
                            .map(Action::MapPin)
                    });
                }
            }
            // World bindings can overlap fixed menu controls. A navigation
            // key (including a repeated Enter) must never write a save.
            let menu_key = keyboard.any_just_pressed([
                KeyCode::Tab,
                KeyCode::Enter,
                KeyCode::NumpadEnter,
                KeyCode::ArrowUp,
                KeyCode::ArrowDown,
                KeyCode::ArrowLeft,
                KeyCode::ArrowRight,
            ]) || (self.screen == Screen::Garden
                && keyboard.any_just_pressed([KeyCode::BracketLeft, KeyCode::BracketRight]));
            if !menu_key
                && !shortcuts.gp_confirm
                && self.selected == previous_row
                && matches!(
                    self.screen,
                    Screen::Main | Screen::Speed | Screen::Photos | Screen::Garden
                )
            {
                match (shortcuts.quick_save, shortcuts.quick_load) {
                    (true, false) => action = Some(Action::Save),
                    (false, true) => action = Some(Action::Load),
                    _ => {}
                }
            }
        }
        match action {
            Some(Action::DiscardAndQuit) => {
                outcome.discard_and_quit = self.screen == Screen::QuitFailed;
            }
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
            Some(action @ (Action::MapFilter(_) | Action::MapPin(_) | Action::MapCursor)) => {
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
                if self.screen != Screen::Closed {
                    self.captured = true;
                }
            }
            Some(Action::Speed) => {
                self.screen = Screen::Speed;
                self.selected = 0;
            }
            Some(Action::Settings) => {
                self.screen = Screen::Settings;
                self.selected = 0;
                self.release_gate = true;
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
            Some(Action::Back) if self.screen == Screen::ConfirmDelete => self.finish_delete(),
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

pub(super) fn settings_open(state: &MenuState) -> bool {
    state.screen == Screen::Settings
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
    world.init_resource::<settings_ui::SettingsUiState>();
    world.init_resource::<settings_ui::SettingsInputCursors>();
    world.init_resource::<garden_survey::Survey>();
    let specimens = garden_survey::Specimens::load(world);
    world.insert_resource(specimens);
    for (screen, rows) in [
        (Screen::Main, MAIN.as_slice()),
        (Screen::Speed, SPEED.as_slice()),
        (Screen::Settings, &[][..]),
        (Screen::Photos, PHOTOS.as_slice()),
        (Screen::Garden, GARDEN.as_slice()),
        (Screen::Map, MAP.as_slice()),
        (Screen::ConfirmLoad, CONFIRM_LOAD.as_slice()),
        (Screen::QuitFailed, QUIT_FAILED.as_slice()),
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
                            Screen::Settings => "Settings",
                            Screen::Photos => "Your field photographs",
                            Screen::Garden => "Map of your planted garden",
                            Screen::Map => "Island map",
                            Screen::ConfirmLoad => LOAD_WARNING,
                            Screen::QuitFailed => QUIT_WARNING,
                            _ => unreachable!(),
                        },
                    ),
                    panel_node(),
                    BackgroundColor(paper::PAPER),
                    BorderColor::all(paper::WALNUT),
                ))
                .with_children(|panel| {
                    if screen == Screen::Settings {
                        settings_ui::mount(panel);
                    }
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
                    if screen == Screen::QuitFailed {
                        panel.spawn((
                            paper::text(QUIT_WARNING, 16.),
                            Node {
                                width: Val::Percent(100.),
                                ..default()
                            },
                            TextLayout::new_with_justify(Justify::Center),
                        ));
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

fn load_availability(
    #[cfg_attr(not(feature = "gpu-runtime"), allow(unused_variables))] world: &World,
) -> LoadAvailability {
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
        .get_resource::<Fvr05ProductionUxStateResource>()
        .is_some_and(|ux| ux.debug_mode)
    {
        keyboard.clear_just_pressed(KeyCode::KeyM);
    }
    let primary = world
        .query_filtered::<(Entity, &Window), With<PrimaryWindow>>()
        .iter(world)
        .next()
        .map(|(id, window)| (id, window.focused));
    let focused = primary.is_none_or(|(_, focused)| focused);
    let mouse = world.resource::<ButtonInput<MouseButton>>();
    let left_down = focused && mouse.pressed(MouseButton::Left);
    let left_pressed = focused && mouse.just_pressed(MouseButton::Left);
    #[cfg(feature = "gpu-runtime")]
    let conversation_open = world
        .get_resource::<ProductionConversationLineageUiState>()
        .is_some_and(|state| state.captures_menu_input());
    #[cfg(not(feature = "gpu-runtime"))]
    let conversation_open = false;
    let mut clicks = if left_pressed {
        world
            .query::<(&MenuButton, Ref<Interaction>)>()
            .iter(world)
            .filter(|(_, interaction)| {
                interaction.is_changed() && **interaction == Interaction::Pressed
            })
            .map(|(button, _)| (button.screen, button.action))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    // Delayed shortcuts are only valid on the unobstructed world where
    // they originated. Never replay them into a dialog or a text field.
    let mut state = world.resource_mut::<MenuState>();
    if let Some(action) = state.deferred_shortcut.take() {
        if focused && !conversation_open && !is_open(&state) && !is_captured(&state) {
            clicks.push((Screen::Closed, action));
        }
    }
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
    if !focused {
        keyboard.reset_all();
        clicks.clear();
    }
    world.resource_scope(|world, mut state: Mut<MenuState>| {
        let mut action = None;
        let mut focus_index = None;
        let mut volume = None;
        let screen_before = state.screen;
        if let Some(messages) = world.get_resource::<bevy::ecs::message::Messages<ActionRequest>>()
        {
            // Drain the whole batch even when blocked. Only controls on the
            // page visible before this batch can activate, never the next page.
            for request in state.accessible_reader.read(messages) {
                if !focused || conversation_open {
                    continue;
                }
                // Resolve only requested nodes, including the entity generation.
                let Some(button) = Entity::try_from_bits(request.0.target.0)
                    .and_then(|id| world.get::<MenuButton>(id))
                    .filter(|button| button.screen == screen_before)
                else {
                    continue;
                };
                match request.0.action {
                    AccessibleAction::Focus
                        if !matches!(screen_before, Screen::Settings | Screen::Closed) =>
                    {
                        focus_index = Some(button.index);
                    }
                    AccessibleAction::Increment | AccessibleAction::Decrement
                        if screen_before == Screen::Settings =>
                    {
                        if let Action::Sanctuary(sanctuary::Control::Volume(bus)) = button.action {
                            let step = if request.0.action == AccessibleAction::Increment {
                                0.05
                            } else {
                                -0.05
                            };
                            volume = Some((bus, step));
                        }
                    }
                    AccessibleAction::Click
                        if action.is_none() || screen_before.cancels(button.action) =>
                    {
                        action = Some(button.action);
                    }
                    _ => {}
                }
            }
        }
        state.accessible_action = action;
        state.accessible_focus = focus_index;
        state.accessible_volume = volume;
    });
    let paused = {
        #[cfg(feature = "gpu-runtime")]
        if let Some(schedule) = world.get_resource::<ProductionGpuBrainTickScheduleResource>() {
            schedule.is_paused()
        } else {
            world
                .get_resource::<Fvr05ProductionUxStateResource>()
                .is_some_and(|ux| ux.settings.paused)
        }
        #[cfg(not(feature = "gpu-runtime"))]
        {
            world
                .get_resource::<Fvr05ProductionUxStateResource>()
                .is_some_and(|ux| ux.settings.paused)
        }
    };
    let active_screen = world.resource::<MenuState>().screen;
    let cursor = if focused && (active_screen.confirmation() || active_screen == Screen::Map) {
        ui_cursor(world)
    } else {
        None
    };
    let confirm_hit = active_screen.confirmation()
        && cursor.is_some_and(|cursor| {
            world
                .query::<(&MenuButton, &ComputedNode, &bevy::ui::UiGlobalTransform)>()
                .iter(world)
                .any(|(button, node, transform)| {
                    button.screen == active_screen
                        && button.action.requires_pointer_confirmation()
                        && node.contains_point(*transform, cursor)
                })
        });
    let map_cursor = world
        .get_resource::<island_map::Atlas>()
        .is_some_and(|atlas| atlas.cursor_uv.is_some());
    let editing_seed = world
        .get_resource::<sanctuary::Shelf>()
        .is_some_and(|shelf| shelf.edit_seed);
    let shortcuts = {
        let ps = world.get_resource::<super::settings_runtime::PlayerSettingsState>();
        let mut s = MenuShortcuts {
            open_speech: super::settings_runtime::is_action_just_pressed(
                ps,
                &keyboard,
                crate::player_settings::GameAction::OpenSpeech,
            ) || super::settings_runtime::is_action_just_pressed(
                ps,
                &keyboard,
                crate::player_settings::GameAction::OpenFamily,
            ),
            map: super::settings_runtime::is_action_just_pressed(
                ps,
                &keyboard,
                crate::player_settings::GameAction::OpenMap,
            ),
            garden: super::settings_runtime::is_action_just_pressed(
                ps,
                &keyboard,
                crate::player_settings::GameAction::GardenSurvey,
            ),
            expose: super::settings_runtime::is_action_just_pressed(
                ps,
                &keyboard,
                crate::player_settings::GameAction::PhotoShutter,
            ),
            quick_save: super::settings_runtime::is_action_just_pressed(
                ps,
                &keyboard,
                crate::player_settings::GameAction::QuickSave,
            ),
            quick_load: super::settings_runtime::is_action_just_pressed(
                ps,
                &keyboard,
                crate::player_settings::GameAction::QuickLoad,
            ),
            map_cursor,
            editing_seed,
            ..default()
        };
        let gp_btn = |action, default_btn| {
            ps.map_or(Some(default_btn), |st| {
                st.draft
                    .controller
                    .button_for(action)
                    .map(super::settings_runtime::bindable_to_gamepad_button)
            })
        };
        let open_btn = gp_btn(
            crate::player_settings::GamepadAction::OpenMenu,
            bevy::input::gamepad::GamepadButton::Start,
        );
        let confirm_btn = gp_btn(
            crate::player_settings::GamepadAction::Confirm,
            bevy::input::gamepad::GamepadButton::South,
        );
        let back_btn = gp_btn(
            crate::player_settings::GamepadAction::Back,
            bevy::input::gamepad::GamepadButton::East,
        );
        let map_btn = gp_btn(
            crate::player_settings::GamepadAction::OpenMap,
            bevy::input::gamepad::GamepadButton::Select,
        );
        let mut stick_y = 0.0_f32;
        for pad in world.query::<&Gamepad>().iter(world) {
            let y = pad.left_stick().y;
            if y.is_finite() && y.abs() > stick_y.abs() {
                stick_y = y;
            }
            if !focused {
                continue;
            }
            s.gp_open |= open_btn.is_some_and(|b| pad.just_pressed(b));
            s.gp_confirm |= confirm_btn.is_some_and(|b| pad.just_pressed(b));
            s.gp_back |= back_btn.is_some_and(|b| pad.just_pressed(b));
            s.gp_map |= map_btn.is_some_and(|b| pad.just_pressed(b));
            let nav = |button| {
                ![confirm_btn, back_btn, open_btn, map_btn].contains(&Some(button))
                    && pad.just_pressed(button)
            };
            s.gp_up |= nav(bevy::input::gamepad::GamepadButton::DPadUp);
            s.gp_down |= nav(bevy::input::gamepad::GamepadButton::DPadDown);
        }
        // The D-pad may be bound to Confirm/Back. Keep one independent
        // navigation route and never carry held movement into a new page.
        let mut state = world.resource_mut::<MenuState>();
        if state.nav_stick_held && stick_y.abs() <= 0.4 {
            state.nav_stick_held = false;
        } else if !state.nav_stick_held && stick_y.abs() >= 0.6 {
            state.nav_stick_held = true;
            if focused {
                s.gp_up |= stick_y > 0.;
                s.gp_down |= stick_y < 0.;
            }
        }
        s
    };
    let screen_before_turn = world.resource::<MenuState>().screen;
    let selected_before_turn = world.resource::<MenuState>().selected;
    let mut outcome = world.resource_scope(|world, mut state: Mut<MenuState>| {
        // Drain the whole batch so a second key cannot become later consent.
        let mut fresh_enter = false;
        if let Some(messages) = world.get_resource::<bevy::ecs::message::Messages<KeyboardInput>>()
        {
            for message in state.key_reader.read(messages) {
                fresh_enter |= matches!(message.key_code, KeyCode::Enter | KeyCode::NumpadEnter)
                    && primary.is_none_or(|(id, _)| message.window == id)
                    && keyboard.just_pressed(message.key_code)
                    && message.state == ButtonState::Pressed
                    && !message.repeat;
            }
        }
        state.input_with_shortcuts(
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
            shortcuts,
        )
    });
    let debug_mode = world
        .get_resource::<Fvr05ProductionUxStateResource>()
        .is_some_and(|ux| ux.debug_mode);
    if world.resource::<MenuState>().pending == Some(Action::Continue)
        && world
            .get_resource::<sanctuary::Shelf>()
            .is_some_and(|shelf| !shelf.available(Action::Continue))
    {
        world.resource_mut::<MenuState>().pending = None;
    }
    if world.resource::<MenuState>().plate_action == Some(Action::Expose)
        && world
            .get_resource::<field_camera::Shelf>()
            .is_some_and(|shelf| !shelf.available_in_mode(Action::Expose, debug_mode))
    {
        world.resource_mut::<MenuState>().plate_action = None;
    }
    if world.resource::<MenuState>().screen == Screen::Map
        && world.resource::<MenuState>().selected != selected_before_turn
    {
        if let Some(mut atlas) = world.get_resource_mut::<island_map::Atlas>() {
            atlas.focus_row();
        }
    }
    if screen_before_turn != Screen::Settings {
        let menu_now = world.resource::<MenuState>();
        let cue = if screen_before_turn == Screen::Closed
            && menu_now.screen != Screen::Closed
            && outcome.opening
        {
            Some(super::sanctuary_audio::AudioCue::UiClick)
        } else if screen_before_turn != Screen::Closed && menu_now.screen == Screen::Closed {
            Some(super::sanctuary_audio::AudioCue::UiBack)
        } else if menu_now.screen != screen_before_turn || menu_now.pending.is_some() {
            Some(super::sanctuary_audio::AudioCue::UiClick)
        } else if menu_now.selected != selected_before_turn {
            Some(super::sanctuary_audio::AudioCue::UiNavigate)
        } else {
            None
        };
        if let Some(cue) = cue {
            if let Some(mut queue) =
                world.get_resource_mut::<super::sanctuary_audio::AudioEventQueue>()
            {
                queue.push(cue);
            }
        }
    }
    garden_survey::handle(world, &mut outcome, focused);
    let screen_after = world.resource::<MenuState>().screen;
    if screen_before_turn != Screen::Settings && screen_after == Screen::Settings {
        settings_ui::on_enter_settings(world);
    } else if screen_before_turn == Screen::Settings {
        settings_ui::handle_input(world);
    }
    island_map::handle(world, &mut outcome, focused, left_pressed, cursor);
    if world.contains_resource::<sanctuary::Shelf>() {
        sanctuary::handle(
            world,
            before,
            &keyboard,
            &mut outcome,
            availability,
            focused && !conversation_open,
            shortcuts,
        );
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
        discard_and_quit,
    } = outcome;
    if discard_and_quit {
        world.write_message(AppExit::Success);
        return;
    }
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
        if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
            ux.pending_food_move = None;
        }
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
        if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
            ux.settings.paused = modal || resume == Some(false);
        }
    }
    // Gameplay systems read the original devices, not the filtered menu copy.
    // Recompute capture next frame so focus recovery needs no dismissal click.
    if !focused {
        world.resource_mut::<MenuState>().captured = true;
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

// Bevy's UI transforms are relative to the viewport, including when the
// display uses letterboxing. Match the coordinates used by ui_focus_system.
fn ui_cursor(world: &mut World) -> Option<Vec2> {
    let cursor = world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .next()?
        .physical_cursor_position()?;
    let offset = world
        .query_filtered::<&bevy::ui::ComputedUiTargetCamera, With<MenuRoot>>()
        .iter(world)
        .find_map(|target| target.get())
        .and_then(|entity| world.get::<Camera>(entity))
        .and_then(|camera| camera.viewport.as_ref())
        .map_or(Vec2::ZERO, |vp| vp.physical_position.as_vec2());
    Some(cursor - offset)
}

pub(super) fn save(
    ux: &mut Fvr05ProductionUxStateResource,
    #[cfg(feature = "gpu-runtime")] runtime: Option<&mut crate::GpuLiveBrainRuntime>,
) -> bool {
    // Never mask a settings-write failure with a later success, or present a source
    // snapshot as an authoritative save when the live GPU runtime is absent.
    ux.persist_ui_settings();
    if ux.last_error.is_some() {
        return false;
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
    ux.last_error.is_none()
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
        state.quit_failed("GPU runtime unavailable");
        return;
    };
    let tick = runtime.world().tick();
    let destination = PathBuf::from(&ux.settings.runtime_save_path);
    if save(ux, Some(runtime)) {
        state.quit = Some(QuitCheckpoint {
            destination,
            tick,
            started: std::time::Instant::now(),
        });
    } else {
        state.quit_failed(ux.last_error.as_deref().unwrap_or("Unable to queue save"));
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
            world.resource_mut::<MenuState>().quit_failed(&message);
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
    player_settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    sanctuary: Option<Res<sanctuary::Shelf>>,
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
    let show_corner = player_settings
        .as_ref()
        .is_none_or(|ps| ps.live_preview().interface.show_corner_buttons);
    let high_contrast = player_settings
        .as_ref()
        .map_or(ux.settings.preferences.high_contrast, |ps| {
            ps.live_preview().accessibility.high_contrast_mode
        });
    let debug_mode = ux.debug_mode;
    let available = |action| {
        shelf
            .as_ref()
            .is_none_or(|s| s.available_in_mode(action, debug_mode))
            && survey.as_ref().is_none_or(|s| s.available(action))
            && sanctuary.as_ref().is_none_or(|s| s.available(action))
    };
    for (panel, button, relief, mut node) in &mut accessibility {
        let screen = button
            .map(|button| button.screen)
            .or_else(|| panel.map(|panel| panel.0))
            .or_else(|| relief.map(|_| Screen::Garden));
        let shown = screen == Some(state.screen) && (screen != Some(Screen::Closed) || show_corner);
        if !shown {
            if !node.is_hidden() {
                node.set_hidden();
            }
            // Refresh the controls when their page actually becomes accessible.
            continue;
        }
        if node.is_hidden() {
            node.clear_hidden();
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
        let display = if root.0 == state.screen && (root.0 != Screen::Closed || show_corner) {
            Display::Flex
        } else {
            Display::None
        };
        if node.display != display {
            node.display = display;
        }
    }
    for (button, interaction, mut background, mut border, setting) in &mut buttons {
        if button.screen == Screen::Map || button.screen != state.screen {
            continue;
        }
        let selected = button.index == state.selected && state.screen != Screen::Closed;
        let color = if let Some(setting) = setting {
            *border = BorderColor::all(if selected || high_contrast {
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
            *border = BorderColor::all(if selected || high_contrast {
                paper::INK
            } else {
                paper::STONE
            });
            button_color(*interaction, selected)
        } else {
            *border = BorderColor::all(paper::STONE);
            Color::srgb_u8(218, 210, 194)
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
        visibility.set_if_neq(if status.is_empty() {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        });
        let image = match status {
            "Failed" => &glyphs.warning,
            "Saved" | "Loaded" => &glyphs.saved,
            _ => &glyphs.pending,
        };
        if &glyph.image != image {
            glyph.image = image.clone();
        }
    }
}

#[derive(Component)]
struct MenuBaseFont(f32);

#[derive(PartialEq)]
struct MenuLayout {
    size: Vec2,
    safe_pct: f32,
    text_scale: f32,
    high_contrast: bool,
}

fn menu_layout(world: &World, size: Vec2) -> MenuLayout {
    let (safe_pct, text_scale, high_contrast) = world
        .get_resource::<super::settings_runtime::PlayerSettingsState>()
        .map_or_else(
            || {
                let hc = world
                    .get_resource::<Fvr05ProductionUxStateResource>()
                    .is_some_and(|ux| ux.settings.preferences.high_contrast);
                (100.0, 1.0, hc)
            },
            |ps| {
                let live = ps.live_preview();
                (
                    f32::from(live.display.safe_area_percent.clamp(85, 100)),
                    live.accessibility.ui_text_size.scale(),
                    live.accessibility.high_contrast_mode,
                )
            },
        );
    MenuLayout {
        size,
        safe_pct,
        text_scale,
        high_contrast,
    }
}

fn sync_menu_focus(world: &mut World) {
    if let Some((screen, selected)) = world
        .get_resource::<MenuState>()
        .map(|s| (s.screen, s.selected))
    {
        if screen != Screen::Closed && screen != Screen::Settings {
            let focus_entity = world
                .query::<(Entity, &MenuButton)>()
                .iter(world)
                .find_map(|(e, b)| (b.screen == screen && b.index == selected).then_some(e));
            world.init_resource::<bevy::input_focus::InputFocus>();
            let mut input_focus = world.resource_mut::<bevy::input_focus::InputFocus>();
            if input_focus.0 != focus_entity {
                input_focus.0 = focus_entity;
            }
        }
    }
}

fn apply_layout(world: &mut World, size: Vec2) {
    let bottom = 0.;
    let MenuLayout {
        safe_pct,
        text_scale,
        high_contrast,
        ..
    } = menu_layout(world, size);
    let inset_x = size.x * ((100.0 - safe_pct) * 0.005);
    let inset_y = size.y * ((100.0 - safe_pct) * 0.005);
    for (panel, mut bg, mut border) in world
        .query::<(&MenuPanel, &mut BackgroundColor, &mut BorderColor)>()
        .iter_mut(world)
    {
        if panel.0 == Screen::Settings {
            continue;
        }
        let target_bg = if high_contrast {
            paper::PAPER.with_alpha(1.0)
        } else {
            paper::PAPER
        };
        if !matches!(
            panel.0,
            Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete
        ) {
            bg.set_if_neq(BackgroundColor(target_bg));
        }
        border.set_if_neq(BorderColor::all(if high_contrast {
            paper::INK
        } else {
            paper::WALNUT
        }));
    }
    let mut stack: Vec<Entity> = world
        .query::<(Entity, &MenuRoot)>()
        .iter(world)
        .filter_map(|(e, r)| (r.0 != Screen::Settings).then_some(e))
        .collect();
    let mut text_entities = Vec::new();
    while let Some(e) = stack.pop() {
        if world.get::<settings_ui::SettingsAccessNode>(e).is_some() {
            continue;
        }
        if world.get::<TextFont>(e).is_some() {
            text_entities.push(e);
        }
        if let Some(children) = world.get::<Children>(e) {
            stack.extend(children.iter());
        }
    }
    for entity in text_entities {
        let base = if let Some(b) = world.get::<MenuBaseFont>(entity) {
            b.0
        } else if let Some(font) = world.get::<TextFont>(entity) {
            let fs = font.font_size;
            world.entity_mut(entity).insert(MenuBaseFont(fs));
            fs
        } else {
            continue;
        };
        let scaled = base * text_scale;
        if let Some(mut font) = world.get_mut::<TextFont>(entity) {
            if (font.font_size - scaled).abs() > 1e-3 {
                font.font_size = scaled;
            }
        }
    }
    sync_menu_focus(world);
    let mut nodes = world.query_filtered::<(
        &mut Node,
        Option<&MenuRoot>,
        Option<&MenuPanel>,
        Option<&MenuButton>,
    ), Or<(With<MenuRoot>, With<MenuPanel>, With<MenuButton>)>>();
    for (mut node, root, panel, button) in nodes.iter_mut(world) {
        if root.is_some_and(|root| root.0 != Screen::Closed) {
            if node.padding.bottom != Val::Px(bottom) {
                node.padding.bottom = Val::Px(bottom);
            }
        } else if let Some(panel) = panel {
            if panel.0 == Screen::Settings {
                let width = (size.x - 24.0 - inset_x * 2.0).clamp(288.0, 1060.0);
                let height = (size.y - bottom - 24.0 - inset_y * 2.0).clamp(184.0, 640.0);
                let pad = if size.y < 360.0 || size.x < 480.0 {
                    6.0
                } else {
                    14.0
                };
                node.width = Val::Px(width);
                node.height = Val::Px(height);
                node.padding = UiRect::all(Val::Px(pad));
                node.flex_direction = FlexDirection::Column;
                node.flex_wrap = FlexWrap::NoWrap;
                node.row_gap = Val::Px(6.0);
                node.overflow = Overflow::clip();
                continue;
            }
            if matches!(
                panel.0,
                Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete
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
                Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete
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
            if matches!(
                button.screen,
                Screen::Closed | Screen::Map | Screen::Settings
            ) {
                if button.screen == Screen::Closed && button.action == Action::Open {
                    node.right = Val::Px(16.0 + inset_x);
                    node.top = Val::Px(16.0 + inset_y);
                }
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
    settings_ui::sync_and_adapt(world, size);
}

/// Menu panels, the status strip and the care dock share a UI target. A
/// Val::Px is measured after both monitor DPI and player UI scale are applied.
pub(crate) fn ui_layout_size(world: &mut World) -> Vec2 {
    if let Some(size) = world
        .query_filtered::<&bevy::ui::ComputedUiRenderTargetInfo, With<MenuRoot>>()
        .iter(world)
        .map(|info| info.logical_size())
        .find(|size| size.is_finite() && size.min_element() > 0.)
    {
        return size;
    }
    // The target isn't propagated until the first PostUpdate.
    let scale = world
        .get_resource::<bevy::ui::UiScale>()
        .map_or(1., |s| s.0);
    world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .next()
        .map_or(Vec2::new(1280., 720.), Window::size)
        / scale
}

fn adapt_layout(world: &mut World, mut cached: Local<Option<(Screen, MenuLayout)>>) {
    let size = ui_layout_size(world);
    // These screens keep their entities. Focus and the Settings inspector
    // still update independently of panel sizing and font layout.
    let screen = world.resource::<MenuState>().screen;
    if matches!(
        screen,
        Screen::Closed
            | Screen::Main
            | Screen::Speed
            | Screen::Settings
            | Screen::ConfirmLoad
            | Screen::QuitFailed
    ) {
        let key = (screen, menu_layout(world, size));
        if cached.as_ref() == Some(&key) {
            if screen == Screen::Settings {
                settings_ui::sync_and_adapt(world, size);
            } else if screen != Screen::Closed {
                sync_menu_focus(world);
            }
            return;
        }
        *cached = Some(key);
    } else {
        // World cards, maps, albums and garden pages can replace controls.
        *cached = None;
    }
    apply_layout(world, size);
}

#[cfg(test)]
#[path = "menu_load_tests.rs"]
mod load_tests;

#[cfg(test)]
mod tests {
    use super::*;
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
}
