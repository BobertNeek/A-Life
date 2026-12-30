//! A small modal player menu. Debug rails remain separate; world truth stays in runtime.
mod field_camera;
mod garden_survey;
pub(super) mod island_map;
#[cfg(feature = "gpu-runtime")]
pub(super) mod native_close;
#[cfg(all(test, feature = "production-voxel-frontend"))]
mod native_close_playtest;
pub(super) mod sanctuary;
pub(super) mod settings_ui;
use super::{
    parchment as paper,
    status_hud::{Control, HudInput},
    ui_kit::set_display_if_changed,
    *,
};
use crate::production_voxel_renderer::ui_kit::UiPointer;
use accesskit::{Action as AccessibleAction, Role};
use bevy::a11y::{AccessibilityNode, ActionRequest};
use bevy::ecs::message::MessageCursor;
use bevy::input::{keyboard::KeyboardInput, ButtonState};
use bevy::prelude::*;
use bevy::ui::{BorderColor, BorderRadius, FocusPolicy, UiRect};
#[cfg(feature = "gpu-runtime")]
pub(crate) use sanctuary::{breed_eligible, promote_breed, recovery_world_paths, VerifiedEntry};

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
    ConfirmQuit,
    QuitSaving,
    QuitFailed,
    QuitStopped,
    Stopped,
    Recovery,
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
    NextReadyBed,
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
        matches!(self, Self::ConfirmLoad | Self::DiscardAndQuit | Self::Sanctuary(sanctuary::Control::Remove))
    }
}

impl Screen {
    fn stopped(self) -> bool {
        matches!(self, Self::QuitStopped | Self::Stopped | Self::Recovery)
    }
    fn owns_quit_input(self) -> bool {
        matches!(self, Self::ConfirmQuit | Self::QuitSaving | Self::QuitFailed) || self.stopped()
    }
    fn confirmation(self) -> bool {
        matches!(
            self,
            Self::ConfirmLoad | Self::ConfirmQuit | Self::QuitFailed | Self::QuitStopped | Self::ConfirmDelete
        )
    }
    fn cancels(self, action: Action) -> bool {
        matches!(
            (self, action),
            (Self::ConfirmLoad, Action::CancelLoad)
                | (Self::ConfirmQuit | Self::QuitFailed | Self::QuitStopped | Self::ConfirmDelete, Action::Back)
        )
    }
    fn illustrated(self) -> bool {
        matches!(self, Self::Photos | Self::Garden)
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
    (Action::Quit, "Quit…"),
];
#[derive(Component)]
enum GardenLabel {
    Inline(Action),
    Hover,
}

fn garden_label(action: Action) -> Option<&'static str> {
    match action {
        Action::NextReadyBed => Some("Next Ready"),
        Action::VisitBed => Some("Visit Bed"),
        Action::FindSoil => Some("Find Soil"),
        _ => None,
    }
}

const GARDEN: [(Action, &str); 6] = [
    (Action::PreviousBed, "Previous planted bed"),
    (Action::NextBed, "Next planted bed"),
    (Action::NextReadyBed, "Next bed ready to water or pick"),
    (Action::VisitBed, "Visit the marked bed"),
    (Action::FindSoil, "Find soil for another planting"),
    (Action::Back, "Back"),
];
const PHOTOS: [(Action, &str); 4] = [
    (Action::Expose, "Take a field photograph"),
    (Action::Older, "Previous photograph"),
    (Action::Newer, "Next photograph"),
    (Action::Back, "Back"),
];
const SPEED: [(Action, &str); 5] =
    [(Action::OneX, "1x"), (Action::TwoX, "2x"), (Action::FourX, "4x"), (Action::Max, "Max"), (Action::Back, "Back")];
const MAP: [(Action, &str); 5] = [
    (Action::MapFilter(island_map::Filter::Creatures), "Creatures"),
    (Action::MapFilter(island_map::Filter::Gardens), "Gardens"),
    (Action::MapFilter(island_map::Filter::Shelters), "Shelters"),
    (Action::MapFilter(island_map::Filter::Places), "Places"),
    (Action::Back, "Close"),
];
const CONFIRM_LOAD: [(Action, &str); 2] = [(Action::CancelLoad, "Cancel"), (Action::ConfirmLoad, "Load")];
const CONFIRM_QUIT: [(Action, &str); 3] =
    [(Action::Back, "Cancel"), (Action::Quit, "Save and quit"), (Action::DiscardAndQuit, "Quit without saving")];
const QUIT_SAVING: [(Action, &str); 1] = [(Action::Back, "Stay in game")];
const QUIT_PROGRESS: &str = "Saving your island…\nQualia will close when the save is complete.";
const QUIT_FAILED: [(Action, &str); 3] = [
    (Action::Back, "Stay in game"),
    (Action::Quit, "Retry save and quit"),
    (Action::DiscardAndQuit, "Quit without saving"),
];
const QUIT_STOPPED: [(Action, &str); 2] =
    [(Action::Back, "Keep window open"), (Action::DiscardAndQuit, "Quit without saving")];
const STOPPED: [(Action, &str); 2] = [(Action::Quit, "Quit…"), (Action::Worlds, "Saved worlds")];
const RECOVERY: [(Action, &str); 1] = [(Action::Back, "Back")];
const STOPPED_WARNING: &str = "This session has stopped and can’t save.\nQuitting loses changes since the last save.";
const STOPPED_NOTICE: &str = "This session has stopped.\nCheck your saved worlds before quitting.";
const RECOVERY_NOTICE: &str = "Checking saved worlds…";
const LOAD_WARNING: &str = "Load the current Island?\nUnsaved changes will be lost.";
const QUIT_WARNING: &str = "Couldn’t save your world.\nQuitting now will lose changes since your last save.";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum LoadPhase {
    #[default]
    Idle,
    Confirming,
    #[cfg_attr(not(feature = "gpu-runtime"), expect(dead_code, reason = "Only a live runtime queues loads."))]
    Queued,
    Applying,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoadAvailability {
    Ready,
    #[cfg_attr(not(feature = "gpu-runtime"), expect(dead_code, reason = "Only a live runtime publishes checkpoints."))]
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
    #[cfg(feature = "gpu-runtime")]
    first_play: bool,
    discard_and_quit: bool,
    resume: Option<bool>,
    load_error: Option<&'static str>,
}

#[cfg(feature = "gpu-runtime")]
enum QuitRequest {
    DrainOpening,
    VerifyOpening(bevy::tasks::Task<sanctuary::OpeningSave>),
    Checkpoint { destination: PathBuf, tick: alife_core::Tick },
}

#[cfg(any(feature = "gpu-runtime", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuitPersistence {
    #[cfg(feature = "gpu-runtime")]
    Active,
    Idle,
    Stopped,
}

#[cfg(feature = "gpu-runtime")]
impl QuitPersistence {
    fn observe(runtime: Option<&crate::GpuLiveBrainRuntime>) -> Self {
        // Update only runs after the live worker returns the runtime. A missing
        // owner here cannot accept another request, even if a prior save completed.
        let Some(rt) = runtime else { return Self::Stopped };
        if rt.persistence_failed_for_shutdown() || rt.session_authority().ensure_neural_actions_available().is_err() {
            Self::Stopped
        } else if rt.persistence_idle_for_shutdown() {
            Self::Idle
        } else {
            Self::Active
        }
    }
}

/// Only the opening menu can leave an untouched launcher save alone. A
/// paused rename, care action or world edit can leave the tick unchanged.
#[cfg(feature = "gpu-runtime")]
struct OpeningWorld {
    destination: String,
    recheck_save: bool,
    mode: crate::ProductionRunMode,
    signature: alife_world::HeadlessWorldSignatureDigest,
    with_launch_limit: Option<alife_world::HeadlessWorldSignatureDigest>,
}

#[cfg(feature = "gpu-runtime")]
impl OpeningWorld {
    fn capture(world: &World) -> Option<Self> {
        let owner = world.get_non_send::<ProductionGpuBrainRuntimeResource>()?;
        let live = owner.runtime.world();
        let initial = &world.get_resource::<LiveBrainPresentationFrameResource>()?.current;
        if !matches!(owner.runtime.manual_checkpoint_status(), crate::GpuManualCheckpointStatus::Idle)
            || initial.authoritative_world_tick != live.tick()
            || !initial.objects().eq(live.object_snapshot_map().values())
        {
            return None;
        }
        // First input follows the automatic artwork seeding. The applied
        // hatch limit is projected later that frame, without player input.
        let with_launch_limit =
            world.get_resource::<super::settings_runtime::PlayerSettingsState>().and_then(|settings| {
                let limit = settings.applied.gameplay.island_hatch_limit;
                if live.island_hatch_limit()? == limit {
                    return None;
                }
                let mut projected = owner.runtime.world_snapshot();
                projected.set_island_hatch_limit(limit);
                projected.canonical_signature_digest().ok()
            });
        Some(Self {
            destination: world.get_resource::<Fvr05ProductionUxStateResource>()?.settings.runtime_save_path.clone(),
            recheck_save: false,
            mode: world.get_resource::<ProductionGpuBrainTickScheduleResource>()?.run_mode(),
            signature: live.canonical_signature_digest().ok()?,
            with_launch_limit,
        })
    }

    fn unchanged(&self, world: &World) -> bool {
        let Some(owner) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() else { return false };
        let runtime = &owner.runtime;
        let ux = world.resource::<Fvr05ProductionUxStateResource>();
        self.destination == ux.settings.runtime_save_path
            && matches!(runtime.manual_checkpoint_status(), crate::GpuManualCheckpointStatus::Idle)
            && world
                .get_resource::<ProductionGpuBrainTickScheduleResource>()
                .is_some_and(|s| s.is_paused() && !s.performance_failed() && s.run_mode() == self.mode)
            && world.get_resource::<Messages<ProductionCuratedFounderResetCommand>>().is_none_or(Messages::is_empty)
            && world.get_resource::<ProductionCuratedFounderResetResultResource>().is_none_or(|reset| {
                matches!(reset.outcome, crate::gpu_live_runtime::CuratedFounderResetDispatchResult::Idle)
            })
            && runtime
                .world()
                .canonical_signature_digest()
                .is_ok_and(|current| current == self.signature || Some(current) == self.with_launch_limit)
    }
}

#[derive(Clone)]
pub(super) struct SelectedSave {
    pub(super) path: PathBuf,
    prompt: String,
    #[cfg(feature = "gpu-runtime")]
    pub(super) digest: crate::GpuSaveManifestDigest,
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
    // Presentation is independent of whether the opening save is eligible
    // for the untouched-world quit path.
    #[cfg(feature = "gpu-runtime")]
    nursery_intro: bool,
    selected: usize,
    map_pins: Vec<island_map::Pin>,
    map_action: Option<Action>,
    load_phase: LoadPhase,
    load_origin: Screen,
    delete_origin: Screen,
    quit_failure_heading: Option<&'static str>,
    quitting_with_draft: bool,
    pointer_confirm_armed: bool,
    nav_stick_held: bool,
    key_reader: MessageCursor<KeyboardInput>,
    accessible_reader: MessageCursor<ActionRequest>,
    accessible_action: Option<Action>,
    accessible_focus: Option<usize>,
    pub(super) pending: Option<Action>,
    plate_action: Option<Action>,
    garden_action: Option<Action>,
    sanctuary_rows: Vec<(Action, &'static str)>,
    sanctuary_busy: bool,
    // Retain the offered pointer across Worlds, Back and cancelled loads.
    offered_save: Option<(PathBuf, bool)>,
    pub(super) slot_to_load: Option<SelectedSave>,
    #[cfg(feature = "gpu-runtime")]
    opening_world: Option<OpeningWorld>,
    #[cfg(feature = "gpu-runtime")]
    quit: Option<QuitRequest>,
    #[cfg(feature = "gpu-runtime")]
    native_close_requested: bool,
}

impl MenuState {
    #[cfg(feature = "production-voxel-frontend")]
    pub(super) fn request_workspace_quit(&mut self) {
        self.quitting_with_draft = true;
        self.native_close_requested = true;
        self.captured = true;
    }
    pub(super) fn note_external_pause(&mut self) {
        self.resume_on_close = false;
        self.external_pause = true;
    }
    #[cfg(feature = "gpu-runtime")]
    pub(super) fn note_loaded_pause(&mut self, saved_paused: bool) {
        self.offered_save = None;
        // Creating a new island also passes through the load screen.
        self.nursery_intro = self.load_phase == LoadPhase::Applying && self.load_origin == Screen::NewWorld;
        self.opening_world = None;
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
        self.quitting_with_draft = false;
        #[cfg(feature = "gpu-runtime")]
        {
            self.nursery_intro = false;
            self.opening_world = None;
        }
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
        self.selected = 1;
        self.pointer_confirm_armed = false;
        self.release_gate = true;
    }
    fn finish_delete(&mut self) {
        self.screen = self.delete_origin;
        self.selected = 0;
        self.pointer_confirm_armed = false;
        self.release_gate = true;
    }
    #[cfg(feature = "gpu-runtime")]
    fn wait_for_quit(&mut self, destination: PathBuf, tick: alife_core::Tick) {
        self.quit = Some(QuitRequest::Checkpoint { destination, tick });
        self.show_quit_screen(Screen::QuitSaving);
    }
    fn show_quit_screen(&mut self, screen: Screen) {
        self.screen = screen;
        self.selected = 0;
        self.pending = None;
        self.captured = true;
        self.conversation_capture = false;
        self.pointer_confirm_armed = false;
        self.release_gate = true;
    }
    #[cfg(any(feature = "gpu-runtime", test))]
    fn quit_failed(&mut self, ux: &mut Fvr05ProductionUxStateResource, persistence: QuitPersistence, message: String) {
        eprintln!("Save on quit failed: {message}");
        #[cfg(feature = "gpu-runtime")]
        {
            self.quit = None;
            ux.manual_save_rejected = true;
        }
        // The ordinary save banner is hidden behind the quit dialog.
        // Keep the reason tied to the same request even if a prior save finishes.
        self.quit_failure_heading = if super::save_feedback::out_of_space(&message) {
            Some("Free disk space, then try again.\nQuitting now loses unsaved changes.")
        } else if super::save_feedback::file_busy(&message) {
            Some("Save file busy. Try again shortly.\nQuitting now loses unsaved changes.")
        } else {
            None
        };
        ux.last_error = Some(message);
        if persistence == QuitPersistence::Stopped {
            ux.last_action = "Session stopped. Unable to save.".into();
            self.resume_on_close = false;
            self.show_quit_screen(Screen::QuitStopped);
        } else {
            ux.last_action = "Quit save failed. Window remains open.".into();
            self.show_quit_screen(Screen::QuitFailed);
        }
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
            Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete => &self.sanctuary_rows,
            Screen::ConfirmLoad => &CONFIRM_LOAD,
            Screen::ConfirmQuit => &CONFIRM_QUIT,
            Screen::QuitSaving => &QUIT_SAVING,
            Screen::QuitFailed => &QUIT_FAILED,
            Screen::QuitStopped => &QUIT_STOPPED,
            Screen::Stopped => &STOPPED,
            Screen::Recovery => &RECOVERY,
            Screen::Settings | Screen::Closed => &[],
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
        if self.screen != Screen::ConfirmLoad || self.load_phase != LoadPhase::Confirming || self.release_gate {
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
    fn menu_input_blocked(&self) -> bool {
        self.screen != Screen::QuitSaving && self.busy()
    }
    fn busy(&self) -> bool {
        #[cfg(feature = "gpu-runtime")]
        if self.quit.is_some() {
            return true;
        }
        self.sanctuary_busy || matches!(self.load_phase, LoadPhase::Queued | LoadPhase::Applying)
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

#[cfg(test)]
impl MenuShortcuts {
    fn default_keyboard(kb: &ButtonInput<KeyCode>) -> Self {
        Self {
            open_speech: kb.any_just_pressed([KeyCode::Enter, KeyCode::NumpadEnter, KeyCode::KeyY]),
            garden: kb.just_pressed(KeyCode::F6),
            expose: kb.just_pressed(KeyCode::F5),
            quick_save: kb.just_pressed(KeyCode::KeyS),
            quick_load: kb.just_pressed(KeyCode::KeyL),
            map: kb.just_pressed(KeyCode::KeyM),
            ..default()
        }
    }
}

impl MenuState {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn input(
        &mut self,
        kb: &ButtonInput<KeyCode>,
        ld: bool,
        lp: bool,
        fe: bool,
        cur: Option<Vec2>,
        ch: bool,
        clicks: &[(Screen, Action)],
        paused: bool,
        conv: bool,
        avail: LoadAvailability,
    ) -> InputOutcome {
        self.input_with_shortcuts(
            kb,
            ld,
            lp,
            fe,
            cur,
            ch,
            clicks,
            paused,
            conv,
            avail,
            MenuShortcuts::default_keyboard(kb),
        )
    }

    #[allow(clippy::too_many_arguments)]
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
        self.plate_action = None;
        self.garden_action = None;
        let accessible_action = self.accessible_action.take();
        let accessible_focus = self.accessible_focus.take();
        let gated = self.release_gate;
        if gated && !left_down && keyboard.get_pressed().next().is_none() {
            self.release_gate = false;
        }
        self.captured = self.screen != Screen::Closed || self.release_gate || self.busy();
        let conversation_owns_input = conversation_open && !self.screen.owns_quit_input();
        let conv_cap = conversation_owns_input || (self.screen == Screen::Closed && shortcuts.open_speech);
        outcome.opening = conv_cap && !self.conversation_capture;
        self.conversation_capture = conv_cap;
        if !self.initialized {
            self.initialized = true;
            outcome.opening |= self.screen != Screen::Closed;
        }
        #[cfg(feature = "gpu-runtime")]
        if self.native_close_requested && !self.busy() {
            // The OS can ask to close while focus is elsewhere or a modal owns the keyboard.
            // Closing is only a request. Only an explicit Save and quit queues a write.
            self.native_close_requested = false;
            if self.screen.stopped() {
                self.show_quit_screen(Screen::QuitStopped);
                return outcome;
            }
            self.open(paused);
            self.back();
            self.slot_to_load = None;
            self.load_phase = LoadPhase::Idle;
            self.pointer_confirm_armed = false;
            self.release_gate = true;
            self.captured = true;
            self.conversation_capture = false;
            self.show_quit_screen(Screen::ConfirmQuit);
            outcome.opening = true;
            return outcome;
        }
        if self.screen.confirmation() {
            if !confirm_hit || (self.screen == Screen::ConfirmLoad && availability != LoadAvailability::Ready) {
                self.pointer_confirm_armed = false;
            } else if !gated && !left_down {
                self.pointer_confirm_armed = true;
            }
        }
        if conversation_owns_input {
            return outcome;
        }
        if (keyboard.just_pressed(KeyCode::Escape) || shortcuts.gp_back)
            && self.screen == Screen::ConfirmLoad
            && self.load_phase != LoadPhase::Applying
        {
            outcome.resume = self.cancel_load();
            return outcome;
        }
        if self.menu_input_blocked() || gated || self.screen == Screen::Settings {
            return outcome;
        }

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
        if let Some(a @ Action::Sanctuary(_)) = action {
            if let Some(i) = self.rows().iter().position(|r| r.0 == a) {
                self.selected = i;
            }
        }
        if self.screen == Screen::Map
            && (keyboard.just_pressed(KeyCode::Escape) || shortcuts.map || shortcuts.gp_back || shortcuts.gp_map)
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
            action = if shortcuts.gp_open {
                Some(Action::Open)
            } else if shortcuts.garden {
                Some(Action::Garden)
            } else if shortcuts.expose {
                Some(Action::Expose)
            } else if shortcuts.map || shortcuts.gp_map {
                Some(Action::Map)
            } else if shortcuts.quick_load {
                Some(Action::Load)
            } else {
                action
            };
        } else if action.is_none() {
            let prev = self.selected;
            let count = self.rows().len() + if self.screen == Screen::Map { self.map_pins.len() } else { 0 };
            if let Some(f) = accessible_focus.filter(|&i| i < count) {
                self.selected = f;
            }
            let tab = keyboard.just_pressed(KeyCode::Tab);
            let rev = keyboard.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
            if (!shortcuts.editing_seed || tab) && count != 0 {
                if keyboard.just_pressed(KeyCode::ArrowDown)
                    || shortcuts.gp_down
                    || keyboard.just_pressed(KeyCode::ArrowRight)
                    || (tab && !rev)
                {
                    self.selected = (self.selected + 1) % count;
                }
                if keyboard.just_pressed(KeyCode::ArrowUp)
                    || shortcuts.gp_up
                    || keyboard.just_pressed(KeyCode::ArrowLeft)
                    || (tab && rev)
                {
                    self.selected = (self.selected + count - 1) % count;
                }
            }
            let activate = (fresh_enter && keyboard.any_just_pressed([KeyCode::Enter, KeyCode::NumpadEnter]))
                || shortcuts.gp_confirm;
            if activate && (!self.screen.confirmation() || (self.selected == prev && !left_pressed)) {
                action = if self.screen == Screen::Map && shortcuts.map_cursor && self.selected == prev {
                    Some(Action::MapCursor)
                } else {
                    self.rows().get(self.selected).map(|r| r.0).or_else(|| {
                        self.map_pins.get(self.selected.saturating_sub(self.rows().len())).copied().map(Action::MapPin)
                    })
                };
            }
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
                && self.selected == prev
                && matches!(self.screen, Screen::Main | Screen::Speed | Screen::Photos | Screen::Garden)
            {
                match (shortcuts.quick_save, shortcuts.quick_load) {
                    (true, false) => action = Some(Action::Save),
                    (false, true) => action = Some(Action::Load),
                    _ => {}
                }
            }
        }
        if self.screen.owns_quit_input() {
            match (self.screen, action) {
                (Screen::ConfirmQuit, Some(Action::Back)) => {
                    outcome.resume = Some(self.close(false));
                    self.conversation_capture = conversation_open;
                }
                (Screen::QuitSaving | Screen::QuitFailed, Some(Action::Back)) => {
                    // Cancel only the exit. An authorized write can still be in flight.
                    #[cfg(feature = "gpu-runtime")]
                    {
                        self.quit = None;
                    }
                    if conversation_open {
                        outcome.resume = Some(self.close(false));
                        self.conversation_capture = true;
                    } else {
                        self.back();
                        self.release_gate = true;
                    }
                }
                (Screen::ConfirmQuit | Screen::QuitFailed, Some(Action::Quit)) => self.pending = Some(Action::Quit),
                (Screen::QuitStopped, Some(Action::Back)) => self.show_quit_screen(Screen::Stopped),
                (Screen::Stopped, Some(Action::Quit)) => self.show_quit_screen(Screen::QuitStopped),
                (Screen::Stopped, Some(Action::Worlds)) => {
                    // A terminal owner may inspect durable alternatives, but
                    // must never enter editable Worlds or resume simulation.
                    self.show_quit_screen(if availability == LoadAvailability::Ready && !conversation_open {
                        Screen::Worlds
                    } else {
                        Screen::Recovery
                    });
                }
                (Screen::Recovery, Some(Action::Back)) => self.show_quit_screen(Screen::Stopped),
                (Screen::ConfirmQuit | Screen::QuitFailed | Screen::QuitStopped, Some(Action::DiscardAndQuit)) => {
                    outcome.discard_and_quit = true;
                }
                _ => {}
            }
            return outcome;
        }
        match action {
            Some(Action::Quit) => self.show_quit_screen(Screen::ConfirmQuit),
            Some(Action::DiscardAndQuit) => {}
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
            Some(Action::Play) => {
                #[cfg(feature = "gpu-runtime")]
                {
                    outcome.first_play = self.nursery_intro;
                }
                outcome.resume = Some(self.close(true));
            }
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
                a
                @ (Action::PreviousBed | Action::NextBed | Action::NextReadyBed | Action::VisitBed | Action::FindSoil),
            ) => self.garden_action = Some(a),
            Some(Action::Map) => {
                self.open(paused);
                outcome.opening = true;
                self.screen = Screen::Map;
                self.selected = 0;
            }
            Some(a @ (Action::MapFilter(_) | Action::MapPin(_) | Action::MapCursor)) => self.map_action = Some(a),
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
            Some(Action::Back) if self.screen == Screen::Map => outcome.resume = Some(self.close(false)),
            Some(Action::Back) if self.screen == Screen::ConfirmDelete => self.finish_delete(),
            Some(Action::Back) => self.back(),
            Some(a) => self.pending = Some(a),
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
#[cfg(feature = "gpu-runtime")]
pub(crate) fn quit_captures_input(state: &MenuState) -> bool {
    state.screen.owns_quit_input() || state.native_close_requested || state.pending == Some(Action::Quit)
}
pub(super) fn settings_open(state: &MenuState) -> bool {
    state.screen == Screen::Settings
}
#[cfg(feature = "gpu-runtime")]
pub(crate) fn captures_input(state: Option<Res<MenuState>>) -> bool {
    state.is_some_and(|s| captures_input_state(&s))
}
pub(crate) fn captures_input_state(state: &MenuState) -> bool {
    state.captured || state.screen != Screen::Closed || state.busy()
}
pub(super) fn world_input_allowed(state: Option<Res<MenuState>>) -> bool {
    !state.is_some_and(|s| s.captured || is_open(&s) || s.conversation_capture)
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
#[derive(Component)]
struct SaveHeading(Screen);
#[derive(Component)]
struct MainHint(Action);

fn main_hint(action: Action) -> Option<&'static str> {
    match action {
        Action::Play => Some("Enter this island"),
        Action::Continue => Some("Checking saves…"),
        Action::Worlds => Some("Browse saves"),
        Action::NewWorld => Some("Set up an island"),
        Action::Save => Some("Save this island"),
        Action::Load => Some("Reload this island"),
        _ => None,
    }
}

#[cfg(feature = "gpu-runtime")]
#[derive(Component)]
struct OpeningTip;

#[cfg(feature = "gpu-runtime")]
fn opening_tip(world: &World, heading: &str) -> Option<&'static str> {
    // The save warning has priority and uses the same space below the title.
    if heading.contains('\n')
        || !world.resource::<MenuState>().nursery_intro
        || world.resource::<Fvr05ProductionUxStateResource>().debug_mode
    {
        return None;
    }
    let frame = &world.get_resource::<LiveBrainPresentationFrameResource>()?.current;
    if frame.authoritative_world_tick.raw() != 0
        || !frame.organisms().any(|r| status_hud::valid_row(r.world_entity_id, r.organism_id, r))
    {
        return None;
    }
    let settings = world.get_resource::<super::settings_runtime::PlayerSettingsState>().map(|s| s.live_preview());
    if settings.is_some_and(|s| !s.gameplay.contextual_hints || !s.interface.show_creature_panel) {
        return None;
    }
    Some(if settings.is_some_and(|s| !s.interface.show_care_dock) {
        "Click a creature to see its needs."
    } else {
        "Click a creature to see its needs.\nClick the apple to choose food."
    })
}

// The visible warning and the dialog announced to screen readers must describe
// the same selection. Refresh only when entering a screen or a scan completes.
fn set_save_heading(world: &mut World, screen: Screen, heading: &str) {
    #[cfg(feature = "gpu-runtime")]
    let tip = if screen == Screen::Main {
        let tip = opening_tip(world, heading);
        for (mut node, mut text) in world.query_filtered::<(&mut Node, &mut Text), With<OpeningTip>>().iter_mut(world) {
            set_display_if_changed(&mut node, if tip.is_some() { Display::Flex } else { Display::None });
            let next = tip.unwrap_or_default();
            if text.0 != next {
                text.0 = next.to_owned();
            }
        }
        tip
    } else {
        None
    };
    for (marker, mut text) in world.query::<(&SaveHeading, &mut Text)>().iter_mut(world) {
        if marker.0 == screen && text.0 != heading {
            text.0 = heading.to_owned();
        }
    }
    for (panel, mut node) in world.query::<(&MenuPanel, &mut AccessibilityNode)>().iter_mut(world) {
        if panel.0 != screen {
            continue;
        }
        if node.label() != Some(heading) {
            node.set_label(heading);
        }
        #[cfg(feature = "gpu-runtime")]
        if screen == Screen::Main && node.description() != tip {
            if let Some(tip) = tip {
                node.set_description(tip);
            } else {
                node.clear_description();
            }
        }
    }
}

pub(super) fn install(app: &mut App, summary: &ProductionVoxelLaunchSummary) {
    let mut state = MenuState::default();
    if !summary.record_performance && !super::renderer_benchmark::enabled() {
        state.open(summary.ui_settings.paused);
    }
    #[cfg(debug_assertions)]
    if std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some() {
        match std::env::var("ALIFE_GRAPHICS_CAPTURE_MENU").as_deref() {
            Ok("worlds") => state.screen = Screen::NewWorld,
            Ok("settings") => state.screen = Screen::Settings,
            Ok("kinship" | "play") => state.screen = Screen::Closed,
            _ => {}
        }
    }
    #[cfg(feature = "gpu-runtime")]
    {
        state.nursery_intro = state.screen == Screen::Main;
    }
    app.insert_resource(state)
        .init_resource::<sanctuary::Shelf>()
        .init_resource::<island_map::Atlas>()
        .init_resource::<island_map::Glide>();
    spawn_ui(app.world_mut());
    field_camera::install(app);
    #[cfg(feature = "gpu-runtime")]
    if !summary.dry_run {
        app.add_systems(PreUpdate, native_close::collect_requests);
    }
    app.add_systems(Update, handle_input.in_set(ProductionVoxelPresentationSet::Input)).add_systems(
        Update,
        (sync_ui, (adapt_layout, island_map::sync).after(sync_ui)).in_set(ProductionVoxelPresentationSet::RootReaders),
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
        width: Val::Px(256.0),
        padding: UiRect::all(Val::Px(14.0)),
        border: UiRect::all(Val::Px(2.0)),
        border_radius: BorderRadius::all(Val::Px(12.0)),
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
        border_radius: BorderRadius::all(Val::Px(8.0)),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    }
}
fn accessible(role: Role, label: &str) -> AccessibilityNode {
    let mut node = accesskit::Node::new(role);
    node.set_label(label);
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
    watch: Handle<Image>,
    water: Handle<Image>,
    pick: Handle<Image>,
    sow: Handle<Image>,
}

impl MenuGlyphs {
    fn load(world: &mut World) -> Self {
        world.init_resource::<Assets<Image>>();
        let mut l = |png: &[u8]| care_dock::decode_png(world, png);
        Self {
            visit: l(include_bytes!("../../../../assets/ui/orchard/return.png")),
            watch: l(include_bytes!("../../../../assets/ui/orchard/watch.png")),
            water: l(include_bytes!("../../../../assets/ui/orchard/water.png")),
            pick: l(include_bytes!("../../../../assets/ui/orchard/pick.png")),
            sow: l(include_bytes!("../../../../assets/ui/orchard/sow.png")),
            shutter: l(include_bytes!("../../../../assets/ui/field_camera/shutter.png")),
            earlier: l(include_bytes!("../../../../assets/ui/kinship/previous.png")),
            later: l(include_bytes!("../../../../assets/ui/kinship/next.png")),
            play: l(include_bytes!("../../../../assets/ui/status_hud/playing.png")),
            fast: l(include_bytes!("../../../../assets/ui/status_hud/fast.png")),
            pause: l(include_bytes!("../../../../assets/ui/status_hud/paused.png")),
            back: l(include_bytes!("../../../../assets/ui/speech_composer/cancel.png")),
            accept: l(include_bytes!("../../../../assets/ui/speech_composer/send.png")),
            warning: l(include_bytes!("../../../../assets/ui/status_hud/warning.png")),
            pending: l(include_bytes!("../../../../assets/ui/care_dock/pending.png")),
            saved: l(include_bytes!("../../../../assets/ui/care_dock/placement.png")),
        }
    }
    fn action(&self, action: Action) -> &Handle<Image> {
        match action {
            Action::Expose => &self.shutter,
            Action::Older | Action::PreviousBed => &self.earlier,
            Action::Newer | Action::NextBed => &self.later,
            Action::NextReadyBed => &self.watch,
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
    for (screen, title, rows) in [
        (Screen::Main, "Menu", MAIN.as_slice()),
        (Screen::Speed, "Speed", SPEED.as_slice()),
        (Screen::Settings, "Settings", &[][..]),
        (Screen::Photos, "Your field photographs", PHOTOS.as_slice()),
        (Screen::Garden, "Map of your planted garden", GARDEN.as_slice()),
        (Screen::Map, "Island map", MAP.as_slice()),
        (Screen::ConfirmLoad, LOAD_WARNING, CONFIRM_LOAD.as_slice()),
        (Screen::ConfirmQuit, "Quit Qualia?\nUnsaved changes will be lost.", CONFIRM_QUIT.as_slice()),
        (Screen::QuitSaving, QUIT_PROGRESS, QUIT_SAVING.as_slice()),
        (Screen::QuitFailed, QUIT_WARNING, QUIT_FAILED.as_slice()),
        (Screen::QuitStopped, STOPPED_WARNING, QUIT_STOPPED.as_slice()),
        (Screen::Stopped, STOPPED_NOTICE, STOPPED.as_slice()),
        (Screen::Recovery, RECOVERY_NOTICE, RECOVERY.as_slice()),
    ] {
        world
            .spawn((
                Name::new("Menu modal"),
                MenuRoot(screen),
                Visibility::Hidden,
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
                    accessible(Role::Dialog, title),
                    panel_node(),
                    BackgroundColor(paper::PAPER),
                    BorderColor::all(paper::WALNUT),
                ))
                .with_children(|panel| {
                    match screen {
                        Screen::Settings => settings_ui::mount(panel),
                        Screen::Map => {
                            island_map::mount(panel);
                            return;
                        }
                        Screen::Main => {
                            panel.spawn((
                                SaveHeading(screen),
                                paper::text("Sanctuary", 20.0),
                                Node { width: Val::Percent(100.0), ..default() },
                                TextLayout::justify(Justify::Center),
                            ));
                            #[cfg(feature = "gpu-runtime")]
                            panel.spawn((
                                OpeningTip,
                                paper::text("", 13.0),
                                Node { display: Display::None, width: Val::Percent(100.0), ..default() },
                                TextLayout::justify(Justify::Center),
                            ));
                        }
                        Screen::Garden => garden_survey::mount(panel, &glyphs.sow),
                        Screen::Photos => field_camera::paper(panel, &glyphs.shutter),
                        Screen::Recovery | Screen::QuitFailed => {
                            panel.spawn((
                                SaveHeading(screen),
                                paper::text(title, 16.0),
                                Node { width: Val::Percent(100.0), ..default() },
                                TextLayout::justify(Justify::Center),
                            ));
                        }
                        Screen::ConfirmQuit | Screen::QuitSaving | Screen::QuitStopped | Screen::Stopped => {
                            panel.spawn((
                                SaveHeading(screen),
                                paper::text(title, 16.0),
                                Node { width: Val::Percent(100.0), ..default() },
                                TextLayout::justify(Justify::Center),
                            ));
                        }
                        Screen::ConfirmLoad => {
                            panel.spawn((
                                Name::new("Load warning: current world replacement and unsaved changes"),
                                LoadWarning,
                                ImageNode::new(glyphs.warning.clone()).with_color(paper::CORAL),
                                accessible(Role::Image, "Unsaved changes will be lost."),
                                Node {
                                    height: Val::Px(36.0),
                                    width: Val::Px(36.0),
                                    align_self: AlignSelf::Center,
                                    flex_shrink: 0.0,
                                    ..default()
                                },
                            ));
                            panel.spawn((
                                SaveHeading(screen),
                                paper::text(LOAD_WARNING, 16.0),
                                Node { width: Val::Percent(100.0), ..default() },
                                TextLayout::justify(Justify::Center),
                            ));
                        }
                        _ => {}
                    }
                    for (index, &(action, label)) in rows.iter().enumerate() {
                        let a11y_lbl =
                            if action == Action::ConfirmLoad { "Load and discard unsaved changes" } else { label };
                        let hint = main_hint(action).filter(|_| screen == Screen::Main);
                        let mut access = accessible(Role::Button, a11y_lbl);
                        let mut button = button_node();
                        if let Some(description) = hint {
                            access.set_description(description);
                            button.flex_direction = FlexDirection::Column;
                        }
                        panel
                            .spawn((
                                Name::new(a11y_lbl),
                                UiPointer::None,
                                FocusPolicy::Block,
                                access,
                                MenuButton { screen, action, index },
                                button,
                                BackgroundColor(paper::WELL),
                                BorderColor::all(paper::STONE),
                            ))
                            .with_children(|b| {
                                if matches!(
                                    action,
                                    Action::OneX | Action::TwoX | Action::FourX | Action::Max | Action::Focus
                                ) {
                                    b.spawn((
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
                                    b.spawn(paper::text(label, 16.0));
                                    if let Some(description) = hint {
                                        b.spawn((MainHint(action), paper::text(description, 13.0)))
                                            .insert(TextColor(paper::WALNUT));
                                    }
                                } else {
                                    let mut ic = b.spawn((
                                        ImageNode::new(glyphs.action(action).clone()).with_color(paper::INK),
                                        Node { width: Val::Px(24.0), height: Val::Px(24.0), ..default() },
                                    ));
                                    if screen == Screen::Photos {
                                        ic.insert(field_camera::PlateControl(action));
                                    } else if action == Action::NextReadyBed {
                                        ic.insert(garden_survey::ReadyPreview);
                                    }
                                    if let Some(text) = garden_label(action) {
                                        b.spawn((
                                            GardenLabel::Inline(action),
                                            paper::text(text, 14.),
                                            TextLayout::no_wrap(),
                                        ));
                                    }
                                }
                            });
                    }
                    panel.spawn((
                        Status,
                        ImageNode::new(glyphs.pending.clone()),
                        Visibility::Hidden,
                        Node {
                            width: if screen == Screen::Main { Val::Percent(5.0) } else { Val::Px(22.0) },
                            height: if screen == Screen::Main { Val::Auto } else { Val::Px(22.0) },
                            aspect_ratio: Some(1.0),
                            position_type: PositionType::Absolute,
                            bottom: if screen == Screen::Main { Val::Percent(4.0) } else { Val::Px(-30.0) },
                            right: if screen == Screen::Main { Val::Percent(6.0) } else { Val::Auto },
                            align_self: AlignSelf::Center,
                            ..default()
                        },
                    ));
                });
            });
    }
    let controls: Vec<_> = world.query::<(Entity, &MenuButton)>().iter(world).map(|(e, b)| (e, b.action)).collect();
    for (entity, action) in controls {
        let lbl = match action {
            Action::PreviousBed => "Previous Bed",
            Action::NextBed => "Next Bed",
            Action::Expose => "Take Photo",
            Action::Older => "Previous",
            Action::Newer => "Next",
            _ => match garden_label(action) {
                Some(text) => text,
                None => continue,
            },
        };
        let tip = paper::tooltip(world, entity, lbl, false);
        if action == Action::NextReadyBed {
            // Keep the destination and its gesture available even beside the full label.
            world.entity_mut(tip).insert(garden_survey::ReadyPreview);
        } else if garden_label(action).is_some() {
            let parent = world.get::<ChildOf>(tip).unwrap().parent();
            world.entity_mut(parent).insert(GardenLabel::Hover);
        }
    }
    world.insert_resource(glyphs);
}

fn load_availability(
    #[cfg_attr(not(feature = "gpu-runtime"), allow(unused_variables))] world: &World,
) -> LoadAvailability {
    #[cfg(feature = "gpu-runtime")]
    if let Some(rt) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() {
        if world.get_resource::<ProductionGpuBrainTickScheduleResource>().is_some_and(|s| s.performance_failed()) {
            return LoadAvailability::Unavailable;
        }
        return runtime_load_availability(Some(&rt.runtime));
    }
    LoadAvailability::Unavailable
}
#[cfg(feature = "gpu-runtime")]
fn runtime_load_availability(rt: Option<&crate::GpuLiveBrainRuntime>) -> LoadAvailability {
    match QuitPersistence::observe(rt) {
        QuitPersistence::Idle => LoadAvailability::Ready,
        QuitPersistence::Active => LoadAvailability::Busy,
        QuitPersistence::Stopped => LoadAvailability::Unavailable,
    }
}
#[cfg(feature = "gpu-runtime")]
pub(super) fn load_application_available(world: &World) -> bool {
    load_availability(world) == LoadAvailability::Ready
}

pub(crate) fn handle_input(world: &mut World) {
    // Persistence can fail on the worker between input frames. Never let a
    // simultaneous Stay or Retry resume a failed session or submit another save.
    #[cfg(feature = "gpu-runtime")]
    if matches!(world.resource::<MenuState>().screen, Screen::QuitSaving | Screen::QuitFailed)
        && QuitPersistence::observe(world.get_non_send::<ProductionGpuBrainRuntimeResource>().map(|r| &r.runtime))
            == QuitPersistence::Stopped
    {
        report_quit_failure(world, "Runtime stopped while saving on quit".into());
    }
    let availability = load_availability(world);
    // A restored Completed sleeper can own the writer on the very first
    // frame. Take the baseline before that drain or any paused player edit.
    #[cfg(feature = "gpu-runtime")]
    if !world.resource::<MenuState>().initialized
        && world.resource::<MenuState>().screen == Screen::Main
        && availability != LoadAvailability::Unavailable
    {
        let opening = OpeningWorld::capture(world);
        world.resource_mut::<MenuState>().opening_world = opening;
    }
    handle_input_with_availability(world, availability);
    // Stay cancels the exit above, even on the frame the writer returns.
    // Recheck the original baseline now, before UX can submit a new save.
    #[cfg(feature = "gpu-runtime")]
    if matches!(world.resource::<MenuState>().quit, Some(QuitRequest::DrainOpening | QuitRequest::VerifyOpening(_))) {
        match availability {
            LoadAvailability::Busy => return,
            LoadAvailability::Unavailable => {
                report_quit_failure(world, "Runtime unavailable while finishing the opening checkpoint".into());
                return;
            }
            LoadAvailability::Ready => {}
        }
        let mut menu = world.resource_mut::<MenuState>();
        if let Some(QuitRequest::VerifyOpening(task)) = &mut menu.quit {
            use bevy::tasks::{block_on, poll_once};
            use sanctuary::OpeningSave;
            match block_on(poll_once(task)) {
                None => return,
                Some(OpeningSave::Unreadable(error)) => {
                    // Keep the baseline for Retry. A lock alone must never cause a write.
                    report_quit_failure(world, format!("Could not verify the current Island: {error}"));
                    return;
                }
                // A missing or invalid save still needs the live owner's guarded repair path.
                Some(OpeningSave::Damaged) => menu.opening_world = None,
                Some(OpeningSave::Verified) => {
                    if let Some(opening) = &mut menu.opening_world {
                        opening.recheck_save = false;
                    }
                }
            }
        }
        menu.quit = None;
        menu.back();
        menu.pending = Some(Action::Quit);
    }
    #[cfg(feature = "gpu-runtime")]
    if matches!(world.resource::<MenuState>().pending, Some(Action::Save | Action::Quit)) {
        let mut menu = world.resource_mut::<MenuState>();
        let cold_quit = menu.pending == Some(Action::Quit)
            && matches!(menu.screen, Screen::Main | Screen::ConfirmQuit | Screen::QuitFailed)
            && !menu.busy();
        if cold_quit && availability == LoadAvailability::Busy && menu.opening_world.is_some() {
            // Paused persistence already drives this writer. A manual request
            // would retire its journal and give the launcher a new timestamp.
            menu.quit = Some(QuitRequest::DrainOpening);
            menu.show_quit_screen(Screen::QuitSaving);
            return;
        }
        let opening = menu.opening_world.take();
        if let Some(opening) =
            opening.filter(|w| cold_quit && availability == LoadAvailability::Ready && w.unchanged(world))
        {
            if opening.recheck_save {
                let task = sanctuary::recheck_opening(world.resource());
                let mut menu = world.resource_mut::<MenuState>();
                // Keep the original signature through Stay, Retry or an edit during the read.
                menu.opening_world = Some(opening);
                menu.quit = Some(QuitRequest::VerifyOpening(task));
                menu.show_quit_screen(Screen::QuitSaving);
                return;
            }
            // A launcher restore is not a player save. Republishing it here
            // would replace the player's most recent Continue choice.
            world.resource_mut::<MenuState>().pending = None;
            world.write_message(AppExit::Success);
            return;
        }
    }
    // After a disconnect only the menu may still be runnable. Do not leave a
    // close request queued for a UX system that needs the missing runtime.
    #[cfg(feature = "gpu-runtime")]
    if world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_none()
        && world.resource::<MenuState>().pending == Some(Action::Quit)
    {
        report_quit_failure(world, "GPU runtime unavailable during quit".into());
    }
}

fn handle_input_with_availability(world: &mut World, availability: LoadAvailability) {
    let before = world.resource::<MenuState>().screen;
    if world.contains_resource::<sanctuary::Shelf>() {
        sanctuary::prepare_for_input(world);
    }
    let primary = world
        .query_filtered::<(Entity, &Window), With<PrimaryWindow>>()
        .iter(world)
        .next()
        .map(|(id, w)| (id, w.focused));
    let focused = primary.is_none_or(|(_, f)| f);
    let debug_mode = world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|ux| ux.debug_mode);
    // Avoid cloning ButtonInput<KeyCode> on the normal focused non-debug hot path.
    let filtered_kb = if !focused {
        Some(ButtonInput::<KeyCode>::default())
    } else if debug_mode {
        let mut kb = world.resource::<ButtonInput<KeyCode>>().clone();
        kb.clear_just_pressed(KeyCode::KeyM);
        Some(kb)
    } else {
        None
    };

    let (left_down, left_pressed) = {
        let m = world.resource::<ButtonInput<MouseButton>>();
        (focused && m.pressed(MouseButton::Left), focused && m.just_pressed(MouseButton::Left))
    };
    #[cfg(feature = "gpu-runtime")]
    let conversation_open =
        world.get_resource::<ProductionConversationLineageUiState>().is_some_and(|s| s.captures_menu_input());
    #[cfg(not(feature = "gpu-runtime"))]
    let conversation_open = false;

    let mut clicks = if left_pressed {
        world
            .query::<(&MenuButton, Ref<UiPointer>)>()
            .iter(world)
            .filter(|(_, i)| i.is_changed() && **i == UiPointer::Pressed)
            .map(|(b, _)| (b.screen, b.action))
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    {
        let mut state = world.resource_mut::<MenuState>();
        if let Some(a) = state.deferred_shortcut.take() {
            if focused && !conversation_open && !is_open(&state) && !is_captured(&state) {
                clicks.push((Screen::Closed, a));
            }
        }
    }
    if let Some(a) = world.get_resource::<HudInput>().and_then(|i| match i.action {
        Some(Control::Menu) => Some(Action::Open),
        Some(Control::Garden) => Some(Action::Garden),
        Some(Control::Photos) => Some(Action::Photos),
        Some(Control::Map) => Some(Action::Map),
        _ => None,
    }) {
        clicks.push((Screen::Closed, a));
    }
    if !focused {
        clicks.clear();
    }

    world.resource_scope(|world, mut state: Mut<MenuState>| {
        let (mut action, mut focus_index) = (None, None);
        let screen_before = state.screen;
        if let Some(messages) = world.get_resource::<Messages<ActionRequest>>() {
            for req in state.accessible_reader.read(messages) {
                if !focused || (conversation_open && !screen_before.owns_quit_input()) {
                    continue;
                }
                let Some(btn) = Entity::try_from_bits(req.0.target_node.0)
                    .and_then(|id| world.get::<MenuButton>(id))
                    .filter(|b| b.screen == screen_before)
                else {
                    continue;
                };
                match req.0.action {
                    AccessibleAction::Focus if !matches!(screen_before, Screen::Settings | Screen::Closed) => {
                        focus_index = Some(btn.index)
                    }
                    AccessibleAction::Click if action.is_none() || screen_before.cancels(btn.action) => {
                        action = Some(btn.action)
                    }
                    _ => {}
                }
            }
        }
        state.accessible_action = action;
        state.accessible_focus = focus_index;
    });

    #[cfg(feature = "gpu-runtime")]
    let paused = world.get_resource::<ProductionGpuBrainTickScheduleResource>().map_or_else(
        || world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|u| u.settings.paused),
        |s| s.is_paused(),
    );
    #[cfg(not(feature = "gpu-runtime"))]
    let paused = world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|u| u.settings.paused);

    // A close request can arrive after the window has already lost focus.
    let paused = paused && !world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|u| u.focus_suspended);
    let active_screen = world.resource::<MenuState>().screen;
    let cursor =
        (focused && (active_screen.confirmation() || active_screen == Screen::Map)).then(|| ui_cursor(world)).flatten();
    let confirm_hit = active_screen.confirmation()
        && cursor.is_some_and(|cur| {
            world.query::<(&MenuButton, &ComputedNode, &bevy::ui::UiGlobalTransform)>().iter(world).any(|(b, n, tf)| {
                b.screen == active_screen && b.action.requires_pointer_confirmation() && n.contains_point(*tf, cur)
            })
        });
    let map_cursor = world.get_resource::<island_map::Atlas>().is_some_and(|a| a.cursor_uv.is_some());
    let editing_seed = world.get_resource::<sanctuary::Shelf>().is_some_and(|s| s.edit_seed);

    let shortcuts = {
        let kb = filtered_kb.as_ref().unwrap_or_else(|| world.resource::<ButtonInput<KeyCode>>());
        let ps = world.get_resource::<super::settings_runtime::PlayerSettingsState>();
        // Desktop chords such as Ctrl+L or Alt+M must not open a world panel.
        let pressed_act =
            |a| !super::ux_input::system_chord(kb) && super::settings_runtime::is_action_just_pressed(ps, kb, a);
        use crate::player_settings::{GameAction as GA, GamepadAction as GPA};
        let mut s = MenuShortcuts {
            open_speech: pressed_act(GA::OpenSpeech) || pressed_act(GA::OpenFamily),
            map: pressed_act(GA::OpenMap),
            garden: pressed_act(GA::GardenSurvey),
            expose: pressed_act(GA::PhotoShutter),
            quick_save: pressed_act(GA::QuickSave),
            quick_load: pressed_act(GA::QuickLoad),
            map_cursor,
            editing_seed,
            ..default()
        };
        let gp_btn = |a, def| {
            ps.map_or(Some(def), |st| {
                st.draft.controller.button_for(a).map(super::settings_runtime::bindable_to_gamepad_button)
            })
        };
        use bevy::input::gamepad::GamepadButton as GB;
        let (open_b, conf_b, back_b, map_b) = (
            gp_btn(GPA::OpenMenu, GB::Start),
            gp_btn(GPA::Confirm, GB::South),
            gp_btn(GPA::Back, GB::East),
            gp_btn(GPA::OpenMap, GB::Select),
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
            s.gp_open |= open_b.is_some_and(|b| pad.just_pressed(b));
            s.gp_confirm |= conf_b.is_some_and(|b| pad.just_pressed(b));
            s.gp_back |= back_b.is_some_and(|b| pad.just_pressed(b));
            s.gp_map |= map_b.is_some_and(|b| pad.just_pressed(b));
            let nav = |b| ![conf_b, back_b, open_b, map_b].contains(&Some(b)) && pad.just_pressed(b);
            s.gp_up |= nav(GB::DPadUp);
            s.gp_down |= nav(GB::DPadDown);
        }
        let mut state = world.resource_mut::<MenuState>();
        if state.nav_stick_held && stick_y.abs() <= 0.4 {
            state.nav_stick_held = false;
        } else if !state.nav_stick_held && stick_y.abs() >= 0.6 {
            state.nav_stick_held = true;
            if focused {
                s.gp_up |= stick_y > 0.0;
                s.gp_down |= stick_y < 0.0;
            }
        }
        s
    };

    let (screen_before, selected_before) = {
        let m = world.resource::<MenuState>();
        (m.screen, m.selected)
    };
    let mut outcome = world.resource_scope(|world, mut state: Mut<MenuState>| {
        let kb = filtered_kb.as_ref().unwrap_or_else(|| world.resource::<ButtonInput<KeyCode>>());
        let mut fresh_enter = false;
        if let Some(messages) = world.get_resource::<Messages<KeyboardInput>>() {
            for msg in state.key_reader.read(messages) {
                fresh_enter |= matches!(msg.key_code, KeyCode::Enter | KeyCode::NumpadEnter)
                    && primary.is_none_or(|(id, _)| msg.window == id)
                    && kb.just_pressed(msg.key_code)
                    && msg.state == ButtonState::Pressed
                    && !msg.repeat;
            }
        }
        state.input_with_shortcuts(
            kb,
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

    if world.resource::<MenuState>().pending == Some(Action::Continue)
        && world.get_resource::<sanctuary::Shelf>().is_some_and(|s| !s.available(Action::Continue))
    {
        world.resource_mut::<MenuState>().pending = None;
    }
    if world.resource::<MenuState>().plate_action == Some(Action::Expose)
        && world.get_resource::<field_camera::Shelf>().is_some_and(|s| !s.available_in_mode(Action::Expose, debug_mode))
    {
        world.resource_mut::<MenuState>().plate_action = None;
    }
    if world.resource::<MenuState>().screen == Screen::Map && world.resource::<MenuState>().selected != selected_before
    {
        if let Some(mut atlas) = world.get_resource_mut::<island_map::Atlas>() {
            atlas.focus_row();
        }
    }
    if screen_before != Screen::Settings {
        let now = world.resource::<MenuState>();
        let cue = if screen_before == Screen::Closed && now.screen != Screen::Closed && outcome.opening {
            Some(super::sanctuary_audio::AudioCue::UiClick)
        } else if screen_before != Screen::Closed && now.screen == Screen::Closed {
            Some(super::sanctuary_audio::AudioCue::UiBack)
        } else if now.screen != screen_before || now.pending.is_some() {
            Some(super::sanctuary_audio::AudioCue::UiClick)
        } else if now.selected != selected_before {
            Some(super::sanctuary_audio::AudioCue::UiNavigate)
        } else {
            None
        };
        if let Some(c) = cue {
            if let Some(mut q) = world.get_resource_mut::<super::sanctuary_audio::AudioEventQueue>() {
                q.push(c);
            }
        }
    }
    garden_survey::handle(world, &mut outcome, focused);
    let screen_after = world.resource::<MenuState>().screen;
    if screen_before != Screen::Settings && screen_after == Screen::Settings {
        settings_ui::on_enter_settings(world);
    } else if screen_before == Screen::Settings {
        settings_ui::handle_input(world);
    }
    island_map::handle(world, &mut outcome, focused, left_pressed, cursor);
    if world.contains_resource::<sanctuary::Shelf>() {
        sanctuary::handle(
            world,
            before,
            selected_before,
            &mut outcome,
            availability,
            focused && !conversation_open,
            shortcuts,
        );
    }
    #[cfg(feature = "gpu-runtime")]
    if before != world.resource::<MenuState>().screen
        && matches!(world.resource::<MenuState>().screen, Screen::Map | Screen::Photos)
        && world.contains_resource::<Messages<spatial_audio::Cue>>()
    {
        world.write_message(spatial_audio::Cue::interface(spatial_audio::Sound::Paper));
    }

    #[cfg(feature = "gpu-runtime")]
    // Automatic follow is on by default. It controls the target, while
    // the starting lens determines how large the residents appear.
    if outcome.first_play
        && world
            .get_resource::<LiveBrainPresentationFrameResource>()
            .is_some_and(|frame| frame.current.authoritative_world_tick.raw() == 0)
        && world.get_resource::<creature_grounding::SelectedTerrain>().is_some_and(|t| island::is_v2(&t.0))
        && !world.get_resource::<god_hand::HandInteraction>().is_some_and(|hand| hand.held.is_some())
    {
        for mut lens in world.query_filtered::<&mut Projection, With<Fvr03ProductionVoxelCamera>>().iter_mut(world) {
            camera_navigation::frame_nursery(&mut lens);
        }
    }
    let InputOutcome { opening, resume, load_error, discard_and_quit, .. } = outcome;
    if discard_and_quit {
        world.write_message(AppExit::Success);
        return;
    }
    if let Some(err) = load_error {
        let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
        ux.last_error = Some(err.into());
        ux.last_action = "Load unavailable".into();
    }
    #[cfg(feature = "gpu-runtime")]
    if world.resource::<MenuState>().load_phase != LoadPhase::Queued {
        if let Some(mut req) = world.get_resource_mut::<ProductionRuntimeLoadRequest>() {
            req.take();
        }
    }
    if opening {
        if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
            ux.pending_food_move = None;
        }
        god_hand::cancel_for_menu(world);
    }
    apply_menu_pause(world, resume);
    if !focused {
        world.resource_mut::<MenuState>().captured = true;
    }
    if world.resource::<MenuState>().captured || world.resource::<MenuState>().conversation_capture {
        if let Some(mut wheel) = world.get_resource_mut::<Messages<bevy::input::mouse::MouseWheel>>() {
            wheel.clear();
        }
    }
}

fn apply_menu_pause(world: &mut World, resume: Option<bool>) {
    let modal = world.resource::<MenuState>().screen != Screen::Closed;
    let prior_pause = !world.resource::<MenuState>().resume_on_close;
    let away = world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|u| u.focus_suspended);
    #[cfg(feature = "gpu-runtime")]
    if let Some(mut sched) = world.get_resource_mut::<ProductionGpuBrainTickScheduleResource>() {
        if modal || away || resume == Some(false) {
            sched.pause_for_menu();
        } else if resume == Some(true) && sched.is_paused() {
            sched.toggle_playback();
        }
    }
    if modal || resume.is_some() {
        if let Some(mut ux) = world.get_resource_mut::<Fvr05ProductionUxStateResource>() {
            ux.menu_saved_pause = modal.then_some(prior_pause);
            ux.settings.paused = modal || resume == Some(false) || ux.focus_suspended;
        }
    }
}

/// The startup recovery picker already confirmed and admitted this world.
/// Consume the initial menu, retaining the launch pause and input release gate.
#[cfg(feature = "gpu-runtime")]
pub(crate) fn finish_cold_load(world: &mut World) {
    let resume = {
        let mut menu = world.resource_mut::<MenuState>();
        if menu.screen != Screen::Main || menu.busy() {
            return;
        }
        menu.offered_save = None;
        menu.finish_load();
        menu.close(false)
    };
    apply_menu_pause(world, Some(resume));
}

fn ui_cursor(world: &mut World) -> Option<Vec2> {
    let cur = world.query_filtered::<&Window, With<PrimaryWindow>>().iter(world).next()?.physical_cursor_position()?;
    let off = world
        .query_filtered::<&bevy::ui::ComputedUiTargetCamera, With<MenuRoot>>()
        .iter(world)
        .find_map(bevy::ui::ComputedUiTargetCamera::get)
        .and_then(|e| world.get::<Camera>(e))
        .and_then(|c| c.viewport.as_ref())
        .map_or(Vec2::ZERO, |v| v.physical_position.as_vec2());
    Some(cur - off)
}

pub(super) fn save(
    ux: &mut Fvr05ProductionUxStateResource,
    #[cfg(feature = "gpu-runtime")] runtime: Option<&mut crate::GpuLiveBrainRuntime>,
) -> bool {
    ux.persist_ui_settings();
    #[cfg(feature = "gpu-runtime")]
    {
        // Only an accepted checkpoint request can supersede a failed submission.
        ux.manual_save_rejected = true;
    }
    if ux.last_error.is_some() {
        return false;
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(rt) = runtime {
        ux.write_gpu_runtime_save(false, rt);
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
        ux.last_error = Some("Finish graphical performance recording before entering headless mode".into());
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(sched) = schedule {
        sched.set_run_mode(mode);
        if mode == crate::ProductionRunMode::HeadlessMaxSpeed && !modal && sched.is_paused() {
            sched.toggle_playback();
        }
        ux.settings.paused = sched.is_paused();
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
    let avail = runtime_load_availability(runtime);
    if !state.queue_confirmed_load(avail) {
        if let Some(e) = avail.error() {
            ux.last_error = Some(e.into());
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
    if state.quit.is_some() || state.screen.stopped() {
        return;
    }
    let Some(rt) = runtime else {
        state.quit_failed(ux, QuitPersistence::Stopped, "GPU runtime unavailable during quit".into());
        return;
    };
    if QuitPersistence::observe(Some(rt)) == QuitPersistence::Stopped {
        ux.last_manual_checkpoint_status = Some(rt.manual_checkpoint_status().clone());
        state.quit_failed(ux, QuitPersistence::Stopped, rt.persistence_shutdown_diagnostics());
        return;
    }
    let (tick, destination) = (rt.world().tick(), PathBuf::from(&ux.settings.runtime_save_path));
    if save(ux, Some(&mut *rt)) {
        state.wait_for_quit(destination, tick);
    } else {
        let message = ux.last_error.clone().unwrap_or_else(|| "Unable to queue save".into());
        ux.last_manual_checkpoint_status = Some(rt.manual_checkpoint_status().clone());
        state.quit_failed(ux, QuitPersistence::observe(Some(rt)), message);
    }
}

#[cfg(feature = "gpu-runtime")]
fn report_quit_failure(world: &mut World, message: String) {
    let rt = world.get_non_send::<ProductionGpuBrainRuntimeResource>().map(|r| &r.runtime);
    let persistence = QuitPersistence::observe(rt);
    let status = rt.map(|r| r.manual_checkpoint_status().clone());
    world.resource_scope(|world, mut state: Mut<MenuState>| {
        let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
        // Consume this observation so an earlier Complete can't replace the
        // failure notice with a success message on the next UX pass.
        ux.last_manual_checkpoint_status = status;
        state.quit_failed(&mut ux, persistence, message);
    });
}

#[cfg(feature = "gpu-runtime")]
fn poll_quit(world: &mut World) {
    sanctuary::observe_queued_save(world);
    let Some(QuitRequest::Checkpoint { destination, tick }) = &world.resource::<MenuState>().quit else { return };
    let (destination, tick) = (destination.clone(), *tick);
    let res = (|| -> Result<bool, String> {
        let mut rt = world
            .get_non_send_mut::<ProductionGpuBrainRuntimeResource>()
            .ok_or("GPU runtime unavailable during quit")?;
        if QuitPersistence::observe(Some(&rt.runtime)) == QuitPersistence::Stopped {
            return Err(rt.runtime.persistence_shutdown_diagnostics());
        }
        rt.runtime.poll_persistence_for_shutdown().map_err(|e| e.to_string())?;
        let persistence = QuitPersistence::observe(Some(&rt.runtime));
        if persistence == QuitPersistence::Stopped {
            return Err(rt.runtime.persistence_shutdown_diagnostics());
        }
        if let crate::GpuManualCheckpointStatus::Failed { message, .. } = rt.runtime.manual_checkpoint_status() {
            return Err(message.clone());
        }
        if quit_checkpoint_complete(rt.runtime.manual_checkpoint_status(), &destination, tick, persistence) {
            return Ok(true);
        }
        // A slow writer is still authoritative. Keep polling across frames until
        // the exact save finishes, the player stays, or the runtime fails.
        if persistence == QuitPersistence::Idle {
            return Err("Save ended without confirming the requested world and tick".into());
        }
        Ok(false)
    })();
    match res {
        Ok(true) => {
            world.write_message(AppExit::Success);
        }
        Ok(false) => {}
        Err(msg) => report_quit_failure(world, msg),
    }
}

#[cfg(feature = "gpu-runtime")]
fn quit_checkpoint_complete(
    status: &crate::GpuManualCheckpointStatus,
    dest: &Path,
    tick: alife_core::Tick,
    persistence: QuitPersistence,
) -> bool {
    persistence == QuitPersistence::Idle
        && matches!(status, crate::GpuManualCheckpointStatus::Complete { destination, checkpoint_tick } if destination == dest && *checkpoint_tick >= tick)
}

const FOCUSED_FILL: Color = Color::srgb_u8(244, 206, 147);
const HOVER_FILL: Color = Color::srgb_u8(237, 226, 204);
const RESTING_FILL: Color = Color::srgb_u8(243, 233, 215);
fn button_color(int: UiPointer, selected: bool) -> Color {
    if selected {
        FOCUSED_FILL
    } else if matches!(int, UiPointer::Hovered | UiPointer::Pressed) {
        HOVER_FILL
    } else {
        RESTING_FILL
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_ui(
    state: Res<MenuState>,
    ux: Res<Fvr05ProductionUxStateResource>,
    player_settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    sanctuary: Option<Res<sanctuary::Shelf>>,
    mut roots: Query<(&MenuRoot, &mut Node, &mut Visibility), (Without<Status>, Without<SelectionLamp>)>,
    mut buttons: Query<(
        &MenuButton,
        &UiPointer,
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
        (Option<&MenuPanel>, Option<&MenuButton>, Option<&garden_survey::Relief>, &mut AccessibilityNode),
        Or<(With<MenuPanel>, With<MenuButton>, With<garden_survey::Relief>)>,
    >,
) {
    let show_corner = player_settings.as_ref().is_none_or(|p| p.live_preview().interface.show_corner_buttons);
    let high_contrast = player_settings
        .as_ref()
        .map_or(ux.settings.preferences.high_contrast, |p| p.live_preview().accessibility.high_contrast_mode);
    let available = |a| {
        shelf.as_ref().is_none_or(|s| s.available_in_mode(a, ux.debug_mode))
            && survey.as_ref().is_none_or(|s| s.available(a))
            && sanctuary.as_ref().is_none_or(|s| s.available(a))
    };
    let mode_active = |a: Action| match a {
        Action::OneX => Some(ux.settings.playback_mode() == crate::ProductionRunMode::OneX),
        Action::TwoX => Some(ux.settings.playback_mode() == crate::ProductionRunMode::TwoX),
        Action::FourX => Some(ux.settings.playback_mode() == crate::ProductionRunMode::FourX),
        Action::Max => Some(ux.settings.playback_mode() == crate::ProductionRunMode::MaxSpeed),
        Action::Focus => Some(ux.settings.pause_on_focus_loss),
        _ => None,
    };

    for (panel, btn, relief, mut node) in &mut accessibility {
        let screen = btn.map(|b| b.screen).or_else(|| panel.map(|p| p.0)).or_else(|| relief.map(|_| Screen::Garden));
        let shown = screen == Some(state.screen) && (screen != Some(Screen::Closed) || show_corner);
        if !shown {
            if !node.is_hidden() {
                node.set_hidden();
            }
            continue;
        }
        if node.is_hidden() {
            node.clear_hidden();
        }
        if let Some(b) = btn {
            if state.menu_input_blocked() || state.conversation_capture || state.release_gate || !available(b.action) {
                node.set_disabled();
            } else {
                node.clear_disabled();
            }
            if let Some(act) = mode_active(b.action) {
                node.set_toggled(if act { accesskit::Toggled::True } else { accesskit::Toggled::False });
            }
        }
    }
    for (root, mut node, mut vis) in &mut roots {
        let shown = root.0 == state.screen && (root.0 != Screen::Closed || show_corner);
        set_display_if_changed(&mut node, if shown { Display::Flex } else { Display::None });
        vis.set_if_neq(if shown { Visibility::Inherited } else { Visibility::Hidden });
    }
    for (btn, int, mut bg, mut border, setting) in &mut buttons {
        if btn.screen == Screen::Map || btn.screen != state.screen {
            continue;
        }
        let selected = btn.index == state.selected && state.screen != Screen::Closed;
        let (fill, rim) = if let Some(s) = setting {
            let act = if btn.action == Action::Focus { ux.settings.pause_on_focus_loss } else { s.0 };
            (
                if act { Color::srgb_u8(215, 227, 198) } else { button_color(*int, false) },
                if selected || high_contrast { paper::INK } else { paper::STONE },
            )
        } else if available(btn.action) {
            (button_color(*int, selected), if selected || high_contrast { paper::INK } else { paper::STONE })
        } else {
            // Keep the focus ring on disabled stops in the garden and on Continue.
            let rim = if selected && (btn.screen == Screen::Garden || btn.action == Action::Continue) {
                paper::INK
            } else {
                paper::STONE
            };
            (Color::srgb_u8(218, 210, 194), rim)
        };
        bg.set_if_neq(BackgroundColor(fill));
        border.set_if_neq(BorderColor::all(rim));
    }
    for (lamp, mut vis) in &mut lamps {
        vis.set_if_neq(if mode_active(lamp.0) == Some(true) { Visibility::Inherited } else { Visibility::Hidden });
    }
    let status = if ux.last_error.is_some() {
        "Failed"
    } else if matches!(state.load_phase, LoadPhase::Queued | LoadPhase::Applying)
        || ux.last_action.starts_with("Queued authoritative")
    {
        "Loading"
    } else if state.busy() || ux.last_action.starts_with("Queued exact") {
        "Saving"
    } else if ux.last_action.starts_with("Saved exact") || ux.last_action.starts_with("Saved production") {
        "Saved"
    } else if ux.last_action.starts_with("Loaded authoritative") {
        "Loaded"
    } else {
        ""
    };
    for (mut glyph, mut vis) in &mut statuses {
        vis.set_if_neq(if status.is_empty() { Visibility::Hidden } else { Visibility::Inherited });
        let img = match status {
            "Failed" => &glyphs.warning,
            "Saved" | "Loaded" => &glyphs.saved,
            _ => &glyphs.pending,
        };
        if &glyph.image != img {
            glyph.image = img.clone();
        }
    }
}

#[derive(Component)]
struct MenuBaseFont(bevy::text::FontSize);
#[derive(PartialEq)]
struct MenuLayout {
    size: Vec2,
    safe_pct: f32,
    text_scale: f32,
    high_contrast: bool,
}

fn menu_layout(world: &World, size: Vec2) -> MenuLayout {
    let (safe_pct, text_scale, high_contrast) =
        world.get_resource::<super::settings_runtime::PlayerSettingsState>().map_or_else(
            || {
                (
                    100.0,
                    1.0,
                    world
                        .get_resource::<Fvr05ProductionUxStateResource>()
                        .is_some_and(|u| u.settings.preferences.high_contrast),
                )
            },
            |ps| {
                let l = ps.live_preview();
                (
                    f32::from(l.display.safe_area_percent.clamp(85, 100)),
                    l.accessibility.ui_text_size.scale(),
                    l.accessibility.high_contrast_mode,
                )
            },
        );
    MenuLayout { size, safe_pct, text_scale, high_contrast }
}

fn sync_menu_focus(world: &mut World) {
    if let Some((screen, selected)) = world.get_resource::<MenuState>().map(|s| (s.screen, s.selected)) {
        if !matches!(screen, Screen::Closed | Screen::Settings) {
            let focus = world
                .query::<(Entity, &MenuButton)>()
                .iter(world)
                .find_map(|(e, b)| (b.screen == screen && b.index == selected).then_some(e));
            world.init_resource::<bevy::input_focus::InputFocus>();
            let mut f = world.resource_mut::<bevy::input_focus::InputFocus>();
            crate::production_voxel_renderer::set_input_focus(&mut f, focus);
        }
    }
}

struct LoadLayout {
    scale: f32,
    width: f32,
    padding: f32,
    gap: f32,
    icon: f32,
    button: f32,
}

impl LoadLayout {
    fn fit(safe: Vec2, text_scale: f32) -> Self {
        // Keep both decisions reachable. Leave room for a sixth line if the
        // saved day and population wrap, and for full-width u64 identifiers.
        let inner = (safe - Vec2::splat(4.)).max(Vec2::ONE);
        let compact = 6. * 20. + 22. + 2. * 30. + 3. * 4. + 2. * 5.;
        let extra = 14. + 2. * 16. + 3. * 6. + 2. * 9.;
        let scale = text_scale.min(inner.x / 300.).min(inner.y / compact);
        let space = ((inner.y / scale - compact) / extra).min((inner.x / scale - 300.) / 18.).clamp(0., 1.);
        Self {
            scale,
            width: inner.x.min(336. * scale) + 4.,
            padding: (5. + 9. * space) * scale,
            gap: (4. + 6. * space) * scale,
            icon: (22. + 14. * space) * scale,
            button: (30. + 16. * space) * scale,
        }
    }
}

struct MainLayout {
    scale: f32,
    width: f32,
    padding: f32,
    gap: f32,
    hint_height: f32,
    plain_height: f32,
}

impl MainLayout {
    fn fit(safe: Vec2, text_scale: f32) -> Self {
        // Three rows with hints, three plain rows and up to three lines for
        // the save warning. Tighten gaps and padding before shrinking text.
        let inner = (safe - Vec2::splat(4.0)).max(Vec2::ONE); // panel border
        let compact_height = 76.0 + 3.0 * (44.0 + 27.0) + 6.0 * 3.0 + 2.0 * 4.0;
        let scale = text_scale.min(inner.x / 336.0).min(inner.y / compact_height);
        let extra = 3.0 * (12.0 + 14.0) + 6.0 * 6.0 + 2.0 * 8.0;
        let space = ((inner.y / scale - compact_height) / extra).clamp(0.0, 1.0);
        Self {
            scale,
            width: inner.x.min(384.0 * scale),
            padding: (4.0 + 8.0 * space) * scale,
            gap: (3.0 + 6.0 * space) * scale,
            hint_height: (44.0 + 12.0 * space) * scale,
            plain_height: (27.0 + 14.0 * space) * scale,
        }
    }

    fn button_width(&self) -> f32 {
        ((self.width - 2.0 * self.padding - self.gap) * 0.5).floor()
    }
}

fn apply_layout(world: &mut World, size: Vec2) {
    let MenuLayout { safe_pct, text_scale, high_contrast, .. } = menu_layout(world, size);
    let (inset_x, inset_y) = (size.x * ((100.0 - safe_pct) * 0.005), size.y * ((100.0 - safe_pct) * 0.005));
    let safe = size * (safe_pct * 0.01);
    let main = MainLayout::fit(safe, text_scale);
    let load = LoadLayout::fit(safe, text_scale);
    let map_width = island_map::fit(world, safe, text_scale);
    for mut node in world.query_filtered::<&mut Node, With<LoadWarning>>().iter_mut(world) {
        node.width = Val::Px(load.icon);
        node.height = Val::Px(load.icon);
    }
    let art_width = (size.x - 24.0).min((size.y - 154.0).max(70.0) * 16.0 / 9.0 + 36.0).min(640.);
    let short = size.y < 300.;
    let garden_width = art_width.max(if short { 254. } else { 270. });
    // Six 36px targets and five 4px gaps fit the narrowest 238px interior.
    let garden_inner = garden_width - if short { 16. } else { 32. };
    let action_width = (44. + 80. * text_scale).ceil();
    let ready_inline = 3. * 42. + 5. * 6. + 3. * action_width <= garden_inner;
    // Preserve the Visit Bed and Find Soil labels at their previous breakpoint.
    let compact_width = action_width - 7.;
    let inline = 4. * 36. + 5. * 4. + 2. * compact_width <= garden_inner;
    let (garden_icon, garden_gap, action_width) = if inline && !ready_inline {
        (36., 4., compact_width)
    } else if garden_inner < 6. * 42. + 5. * 6. {
        (36., 4., action_width)
    } else {
        (42., 6., action_width)
    };
    let labelled = |a| if a == Action::NextReadyBed { ready_inline } else { inline && garden_label(a).is_some() };
    for (part, mut node) in world.query::<(&GardenLabel, &mut Node)>().iter_mut(world) {
        let show = match part {
            GardenLabel::Inline(action) => labelled(*action),
            GardenLabel::Hover => !inline,
        };
        set_display_if_changed(&mut node, if show { Display::Flex } else { Display::None });
    }
    for (panel, mut bg, mut border) in
        world.query::<(&MenuPanel, &mut BackgroundColor, &mut BorderColor)>().iter_mut(world)
    {
        if panel.0 == Screen::Settings {
            continue;
        }
        if !matches!(panel.0, Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete) {
            bg.set_if_neq(BackgroundColor(if high_contrast { paper::PAPER.with_alpha(1.0) } else { paper::PAPER }));
        }
        border.set_if_neq(BorderColor::all(if high_contrast { paper::INK } else { paper::WALNUT }));
    }
    let mut stack: Vec<_> = world
        .query::<(Entity, &MenuRoot)>()
        .iter(world)
        .filter(|(_, root)| root.0 != Screen::Settings)
        .map(|(e, root)| {
            (
                e,
                match root.0 {
                    Screen::Main => main.scale,
                    Screen::ConfirmLoad => load.scale,
                    _ => text_scale,
                },
            )
        })
        .collect();
    let mut text_entities = Vec::new();
    while let Some((e, scale)) = stack.pop() {
        if world.get::<settings_ui::SettingsAccessNode>(e).is_some() {
            continue;
        }
        if world.get::<TextFont>(e).is_some() {
            text_entities.push((e, scale));
        }
        if let Some(children) = world.get::<Children>(e) {
            stack.extend(children.iter().map(|child| (child, scale)));
        }
    }
    for (e, scale) in text_entities {
        let base = if let Some(b) = world.get::<MenuBaseFont>(e) {
            b.0
        } else if let Some(f) = world.get::<TextFont>(e) {
            let fs = f.font_size;
            world.entity_mut(e).insert(MenuBaseFont(fs));
            fs
        } else {
            continue;
        };
        let scaled = base * scale;
        if let Some(mut f) = world.get_mut::<TextFont>(e) {
            if f.font_size != scaled {
                f.font_size = scaled;
            }
        }
    }
    sync_menu_focus(world);
    for (mut node, root, panel, button) in world.query_filtered::<(&mut Node, Option<&MenuRoot>, Option<&MenuPanel>, Option<&MenuButton>), Or<(With<MenuRoot>, With<MenuPanel>, With<MenuButton>)>>().iter_mut(world) {
        if root.is_some_and(|r| r.0 != Screen::Closed) {
            if node.padding.bottom != Val::Px(0.0) { node.padding.bottom = Val::Px(0.0); }
        } else if let Some(panel) = panel {
            match panel.0 {
                Screen::Settings => {
                    node.width = Val::Px((size.x - 24.0 - inset_x * 2.0).clamp(288.0, 1060.0));
                    node.height = Val::Px((size.y - 24.0 - inset_y * 2.0).clamp(184.0, 640.0));
                    node.padding = UiRect::all(Val::Px(if size.y < 360.0 || size.x < 480.0 { 6.0 } else { 14.0 }));
                    node.flex_direction = FlexDirection::Column; node.flex_wrap = FlexWrap::NoWrap;
                    node.row_gap = Val::Px(6.0); node.overflow = Overflow::clip();
                }
                Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete => {}
                s if s.illustrated() => {
                    if s == Screen::Garden {
                        node.width = Val::Px(garden_width);
                        node.padding = UiRect::all(Val::Px(if short { 6. } else { 14. }));
                        node.row_gap = Val::Px(if short { 4. } else { 10. });
                    } else {
                        node.width = Val::Px(art_width.max(236.));
                    }
                    node.flex_direction = FlexDirection::Row; node.flex_wrap = FlexWrap::Wrap;
                    node.justify_content = JustifyContent::Center;
                    node.column_gap = Val::Px(if s == Screen::Garden { garden_gap } else { 6. });
                }
                Screen::ConfirmLoad => {
                    node.width = Val::Px(load.width);
                    node.padding = UiRect::all(Val::Px(load.padding));
                    node.row_gap = Val::Px(load.gap);
                }
                Screen::Main => {
                    node.width = Val::Px(main.width + 4.0);
                    node.padding = UiRect::all(Val::Px(main.padding));
                    node.row_gap = Val::Px(main.gap);
                    node.column_gap = Val::Px(main.gap);
                    node.flex_direction = FlexDirection::Row;
                    node.flex_wrap = FlexWrap::Wrap;
                    node.justify_content = JustifyContent::Center;
                }
                Screen::Map => {
                    if node.width != Val::Px(map_width) {
                        node.width = Val::Px(map_width);
                    }
                    if node.row_gap != Val::Px(island_map::GAP) {
                        node.row_gap = Val::Px(island_map::GAP);
                    }
                }
                _ => {
                    let w = 256.0_f32.min((size.x - 24.0).max(188.0));
                    if node.width != Val::Px(w) { node.width = Val::Px(w); }
                    if node.column_gap != Val::Px(10.0) { node.column_gap = Val::Px(10.0); }
                }
            }
        } else if let Some(b) = button {
            match b.screen {
                Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete => {}
                Screen::Closed | Screen::Map | Screen::Settings => {
                    if b.screen == Screen::Closed && b.action == Action::Open {
                        node.right = Val::Px(16.0 + inset_x); node.top = Val::Px(16.0 + inset_y);
                    }
                }
                s if s.illustrated() => {
                    let label = labelled(b.action);
                    let icon = if s == Screen::Garden { garden_icon } else { 42. };
                    node.width = Val::Px(if label { action_width } else { icon });
                    node.column_gap = Val::Px(if label { 6. } else { 0. });
                    node.height = Val::Px(36.);
                }
                Screen::ConfirmLoad => {
                    node.width = Val::Percent(100.);
                    node.height = Val::Px(load.button);
                }
                Screen::Main => {
                    node.width = Val::Px(main.button_width());
                    node.height = Val::Px(if main_hint(b.action).is_some() { main.hint_height } else { main.plain_height });
                }
                _ => {
                    node.height = Val::Px(if size.y < 300.0 { 32.0 } else { 46.0 });
                    if node.width != Val::Px(216.0) { node.width = Val::Px(216.0); }
                }
            }
        }
    }
    settings_ui::sync_and_adapt(world, size);
}

pub(crate) fn ui_layout_size(world: &mut World) -> Vec2 {
    if let Some(size) = world
        .query_filtered::<&bevy::ui::ComputedUiRenderTargetInfo, With<MenuRoot>>()
        .iter(world)
        .map(bevy::ui::ComputedUiRenderTargetInfo::logical_size)
        .find(|s| s.is_finite() && s.min_element() > 0.0)
    {
        return size;
    }
    let scale = world.get_resource::<bevy::ui::UiScale>().map_or(1.0, |s| s.0);
    world
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .iter(world)
        .next()
        .map_or(Vec2::new(1280.0, 720.0), Window::size)
        / scale
}

fn adapt_layout(world: &mut World, mut cached: Local<Option<(Screen, MenuLayout)>>) {
    let size = ui_layout_size(world);
    let screen = world.resource::<MenuState>().screen;
    if screen == Screen::ConfirmQuit {
        let heading = if world.resource::<MenuState>().quitting_with_draft {
            "Quit Qualia?\nSave to keep your Studio draft. Your ball is unchanged."
        } else {
            "Quit Qualia?\nUnsaved changes will be lost."
        };
        set_save_heading(world, screen, heading);
    }
    if screen == Screen::QuitFailed {
        let heading = world.resource::<MenuState>().quit_failure_heading.unwrap_or(QUIT_WARNING);
        set_save_heading(world, screen, heading);
    }
    if matches!(
        screen,
        Screen::Closed
            | Screen::Main
            | Screen::Speed
            | Screen::Settings
            | Screen::ConfirmLoad
            | Screen::ConfirmQuit
            | Screen::QuitSaving
            | Screen::QuitFailed
            | Screen::QuitStopped
            | Screen::Stopped
            | Screen::Recovery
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
    #[derive(Resource, Default)]
    struct Calls(usize);

    #[test]
    fn load_warning_and_both_decisions_fit_the_safe_area() {
        for size in [Vec2::new(320., 240.), Vec2::new(640., 360.), Vec2::new(1280., 720.)] {
            for safe in [size, size * 0.85] {
                let layout = LoadLayout::fit(safe, 1.18);
                let frame = 4. + 2. * layout.padding;
                let height = frame + 6. * 20. * layout.scale + layout.icon + 3. * layout.gap + 2. * layout.button;
                assert!(height <= safe.y + 0.01);
                assert!(layout.width <= safe.x + 0.01);
                assert!(layout.width - frame >= 290. * layout.scale - 0.01);
                assert!(layout.button >= 26.);
            }
        }
        assert_eq!(LoadLayout::fit(Vec2::new(640., 360.) * 0.85, 1.18).scale, 1.18);
    }

    #[test]
    fn sanctuary_grid_fits_safe_area_with_large_text_and_save_warning() {
        for size in [Vec2::new(320., 240.), Vec2::new(640., 360.), Vec2::new(1280., 720.)] {
            for safe in [size, size * 0.85] {
                let layout = MainLayout::fit(safe, 1.18);
                let frame = 4.0 + 2.0 * layout.padding;
                let width = frame + 2.0 * layout.button_width() + layout.gap;
                let rows = 3.0 * (layout.hint_height + layout.plain_height);
                let height = frame + rows + 6.0 * layout.gap + 3.0 * 24.0 * layout.scale;
                assert!(width <= layout.width + 4.01 && layout.width + 4.0 <= safe.x + 0.01);
                // Title plus two lines of guidance share the warning's height budget.
                assert!((20.0 + 2.0 * 13.0) * 1.2 * layout.scale + layout.gap <= 3.0 * 24.0 * layout.scale);
                assert!(height <= safe.y);
                assert!(layout.hint_height >= (16.0 + 13.0) * 1.2 * layout.scale + 3.0);
            }
        }
        assert_eq!(MainLayout::fit(Vec2::new(1280., 720.), 1.18).scale, 1.18);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn nursery_intro_belongs_to_the_opening_menu_even_without_a_quit_baseline() {
        let initial = || {
            let mut s = MenuState { nursery_intro: true, ..default() };
            s.open(true);
            s
        };
        let play = |s: &mut MenuState| {
            s.input(
                &ButtonInput::default(),
                true,
                true,
                false,
                None,
                false,
                &[(Screen::Main, Action::Play)],
                true,
                false,
                LoadAvailability::Unavailable,
            )
        };
        let mut s = initial();
        assert!(s.opening_world.is_none());
        let out = play(&mut s);
        assert_eq!(out.resume, Some(true));
        assert!(out.first_play);
        s.open(true);
        s.release_gate = false;
        let next = play(&mut s);
        assert_eq!(next.resume, Some(true));
        assert!(!next.first_play);
        let mut loaded = initial();
        loaded.note_loaded_pause(true);
        assert!(!play(&mut loaded).first_play);
        let mut created = initial();
        created.screen = Screen::NewWorld;
        assert!(created.request_load(true, LoadAvailability::Ready));
        created.release_gate = false;
        assert!(created.queue_confirmed_load(LoadAvailability::Ready));
        assert!(created.begin_load_application(true));
        created.note_loaded_pause(true);
        created.finish_load();
        created.release_gate = false;
        assert!(play(&mut created).first_play);
        let mut dismissed = initial();
        dismissed.close(false);
        assert!(!dismissed.nursery_intro);
    }

    #[test]
    fn menu_open_close_play_and_input_gate_invariants() {
        for paused in [false, true] {
            let mut s = MenuState::default();
            s.open(paused);
            s.open(!paused);
            s.screen = Screen::Speed;
            s.back();
            assert_eq!(s.screen, Screen::Main);
            assert_eq!(s.close(false), !paused);
            assert!(s.release_gate && s.captured);
        }
        let mut s = MenuState::default();
        s.open(true);
        s.pending = Some(Action::Save);
        assert!(s.close(true) && s.pending.is_none() && s.screen == Screen::Closed);

        let mut app = App::new();
        app.init_resource::<MenuState>()
            .init_resource::<Calls>()
            .add_systems(Update, (|mut c: ResMut<Calls>| c.0 += 1).run_if(world_input_allowed));
        app.update();
        assert_eq!(app.world().resource::<Calls>().0, 1);
        app.world_mut().resource_mut::<MenuState>().open(false);
        app.update();
        assert_eq!(app.world().resource::<Calls>().0, 1);
        app.world_mut().resource_mut::<MenuState>().close(true);
        app.update();
        assert_eq!(app.world().resource::<Calls>().0, 1);
        app.world_mut().resource_mut::<MenuState>().captured = false;
        app.update();
        assert_eq!(app.world().resource::<Calls>().0, 2);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn closing_waits_for_an_explicit_choice_and_discard_never_queues_save() {
        for native in [false, true] {
            for choice in [Action::Back, Action::DiscardAndQuit, Action::Quit] {
                let mut s = MenuState::default();
                if native {
                    s.native_close_requested = true;
                } else {
                    s.open(false);
                    s.accessible_action = Some(Action::Quit);
                }
                let step = |s: &mut MenuState| {
                    s.input(&default(), false, false, true, None, false, &[], false, false, LoadAvailability::Ready)
                };
                assert!(!step(&mut s).discard_and_quit);
                assert_eq!(s.screen, Screen::ConfirmQuit);
                assert!(s.pending.is_none() && s.quit.is_none());
                assert_eq!(s.rows()[s.selected].0, Action::Back);
                step(&mut s);
                s.accessible_action = Some(choice);
                let outcome = step(&mut s);
                assert_eq!(outcome.discard_and_quit, choice == Action::DiscardAndQuit);
                assert_eq!(s.pending, (choice == Action::Quit).then_some(Action::Quit));
                if choice == Action::Back {
                    assert_eq!(outcome.resume, Some(true));
                }
            }
        }
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn quit_requires_exact_destination_current_tick_and_idle_without_failure() {
        let p = PathBuf::from("checkpoint.json");
        let t = alife_core::Tick(7);
        let ok = crate::GpuManualCheckpointStatus::Complete { destination: p.clone(), checkpoint_tick: t };
        assert!(quit_checkpoint_complete(&ok, &p, t, QuitPersistence::Idle));
        assert!(!quit_checkpoint_complete(&ok, &p, t, QuitPersistence::Active));
        assert!(!quit_checkpoint_complete(&ok, &p, t, QuitPersistence::Stopped));
        assert!(!quit_checkpoint_complete(&ok, Path::new("other.json"), t, QuitPersistence::Idle));
        assert!(!quit_checkpoint_complete(&ok, &p, alife_core::Tick(8), QuitPersistence::Idle));
        assert!(!quit_checkpoint_complete(&crate::GpuManualCheckpointStatus::Idle, &p, t, QuitPersistence::Idle));
    }

    #[test]
    fn inactive_menu_screens_hide_visibility_alongside_display_and_selection_lamps_inherit_it() {
        let mut app = load_tests::input_fixture();
        app.add_systems(Update, sync_ui);

        let world = app.world_mut();
        let mut spawned_roots = 0usize;
        for vis in world.query_filtered::<&Visibility, With<MenuRoot>>().iter(world) {
            assert_eq!(*vis, Visibility::Hidden);
            spawned_roots += 1;
        }
        assert_eq!(spawned_roots, 13);

        for active in [Screen::Main, Screen::ConfirmLoad, Screen::ConfirmQuit, Screen::Speed, Screen::Closed] {
            app.world_mut().resource_mut::<MenuState>().screen = active;
            app.update();
            let world = app.world_mut();
            let mut active_roots = 0usize;
            for (root, node, vis) in world.query::<(&MenuRoot, &Node, &Visibility)>().iter(world) {
                let shown = root.0 == active;
                assert_eq!(node.display, if shown { Display::Flex } else { Display::None });
                assert_eq!(*vis, if shown { Visibility::Inherited } else { Visibility::Hidden });
                active_roots += usize::from(shown);
            }
            assert_eq!(active_roots, usize::from(active != Screen::Closed));
            let mut lamps_checked = 0usize;
            for (lamp, vis) in world.query::<(&SelectionLamp, &Visibility)>().iter(world) {
                let expected = if lamp.0 == Action::OneX { Visibility::Inherited } else { Visibility::Hidden };
                assert_eq!(*vis, expected);
                lamps_checked += 1;
            }
            assert_eq!(lamps_checked, 4);
        }
    }
}
