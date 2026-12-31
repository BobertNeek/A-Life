//! Player speech and cross-save lineage selection for the production frontend.

use std::{
    path::{Path, PathBuf},
    thread::{self, JoinHandle},
};

#[cfg(test)]
use alife_core::LanguageTokenId;
use alife_core::{
    OrganismId, SpeechTranslationInput, SpeechTranslationReceipt, SpeechTranslationRequest, SurfaceTokenBinding, Tick,
    UtteranceId, UtteranceSourceKind, Vec3f, WorldEntityId,
};
use alife_semantic::{
    BoundedSpeechTranslator, LlamaCppSpeechTranslationConfig, LlamaCppSpeechTranslator, TranslationAssistance,
};
use alife_world::{HeadlessWorld, StableVoxelRefKind, WorldObjectKind};
use bevy::{
    ecs::schedule::IntoScheduleConfigs,
    input::{keyboard::KeyboardInput, ButtonState},
    prelude::{
        default, App, ButtonInput, Component, DetectChanges, DetectChangesMut, KeyCode, MessageReader, Node,
        NonSendMut, Res, ResMut, Resource, Update, Vec2, With, World,
    },
};

#[cfg(test)]
use crate::speech_presentation::named_addressee;
use crate::{
    bevy_shell::{BrainRuntime, PresentationFrames},
    player_settings::{GameAction, SubtitlesMode},
    production_voxel_renderer::{
        care_dock, menu,
        settings_runtime::{self, PlayerSettingsState},
        PresentationSet,
    },
    speech_presentation::{
        creature_speech_request, emit_bound_player_speech, extract_persisted_novel_bindings,
        resolve_addressed_player_speech, trusted_bindings_for_save, validate_creature_receipt,
        CreatureSpeechPresentationBuffer, NarrationDisplayFrequency,
    },
    BevyEntityMap, CreatureScene, GameAppShellError, GpuLiveBrainRuntime, PlayState, VoxelLaunchSummary,
    VoxelSelection,
};

mod bubbles;
pub(crate) mod composer;
pub(crate) mod kinship;
mod naming;
pub(crate) use naming::rename_pressed;

const MAX_TYPED_CHARS: usize = 512;
const SLM_TRANSLATION_TIMEOUT_MS: u64 = 5_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpeechTranslationJobKey {
    Player,
    Creature(UtteranceId),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SpeechRuntimeIdentity {
    authority: crate::gpu_live_runtime::LiveRuntimeSaveAuthorityView,
    started_at_tick: Tick,
}
impl SpeechRuntimeIdentity {
    fn capture(rt: &GpuLiveBrainRuntime) -> Result<Self, GameAppShellError> {
        Ok(Self { authority: rt.live_save_authority_view()?, started_at_tick: rt.world().tick() })
    }
    fn still_matches(&self, rt: &GpuLiveBrainRuntime) -> bool {
        rt.world().tick() >= self.started_at_tick
            && rt.live_save_authority_view().is_ok_and(|cur| cur == self.authority)
    }
}

#[derive(Debug, Clone)]
enum SpeechTranslationJobContext {
    Player {
        addressee: Option<OrganismId>,
        source_position: Vec3f,
        runtime_identity: SpeechRuntimeIdentity,
    },
    Creature {
        speaker_id: Option<OrganismId>,
        emitted_tick: Tick,
        request: SpeechTranslationRequest,
        runtime_identity: SpeechRuntimeIdentity,
    },
}
impl SpeechTranslationJobContext {
    const fn key(&self) -> SpeechTranslationJobKey {
        match self {
            Self::Player { .. } => SpeechTranslationJobKey::Player,
            Self::Creature { request, .. } => SpeechTranslationJobKey::Creature(request.utterance_id),
        }
    }
    const fn runtime_identity(&self) -> &SpeechRuntimeIdentity {
        match self {
            Self::Player { runtime_identity, .. } | Self::Creature { runtime_identity, .. } => runtime_identity,
        }
    }
}

struct SpeechTranslationJobCompletion {
    context: SpeechTranslationJobContext,
    result: Result<SpeechTranslationReceipt, String>,
}
struct ActiveSpeechTranslationJob {
    context: SpeechTranslationJobContext,
    handle: JoinHandle<SpeechTranslationJobCompletion>,
}
#[cfg(test)]
type SyntheticSpeechTranslation =
    Box<dyn FnOnce(&SpeechTranslationRequest) -> Result<SpeechTranslationReceipt, String> + Send>;

#[derive(Default)]
pub(crate) struct ProductionSpeechTranslationWorker {
    player_active: Option<ActiveSpeechTranslationJob>,
    creature_active: Option<ActiveSpeechTranslationJob>,
    #[cfg(test)]
    synthetic_translation: Option<SyntheticSpeechTranslation>,
}
impl ProductionSpeechTranslationWorker {
    #[cfg(test)]
    fn active_key(&self) -> Option<SpeechTranslationJobKey> {
        self.player_active.as_ref().or(self.creature_active.as_ref()).map(|j| j.context.key())
    }
    fn active_creature_key(&self) -> Option<UtteranceId> {
        self.creature_active.as_ref().and_then(|j| match j.context.key() {
            SpeechTranslationJobKey::Creature(id) => Some(id),
            SpeechTranslationJobKey::Player => None,
        })
    }
    #[cfg(test)]
    fn start(
        &mut self,
        request: &SpeechTranslationRequest,
        context: SpeechTranslationJobContext,
    ) -> Result<bool, String> {
        self.start_with_reserved_mask(request, 0, context)
    }
    fn start_with_reserved_mask(
        &mut self,
        request: &SpeechTranslationRequest,
        reserved_novel_mask: u64,
        context: SpeechTranslationJobContext,
    ) -> Result<bool, String> {
        let slot = match context {
            SpeechTranslationJobContext::Player { .. } => &mut self.player_active,
            SpeechTranslationJobContext::Creature { .. } => &mut self.creature_active,
        };
        if slot.is_some() {
            return Ok(false);
        }
        let (request, worker_ctx) = (request.clone(), context.clone());
        #[cfg(test)]
        let synthetic = self.synthetic_translation.take();
        let handle = thread::Builder::new()
            .name("alife-speech-slm".into())
            .spawn(move || {
                #[cfg(test)]
                if let Some(translate) = synthetic {
                    return SpeechTranslationJobCompletion { context: worker_ctx, result: translate(&request) };
                }
                SpeechTranslationJobCompletion {
                    context: worker_ctx,
                    result: translate_speech_assisted_with_fallback(&request, reserved_novel_mask),
                }
            })
            .map_err(|e| format!("could not start local SLM translation: {e}"))?;
        *slot = Some(ActiveSpeechTranslationJob { context, handle });
        Ok(true)
    }
    fn poll(&mut self) -> Option<SpeechTranslationJobCompletion> {
        for slot in [&mut self.player_active, &mut self.creature_active] {
            if slot.as_ref().is_some_and(|j| j.handle.is_finished()) {
                let job = slot.take().expect("finished job remains owned");
                return Some(job.handle.join().unwrap_or_else(|_| SpeechTranslationJobCompletion {
                    context: job.context,
                    result: Err("local SLM translation worker panicked".into()),
                }));
            }
        }
        None
    }
}
impl Drop for ProductionSpeechTranslationWorker {
    fn drop(&mut self) {
        for slot in [&mut self.player_active, &mut self.creature_active] {
            if let Some(job) = slot.take() {
                let _ = job.handle.join();
            }
        }
    }
}

/// Player-entry status reflects actual dispatch, not diagnostic text parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum SpeechInputCue {
    #[default]
    None,
    Pending,
    Failed,
    MissingSpot,
    Unavailable,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlayerSpeechCompletionOrigin {
    Inline,
    Worker,
}

#[derive(Debug, Clone, Default, Resource)]
pub struct ConversationLineageUi {
    input_open: bool,
    naming: Option<naming::Draft>,
    name_pointer_capture: bool,
    input_capture_held: bool,
    input_help_open: bool,
    input_cue: SpeechInputCue,
    input_error: Option<&'static str>,
    input: String,
    // Only the player's explicit Keep draft action parks words. Never carry
    // them into a different world, a rename, or an automatic dispatch.
    kept_draft: Option<String>,
    address_selected: bool,
    muted: bool,
    narration: NarrationDisplayFrequency,
    rendered_translation_visible: bool,
    slm_off: bool,
    developer_overlay: bool,
    bindings: Vec<SurfaceTokenBinding>,
    active_save_id: Option<String>,
    last_observed_tick: Option<Tick>,
    pub(super) presentation: CreatureSpeechPresentationBuffer,
    pub(crate) last_player_emission: Option<(u64, Vec3f)>,
    family_open: bool,
    family_capture: bool,
}

impl ConversationLineageUi {
    pub(crate) fn new(summary: &VoxelLaunchSummary) -> Self {
        let iface = &summary.player_settings.interface;
        let save_id = summary.save_metadata.save_id.clone();
        Self {
            narration: NarrationDisplayFrequency::from_setting(iface.speech_frequency),
            rendered_translation_visible: iface.subtitles_mode == SubtitlesMode::FullWithTranslation,
            slm_off: true,
            developer_overlay: summary.developer_overlay,
            bindings: trusted_bindings_for_save(&save_id, &summary.ui_settings.speech_word_bindings_by_save),
            active_save_id: (!save_id.trim().is_empty()).then_some(save_id),
            ..Default::default()
        }
    }
    pub(crate) fn reset_after_runtime_load(
        &mut self,
        save_id: &str,
        saved_bindings_by_save: &std::collections::BTreeMap<String, Vec<SurfaceTokenBinding>>,
        already_on_bus: &[alife_world::AudibleUtterance],
        _lineage_root: Option<&Path>,
    ) {
        self.input_open = false;
        self.naming = None;
        self.name_pointer_capture = false;
        self.input_capture_held = false;
        self.input_help_open = false;
        self.input_cue = SpeechInputCue::None;
        self.input_error = None;
        self.input.clear();
        self.kept_draft = None;
        self.last_player_emission = None;
        self.last_observed_tick = None;
        self.active_save_id = (!save_id.trim().is_empty()).then(|| save_id.to_string());
        self.bindings = trusted_bindings_for_save(save_id, saved_bindings_by_save);
        self.presentation.reset_for_reload(already_on_bus);
    }

    // A Save can recover words after the conversation was initialized. Keep
    // this World's dictionary current without resetting speech or replaying it.
    fn sync_profile_bindings(&mut self, saved: &std::collections::BTreeMap<String, Vec<SurfaceTokenBinding>>) {
        let Some(id) = self.active_save_id.as_deref() else { return };
        if saved.get(id).is_some_and(|words| !self.bindings.ends_with(words)) {
            self.bindings = trusted_bindings_for_save(id, saved);
        }
    }

    pub const fn blocks_world_shortcuts(&self) -> bool {
        self.captures_menu_input() || self.name_pointer_capture
    }
    // The dock can store a held item before the composer sees the first typed character.
    // An open food picker still owns Enter to confirm its choice.
    pub(crate) fn blocks_dock_input(&self, world: &World, feed_open: bool) -> bool {
        if self.blocks_world_shortcuts() {
            return true;
        }
        let Some(keys) = world.get_resource::<ButtonInput<KeyCode>>() else { return false };
        if keys.get_just_pressed().next().is_none() || crate::production_voxel_renderer::system_chord(keys) {
            return false;
        }
        let rename = keys.just_pressed(KeyCode::F2)
            && world
                .get_resource::<VoxelSelection>()
                .and_then(|s| s.selected)
                .is_some_and(|s| s.kind == StableVoxelRefKind::Creature && s.stable_id.is_some());
        rename
            || (!feed_open
                && settings_runtime::is_action_just_pressed(world.get_resource(), keys, GameAction::OpenSpeech))
    }
    pub(crate) const fn captures_menu_input(&self) -> bool {
        self.input_open || self.input_capture_held || self.family_open || self.family_capture
    }
    pub(crate) fn speech_input_cue(&self) -> SpeechInputCue {
        self.input_cue
    }
    pub(crate) fn active_subtitle_receipt(&self) -> Option<(Option<OrganismId>, &SpeechTranslationReceipt)> {
        self.presentation.active_subtitle_receipt(self.muted, self.narration)
    }
    pub(crate) fn open_player_speech_input(&mut self) {
        self.naming = None;
        self.input_cue = SpeechInputCue::None;
        self.input_error = None;
        self.input_open = true;
        self.input_help_open = false;
        self.input = self.kept_draft.take().unwrap_or_default();
    }
    fn accept_player_speech_translation(&mut self) {
        self.input.clear();
        self.input_open = false;
        self.input_help_open = false;
        self.input_cue = SpeechInputCue::Pending;
    }
    fn complete_player_speech_input(&mut self, origin: PlayerSpeechCompletionOrigin) {
        if origin == PlayerSpeechCompletionOrigin::Inline {
            self.input_cue = SpeechInputCue::None;
            self.input.clear();
            self.input_open = false;
            self.input_help_open = false;
        } else if self.input_cue == SpeechInputCue::Pending {
            self.input_cue = SpeechInputCue::None;
        }
    }
    #[cfg(test)]
    pub(crate) fn prepare_typed_speech_fixture(&mut self, text: &str) {
        assert!(text.chars().count() <= MAX_TYPED_CHARS);
        self.open_player_speech_input();
        self.input = text.into();
    }
}

#[derive(Component)]
pub(crate) struct ProductionSpeechEntryPanel;
#[derive(Component)]
pub(crate) struct ProductionSpeechComposerBounds;

pub fn install_production_conversation_lineage_ui(app: &mut App, summary: &VoxelLaunchSummary) {
    let mut state = ConversationLineageUi::new(summary);
    if let Some(owner) = app.world().get_non_send::<BrainRuntime>() {
        state.presentation.reset_for_reload(&owner.runtime.active_utterances());
    }
    app.insert_resource(state).insert_non_send(ProductionSpeechTranslationWorker::default());
    spawn_speech_entry(app.world_mut());
    bubbles::install(app);
    kinship::install(app);
    app.add_systems(
        Update,
        composer::collect_input
            .after(care_dock::collect_input)
            .before(menu::handle_input)
            .in_set(PresentationSet::Input),
    )
    .add_systems(
        Update,
        handle_production_conversation_lineage_input.after(menu::handle_input).in_set(PresentationSet::Input),
    )
    .add_systems(
        Update,
        (poll_speech_translation_worker, refresh_creature_speech_receipt, adapt_speech_composer)
            .chain()
            .in_set(PresentationSet::RootReaders),
    );
}

pub(crate) fn spawn_speech_entry(world: &mut World) {
    composer::spawn(world);
}

#[allow(clippy::too_many_arguments, reason = "Bevy injects independent ECS system parameters.")]
pub(crate) fn handle_production_conversation_lineage_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut key_messages: MessageReader<KeyboardInput>,
    selection: Res<VoxelSelection>,
    creatures: Res<CreatureScene>,
    mut ux: ResMut<PlayState>,
    menu: Option<Res<menu::MenuState>>,
    dock: Option<ResMut<care_dock::State>>,
    mut settings: Option<ResMut<PlayerSettingsState>>,
    mut runtime: NonSendMut<BrainRuntime>,
    mut speech_worker: NonSendMut<ProductionSpeechTranslationWorker>,
    mut composer_input: ResMut<composer::InputState>,
    mut state: ResMut<ConversationLineageUi>,
    time: Option<Res<bevy::prelude::Time<bevy::time::Real>>>,
) {
    if let Some(ref ps) = settings {
        if ps.is_changed() {
            let iface = &ps.live_preview().interface;
            let narration = NarrationDisplayFrequency::from_setting(iface.speech_frequency);
            let translated = iface.subtitles_mode == SubtitlesMode::FullWithTranslation;
            if state.narration != narration || state.rendered_translation_visible != translated {
                state.narration = narration;
                state.rendered_translation_visible = translated;
            }
        }
    }
    let pointer = composer_input.pending.take();
    if state.family_open
        || state.family_capture
        || menu::captures_input(menu)
        || dock.as_ref().is_some_and(|d| d.speech_opened)
    {
        key_messages.clear();
        return;
    }
    if state.naming.is_some() {
        naming::handle_input(
            &keyboard,
            key_messages.read(),
            pointer,
            &selection,
            &creatures,
            &mut runtime.runtime,
            &mut state,
            #[cfg(feature = "production-voxel-frontend")]
            dock.map(ResMut::into_inner),
        );
        key_messages.clear();
        return;
    }
    if state.developer_overlay != ux.debug_mode {
        state.developer_overlay = ux.debug_mode;
    }
    if pointer.is_none() && key_messages.is_empty() && keyboard.get_just_pressed().next().is_none() {
        return;
    }
    if (!state.input_open && state.input_capture_held)
        || (!state.input_open && keyboard.get_just_pressed().next().is_none())
    {
        key_messages.clear();
        return;
    }
    if !state.input_open {
        if dock.as_ref().is_some_and(|d| d.tools_suspended) || crate::production_voxel_renderer::system_chord(&keyboard)
        {
            key_messages.clear();
            return;
        }
        if settings_runtime::is_action_just_pressed(settings.as_deref(), &keyboard, GameAction::OpenSpeech) {
            state.open_player_speech_input();
            let slot = settings.as_deref().map_or_else(
                || GameAction::OpenSpeech.default_slot(),
                |s| s.live_preview().kbm.slot_for(GameAction::OpenSpeech),
            );
            let mut msgs = key_messages.read();
            msgs.find(|m| {
                m.state == ButtonState::Pressed
                    && !m.repeat
                    && [slot.primary, slot.secondary]
                        .into_iter()
                        .flatten()
                        .any(|k| settings_runtime::bindable_to_keycode(k) == m.key_code)
            });
            append_player_speech_key_text(&mut state.input, msgs, false);
        } else {
            handle_speech_setting_keys(&keyboard, &mut state, settings.as_deref_mut());
        }
        key_messages.clear();
        return;
    }
    if edit_player_speech_input(&mut state, &keyboard, key_messages.read(), pointer) {
        let now_secs = time.as_deref().map_or(0.0, |t| t.elapsed_secs());
        if send_player_speech(
            &selection,
            &creatures,
            &mut runtime.runtime,
            &mut speech_worker,
            &mut state,
            Some(&mut *ux),
            now_secs,
        )
        .is_err()
        {
            state.input_cue = SpeechInputCue::Failed;
            state.input_error = Some("Couldn’t send this message. Check the selection and try again.");
        }
    }
}

fn edit_player_speech_input<'a>(
    state: &mut ConversationLineageUi,
    keyboard: &ButtonInput<KeyCode>,
    messages: impl Iterator<Item = &'a KeyboardInput>,
    control: Option<composer::Control>,
) -> bool {
    if keyboard.just_pressed(KeyCode::Escape) || control == Some(composer::Control::Cancel) {
        composer::apply_controls(state, keyboard, control);
        messages.for_each(drop);
        return false;
    }
    if control == Some(composer::Control::KeepDraft) {
        messages.for_each(drop);
        if state.input_open
            && !state.input_help_open
            && state.naming.is_none()
            && state.input_cue == SpeechInputCue::MissingSpot
            && !state.input.trim().is_empty()
        {
            state.kept_draft = Some(std::mem::take(&mut state.input));
            state.input_open = false;
            state.input_cue = SpeechInputCue::None;
            state.input_error = None;
        }
        return false;
    }
    if control == Some(composer::Control::Send) {
        messages.for_each(drop);
        return !state.input.trim().is_empty();
    }
    composer::apply_controls(state, keyboard, control);
    let previous_len = state.input.len();
    let mut bs = false;
    let submit = append_player_speech_key_text(
        &mut state.input,
        messages.inspect(|m| bs |= m.state == ButtonState::Pressed && m.key_code == KeyCode::Backspace),
        false,
    );
    if bs || state.input.len() != previous_len {
        state.input_help_open = false;
        state.input_error = None;
        if matches!(state.input_cue, SpeechInputCue::Failed | SpeechInputCue::MissingSpot) {
            state.input_cue = SpeechInputCue::None;
        }
    }
    submit && speech_enter_just_pressed(keyboard) && !state.input.trim().is_empty()
}

fn is_enter_key(key: KeyCode) -> bool {
    matches!(key, KeyCode::Enter | KeyCode::NumpadEnter)
}
fn speech_enter_just_pressed(kb: &ButtonInput<KeyCode>) -> bool {
    kb.get_just_pressed().copied().any(is_enter_key)
}

fn append_player_speech_key_text<'a>(
    input: &mut String,
    messages: impl Iterator<Item = &'a KeyboardInput>,
    opened: bool,
) -> bool {
    let (mut after_open, mut submit) = (!opened, false);
    for m in messages {
        if m.state != ButtonState::Pressed || submit {
            continue;
        }
        if !after_open {
            after_open = is_enter_key(m.key_code) && !m.repeat;
            continue;
        }
        if m.key_code == KeyCode::Backspace {
            input.pop();
            continue;
        }
        if !opened && is_enter_key(m.key_code) && !m.repeat {
            submit = true;
            continue;
        }
        if let Some(t) = &m.text {
            let rem = MAX_TYPED_CHARS.saturating_sub(input.chars().count());
            input.extend(t.chars().filter(|c| !c.is_control()).take(rem));
        }
    }
    submit
}

#[cfg(test)]
fn test_state() -> ConversationLineageUi {
    ConversationLineageUi {
        address_selected: true,
        rendered_translation_visible: true,
        bindings: alife_core::basic_vocabulary_bindings(),
        ..Default::default()
    }
}

#[cfg(test)]
#[path = "production_conversation_lineage_ui/speech_input_tests.rs"]
mod speech_input_tests;
#[cfg(test)]
#[path = "production_conversation_lineage_ui/speech_worker_tests.rs"]
mod speech_worker_tests;

fn handle_speech_setting_keys(
    kb: &ButtonInput<KeyCode>,
    state: &mut ConversationLineageUi,
    settings: Option<&mut PlayerSettingsState>,
) {
    let s_ref = settings.as_deref();
    if state.developer_overlay && kb.just_pressed(KeyCode::F6) {
        state.muted = !state.muted;
    }
    let next_nar = settings_runtime::is_action_just_pressed(s_ref, kb, GameAction::SpeechNarration);
    let next_tr = settings_runtime::is_action_just_pressed(s_ref, kb, GameAction::SpeechTranslation);
    if next_nar {
        state.narration = state.narration.next();
    }
    if next_tr {
        state.rendered_translation_visible = !state.rendered_translation_visible;
    }
    if let Some(ps) = settings {
        if next_nar {
            ps.draft.interface.speech_frequency = state.narration.to_setting();
        }
        if next_tr {
            ps.draft.interface.subtitles_mode = if state.rendered_translation_visible {
                SubtitlesMode::FullWithTranslation
            } else {
                SubtitlesMode::SpeechOnly
            };
        }
    }
    if state.developer_overlay && kb.just_pressed(KeyCode::F11) {
        state.slm_off = !state.slm_off;
    }
}

fn send_player_speech(
    selection: &VoxelSelection,
    creatures: &CreatureScene,
    runtime: &mut GpuLiveBrainRuntime,
    worker: &mut ProductionSpeechTranslationWorker,
    state: &mut ConversationLineageUi,
    mut ux: Option<&mut PlayState>,
    now_secs: f32,
) -> Result<(), GameAppShellError> {
    let raw_text = state.input.trim().to_string();
    let (explicit, text) = match resolve_addressed_player_speech(&raw_text, runtime.world()) {
        Ok(resolved) => resolved,
        Err(msg) => {
            state.input_cue = SpeechInputCue::Failed;
            state.input_error = Some(msg);
            return Ok(());
        }
    };
    let addressee =
        explicit.or_else(|| state.address_selected.then(|| selected_organism(selection, creatures)).flatten());
    let pos = match player_speech_position(selection, runtime.world()) {
        Ok(p) => p,
        Err(_) => {
            state.input_cue = SpeechInputCue::MissingSpot;
            state.input_error = Some("No speaking spot. Keep the draft, select a place, then reopen speech.");
            return Ok(());
        }
    };
    if let Some(ux) = ux.as_deref_mut() {
        ux.recover_speech_bindings()?;
        state.sync_profile_bindings(&ux.settings.speech_word_bindings_by_save);
    }
    let reserved_mask = runtime.reserved_learned_alias_token_mask();
    let req = SpeechTranslationRequest::try_new(
        UtteranceId::new(1)?,
        addressee,
        SpeechTranslationInput::PlayerText { text },
        state.bindings.clone(),
    )?;
    if !state.slm_off {
        let ctx = SpeechTranslationJobContext::Player {
            addressee,
            source_position: pos,
            runtime_identity: SpeechRuntimeIdentity::capture(runtime)?,
        };
        match worker.start_with_reserved_mask(&req, reserved_mask, ctx) {
            Ok(true) => {
                state.accept_player_speech_translation();
                return Ok(());
            }
            Ok(false) => {
                state.input_cue = SpeechInputCue::Failed;
                state.input_error = Some("Still translating. Try sending again in a moment.");
                return Ok(());
            }
            Err(_) => {}
        }
    }
    complete_player_speech(
        runtime,
        state,
        ux,
        addressee,
        pos,
        translate_speech_unaided_with_reserved_mask(&req, reserved_mask)?,
        PlayerSpeechCompletionOrigin::Inline,
        now_secs,
    )
}

fn player_speech_position(sel: &VoxelSelection, world: &HeadlessWorld) -> Result<Vec3f, &'static str> {
    let s = sel.selected.ok_or("Select a creature, object, or ground tile to place the Hand before speaking.")?;
    if matches!(s.kind, StableVoxelRefKind::Creature | StableVoxelRefKind::Resource | StableVoxelRefKind::Hazard) {
        return s
            .stable_id
            .and_then(|id| world.entity(id))
            .filter(|o| !o.consumed)
            .map(|o| o.position)
            .ok_or("The selected object is no longer present. Select another place for the Hand.");
    }
    let tile = s
        .tile
        .filter(|_| s.kind == StableVoxelRefKind::Tile)
        .ok_or("Select a ground tile or object to place the Hand before speaking.")?;
    let (x, z) = (tile.x as f32 + 0.5, tile.z as f32 + 0.5);
    match world.terrain() {
        Some(t) => t
            .surface()
            .height(x, z)
            .map(|h| Vec3f::new(x, h, z))
            .ok_or("The selected tile is outside the terrain. Select a place inside the habitat."),
        None => Ok(Vec3f::new(x, z, 0.0)),
    }
}

#[allow(clippy::too_many_arguments)]
fn complete_player_speech(
    rt: &mut GpuLiveBrainRuntime,
    state: &mut ConversationLineageUi,
    ux: Option<&mut PlayState>,
    addressee: Option<OrganismId>,
    pos: Vec3f,
    mut receipt: SpeechTranslationReceipt,
    origin: PlayerSpeechCompletionOrigin,
    now_secs: f32,
) -> Result<(), GameAppShellError> {
    if let Some(ux) = ux.as_deref() {
        state.sync_profile_bindings(&ux.settings.speech_word_bindings_by_save);
    }
    let reserved_mask = rt.reserved_learned_alias_token_mask();
    let audible = emit_bound_player_speech(&mut state.bindings, &mut receipt, addressee, reserved_mask, |tokens| {
        rt.emit_player_tokens(addressee, pos, tokens)
    })?;
    if !receipt.novel_tokens.is_empty() {
        let save_id = rt.live_save_authority_view().ok().map(|a| a.save_id).or_else(|| state.active_save_id.clone());
        if let (Some(ux), Some(save_id)) = (ux, save_id) {
            ux.persist_speech_word_bindings(&save_id, &extract_persisted_novel_bindings(&state.bindings));
        }
    }
    state.presentation.note_player_speech(now_secs);
    state.last_player_emission = Some((audible.utterance_id.raw(), audible.source_position));
    state.complete_player_speech_input(origin);
    Ok(())
}

fn selected_organism(sel: &VoxelSelection, creatures: &CreatureScene) -> Option<OrganismId> {
    creatures
        .sample_for_stable_id(sel.selected.filter(|s| s.kind == StableVoxelRefKind::Creature)?.stable_id?)
        .map(|s| s.organism_id)
}

#[allow(clippy::too_many_arguments)]
fn refresh_creature_speech_receipt(
    mut runtime: NonSendMut<BrainRuntime>,
    frame: Res<PresentationFrames>,
    selection: Option<Res<VoxelSelection>>,
    creatures: Option<Res<CreatureScene>>,
    ux: Option<Res<PlayState>>,
    time: Option<Res<bevy::prelude::Time<bevy::time::Real>>>,
    mut worker: NonSendMut<ProductionSpeechTranslationWorker>,
    mut state: ResMut<ConversationLineageUi>,
) {
    let now_secs = time.as_deref().map_or(0.0, |t| t.elapsed_secs());
    // The desktop worker can commit several ticks between presentation frames.
    // Take the same calls as the audio system before their world records expire.
    let utterances = std::mem::take(&mut runtime.audio.speech);
    let world = runtime.runtime.world();
    let is_alive = |sp: OrganismId| world.organism_registry().get(sp).is_some_and(|r| r.lifecycle().is_alive());

    // Guard against reload/rollback contamination even if runtime replacement occurred outside the menu hook.
    let current_save_id = runtime.runtime.live_save_authority_view().ok().map(|a| a.save_id);
    let current_tick = world.tick();
    let save_changed =
        current_save_id.is_some() && state.active_save_id.is_some() && current_save_id != state.active_save_id;
    let tick_rewound = state.last_observed_tick.is_some_and(|prev| current_tick < prev);
    if save_changed || tick_rewound {
        let empty = std::collections::BTreeMap::new();
        let saved_map = ux.as_deref().map_or(&empty, |u| &u.settings.speech_word_bindings_by_save);
        state.reset_after_runtime_load(
            current_save_id.as_deref().unwrap_or(""),
            saved_map,
            &runtime.runtime.active_utterances(),
            runtime.runtime.player_lineage_archive().map(|(library, _)| library.root()),
        );
        state.last_observed_tick = Some(current_tick);
        return;
    }

    // Prune expired human-readable bubbles every frame, even while paused.
    if state.presentation.needs_prune(now_secs, is_alive) {
        state.presentation.prune(now_secs, is_alive);
    }
    if !frame.is_changed() && utterances.is_empty() {
        return;
    }
    if state.last_observed_tick != Some(current_tick) {
        state.last_observed_tick = Some(current_tick);
    }
    let has_unseen_creature = utterances.iter().any(|u| {
        u.source_kind == UtteranceSourceKind::Creature
            && !u.tokens.is_empty()
            && !state.presentation.is_seen(u.utterance_id)
    });
    if !has_unseen_creature {
        return;
    }
    if let Some(ux) = ux.as_deref() {
        state.sync_profile_bindings(&ux.settings.speech_word_bindings_by_save);
    }
    let selected = selection.as_deref().zip(creatures.as_deref()).and_then(|(sel, cr)| selected_organism(sel, cr));
    let state = &mut *state;
    let accepted =
        state.presentation.ingest_world_utterances(&utterances, now_secs, state.narration, selected, is_alive);
    for u in accepted {
        let ledger = u.speaker_id.and_then(|id| runtime.runtime.speech_grounding_for_presentation(id));
        let Ok(req) = creature_speech_request(&u, &state.bindings, ledger) else { continue };
        // Immediately attach bounded unaided rendering so the reply is readable even before/without SLM.
        if let (Some(sp), Ok(r)) = (u.speaker_id, translate_speech_unaided(&req)) {
            if validate_creature_receipt(&r, u.utterance_id, &u.tokens, &req.known_bindings).is_ok() {
                state.presentation.attach_receipt(
                    sp,
                    u.utterance_id,
                    u.emitted_tick,
                    u.tokens.clone(),
                    r,
                    now_secs,
                    true,
                    false,
                );
            }
        }
        if !state.slm_off && worker.active_creature_key() != Some(u.utterance_id) {
            if let Ok(runtime_identity) = SpeechRuntimeIdentity::capture(&runtime.runtime) {
                let ctx = SpeechTranslationJobContext::Creature {
                    speaker_id: u.speaker_id,
                    emitted_tick: u.emitted_tick,
                    request: req.clone(),
                    runtime_identity,
                };
                let _ = worker.start_with_reserved_mask(&req, 0, ctx);
            }
        }
    }
}

fn poll_speech_translation_worker(
    mut runtime: NonSendMut<BrainRuntime>,
    mut worker: NonSendMut<ProductionSpeechTranslationWorker>,
    mut state: ResMut<ConversationLineageUi>,
    mut ux: Option<ResMut<PlayState>>,
    time: Option<Res<bevy::prelude::Time<bevy::time::Real>>>,
) {
    let now_secs = time.as_deref().map_or(0.0, |t| t.elapsed_secs());
    while let Some(SpeechTranslationJobCompletion { context, result }) = worker.poll() {
        if !context.runtime_identity().still_matches(&runtime.runtime) {
            if matches!(context, SpeechTranslationJobContext::Player { .. }) {
                state.input_cue = SpeechInputCue::Unavailable;
            }
            continue;
        }
        match (context, result) {
            (SpeechTranslationJobContext::Player { addressee, source_position, .. }, Ok(r)) => {
                if complete_player_speech(
                    &mut runtime.runtime,
                    &mut state,
                    ux.as_deref_mut(),
                    addressee,
                    source_position,
                    r,
                    PlayerSpeechCompletionOrigin::Worker,
                    now_secs,
                )
                .is_err()
                {
                    state.input_cue = SpeechInputCue::Failed;
                }
            }
            (SpeechTranslationJobContext::Creature { speaker_id: Some(sp), emitted_tick, request, .. }, Ok(r)) => {
                // Validate against the words the speaker knew at emission, even
                // if the world learned a new spelling while the worker ran.
                let utterance_id = request.utterance_id;
                let tokens = request.raw_tokens();
                if validate_creature_receipt(&r, utterance_id, &tokens, &request.known_bindings).is_ok() {
                    let is_alive = runtime
                        .runtime
                        .world()
                        .organism_registry()
                        .get(sp)
                        .is_some_and(|rec| rec.lifecycle().is_alive());
                    state.presentation.attach_receipt(
                        sp,
                        utterance_id,
                        emitted_tick,
                        tokens,
                        r,
                        now_secs,
                        is_alive,
                        true,
                    );
                }
            }
            (SpeechTranslationJobContext::Player { .. }, Err(_)) => state.input_cue = SpeechInputCue::Failed,
            (SpeechTranslationJobContext::Creature { .. }, _) => {}
        }
    }
}

fn translate_speech_unaided(req: &SpeechTranslationRequest) -> alife_core::ContractResult<SpeechTranslationReceipt> {
    translate_speech_unaided_with_reserved_mask(req, 0)
}

fn translate_speech_unaided_with_reserved_mask(
    req: &SpeechTranslationRequest,
    reserved_novel_mask: u64,
) -> alife_core::ContractResult<SpeechTranslationReceipt> {
    BoundedSpeechTranslator::new("alife-bounded-unaided-v1", TranslationAssistance::Disabled)?
        .translate_natural_english_with_reserved_mask(req, reserved_novel_mask)
}

fn translate_speech_assisted_with_fallback(
    req: &SpeechTranslationRequest,
    reserved_novel_mask: u64,
) -> Result<SpeechTranslationReceipt, String> {
    match LlamaCppSpeechTranslator::new(LlamaCppSpeechTranslationConfig {
        timeout_ms: SLM_TRANSLATION_TIMEOUT_MS,
        ..default()
    })
    .map_err(|e| format!("invalid local SLM configuration: {e:?}"))
    .and_then(|t| t.translate_with_reserved_mask(req, reserved_novel_mask))
    {
        Ok(r) => Ok(r),
        Err(e) => translate_speech_unaided_with_reserved_mask(req, reserved_novel_mask)
            .map_err(|fb| format!("{e}; bounded fallback failed: {fb:?}")),
    }
}

pub(crate) fn speech_entry_text(state: &ConversationLineageUi) -> String {
    match state.naming.as_ref().and_then(|d| d.error).or(state.input_error) {
        Some(err) => format!("{}|\n{err}", state.input),
        None => format!("{}|", state.input),
    }
}
pub(crate) fn speech_composer_height(world: &World, size: Vec2) -> Option<f32> {
    composer::composer_height(world, size)
}
pub(crate) fn speech_composer_bottom(world: &World, size: Vec2) -> f32 {
    care_dock::dock_top_from_bottom(world, size)
        + if world.get_resource::<PlayState>().is_some_and(|u| u.last_error.is_some()) { 24.0 } else { 8.0 }
}
pub(crate) fn adapt_speech_composer(world: &mut World) {
    // Keep the draft and its previous focus target intact. Even a cached composer
    // normally reclaims keyboard focus each frame, including after the menu runs.
    if world.resource::<ConversationLineageUi>().input_open {
        use bevy::{a11y::AccessibilityNode, prelude::Display};
        let suspended = world.get_resource::<menu::MenuState>().is_some_and(menu::quit_captures_input);
        for (mut node, mut a) in world
            .query_filtered::<(&mut Node, &mut AccessibilityNode), With<ProductionSpeechComposerBounds>>()
            .iter_mut(world)
        {
            if suspended && node.display != Display::None {
                node.display = Display::None;
                a.set_hidden();
            } else if !suspended && node.display == Display::None {
                node.display = Display::Flex;
                a.clear_hidden();
            }
        }
        if suspended {
            return;
        }
    }
    composer::adapt(world);
}

/// Managed worlds keep immutable manifests next to their save. Standalone
/// saves without a local archive still use the historical profile library.
pub(crate) fn lineage_root_for_save(settings: &Path, save: &Path) -> Result<PathBuf, GameAppShellError> {
    let sibling = crate::new_game_lifecycle::lineage_archive_root(save)?;
    let profile = settings.parent().unwrap_or_else(|| Path::new("."));
    if crate::production_voxel_frontend::managed_world_slot(profile, save) || sibling.try_exists()? {
        Ok(sibling)
    } else {
        Ok(default_lineage_root())
    }
}

pub(crate) fn default_lineage_root() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("A-Life")
        .join("lineage-library")
}
