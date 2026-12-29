//! Player speech and cross-save lineage selection for the production frontend.

use std::{
    borrow::Cow,
    collections::BTreeSet,
    path::{Path, PathBuf},
    thread::{self, JoinHandle},
};

use alife_archive::{LineageGenomeDisplayAbi, LineageLibrary, LineageLibraryConfig, ResolvedFounder};
use alife_core::{
    ArchiveCheckpointDisposition, ArchiveCheckpointRetention, Blake3Digest, BrainCapacityClass, BrainClassId,
    FoundationWeightAsset, FounderMode, FounderSelection, GenomeId, LanguageCodebookV1, LanguageTokenId, LineageId,
    MetricReading, N512FounderFoundationProjection, OrganismId, PassiveLifeStatistics, PassiveMetricKind,
    PolicyBackend, ScaffoldContractError, SensorProfile, SpeechTranslationInput, SpeechTranslationReceipt,
    SpeechTranslationRequest, SurfaceTokenBinding, Tick, UtteranceId, UtteranceSourceKind, Vec3f, WorldEntityId,
};
use alife_semantic::{
    BoundedSpeechTranslator, LlamaCppSpeechTranslationConfig, LlamaCppSpeechTranslator, TranslationAssistance,
};
use alife_world::{
    AssistanceProvenance, FoundationProvenance, Habitat, HabitatActor, HabitatAuthority, HabitatAuthorityError,
    HabitatAuthorityKind, HabitatBreedingReceipt, HabitatCreaturePresentation, HabitatId, HabitatMembership,
    HabitatMode, HabitatOperation, HabitatOperationRequest, HabitatPermissionReceipt, HabitatTagRecord,
    HabitatTransferProvenance, HabitatTransferRecord, HabitatTransferRequest, HeadlessWorld, PossessionProvenance,
    PresentationEvidence, QuarantineProvenance, SelectionExposureProvenance, StableVoxelRefKind, WorldObjectKind,
};
use bevy::{
    ecs::schedule::IntoScheduleConfigs,
    input::{keyboard::KeyboardInput, ButtonState},
    prelude::{
        default, App, BackgroundColor, ButtonInput, ChildOf, Color, Component, DetectChanges, DetectChangesMut, Entity,
        FlexDirection, FlexWrap, GlobalZIndex, KeyCode, MessageReader, MessageWriter, Name, Node, NonSend, NonSendMut,
        ParamSet, PositionType, Query, Res, ResMut, Resource, Text, Text2d, TextColor, TextFont, Transform, UiRect,
        Update, Val, Vec2, Vec3, Visibility, With, Without, World,
    },
};

#[cfg(test)]
#[cfg(test)]
use crate::speech_presentation::named_addressee;
use crate::{
    bevy_shell::{
        LiveBrainPresentationFrameResource, ProductionCuratedFounderResetCommand,
        ProductionCuratedFounderResetResultResource, ProductionGpuBrainRuntimeResource,
    },
    curated_founder_reset::CuratedFounderAgentInput,
    gpu_live_runtime::{CuratedFounderGpuResidencyState, CuratedFounderResetDispatchResult, LiveAgentResetIntent},
    player_settings::{GameAction, SubtitlesMode},
    production_voxel_renderer::{
        care_dock, menu,
        settings_runtime::{self, PlayerSettingsState},
        ui_kit::{self, set_text_if_changed},
        ProductionCreatureAssemblyRoot, ProductionVoxelPresentationSet,
    },
    speech_presentation::{
        creature_speech_request, emit_bound_player_speech, extract_persisted_novel_bindings,
        resolve_addressed_player_speech, trusted_bindings_for_save, validate_creature_receipt,
        CreatureSpeechPresentationBuffer, NarrationDisplayFrequency,
    },
    BevyEntityMap, Fvr03ProductionVoxelSelectionResource, Fvr04ProductionCreatureSceneResource,
    Fvr05ProductionUxStateResource, GameAppShellError, GpuLiveBrainRuntime, ProductionVoxelLaunchSummary,
};

mod bubbles;
pub(crate) mod composer;
pub(crate) mod kinship;
mod naming;
pub(crate) use naming::rename_pressed;

const MAX_TYPED_CHARS: usize = 512;
const MAX_COHORT_SIZE: usize = 16;
const MIN_COHORT_SIZE: usize = 4;
const MAX_LIST_ROW_NODES: usize = 12;
const SLM_TRANSLATION_TIMEOUT_MS: u64 = 5_000;
const LINEAGE_FOOTER_KEYS: &str = "S source  D/Tab data  O sort  Up/Down archive  A add  X remove  H habitat  P partner  1-4 operate  Enter archive reset  V current live Agents  T retry  Y/Esc close";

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
    result: Result<(SpeechTranslationReceipt, Option<String>), String>,
}
struct ActiveSpeechTranslationJob {
    context: SpeechTranslationJobContext,
    handle: JoinHandle<SpeechTranslationJobCompletion>,
}
#[cfg(test)]
type SyntheticSpeechTranslation =
    Box<dyn FnOnce(&SpeechTranslationRequest) -> Result<(SpeechTranslationReceipt, Option<String>), String> + Send>;

#[derive(Default)]
pub(crate) struct ProductionSpeechTranslationWorker {
    player_active: Option<ActiveSpeechTranslationJob>,
    creature_active: Option<ActiveSpeechTranslationJob>,
    #[cfg(test)]
    synthetic_translation: Option<SyntheticSpeechTranslation>,
}
impl ProductionSpeechTranslationWorker {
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum LineageDataFilter {
    #[default]
    All,
    LearnedCheckpoints,
}
impl LineageDataFilter {
    const fn next(self) -> Self {
        match self {
            Self::All => Self::LearnedCheckpoints,
            Self::LearnedCheckpoints => Self::All,
        }
    }
    const fn label(self) -> &'static str {
        match self {
            Self::All => "all evidence",
            Self::LearnedCheckpoints => "learned checkpoints",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum LineageSourceFilter {
    #[default]
    All,
    Run(String),
}
impl LineageSourceFilter {
    fn label(&self) -> &str {
        match self {
            Self::All => "All runs",
            Self::Run(run) => run,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum LineageSort {
    #[default]
    Overall,
    Survival,
    ProblemSolving,
    Language,
    Creature,
}
impl LineageSort {
    const fn next(self) -> Self {
        match self {
            Self::Overall => Self::Survival,
            Self::Survival => Self::ProblemSolving,
            Self::ProblemSolving => Self::Language,
            Self::Language => Self::Creature,
            Self::Creature => Self::Overall,
        }
    }
    const fn label(self) -> &'static str {
        match self {
            Self::Overall => "Overall evidence",
            Self::Survival => "Survival",
            Self::ProblemSolving => "Problem solving",
            Self::Language => "Language (unaided)",
            Self::Creature => "Creature ID",
        }
    }
}

#[derive(Debug, Clone)]
struct LineageUiRow {
    digest: Blake3Digest,
    genome_display_abi: LineageGenomeDisplayAbi,
    source_run_id: String,
    organism_id: OrganismId,
    deceased: bool,
    checkpoint: Option<(Blake3Digest, ArchiveCheckpointRetention)>,
    survival_ticks: Option<u64>,
    problem_q16: Option<u32>,
    language_unaided_q16: Option<u32>,
    language_assisted_q16: Option<u32>,
    overall_q16: Option<u32>,
    genome_id: GenomeId,
    lineage_id: Option<LineageId>,
    brain_class_id: BrainClassId,
    birth_tick: Tick,
    death_tick: Option<Tick>,
}

#[derive(Debug, Clone, PartialEq)]
struct HabitatLabView {
    focus: Habitat,
    membership: HabitatMembership,
    policy: PolicyBackend,
    presentation: HabitatCreaturePresentation,
    tagged_for_focus: bool,
    last_transfer: Option<HabitatTransferRecord>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HabitatLabCommand {
    Tag,
    Capture,
    Test,
    Reintroduce,
    MembershipControl,
    StructuredEducation,
    ExplicitBreed,
}
#[derive(Debug, Clone, PartialEq, Eq)]
enum HabitatLabOutcome {
    Tagged(HabitatTagRecord),
    Authorized(HabitatPermissionReceipt),
    Transferred(HabitatTransferRecord),
    Breeding(HabitatBreedingReceipt),
}

fn habitat_lab_view(
    world: &HeadlessWorld,
    org: OrganismId,
    focus_id: Option<HabitatId>,
) -> Result<HabitatLabView, String> {
    let auth = world.habitat_authority();
    let membership = auth
        .membership(org)
        .cloned()
        .ok_or_else(|| format!("missing habitat membership for creature {}", org.raw()))?;
    let focus_id = focus_id.unwrap_or(membership.habitat_id);
    let focus = auth.habitat(focus_id).cloned().ok_or_else(|| format!("unknown habitat {}", focus_id.raw()))?;
    let presentation = world
        .habitat_presentation_projection()
        .map_err(|e| e.to_string())?
        .creatures
        .into_iter()
        .find(|c| c.organism_id == org)
        .ok_or_else(|| format!("missing habitat presentation for creature {}", org.raw()))?;
    Ok(HabitatLabView {
        focus,
        membership,
        policy: auth.cognition_policy(focus_id).map_err(|e| e.to_string())?,
        presentation,
        tagged_for_focus: auth.tags().iter().any(|t| t.reserve_id == focus_id && t.organism_id == org),
        last_transfer: auth.transfers().iter().rev().find(|t| t.organism_id == org).cloned(),
    })
}

fn transfer_with_authority(
    auth: &mut HabitatAuthority,
    organism_id: OrganismId,
    new_habitat_id: HabitatId,
    tick: Tick,
    kind: HabitatAuthorityKind,
    assistance: AssistanceProvenance,
) -> Result<HabitatTransferRecord, HabitatAuthorityError> {
    let expected_prior_habitat_id =
        auth.membership(organism_id).ok_or(HabitatAuthorityError::UnknownCreature(organism_id))?.habitat_id;
    auth.transfer(HabitatTransferRequest {
        organism_id,
        expected_prior_habitat_id,
        new_habitat_id,
        tick,
        provenance: HabitatTransferProvenance {
            actor: Some(HabitatActor::Player),
            authority: Some(kind),
            quarantine: Some(QuarantineProvenance::NotRequired),
            assistance: Some(assistance),
            foundation: Some(FoundationProvenance::Unknown),
            possession: Some(PossessionProvenance::NotPossessed),
            selection_exposure: Some(SelectionExposureProvenance::Unknown),
        },
    })
}

fn apply_habitat_lab_command(
    world: &mut HeadlessWorld,
    org: OrganismId,
    focus_id: HabitatId,
    partner: Option<OrganismId>,
    command: HabitatLabCommand,
) -> Result<HabitatLabOutcome, HabitatAuthorityError> {
    let tick = world.tick();
    let mut auth = world.habitat_authority().clone();
    let focus = auth.habitat(focus_id).cloned().ok_or(HabitatAuthorityError::UnknownHabitat(focus_id))?;
    let first_wild = |a: &HabitatAuthority| a.habitats().iter().find(|h| h.mode == HabitatMode::Wild).map(|h| h.id);
    let outcome = match command {
        HabitatLabCommand::Tag => {
            HabitatLabOutcome::Tagged(auth.tag_creature(focus_id, org, tick, HabitatActor::Player)?)
        }
        HabitatLabCommand::ExplicitBreed => {
            let p = partner
                .ok_or(HabitatAuthorityError::MalformedOperation("explicit breeding requires a selected partner"))?;
            HabitatLabOutcome::Breeding(crate::produce_habitat_lab_explicit_breed_receipt(world, org, focus_id, p)?)
        }
        op => {
            let operation = match op {
                HabitatLabCommand::Capture => HabitatOperation::Capture,
                HabitatLabCommand::Test => HabitatOperation::Test,
                HabitatLabCommand::Reintroduce => HabitatOperation::Reintroduce,
                HabitatLabCommand::MembershipControl => HabitatOperation::MembershipControl,
                HabitatLabCommand::StructuredEducation => HabitatOperation::StructuredEducation,
                _ => unreachable!(),
            };
            let receipt = auth.authorize_operation(HabitatOperationRequest {
                habitat_id: focus_id,
                organism_id: org,
                operation,
                actor: HabitatActor::Player,
                tick,
            })?;
            match op {
                HabitatLabCommand::Capture => {
                    let cur = auth.membership(org).ok_or(HabitatAuthorityError::UnknownCreature(org))?.habitat_id;
                    if cur == focus_id {
                        HabitatLabOutcome::Authorized(receipt)
                    } else {
                        HabitatLabOutcome::Transferred(transfer_with_authority(
                            &mut auth,
                            org,
                            focus_id,
                            tick,
                            HabitatAuthorityKind::ReserveKeeper,
                            AssistanceProvenance::CaptureTransport,
                        )?)
                    }
                }
                HabitatLabCommand::Reintroduce => {
                    let m = auth.membership(org).cloned().ok_or(HabitatAuthorityError::UnknownCreature(org))?;
                    let target = auth
                        .habitat(m.origin_habitat_id)
                        .filter(|h| h.mode == HabitatMode::Wild)
                        .map(|h| h.id)
                        .or_else(|| first_wild(&auth))
                        .ok_or(HabitatAuthorityError::MalformedOperation("reintroduction requires a wild habitat"))?;
                    HabitatLabOutcome::Transferred(transfer_with_authority(
                        &mut auth,
                        org,
                        target,
                        tick,
                        HabitatAuthorityKind::ReserveKeeper,
                        AssistanceProvenance::Unassisted,
                    )?)
                }
                HabitatLabCommand::MembershipControl => {
                    let cur = auth.membership(org).ok_or(HabitatAuthorityError::UnknownCreature(org))?.habitat_id;
                    let target = if cur == focus_id {
                        first_wild(&auth).ok_or(HabitatAuthorityError::MalformedOperation(
                            "membership release requires a wild habitat",
                        ))?
                    } else {
                        focus_id
                    };
                    let kind = match focus.mode {
                        HabitatMode::Reserve => HabitatAuthorityKind::ReserveKeeper,
                        HabitatMode::Managed => HabitatAuthorityKind::ManagedController,
                        HabitatMode::School => HabitatAuthorityKind::SchoolAdministrator,
                        HabitatMode::Wild => {
                            return Err(HabitatAuthorityError::IllegalModeOperation { mode: focus.mode, operation })
                        }
                    };
                    HabitatLabOutcome::Transferred(transfer_with_authority(
                        &mut auth,
                        org,
                        target,
                        tick,
                        kind,
                        AssistanceProvenance::Unassisted,
                    )?)
                }
                _ => HabitatLabOutcome::Authorized(receipt),
            }
        }
    };
    world.replace_habitat_authority(auth)?;
    Ok(outcome)
}

fn habitat_operation_status(res: &Result<HabitatLabOutcome, HabitatAuthorityError>) -> String {
    match res {
        Ok(HabitatLabOutcome::Tagged(r)) => {
            format!("Reserve tag recorded for creature {} (tag {})", r.organism_id.raw(), r.sequence)
        }
        Ok(HabitatLabOutcome::Authorized(r)) => {
            format!("Authorized {:?} for creature {} in {:?}", r.operation, r.organism_id.raw(), r.mode)
        }
        Ok(HabitatLabOutcome::Transferred(r)) => format!(
            "Transferred creature {} from habitat {} to {}",
            r.organism_id.raw(),
            r.prior_habitat_id.raw(),
            r.new_habitat_id.raw()
        ),
        Ok(HabitatLabOutcome::Breeding(r)) => format!(
            "Authorized explicit breeding for creatures {} and {} in {:?}",
            r.first_parent.raw(),
            r.second_parent.raw(),
            r.mode
        ),
        Err(e) => format!("Rejected: {e}"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineageLabSectionKind {
    Filters,
    List,
    Details,
    Habitat,
    Founder,
    Cohort,
}

#[derive(Debug, Clone, Copy, Resource)]
struct LineageLabLayout {
    critical_font_size: f32,
    visible_rows: usize,
    sections: [(f32, f32, f32, f32); 6],
}
impl LineageLabLayout {
    fn for_resolution(width: u32, height: u32) -> Self {
        let compact = width < 1_600 || height < 900;
        Self {
            critical_font_size: if compact { 12.0 } else { 14.0 },
            visible_rows: if compact { 8 } else { MAX_LIST_ROW_NODES },
            sections: [
                (1., 9., 20., 63.),
                (22., 9., 48., 63.),
                (71., 9., 28., 21.),
                (71., 31., 28., 25.),
                (71., 57., 28., 15.),
                (1., 73., 98., 22.),
            ],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CohortEditError {
    Duplicate,
    Full,
}
fn add_founder_selection(cohort: &mut Vec<FounderSelection>, sel: FounderSelection) -> Result<(), CohortEditError> {
    if cohort.iter().any(|e| e.source_manifest_digest == sel.source_manifest_digest) {
        return Err(CohortEditError::Duplicate);
    }
    if cohort.len() >= MAX_COHORT_SIZE {
        return Err(CohortEditError::Full);
    }
    cohort.push(sel);
    Ok(())
}
fn founder_cohort_ready(cohort: &[FounderSelection]) -> bool {
    (MIN_COHORT_SIZE..=MAX_COHORT_SIZE).contains(&cohort.len())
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
pub struct ProductionConversationLineageUiState {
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
    raw_tokens_visible: bool,
    slm_off: bool,
    developer_overlay: bool,
    bindings: Vec<SurfaceTokenBinding>,
    active_save_id: Option<String>,
    last_observed_tick: Option<Tick>,
    pub(super) presentation: CreatureSpeechPresentationBuffer,
    pub(crate) last_player_emission: Option<(u64, Vec3f)>,
    last_player_receipt: Option<SpeechTranslationReceipt>,
    last_creature_receipt: Option<SpeechTranslationReceipt>,
    last_creature_utterance_id: Option<UtteranceId>,
    last_creature_speaker: Option<OrganismId>,
    creature_utterance_active: bool,
    status: String,
    lineage_root: PathBuf,
    lineage_open: bool,
    family_open: bool,
    family_capture: bool,
    lineage_source_filter: LineageSourceFilter,
    lineage_data_filter: LineageDataFilter,
    lineage_sort: LineageSort,
    lineage_loaded: bool,
    lineage_rows: Vec<LineageUiRow>,
    lineage_indices: Vec<usize>,
    lineage_cursor: usize,
    cohort: Vec<FounderSelection>,
    habitat_focus_id: Option<HabitatId>,
    habitat_partner_id: Option<OrganismId>,
}

impl ProductionConversationLineageUiState {
    pub(crate) fn new(summary: &ProductionVoxelLaunchSummary, lineage_root: PathBuf) -> Self {
        let iface = &summary.player_settings.interface;
        let save_id = summary.save_metadata.save_id.clone();
        Self {
            narration: NarrationDisplayFrequency::from_setting(iface.speech_frequency),
            rendered_translation_visible: iface.subtitles_mode == SubtitlesMode::FullWithTranslation,
            raw_tokens_visible: summary.developer_overlay,
            slm_off: true,
            developer_overlay: summary.developer_overlay,
            bindings: trusted_bindings_for_save(&save_id, &summary.ui_settings.speech_word_bindings_by_save),
            active_save_id: (!save_id.trim().is_empty()).then_some(save_id),
            status: "Lineage Library loads when opened".into(),
            lineage_root,
            ..Default::default()
        }
    }
    pub(crate) fn reset_after_runtime_load(
        &mut self,
        save_id: &str,
        saved_bindings_by_save: &std::collections::BTreeMap<String, Vec<SurfaceTokenBinding>>,
        already_on_bus: &[alife_world::AudibleUtterance],
        lineage_root: Option<&Path>,
    ) {
        if let Some(root) = lineage_root {
            self.lineage_root = root.to_owned();
        }
        self.lineage_loaded = false;
        self.lineage_open = false;
        self.lineage_rows.clear();
        self.lineage_indices.clear();
        self.lineage_cursor = 0;
        self.lineage_source_filter = LineageSourceFilter::All;
        self.cohort.clear();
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
        self.last_player_receipt = None;
        self.last_creature_receipt = None;
        self.last_creature_utterance_id = None;
        self.last_creature_speaker = None;
        self.creature_utterance_active = false;
        self.habitat_focus_id = None;
        self.habitat_partner_id = None;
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
                .get_resource::<Fvr03ProductionVoxelSelectionResource>()
                .and_then(|s| s.selected)
                .is_some_and(|s| s.kind == StableVoxelRefKind::Creature && s.stable_id.is_some());
        rename
            || (!feed_open
                && settings_runtime::is_action_just_pressed(world.get_resource(), keys, GameAction::OpenSpeech))
    }
    pub(crate) const fn captures_menu_input(&self) -> bool {
        self.input_open || self.lineage_open || self.input_capture_held || self.family_open || self.family_capture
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
        self.status = "Player speech input opened at the Hand".into();
    }
    fn accept_player_speech_translation(&mut self) {
        self.input.clear();
        self.input_open = false;
        self.input_help_open = false;
        self.input_cue = SpeechInputCue::Pending;
        self.status = "Translating player speech".into();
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
    pub(crate) fn prepare_recorded_speech_capture(&mut self) {
        self.lineage_open = false;
        self.input_open = true;
        self.address_selected = true;
        self.input = "what are you doing?".into();
        self.status = "Player speech is spatial perception at the Hand".into();
    }
    pub(crate) fn prepare_recorded_lineage_capture(&mut self) {
        self.ensure_lineage_loaded();
        self.input_open = false;
        self.lineage_open = true;
        self.status = "Choose archived founders from this run or earlier simulations".into();
    }
    pub(crate) fn clear_recorded_capture(&mut self) {
        self.input_open = false;
        self.lineage_open = false;
    }

    // The archive and filters change on user actions. Reuse the order for input and rendering.
    fn rebuild_lineage_index(&mut self) {
        let indices = &mut self.lineage_indices;
        self.lineage_cursor = 0;
        indices.clear();
        indices.extend(self.lineage_rows.iter().enumerate().filter_map(|(i, row)| {
            let src_ok = match &self.lineage_source_filter {
                LineageSourceFilter::All => true,
                LineageSourceFilter::Run(r) => row.source_run_id == *r,
            };
            (src_ok && (self.lineage_data_filter == LineageDataFilter::All || row.checkpoint.is_some())).then_some(i)
        }));
        indices.sort_by(|&l, &r| {
            let (a, b) = (&self.lineage_rows[l], &self.lineage_rows[r]);
            let ord = match self.lineage_sort {
                LineageSort::Overall => b.overall_q16.cmp(&a.overall_q16),
                LineageSort::Survival => b.survival_ticks.cmp(&a.survival_ticks),
                LineageSort::ProblemSolving => b.problem_q16.cmp(&a.problem_q16),
                LineageSort::Language => b.language_unaided_q16.cmp(&a.language_unaided_q16),
                LineageSort::Creature => a.organism_id.raw().cmp(&b.organism_id.raw()),
            };
            ord.then_with(|| a.source_run_id.cmp(&b.source_run_id))
                .then_with(|| a.organism_id.raw().cmp(&b.organism_id.raw()))
        });
    }
    fn current_row(&self) -> Option<&LineageUiRow> {
        self.lineage_indices.get(self.lineage_cursor).map(|&i| &self.lineage_rows[i])
    }
    fn ensure_lineage_loaded(&mut self) {
        if self.lineage_loaded {
            return;
        }
        match load_lineage_rows(&self.lineage_root) {
            Ok(rows) => {
                self.status = format!("Lineage Library: {} current archives", rows.len());
                self.lineage_rows = rows;
            }
            Err(e) => {
                self.status = format!("Lineage Library unavailable: {e}");
                self.lineage_rows.clear();
            }
        }
        self.lineage_loaded = true;
        self.rebuild_lineage_index();
    }
    fn cycle_source_filter(&mut self) {
        let runs = self.lineage_rows.iter().map(|r| &r.source_run_id);
        let next = match &self.lineage_source_filter {
            LineageSourceFilter::All => runs.min(),
            LineageSourceFilter::Run(current) if runs.clone().any(|run| run == current) => {
                runs.filter(|&run| run > current).min()
            }
            LineageSourceFilter::Run(_) => None,
        };
        self.lineage_source_filter = next.cloned().map_or(LineageSourceFilter::All, LineageSourceFilter::Run);
    }
}

#[derive(Component)]
pub(crate) struct ProductionSpeechEntryPanel;
#[derive(Component)]
pub(crate) struct ProductionSpeechComposerBounds;
#[derive(Component)]
struct ProductionSpeechControlsPanel;
#[derive(Component)]
struct ProductionSpeechDeveloperPanel;
#[derive(Component)]
struct ProductionCreatureSpeechBubble;
#[derive(Component)]
struct ProductionLineageLibraryPanel;
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
enum LineageLabTextRole {
    Header,
    FilterTitle,
    FilterSource,
    FilterData,
    FilterSort,
    ListTitle,
    ListHeader,
    ListRow(usize),
    DetailTitle,
    DetailIdentity,
    DetailProvenance,
    DetailMetrics,
    HabitatTitle,
    HabitatMembership,
    HabitatProvenance,
    HabitatRelationships,
    HabitatSpeech,
    HabitatControls,
    FounderTitle,
    FounderGenetic,
    CohortHeader,
    CohortSlot(usize),
    Footer,
}

pub fn install_production_conversation_lineage_ui(app: &mut App, summary: &ProductionVoxelLaunchSummary) {
    let layout = LineageLabLayout::for_resolution(summary.resolution.0, summary.resolution.1);
    let lineage_root = app
        .world()
        .get_non_send::<ProductionGpuBrainRuntimeResource>()
        .and_then(|r| r.runtime.player_lineage_archive())
        .map_or_else(default_lineage_root, |(library, _)| library.root().to_owned());
    let mut state = ProductionConversationLineageUiState::new(summary, lineage_root);
    if let Some(owner) = app.world().get_non_send::<ProductionGpuBrainRuntimeResource>() {
        state.presentation.reset_for_reload(&owner.runtime.active_utterances());
    }
    app.insert_resource(state).insert_non_send(ProductionSpeechTranslationWorker::default()).insert_resource(layout);
    spawn_ui(app.world_mut(), layout);
    bubbles::install(app);
    kinship::install(app);
    app.add_systems(
        Update,
        composer::collect_input
            .after(care_dock::collect_input)
            .before(menu::handle_input)
            .in_set(ProductionVoxelPresentationSet::Input),
    )
    .add_systems(
        Update,
        handle_production_conversation_lineage_input
            .after(menu::handle_input)
            .in_set(ProductionVoxelPresentationSet::Input),
    )
    .add_systems(
        Update,
        (
            poll_speech_translation_worker,
            refresh_creature_speech_receipt,
            sync_production_conversation_lineage_ui,
            adapt_speech_composer,
            sync_production_lineage_laboratory_ui,
        )
            .chain()
            .in_set(ProductionVoxelPresentationSet::RootReaders),
    );
}

pub(crate) fn spawn_speech_entry(world: &mut World) {
    composer::spawn(world);
}

#[cfg(test)]
pub(crate) fn collect_speech_input_for_test(world: &mut World) {
    composer::collect_input(world);
}

fn spawn_ui(world: &mut World, layout: LineageLabLayout) {
    spawn_speech_entry(world);
    world.spawn((
        Name::new("A-Life conversation controls"),
        ui_kit::live_label("Enter speak | Y Lineage Library", 12.0, Color::srgb(0.86, 0.93, 0.82)),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(18.0),
            bottom: Val::Px(100.0),
            padding: UiRect::all(Val::Px(8.0)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.015, 0.026, 0.018, 0.76)),
        GlobalZIndex(70),
        Visibility::Hidden,
        ProductionSpeechControlsPanel,
    ));
    world.spawn((
        Name::new("A-Life developer speech inspector"),
        ui_kit::live_label("Speech Inspector [DEV ONLY]", 13.0, Color::srgb(0.88, 0.96, 0.80)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(54.0),
            right: Val::Px(18.0),
            width: Val::Px(340.0),
            padding: UiRect::all(Val::Px(12.0)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.010, 0.025, 0.014, 0.92)),
        GlobalZIndex(90),
        Visibility::Hidden,
        ProductionSpeechDeveloperPanel,
    ));
    world.spawn((
        Name::new("A-Life literal creature speech bubble"),
        Text2d::new(""),
        TextFont::from_font_size(18.0),
        TextColor(Color::srgb(0.18, 0.15, 0.09)),
        Transform::from_xyz(0.0, 3.0, 0.0),
        Visibility::Hidden,
        ProductionCreatureSpeechBubble,
    ));
    let root = world
        .spawn((
            Name::new("A-Life Lineage Library"),
            Node {
                position_type: PositionType::Absolute,
                top: Val::Percent(1.0),
                left: Val::Percent(1.0),
                right: Val::Percent(1.0),
                bottom: Val::Percent(1.0),
                padding: UiRect::all(Val::Px(18.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.014, 0.028, 0.020, 1.0)),
            GlobalZIndex(100),
            Visibility::Hidden,
            ProductionLineageLibraryPanel,
        ))
        .id();

    let fs = layout.critical_font_size;
    let abs = |l, t, w, h| Node {
        position_type: PositionType::Absolute,
        left: Val::Percent(l),
        top: Val::Percent(t),
        width: Val::Percent(w),
        height: Val::Percent(h),
        ..default()
    };
    let flow = || Node {
        width: Val::Percent(100.0),
        min_height: Val::Px(18.0),
        padding: UiRect::axes(Val::Px(3.0), Val::Px(2.0)),
        ..default()
    };
    let spawn_txt = |w: &mut World, p, role, val: &str, sz, node| {
        w.spawn((
            Name::new(format!("Lineage laboratory {role:?}")),
            ui_kit::live_label(val, sz, Color::srgb(0.92, 0.90, 0.74)),
            node,
            Visibility::Inherited,
            ChildOf(p),
            role,
        ));
    };
    let spawn_sec = |w: &mut World, kind: LineageLabSectionKind| {
        let (l, t, wi, h) = layout.sections[kind as usize];
        let is_c = kind == LineageLabSectionKind::Cohort;
        let mut node = abs(l, t, wi, h);
        node.flex_direction = if is_c { FlexDirection::Row } else { FlexDirection::Column };
        node.flex_wrap = if is_c { FlexWrap::Wrap } else { FlexWrap::NoWrap };
        node.padding = UiRect::all(Val::Px(10.0));
        node.row_gap = Val::Px(4.0);
        w.spawn((
            Name::new(format!("Lineage laboratory {kind:?} section")),
            node,
            BackgroundColor(Color::srgba(0.028, 0.050, 0.035, 0.92)),
            ChildOf(root),
        ))
        .id()
    };

    spawn_txt(world, root, LineageLabTextRole::Header, "LINEAGE LIBRARY", fs + 8.0, abs(1., 1., 98., 6.));
    spawn_txt(world, root, LineageLabTextRole::Footer, LINEAGE_FOOTER_KEYS, fs, abs(1., 95., 98., 4.));
    for &(kind, sz, entries) in &[
        (
            LineageLabSectionKind::Filters,
            fs,
            &[
                (LineageLabTextRole::FilterTitle, "FIND CREATURES"),
                (LineageLabTextRole::FilterSource, "Source: All runs"),
                (LineageLabTextRole::FilterData, "Data: all evidence"),
                (LineageLabTextRole::FilterSort, "Sort: Overall evidence"),
            ][..],
        ),
        (
            LineageLabSectionKind::Details,
            fs,
            &[
                (LineageLabTextRole::DetailTitle, "SELECTED CREATURE"),
                (LineageLabTextRole::DetailIdentity, "No archive selected"),
                (LineageLabTextRole::DetailProvenance, "Provenance: Unknown"),
                (LineageLabTextRole::DetailMetrics, "Evidence: Unknown"),
            ][..],
        ),
        (
            LineageLabSectionKind::Habitat,
            fs - 1.0,
            &[
                (LineageLabTextRole::HabitatTitle, "HABITAT LABORATORY"),
                (LineageLabTextRole::HabitatMembership, "Selected world creature: None"),
                (LineageLabTextRole::HabitatProvenance, "Transfer provenance: Unknown"),
                (LineageLabTextRole::HabitatRelationships, "Relationships: Unknown"),
                (LineageLabTextRole::HabitatSpeech, "Grounded utterance: Unknown"),
                (LineageLabTextRole::HabitatControls, "No habitat operations available"),
            ][..],
        ),
        (
            LineageLabSectionKind::Founder,
            fs,
            &[
                (LineageLabTextRole::FounderTitle, "GENETIC FOUNDERS"),
                (LineageLabTextRole::FounderGenetic, "Genetic Founder"),
            ][..],
        ),
    ] {
        let sec = spawn_sec(world, kind);
        for &(role, txt) in entries {
            spawn_txt(world, sec, role, txt, sz, flow());
        }
    }
    let list = spawn_sec(world, LineageLabSectionKind::List);
    spawn_txt(world, list, LineageLabTextRole::ListTitle, "CREATURE ARCHIVES", fs + 2.0, flow());
    spawn_txt(
        world,
        list,
        LineageLabTextRole::ListHeader,
        "CREATURE      RUN          SURVIVAL   PROBLEM   LANGUAGE   CHECKPOINT",
        fs - 1.0,
        flow(),
    );
    for i in 0..MAX_LIST_ROW_NODES {
        spawn_txt(world, list, LineageLabTextRole::ListRow(i), "", fs, flow());
    }

    let cohort = spawn_sec(world, LineageLabSectionKind::Cohort);
    spawn_txt(
        world,
        cohort,
        LineageLabTextRole::CohortHeader,
        "FOUNDER COHORT 0/16  /  4 required  [A add] [X remove] [Enter reset] [V live] [T retry]",
        fs,
        Node { width: Val::Percent(100.0), height: Val::Percent(20.0), ..default() },
    );
    for i in 0..MAX_COHORT_SIZE {
        spawn_txt(
            world,
            cohort,
            LineageLabTextRole::CohortSlot(i),
            &format!("{}  Empty", i + 1),
            fs - 1.0,
            Node {
                width: Val::Percent(12.5),
                height: Val::Percent(38.0),
                padding: UiRect::all(Val::Px(3.0)),
                ..default()
            },
        );
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LineageResetMappingError {
    CohortSize { actual: usize },
    ArchiveOpen { reason: String },
    ArchiveManifest { digest: Blake3Digest, reason: String },
    FounderMode { digest: Blake3Digest },
    SensorProfileMismatch { digest: Blake3Digest },
    FoundationMismatch { digest: Blake3Digest, field: &'static str },
    MissingLiveAgent { organism_id: OrganismId },
    AmbiguousLiveAgent { organism_id: OrganismId, count: usize },
    NonAgentBinding { organism_id: OrganismId },
    MissingOrganismBinding { world_entity_id: WorldEntityId },
    DuplicateWorldEntityId { world_entity_id: WorldEntityId },
    DuplicateOrganismId { organism_id: OrganismId },
    NoLiveAgents,
    ArchiveCohort { reason: String },
    RuntimeCompatibility { reason: String },
    PopulationOverflow,
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct RuntimeSaveAuthority {
    save_id: String,
    deterministic_seed: u64,
    sensor_profile: SensorProfile,
}

fn runtime_save_authority(rt: &GpuLiveBrainRuntime) -> Result<RuntimeSaveAuthority, LineageResetMappingError> {
    use LineageResetMappingError as E;
    let auth = rt.live_save_authority_view().map_err(|e| E::RuntimeCompatibility {
        reason: format!("current GPU runtime authority is unavailable: {e}"),
    })?;
    let mut cur = BTreeSet::new();
    for obj in rt.world().object_snapshot_map().values().filter(|o| o.kind == WorldObjectKind::Agent) {
        let organism_id = obj.organism_id.ok_or(E::MissingOrganismBinding { world_entity_id: obj.id })?;
        if !cur.insert(organism_id.raw()) {
            return Err(E::AmbiguousLiveAgent { organism_id, count: 2 });
        }
    }
    if cur.is_empty() {
        return Err(E::NoLiveAgents);
    }
    if auth.organism_ids.len() != cur.len() {
        return Err(E::RuntimeCompatibility {
            reason: format!(
                "current runtime authority has {} creatures for {} current Agents",
                auth.organism_ids.len(),
                cur.len()
            ),
        });
    }
    let mut saved = BTreeSet::new();
    for org in auth.organism_ids {
        if !cur.contains(&org.raw()) {
            return Err(E::RuntimeCompatibility {
                reason: format!(
                    "runtime authority contains organism {} absent from the current Agent world",
                    org.raw()
                ),
            });
        }
        if !saved.insert(org.raw()) {
            return Err(E::RuntimeCompatibility {
                reason: format!("current runtime authority contains duplicate organism {}", org.raw()),
            });
        }
    }
    if saved != cur {
        return Err(E::RuntimeCompatibility {
            reason: "current runtime save does not cover every current Agent".into(),
        });
    }
    Ok(RuntimeSaveAuthority {
        save_id: auth.save_id,
        deterministic_seed: auth.deterministic_seed,
        sensor_profile: auth.sensor_profile,
    })
}

fn map_lineage_cohort(
    root: &Path,
    cohort: &[FounderSelection],
    world: &HeadlessWorld,
    target_save_id: &str,
    deterministic_seed: u64,
    sensor_profile: SensorProfile,
) -> Result<LiveAgentResetIntent, LineageResetMappingError> {
    use LineageResetMappingError as E;
    if !founder_cohort_ready(cohort) {
        return Err(E::CohortSize { actual: cohort.len() });
    }
    if let Some(s) = cohort.iter().find(|s| s.mode != FounderMode::GeneticFounder) {
        return Err(E::FounderMode { digest: s.source_manifest_digest });
    }
    let lib = LineageLibrary::open(LineageLibraryConfig::profile_default(root))
        .map_err(|e| E::ArchiveOpen { reason: e.to_string() })?;
    let f_asset = FoundationWeightAsset::builtin_nano512_v1(sensor_profile)
        .map_err(|e| E::RuntimeCompatibility { reason: format!("checked Nano512 foundation is unavailable: {e}") })?;
    let f_bytes = f_asset.encode_canonical().map_err(|e| E::RuntimeCompatibility {
        reason: format!("checked Nano512 foundation cannot be encoded: {e}"),
    })?;
    let resolved = lib
        .resolve_founder_cohort(target_save_id, deterministic_seed, cohort)
        .map_err(|e| E::ArchiveCohort { reason: e.to_string() })?;
    let snapshots = world.object_snapshot_map();
    let mut bindings = Vec::with_capacity(cohort.len());
    for founder in &resolved.founders {
        let digest = founder.selection.source_manifest_digest;
        if founder.selection.mode != FounderMode::GeneticFounder {
            return Err(E::FounderMode { digest });
        }
        validate_resolved_genetic_founder(&lib, founder, sensor_profile, &f_asset, &f_bytes)?;
        let organism_id = founder.manifest.genetic.organism_id;
        let mut matching = snapshots.values().filter(|o| o.organism_id == Some(organism_id));
        let agent = matching.next().ok_or(E::MissingLiveAgent { organism_id })?;
        let count = 1 + matching.count();
        if count > 1 {
            return Err(E::AmbiguousLiveAgent { organism_id, count });
        }
        if agent.kind != WorldObjectKind::Agent {
            return Err(E::NonAgentBinding { organism_id });
        }
        bindings.push((agent.id, organism_id));
    }
    ordered_live_agent_intent(bindings)
}

fn validate_resolved_genetic_founder(
    lib: &LineageLibrary,
    founder: &ResolvedFounder,
    sensor_profile: SensorProfile,
    expected_foundation: &FoundationWeightAsset,
    expected_bytes: &[u8],
) -> Result<(), LineageResetMappingError> {
    use LineageResetMappingError as E;
    let digest = founder.selection.source_manifest_digest;
    let mm = |field| E::FoundationMismatch { digest, field };
    let me = |msg: &str, e: &dyn std::fmt::Display| E::ArchiveManifest { digest, reason: format!("{msg}: {e}") };
    let g = &founder.manifest.genetic;
    if g.sensor_profile != sensor_profile {
        return Err(E::SensorProfileMismatch { digest });
    }
    if g.brain_class_id != BrainCapacityClass::N512_ID || founder.genome.brain_class_id != BrainCapacityClass::N512_ID {
        return Err(mm("architecture/brain class"));
    }
    let cap = BrainCapacityClass::production_for_id(g.brain_class_id).map_err(|_| mm("architecture/brain class"))?;
    let fb = founder.foundation_bytes.as_deref().ok_or_else(|| mm("foundation asset presence"))?;
    let f = FoundationWeightAsset::decode_canonical(fb).map_err(|e| me("foundation asset is invalid", &e))?;
    if fb != expected_bytes || &f != expected_foundation {
        return Err(mm("exact checked Nano512 foundation payload"));
    }
    let fm = f.manifest();
    if g.foundation_id != Some(fm.foundation_id())
        || g.foundation_version != Some(fm.foundation_version())
        || g.compatibility_family_id != Some(fm.compatibility_family_id())
        || g.foundation_payload_digest != Some(f.digest())
    {
        return Err(mm("foundation identity/version/compatibility/payload"));
    }
    let expressed = lib
        .load_creature_genome(&founder.manifest)
        .map_err(|e| me("archived composite founder genotype is invalid", &e))?
        .express()
        .map_err(|e| me("archived composite founder cannot express", &e))?;
    if expressed.brain_genome != founder.genome {
        return Err(mm("composite/source brain genome"));
    }
    let proj = N512FounderFoundationProjection::compile(&expressed, sensor_profile, &f)
        .map_err(|e| me("archived genetic founder cannot project against Nano512", &e))?;
    let pheno = proj.compiled_phenotype();
    pheno.validate_against(&cap).map_err(|e| me("compiled genetic founder phenotype is invalid", &e))?;
    f.validate_against(pheno).map_err(|_| mm("foundation ABI/route/plasticity/address-map contract"))?;
    let abi = pheno.foundation_abi();
    if g.genome_id != founder.genome.id
        || g.lineage_id != founder.genome.lineage_id
        || g.phenotype_hash != pheno.phenotype_hash()
        || g.foundation_id != abi.foundation_id()
        || g.foundation_version != abi.foundation_version()
        || g.compatibility_family_id != abi.compatibility_family_id()
        || g.foundation_payload_digest != abi.foundation_payload_digest()
        || g.persistent_address_map_digest != pheno.persistent_address_map().digest()
        || g.language_codebook_id != pheno.language_codebook().id()
        || g.language_codebook_digest != pheno.language_codebook().canonical_digest()
    {
        return Err(mm("manifest phenotype/ABI/address-map/language compatibility"));
    }
    Ok(())
}

fn map_lineage_enter_command(
    root: &Path,
    cohort: &[FounderSelection],
    world: &HeadlessWorld,
    save_id: &str,
    seed: u64,
    profile: SensorProfile,
) -> Result<ProductionCuratedFounderResetCommand, LineageResetMappingError> {
    map_lineage_cohort(root, cohort, world, save_id, seed, profile).map(ProductionCuratedFounderResetCommand::Attempt)
}

fn map_current_live_command(
    world: &HeadlessWorld,
) -> Result<ProductionCuratedFounderResetCommand, LineageResetMappingError> {
    let bindings = world
        .object_snapshot_map()
        .values()
        .filter(|o| o.kind == WorldObjectKind::Agent)
        .map(|o| {
            o.organism_id
                .map(|id| (o.id, id))
                .ok_or(LineageResetMappingError::MissingOrganismBinding { world_entity_id: o.id })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if bindings.is_empty() {
        return Err(LineageResetMappingError::NoLiveAgents);
    }
    ordered_live_agent_intent(bindings).map(ProductionCuratedFounderResetCommand::Attempt)
}

fn ordered_live_agent_intent(
    mut bindings: Vec<(WorldEntityId, OrganismId)>,
) -> Result<LiveAgentResetIntent, LineageResetMappingError> {
    let (mut wids, mut oids) = (BTreeSet::new(), BTreeSet::new());
    for &(wid, oid) in &bindings {
        if !wids.insert(wid.raw()) {
            return Err(LineageResetMappingError::DuplicateWorldEntityId { world_entity_id: wid });
        }
        if !oids.insert(oid.raw()) {
            return Err(LineageResetMappingError::DuplicateOrganismId { organism_id: oid });
        }
    }
    bindings.sort_unstable_by(|a, b| a.0.raw().cmp(&b.0.raw()).then_with(|| a.1.raw().cmp(&b.1.raw())));
    let final_agents = bindings
        .into_iter()
        .enumerate()
        .map(|(slot, (world_entity_id, organism_id))| {
            Ok(CuratedFounderAgentInput {
                world_entity_id,
                organism_id: Some(organism_id),
                final_population_slot: u32::try_from(slot).map_err(|_| LineageResetMappingError::PopulationOverflow)?,
                legacy_genome_id: None,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(LiveAgentResetIntent { final_agents })
}

fn retry_command_if_available(r: &CuratedFounderResetDispatchResult) -> Option<ProductionCuratedFounderResetCommand> {
    matches!(
        r,
        CuratedFounderResetDispatchResult::Conflict { retryable: true, .. }
            | CuratedFounderResetDispatchResult::Unknown { retryable: true, .. }
    )
    .then_some(ProductionCuratedFounderResetCommand::Retry)
}

fn curated_founder_reset_status(r: &CuratedFounderResetDispatchResult) -> String {
    let res = |s| match s {
        CuratedFounderGpuResidencyState::NotStarted => "Not started",
        CuratedFounderGpuResidencyState::Pending => "Pending",
        CuratedFounderGpuResidencyState::Committed => "Committed",
        CuratedFounderGpuResidencyState::Unknown => "Unknown",
    };
    let ret = |b| if b { "Retry [T] available" } else { "Retry unavailable" };
    match r {
        CuratedFounderResetDispatchResult::Idle => "Curated reset: idle".into(),
        CuratedFounderResetDispatchResult::PreCommitRejected { rejection } => format!("Curated reset rejected before durable publication: {rejection:?}; live reset not claimed"),
        CuratedFounderResetDispatchResult::Published { status, save_state, gpu_residency, .. } => format!("Durable publication verified ({status:?}; save {save_state:?}); GPU residency {}; live reset not claimed", res(*gpu_residency)),
        CuratedFounderResetDispatchResult::Conflict { expected_save_digest, actual_save_digest, proposed_save_digest, retryable, gpu_residency, .. } => format!("Durable publication conflict (expected {expected_save_digest}, actual {actual_save_digest}, proposed {proposed_save_digest}); GPU residency {}; {}", res(*gpu_residency), ret(*retryable)),
        CuratedFounderResetDispatchResult::Unknown { cause, proposed_save_digest, retryable, gpu_residency, .. } => format!("Durable publication state unknown ({cause}; proposed {proposed_save_digest}); GPU residency {}; {}", res(*gpu_residency), ret(*retryable)),
    }
}

fn lineage_mapping_rejection_status(e: &LineageResetMappingError) -> String {
    format!("Archive selection cannot construct a live reset ({e:?}); use V for current live Agents")
}

#[allow(clippy::too_many_arguments, reason = "Bevy injects independent ECS system parameters.")]
pub(crate) fn handle_production_conversation_lineage_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut key_messages: MessageReader<KeyboardInput>,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    creatures: Res<Fvr04ProductionCreatureSceneResource>,
    mut ux: ResMut<Fvr05ProductionUxStateResource>,
    menu: Option<Res<menu::MenuState>>,
    dock: Option<ResMut<care_dock::State>>,
    mut settings: Option<ResMut<PlayerSettingsState>>,
    reset_result: Res<ProductionCuratedFounderResetResultResource>,
    mut reset_commands: MessageWriter<ProductionCuratedFounderResetCommand>,
    mut runtime: NonSendMut<ProductionGpuBrainRuntimeResource>,
    mut speech_worker: NonSendMut<ProductionSpeechTranslationWorker>,
    mut composer_input: ResMut<composer::InputState>,
    mut state: ResMut<ProductionConversationLineageUiState>,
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
        || (!state.input_open && !state.lineage_open && keyboard.get_just_pressed().next().is_none())
    {
        key_messages.clear();
        return;
    }
    if state.lineage_open {
        key_messages.clear();
        if keyboard.get_just_pressed().next().is_some() {
            handle_lineage_input(
                &keyboard,
                &selection,
                &creatures,
                &mut runtime.runtime,
                &mut state,
                &reset_result,
                &mut reset_commands,
            );
        }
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
        } else if state.developer_overlay && keyboard.just_pressed(KeyCode::KeyY) {
            state.ensure_lineage_loaded();
            state.lineage_open = true;
            state.input_open = false;
            state.status = "Lineage Library opened".into();
        } else {
            handle_speech_setting_keys(&keyboard, &mut state, settings.as_deref_mut());
        }
        key_messages.clear();
        return;
    }
    if edit_player_speech_input(&mut state, &keyboard, key_messages.read(), pointer) {
        let now_secs = time.as_deref().map_or(0.0, |t| t.elapsed_secs());
        if let Err(e) = send_player_speech(
            &selection,
            &creatures,
            &mut runtime.runtime,
            &mut speech_worker,
            &mut state,
            Some(&mut *ux),
            now_secs,
        ) {
            state.input_cue = SpeechInputCue::Failed;
            state.input_error = Some("Couldn’t send this message. Check the selection and try again.");
            state.status = format!("Player speech failed: {e}");
        }
    }
}

fn edit_player_speech_input<'a>(
    state: &mut ProductionConversationLineageUiState,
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
            state.status = "Draft kept. Select a spot, then reopen speech.".into();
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
#[path = "production_conversation_lineage_ui/speech_completion_state_tests.rs"]
mod speech_completion_state_tests;
#[cfg(test)]
#[path = "production_conversation_lineage_ui/speech_input_tests.rs"]
mod speech_input_tests;
#[cfg(test)]
#[path = "production_conversation_lineage_ui/speech_worker_tests.rs"]
mod speech_worker_tests;

fn handle_speech_setting_keys(
    kb: &ButtonInput<KeyCode>,
    state: &mut ProductionConversationLineageUiState,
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
    if state.developer_overlay && kb.just_pressed(KeyCode::F10) {
        state.raw_tokens_visible = !state.raw_tokens_visible;
    }
    if state.developer_overlay && kb.just_pressed(KeyCode::F11) {
        state.slm_off = !state.slm_off;
    }
}

fn send_player_speech(
    selection: &Fvr03ProductionVoxelSelectionResource,
    creatures: &Fvr04ProductionCreatureSceneResource,
    runtime: &mut GpuLiveBrainRuntime,
    worker: &mut ProductionSpeechTranslationWorker,
    state: &mut ProductionConversationLineageUiState,
    mut ux: Option<&mut Fvr05ProductionUxStateResource>,
    now_secs: f32,
) -> Result<(), GameAppShellError> {
    let raw_text = state.input.trim().to_string();
    let (explicit, text) = match resolve_addressed_player_speech(&raw_text, runtime.world()) {
        Ok(resolved) => resolved,
        Err(msg) => {
            state.input_cue = SpeechInputCue::Failed;
            state.input_error = Some(msg);
            state.status = msg.into();
            return Ok(());
        }
    };
    let addressee =
        explicit.or_else(|| state.address_selected.then(|| selected_organism(selection, creatures)).flatten());
    let pos = match player_speech_position(selection, runtime.world()) {
        Ok(p) => p,
        Err(msg) => {
            state.input_cue = SpeechInputCue::MissingSpot;
            state.input_error = Some("No speaking spot. Keep the draft, select a place, then reopen speech.");
            state.status = format!("Speech failed: {msg}");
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
                state.status = "Local SLM player speech translation is busy; speech was not emitted".into();
                return Ok(());
            }
            Err(e) => {
                return complete_player_speech(
                    runtime,
                    state,
                    ux,
                    addressee,
                    pos,
                    translate_speech_unaided_with_reserved_mask(&req, reserved_mask)?,
                    PlayerSpeechCompletionOrigin::Inline,
                    Some(format!("Local SLM worker failed to start ({e}); used bounded unaided translation")),
                    now_secs,
                )
            }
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
        None,
        now_secs,
    )
}

fn player_speech_position(
    sel: &Fvr03ProductionVoxelSelectionResource,
    world: &HeadlessWorld,
) -> Result<Vec3f, &'static str> {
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
    state: &mut ProductionConversationLineageUiState,
    ux: Option<&mut Fvr05ProductionUxStateResource>,
    addressee: Option<OrganismId>,
    pos: Vec3f,
    mut receipt: SpeechTranslationReceipt,
    origin: PlayerSpeechCompletionOrigin,
    warning: Option<String>,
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
    state.last_player_receipt = Some(receipt);
    state.complete_player_speech_input(origin);
    state.status = warning.unwrap_or_else(|| {
        addressee.map_or_else(
            || "Spoke spatially to every creature in hearing range".into(),
            |o| format!("Spoke spatially to creature {}", o.raw()),
        )
    });
    Ok(())
}

fn selected_organism(
    sel: &Fvr03ProductionVoxelSelectionResource,
    creatures: &Fvr04ProductionCreatureSceneResource,
) -> Option<OrganismId> {
    creatures
        .sample_for_stable_id(sel.selected.filter(|s| s.kind == StableVoxelRefKind::Creature)?.stable_id?)
        .map(|s| s.organism_id)
}

#[allow(clippy::too_many_arguments)]
fn record_creature_receipt(
    state: &mut ProductionConversationLineageUiState,
    speaker: Option<OrganismId>,
    id: UtteranceId,
    emitted_tick: Tick,
    tokens: Vec<LanguageTokenId>,
    receipt: SpeechTranslationReceipt,
    now_secs: f32,
    is_speaker_alive: bool,
    refresh_duration: bool,
) -> bool {
    let Some(sp) = speaker else {
        return false;
    };
    let attached = state.presentation.attach_receipt(
        sp,
        id,
        emitted_tick,
        tokens,
        receipt.clone(),
        now_secs,
        is_speaker_alive,
        refresh_duration,
    );
    if !attached {
        return false;
    }
    state.last_creature_utterance_id = Some(id);
    state.last_creature_speaker = Some(sp);
    state.last_creature_receipt = Some(receipt);
    state.creature_utterance_active = !state.presentation.active_bubbles().is_empty();
    true
}

#[allow(clippy::too_many_arguments)]
fn refresh_creature_speech_receipt(
    mut runtime: NonSendMut<ProductionGpuBrainRuntimeResource>,
    frame: Res<LiveBrainPresentationFrameResource>,
    selection: Option<Res<Fvr03ProductionVoxelSelectionResource>>,
    creatures: Option<Res<Fvr04ProductionCreatureSceneResource>>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    time: Option<Res<bevy::prelude::Time<bevy::time::Real>>>,
    mut worker: NonSendMut<ProductionSpeechTranslationWorker>,
    mut state: ResMut<ProductionConversationLineageUiState>,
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
        state.creature_utterance_active = !state.presentation.active_bubbles().is_empty();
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
    state.creature_utterance_active = !state.presentation.active_bubbles().is_empty();
    for u in accepted {
        let ledger = u.speaker_id.and_then(|id| runtime.runtime.speech_grounding_for_presentation(id));
        let req = match creature_speech_request(&u, &state.bindings, ledger) {
            Ok(r) => r,
            Err(e) => {
                state.status = format!("Creature speech translation failed: {e}");
                continue;
            }
        };
        // Immediately attach bounded unaided rendering so the reply is readable even before/without SLM.
        match translate_speech_unaided(&req) {
            Ok(r) => {
                if validate_creature_receipt(&r, u.utterance_id, &u.tokens, &req.known_bindings).is_ok() {
                    record_creature_receipt(
                        state,
                        u.speaker_id,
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
            Err(e) => state.status = format!("Creature speech translation failed: {e}"),
        }
        if !state.slm_off && worker.active_creature_key() != Some(u.utterance_id) {
            let runtime_identity = match SpeechRuntimeIdentity::capture(&runtime.runtime) {
                Ok(identity) => identity,
                Err(error) => {
                    state.status = format!("Creature speech authority unavailable: {error}");
                    continue;
                }
            };
            let ctx = SpeechTranslationJobContext::Creature {
                speaker_id: u.speaker_id,
                emitted_tick: u.emitted_tick,
                request: req.clone(),
                runtime_identity,
            };
            match worker.start_with_reserved_mask(&req, 0, ctx) {
                Ok(true) => state.status = "Translating creature speech".into(),
                Ok(false) => {}
                Err(e) => {
                    state.status =
                        format!("Creature SLM worker failed to start ({e}); used bounded unaided translation");
                }
            }
        }
    }
}

fn poll_speech_translation_worker(
    mut runtime: NonSendMut<ProductionGpuBrainRuntimeResource>,
    mut worker: NonSendMut<ProductionSpeechTranslationWorker>,
    mut state: ResMut<ProductionConversationLineageUiState>,
    mut ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    time: Option<Res<bevy::prelude::Time<bevy::time::Real>>>,
) {
    let now_secs = time.as_deref().map_or(0.0, |t| t.elapsed_secs());
    while let Some(SpeechTranslationJobCompletion { context, result }) = worker.poll() {
        if !context.runtime_identity().still_matches(&runtime.runtime) {
            if matches!(context, SpeechTranslationJobContext::Player { .. }) {
                state.input_cue = SpeechInputCue::Unavailable;
            }
            state.status = "Discarded stale speech translation after runtime replacement".into();
            continue;
        }
        match (context, result) {
            (SpeechTranslationJobContext::Player { addressee, source_position, .. }, Ok((r, w))) => {
                if let Err(e) = complete_player_speech(
                    &mut runtime.runtime,
                    &mut state,
                    ux.as_deref_mut(),
                    addressee,
                    source_position,
                    r,
                    PlayerSpeechCompletionOrigin::Worker,
                    w,
                    now_secs,
                ) {
                    state.input_cue = SpeechInputCue::Failed;
                    state.status = format!("Player speech failed after translation: {e}");
                }
            }
            (SpeechTranslationJobContext::Creature { speaker_id, emitted_tick, request, .. }, Ok((r, w))) => {
                // Validate against the words the speaker knew at emission, even
                // if the world learned a new spelling while the worker ran.
                let utterance_id = request.utterance_id;
                let tokens = request.raw_tokens();
                if let Err(err) = validate_creature_receipt(&r, utterance_id, &tokens, &request.known_bindings) {
                    state.status = format!("Rejected untrusted creature speech translation: {err}");
                    continue;
                }
                let is_alive = speaker_id.is_some_and(|sp| {
                    runtime.runtime.world().organism_registry().get(sp).is_some_and(|rec| rec.lifecycle().is_alive())
                });
                if record_creature_receipt(
                    &mut state,
                    speaker_id,
                    utterance_id,
                    emitted_tick,
                    tokens,
                    r,
                    now_secs,
                    is_alive,
                    true,
                ) {
                    state.status = w.unwrap_or_else(|| "Creature speech translated".into());
                } else {
                    state.status = "Discarded superseded creature speech translation".into();
                }
            }
            (SpeechTranslationJobContext::Player { .. }, Err(e)) => {
                state.input_cue = SpeechInputCue::Failed;
                state.status = format!("Player SLM translation failed; speech was not emitted: {e}");
            }
            (SpeechTranslationJobContext::Creature { .. }, Err(e)) => {
                state.status = format!("Creature SLM translation failed: {e}")
            }
        }
    }
}

fn translate_speech_unaided(req: &SpeechTranslationRequest) -> Result<SpeechTranslationReceipt, ScaffoldContractError> {
    translate_speech_unaided_with_reserved_mask(req, 0)
}

fn translate_speech_unaided_with_reserved_mask(
    req: &SpeechTranslationRequest,
    reserved_novel_mask: u64,
) -> Result<SpeechTranslationReceipt, ScaffoldContractError> {
    BoundedSpeechTranslator::new("alife-bounded-unaided-v1", TranslationAssistance::Disabled)?
        .translate_natural_english_with_reserved_mask(req, reserved_novel_mask)
}

fn translate_speech_assisted_with_fallback(
    req: &SpeechTranslationRequest,
    reserved_novel_mask: u64,
) -> Result<(SpeechTranslationReceipt, Option<String>), String> {
    match LlamaCppSpeechTranslator::new(LlamaCppSpeechTranslationConfig {
        timeout_ms: SLM_TRANSLATION_TIMEOUT_MS,
        ..default()
    })
    .map_err(|e| format!("invalid local SLM configuration: {e:?}"))
    .and_then(|t| t.translate_with_reserved_mask(req, reserved_novel_mask))
    {
        Ok(r) => Ok((r, None)),
        Err(e) => Ok((
            translate_speech_unaided_with_reserved_mask(req, reserved_novel_mask)
                .map_err(|fb| format!("{e}; bounded fallback failed: {fb:?}"))?,
            Some(format!("Local SLM failed ({e}); used bounded unaided translation")),
        )),
    }
}

fn handle_lineage_input(
    kb: &ButtonInput<KeyCode>,
    sel: &Fvr03ProductionVoxelSelectionResource,
    creatures: &Fvr04ProductionCreatureSceneResource,
    rt: &mut GpuLiveBrainRuntime,
    state: &mut ProductionConversationLineageUiState,
    reset_result: &ProductionCuratedFounderResetResultResource,
    reset_cmds: &mut MessageWriter<ProductionCuratedFounderResetCommand>,
) {
    if kb.just_pressed(KeyCode::Escape) || kb.just_pressed(KeyCode::KeyY) {
        state.lineage_open = false;
        state.lineage_loaded = false;
        state.status = "Lineage Library closed".into();
        return;
    }
    handle_habitat_lab_input(kb, sel, creatures, rt, state);
    let source = kb.just_pressed(KeyCode::KeyS);
    let data = kb.just_pressed(KeyCode::Tab) || kb.just_pressed(KeyCode::KeyD);
    let sort = kb.just_pressed(KeyCode::KeyO);
    if source {
        state.cycle_source_filter();
    }
    if data {
        state.lineage_data_filter = state.lineage_data_filter.next();
    }
    if sort {
        state.lineage_sort = state.lineage_sort.next();
    }
    if source || data || sort {
        state.rebuild_lineage_index();
    }
    let n = state.lineage_indices.len();
    if n != 0 {
        if kb.just_pressed(KeyCode::ArrowDown) {
            state.lineage_cursor = (state.lineage_cursor + 1) % n;
        }
        if kb.just_pressed(KeyCode::ArrowUp) {
            state.lineage_cursor = state.lineage_cursor.checked_sub(1).unwrap_or(n - 1);
        }
    }
    if kb.just_pressed(KeyCode::KeyA) {
        if let Some((digest, abi)) = state.current_row().map(|r| (r.digest, r.genome_display_abi)) {
            state.status = if !abi.runtime_admissible() {
                format!("{} cannot be added to a live founder cohort", abi.label())
            } else {
                match add_founder_selection(
                    &mut state.cohort,
                    FounderSelection { source_manifest_digest: digest, mode: FounderMode::GeneticFounder },
                ) {
                    Ok(()) => format!("Added creature to founder cohort ({}/{MAX_COHORT_SIZE})", state.cohort.len()),
                    Err(CohortEditError::Duplicate) => "Founder cohort rejected duplicate creature".into(),
                    Err(CohortEditError::Full) => "Founder cohort is already at 16 creatures".into(),
                }
            };
        }
    }
    if kb.just_pressed(KeyCode::KeyX) {
        state.cohort.pop();
    }
    if kb.just_pressed(KeyCode::KeyR) {
        match load_lineage_rows(&state.lineage_root) {
            Ok(rows) => {
                state.lineage_rows = rows;
                state.lineage_loaded = true;
                state.rebuild_lineage_index();
                state.status = "Lineage Library refreshed".into();
            }
            Err(e) => state.status = format!("Lineage refresh failed: {e}"),
        }
    }
    if kb.just_pressed(KeyCode::KeyT) {
        if let Some(cmd) = retry_command_if_available(&reset_result.outcome) {
            reset_cmds.write(cmd);
            state.status = "Curated reset retry submitted; durable result remains authoritative".into();
        } else {
            state.status = "Retry is unavailable until the typed result marks it retryable".into();
        }
        return;
    }
    if kb.just_pressed(KeyCode::KeyV) {
        match runtime_save_authority(rt).and_then(|_| map_current_live_command(rt.world())) {
            Ok(cmd) => {
                reset_cmds.write(cmd);
                state.status =
                    "Current live-Agent reset submitted; durable publication and GPU residency are pending".into();
            }
            Err(e) => state.status = lineage_mapping_rejection_status(&e),
        }
        return;
    }
    if kb.just_pressed(KeyCode::Enter) {
        if !founder_cohort_ready(&state.cohort) {
            state.status = format!("Founder cohort needs {MIN_COHORT_SIZE}-{MAX_COHORT_SIZE} distinct creatures");
            return;
        }
        match runtime_save_authority(rt).and_then(|a| {
            map_lineage_enter_command(
                &state.lineage_root,
                &state.cohort,
                rt.world(),
                &a.save_id,
                a.deterministic_seed,
                a.sensor_profile,
            )
        }) {
            Ok(cmd) => {
                reset_cmds.write(cmd);
                state.status = "Lineage selection mapped to current live Agents; durable publication and GPU residency are pending".into();
            }
            Err(e) => state.status = lineage_mapping_rejection_status(&e),
        }
    }
}

fn handle_habitat_lab_input(
    kb: &ButtonInput<KeyCode>,
    sel: &Fvr03ProductionVoxelSelectionResource,
    creatures: &Fvr04ProductionCreatureSceneResource,
    rt: &mut GpuLiveBrainRuntime,
    state: &mut ProductionConversationLineageUiState,
) {
    let digit = [(KeyCode::Digit1, 1u8), (KeyCode::Digit2, 2), (KeyCode::Digit3, 3), (KeyCode::Digit4, 4)]
        .into_iter()
        .find_map(|(k, d)| kb.just_pressed(k).then_some(d));
    let Some(org) = selected_organism(sel, creatures) else {
        if kb.just_pressed(KeyCode::KeyH) || kb.just_pressed(KeyCode::KeyP) || digit.is_some() {
            state.status = "Rejected: select a live world creature for habitat operations".into();
        }
        return;
    };
    let snapshot = rt.world();
    let auth = snapshot.habitat_authority();
    let Some(m) = auth.membership(org) else {
        state.habitat_focus_id = None;
        if digit.is_some() {
            state.status = format!("Rejected: missing habitat membership for creature {}", org.raw());
        }
        return;
    };
    if state.habitat_focus_id.is_none_or(|id| auth.habitat(id).is_none()) {
        state.habitat_focus_id = Some(m.habitat_id);
        state.habitat_partner_id = None;
    }
    if kb.just_pressed(KeyCode::KeyH) {
        let hs = auth.habitats();
        let next = hs
            .iter()
            .position(|h| h.id == state.habitat_focus_id.unwrap_or(m.habitat_id))
            .map_or(0, |i| (i + 1) % hs.len());
        state.habitat_focus_id = hs.get(next).map(|h| h.id);
        state.habitat_partner_id = None;
        if let Some(f) = hs.get(next) {
            state.status = format!("Habitat focus: {} / {:?}", f.label, f.mode);
        }
    }
    let focus_id = state.habitat_focus_id.unwrap_or(m.habitat_id);
    if kb.just_pressed(KeyCode::KeyP) {
        let cands: Vec<_> = auth
            .memberships()
            .iter()
            .filter(|c| c.habitat_id == focus_id && snapshot.breeding_pair(org, c.organism_id).is_some())
            .map(|c| c.organism_id)
            .collect();
        state.habitat_partner_id = (!cands.is_empty()).then(|| {
            cands[state
                .habitat_partner_id
                .and_then(|cur| cands.iter().position(|&c| c == cur))
                .map_or(0, |i| (i + 1) % cands.len())]
        });
        state.status = state.habitat_partner_id.map_or_else(
            || "No eligible breeding partner in the focused habitat".into(),
            |p| format!("Breeding partner: creature {}", p.raw()),
        );
    }
    let (Some(focus), Some(d)) = (auth.habitat(focus_id), digit) else { return };
    let cmd = match (focus.mode, d) {
        (HabitatMode::Wild, _) => {
            state.status =
                "Rejected: malformed habitat operation: player habitat operations are unavailable in Wild mode".into();
            return;
        }
        (HabitatMode::Reserve, 1) => HabitatLabCommand::Tag,
        (HabitatMode::Reserve, 2) => HabitatLabCommand::Capture,
        (HabitatMode::Reserve, 3) => HabitatLabCommand::Test,
        (HabitatMode::Reserve, 4) => HabitatLabCommand::Reintroduce,
        (HabitatMode::Managed, 1) => HabitatLabCommand::MembershipControl,
        (HabitatMode::Managed, 2) => HabitatLabCommand::Test,
        (HabitatMode::Managed, 3) => HabitatLabCommand::StructuredEducation,
        (HabitatMode::Managed, 4) => HabitatLabCommand::ExplicitBreed,
        (HabitatMode::School, 1) => HabitatLabCommand::MembershipControl,
        (HabitatMode::School, 2) => HabitatLabCommand::StructuredEducation,
        _ => return,
    };
    // Browsing the lineage panel is read-only. Stage only explicit operations.
    let mut working = snapshot.clone();
    match apply_habitat_lab_command(&mut working, org, focus_id, state.habitat_partner_id, cmd) {
        Ok(HabitatLabOutcome::Breeding(r)) => {
            state.status = rt
                .begin_managed_pregnancy(r)
                .map_or_else(|e| format!("Rejected: {e}"), |m| format!("Creature {} is pregnant", m.raw()))
        }
        Ok(HabitatLabOutcome::Authorized(r)) if r.operation == HabitatOperation::StructuredEducation => {
            state.status = rt.execute_structured_education(r).map_or_else(|e| format!("Rejected: {e}"), |sums| {
                sums.iter().find(|s| s.organism_id == org).map_or_else(|| "Structured education executed on the live GPU runtime".into(), |s| format!("Structured education executed for learner {} on live GPU tick {} -> {}; sealed experience patch", org.raw(), s.tick_before.raw(), s.tick_after.raw()))
            });
        }
        Ok(outcome) => {
            state.status = habitat_operation_status(&Ok(outcome));
            if let Err(e) = rt.replace_habitat_authority(working.habitat_authority().clone()) {
                state.status = format!("Rejected: {e}");
            }
        }
        Err(e) => state.status = format!("Rejected: {e}"),
    }
}

pub(crate) fn speech_entry_text(state: &ProductionConversationLineageUiState) -> String {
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
        + if world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|u| u.last_error.is_some()) {
            24.0
        } else {
            8.0
        }
}
pub(crate) fn adapt_speech_composer(world: &mut World) {
    // Keep the draft and its previous focus target intact. Even a cached composer
    // normally reclaims keyboard focus each frame, including after the menu runs.
    if world.resource::<ProductionConversationLineageUiState>().input_open {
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

#[allow(clippy::type_complexity)]
fn sync_production_conversation_lineage_ui(
    state: Res<ProductionConversationLineageUiState>,
    map: Option<Res<BevyEntityMap>>,
    roots: Query<(&ProductionCreatureAssemblyRoot, &Transform), Without<ProductionCreatureSpeechBubble>>,
    creatures: Res<Fvr04ProductionCreatureSceneResource>,
    mut panels: ParamSet<(
        Query<(&mut Text, &mut Visibility), With<ProductionSpeechControlsPanel>>,
        Query<(&mut Text, &mut Visibility), With<ProductionSpeechDeveloperPanel>>,
        Query<(&mut Text2d, &mut Transform, &mut Visibility), With<ProductionCreatureSpeechBubble>>,
    )>,
) {
    let changed = state.is_changed();
    if !changed && !state.creature_utterance_active {
        return;
    }
    if changed {
        for (mut text, mut vis) in &mut panels.p0() {
            if !state.developer_overlay {
                vis.set_if_neq(Visibility::Hidden);
                continue;
            }
            vis.set_if_neq(Visibility::Visible);
            let next = format!(
                "Enter speak | Y Lineage Library | F6 creature text:{} | F7 narration:{} | F8 rendered text:{} | F10 raw:{} | F11 SLM:{}\n{}",
                on_off(!state.muted), state.narration.label(), on_off(state.rendered_translation_visible),
                on_off(state.raw_tokens_visible), if state.slm_off { "off" } else { "assisted" }, state.status,
            );
            set_text_if_changed(&mut text, &next);
        }
        for (mut text, mut vis) in &mut panels.p1() {
            if !state.developer_overlay {
                vis.set_if_neq(Visibility::Hidden);
                continue;
            }
            let receipt = state.last_creature_receipt.as_ref().or(state.last_player_receipt.as_ref());
            let next = receipt.map_or_else(|| "Speech Inspector [DEV ONLY]\nNo utterance receipt".into(), |r| {
                let raw = if state.raw_tokens_visible { r.literal_tokens.iter().map(|t| t.raw().to_string()).collect::<Vec<_>>().join(" ") } else { "hidden".into() };
                format!(
                    "Speech Inspector [DEV ONLY]\nutterance {} | addressee {}\nraw tokens: {}\nliteral: {}\nrendered: {}\nconfidence {:.2} | SLM-assisted {} | uncertain {}",
                    r.utterance_id.raw(), r.addressee.map_or_else(|| "broadcast".into(), |id| id.raw().to_string()),
                    raw, r.literal_text, r.rendered_text, r.confidence.raw(), r.assisted, r.uncertain,
                )
            });
            set_text_if_changed(&mut text, &next);
            vis.set_if_neq(if receipt.is_some() { Visibility::Visible } else { Visibility::Hidden });
        }
    }
    for (mut text, mut xf, mut vis) in &mut panels.p2() {
        let Some((speaker, r)) = state.active_subtitle_receipt() else {
            vis.set_if_neq(Visibility::Hidden);
            continue;
        };
        let pos = speaker
            .and_then(|sp| creatures.expression_buffer.iter().find(|s| s.organism_id == sp).map(|s| s.stable_id))
            .and_then(|id| {
                let (r, p) = roots.get(map.as_ref()?.bevy_entity(id)?).ok()?;
                (r.stable_id == id).then_some(p.translation)
            });
        let Some(pos) = pos else {
            vis.set_if_neq(Visibility::Hidden);
            continue;
        };
        if changed || text.0.is_empty() || *vis == Visibility::Hidden {
            let mut next = if state.rendered_translation_visible {
                format!("{}\n{}", r.literal_text, r.rendered_text)
            } else {
                r.literal_text.clone()
            };
            if state.developer_overlay && state.raw_tokens_visible {
                let cb = LanguageCodebookV1::canonical();
                next.push_str(&format!(
                    "\n[{}]",
                    r.literal_tokens.iter().map(|t| cb.pronounceable_symbol(*t)).collect::<Vec<_>>().join(" ")
                ));
            }
            if text.0 != next {
                text.0 = next;
            }
        }
        let next_pos = pos + Vec3::Y * 1.95;
        if xf.translation != next_pos {
            xf.translation = next_pos;
        }
        vis.set_if_neq(Visibility::Visible);
    }
}

const fn on_off(b: bool) -> &'static str {
    if b {
        "on"
    } else {
        "off"
    }
}

#[allow(clippy::too_many_arguments, reason = "Bevy injects independent ECS system parameters.")]
fn sync_production_lineage_laboratory_ui(
    state: Res<ProductionConversationLineageUiState>,
    layout: Res<LineageLabLayout>,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    creatures: Res<Fvr04ProductionCreatureSceneResource>,
    reset_result: Res<ProductionCuratedFounderResetResultResource>,
    runtime: NonSend<ProductionGpuBrainRuntimeResource>,
    mut roots: Query<&mut Visibility, (With<ProductionLineageLibraryPanel>, Without<LineageLabTextRole>)>,
    mut texts: Query<(&LineageLabTextRole, &mut Text, &mut Visibility), With<LineageLabTextRole>>,
) {
    if !state.lineage_open {
        if state.is_changed() {
            for mut vis in &mut roots {
                vis.set_if_neq(Visibility::Hidden);
            }
        }
        return;
    }
    if !state.is_changed() && !selection.is_changed() && !creatures.is_changed() && !reset_result.is_changed() {
        return;
    }
    for mut vis in &mut roots {
        vis.set_if_neq(Visibility::Visible);
    }

    let filtered = &state.lineage_indices;
    let cursor = state.lineage_cursor;
    let vis_count = layout.visible_rows.min(MAX_LIST_ROW_NODES);
    let win_start = cursor.saturating_add(1).saturating_sub(vis_count);
    let selected = state.current_row();
    let world = runtime.runtime.world();
    let reset_status = curated_founder_reset_status(&reset_result.outcome);
    let hab_res =
        selected_organism(&selection, &creatures).map(|id| habitat_lab_view(world, id, state.habitat_focus_id));
    let hv = hab_res.as_ref().and_then(|r| r.as_ref().ok());

    for (role, mut text, mut vis) in &mut texts {
        if let LineageLabTextRole::ListRow(slot) = *role {
            if let Some(&idx) = (slot < vis_count).then(|| filtered.get(win_start + slot)).flatten() {
                let r = &state.lineage_rows[idx];
                let run: String = r.source_run_id.chars().take(12).collect();
                let line = format!(
                    "{} Creature {:<5} {:<12} {:>8} {:>9} {:>10}   {}",
                    if win_start + slot == cursor { ">" } else { " " },
                    r.organism_id.raw(),
                    run,
                    opt_u64(r.survival_ticks),
                    opt_q16(r.problem_q16),
                    opt_q16(r.language_unaided_q16),
                    checkpoint_label(r.checkpoint),
                );
                vis.set_if_neq(Visibility::Inherited);
                set_text_if_changed(&mut text, &line);
            } else {
                vis.set_if_neq(Visibility::Hidden);
                set_text_if_changed(&mut text, "");
            }
            continue;
        }
        vis.set_if_neq(Visibility::Inherited);
        let next: Cow<'_, str> = match *role {
            LineageLabTextRole::Header => "LINEAGE LIBRARY".into(),
            LineageLabTextRole::FilterTitle => "FIND CREATURES".into(),
            LineageLabTextRole::FilterSource => {
                format!("Source run [S]\n{}", state.lineage_source_filter.label()).into()
            }
            LineageLabTextRole::FilterData => {
                format!("Data type [D/Tab]\n{}", state.lineage_data_filter.label()).into()
            }
            LineageLabTextRole::FilterSort => format!("Sort by [O]\n{}", state.lineage_sort.label()).into(),
            LineageLabTextRole::ListTitle => format!("CREATURE ARCHIVES  /  {} shown", filtered.len()).into(),
            LineageLabTextRole::ListHeader => {
                "CREATURE      RUN          SURVIVAL   PROBLEM   LANGUAGE   CHECKPOINT".into()
            }
            LineageLabTextRole::DetailTitle => "SELECTED CREATURE".into(),
            LineageLabTextRole::DetailIdentity => selected.map_or("No archive selected".into(), |r| {
                format!(
                    "Creature {}  /  {}\nRun {}  /  {}",
                    r.organism_id.raw(),
                    if r.deceased { "Deceased" } else { "Archived" },
                    r.source_run_id,
                    checkpoint_label(r.checkpoint)
                )
                .into()
            }),
            LineageLabTextRole::DetailProvenance => selected.map_or(
                "Genome ABI: Unknown\nManifest: Unknown\nGenome: Unknown\nLineage: Unknown".into(),
                |r| {
                    format!(
                        "Genome ABI: {}\nManifest {}\nGenome {:?}  /  Lineage {}\nBrain {:?}  /  Born {}  /  Died {}",
                        r.genome_display_abi.label(),
                        short_digest(r.digest),
                        r.genome_id,
                        dbg_opt(r.lineage_id),
                        r.brain_class_id,
                        r.birth_tick.raw(),
                        opt_u64(r.death_tick.map(Tick::raw))
                    )
                    .into()
                },
            ),
            LineageLabTextRole::DetailMetrics => selected.map_or(
                "Overall Unknown\nSurvival Unknown\nProblem Unknown\nLanguage Unknown / Unknown".into(),
                |r| {
                    format!(
                        "Overall {}\nSurvival {}\nProblem {}\nLanguage unaided {} / SLM {}",
                        opt_q16(r.overall_q16),
                        opt_u64(r.survival_ticks),
                        opt_q16(r.problem_q16),
                        opt_q16(r.language_unaided_q16),
                        opt_q16(r.language_assisted_q16)
                    )
                    .into()
                },
            ),
            LineageLabTextRole::HabitatTitle => match &hab_res {
                None => "HABITAT  /  SELECT A CREATURE".into(),
                Some(Ok(v)) => format!("HABITAT  /  {}  /  {:?}", v.focus.label, v.focus.mode).into(),
                Some(Err(_)) => "HABITAT  /  UNAVAILABLE".into(),
            },
            LineageLabTextRole::HabitatMembership => match &hab_res {
                None => "Selected world creature: None".into(),
                Some(Err(e)) => format!("Selected world creature: {e}").into(),
                Some(Ok(v)) => {
                    let cur = world
                        .habitat_authority()
                        .habitat(v.membership.habitat_id)
                        .map_or_else(|| "Unknown".into(), |h| format!("{} / {:?}", h.label, h.mode));
                    let quar =
                        v.membership.quarantine_until.map_or_else(|| "None".into(), |t| format!("until {}", t.raw()));
                    format!(
                        "Creature {} / world {} / member {}\nQuarantine {} / tagged here {} / policy {:?}",
                        v.membership.organism_id.raw(),
                        opt_u64(v.presentation.stable_world_entity_id.map(WorldEntityId::raw)),
                        cur,
                        quar,
                        v.tagged_for_focus,
                        v.policy
                    )
                    .into()
                }
            },
            LineageLabTextRole::HabitatProvenance => {
                hv.map_or("Transfer provenance: Unknown".into(), |v| match &v.last_transfer {
                    None => format!(
                        "Transfer provenance: Unknown / origin habitat {} at tick {}",
                        v.membership.origin_habitat_id.raw(),
                        v.membership.origin_tick.raw()
                    )
                    .into(),
                    Some(t) => format!(
                        "Transfer {}: {} -> {} / actor {} / authority {} / quarantine {} / assistance {}",
                        t.sequence,
                        t.prior_habitat_id.raw(),
                        t.new_habitat_id.raw(),
                        dbg_opt(t.provenance.actor.as_ref()),
                        dbg_opt(t.provenance.authority.as_ref()),
                        dbg_opt(t.provenance.quarantine.as_ref()),
                        dbg_opt(t.provenance.assistance.as_ref())
                    )
                    .into(),
                })
            }
            LineageLabTextRole::HabitatRelationships => hv.map_or("Relationships: Unknown".into(), |v| {
                if v.presentation.relationships.is_empty() {
                    return "Relationships: Unknown".into();
                }
                v.presentation
                    .relationships
                    .iter()
                    .map(|e| {
                        format!(
                            "Creature {} / world {}: affinity {} / trust {} / fear {}",
                            e.target_organism_id.raw(),
                            opt_u64(e.target_stable_world_entity_id.map(WorldEntityId::raw)),
                            ev_f32(&e.affinity, |x| x.raw()),
                            ev_f32(&e.trust, |x| x.raw()),
                            ev_f32(&e.fear, |x| x.raw())
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" | ")
                    .into()
            }),
            LineageLabTextRole::HabitatSpeech => {
                hv.map_or("Grounded utterance: Unknown".into(), |v| match &v.presentation.latest_grounded_utterance {
                    PresentationEvidence::Observed { value, tick } => format!(
                        "Grounded utterance @{}: [{}]",
                        tick.raw(),
                        value.iter().map(|t| t.raw().to_string()).collect::<Vec<_>>().join(" ")
                    )
                    .into(),
                    PresentationEvidence::Unknown => "Grounded utterance: Unknown".into(),
                })
            }
            LineageLabTextRole::HabitatControls => {
                hv.map_or("No habitat operations available".into(), |v| match v.focus.mode {
                    HabitatMode::Wild => "Wild: creature-chosen breeding only / player operations unavailable".into(),
                    HabitatMode::Reserve => "Reserve: [1] tag [2] capture [3] test [4] reintroduce".into(),
                    HabitatMode::Managed => format!(
                        "Managed: [1] membership [2] test [3] education [4] breed / partner {}",
                        state.habitat_partner_id.map_or_else(|| "None".into(), |id| format!("Creature {}", id.raw()))
                    )
                    .into(),
                    HabitatMode::School => {
                        "School: [1] membership [2] structured education / breeding unavailable".into()
                    }
                })
            }
            LineageLabTextRole::FounderTitle => "GENETIC FOUNDERS".into(),
            LineageLabTextRole::FounderGenetic => "Genetic Founder\nGenome + foundation only".into(),
            LineageLabTextRole::CohortHeader => format!(
                "FOUNDER COHORT {}/{}  /  {}  [A add] [X remove] [Enter reset] [V live] [T retry]",
                state.cohort.len(),
                MAX_COHORT_SIZE,
                if founder_cohort_ready(&state.cohort) { "Ready" } else { "4 required" }
            )
            .into(),
            LineageLabTextRole::CohortSlot(slot) => state.cohort.get(slot).map_or_else(
                || format!("{}  Empty", slot + 1).into(),
                |sel| {
                    let who = state.lineage_rows.iter().find(|r| r.digest == sel.source_manifest_digest).map_or_else(
                        || short_digest(sel.source_manifest_digest),
                        |r| format!("Creature {}", r.organism_id.raw()),
                    );
                    format!("{}  {who}\nGenetic Founder", slot + 1).into()
                },
            ),
            LineageLabTextRole::Footer => format!("{LINEAGE_FOOTER_KEYS}\n{}\n{reset_status}", state.status).into(),
            LineageLabTextRole::ListRow(_) => unreachable!(),
        };
        set_text_if_changed(&mut text, &next);
    }
}

fn ev_f32<T>(ev: &PresentationEvidence<T>, raw: impl FnOnce(&T) -> f32) -> String {
    match ev {
        PresentationEvidence::Observed { value, tick } => format!("{:.2} @{}", raw(value), tick.raw()),
        PresentationEvidence::Unknown => "Unknown".into(),
    }
}
fn checkpoint_label(cp: Option<(Blake3Digest, ArchiveCheckpointRetention)>) -> &'static str {
    cp.map_or("Genetic", |(_, r)| match r {
        ArchiveCheckpointRetention::Pinned => "Pinned",
        ArchiveCheckpointRetention::AutomaticPermanent => "Learned",
        ArchiveCheckpointRetention::TemporaryPeak => "Temporary",
    })
}
fn opt_q16(v: Option<u32>) -> String {
    v.map_or_else(|| "Unknown".into(), |q| format!("{:.2}", q as f32 / 65_535.0))
}
fn opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "Unknown".into(), |n| n.to_string())
}
fn dbg_opt<T: std::fmt::Debug>(v: Option<T>) -> String {
    v.map_or_else(|| "Unknown".into(), |x| format!("{x:?}"))
}
fn short_digest(d: Blake3Digest) -> String {
    d.bytes()[..5].iter().map(|b| format!("{b:02x}")).collect()
}

fn load_lineage_rows(root: &Path) -> Result<Vec<LineageUiRow>, alife_archive::ArchiveError> {
    let lib = LineageLibrary::open(LineageLibraryConfig::profile_default(root))?;
    let mut rows = Vec::new();
    for digest in lib.latest_manifest_digests()? {
        let m = lib.load_manifest(digest)?;
        let abi = lib.lineage_genome_display_abi(&m)?;
        let stats = m.life.as_ref().map(|_| lib.load_life_statistics(&m)).transpose()?;
        let checkpoint = m.life.as_ref().and_then(|l| match &l.checkpoint {
            ArchiveCheckpointDisposition::Stored(r) => Some((r.digest, r.retention)),
            _ => None,
        });
        let avg = |kinds: &[PassiveMetricKind]| -> Option<u32> {
            let stats = stats.as_ref()?;
            let (sum, count) = kinds
                .iter()
                .map(|&kind| stats.metric(kind))
                .filter_map(MetricReading::value_q16)
                .fold((0u64, 0u64), |(sum, n), value| (sum + u64::from(value), n + 1));
            sum.checked_div(count).map(|mean| mean as u32)
        };
        rows.push(LineageUiRow {
            digest,
            genome_display_abi: abi,
            source_run_id: m.genetic.source_run_id.clone(),
            organism_id: m.genetic.organism_id,
            deceased: m.life.is_some(),
            checkpoint,
            survival_ticks: stats.as_ref().map(PassiveLifeStatistics::survival_ticks),
            problem_q16: avg(&[PassiveMetricKind::LearningSlope, PassiveMetricKind::ReversalRecovery]),
            language_unaided_q16: avg(&[PassiveMetricKind::UnaidedComprehension]),
            language_assisted_q16: avg(&[PassiveMetricKind::SlmAssistedComprehension]),
            overall_q16: avg(&PassiveMetricKind::ALL),
            genome_id: m.genetic.genome_id,
            lineage_id: m.genetic.lineage_id,
            brain_class_id: m.genetic.brain_class_id,
            birth_tick: m.genetic.birth_tick,
            death_tick: m.life.as_ref().map(|l| l.death_tick),
        });
    }
    Ok(rows)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        curated_founder_staging::CuratedFounderSaveState, gpu_live_runtime::compile_gpu_components_from_genome,
    };
    use alife_archive::GeneticArchiveInput;
    use alife_core::{
        BrainGenome, CreatureGenome, DevelopmentState, FoundationGeneticIdentity, NormalizedScalar, PhenotypeHash,
        LEGACY_NANO512_V1_COORDINATE_SEED,
    };
    use alife_world::{
        HabitatBreedingKind, HeadlessScenarioBuilder, LocomotionLimits, StableVoxelObjectRef, TerrainData,
        VoxelChunkCoord, VoxelTileCoord, WorldTerrain,
    };
    use std::{fs, time::SystemTime};

    #[test]
    fn profile_recovery_refreshes_only_the_active_conversation() {
        let mut state = ProductionConversationLineageUiState::default();
        state.reset_after_runtime_load("a", &Default::default(), &[], None);
        state.input = "draft".into();
        let token = alife_core::LanguageTokenId::new(140).unwrap();
        let learned = SurfaceTokenBinding::try_new("glimmer", token).unwrap();
        let other = SurfaceTokenBinding::try_new("saffy", token).unwrap();
        let saved = std::collections::BTreeMap::from([("a".into(), vec![learned.clone()]), ("b".into(), vec![other])]);
        state.sync_profile_bindings(&saved);
        state.sync_profile_bindings(&saved);
        assert_eq!(extract_persisted_novel_bindings(&state.bindings), [learned]);
        assert_eq!(state.input, "draft");
    }

    fn temp_root(label: &str) -> PathBuf {
        let n = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("alife-game-app-lineage-{label}-{}-{n}", std::process::id()))
    }
    fn hab(raw: u64) -> HabitatId {
        HabitatId::new(raw).unwrap()
    }

    fn archive_record(
        lib: &mut LineageLibrary,
        org: OrganismId,
        cap: &BrainCapacityClass,
        f: &FoundationWeightAsset,
        p: SensorProfile,
    ) -> Blake3Digest {
        let bytes = f.encode_canonical().unwrap();
        if cap.id() == BrainCapacityClass::N512_ID {
            let fm = f.manifest();
            let id = FoundationGeneticIdentity::new(
                fm.foundation_id().raw(),
                fm.foundation_version().raw() as u16,
                fm.compatibility_family_id().raw(),
                cap.id(),
            )
            .unwrap();
            let g = CreatureGenome::early_mammal_founder(812_100 + org.raw(), id).unwrap();
            let proj = N512FounderFoundationProjection::compile(&g.express().unwrap(), p, f).unwrap();
            let prep = lib
                .prepare_composite_birth_batch(&[alife_archive::CompositeGeneticArchiveBatchInput {
                    source_run_id: "lineage-causal-test-run",
                    organism_id: org,
                    genome_id: g.id,
                    lineage_id: g.lineage_id,
                    birth_tick: Tick::new(4),
                    foundation: g.foundation,
                    foundation_content_digest: f.digest(),
                    sensor_profile: p,
                    projection_receipt: Some(proj.receipt()),
                    phenotype_hash: proj.compiled_phenotype().phenotype_hash(),
                    creature_genome: &g,
                    phenotype: proj.compiled_phenotype(),
                    foundation_asset_bytes: &bytes,
                }])
                .unwrap();
            let d = prep.manifest_digests()[0];
            lib.commit_composite_birth_batch(prep).unwrap();
            return d;
        }
        let g = BrainGenome::scaffold(812_100 + org.raw(), cap.id());
        let (ph, _) = compile_gpu_components_from_genome(
            g.clone(),
            DevelopmentState::new(g.id, Tick::ZERO, NormalizedScalar::new(0.25).unwrap()),
            p,
        )
        .unwrap();
        lib.archive_birth(GeneticArchiveInput {
            source_run_id: "lineage-causal-test-run",
            organism_id: org,
            birth_tick: Tick::new(4),
            genome: &g,
            phenotype: &ph,
            foundation_asset_bytes: Some(&bytes),
        })
        .unwrap()
    }

    #[test]
    fn selected_hand_speech_reaches_nearby_listeners_in_flat_and_elevated_worlds() {
        let (near, far) = (OrganismId::new(1).unwrap(), OrganismId::new(2).unwrap());
        for elevated in [false, true] {
            let mut w = HeadlessScenarioBuilder::new(913_778)
                .agent("near", near, Vec3f::new(1.5, 20.5, 0.0))
                .agent("far", far, Vec3f::new(15.5, 20.5, 0.0))
                .build()
                .unwrap();
            if elevated {
                let t = WorldTerrain::new(
                    TerrainData {
                        width: 3,
                        depth: 3,
                        origin_x: 0.,
                        origin_z: 0.,
                        spacing: 16.,
                        heights: vec![12.; 9],
                        obstacles: vec![],
                        water_level: None,
                    },
                    LocomotionLimits::default(),
                )
                .unwrap();
                w.enable_terrain_for_new_game(t, Vec3f::ZERO).unwrap();
            }
            let mut sel = Fvr03ProductionVoxelSelectionResource { hovered: None, selected: None };
            assert!(player_speech_position(&sel, &w).is_err());
            let tile = StableVoxelObjectRef {
                kind: StableVoxelRefKind::Tile,
                stable_id: None,
                chunk: VoxelChunkCoord::new(0, 1),
                tile: Some(VoxelTileCoord::new(1, 20)),
            };
            let ent = StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: w.entity_id("near"),
                tile: Some(VoxelTileCoord::new(1000, 1000)),
                ..tile
            };
            let exp = if elevated { Vec3f::new(1.5, 12.0, 20.5) } else { Vec3f::new(1.5, 20.5, 0.0) };
            for s in [tile, ent] {
                sel.selected = Some(s);
                let pos = player_speech_position(&sel, &w).unwrap();
                assert_eq!(pos, exp);
                let mut sw = w.clone();
                sw.emit_player_tokens(None, pos, vec![LanguageTokenId::new(1).unwrap()]).unwrap();
                let heard = sw.sensory_report(near, sw.tick()).unwrap().core_snapshot.language_context.heard_tokens;
                assert!(
                    heard.iter().flatten().count() == 1
                        && heard.iter().flatten().next().unwrap().source_position == pos
                );
                sw.emit_player_tokens(Some(far), pos, vec![LanguageTokenId::new(2).unwrap()]).unwrap();
                assert!(sw
                    .sensory_report(far, sw.tick())
                    .unwrap()
                    .core_snapshot
                    .language_context
                    .heard_tokens
                    .iter()
                    .all(Option::is_none));
            }
            sel.selected = Some(StableVoxelObjectRef { stable_id: Some(WorldEntityId::new(u64::MAX).unwrap()), ..ent });
            assert!(player_speech_position(&sel, &w).is_err());
            if elevated {
                sel.selected = Some(StableVoxelObjectRef { tile: Some(VoxelTileCoord::new(1000, 1000)), ..tile });
                assert!(player_speech_position(&sel, &w).is_err());
            }
        }
    }

    #[test]
    fn habitat_lab_commands_enforce_reserve_managed_school_and_wild_authority() {
        let (a, b) = (OrganismId::new(1).unwrap(), OrganismId::new(2).unwrap());
        let mut w = HeadlessScenarioBuilder::new(913_001)
            .agent("first", a, Vec3f::ZERO)
            .social_agent("second", b, Vec3f::new(2., 0., 0.), 0.75)
            .build()
            .unwrap();
        let mut auth = HabitatAuthority::new(vec![
            Habitat::new(hab(1), "Wild North", HabitatMode::Wild).unwrap(),
            Habitat::new(hab(2), "Oak Reserve", HabitatMode::Reserve).unwrap(),
            Habitat::new(hab(3), "Managed Meadow", HabitatMode::Managed).unwrap(),
            Habitat::new(hab(4), "Nursery School", HabitatMode::School).unwrap(),
        ])
        .unwrap();
        auth.register_creature(a, hab(1), Tick::ZERO).unwrap();
        auth.register_creature(b, hab(1), Tick::ZERO).unwrap();
        w.replace_habitat_authority(auth).unwrap();

        let rej = apply_habitat_lab_command(&mut w, a, hab(2), None, HabitatLabCommand::Capture);
        assert!(
            rej == Err(HabitatAuthorityError::CreatureNotTagged { organism_id: a, reserve_id: hab(2) })
                && habitat_operation_status(&rej).starts_with("Rejected:")
        );
        apply_habitat_lab_command(&mut w, a, hab(2), None, HabitatLabCommand::Tag).unwrap();
        apply_habitat_lab_command(&mut w, a, hab(2), None, HabitatLabCommand::Capture).unwrap();
        assert_eq!(w.habitat_authority().membership(a).unwrap().habitat_id, hab(2));
        apply_habitat_lab_command(&mut w, a, hab(2), None, HabitatLabCommand::Reintroduce).unwrap();
        assert_eq!(w.habitat_authority().membership(a).unwrap().habitat_id, hab(1));

        for org in [a, b] {
            apply_habitat_lab_command(&mut w, org, hab(3), None, HabitatLabCommand::MembershipControl).unwrap();
        }
        apply_habitat_lab_command(&mut w, a, hab(3), None, HabitatLabCommand::Test).unwrap();
        apply_habitat_lab_command(&mut w, a, hab(3), None, HabitatLabCommand::StructuredEducation).unwrap();
        assert!(matches!(
            apply_habitat_lab_command(&mut w, a, hab(3), Some(b), HabitatLabCommand::ExplicitBreed).unwrap(),
            HabitatLabOutcome::Breeding(_)
        ));
        apply_habitat_lab_command(&mut w, a, hab(4), None, HabitatLabCommand::MembershipControl).unwrap();
        apply_habitat_lab_command(&mut w, a, hab(4), None, HabitatLabCommand::StructuredEducation).unwrap();
        assert_eq!(
            apply_habitat_lab_command(&mut w, a, hab(4), None, HabitatLabCommand::Capture),
            Err(HabitatAuthorityError::IllegalModeOperation {
                mode: HabitatMode::School,
                operation: HabitatOperation::Capture
            })
        );
        apply_habitat_lab_command(&mut w, a, hab(4), None, HabitatLabCommand::MembershipControl).unwrap();
        apply_habitat_lab_command(&mut w, b, hab(3), None, HabitatLabCommand::MembershipControl).unwrap();
        let before = w.habitat_authority().transfers().len();
        assert_eq!(
            apply_habitat_lab_command(&mut w, a, hab(1), Some(b), HabitatLabCommand::ExplicitBreed),
            Err(HabitatAuthorityError::IllegalBreeding {
                mode: HabitatMode::Wild,
                kind: HabitatBreedingKind::Explicit
            })
        );
        assert_eq!(w.habitat_authority().transfers().len(), before);
    }

    #[test]
    fn lineage_founder_validation_and_enter_mapping_enforce_live_bindings() {
        let root = temp_root("founder-enter");
        let (ids, p) = ([4_003, 4_001, 4_002, 4_004], SensorProfile::PrivilegedAffordanceV1);
        let (n512, n512_f) = (BrainCapacityClass::n512(), FoundationWeightAsset::builtin_nano512_v1(p).unwrap());
        let (n2048, n2048_f) = (
            BrainCapacityClass::production_for_id(BrainCapacityClass::N2048_ID).unwrap(),
            FoundationWeightAsset::builtin_n2048_v1(p).unwrap(),
        );
        let bytes = n512_f.encode_canonical().unwrap();
        let mut lib = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
        let digests: Vec<_> =
            ids.iter().map(|&r| archive_record(&mut lib, OrganismId::new(r).unwrap(), &n512, &n512_f, p)).collect();
        let mm_digest = archive_record(&mut lib, OrganismId::new(ids[0]).unwrap(), &n2048, &n2048_f, p);

        let f = lib
            .resolve_founder_cohort(
                "t",
                913_777,
                &[FounderSelection { source_manifest_digest: digests[0], mode: FounderMode::GeneticFounder }],
            )
            .unwrap()
            .founders
            .remove(0);
        assert_eq!(lib.load_creature_genome(&f.manifest).unwrap().express().unwrap().brain_genome, f.genome);
        validate_resolved_genetic_founder(&lib, &f, p, &n512_f, &bytes).unwrap();
        let mut ws = f.clone();
        ws.genome = BrainGenome::scaffold(LEGACY_NANO512_V1_COORDINATE_SEED, n512.id());
        ws.genome.id = f.genome.id;
        ws.genome.lineage_id = f.genome.lineage_id;
        assert!(matches!(
            validate_resolved_genetic_founder(&lib, &ws, p, &n512_f, &bytes),
            Err(LineageResetMappingError::FoundationMismatch { field: "composite/source brain genome", .. })
        ));
        let mut wh = f.clone();
        wh.manifest.genetic.phenotype_hash = PhenotypeHash([1, 2, 3, 4]);
        assert!(matches!(
            validate_resolved_genetic_founder(&lib, &wh, p, &n512_f, &bytes),
            Err(LineageResetMappingError::FoundationMismatch {
                field: "manifest phenotype/ABI/address-map/language compatibility",
                ..
            })
        ));
        let mut nc = f.clone();
        nc.manifest.genetic.composite_genome_asset = None;
        assert!(matches!(
            validate_resolved_genetic_founder(&lib, &nc, p, &n512_f, &bytes),
            Err(LineageResetMappingError::ArchiveManifest { .. })
        ));
        drop(lib);

        let mut ui = ProductionConversationLineageUiState { lineage_root: root.clone(), ..default() };
        ui.ensure_lineage_loaded();
        assert_eq!(ui.current_row().unwrap().organism_id.raw(), 4_001);
        ui.lineage_data_filter = LineageDataFilter::LearnedCheckpoints;
        ui.rebuild_lineage_index();
        assert!(ui.current_row().is_none());

        let mk_w = |os: &[u64]| {
            os.iter()
                .enumerate()
                .fold(HeadlessScenarioBuilder::new(913_777), |b, (i, &r)| {
                    b.agent(&format!("lineage-agent-{i}"), OrganismId::new(r).unwrap(), Vec3f::new(i as f32, 0., 0.))
                })
                .build()
                .unwrap()
        };
        let w = mk_w(&ids);
        let sels: Vec<_> = digests
            .iter()
            .map(|&d| FounderSelection { source_manifest_digest: d, mode: FounderMode::GeneticFounder })
            .collect();
        let ProductionCuratedFounderResetCommand::Attempt(intent) =
            map_lineage_enter_command(&root, &sels, &w, "save", 913_777, p).unwrap()
        else {
            panic!()
        };
        assert_eq!(intent.final_agents.iter().map(|a| a.organism_id.unwrap().raw()).collect::<Vec<_>>(), ids);
        assert_eq!(
            intent.final_agents.iter().map(|a| a.final_population_slot).collect::<Vec<_>>(),
            (0..4).collect::<Vec<_>>()
        );
        assert!(intent.final_agents.iter().all(|a| a.legacy_genome_id.is_none()));
        assert!(matches!(
            map_lineage_enter_command(&root, &sels, &mk_w(&ids[..3]), "save", 913_777, p),
            Err(LineageResetMappingError::MissingLiveAgent { .. })
        ));
        let mut bm = sels.clone();
        bm[0].mode = FounderMode::GeneticOffspring { mutation_seed: 1 };
        assert!(matches!(
            map_lineage_enter_command(&root, &bm, &w, "save", 913_777, p),
            Err(LineageResetMappingError::FounderMode { .. })
        ));
        let mut dp = sels.clone();
        dp[1] = dp[0].clone();
        assert!(matches!(
            map_lineage_enter_command(&root, &dp, &w, "save", 913_777, p),
            Err(LineageResetMappingError::DuplicateWorldEntityId { .. }
                | LineageResetMappingError::DuplicateOrganismId { .. })
        ));
        assert!(matches!(
            map_lineage_enter_command(&root, &sels, &w, "save", 913_777, SensorProfile::GroundedObjectSlotsV1),
            Err(LineageResetMappingError::SensorProfileMismatch { .. })
        ));
        let mut fm = sels.clone();
        fm[0].source_manifest_digest = mm_digest;
        assert!(matches!(
            map_lineage_enter_command(&root, &fm, &w, "save", 913_777, p),
            Err(LineageResetMappingError::FoundationMismatch { .. })
        ));
        assert!(matches!(
            map_current_live_command(
                &HeadlessScenarioBuilder::new(913_778).food("f", Vec3f::ZERO, 1.0).build().unwrap()
            ),
            Err(LineageResetMappingError::NoLiveAgents)
        ));
        let ProductionCuratedFounderResetCommand::Attempt(live) = map_current_live_command(&w).unwrap() else {
            panic!()
        };
        assert_eq!(live.final_agents, intent.final_agents);

        let unk = |retryable| CuratedFounderResetDispatchResult::Unknown {
            cause: "conflict".into(),
            proposed_save_digest: "p".into(),
            archive_count: 4,
            save_state: CuratedFounderSaveState::Unknown,
            gpu_residency: CuratedFounderGpuResidencyState::Pending,
            retryable,
        };
        assert_eq!(retry_command_if_available(&unk(true)), Some(ProductionCuratedFounderResetCommand::Retry));
        let st = curated_founder_reset_status(&unk(true));
        assert!(
            st.contains("Durable publication")
                && st.contains("GPU residency Pending")
                && st.contains("Retry [T] available")
                && !st.contains("live reset complete")
        );
        assert_eq!(retry_command_if_available(&unk(false)), None);
        fs::remove_dir_all(root).unwrap();
    }
}
