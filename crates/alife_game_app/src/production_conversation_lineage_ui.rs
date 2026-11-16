//! Player speech and cross-save lineage selection for the production frontend.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    thread::{self, JoinHandle},
};

use alife_archive::{
    LineageGenomeDisplayAbi, LineageLibrary, LineageLibraryConfig, ResolvedFounder,
};
use alife_core::{
    ArchiveCheckpointDisposition, ArchiveCheckpointRetention, Blake3Digest, BrainCapacityClass,
    BrainClassId, FoundationWeightAsset, FounderMode, FounderSelection, GenomeId,
    LanguageCodebookV1, LineageId, MetricReading, N512FounderFoundationProjection, OrganismId,
    PassiveLifeStatistics, PassiveMetricKind, PolicyBackend, SensorProfile, SpeechTranslationInput,
    SpeechTranslationReceipt, SpeechTranslationRequest, SurfaceTokenBinding, Tick, UtteranceId,
    UtteranceSourceKind, Validate, Vec3f, WorldEntityId,
};
use alife_semantic::{
    BoundedSpeechTranslator, LlamaCppSpeechTranslationConfig, LlamaCppSpeechTranslator,
    TranslationAssistance,
};
use alife_world::{
    AssistanceProvenance, FoundationProvenance, Habitat, HabitatActor, HabitatAuthorityError,
    HabitatAuthorityKind, HabitatBreedingReceipt, HabitatCreaturePresentation, HabitatId,
    HabitatMembership, HabitatMode, HabitatOperation, HabitatOperationRequest,
    HabitatPermissionReceipt, HabitatTagRecord, HabitatTransferProvenance, HabitatTransferRecord,
    HabitatTransferRequest, HeadlessWorld, PossessionProvenance, PresentationEvidence,
    QuarantineProvenance, SelectionExposureProvenance, StableVoxelObjectRef, StableVoxelRefKind,
    VoxelChunkCoord, WorldObjectKind,
};
use bevy::{
    ecs::schedule::IntoScheduleConfigs,
    input::{keyboard::KeyboardInput, ButtonState},
    prelude::{
        App, BackgroundColor, ButtonInput, ChildOf, Color, Component, DetectChanges, FlexDirection,
        FlexWrap, GlobalZIndex, KeyCode, MessageReader, MessageWriter, Name, Node, NonSend,
        NonSendMut, ParamSet, PositionType, Res, ResMut, Resource, Text, Text2d, TextColor,
        TextFont, Transform, UiRect, Update, Val, Visibility, With,
    },
};

use crate::bevy_shell::{
    LiveBrainPresentationFrameResource, ProductionCuratedFounderResetCommand,
    ProductionCuratedFounderResetResultResource, ProductionGpuBrainRuntimeResource,
};
use crate::{
    curated_founder_reset::CuratedFounderAgentInput,
    gpu_live_runtime::{
        CuratedFounderGpuResidencyState, CuratedFounderResetDispatchResult, LiveAgentResetIntent,
    },
    Fvr03ProductionVoxelSceneResource, Fvr03ProductionVoxelSelectionResource,
    Fvr04ProductionCreatureFollowResource, Fvr04ProductionCreatureSceneResource,
    Fvr05ProductionUxStateResource, GameAppShellError, ProductionVoxelLaunchSummary,
};

pub(crate) mod composer;
mod naming;

const MAX_TYPED_CHARS: usize = 512;
const MAX_COHORT_SIZE: usize = 16;
const MIN_COHORT_SIZE: usize = 4;
const MAX_LIST_ROW_NODES: usize = 12;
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
    fn capture(runtime: &crate::GpuLiveBrainRuntime) -> Result<Self, GameAppShellError> {
        Ok(Self {
            authority: runtime.live_save_authority_view()?,
            started_at_tick: runtime.world().tick(),
        })
    }

    fn still_matches(&self, runtime: &crate::GpuLiveBrainRuntime) -> bool {
        runtime.world().tick() >= self.started_at_tick
            && runtime
                .live_save_authority_view()
                .is_ok_and(|current| current == self.authority)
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
        utterance_id: UtteranceId,
        speaker_id: Option<OrganismId>,
        runtime_identity: SpeechRuntimeIdentity,
    },
}

impl SpeechTranslationJobContext {
    const fn key(&self) -> SpeechTranslationJobKey {
        match self {
            Self::Player { .. } => SpeechTranslationJobKey::Player,
            Self::Creature { utterance_id, .. } => SpeechTranslationJobKey::Creature(*utterance_id),
        }
    }

    const fn runtime_identity(&self) -> &SpeechRuntimeIdentity {
        match self {
            Self::Player {
                runtime_identity, ..
            }
            | Self::Creature {
                runtime_identity, ..
            } => runtime_identity,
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

// This callback exists only in CPU tests. It replaces translation completion,
// never the worker lifecycle or the production spatial-speech emission path.
#[cfg(test)]
type SyntheticSpeechTranslation = Box<
    dyn FnOnce(
            &SpeechTranslationRequest,
        ) -> Result<(SpeechTranslationReceipt, Option<String>), String>
        + Send,
>;

#[derive(Default)]
pub(crate) struct ProductionSpeechTranslationWorker {
    active: Option<ActiveSpeechTranslationJob>,
    #[cfg(test)]
    synthetic_translation: Option<SyntheticSpeechTranslation>,
}

impl ProductionSpeechTranslationWorker {
    fn active_key(&self) -> Option<SpeechTranslationJobKey> {
        self.active.as_ref().map(|job| job.context.key())
    }

    fn start(
        &mut self,
        request: &SpeechTranslationRequest,
        context: SpeechTranslationJobContext,
    ) -> Result<bool, String> {
        if self.active.is_some() {
            return Ok(false);
        }
        let request = request.clone();
        let worker_context = context.clone();
        #[cfg(test)]
        let synthetic_translation = self.synthetic_translation.take();
        let handle = thread::Builder::new()
            .name("alife-speech-slm".to_string())
            .spawn(move || {
                #[cfg(test)]
                if let Some(translate) = synthetic_translation {
                    return SpeechTranslationJobCompletion {
                        context: worker_context,
                        result: translate(&request),
                    };
                }
                SpeechTranslationJobCompletion {
                    context: worker_context,
                    result: translate_speech_assisted_with_fallback(&request),
                }
            })
            .map_err(|error| format!("could not start local SLM translation: {error}"))?;
        self.active = Some(ActiveSpeechTranslationJob { context, handle });
        Ok(true)
    }

    fn poll(&mut self) -> Option<SpeechTranslationJobCompletion> {
        if !self
            .active
            .as_ref()
            .is_some_and(|job| job.handle.is_finished())
        {
            return None;
        }
        let job = self.active.take().expect("finished job remains owned");
        Some(match job.handle.join() {
            Ok(completion) => completion,
            Err(_) => SpeechTranslationJobCompletion {
                context: job.context,
                result: Err("local SLM translation worker panicked".to_string()),
            },
        })
    }
}

impl Drop for ProductionSpeechTranslationWorker {
    fn drop(&mut self) {
        if let Some(job) = self.active.take() {
            let _ = job.handle.join();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NarrationDisplayFrequency {
    Off,
    Sparse,
    Normal,
    Frequent,
}

impl NarrationDisplayFrequency {
    const fn next(self) -> Self {
        match self {
            Self::Off => Self::Sparse,
            Self::Sparse => Self::Normal,
            Self::Normal => Self::Frequent,
            Self::Frequent => Self::Off,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Sparse => "sparse",
            Self::Normal => "normal",
            Self::Frequent => "frequent",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineageDataFilter {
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum LineageSourceFilter {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineageSort {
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
    survival: String,
    problem_q16: Option<u32>,
    problem_solving: String,
    language_unaided_q16: Option<u32>,
    language_unaided: String,
    language_assisted: String,
    overall_q16: Option<u32>,
    genome_id: Option<GenomeId>,
    lineage_id: Option<LineageId>,
    brain_class_id: Option<BrainClassId>,
    birth_tick: Option<Tick>,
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
    organism_id: OrganismId,
    focus_id: Option<HabitatId>,
) -> Result<HabitatLabView, String> {
    let authority = world.habitat_authority();
    let membership = authority.membership(organism_id).cloned().ok_or_else(|| {
        format!(
            "missing habitat membership for creature {}",
            organism_id.raw()
        )
    })?;
    let focus_id = focus_id.unwrap_or(membership.habitat_id);
    let focus = authority
        .habitat(focus_id)
        .cloned()
        .ok_or_else(|| format!("unknown habitat {}", focus_id.raw()))?;
    let presentation = world
        .habitat_presentation_projection()
        .map_err(|error| error.to_string())?
        .creatures
        .into_iter()
        .find(|creature| creature.organism_id == organism_id)
        .ok_or_else(|| {
            format!(
                "missing habitat presentation for creature {}",
                organism_id.raw()
            )
        })?;
    let tagged_for_focus = authority
        .tags()
        .iter()
        .any(|tag| tag.reserve_id == focus_id && tag.organism_id == organism_id);
    let last_transfer = authority
        .transfers()
        .iter()
        .rev()
        .find(|transfer| transfer.organism_id == organism_id)
        .cloned();

    Ok(HabitatLabView {
        focus,
        membership,
        policy: authority
            .cognition_policy(focus_id)
            .map_err(|error| error.to_string())?,
        presentation,
        tagged_for_focus,
        last_transfer,
    })
}

fn habitat_transfer_provenance(
    authority: HabitatAuthorityKind,
    assistance: AssistanceProvenance,
) -> HabitatTransferProvenance {
    HabitatTransferProvenance {
        actor: Some(HabitatActor::Player),
        authority: Some(authority),
        quarantine: Some(QuarantineProvenance::NotRequired),
        assistance: Some(assistance),
        foundation: Some(FoundationProvenance::Unknown),
        possession: Some(PossessionProvenance::NotPossessed),
        selection_exposure: Some(SelectionExposureProvenance::Unknown),
    }
}

fn transfer_with_authority(
    authority: &mut alife_world::HabitatAuthority,
    organism_id: OrganismId,
    target_id: HabitatId,
    tick: Tick,
    authority_kind: HabitatAuthorityKind,
    assistance: AssistanceProvenance,
) -> Result<HabitatTransferRecord, HabitatAuthorityError> {
    let prior_id = authority
        .membership(organism_id)
        .ok_or(HabitatAuthorityError::UnknownCreature(organism_id))?
        .habitat_id;
    authority.transfer(HabitatTransferRequest {
        organism_id,
        expected_prior_habitat_id: prior_id,
        new_habitat_id: target_id,
        tick,
        provenance: habitat_transfer_provenance(authority_kind, assistance),
    })
}

fn habitat_mode_authority(mode: HabitatMode) -> Option<HabitatAuthorityKind> {
    match mode {
        HabitatMode::Wild => None,
        HabitatMode::Reserve => Some(HabitatAuthorityKind::ReserveKeeper),
        HabitatMode::Managed => Some(HabitatAuthorityKind::ManagedController),
        HabitatMode::School => Some(HabitatAuthorityKind::SchoolAdministrator),
    }
}

fn apply_habitat_lab_command(
    world: &mut HeadlessWorld,
    organism_id: OrganismId,
    focus_id: HabitatId,
    partner_id: Option<OrganismId>,
    command: HabitatLabCommand,
) -> Result<HabitatLabOutcome, HabitatAuthorityError> {
    let tick = world.tick();
    let mut authority = world.habitat_authority().clone();
    let focus = authority
        .habitat(focus_id)
        .cloned()
        .ok_or(HabitatAuthorityError::UnknownHabitat(focus_id))?;
    let actor = HabitatActor::Player;

    let outcome = match command {
        HabitatLabCommand::Tag => {
            HabitatLabOutcome::Tagged(authority.tag_creature(focus_id, organism_id, tick, actor)?)
        }
        HabitatLabCommand::ExplicitBreed => {
            let partner_id = partner_id.ok_or(HabitatAuthorityError::MalformedOperation(
                "explicit breeding requires a selected partner",
            ))?;
            HabitatLabOutcome::Breeding(crate::produce_habitat_lab_explicit_breed_receipt(
                world,
                organism_id,
                focus_id,
                partner_id,
            )?)
        }
        operation => {
            let operation = match operation {
                HabitatLabCommand::Capture => HabitatOperation::Capture,
                HabitatLabCommand::Test => HabitatOperation::Test,
                HabitatLabCommand::Reintroduce => HabitatOperation::Reintroduce,
                HabitatLabCommand::MembershipControl => HabitatOperation::MembershipControl,
                HabitatLabCommand::StructuredEducation => HabitatOperation::StructuredEducation,
                HabitatLabCommand::Tag | HabitatLabCommand::ExplicitBreed => unreachable!(),
            };
            let receipt = authority.authorize_operation(HabitatOperationRequest {
                habitat_id: focus_id,
                organism_id,
                operation,
                actor,
                tick,
            })?;
            match command {
                HabitatLabCommand::Capture => {
                    let current_id = authority
                        .membership(organism_id)
                        .ok_or(HabitatAuthorityError::UnknownCreature(organism_id))?
                        .habitat_id;
                    if current_id == focus_id {
                        HabitatLabOutcome::Authorized(receipt)
                    } else {
                        HabitatLabOutcome::Transferred(transfer_with_authority(
                            &mut authority,
                            organism_id,
                            focus_id,
                            tick,
                            HabitatAuthorityKind::ReserveKeeper,
                            AssistanceProvenance::CaptureTransport,
                        )?)
                    }
                }
                HabitatLabCommand::Reintroduce => {
                    let membership = authority
                        .membership(organism_id)
                        .cloned()
                        .ok_or(HabitatAuthorityError::UnknownCreature(organism_id))?;
                    let target_id = authority
                        .habitat(membership.origin_habitat_id)
                        .filter(|habitat| habitat.mode == HabitatMode::Wild)
                        .map(|habitat| habitat.id)
                        .or_else(|| {
                            authority
                                .habitats()
                                .iter()
                                .find(|habitat| habitat.mode == HabitatMode::Wild)
                                .map(|habitat| habitat.id)
                        })
                        .ok_or(HabitatAuthorityError::MalformedOperation(
                            "reintroduction requires a wild habitat",
                        ))?;
                    HabitatLabOutcome::Transferred(transfer_with_authority(
                        &mut authority,
                        organism_id,
                        target_id,
                        tick,
                        HabitatAuthorityKind::ReserveKeeper,
                        AssistanceProvenance::Unassisted,
                    )?)
                }
                HabitatLabCommand::MembershipControl => {
                    let current_id = authority
                        .membership(organism_id)
                        .ok_or(HabitatAuthorityError::UnknownCreature(organism_id))?
                        .habitat_id;
                    let target_id = if current_id == focus_id {
                        authority
                            .habitats()
                            .iter()
                            .find(|habitat| habitat.mode == HabitatMode::Wild)
                            .map(|habitat| habitat.id)
                            .ok_or(HabitatAuthorityError::MalformedOperation(
                                "membership release requires a wild habitat",
                            ))?
                    } else {
                        focus_id
                    };
                    HabitatLabOutcome::Transferred(transfer_with_authority(
                        &mut authority,
                        organism_id,
                        target_id,
                        tick,
                        habitat_mode_authority(focus.mode).ok_or(
                            HabitatAuthorityError::IllegalModeOperation {
                                mode: focus.mode,
                                operation: HabitatOperation::MembershipControl,
                            },
                        )?,
                        AssistanceProvenance::Unassisted,
                    )?)
                }
                HabitatLabCommand::Test | HabitatLabCommand::StructuredEducation => {
                    HabitatLabOutcome::Authorized(receipt)
                }
                HabitatLabCommand::Tag | HabitatLabCommand::ExplicitBreed => unreachable!(),
            }
        }
    };

    world.replace_habitat_authority(authority)?;
    Ok(outcome)
}

fn habitat_operation_status(result: &Result<HabitatLabOutcome, HabitatAuthorityError>) -> String {
    match result {
        Ok(HabitatLabOutcome::Tagged(record)) => format!(
            "Reserve tag recorded for creature {} (tag {})",
            record.organism_id.raw(),
            record.sequence
        ),
        Ok(HabitatLabOutcome::Authorized(receipt)) => format!(
            "Authorized {:?} for creature {} in {:?}",
            receipt.operation,
            receipt.organism_id.raw(),
            receipt.mode
        ),
        Ok(HabitatLabOutcome::Transferred(record)) => format!(
            "Transferred creature {} from habitat {} to {}",
            record.organism_id.raw(),
            record.prior_habitat_id.raw(),
            record.new_habitat_id.raw()
        ),
        Ok(HabitatLabOutcome::Breeding(receipt)) => format!(
            "Authorized explicit breeding for creatures {} and {} in {:?}",
            receipt.first_parent.raw(),
            receipt.second_parent.raw(),
            receipt.mode
        ),
        Err(error) => format!("Rejected: {error}"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct LineageLabRect {
    left: f32,
    top: f32,
    width: f32,
    height: f32,
}

impl LineageLabRect {
    #[cfg(test)]
    const fn right(self) -> f32 {
        self.left + self.width
    }

    #[cfg(test)]
    const fn bottom(self) -> f32 {
        self.top + self.height
    }

    #[cfg(test)]
    fn overlaps(self, other: Self) -> bool {
        self.left < other.right()
            && self.right() > other.left
            && self.top < other.bottom()
            && self.bottom() > other.top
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
    filters: LineageLabRect,
    list: LineageLabRect,
    details: LineageLabRect,
    habitat: LineageLabRect,
    founder: LineageLabRect,
    cohort: LineageLabRect,
}

impl LineageLabLayout {
    fn for_resolution(width: u32, height: u32) -> Self {
        let compact = width < 1_600 || height < 900;
        Self {
            critical_font_size: if compact { 12.0 } else { 14.0 },
            visible_rows: if compact { 8 } else { MAX_LIST_ROW_NODES },
            filters: LineageLabRect {
                left: 1.0,
                top: 9.0,
                width: 20.0,
                height: 63.0,
            },
            list: LineageLabRect {
                left: 22.0,
                top: 9.0,
                width: 48.0,
                height: 63.0,
            },
            details: LineageLabRect {
                left: 71.0,
                top: 9.0,
                width: 28.0,
                height: 21.0,
            },
            habitat: LineageLabRect {
                left: 71.0,
                top: 31.0,
                width: 28.0,
                height: 25.0,
            },
            founder: LineageLabRect {
                left: 71.0,
                top: 57.0,
                width: 28.0,
                height: 15.0,
            },
            cohort: LineageLabRect {
                left: 1.0,
                top: 73.0,
                width: 98.0,
                height: 22.0,
            },
        }
    }

    const fn section(self, kind: LineageLabSectionKind) -> LineageLabRect {
        match kind {
            LineageLabSectionKind::Filters => self.filters,
            LineageLabSectionKind::List => self.list,
            LineageLabSectionKind::Details => self.details,
            LineageLabSectionKind::Habitat => self.habitat,
            LineageLabSectionKind::Founder => self.founder,
            LineageLabSectionKind::Cohort => self.cohort,
        }
    }

    #[cfg(test)]
    const fn primary_sections(self) -> [LineageLabRect; 6] {
        [
            self.filters,
            self.list,
            self.details,
            self.habitat,
            self.founder,
            self.cohort,
        ]
    }

    #[cfg(test)]
    fn primary_sections_overlap(self) -> bool {
        let sections = self.primary_sections();
        sections.iter().enumerate().any(|(index, section)| {
            sections[index + 1..]
                .iter()
                .any(|other| section.overlaps(*other))
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CohortEditError {
    Duplicate,
    Full,
}

fn add_founder_selection(
    cohort: &mut Vec<FounderSelection>,
    selection: FounderSelection,
) -> Result<(), CohortEditError> {
    if cohort
        .iter()
        .any(|existing| existing.source_manifest_digest == selection.source_manifest_digest)
    {
        return Err(CohortEditError::Duplicate);
    }
    if cohort.len() >= MAX_COHORT_SIZE {
        return Err(CohortEditError::Full);
    }
    cohort.push(selection);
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
    Unavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlayerSpeechCompletionOrigin {
    Inline,
    Worker,
}

#[derive(Debug, Clone, Resource)]
pub struct ProductionConversationLineageUiState {
    input_open: bool,
    naming: Option<naming::Draft>,
    name_pointer_capture: bool,
    input_capture_held: bool,
    input_help_open: bool,
    input_cue: SpeechInputCue,
    input_error: Option<&'static str>,
    input: String,
    address_selected: bool,
    muted: bool,
    narration: NarrationDisplayFrequency,
    rendered_translation_visible: bool,
    raw_tokens_visible: bool,
    slm_off: bool,
    developer_overlay: bool,
    bindings: Vec<SurfaceTokenBinding>,
    last_player_receipt: Option<SpeechTranslationReceipt>,
    last_creature_receipt: Option<SpeechTranslationReceipt>,
    last_creature_utterance_id: Option<UtteranceId>,
    last_creature_speaker: Option<OrganismId>,
    creature_utterance_active: bool,
    status: String,
    lineage_root: PathBuf,
    lineage_open: bool,
    lineage_source_filter: LineageSourceFilter,
    lineage_data_filter: LineageDataFilter,
    lineage_sort: LineageSort,
    lineage_loaded: bool,
    lineage_rows: Vec<LineageUiRow>,
    lineage_cursor: usize,
    cohort: Vec<FounderSelection>,
    habitat_focus_id: Option<HabitatId>,
    habitat_partner_id: Option<OrganismId>,
}

impl ProductionConversationLineageUiState {
    pub(crate) fn new(summary: &ProductionVoxelLaunchSummary) -> Self {
        let lineage_root = default_lineage_root();
        Self {
            input_open: false,
            naming: None,
            name_pointer_capture: false,
            input_capture_held: false,
            input_help_open: false,
            input_cue: SpeechInputCue::None,
            input_error: None,
            input: String::new(),
            address_selected: false,
            muted: false,
            narration: NarrationDisplayFrequency::Normal,
            rendered_translation_visible: true,
            raw_tokens_visible: summary.developer_overlay,
            slm_off: true,
            developer_overlay: summary.developer_overlay,
            bindings: alife_core::basic_vocabulary_bindings(),
            last_player_receipt: None,
            last_creature_receipt: None,
            last_creature_utterance_id: None,
            last_creature_speaker: None,
            creature_utterance_active: false,
            status: "Lineage Library loads when opened".to_string(),
            lineage_root,
            lineage_open: false,
            lineage_source_filter: LineageSourceFilter::All,
            lineage_data_filter: LineageDataFilter::All,
            lineage_sort: LineageSort::Overall,
            lineage_loaded: false,
            lineage_rows: Vec::new(),
            lineage_cursor: 0,
            cohort: Vec::new(),
            habitat_focus_id: None,
            habitat_partner_id: None,
        }
    }

    pub const fn blocks_world_shortcuts(&self) -> bool {
        self.captures_menu_input() || self.name_pointer_capture
    }

    pub(crate) const fn captures_menu_input(&self) -> bool {
        self.input_open || self.lineage_open || self.input_capture_held
    }

    pub(crate) fn speech_input_cue(&self) -> SpeechInputCue {
        self.input_cue
    }

    /// Shared mouse/Enter opening path; address mode and speech routing stay unchanged.
    pub(crate) fn open_player_speech_input(&mut self) {
        self.naming = None;
        self.input_cue = SpeechInputCue::None;
        self.input_error = None;
        self.input_open = true;
        self.input_help_open = false;
        self.input.clear();
        self.status = "Player speech input opened at the Hand".to_string();
    }

    fn accept_player_speech_translation(&mut self) {
        self.input.clear();
        self.input_open = false;
        self.input_help_open = false;
        self.input_cue = SpeechInputCue::Pending;
        self.status = "Translating player speech".to_string();
    }

    fn complete_player_speech_input(&mut self, origin: PlayerSpeechCompletionOrigin) {
        // Accepted worker submission already released its draft. The composer
        // may now belong to a newer draft, even if it has since been closed.
        if origin == PlayerSpeechCompletionOrigin::Inline {
            self.input_cue = SpeechInputCue::None;
            self.input.clear();
            self.input_open = false;
            self.input_help_open = false;
        } else if self.input_cue == SpeechInputCue::Pending {
            // Consume the completed job's cue without clearing a newer draft's
            // busy rejection or other non-pending cue.
            self.input_cue = SpeechInputCue::None;
        }
    }

    #[cfg(test)]
    pub(crate) fn prepare_typed_speech_fixture(&mut self, text: &str) {
        assert!(text.chars().count() <= MAX_TYPED_CHARS);
        self.open_player_speech_input();
        self.input = text.to_string();
    }

    pub(crate) fn prepare_recorded_speech_capture(&mut self) {
        self.lineage_open = false;
        self.input_open = true;
        self.address_selected = true;
        self.input = "what are you doing?".to_string();
        self.status = "Player speech is spatial perception at the Hand".to_string();
    }

    pub(crate) fn prepare_recorded_lineage_capture(&mut self) {
        self.ensure_lineage_loaded();
        self.input_open = false;
        self.lineage_open = true;
        self.status = "Choose archived founders from this run or earlier simulations".to_string();
    }

    pub(crate) fn clear_recorded_capture(&mut self) {
        self.input_open = false;
        self.lineage_open = false;
    }

    fn filtered_indices(&self) -> Vec<usize> {
        filtered_lineage_indices(
            &self.lineage_rows,
            &self.lineage_source_filter,
            self.lineage_data_filter,
            self.lineage_sort,
        )
    }

    fn current_row(&self) -> Option<&LineageUiRow> {
        let filtered = self.filtered_indices();
        filtered
            .get(self.lineage_cursor.min(filtered.len().saturating_sub(1)))
            .and_then(|index| self.lineage_rows.get(*index))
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
            Err(error) => {
                self.status = format!("Lineage Library unavailable: {error}");
                self.lineage_rows.clear();
            }
        }
        self.lineage_loaded = true;
    }

    fn cycle_source_filter(&mut self) {
        let mut runs = self
            .lineage_rows
            .iter()
            .map(|row| row.source_run_id.clone())
            .collect::<Vec<_>>();
        runs.sort();
        runs.dedup();
        self.lineage_source_filter = match &self.lineage_source_filter {
            LineageSourceFilter::All => runs
                .first()
                .cloned()
                .map(LineageSourceFilter::Run)
                .unwrap_or(LineageSourceFilter::All),
            LineageSourceFilter::Run(current) => runs
                .iter()
                .position(|run| run == current)
                .and_then(|index| runs.get(index + 1))
                .cloned()
                .map(LineageSourceFilter::Run)
                .unwrap_or(LineageSourceFilter::All),
        };
        self.lineage_cursor = 0;
    }
}

fn compare_optional_desc<T: Ord>(left: Option<T>, right: Option<T>) -> std::cmp::Ordering {
    match (left, right) {
        (Some(left), Some(right)) => right.cmp(&left),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    }
}

fn filtered_lineage_indices(
    rows: &[LineageUiRow],
    source_filter: &LineageSourceFilter,
    data_filter: LineageDataFilter,
    sort: LineageSort,
) -> Vec<usize> {
    let mut indices = rows
        .iter()
        .enumerate()
        .filter_map(|(index, row)| {
            let source_matches = match source_filter {
                LineageSourceFilter::All => true,
                LineageSourceFilter::Run(run) => row.source_run_id == *run,
            };
            let data_matches = match data_filter {
                LineageDataFilter::All => true,
                LineageDataFilter::LearnedCheckpoints => row.checkpoint.is_some(),
            };
            (source_matches && data_matches).then_some(index)
        })
        .collect::<Vec<_>>();
    indices.sort_by(|left_index, right_index| {
        let left = &rows[*left_index];
        let right = &rows[*right_index];
        let ordering = match sort {
            LineageSort::Overall => compare_optional_desc(left.overall_q16, right.overall_q16),
            LineageSort::Survival => {
                compare_optional_desc(left.survival_ticks, right.survival_ticks)
            }
            LineageSort::ProblemSolving => {
                compare_optional_desc(left.problem_q16, right.problem_q16)
            }
            LineageSort::Language => {
                compare_optional_desc(left.language_unaided_q16, right.language_unaided_q16)
            }
            LineageSort::Creature => left.organism_id.raw().cmp(&right.organism_id.raw()),
        };
        ordering
            .then_with(|| left.source_run_id.cmp(&right.source_run_id))
            .then_with(|| left.organism_id.raw().cmp(&right.organism_id.raw()))
    });
    indices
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

pub fn install_production_conversation_lineage_ui(
    app: &mut App,
    summary: &ProductionVoxelLaunchSummary,
) {
    app.insert_resource(ProductionConversationLineageUiState::new(summary));
    app.insert_non_send_resource(ProductionSpeechTranslationWorker::default());
    let layout = LineageLabLayout::for_resolution(summary.resolution.0, summary.resolution.1);
    app.insert_resource(layout);
    spawn_ui(app, layout);
    app.add_systems(
        Update,
        composer::collect_input
            .after(crate::production_voxel_renderer::care_dock::collect_input)
            .before(crate::production_voxel_renderer::menu::handle_input)
            .in_set(crate::production_voxel_renderer::ProductionVoxelPresentationSet::Input),
    )
    .add_systems(
        Update,
        handle_production_conversation_lineage_input
            .after(crate::production_voxel_renderer::menu::handle_input)
            .in_set(crate::production_voxel_renderer::ProductionVoxelPresentationSet::Input),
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
            .in_set(crate::production_voxel_renderer::ProductionVoxelPresentationSet::RootReaders),
    );
}

pub(crate) fn spawn_speech_entry(world: &mut bevy::prelude::World) {
    composer::spawn(world);
}

fn spawn_ui(app: &mut App, layout: LineageLabLayout) {
    spawn_speech_entry(app.world_mut());
    app.world_mut().spawn((
        Name::new("A-Life conversation controls"),
        Text::new("Enter speak | Y Lineage Library"),
        TextFont {
            font_size: 12.0,
            ..Default::default()
        },
        TextColor(Color::srgb(0.86, 0.93, 0.82)),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(18.0),
            bottom: Val::Px(100.0),
            padding: bevy::ui::UiRect::all(Val::Px(8.0)),
            ..Default::default()
        },
        BackgroundColor(Color::srgba(0.015, 0.026, 0.018, 0.76)),
        GlobalZIndex(70),
        Visibility::Hidden,
        ProductionSpeechControlsPanel,
    ));
    app.world_mut().spawn((
        Name::new("A-Life developer speech inspector"),
        Text::new("Speech Inspector [DEV ONLY]"),
        TextFont {
            font_size: 13.0,
            ..Default::default()
        },
        TextColor(Color::srgb(0.88, 0.96, 0.80)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(54.0),
            right: Val::Px(18.0),
            width: Val::Px(340.0),
            padding: bevy::ui::UiRect::all(Val::Px(12.0)),
            ..Default::default()
        },
        BackgroundColor(Color::srgba(0.010, 0.025, 0.014, 0.92)),
        GlobalZIndex(90),
        Visibility::Hidden,
        ProductionSpeechDeveloperPanel,
    ));
    app.world_mut().spawn((
        Name::new("A-Life literal creature speech bubble"),
        Text2d::new(""),
        TextFont {
            font_size: 18.0,
            ..Default::default()
        },
        TextColor(Color::srgb(0.18, 0.15, 0.09)),
        Transform::from_xyz(0.0, 3.0, 0.0),
        Visibility::Hidden,
        ProductionCreatureSpeechBubble,
    ));
    let root = app
        .world_mut()
        .spawn((
            Name::new("A-Life Lineage Library"),
            Node {
                position_type: PositionType::Absolute,
                top: Val::Percent(1.0),
                left: Val::Percent(1.0),
                right: Val::Percent(1.0),
                bottom: Val::Percent(1.0),
                padding: bevy::ui::UiRect::all(Val::Px(18.0)),
                ..Default::default()
            },
            BackgroundColor(Color::srgba(0.014, 0.028, 0.020, 1.0)),
            GlobalZIndex(100),
            Visibility::Hidden,
            ProductionLineageLibraryPanel,
        ))
        .id();

    spawn_lab_text(
        app,
        root,
        LineageLabTextRole::Header,
        "LINEAGE LIBRARY",
        layout.critical_font_size + 8.0,
        Node {
            position_type: PositionType::Absolute,
            left: Val::Percent(1.0),
            top: Val::Percent(1.0),
            width: Val::Percent(98.0),
            height: Val::Percent(6.0),
            ..Default::default()
        },
    );

    let filters = spawn_lab_section(app, root, layout, LineageLabSectionKind::Filters);
    for (role, text) in [
        (LineageLabTextRole::FilterTitle, "FIND CREATURES"),
        (LineageLabTextRole::FilterSource, "Source: All runs"),
        (LineageLabTextRole::FilterData, "Data: all evidence"),
        (LineageLabTextRole::FilterSort, "Sort: Overall evidence"),
    ] {
        spawn_lab_text(
            app,
            filters,
            role,
            text,
            layout.critical_font_size,
            lab_flow_text_node(),
        );
    }

    let list = spawn_lab_section(app, root, layout, LineageLabSectionKind::List);
    spawn_lab_text(
        app,
        list,
        LineageLabTextRole::ListTitle,
        "CREATURE ARCHIVES",
        layout.critical_font_size + 2.0,
        lab_flow_text_node(),
    );
    spawn_lab_text(
        app,
        list,
        LineageLabTextRole::ListHeader,
        "CREATURE      RUN          SURVIVAL   PROBLEM   LANGUAGE   CHECKPOINT",
        layout.critical_font_size - 1.0,
        lab_flow_text_node(),
    );
    for index in 0..MAX_LIST_ROW_NODES {
        spawn_lab_text(
            app,
            list,
            LineageLabTextRole::ListRow(index),
            "",
            layout.critical_font_size,
            lab_flow_text_node(),
        );
    }

    let details = spawn_lab_section(app, root, layout, LineageLabSectionKind::Details);
    for (role, text) in [
        (LineageLabTextRole::DetailTitle, "SELECTED CREATURE"),
        (LineageLabTextRole::DetailIdentity, "No archive selected"),
        (LineageLabTextRole::DetailProvenance, "Provenance: Unknown"),
        (LineageLabTextRole::DetailMetrics, "Evidence: Unknown"),
    ] {
        spawn_lab_text(
            app,
            details,
            role,
            text,
            layout.critical_font_size,
            lab_flow_text_node(),
        );
    }

    let habitat = spawn_lab_section(app, root, layout, LineageLabSectionKind::Habitat);
    for (role, text) in [
        (LineageLabTextRole::HabitatTitle, "HABITAT LABORATORY"),
        (
            LineageLabTextRole::HabitatMembership,
            "Selected world creature: None",
        ),
        (
            LineageLabTextRole::HabitatProvenance,
            "Transfer provenance: Unknown",
        ),
        (
            LineageLabTextRole::HabitatRelationships,
            "Relationships: Unknown",
        ),
        (
            LineageLabTextRole::HabitatSpeech,
            "Grounded utterance: Unknown",
        ),
        (
            LineageLabTextRole::HabitatControls,
            "No habitat operations available",
        ),
    ] {
        spawn_lab_text(
            app,
            habitat,
            role,
            text,
            layout.critical_font_size - 1.0,
            lab_flow_text_node(),
        );
    }

    let founder = spawn_lab_section(app, root, layout, LineageLabSectionKind::Founder);
    for (role, text) in [
        (LineageLabTextRole::FounderTitle, "GENETIC FOUNDERS"),
        (LineageLabTextRole::FounderGenetic, "Genetic Founder"),
    ] {
        spawn_lab_text(
            app,
            founder,
            role,
            text,
            layout.critical_font_size,
            lab_flow_text_node(),
        );
    }

    let cohort = spawn_lab_section(app, root, layout, LineageLabSectionKind::Cohort);
    spawn_lab_text(
        app,
        cohort,
        LineageLabTextRole::CohortHeader,
        "FOUNDER COHORT 0/16  /  4 required  [A add] [X remove] [Enter reset] [V live] [T retry]",
        layout.critical_font_size,
        Node {
            width: Val::Percent(100.0),
            height: Val::Percent(20.0),
            ..Default::default()
        },
    );
    for index in 0..MAX_COHORT_SIZE {
        spawn_lab_text(
            app,
            cohort,
            LineageLabTextRole::CohortSlot(index),
            &format!("{}  Empty", index + 1),
            layout.critical_font_size - 1.0,
            Node {
                width: Val::Percent(12.5),
                height: Val::Percent(38.0),
                padding: UiRect::all(Val::Px(3.0)),
                ..Default::default()
            },
        );
    }

    spawn_lab_text(
        app,
        root,
        LineageLabTextRole::Footer,
        "S source  D/Tab data  O sort  Up/Down archive  A add  X remove  H habitat  P partner  1-4 operate  Enter archive reset  V current live Agents  T retry  Y/Esc close",
        layout.critical_font_size,
        Node {
            position_type: PositionType::Absolute,
            left: Val::Percent(1.0),
            top: Val::Percent(95.0),
            width: Val::Percent(98.0),
            height: Val::Percent(4.0),
            ..Default::default()
        },
    );
}

fn spawn_lab_section(
    app: &mut App,
    root: bevy::prelude::Entity,
    layout: LineageLabLayout,
    kind: LineageLabSectionKind,
) -> bevy::prelude::Entity {
    let rect = layout.section(kind);
    let is_cohort = kind == LineageLabSectionKind::Cohort;
    app.world_mut()
        .spawn((
            Name::new(format!("Lineage laboratory {kind:?} section")),
            Node {
                position_type: PositionType::Absolute,
                left: Val::Percent(rect.left),
                top: Val::Percent(rect.top),
                width: Val::Percent(rect.width),
                height: Val::Percent(rect.height),
                flex_direction: if is_cohort {
                    FlexDirection::Row
                } else {
                    FlexDirection::Column
                },
                flex_wrap: if is_cohort {
                    FlexWrap::Wrap
                } else {
                    FlexWrap::NoWrap
                },
                padding: UiRect::all(Val::Px(10.0)),
                row_gap: Val::Px(4.0),
                ..Default::default()
            },
            BackgroundColor(Color::srgba(0.028, 0.050, 0.035, 0.92)),
            ChildOf(root),
        ))
        .id()
}

fn spawn_lab_text(
    app: &mut App,
    parent: bevy::prelude::Entity,
    role: LineageLabTextRole,
    value: &str,
    font_size: f32,
    node: Node,
) {
    app.world_mut().spawn((
        Name::new(format!("Lineage laboratory {role:?}")),
        Text::new(value),
        TextFont {
            font_size,
            ..Default::default()
        },
        TextColor(Color::srgb(0.92, 0.90, 0.74)),
        node,
        Visibility::Inherited,
        ChildOf(parent),
        role,
    ));
}

fn lab_flow_text_node() -> Node {
    Node {
        width: Val::Percent(100.0),
        min_height: Val::Px(18.0),
        padding: UiRect::axes(Val::Px(3.0), Val::Px(2.0)),
        ..Default::default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LineageResetMappingError {
    CohortSize {
        actual: usize,
    },
    ArchiveOpen {
        reason: String,
    },
    ArchiveManifest {
        digest: Blake3Digest,
        reason: String,
    },
    FounderMode {
        digest: Blake3Digest,
    },
    SensorProfileMismatch {
        digest: Blake3Digest,
    },
    FoundationMismatch {
        digest: Blake3Digest,
        field: &'static str,
    },
    MissingLiveAgent {
        organism_id: OrganismId,
    },
    AmbiguousLiveAgent {
        organism_id: OrganismId,
        count: usize,
    },
    NonAgentBinding {
        organism_id: OrganismId,
    },
    MissingOrganismBinding {
        world_entity_id: WorldEntityId,
    },
    DuplicateWorldEntityId {
        world_entity_id: WorldEntityId,
    },
    DuplicateOrganismId {
        organism_id: OrganismId,
    },
    NoLiveAgents,
    ArchiveCohort {
        reason: String,
    },
    RuntimeCompatibility {
        reason: String,
    },
    PopulationOverflow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RuntimeSaveAuthority {
    save_id: String,
    deterministic_seed: u64,
    sensor_profile: SensorProfile,
}

fn runtime_save_authority(
    runtime: &crate::GpuLiveBrainRuntime,
    world: &HeadlessWorld,
) -> Result<RuntimeSaveAuthority, LineageResetMappingError> {
    let authority = runtime.live_save_authority_view().map_err(|error| {
        LineageResetMappingError::RuntimeCompatibility {
            reason: format!("current GPU runtime authority is unavailable: {error}"),
        }
    })?;
    let mut current_agents = BTreeSet::new();
    for object in world.object_snapshots() {
        if object.kind != WorldObjectKind::Agent {
            continue;
        }
        let Some(organism_id) = object.organism_id else {
            return Err(LineageResetMappingError::MissingOrganismBinding {
                world_entity_id: object.id,
            });
        };
        if !current_agents.insert(organism_id.raw()) {
            return Err(LineageResetMappingError::AmbiguousLiveAgent {
                organism_id,
                count: 2,
            });
        }
    }
    if current_agents.is_empty() {
        return Err(LineageResetMappingError::NoLiveAgents);
    }
    if authority.organism_ids.len() != current_agents.len() {
        return Err(LineageResetMappingError::RuntimeCompatibility {
            reason: format!(
                "current runtime authority has {} creatures for {} current Agents",
                authority.organism_ids.len(),
                current_agents.len()
            ),
        });
    }
    let mut save_agents = BTreeSet::new();
    for organism_id in authority.organism_ids {
        if !current_agents.contains(&organism_id.raw()) {
            return Err(LineageResetMappingError::RuntimeCompatibility {
                reason: format!(
                    "runtime authority contains organism {} absent from the current Agent world",
                    organism_id.raw()
                ),
            });
        }
        if !save_agents.insert(organism_id.raw()) {
            return Err(LineageResetMappingError::RuntimeCompatibility {
                reason: format!(
                    "current runtime authority contains duplicate organism {}",
                    organism_id.raw()
                ),
            });
        }
    }
    if save_agents != current_agents {
        return Err(LineageResetMappingError::RuntimeCompatibility {
            reason: "current runtime save does not cover every current Agent".to_string(),
        });
    }
    Ok(RuntimeSaveAuthority {
        save_id: authority.save_id,
        deterministic_seed: authority.deterministic_seed,
        sensor_profile: authority.sensor_profile,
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
    if !founder_cohort_ready(cohort) {
        return Err(LineageResetMappingError::CohortSize {
            actual: cohort.len(),
        });
    }
    if let Some(selection) = cohort
        .iter()
        .find(|selection| selection.mode != FounderMode::GeneticFounder)
    {
        return Err(LineageResetMappingError::FounderMode {
            digest: selection.source_manifest_digest,
        });
    }
    let library =
        LineageLibrary::open(LineageLibraryConfig::profile_default(root)).map_err(|error| {
            LineageResetMappingError::ArchiveOpen {
                reason: error.to_string(),
            }
        })?;
    let foundation_asset =
        FoundationWeightAsset::builtin_nano512_v1(sensor_profile).map_err(|error| {
            LineageResetMappingError::RuntimeCompatibility {
                reason: format!("checked Nano512 foundation is unavailable: {error}"),
            }
        })?;
    let foundation_bytes = foundation_asset.encode_canonical().map_err(|error| {
        LineageResetMappingError::RuntimeCompatibility {
            reason: format!("checked Nano512 foundation cannot be encoded: {error}"),
        }
    })?;
    let resolved = library
        .resolve_founder_cohort(target_save_id.to_string(), deterministic_seed, cohort)
        .map_err(|error| LineageResetMappingError::ArchiveCohort {
            reason: error.to_string(),
        })?;
    let mut bindings = Vec::with_capacity(cohort.len());
    let snapshots = world.object_snapshots();

    for founder in &resolved.founders {
        let digest = founder.selection.source_manifest_digest;
        if founder.selection.mode != FounderMode::GeneticFounder {
            return Err(LineageResetMappingError::FounderMode { digest });
        }
        validate_resolved_genetic_founder(
            &library,
            founder,
            sensor_profile,
            &foundation_asset,
            &foundation_bytes,
        )?;
        let organism_id = founder.manifest.genetic.organism_id;
        let matching = snapshots
            .iter()
            .filter(|object| object.organism_id == Some(organism_id))
            .collect::<Vec<_>>();
        if matching.is_empty() {
            return Err(LineageResetMappingError::MissingLiveAgent { organism_id });
        }
        if matching.len() != 1 {
            return Err(LineageResetMappingError::AmbiguousLiveAgent {
                organism_id,
                count: matching.len(),
            });
        }
        let object = matching.into_iter().next().expect("one matching object");
        if object.kind != WorldObjectKind::Agent {
            return Err(LineageResetMappingError::NonAgentBinding { organism_id });
        }
        bindings.push((object.id, organism_id));
    }

    ordered_live_agent_intent(bindings)
}

fn validate_resolved_genetic_founder(
    library: &LineageLibrary,
    founder: &ResolvedFounder,
    sensor_profile: SensorProfile,
    expected_foundation: &FoundationWeightAsset,
    expected_foundation_bytes: &[u8],
) -> Result<(), LineageResetMappingError> {
    let digest = founder.selection.source_manifest_digest;
    let genetic = &founder.manifest.genetic;
    if genetic.sensor_profile != sensor_profile {
        return Err(LineageResetMappingError::SensorProfileMismatch { digest });
    }
    if genetic.brain_class_id != BrainCapacityClass::N512_ID
        || founder.genome.brain_class_id != BrainCapacityClass::N512_ID
    {
        return Err(LineageResetMappingError::FoundationMismatch {
            digest,
            field: "architecture/brain class",
        });
    }
    let capacity =
        BrainCapacityClass::production_for_id(genetic.brain_class_id).map_err(|_error| {
            LineageResetMappingError::FoundationMismatch {
                digest,
                field: "architecture/brain class",
            }
        })?;
    let Some(foundation_bytes) = founder.foundation_bytes.as_deref() else {
        return Err(LineageResetMappingError::FoundationMismatch {
            digest,
            field: "foundation asset presence",
        });
    };
    let foundation =
        FoundationWeightAsset::decode_canonical(foundation_bytes).map_err(|error| {
            LineageResetMappingError::ArchiveManifest {
                digest,
                reason: format!("foundation asset is invalid: {error}"),
            }
        })?;
    if foundation_bytes != expected_foundation_bytes || &foundation != expected_foundation {
        return Err(LineageResetMappingError::FoundationMismatch {
            digest,
            field: "exact checked Nano512 foundation payload",
        });
    }
    let manifest = foundation.manifest();
    if genetic.foundation_id != Some(manifest.foundation_id())
        || genetic.foundation_version != Some(manifest.foundation_version())
        || genetic.compatibility_family_id != Some(manifest.compatibility_family_id())
        || genetic.foundation_payload_digest != Some(foundation.digest())
    {
        return Err(LineageResetMappingError::FoundationMismatch {
            digest,
            field: "foundation identity/version/compatibility/payload",
        });
    }
    let genome = library
        .load_creature_genome(&founder.manifest)
        .map_err(|error| LineageResetMappingError::ArchiveManifest {
            digest,
            reason: format!("archived composite founder genotype is invalid: {error}"),
        })?;
    let expressed =
        genome
            .express()
            .map_err(|error| LineageResetMappingError::ArchiveManifest {
                digest,
                reason: format!("archived composite founder cannot express: {error}"),
            })?;
    if expressed.brain_genome != founder.genome {
        return Err(LineageResetMappingError::FoundationMismatch {
            digest,
            field: "composite/source brain genome",
        });
    }
    let projection =
        N512FounderFoundationProjection::compile(&expressed, sensor_profile, &foundation).map_err(
            |error| LineageResetMappingError::ArchiveManifest {
                digest,
                reason: format!("archived genetic founder cannot project against Nano512: {error}"),
            },
        )?;
    let phenotype = projection.compiled_phenotype();
    phenotype.validate_against(&capacity).map_err(|error| {
        LineageResetMappingError::ArchiveManifest {
            digest,
            reason: format!("compiled genetic founder phenotype is invalid: {error}"),
        }
    })?;
    foundation.validate_against(phenotype).map_err(|_error| {
        LineageResetMappingError::FoundationMismatch {
            digest,
            field: "foundation ABI/route/plasticity/address-map contract",
        }
    })?;
    let abi = phenotype.foundation_abi();
    if genetic.genome_id != founder.genome.id
        || genetic.lineage_id != founder.genome.lineage_id
        || genetic.phenotype_hash != phenotype.phenotype_hash()
        || genetic.foundation_id != abi.foundation_id()
        || genetic.foundation_version != abi.foundation_version()
        || genetic.compatibility_family_id != abi.compatibility_family_id()
        || genetic.foundation_payload_digest != abi.foundation_payload_digest()
        || genetic.persistent_address_map_digest != phenotype.persistent_address_map().digest()
        || genetic.language_codebook_id != phenotype.language_codebook().id()
        || genetic.language_codebook_digest != phenotype.language_codebook().canonical_digest()
    {
        return Err(LineageResetMappingError::FoundationMismatch {
            digest,
            field: "manifest phenotype/ABI/address-map/language compatibility",
        });
    }
    Ok(())
}

fn map_lineage_enter_command(
    root: &Path,
    cohort: &[FounderSelection],
    world: &HeadlessWorld,
    target_save_id: &str,
    deterministic_seed: u64,
    sensor_profile: SensorProfile,
) -> Result<ProductionCuratedFounderResetCommand, LineageResetMappingError> {
    map_lineage_cohort(
        root,
        cohort,
        world,
        target_save_id,
        deterministic_seed,
        sensor_profile,
    )
    .map(ProductionCuratedFounderResetCommand::Attempt)
}

fn map_current_live_command(
    world: &HeadlessWorld,
) -> Result<ProductionCuratedFounderResetCommand, LineageResetMappingError> {
    map_current_live_agents(world).map(ProductionCuratedFounderResetCommand::Attempt)
}

fn map_current_live_agents(
    world: &HeadlessWorld,
) -> Result<LiveAgentResetIntent, LineageResetMappingError> {
    let mut bindings = Vec::new();
    for object in world.object_snapshots() {
        if object.kind != WorldObjectKind::Agent {
            continue;
        }
        let Some(organism_id) = object.organism_id else {
            return Err(LineageResetMappingError::MissingOrganismBinding {
                world_entity_id: object.id,
            });
        };
        bindings.push((object.id, organism_id));
    }
    if bindings.is_empty() {
        return Err(LineageResetMappingError::NoLiveAgents);
    }
    ordered_live_agent_intent(bindings)
}

fn ordered_live_agent_intent(
    mut bindings: Vec<(WorldEntityId, OrganismId)>,
) -> Result<LiveAgentResetIntent, LineageResetMappingError> {
    let mut world_entity_ids = BTreeSet::new();
    let mut organism_ids = BTreeSet::new();
    for (world_entity_id, organism_id) in &bindings {
        if !world_entity_ids.insert(world_entity_id.raw()) {
            return Err(LineageResetMappingError::DuplicateWorldEntityId {
                world_entity_id: *world_entity_id,
            });
        }
        if !organism_ids.insert(organism_id.raw()) {
            return Err(LineageResetMappingError::DuplicateOrganismId {
                organism_id: *organism_id,
            });
        }
    }
    bindings.sort_unstable_by(|left, right| {
        left.0
            .raw()
            .cmp(&right.0.raw())
            .then_with(|| left.1.raw().cmp(&right.1.raw()))
    });
    let final_agents = bindings
        .into_iter()
        .enumerate()
        .map(|(slot, (world_entity_id, organism_id))| {
            Ok(CuratedFounderAgentInput {
                world_entity_id,
                organism_id: Some(organism_id),
                final_population_slot: u32::try_from(slot)
                    .map_err(|_| LineageResetMappingError::PopulationOverflow)?,
                legacy_genome_id: None,
            })
        })
        .collect::<Result<Vec<_>, LineageResetMappingError>>()?;
    Ok(LiveAgentResetIntent { final_agents })
}

fn reset_result_is_retryable(result: &CuratedFounderResetDispatchResult) -> bool {
    matches!(
        result,
        CuratedFounderResetDispatchResult::Conflict {
            retryable: true,
            ..
        } | CuratedFounderResetDispatchResult::Unknown {
            retryable: true,
            ..
        }
    )
}

fn retry_command_if_available(
    result: &CuratedFounderResetDispatchResult,
) -> Option<ProductionCuratedFounderResetCommand> {
    reset_result_is_retryable(result).then_some(ProductionCuratedFounderResetCommand::Retry)
}

fn curated_founder_reset_status(result: &CuratedFounderResetDispatchResult) -> String {
    match result {
        CuratedFounderResetDispatchResult::Idle => "Curated reset: idle".to_string(),
        CuratedFounderResetDispatchResult::PreCommitRejected { rejection } => format!(
            "Curated reset rejected before durable publication: {rejection:?}; live reset not claimed"
        ),
        CuratedFounderResetDispatchResult::Published {
            status,
            save_state,
            gpu_residency,
            ..
        } => format!(
            "Durable publication verified ({status:?}; save {save_state:?}); GPU residency {}; live reset not claimed",
            gpu_residency_label(*gpu_residency)
        ),
        CuratedFounderResetDispatchResult::Conflict {
            expected_save_digest,
            actual_save_digest,
            proposed_save_digest,
            retryable,
            gpu_residency,
            ..
        } => format!(
            "Durable publication conflict (expected {expected_save_digest}, actual {actual_save_digest}, proposed {proposed_save_digest}); GPU residency {}; {}",
            gpu_residency_label(*gpu_residency),
            retry_label(*retryable)
        ),
        CuratedFounderResetDispatchResult::Unknown {
            cause,
            proposed_save_digest,
            retryable,
            gpu_residency,
            ..
        } => format!(
            "Durable publication state unknown ({cause}; proposed {proposed_save_digest}); GPU residency {}; {}",
            gpu_residency_label(*gpu_residency),
            retry_label(*retryable)
        ),
    }
}

const fn gpu_residency_label(state: CuratedFounderGpuResidencyState) -> &'static str {
    match state {
        CuratedFounderGpuResidencyState::NotStarted => "Not started",
        CuratedFounderGpuResidencyState::Pending => "Pending",
        CuratedFounderGpuResidencyState::Committed => "Committed",
        CuratedFounderGpuResidencyState::Unknown => "Unknown",
    }
}

const fn retry_label(retryable: bool) -> &'static str {
    if retryable {
        "Retry [T] available"
    } else {
        "Retry unavailable"
    }
}

fn lineage_mapping_rejection_status(error: &LineageResetMappingError) -> String {
    format!(
        "Archive selection cannot construct a live reset ({error:?}); use V for current live Agents"
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
pub(crate) fn handle_production_conversation_lineage_input(
    keyboard: Res<ButtonInput<KeyCode>>,
    mut key_messages: MessageReader<KeyboardInput>,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    follow: Option<Res<Fvr04ProductionCreatureFollowResource>>,
    creatures: Res<Fvr04ProductionCreatureSceneResource>,
    ux: Res<Fvr05ProductionUxStateResource>,
    menu: Option<Res<crate::production_voxel_renderer::menu::MenuState>>,
    dock: Option<Res<crate::production_voxel_renderer::care_dock::State>>,
    reset_result: Res<ProductionCuratedFounderResetResultResource>,
    mut reset_commands: MessageWriter<ProductionCuratedFounderResetCommand>,
    mut runtime: NonSendMut<ProductionGpuBrainRuntimeResource>,
    mut speech_worker: NonSendMut<ProductionSpeechTranslationWorker>,
    mut composer_input: ResMut<composer::InputState>,
    mut state: ResMut<ProductionConversationLineageUiState>,
) {
    let follow_target = follow.as_ref().and_then(|f| f.target_stable_id);
    let pointer = composer_input.pending.take();
    if crate::production_voxel_renderer::menu::captures_input(menu) {
        key_messages.clear();
        return;
    }
    if dock.as_ref().is_some_and(|dock| dock.speech_opened) {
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
        );
        key_messages.clear();
        return;
    }
    if state.developer_overlay != ux.debug_mode {
        state.developer_overlay = ux.debug_mode;
    }
    if !state.input_open && state.input_capture_held {
        key_messages.clear();
        return;
    }
    if !state.input_open && !state.lineage_open && keyboard.get_just_pressed().next().is_none() {
        key_messages.clear();
        return;
    }
    if state.lineage_open {
        key_messages.clear();
        if keyboard.get_just_pressed().next().is_none() {
            return;
        }
        handle_lineage_input(
            &keyboard,
            &selection,
            follow_target,
            &creatures,
            &mut runtime.runtime,
            &mut state,
            &reset_result,
            &mut reset_commands,
        );
        return;
    }
    if !state.input_open {
        if speech_enter_just_pressed(&keyboard) {
            state.open_player_speech_input();
            // Only raw text after this frame's opening Enter belongs to the composer.
            append_player_speech_key_text(&mut state.input, key_messages.read(), true);
        } else if keyboard.just_pressed(KeyCode::KeyY) {
            state.ensure_lineage_loaded();
            state.lineage_open = true;
            state.input_open = false;
            state.status = "Lineage Library opened".to_string();
        } else {
            handle_speech_setting_keys(&keyboard, &mut state);
        }
        key_messages.clear();
        return;
    }

    if edit_player_speech_input(&mut state, &keyboard, key_messages.read(), pointer) {
        if let Err(error) = send_player_speech(
            &selection,
            follow_target,
            &creatures,
            &mut runtime.runtime,
            &mut speech_worker,
            &mut state,
        ) {
            state.input_cue = SpeechInputCue::Failed;
            state.status = format!("Player speech failed: {error}");
        }
    }
}

/// Resolve one open speech-composer batch before the runtime dispatch boundary.
/// Pointer/AccessKit collection precedes the separately ordered keyboard stream;
/// a captured Send freezes the collected draft and drains those raw key copies.
/// Cancel/Escape wins even over Send. Blank Send also drains, without dispatch.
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
    if control == Some(composer::Control::Send) {
        messages.for_each(drop);
        return !state.input.trim().is_empty();
    }
    composer::apply_controls(state, keyboard, control);
    let previous_input = state.input.clone();
    let mut backspace_pressed = false;
    let submit_enter = append_player_speech_key_text(
        &mut state.input,
        messages.inspect(|message| {
            backspace_pressed |=
                message.state == ButtonState::Pressed && message.key_code == KeyCode::Backspace;
        }),
        false,
    );
    if state.input != previous_input || backspace_pressed {
        state.input_help_open = false;
        state.input_error = None;
    }
    submit_enter && speech_enter_just_pressed(keyboard) && !state.input.trim().is_empty()
}

fn is_enter_key(key: KeyCode) -> bool {
    matches!(key, KeyCode::Enter | KeyCode::NumpadEnter)
}

fn speech_enter_just_pressed(keyboard: &ButtonInput<KeyCode>) -> bool {
    keyboard.get_just_pressed().copied().any(is_enter_key)
}

// KeyboardInput retains order; ButtonInput's per-frame edge set does not.
// Consume the entire opening frame so pre-Enter shortcuts cannot leak into typing.
// Text and Backspace edits follow raw order, including repeated Backspace.
// Only a fresh raw Enter in an already-open composer requests submission.
// Freeze the submitted draft at that boundary, while draining the rest of the
// batch so later edits cannot change this utterance or replay into another one.
fn append_player_speech_key_text<'a>(
    input: &mut String,
    messages: impl Iterator<Item = &'a KeyboardInput>,
    opened_this_frame: bool,
) -> bool {
    let mut after_opening_enter = !opened_this_frame;
    let mut submit_enter = false;
    for message in messages {
        if message.state != ButtonState::Pressed || submit_enter {
            continue;
        }
        if !after_opening_enter {
            after_opening_enter = is_enter_key(message.key_code) && !message.repeat;
            continue;
        }
        if message.key_code == KeyCode::Backspace {
            input.pop();
            continue;
        }
        if !opened_this_frame && is_enter_key(message.key_code) && !message.repeat {
            submit_enter = true;
            continue;
        }
        if let Some(text) = &message.text {
            for character in text.chars().filter(|character| !character.is_control()) {
                if input.chars().count() < MAX_TYPED_CHARS {
                    input.push(character);
                }
            }
        }
    }
    submit_enter
}

#[cfg(test)]
#[path = "production_conversation_lineage_ui/speech_input_tests.rs"]
mod speech_input_tests;

#[cfg(test)]
#[path = "production_conversation_lineage_ui/speech_worker_tests.rs"]
mod speech_worker_tests;

#[cfg(test)]
#[path = "production_conversation_lineage_ui/speech_completion_state_tests.rs"]
mod speech_completion_state_tests;

fn handle_speech_setting_keys(
    keyboard: &ButtonInput<KeyCode>,
    state: &mut ProductionConversationLineageUiState,
) {
    if keyboard.just_pressed(KeyCode::F6) {
        state.muted = !state.muted;
    }
    if keyboard.just_pressed(KeyCode::F7) {
        state.narration = state.narration.next();
    }
    if keyboard.just_pressed(KeyCode::F8) {
        state.rendered_translation_visible = !state.rendered_translation_visible;
    }
    if state.developer_overlay && keyboard.just_pressed(KeyCode::F10) {
        state.raw_tokens_visible = !state.raw_tokens_visible;
    }
    if state.developer_overlay && keyboard.just_pressed(KeyCode::F11) {
        state.slm_off = !state.slm_off;
    }
}

fn send_player_speech(
    selection: &Fvr03ProductionVoxelSelectionResource,
    follow_target: Option<WorldEntityId>,
    creatures: &Fvr04ProductionCreatureSceneResource,
    runtime: &mut crate::GpuLiveBrainRuntime,
    speech_worker: &mut ProductionSpeechTranslationWorker,
    state: &mut ProductionConversationLineageUiState,
) -> Result<(), GameAppShellError> {
    let text = state.input.trim().to_string();
    let explicit_addressee = match named_addressee(&text, runtime.world()) {
        Ok(addressee) => addressee,
        Err(message) => {
            state.input_cue = SpeechInputCue::Failed;
            state.input_error = Some(message);
            state.status = message.into();
            return Ok(());
        }
    };
    let selected_addressee = state
        .address_selected
        .then(|| resolve_live_selected_organism(selection, follow_target, creatures))
        .flatten();
    let addressee = explicit_addressee.or(selected_addressee);
    let effective_selection =
        resolve_live_speech_selection(selection, follow_target, runtime.world());
    let source_position = match player_speech_position(&effective_selection, runtime.world()) {
        Ok(position) => position,
        Err(message) => {
            state.input_cue = SpeechInputCue::Failed;
            state.status = format!("Speech failed: {message}");
            return Ok(());
        }
    };
    let request = SpeechTranslationRequest::try_new(
        UtteranceId::new(1)?,
        addressee,
        SpeechTranslationInput::PlayerText { text: text.clone() },
        state.bindings.clone(),
    )?;
    if !state.slm_off {
        let context = SpeechTranslationJobContext::Player {
            addressee,
            source_position,
            runtime_identity: SpeechRuntimeIdentity::capture(runtime)?,
        };
        match speech_worker.start(&request, context) {
            Ok(true) => {
                state.accept_player_speech_translation();
            }
            Ok(false) => {
                state.input_cue = SpeechInputCue::Failed;
                state.status = "Local SLM translation is busy; speech was not emitted".to_string();
            }
            Err(error) => {
                let receipt = translate_speech_unaided(&request)?;
                return complete_player_speech(
                    runtime,
                    state,
                    addressee,
                    source_position,
                    receipt,
                    PlayerSpeechCompletionOrigin::Inline,
                    Some(format!(
                        "Local SLM worker failed to start ({error}); used bounded unaided translation"
                    )),
                );
            }
        }
        return Ok(());
    }
    let receipt = translate_speech_unaided(&request)?;
    complete_player_speech(
        runtime,
        state,
        addressee,
        source_position,
        receipt,
        PlayerSpeechCompletionOrigin::Inline,
        None,
    )
}

fn player_speech_position(
    selection: &Fvr03ProductionVoxelSelectionResource,
    world: &HeadlessWorld,
) -> Result<Vec3f, &'static str> {
    let selected = selection
        .selected
        .ok_or("Select a creature, object, or ground tile to place the Hand before speaking.")?;
    if matches!(
        selected.kind,
        StableVoxelRefKind::Creature | StableVoxelRefKind::Resource | StableVoxelRefKind::Hazard
    ) {
        // Selection follows this entity, even when its cached tile is stale.
        return selected
            .stable_id
            .and_then(|id| world.entity(id))
            .filter(|object| !object.consumed)
            .map(|object| object.position)
            .ok_or("The selected object is no longer present. Select another place for the Hand.");
    }
    let tile = selected
        .tile
        .filter(|_| selected.kind == StableVoxelRefKind::Tile)
        .ok_or("Select a ground tile or object to place the Hand before speaking.")?;
    let x = tile.x as f32 + 0.5;
    let z = tile.z as f32 + 0.5;
    match world.terrain() {
        Some(terrain) => terrain
            .surface()
            .height(x, z)
            .map(|height| Vec3f::new(x, height, z))
            .ok_or("The selected tile is outside the terrain. Select a place inside the habitat."),
        // Legacy flat worlds use X/Y ground coordinates and Z for height.
        None => Ok(Vec3f::new(x, z, 0.0)),
    }
}

fn complete_player_speech(
    runtime: &mut crate::GpuLiveBrainRuntime,
    state: &mut ProductionConversationLineageUiState,
    addressee: Option<OrganismId>,
    source_position: Vec3f,
    mut receipt: SpeechTranslationReceipt,
    origin: PlayerSpeechCompletionOrigin,
    translation_warning: Option<String>,
) -> Result<(), GameAppShellError> {
    let audible =
        runtime.emit_player_tokens(addressee, source_position, receipt.literal_tokens.clone())?;
    receipt.utterance_id = audible.utterance_id;
    receipt.validate_contract()?;
    for novel in &receipt.novel_tokens {
        if state.bindings.len() >= alife_core::SPEECH_TRANSLATION_MAX_BINDINGS {
            break;
        }
        if !state
            .bindings
            .iter()
            .any(|binding| binding.token == novel.token)
        {
            state
                .bindings
                .push(SurfaceTokenBinding::try_new(&novel.surface, novel.token)?);
        }
    }
    state.last_player_receipt = Some(receipt);
    state.complete_player_speech_input(origin);
    state.status = translation_warning.unwrap_or_else(|| match addressee {
        Some(organism) => format!("Spoke spatially to creature {}", organism.raw()),
        None => "Spoke spatially to every creature in hearing range".to_string(),
    });
    Ok(())
}

fn named_addressee(
    text: &str,
    world: &alife_world::HeadlessWorld,
) -> Result<Option<OrganismId>, &'static str> {
    let normalized = text.trim().to_lowercase();
    let matches = world
        .object_snapshots()
        .into_iter()
        .filter(|object| object.kind == WorldObjectKind::Agent && !object.consumed)
        .filter_map(|object| {
            let organism = object.organism_id?;
            if world
                .organism_registry()
                .get(organism)
                .is_some_and(|record| {
                    !record.lifecycle().is_alive() || record.world_entity_id() != object.id
                })
            {
                return None;
            }
            let labels = [
                object.label.to_lowercase(),
                format!("creature {}", organism.raw()),
            ];
            labels
                .into_iter()
                .any(|label| {
                    normalized == label
                        || normalized.strip_prefix(&label).is_some_and(|rest| {
                            rest.chars()
                                .next()
                                .is_some_and(|character| matches!(character, ',' | ':' | ' '))
                        })
                })
                .then_some(organism.raw())
        })
        .collect::<BTreeSet<_>>();
    match matches.len() {
        0 => Ok(None),
        1 => Ok(matches.into_iter().next().map(OrganismId)),
        _ => Err("Speech failed: that name matches more than one individual. Use a unique name or select one and omit the name."),
    }
}

fn selected_organism(
    selection: &Fvr03ProductionVoxelSelectionResource,
    creatures: &Fvr04ProductionCreatureSceneResource,
) -> Option<OrganismId> {
    let selected = selection.selected?;
    if selected.kind != StableVoxelRefKind::Creature {
        return None;
    }
    creatures
        .sample_for_stable_id(selected.stable_id?)
        .map(|sample| sample.organism_id)
}

/// Resolves the active organism for live speech addressing and Habitat Lab operations,
/// falling back to a hovered creature or the active followed creature when the player has
/// clicked a ground tile or loose food.
fn resolve_live_selected_organism(
    selection: &Fvr03ProductionVoxelSelectionResource,
    follow_target: Option<WorldEntityId>,
    creatures: &Fvr04ProductionCreatureSceneResource,
) -> Option<OrganismId> {
    if let Some(organism) = selected_organism(selection, creatures) {
        return Some(organism);
    }
    if let Some(hovered_id) = selection
        .hovered
        .filter(|h| h.kind == StableVoxelRefKind::Creature)
        .and_then(|h| h.stable_id)
    {
        if let Some(sample) = creatures.sample_for_stable_id(hovered_id) {
            return Some(sample.organism_id);
        }
    }
    follow_target
        .and_then(|id| creatures.sample_for_stable_id(id))
        .map(|sample| sample.organism_id)
}

/// Resolves the effective Hand speech origin for live player utterances so speaking works:
/// - when `selection.selected` is valid,
/// - when hovering a creature, object, or terrain tile without a prior click,
/// - or from the active followed creature when `selection.selected` is empty or points to a
///   piece of food that was just eaten.
fn resolve_live_speech_selection(
    selection: &Fvr03ProductionVoxelSelectionResource,
    follow_target: Option<WorldEntityId>,
    world: &HeadlessWorld,
) -> Fvr03ProductionVoxelSelectionResource {
    if player_speech_position(selection, world).is_ok() {
        return selection.clone();
    }
    if let Some(hovered) = selection.hovered {
        let candidate = Fvr03ProductionVoxelSelectionResource {
            hovered: selection.hovered,
            selected: Some(hovered),
        };
        if player_speech_position(&candidate, world).is_ok() {
            return candidate;
        }
    }
    if let Some(follow_id) = follow_target.filter(|id| id.0 != 0) {
        let candidate = Fvr03ProductionVoxelSelectionResource {
            hovered: selection.hovered,
            selected: Some(StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: Some(follow_id),
                chunk: VoxelChunkCoord::new(0, 0),
                tile: None,
            }),
        };
        if player_speech_position(&candidate, world).is_ok() {
            return candidate;
        }
    }
    selection.clone()
}

fn refresh_creature_speech_receipt(
    runtime: NonSend<ProductionGpuBrainRuntimeResource>,
    frame: Res<LiveBrainPresentationFrameResource>,
    mut speech_worker: NonSendMut<ProductionSpeechTranslationWorker>,
    mut state: ResMut<ProductionConversationLineageUiState>,
) {
    if !frame.is_changed() {
        return;
    }
    let Some(utterance) = runtime
        .runtime
        .active_utterances()
        .into_iter()
        .filter(|utterance| utterance.source_kind == UtteranceSourceKind::Creature)
        .max_by_key(|utterance| utterance.utterance_id.raw())
    else {
        if state.creature_utterance_active {
            state.creature_utterance_active = false;
        }
        return;
    };
    if !state.creature_utterance_active {
        state.creature_utterance_active = true;
    }
    if state.last_creature_utterance_id == Some(utterance.utterance_id) {
        return;
    }
    let request = SpeechTranslationRequest::try_new(
        utterance.utterance_id,
        utterance.addressee,
        SpeechTranslationInput::CreatureTokens {
            tokens: utterance.tokens.clone(),
        },
        state.bindings.clone(),
    );
    let request = match request {
        Ok(request) => request,
        Err(error) => {
            state.status = format!("Creature speech translation failed: {error}");
            return;
        }
    };
    if !state.slm_off {
        let key = SpeechTranslationJobKey::Creature(utterance.utterance_id);
        if speech_worker.active_key() == Some(key) {
            return;
        }
        let context = SpeechTranslationJobContext::Creature {
            utterance_id: utterance.utterance_id,
            speaker_id: utterance.speaker_id,
            runtime_identity: match SpeechRuntimeIdentity::capture(&runtime.runtime) {
                Ok(identity) => identity,
                Err(error) => {
                    state.status = format!("Creature speech authority unavailable: {error}");
                    return;
                }
            },
        };
        match speech_worker.start(&request, context) {
            Ok(true) => {
                state.status = "Translating creature speech".to_string();
            }
            Ok(false) => {}
            Err(error) => match translate_speech_unaided(&request) {
                Ok(receipt) => {
                    state.last_creature_utterance_id = Some(utterance.utterance_id);
                    state.last_creature_speaker = utterance.speaker_id;
                    state.last_creature_receipt = Some(receipt);
                    state.status = format!(
                        "Creature SLM worker failed to start ({error}); used bounded unaided translation"
                    );
                }
                Err(fallback) => {
                    state.status = format!(
                        "Creature SLM translation could not start ({error}); bounded fallback failed: {fallback}"
                    );
                }
            },
        }
        return;
    }
    match translate_speech_unaided(&request) {
        Ok(receipt) => {
            state.last_creature_utterance_id = Some(utterance.utterance_id);
            state.last_creature_speaker = utterance.speaker_id;
            state.last_creature_receipt = Some(receipt);
        }
        Err(error) => state.status = format!("Creature speech translation failed: {error}"),
    }
}

fn poll_speech_translation_worker(
    mut runtime: NonSendMut<ProductionGpuBrainRuntimeResource>,
    mut speech_worker: NonSendMut<ProductionSpeechTranslationWorker>,
    mut state: ResMut<ProductionConversationLineageUiState>,
) {
    let Some(completion) = speech_worker.poll() else {
        return;
    };
    let SpeechTranslationJobCompletion { context, result } = completion;
    if !context.runtime_identity().still_matches(&runtime.runtime) {
        if matches!(context, SpeechTranslationJobContext::Player { .. }) {
            state.input_cue = SpeechInputCue::Unavailable;
        }
        state.status = "Discarded stale speech translation after runtime replacement".to_string();
        return;
    }
    match (context, result) {
        (
            SpeechTranslationJobContext::Player {
                addressee,
                source_position,
                ..
            },
            Ok((receipt, warning)),
        ) => {
            if let Err(error) = complete_player_speech(
                &mut runtime.runtime,
                &mut state,
                addressee,
                source_position,
                receipt,
                PlayerSpeechCompletionOrigin::Worker,
                warning,
            ) {
                state.input_cue = SpeechInputCue::Failed;
                state.status = format!("Player speech failed after translation: {error}");
            }
        }
        (
            SpeechTranslationJobContext::Creature {
                utterance_id,
                speaker_id,
                ..
            },
            Ok((receipt, warning)),
        ) => {
            if !runtime
                .runtime
                .active_utterances()
                .iter()
                .any(|utterance| utterance.utterance_id == utterance_id)
            {
                state.creature_utterance_active = false;
                state.status = "Discarded expired creature speech translation".to_string();
                return;
            }
            state.last_creature_utterance_id = Some(utterance_id);
            state.last_creature_speaker = speaker_id;
            state.last_creature_receipt = Some(receipt);
            state.status = warning.unwrap_or_else(|| "Creature speech translated".to_string());
        }
        (SpeechTranslationJobContext::Player { .. }, Err(error)) => {
            state.input_cue = SpeechInputCue::Failed;
            state.status =
                format!("Player SLM translation failed; speech was not emitted: {error}");
        }
        (SpeechTranslationJobContext::Creature { .. }, Err(error)) => {
            state.status = format!("Creature SLM translation failed: {error}");
        }
    }
}

fn translate_speech_unaided(
    request: &SpeechTranslationRequest,
) -> Result<SpeechTranslationReceipt, alife_core::ScaffoldContractError> {
    let translator =
        BoundedSpeechTranslator::new("alife-bounded-unaided-v1", TranslationAssistance::Disabled)?;
    translator.translate(request)
}

fn translate_speech_assisted_with_fallback(
    request: &SpeechTranslationRequest,
) -> Result<(SpeechTranslationReceipt, Option<String>), String> {
    let config = LlamaCppSpeechTranslationConfig {
        timeout_ms: SLM_TRANSLATION_TIMEOUT_MS,
        ..Default::default()
    };
    let assisted = LlamaCppSpeechTranslator::new(config)
        .map_err(|error| format!("invalid local SLM configuration: {error:?}"))
        .and_then(|translator| translator.translate(request));
    match assisted {
        Ok(receipt) => Ok((receipt, None)),
        Err(error) => {
            let receipt = translate_speech_unaided(request)
                .map_err(|fallback| format!("{error}; bounded fallback failed: {fallback:?}"))?;
            Ok((
                receipt,
                Some(format!(
                    "Local SLM failed ({error}); used bounded unaided translation"
                )),
            ))
        }
    }
}

fn handle_lineage_input(
    keyboard: &ButtonInput<KeyCode>,
    selection: &Fvr03ProductionVoxelSelectionResource,
    follow_target: Option<WorldEntityId>,
    creatures: &Fvr04ProductionCreatureSceneResource,
    runtime: &mut crate::GpuLiveBrainRuntime,
    state: &mut ProductionConversationLineageUiState,
    reset_result: &ProductionCuratedFounderResetResultResource,
    reset_commands: &mut MessageWriter<ProductionCuratedFounderResetCommand>,
) {
    if keyboard.just_pressed(KeyCode::Escape) || keyboard.just_pressed(KeyCode::KeyY) {
        state.lineage_open = false;
        state.status = "Lineage Library closed".to_string();
        return;
    }
    handle_habitat_lab_input(
        keyboard,
        selection,
        follow_target,
        creatures,
        runtime,
        state,
    );
    if keyboard.just_pressed(KeyCode::KeyS) {
        state.cycle_source_filter();
    }
    if keyboard.just_pressed(KeyCode::Tab) || keyboard.just_pressed(KeyCode::KeyD) {
        state.lineage_data_filter = state.lineage_data_filter.next();
        state.lineage_cursor = 0;
    }
    if keyboard.just_pressed(KeyCode::KeyO) {
        state.lineage_sort = state.lineage_sort.next();
        state.lineage_cursor = 0;
    }
    let count = state.filtered_indices().len();
    if keyboard.just_pressed(KeyCode::ArrowDown) && count != 0 {
        state.lineage_cursor = (state.lineage_cursor + 1) % count;
    }
    if keyboard.just_pressed(KeyCode::ArrowUp) && count != 0 {
        state.lineage_cursor = state.lineage_cursor.checked_sub(1).unwrap_or(count - 1);
    }
    if keyboard.just_pressed(KeyCode::KeyA) {
        if let Some((digest, display_abi)) = state
            .current_row()
            .map(|row| (row.digest, row.genome_display_abi))
        {
            if !display_abi.runtime_admissible() {
                state.status = format!(
                    "{} cannot be added to a live founder cohort",
                    display_abi.label()
                );
            } else {
                match add_founder_selection(
                    &mut state.cohort,
                    FounderSelection {
                        source_manifest_digest: digest,
                        mode: FounderMode::GeneticFounder,
                    },
                ) {
                    Ok(()) => {
                        state.status = format!(
                            "Added creature to founder cohort ({}/{MAX_COHORT_SIZE})",
                            state.cohort.len()
                        )
                    }
                    Err(CohortEditError::Duplicate) => {
                        state.status = "Founder cohort rejected duplicate creature".to_string()
                    }
                    Err(CohortEditError::Full) => {
                        state.status = "Founder cohort is already at 16 creatures".to_string()
                    }
                }
            }
        }
    }
    if keyboard.just_pressed(KeyCode::KeyX) {
        state.cohort.pop();
    }
    if keyboard.just_pressed(KeyCode::KeyR) {
        match load_lineage_rows(&state.lineage_root) {
            Ok(rows) => {
                state.lineage_rows = rows;
                state.lineage_loaded = true;
                state.lineage_cursor = 0;
                state.status = "Lineage Library refreshed".to_string();
            }
            Err(error) => state.status = format!("Lineage refresh failed: {error}"),
        }
    }
    if keyboard.just_pressed(KeyCode::KeyT) {
        if let Some(command) = retry_command_if_available(&reset_result.outcome) {
            reset_commands.write(command);
            state.status =
                "Curated reset retry submitted; durable result remains authoritative".to_string();
        } else {
            state.status =
                "Retry is unavailable until the typed result marks it retryable".to_string();
        }
        return;
    }
    if keyboard.just_pressed(KeyCode::KeyV) {
        let world = runtime.world_snapshot();
        match runtime_save_authority(runtime, &world).and_then(|_| map_current_live_command(&world))
        {
            Ok(intent) => {
                reset_commands.write(intent);
                state.status =
                    "Current live-Agent reset submitted; durable publication and GPU residency are pending"
                        .to_string();
            }
            Err(error) => state.status = lineage_mapping_rejection_status(&error),
        }
        return;
    }
    if keyboard.just_pressed(KeyCode::Enter) {
        if founder_cohort_ready(&state.cohort) {
            let world = runtime.world_snapshot();
            match runtime_save_authority(runtime, &world).and_then(|authority| {
                map_lineage_enter_command(
                    &state.lineage_root,
                    &state.cohort,
                    &world,
                    &authority.save_id,
                    authority.deterministic_seed,
                    authority.sensor_profile,
                )
            }) {
                Ok(command) => {
                    reset_commands.write(command);
                    state.status =
                        "Lineage selection mapped to current live Agents; durable publication and GPU residency are pending"
                            .to_string();
                }
                Err(error) => state.status = lineage_mapping_rejection_status(&error),
            }
        } else {
            state.status = format!(
                "Founder cohort needs {MIN_COHORT_SIZE}-{MAX_COHORT_SIZE} distinct creatures"
            );
        }
    }
}

fn handle_habitat_lab_input(
    keyboard: &ButtonInput<KeyCode>,
    selection: &Fvr03ProductionVoxelSelectionResource,
    follow_target: Option<WorldEntityId>,
    creatures: &Fvr04ProductionCreatureSceneResource,
    runtime: &mut crate::GpuLiveBrainRuntime,
    state: &mut ProductionConversationLineageUiState,
) {
    let Some(organism_id) = resolve_live_selected_organism(selection, follow_target, creatures)
    else {
        if keyboard.just_pressed(KeyCode::KeyH)
            || keyboard.just_pressed(KeyCode::KeyP)
            || habitat_number_pressed(keyboard)
        {
            state.status =
                "Rejected: select a live world creature for habitat operations".to_string();
        }
        return;
    };
    let snapshot = runtime.world_snapshot();
    let authority = snapshot.habitat_authority();
    let Some(membership) = authority.membership(organism_id) else {
        state.habitat_focus_id = None;
        if habitat_number_pressed(keyboard) {
            state.status = format!(
                "Rejected: missing habitat membership for creature {}",
                organism_id.raw()
            );
        }
        return;
    };
    if state
        .habitat_focus_id
        .is_none_or(|focus_id| authority.habitat(focus_id).is_none())
    {
        state.habitat_focus_id = Some(membership.habitat_id);
        state.habitat_partner_id = None;
    }

    if keyboard.just_pressed(KeyCode::KeyH) {
        let habitats = authority.habitats();
        let current = state.habitat_focus_id.unwrap_or(membership.habitat_id);
        let next_index = habitats
            .iter()
            .position(|habitat| habitat.id == current)
            .map_or(0, |index| (index + 1) % habitats.len());
        state.habitat_focus_id = habitats.get(next_index).map(|habitat| habitat.id);
        state.habitat_partner_id = None;
        if let Some(focus) = habitats.get(next_index) {
            state.status = format!("Habitat focus: {} / {:?}", focus.label, focus.mode);
        }
    }

    let focus_id = state.habitat_focus_id.unwrap_or(membership.habitat_id);
    if keyboard.just_pressed(KeyCode::KeyP) {
        let candidates = authority
            .memberships()
            .iter()
            .filter(|candidate| {
                candidate.habitat_id == focus_id && candidate.organism_id != organism_id
            })
            .map(|candidate| candidate.organism_id)
            .collect::<Vec<_>>();
        state.habitat_partner_id = if candidates.is_empty() {
            None
        } else {
            let next_index = state
                .habitat_partner_id
                .and_then(|current| {
                    candidates
                        .iter()
                        .position(|candidate| *candidate == current)
                })
                .map_or(0, |index| (index + 1) % candidates.len());
            candidates.get(next_index).copied()
        };
        state.status = state.habitat_partner_id.map_or_else(
            || "No eligible breeding partner in the focused habitat".to_string(),
            |partner| format!("Breeding partner: creature {}", partner.raw()),
        );
    }

    let Some(focus) = authority.habitat(focus_id) else {
        return;
    };
    let command = match habitat_command_for_input(keyboard, focus.mode) {
        Ok(Some(command)) => command,
        Ok(None) => return,
        Err(error) => {
            state.status = format!("Rejected: {error}");
            return;
        }
    };

    let mut working = snapshot;
    let result = apply_habitat_lab_command(
        &mut working,
        organism_id,
        focus_id,
        state.habitat_partner_id,
        command,
    );
    match result {
        Ok(HabitatLabOutcome::Breeding(receipt)) => {
            state.status = match runtime.execute_managed_breed(receipt) {
                Ok(child_id) => format!(
                    "Managed breeding executed: newborn creature {} admitted to live GPU and lineage archive",
                    child_id.raw()
                ),
                Err(error) => format!("Rejected: {error}"),
            };
        }
        Ok(HabitatLabOutcome::Authorized(receipt))
            if receipt.operation == HabitatOperation::StructuredEducation =>
        {
            state.status = match runtime.execute_structured_education(receipt) {
                Ok(summaries) => summaries
                    .iter()
                    .find(|summary| summary.organism_id == organism_id)
                    .map_or_else(
                        || "Structured education executed on the live GPU runtime".to_string(),
                        |summary| {
                            format!(
                                "Structured education executed for learner {} on live GPU tick {} -> {}; sealed experience patch",
                                organism_id.raw(),
                                summary.tick_before.raw(),
                                summary.tick_after.raw()
                            )
                        },
                    ),
                Err(error) => format!("Rejected: {error}"),
            };
        }
        Ok(outcome) => {
            state.status = habitat_operation_status(&Ok(outcome));
            if let Err(error) =
                runtime.replace_habitat_authority(working.habitat_authority().clone())
            {
                state.status = format!("Rejected: {error}");
            }
        }
        Err(error) => state.status = format!("Rejected: {error}"),
    }
}

fn habitat_number_pressed(keyboard: &ButtonInput<KeyCode>) -> bool {
    [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
    ]
    .into_iter()
    .any(|key| keyboard.just_pressed(key))
}

fn habitat_command_for_input(
    keyboard: &ButtonInput<KeyCode>,
    mode: HabitatMode,
) -> Result<Option<HabitatLabCommand>, HabitatAuthorityError> {
    let command = match mode {
        HabitatMode::Wild if habitat_number_pressed(keyboard) => {
            return Err(HabitatAuthorityError::MalformedOperation(
                "player habitat operations are unavailable in Wild mode",
            ));
        }
        HabitatMode::Wild => None,
        HabitatMode::Reserve if keyboard.just_pressed(KeyCode::Digit1) => {
            Some(HabitatLabCommand::Tag)
        }
        HabitatMode::Reserve if keyboard.just_pressed(KeyCode::Digit2) => {
            Some(HabitatLabCommand::Capture)
        }
        HabitatMode::Reserve if keyboard.just_pressed(KeyCode::Digit3) => {
            Some(HabitatLabCommand::Test)
        }
        HabitatMode::Reserve if keyboard.just_pressed(KeyCode::Digit4) => {
            Some(HabitatLabCommand::Reintroduce)
        }
        HabitatMode::Managed if keyboard.just_pressed(KeyCode::Digit1) => {
            Some(HabitatLabCommand::MembershipControl)
        }
        HabitatMode::Managed if keyboard.just_pressed(KeyCode::Digit2) => {
            Some(HabitatLabCommand::Test)
        }
        HabitatMode::Managed if keyboard.just_pressed(KeyCode::Digit3) => {
            Some(HabitatLabCommand::StructuredEducation)
        }
        HabitatMode::Managed if keyboard.just_pressed(KeyCode::Digit4) => {
            Some(HabitatLabCommand::ExplicitBreed)
        }
        HabitatMode::School if keyboard.just_pressed(KeyCode::Digit1) => {
            Some(HabitatLabCommand::MembershipControl)
        }
        HabitatMode::School if keyboard.just_pressed(KeyCode::Digit2) => {
            Some(HabitatLabCommand::StructuredEducation)
        }
        _ => None,
    };
    Ok(command)
}

pub(crate) fn speech_entry_text(state: &ProductionConversationLineageUiState) -> String {
    match state
        .naming
        .as_ref()
        .and_then(|draft| draft.error)
        .or(state.input_error)
    {
        Some(error) => format!("{}|\n{error}", state.input),
        None => format!("{}|", state.input),
    }
}
pub(crate) fn speech_composer_height(
    world: &bevy::prelude::World,
    size: bevy::prelude::Vec2,
) -> Option<f32> {
    composer::composer_height(world, size)
}

pub(crate) fn speech_composer_bottom(
    world: &bevy::prelude::World,
    size: bevy::prelude::Vec2,
) -> f32 {
    let dock_height = crate::production_voxel_renderer::care_dock::dock_size(size).y;
    if world
        .get_resource::<Fvr05ProductionUxStateResource>()
        .is_some_and(|u| u.last_error.is_some())
    {
        dock_height + 36.0
    } else {
        dock_height + 20.0
    }
}
/// Keep controls fixed while the clipped draft follows its end caret.
pub(crate) fn adapt_speech_composer(world: &mut bevy::prelude::World) {
    composer::adapt(world);
}

const fn creature_speech_frequency_allows(
    narration: NarrationDisplayFrequency,
    utterance_id: UtteranceId,
    speaker_is_focused: bool,
) -> bool {
    match narration {
        NarrationDisplayFrequency::Off => false,
        _ if speaker_is_focused => true,
        NarrationDisplayFrequency::Sparse => utterance_id.raw() % 4 == 0,
        NarrationDisplayFrequency::Normal => utterance_id.raw() % 2 == 0,
        NarrationDisplayFrequency::Frequent => true,
    }
}

fn resolve_live_speaker_position(
    stable_id: WorldEntityId,
    entity_map: Option<&crate::BevyEntityMap>,
    roots: &bevy::prelude::Query<
        (
            &crate::production_voxel_renderer::ProductionCreatureAssemblyRoot,
            &Transform,
        ),
        bevy::prelude::Without<ProductionCreatureSpeechBubble>,
    >,
    fallback_position: Option<bevy::prelude::Vec3>,
) -> Option<bevy::prelude::Vec3> {
    if let Some(position) = entity_map
        .and_then(|map| map.bevy_entity(stable_id))
        .and_then(|entity| roots.get(entity).ok())
        .filter(|(root, _)| root.stable_id == stable_id)
        .map(|(_, transform)| transform.translation)
        .or_else(|| {
            roots
                .iter()
                .find(|(root, _)| root.stable_id == stable_id)
                .map(|(_, transform)| transform.translation)
        })
    {
        return Some(position);
    }
    fallback_position
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_production_conversation_lineage_ui(
    state: Res<ProductionConversationLineageUiState>,
    scene: Res<Fvr03ProductionVoxelSceneResource>,
    creatures: Res<Fvr04ProductionCreatureSceneResource>,
    selection: Option<Res<Fvr03ProductionVoxelSelectionResource>>,
    follow: Option<Res<Fvr04ProductionCreatureFollowResource>>,
    entity_map: Option<Res<crate::BevyEntityMap>>,
    roots: bevy::prelude::Query<
        (
            &crate::production_voxel_renderer::ProductionCreatureAssemblyRoot,
            &Transform,
        ),
        bevy::prelude::Without<ProductionCreatureSpeechBubble>,
    >,
    mut panels: ParamSet<(
        bevy::prelude::Query<(&mut Text, &mut Visibility), With<ProductionSpeechEntryPanel>>,
        bevy::prelude::Query<(&mut Text, &mut Visibility), With<ProductionSpeechControlsPanel>>,
        bevy::prelude::Query<(&mut Text, &mut Visibility), With<ProductionSpeechDeveloperPanel>>,
        bevy::prelude::Query<
            (&mut Text2d, &mut Transform, &mut Visibility),
            With<ProductionCreatureSpeechBubble>,
        >,
    )>,
) {
    if !state.is_changed() && !state.creature_utterance_active {
        return;
    }
    if state.is_changed() {
        for (mut text, mut visibility) in &mut panels.p0() {
            let next_visibility = if state.input_open {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
            if *visibility != next_visibility {
                *visibility = next_visibility;
            }
            if !state.input_open {
                continue;
            }
            let next_text = speech_entry_text(&state);
            if text.0 != next_text {
                text.0 = next_text;
            }
        }
        for (mut text, mut visibility) in &mut panels.p1() {
            if !state.developer_overlay {
                if *visibility != Visibility::Hidden {
                    *visibility = Visibility::Hidden;
                }
                continue;
            }
            *visibility = Visibility::Visible;
            let next_text = format!(
                "Enter speak | Y Lineage Library | F6 creature text:{} | F7 narration:{} | F8 rendered text:{} | F10 raw:{} | F11 SLM:{}\n{}",
                if state.muted { "off" } else { "on" },
                state.narration.label(),
                on_off(state.rendered_translation_visible),
                on_off(state.raw_tokens_visible),
                if state.slm_off { "off" } else { "assisted" },
                state.status
            );
            if text.0 != next_text {
                text.0 = next_text;
            }
        }
        for (mut text, mut visibility) in &mut panels.p2() {
            if !state.developer_overlay {
                if *visibility != Visibility::Hidden {
                    *visibility = Visibility::Hidden;
                }
                continue;
            }
            let receipt = state
                .last_creature_receipt
                .as_ref()
                .or(state.last_player_receipt.as_ref());
            let next_text = receipt.map_or_else(
                || "Speech Inspector [DEV ONLY]\nNo utterance receipt".to_string(),
                |receipt| {
                    let raw_tokens = if state.raw_tokens_visible {
                        receipt
                            .literal_tokens
                            .iter()
                            .map(|token| token.raw().to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    } else {
                        "hidden".to_string()
                    };
                    format!(
                        "Speech Inspector [DEV ONLY]\nutterance {} | addressee {}\nraw tokens: {}\nliteral: {}\nrendered: {}\nconfidence {:.2} | SLM-assisted {} | uncertain {}",
                        receipt.utterance_id.raw(),
                        receipt
                            .addressee
                            .map(|id| id.raw().to_string())
                            .unwrap_or_else(|| "broadcast".to_string()),
                        raw_tokens,
                        receipt.literal_text,
                        receipt.rendered_text,
                        receipt.confidence.raw(),
                        receipt.assisted,
                        receipt.uncertain,
                    )
                },
            );
            if text.0 != next_text {
                text.0 = next_text;
            }
            let next_visibility = if receipt.is_some() {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
            if *visibility != next_visibility {
                *visibility = next_visibility;
            }
        }
    }
    let focused_creature_id = selection
        .as_ref()
        .and_then(|s| {
            s.selected
                .filter(|r| r.kind == StableVoxelRefKind::Creature)
                .and_then(|r| r.stable_id)
                .or_else(|| {
                    s.hovered
                        .filter(|r| r.kind == StableVoxelRefKind::Creature)
                        .and_then(|r| r.stable_id)
                })
        })
        .or_else(|| follow.as_ref().and_then(|f| f.target_stable_id));
    for (mut text, mut transform, mut visibility) in &mut panels.p3() {
        let receipt = state.last_creature_receipt.as_ref();
        let stable_id = state.last_creature_speaker.and_then(|speaker| {
            creatures
                .expression_buffer
                .iter()
                .find(|sample| sample.organism_id == speaker)
                .map(|sample| sample.stable_id)
        });
        let speaker_is_focused = stable_id.is_some()
            && focused_creature_id.is_some_and(|focused| Some(focused) == stable_id);
        let show_for_frequency = state.last_creature_utterance_id.is_some_and(|id| {
            creature_speech_frequency_allows(state.narration, id, speaker_is_focused)
        });
        if !creature_speech_visible(
            state.muted,
            state.creature_utterance_active,
            show_for_frequency,
            receipt.is_some(),
            stable_id.is_some(),
        ) {
            if *visibility != Visibility::Hidden {
                *visibility = Visibility::Hidden;
            }
            continue;
        }
        let receipt = receipt.expect("checked above");
        let mut next_text = if state.rendered_translation_visible {
            format!("{}\n{}", receipt.literal_text, receipt.rendered_text)
        } else {
            receipt.literal_text.clone()
        };
        if state.developer_overlay && state.raw_tokens_visible {
            let codebook = LanguageCodebookV1::canonical();
            next_text.push_str(&format!(
                "\n[{}]",
                receipt
                    .literal_tokens
                    .iter()
                    .map(|token| codebook.pronounceable_symbol(*token))
                    .collect::<Vec<_>>()
                    .join(" ")
            ));
        }
        if text.0 != next_text {
            text.0 = next_text;
        }
        let speaker_id = stable_id.expect("checked above");
        if let Some(position) = resolve_live_speaker_position(
            speaker_id,
            entity_map.as_deref(),
            &roots,
            scene.selection_position(speaker_id),
        ) {
            let next_translation = position + bevy::prelude::Vec3::Y * 1.82;
            if transform.translation != next_translation {
                transform.translation = next_translation;
            }
        }
        if *visibility != Visibility::Visible {
            *visibility = Visibility::Visible;
        }
    }
}

const fn creature_speech_visible(
    muted: bool,
    utterance_active: bool,
    frequency_allows: bool,
    receipt_available: bool,
    speaker_visible: bool,
) -> bool {
    !muted && utterance_active && frequency_allows && receipt_available && speaker_visible
}

const fn on_off(enabled: bool) -> &'static str {
    if enabled {
        "on"
    } else {
        "off"
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
fn sync_production_lineage_laboratory_ui(
    state: Res<ProductionConversationLineageUiState>,
    layout: Res<LineageLabLayout>,
    selection: Res<Fvr03ProductionVoxelSelectionResource>,
    follow: Option<Res<Fvr04ProductionCreatureFollowResource>>,
    creatures: Res<Fvr04ProductionCreatureSceneResource>,
    reset_result: Res<ProductionCuratedFounderResetResultResource>,
    runtime: NonSend<ProductionGpuBrainRuntimeResource>,
    mut roots: bevy::prelude::Query<
        &mut Visibility,
        (
            With<ProductionLineageLibraryPanel>,
            bevy::prelude::Without<LineageLabTextRole>,
        ),
    >,
    mut texts: bevy::prelude::Query<
        (&LineageLabTextRole, &mut Text, &mut Visibility),
        With<LineageLabTextRole>,
    >,
) {
    if !state.lineage_open {
        if state.is_changed() {
            for mut visibility in &mut roots {
                *visibility = Visibility::Hidden;
            }
        }
        return;
    }
    if !state.is_changed()
        && !selection.is_changed()
        && !follow.as_ref().is_some_and(|f| f.is_changed())
        && !creatures.is_changed()
        && !reset_result.is_changed()
    {
        return;
    }
    for mut visibility in &mut roots {
        *visibility = Visibility::Visible;
    }

    let filtered = state.filtered_indices();
    let cursor = state.lineage_cursor.min(filtered.len().saturating_sub(1));
    let visible_count = layout.visible_rows.min(MAX_LIST_ROW_NODES);
    let window_start = if cursor >= visible_count {
        cursor + 1 - visible_count
    } else {
        0
    };
    let selected = state.current_row();
    let world = runtime.runtime.world();
    let reset_status = curated_founder_reset_status(&reset_result.outcome);
    let follow_target = follow.as_ref().and_then(|f| f.target_stable_id);
    let live_selected = resolve_live_selected_organism(&selection, follow_target, &creatures);
    let habitat_view = live_selected
        .map(|organism_id| habitat_lab_view(world, organism_id, state.habitat_focus_id));

    for (role, mut text, mut visibility) in &mut texts {
        *visibility = Visibility::Inherited;
        text.0 = match *role {
            LineageLabTextRole::Header => {
                "LINEAGE LIBRARY".to_string()
            }
            LineageLabTextRole::FilterTitle => "FIND CREATURES".to_string(),
            LineageLabTextRole::FilterSource => format!(
                "Source run [S]\n{}",
                state.lineage_source_filter.label()
            ),
            LineageLabTextRole::FilterData => {
                format!("Data type [D/Tab]\n{}", state.lineage_data_filter.label())
            }
            LineageLabTextRole::FilterSort => {
                format!("Sort by [O]\n{}", state.lineage_sort.label())
            }
            LineageLabTextRole::ListTitle => {
                format!("CREATURE ARCHIVES  /  {} shown", filtered.len())
            }
            LineageLabTextRole::ListHeader => {
                "CREATURE      RUN          SURVIVAL   PROBLEM   LANGUAGE   CHECKPOINT".to_string()
            }
            LineageLabTextRole::ListRow(slot) => {
                if slot >= visible_count {
                    *visibility = Visibility::Hidden;
                    text.0.clear();
                    continue;
                }
                let visible_index = window_start + slot;
                let Some(row_index) = filtered.get(visible_index) else {
                    *visibility = Visibility::Hidden;
                    text.0.clear();
                    continue;
                };
                let row = &state.lineage_rows[*row_index];
                format_lineage_row(row, visible_index == cursor)
            }
            LineageLabTextRole::DetailTitle => "SELECTED CREATURE".to_string(),
            LineageLabTextRole::DetailIdentity => selected.map_or_else(
                || "No archive selected".to_string(),
                |row| {
                    format!(
                        "Creature {}  /  {}\nRun {}  /  {}",
                        row.organism_id.raw(),
                        if row.deceased { "Deceased" } else { "Archived" },
                        row.source_run_id,
                        checkpoint_label(row.checkpoint),
                    )
                },
            ),
            LineageLabTextRole::DetailProvenance => selected.map_or_else(
                || "Genome ABI: Unknown\nManifest: Unknown\nGenome: Unknown\nLineage: Unknown".to_string(),
                |row| {
                    format!(
                        "Genome ABI: {}\nManifest {}\nGenome {}  /  Lineage {}\nBrain {}  /  Born {}  /  Died {}",
                        row.genome_display_abi.label(),
                        short_digest(row.digest),
                        debug_option(row.genome_id),
                        debug_option(row.lineage_id),
                        debug_option(row.brain_class_id),
                        tick_option(row.birth_tick),
                        tick_option(row.death_tick),
                    )
                },
            ),
            LineageLabTextRole::DetailMetrics => selected.map_or_else(
                || "Overall Unknown\nSurvival Unknown\nProblem Unknown\nLanguage Unknown / Unknown".to_string(),
                |row| {
                    format!(
                        "Overall {}\nSurvival {}\nProblem {}\nLanguage unaided {} / SLM {}",
                        option_q16(row.overall_q16),
                        row.survival,
                        row.problem_solving,
                        row.language_unaided,
                        row.language_assisted,
                    )
                },
            ),
            LineageLabTextRole::HabitatTitle => habitat_view.as_ref().map_or_else(
                || "HABITAT  /  SELECT A CREATURE".to_string(),
                |result| match result {
                    Ok(view) => format!(
                        "HABITAT  /  {}  /  {:?}",
                        view.focus.label, view.focus.mode
                    ),
                    Err(_) => "HABITAT  /  UNAVAILABLE".to_string(),
                },
            ),
            LineageLabTextRole::HabitatMembership => habitat_view.as_ref().map_or_else(
                || "Selected world creature: None".to_string(),
                |result| match result {
                    Ok(view) => habitat_membership_text(view, world),
                    Err(error) => format!("Selected world creature: {error}"),
                },
            ),
            LineageLabTextRole::HabitatProvenance => habitat_view.as_ref().map_or_else(
                || "Transfer provenance: Unknown".to_string(),
                |result| match result {
                    Ok(view) => habitat_provenance_text(view),
                    Err(_) => "Transfer provenance: Unknown".to_string(),
                },
            ),
            LineageLabTextRole::HabitatRelationships => habitat_view.as_ref().map_or_else(
                || "Relationships: Unknown".to_string(),
                |result| match result {
                    Ok(view) => habitat_relationships_text(view),
                    Err(_) => "Relationships: Unknown".to_string(),
                },
            ),
            LineageLabTextRole::HabitatSpeech => habitat_view.as_ref().map_or_else(
                || "Grounded utterance: Unknown".to_string(),
                |result| match result {
                    Ok(view) => habitat_speech_text(view),
                    Err(_) => "Grounded utterance: Unknown".to_string(),
                },
            ),
            LineageLabTextRole::HabitatControls => habitat_view.as_ref().map_or_else(
                || "No habitat operations available".to_string(),
                |result| match result {
                    Ok(view) => habitat_controls_text(view.focus.mode, state.habitat_partner_id),
                    Err(_) => "No habitat operations available".to_string(),
                },
            ),
            LineageLabTextRole::FounderTitle => "GENETIC FOUNDERS".to_string(),
            LineageLabTextRole::FounderGenetic => "Genetic Founder\nGenome + foundation only".to_string(),
            LineageLabTextRole::CohortHeader => format!(
                "FOUNDER COHORT {}/{}  /  {}  [A add] [X remove] [Enter reset] [V live] [T retry]",
                state.cohort.len(),
                MAX_COHORT_SIZE,
                if founder_cohort_ready(&state.cohort) {
                    "Ready"
                } else {
                    "4 required"
                }
            ),
            LineageLabTextRole::CohortSlot(slot) => state.cohort.get(slot).map_or_else(
                || format!("{}  Empty", slot + 1),
                |selection| {
                    let row = state
                        .lineage_rows
                        .iter()
                        .find(|row| row.digest == selection.source_manifest_digest);
                    format!(
                        "{}  {}\nGenetic Founder",
                        slot + 1,
                        row.map(|row| format!("Creature {}", row.organism_id.raw()))
                            .unwrap_or_else(|| short_digest(selection.source_manifest_digest)),
                    )
                },
            ),
            LineageLabTextRole::Footer => format!(
                "S source  D/Tab data  O sort  Up/Down archive  A add  X remove  H habitat  P partner  1-4 operate  Enter archive reset  V current live Agents  T retry  Y/Esc close\n{}\n{}",
                state.status, reset_status
            ),
        };
    }
}

fn habitat_membership_text(view: &HabitatLabView, world: &HeadlessWorld) -> String {
    let current = world
        .habitat_authority()
        .habitat(view.membership.habitat_id)
        .map(|habitat| format!("{} / {:?}", habitat.label, habitat.mode))
        .unwrap_or_else(|| "Unknown".to_string());
    let stable = view
        .presentation
        .stable_world_entity_id
        .map(|id| id.raw().to_string())
        .unwrap_or_else(|| "Unknown".to_string());
    let quarantine = view
        .membership
        .quarantine_until
        .map(|tick| format!("until {}", tick.raw()))
        .unwrap_or_else(|| "None".to_string());
    format!(
        "Creature {} / world {} / member {}\nQuarantine {} / tagged here {} / policy {:?}",
        view.membership.organism_id.raw(),
        stable,
        current,
        quarantine,
        view.tagged_for_focus,
        view.policy
    )
}

fn habitat_provenance_text(view: &HabitatLabView) -> String {
    let Some(transfer) = &view.last_transfer else {
        return format!(
            "Transfer provenance: Unknown / origin habitat {} at tick {}",
            view.membership.origin_habitat_id.raw(),
            view.membership.origin_tick.raw()
        );
    };
    format!(
        "Transfer {}: {} -> {} / actor {} / authority {} / quarantine {} / assistance {}",
        transfer.sequence,
        transfer.prior_habitat_id.raw(),
        transfer.new_habitat_id.raw(),
        provenance_value(transfer.provenance.actor.as_ref()),
        provenance_value(transfer.provenance.authority.as_ref()),
        provenance_value(transfer.provenance.quarantine.as_ref()),
        provenance_value(transfer.provenance.assistance.as_ref()),
    )
}

fn provenance_value<T: std::fmt::Debug>(value: Option<&T>) -> String {
    value
        .map(|value| format!("{value:?}"))
        .unwrap_or_else(|| "Unknown".to_string())
}

fn habitat_relationships_text(view: &HabitatLabView) -> String {
    if view.presentation.relationships.is_empty() {
        return "Relationships: Unknown".to_string();
    }
    view.presentation
        .relationships
        .iter()
        .map(|edge| {
            let stable = edge
                .target_stable_world_entity_id
                .map(|id| id.raw().to_string())
                .unwrap_or_else(|| "Unknown".to_string());
            format!(
                "Creature {} / world {}: affinity {} / trust {} / fear {}",
                edge.target_organism_id.raw(),
                stable,
                signed_evidence(&edge.affinity),
                signed_evidence(&edge.trust),
                normalized_evidence(&edge.fear),
            )
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

fn signed_evidence(evidence: &PresentationEvidence<alife_core::SignedValence>) -> String {
    match evidence {
        PresentationEvidence::Observed { value, tick } => {
            format!("{:.2} @{}", value.raw(), tick.raw())
        }
        PresentationEvidence::Unknown => "Unknown".to_string(),
    }
}

fn normalized_evidence(evidence: &PresentationEvidence<alife_core::NormalizedScalar>) -> String {
    match evidence {
        PresentationEvidence::Observed { value, tick } => {
            format!("{:.2} @{}", value.raw(), tick.raw())
        }
        PresentationEvidence::Unknown => "Unknown".to_string(),
    }
}

fn habitat_speech_text(view: &HabitatLabView) -> String {
    match &view.presentation.latest_grounded_utterance {
        PresentationEvidence::Observed { value, tick } => format!(
            "Grounded utterance @{}: [{}]",
            tick.raw(),
            value
                .iter()
                .map(|token| token.raw().to_string())
                .collect::<Vec<_>>()
                .join(" ")
        ),
        PresentationEvidence::Unknown => "Grounded utterance: Unknown".to_string(),
    }
}

fn habitat_controls_text(mode: HabitatMode, partner: Option<OrganismId>) -> String {
    let partner = partner
        .map(|id| format!("Creature {}", id.raw()))
        .unwrap_or_else(|| "None".to_string());
    match mode {
        HabitatMode::Wild => {
            "Wild: creature-chosen breeding only / player operations unavailable".to_string()
        }
        HabitatMode::Reserve => "Reserve: [1] tag [2] capture [3] test [4] reintroduce".to_string(),
        HabitatMode::Managed => {
            format!("Managed: [1] membership [2] test [3] education [4] breed / partner {partner}")
        }
        HabitatMode::School => {
            "School: [1] membership [2] structured education / breeding unavailable".to_string()
        }
    }
}

fn format_lineage_row(row: &LineageUiRow, selected: bool) -> String {
    format!(
        "{} Creature {:<5} {:<12} {:>8} {:>9} {:>10}   {}",
        if selected { ">" } else { " " },
        row.organism_id.raw(),
        bounded_text(&row.source_run_id, 12),
        row.survival,
        row.problem_solving,
        row.language_unaided,
        checkpoint_label(row.checkpoint),
    )
}

fn bounded_text(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

fn checkpoint_label(
    checkpoint: Option<(Blake3Digest, ArchiveCheckpointRetention)>,
) -> &'static str {
    checkpoint.map_or("Genetic", |(_, retention)| match retention {
        ArchiveCheckpointRetention::Pinned => "Pinned",
        ArchiveCheckpointRetention::AutomaticPermanent => "Learned",
        ArchiveCheckpointRetention::TemporaryPeak => "Temporary",
    })
}

fn option_q16(value: Option<u32>) -> String {
    value.map(q16_text).unwrap_or_else(|| "Unknown".to_string())
}

fn debug_option<T: std::fmt::Debug>(value: Option<T>) -> String {
    value
        .map(|value| format!("{value:?}"))
        .unwrap_or_else(|| "Unknown".to_string())
}

fn tick_option(value: Option<Tick>) -> String {
    value
        .map(|tick| tick.raw().to_string())
        .unwrap_or_else(|| "Unknown".to_string())
}

fn load_lineage_rows(root: &Path) -> Result<Vec<LineageUiRow>, alife_archive::ArchiveError> {
    let library = LineageLibrary::open(LineageLibraryConfig::profile_default(root))?;
    let mut rows = Vec::new();
    for digest in library.latest_manifest_digests()? {
        let manifest = library.load_manifest(digest)?;
        let genome_display_abi = library.lineage_genome_display_abi(&manifest)?;
        let statistics = manifest
            .life
            .as_ref()
            .map(|_| library.load_life_statistics(&manifest))
            .transpose()?;
        let checkpoint = manifest
            .life
            .as_ref()
            .and_then(|life| match &life.checkpoint {
                ArchiveCheckpointDisposition::Stored(reference) => {
                    Some((reference.digest, reference.retention))
                }
                _ => None,
            });
        let survival_ticks = statistics.as_ref().map(|stats| stats.survival_ticks());
        let problem_q16 = combined_metric_value(
            statistics.as_ref(),
            &[
                PassiveMetricKind::LearningSlope,
                PassiveMetricKind::ReversalRecovery,
            ],
        );
        let language_unaided_q16 =
            metric_value(statistics.as_ref(), PassiveMetricKind::UnaidedComprehension);
        let language_assisted_q16 = metric_value(
            statistics.as_ref(),
            PassiveMetricKind::SlmAssistedComprehension,
        );
        rows.push(LineageUiRow {
            digest,
            genome_display_abi,
            source_run_id: manifest.genetic.source_run_id.clone(),
            organism_id: manifest.genetic.organism_id,
            deceased: manifest.life.is_some(),
            checkpoint,
            survival_ticks,
            survival: survival_ticks
                .map(|ticks| ticks.to_string())
                .unwrap_or_else(|| "Unknown".to_string()),
            problem_q16,
            problem_solving: option_q16(problem_q16),
            language_unaided_q16,
            language_unaided: option_q16(language_unaided_q16),
            language_assisted: option_q16(language_assisted_q16),
            overall_q16: overall_score(statistics.as_ref()),
            genome_id: Some(manifest.genetic.genome_id),
            lineage_id: manifest.genetic.lineage_id,
            brain_class_id: Some(manifest.genetic.brain_class_id),
            birth_tick: Some(manifest.genetic.birth_tick),
            death_tick: manifest.life.as_ref().map(|life| life.death_tick),
        });
    }
    rows.sort_by(|left, right| {
        right
            .overall_q16
            .cmp(&left.overall_q16)
            .then_with(|| left.source_run_id.cmp(&right.source_run_id))
            .then_with(|| left.organism_id.raw().cmp(&right.organism_id.raw()))
    });
    Ok(rows)
}

fn overall_score(statistics: Option<&PassiveLifeStatistics>) -> Option<u32> {
    let statistics = statistics?;
    let values = PassiveMetricKind::ALL
        .iter()
        .filter_map(|kind| statistics.metric(*kind).value_q16())
        .collect::<Vec<_>>();
    (!values.is_empty()).then(|| {
        let sum = values.iter().map(|value| u64::from(*value)).sum::<u64>();
        (sum / values.len() as u64) as u32
    })
}

#[cfg(test)]
fn combined_metric(
    statistics: Option<&PassiveLifeStatistics>,
    kinds: &[PassiveMetricKind],
) -> String {
    option_q16(combined_metric_value(statistics, kinds))
}

fn combined_metric_value(
    statistics: Option<&PassiveLifeStatistics>,
    kinds: &[PassiveMetricKind],
) -> Option<u32> {
    let values = statistics
        .into_iter()
        .flat_map(|statistics| kinds.iter().map(|kind| statistics.metric(*kind)))
        .filter_map(MetricReading::value_q16)
        .collect::<Vec<_>>();
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<u32>() / values.len() as u32)
    }
}

#[cfg(test)]
fn metric_text(statistics: Option<&PassiveLifeStatistics>, kind: PassiveMetricKind) -> String {
    option_q16(metric_value(statistics, kind))
}

fn metric_value(
    statistics: Option<&PassiveLifeStatistics>,
    kind: PassiveMetricKind,
) -> Option<u32> {
    statistics.and_then(|statistics| statistics.metric(kind).value_q16())
}

fn q16_text(value: u32) -> String {
    format!("{:.2}", value as f32 / 65_535.0)
}

fn short_digest(digest: Blake3Digest) -> String {
    digest.bytes()[..5]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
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
    use std::{fs, time::SystemTime};

    use alife_archive::GeneticArchiveInput;
    use alife_core::{
        BrainCapacityClass, BrainGenome, DevelopmentState, NormalizedScalar, PhenotypeCompiler,
        PolicyBackend, SensorProfile, Vec3f,
    };
    use alife_world::{
        Habitat, HabitatAuthority, HabitatAuthorityError, HabitatId, HabitatMode,
        HeadlessScenarioBuilder, PresentationEvidence,
    };

    use crate::curated_founder_staging::CuratedFounderSaveState;
    use crate::gpu_live_runtime::compile_gpu_components_from_genome;

    #[test]
    fn selected_hand_speech_reaches_nearby_listeners_in_flat_and_elevated_worlds() {
        use alife_core::LanguageTokenId;
        use alife_world::{
            LocomotionLimits, StableVoxelObjectRef, TerrainData, VoxelChunkCoord, VoxelTileCoord,
            WorldTerrain,
        };

        let near = OrganismId::new(1).unwrap();
        let far = OrganismId::new(2).unwrap();
        for elevated in [false, true] {
            let mut world = HeadlessScenarioBuilder::new(913_778)
                .agent("near", near, Vec3f::new(1.5, 20.5, 0.0))
                .agent("far", far, Vec3f::new(15.5, 20.5, 0.0))
                .build()
                .unwrap();
            if elevated {
                let terrain = WorldTerrain::new(
                    TerrainData {
                        width: 3,
                        depth: 3,
                        origin_x: 0.0,
                        origin_z: 0.0,
                        spacing: 16.0,
                        heights: vec![12.0; 9],
                        obstacles: vec![],
                        water_level: None,
                    },
                    LocomotionLimits::default(),
                )
                .unwrap();
                world
                    .enable_terrain_for_new_game(terrain, Vec3f::ZERO)
                    .unwrap();
            }
            let mut selection = Fvr03ProductionVoxelSelectionResource {
                hovered: None,
                selected: None,
            };
            assert!(player_speech_position(&selection, &world).is_err());
            let tile = StableVoxelObjectRef {
                kind: StableVoxelRefKind::Tile,
                stable_id: None,
                chunk: VoxelChunkCoord::new(0, 1),
                tile: Some(VoxelTileCoord::new(1, 20)),
            };
            let entity = StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: world.entity_id("near"),
                // A moving selection's cached tile must not determine the source.
                tile: Some(VoxelTileCoord::new(1000, 1000)),
                ..tile
            };
            let expected_position = if elevated {
                Vec3f::new(1.5, 12.0, 20.5)
            } else {
                Vec3f::new(1.5, 20.5, 0.0)
            };
            for selected in [tile, entity] {
                selection.selected = Some(selected);
                let position = player_speech_position(&selection, &world).unwrap();
                assert_eq!(position, expected_position);
                let mut speaking_world = world.clone();
                speaking_world
                    .emit_player_tokens(None, position, vec![LanguageTokenId::new(1).unwrap()])
                    .unwrap();
                let heard = speaking_world
                    .sensory_report(near, speaking_world.tick())
                    .unwrap()
                    .core_snapshot
                    .language_context
                    .heard_tokens;
                assert_eq!(heard.iter().flatten().count(), 1);
                assert_eq!(
                    heard.iter().flatten().next().unwrap().source_position,
                    position
                );
                // Naming a distant creature still cannot bypass proximity.
                speaking_world
                    .emit_player_tokens(Some(far), position, vec![LanguageTokenId::new(2).unwrap()])
                    .unwrap();
                assert!(speaking_world
                    .sensory_report(far, speaking_world.tick())
                    .unwrap()
                    .core_snapshot
                    .language_context
                    .heard_tokens
                    .iter()
                    .all(Option::is_none));
            }
            selection.selected = Some(StableVoxelObjectRef {
                stable_id: Some(WorldEntityId::new(u64::MAX).unwrap()),
                ..entity
            });
            assert!(player_speech_position(&selection, &world).is_err());
            if elevated {
                selection.selected = Some(StableVoxelObjectRef {
                    tile: Some(VoxelTileCoord::new(1000, 1000)),
                    ..tile
                });
                assert!(player_speech_position(&selection, &world).is_err());
            }
        }
    }

    fn temp_lineage_root(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "alife-game-app-lineage-{label}-{}-{nonce}",
            std::process::id()
        ))
    }

    fn row(
        run: &str,
        organism: u64,
        overall_q16: Option<u32>,
        survival_ticks: Option<u64>,
        problem_q16: Option<u32>,
        checkpoint: bool,
    ) -> LineageUiRow {
        LineageUiRow {
            digest: Blake3Digest::from_bytes([organism as u8; 32]),
            genome_display_abi: LineageGenomeDisplayAbi::CanonicalV2,
            source_run_id: run.to_string(),
            organism_id: OrganismId::new(organism).unwrap(),
            deceased: false,
            checkpoint: checkpoint.then(|| {
                (
                    Blake3Digest::from_bytes([organism as u8 + 1; 32]),
                    ArchiveCheckpointRetention::Pinned,
                )
            }),
            survival_ticks,
            survival: survival_ticks
                .map(|ticks| ticks.to_string())
                .unwrap_or_else(|| "Unknown".to_string()),
            problem_q16,
            problem_solving: problem_q16
                .map(q16_text)
                .unwrap_or_else(|| "Unknown".to_string()),
            language_unaided_q16: None,
            language_unaided: "Unknown".to_string(),
            language_assisted: "Unknown".to_string(),
            overall_q16,
            genome_id: None,
            lineage_id: None,
            brain_class_id: None,
            birth_tick: None,
            death_tick: None,
        }
    }

    fn habitat(raw: u64) -> HabitatId {
        HabitatId::new(raw).unwrap()
    }

    fn habitat_world() -> alife_world::HeadlessWorld {
        let first = OrganismId::new(1).unwrap();
        let second = OrganismId::new(2).unwrap();
        let mut world = HeadlessScenarioBuilder::new(913_001)
            .agent("first", first, Vec3f::ZERO)
            .social_agent("second", second, Vec3f::new(2.0, 0.0, 0.0), 0.75)
            .build()
            .unwrap();
        let mut authority = HabitatAuthority::new(vec![
            Habitat::new(habitat(1), "Wild North", HabitatMode::Wild).unwrap(),
            Habitat::new(habitat(2), "Oak Reserve", HabitatMode::Reserve).unwrap(),
            Habitat::new(habitat(3), "Managed Meadow", HabitatMode::Managed).unwrap(),
            Habitat::new(habitat(4), "Nursery School", HabitatMode::School).unwrap(),
        ])
        .unwrap();
        authority
            .register_creature(first, habitat(1), Tick::ZERO)
            .unwrap();
        authority
            .register_creature(second, habitat(1), Tick::ZERO)
            .unwrap();
        world.replace_habitat_authority(authority).unwrap();
        world
    }

    fn lineage_test_world(organism_ids: &[u64]) -> alife_world::HeadlessWorld {
        let mut builder = HeadlessScenarioBuilder::new(913_777);
        for (index, raw) in organism_ids.iter().copied().enumerate() {
            let label = format!("lineage-agent-{index}");
            builder = builder.agent(
                &label,
                OrganismId::new(raw).unwrap(),
                Vec3f::new(index as f32, 0.0, 0.0),
            );
        }
        builder.build().unwrap()
    }

    fn archive_agent_record(
        library: &mut LineageLibrary,
        organism_id: OrganismId,
        capacity: &BrainCapacityClass,
        foundation: &FoundationWeightAsset,
        sensor_profile: SensorProfile,
    ) -> Blake3Digest {
        if capacity.id() == BrainCapacityClass::N512_ID {
            let manifest = foundation.manifest();
            let identity = alife_core::FoundationGeneticIdentity::new(
                manifest.foundation_id().raw(),
                manifest.foundation_version().raw() as u16,
                manifest.compatibility_family_id().raw(),
                capacity.id(),
            )
            .unwrap();
            let genome = alife_core::CreatureGenome::early_mammal_founder(
                812_100 + organism_id.raw(),
                identity,
            )
            .unwrap();
            let expressed = genome.express().unwrap();
            let projection = alife_core::N512FounderFoundationProjection::compile(
                &expressed,
                sensor_profile,
                foundation,
            )
            .unwrap();
            let foundation_bytes = foundation.encode_canonical().unwrap();
            let prepared = library
                .prepare_composite_birth_batch(&[
                    alife_archive::CompositeGeneticArchiveBatchInput {
                        source_run_id: "lineage-causal-test-run",
                        organism_id,
                        genome_id: genome.id,
                        lineage_id: genome.lineage_id,
                        birth_tick: Tick::new(4),
                        foundation: genome.foundation,
                        foundation_content_digest: foundation.digest(),
                        sensor_profile,
                        projection_receipt: Some(projection.receipt()),
                        phenotype_hash: projection.compiled_phenotype().phenotype_hash(),
                        creature_genome: &genome,
                        phenotype: projection.compiled_phenotype(),
                        foundation_asset_bytes: &foundation_bytes,
                    },
                ])
                .unwrap();
            let digest = prepared.manifest_digests()[0];
            library.commit_composite_birth_batch(prepared).unwrap();
            return digest;
        }
        let genome = BrainGenome::scaffold(812_100 + organism_id.raw(), capacity.id());
        let development =
            DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.25).unwrap());
        let (phenotype, _) =
            compile_gpu_components_from_genome(genome.clone(), development, sensor_profile)
                .unwrap();
        let foundation_bytes = foundation.encode_canonical().unwrap();
        library
            .archive_birth(GeneticArchiveInput {
                source_run_id: "lineage-causal-test-run",
                organism_id,
                birth_tick: Tick::new(4),
                genome: &genome,
                phenotype: &phenotype,
                foundation_asset_bytes: Some(&foundation_bytes),
            })
            .unwrap()
    }

    #[test]
    fn lineage_composite_founder_preserves_source_and_rejects_identity_or_hash_mismatch() {
        let root = temp_lineage_root("composite-admission");
        let mut library =
            LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
        let profile = SensorProfile::PrivilegedAffordanceV1;
        let capacity = BrainCapacityClass::n512();
        let foundation = FoundationWeightAsset::builtin_nano512_v1(profile).unwrap();
        let bytes = foundation.encode_canonical().unwrap();
        let digest = archive_agent_record(
            &mut library,
            OrganismId::new(77).unwrap(),
            &capacity,
            &foundation,
            profile,
        );
        let resolved = library
            .resolve_founder_cohort(
                "composite-admission-target",
                913_777,
                &[FounderSelection {
                    source_manifest_digest: digest,
                    mode: FounderMode::GeneticFounder,
                }],
            )
            .unwrap();
        let founder = &resolved.founders[0];
        let source = library.load_creature_genome(&founder.manifest).unwrap();
        assert_eq!(source.express().unwrap().brain_genome, founder.genome);
        validate_resolved_genetic_founder(&library, founder, profile, &foundation, &bytes).unwrap();

        let mut wrong_source = founder.clone();
        wrong_source.genome =
            BrainGenome::scaffold(alife_core::LEGACY_NANO512_V1_COORDINATE_SEED, capacity.id());
        wrong_source.genome.id = founder.genome.id;
        wrong_source.genome.lineage_id = founder.genome.lineage_id;
        assert!(matches!(
            validate_resolved_genetic_founder(
                &library,
                &wrong_source,
                profile,
                &foundation,
                &bytes
            ),
            Err(LineageResetMappingError::FoundationMismatch {
                field: "composite/source brain genome",
                ..
            })
        ));

        let mut wrong_hash = founder.clone();
        wrong_hash.manifest.genetic.phenotype_hash = alife_core::PhenotypeHash([1, 2, 3, 4]);
        assert!(matches!(
            validate_resolved_genetic_founder(&library, &wrong_hash, profile, &foundation, &bytes),
            Err(LineageResetMappingError::FoundationMismatch {
                field: "manifest phenotype/ABI/address-map/language compatibility",
                ..
            })
        ));

        let mut missing_composite = founder.clone();
        missing_composite.manifest.genetic.composite_genome_asset = None;
        assert!(matches!(
            validate_resolved_genetic_founder(
                &library,
                &missing_composite,
                profile,
                &foundation,
                &bytes
            ),
            Err(LineageResetMappingError::ArchiveManifest { .. })
        ));
        drop(library);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn unknown_metrics_remain_unknown() {
        assert_eq!(
            metric_text(None, PassiveMetricKind::UnaidedComprehension),
            "Unknown"
        );
        assert_eq!(
            combined_metric(None, &[PassiveMetricKind::LearningSlope]),
            "Unknown"
        );
    }

    #[test]
    fn real_lineage_library_manifest_maps_provenance_and_preserves_unknown_metrics() {
        let root = temp_lineage_root("ui-mapping");
        let mut library =
            LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
        let capacity = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID).unwrap();
        let genome = BrainGenome::scaffold(812_001, capacity.id());
        let development = DevelopmentState::new(
            genome.id,
            Tick::new(4),
            NormalizedScalar::new(0.25).unwrap(),
        );
        let phenotype = PhenotypeCompiler::compile(
            &genome,
            &capacity,
            &development,
            SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
        let digest = library
            .archive_birth(GeneticArchiveInput {
                source_run_id: "selection-ui-real-run",
                organism_id: OrganismId::new(77).unwrap(),
                birth_tick: Tick::new(4),
                genome: &genome,
                phenotype: &phenotype,
                foundation_asset_bytes: None,
            })
            .unwrap();
        drop(library);

        let rows = load_lineage_rows(&root).unwrap();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.digest, digest);
        assert_eq!(row.source_run_id, "selection-ui-real-run");
        assert_eq!(row.organism_id, OrganismId::new(77).unwrap());
        assert_eq!(row.genome_id, Some(genome.id));
        assert_eq!(row.lineage_id, genome.lineage_id);
        assert_eq!(row.brain_class_id, Some(capacity.id()));
        assert_eq!(row.birth_tick, Some(Tick::new(4)));
        assert_eq!(row.death_tick, None);
        assert_eq!(row.checkpoint, None);
        assert_eq!(row.survival, "Unknown");
        assert_eq!(row.problem_solving, "Unknown");
        assert_eq!(row.language_unaided, "Unknown");
        assert_eq!(row.language_assisted, "Unknown");
        assert_eq!(row.overall_q16, None);

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn habitat_view_uses_projection_and_keeps_unobserved_evidence_unknown() {
        let world = habitat_world();
        let view = habitat_lab_view(&world, OrganismId::new(1).unwrap(), Some(habitat(2))).unwrap();

        for focus_id in [habitat(1), habitat(2), habitat(3), habitat(4)] {
            assert_eq!(
                habitat_lab_view(&world, OrganismId::new(1).unwrap(), Some(focus_id))
                    .unwrap()
                    .policy,
                PolicyBackend::NeuralClosedLoopGpu
            );
        }

        assert_eq!(view.focus.id, habitat(2));
        assert_eq!(view.focus.mode, HabitatMode::Reserve);
        assert_eq!(view.membership.habitat_id, habitat(1));
        assert_eq!(view.membership.quarantine_until, None);
        assert_eq!(view.policy, PolicyBackend::NeuralClosedLoopGpu);
        assert!(view.presentation.stable_world_entity_id.is_some());
        assert_eq!(
            view.presentation.latest_grounded_utterance,
            PresentationEvidence::Unknown
        );
        assert!(!view.tagged_for_focus);
        let relationship = view
            .presentation
            .relationships
            .iter()
            .find(|edge| edge.target_organism_id == OrganismId::new(2).unwrap())
            .unwrap();
        assert!(matches!(
            relationship.affinity,
            PresentationEvidence::Observed { .. }
        ));
        assert_eq!(relationship.trust, PresentationEvidence::Unknown);
        assert_eq!(relationship.fear, PresentationEvidence::Unknown);
    }

    #[test]
    fn reserve_commands_route_through_authority_and_rejections_are_explicit() {
        let selected = OrganismId::new(1).unwrap();
        let mut world = habitat_world();

        let rejected = apply_habitat_lab_command(
            &mut world,
            selected,
            habitat(2),
            None,
            HabitatLabCommand::Capture,
        );
        assert_eq!(
            rejected,
            Err(HabitatAuthorityError::CreatureNotTagged {
                organism_id: selected,
                reserve_id: habitat(2),
            })
        );
        assert!(habitat_operation_status(&rejected).starts_with("Rejected:"));

        apply_habitat_lab_command(
            &mut world,
            selected,
            habitat(2),
            None,
            HabitatLabCommand::Tag,
        )
        .unwrap();
        apply_habitat_lab_command(
            &mut world,
            selected,
            habitat(2),
            None,
            HabitatLabCommand::Capture,
        )
        .unwrap();
        assert_eq!(
            world
                .habitat_authority()
                .membership(selected)
                .unwrap()
                .habitat_id,
            habitat(2)
        );
        apply_habitat_lab_command(
            &mut world,
            selected,
            habitat(2),
            None,
            HabitatLabCommand::Reintroduce,
        )
        .unwrap();
        assert_eq!(
            world
                .habitat_authority()
                .membership(selected)
                .unwrap()
                .habitat_id,
            habitat(1)
        );
    }

    #[test]
    fn managed_school_and_wild_commands_preserve_mode_authority() {
        let first = OrganismId::new(1).unwrap();
        let second = OrganismId::new(2).unwrap();
        let mut world = habitat_world();

        for organism in [first, second] {
            apply_habitat_lab_command(
                &mut world,
                organism,
                habitat(3),
                None,
                HabitatLabCommand::MembershipControl,
            )
            .unwrap();
        }
        apply_habitat_lab_command(&mut world, first, habitat(3), None, HabitatLabCommand::Test)
            .unwrap();
        apply_habitat_lab_command(
            &mut world,
            first,
            habitat(3),
            None,
            HabitatLabCommand::StructuredEducation,
        )
        .unwrap();
        let breeding = apply_habitat_lab_command(
            &mut world,
            first,
            habitat(3),
            Some(second),
            HabitatLabCommand::ExplicitBreed,
        )
        .unwrap();
        assert!(matches!(breeding, HabitatLabOutcome::Breeding(_)));

        apply_habitat_lab_command(
            &mut world,
            first,
            habitat(4),
            None,
            HabitatLabCommand::MembershipControl,
        )
        .unwrap();
        apply_habitat_lab_command(
            &mut world,
            first,
            habitat(4),
            None,
            HabitatLabCommand::StructuredEducation,
        )
        .unwrap();
        assert_eq!(
            apply_habitat_lab_command(
                &mut world,
                first,
                habitat(4),
                None,
                HabitatLabCommand::Capture,
            ),
            Err(HabitatAuthorityError::IllegalModeOperation {
                mode: HabitatMode::School,
                operation: alife_world::HabitatOperation::Capture,
            })
        );

        apply_habitat_lab_command(
            &mut world,
            first,
            habitat(4),
            None,
            HabitatLabCommand::MembershipControl,
        )
        .unwrap();
        apply_habitat_lab_command(
            &mut world,
            second,
            habitat(3),
            None,
            HabitatLabCommand::MembershipControl,
        )
        .unwrap();
        let transfers_before = world.habitat_authority().transfers().len();
        assert_eq!(
            apply_habitat_lab_command(
                &mut world,
                first,
                habitat(1),
                Some(second),
                HabitatLabCommand::ExplicitBreed,
            ),
            Err(HabitatAuthorityError::IllegalBreeding {
                mode: HabitatMode::Wild,
                kind: alife_world::HabitatBreedingKind::Explicit,
            })
        );
        assert_eq!(
            world.habitat_authority().transfers().len(),
            transfers_before,
            "player breeding in Wild must not change authority state"
        );
    }

    #[test]
    fn wild_number_inputs_reject_without_mutating_authority() {
        let world = habitat_world();
        let authority_before = world.habitat_authority().clone();

        for key in [
            KeyCode::Digit1,
            KeyCode::Digit2,
            KeyCode::Digit3,
            KeyCode::Digit4,
        ] {
            let mut keyboard = ButtonInput::default();
            keyboard.press(key);
            let rejection = habitat_command_for_input(&keyboard, HabitatMode::Wild).unwrap_err();
            assert_eq!(
                rejection,
                HabitatAuthorityError::MalformedOperation(
                    "player habitat operations are unavailable in Wild mode"
                )
            );
            assert!(format!("Rejected: {rejection}").starts_with("Rejected:"));
            assert_eq!(world.habitat_authority(), &authority_before);
        }
    }

    #[test]
    fn source_data_filters_and_sorting_keep_unknown_values_last() {
        let rows = vec![
            row("run-b", 3, None, None, None, true),
            row("run-a", 2, Some(20_000), Some(200), Some(40_000), false),
            row("run-a", 1, Some(50_000), Some(100), Some(10_000), true),
        ];

        let filtered = filtered_lineage_indices(
            &rows,
            &LineageSourceFilter::Run("run-a".to_string()),
            LineageDataFilter::LearnedCheckpoints,
            LineageSort::ProblemSolving,
        );
        assert_eq!(filtered, vec![2]);

        let sorted = filtered_lineage_indices(
            &rows,
            &LineageSourceFilter::All,
            LineageDataFilter::All,
            LineageSort::Overall,
        );
        assert_eq!(sorted, vec![2, 1, 0]);
    }

    #[test]
    fn founder_cohort_rejects_duplicates_and_overflow_and_requires_four_members() {
        let mut cohort = Vec::new();
        for id in 1..=4 {
            assert_eq!(
                add_founder_selection(
                    &mut cohort,
                    FounderSelection {
                        source_manifest_digest: Blake3Digest::from_bytes([id; 32]),
                        mode: FounderMode::GeneticFounder,
                    },
                ),
                Ok(())
            );
        }
        assert!(founder_cohort_ready(&cohort));
        let duplicate = cohort[0].clone();
        assert_eq!(
            add_founder_selection(&mut cohort, duplicate),
            Err(CohortEditError::Duplicate)
        );

        for id in 5..=16 {
            add_founder_selection(
                &mut cohort,
                FounderSelection {
                    source_manifest_digest: Blake3Digest::from_bytes([id; 32]),
                    mode: FounderMode::GeneticFounder,
                },
            )
            .unwrap();
        }
        assert_eq!(cohort.len(), 16);
        assert_eq!(
            add_founder_selection(
                &mut cohort,
                FounderSelection {
                    source_manifest_digest: Blake3Digest::from_bytes([17; 32]),
                    mode: FounderMode::GeneticFounder,
                },
            ),
            Err(CohortEditError::Full)
        );
    }

    #[test]
    fn muted_creature_text_never_becomes_visible() {
        assert!(!creature_speech_visible(true, true, true, true, true));
        assert!(creature_speech_visible(false, true, true, true, true));
    }

    #[test]
    fn focused_creature_speech_bypasses_normal_and_sparse_throttling_but_respects_off() {
        let odd_id = UtteranceId::new(3).unwrap();
        let even_id = UtteranceId::new(2).unwrap();
        let quad_id = UtteranceId::new(4).unwrap();

        assert!(!creature_speech_frequency_allows(
            NarrationDisplayFrequency::Normal,
            odd_id,
            false
        ));
        assert!(creature_speech_frequency_allows(
            NarrationDisplayFrequency::Normal,
            even_id,
            false
        ));
        assert!(creature_speech_frequency_allows(
            NarrationDisplayFrequency::Normal,
            odd_id,
            true
        ));

        assert!(!creature_speech_frequency_allows(
            NarrationDisplayFrequency::Sparse,
            even_id,
            false
        ));
        assert!(creature_speech_frequency_allows(
            NarrationDisplayFrequency::Sparse,
            quad_id,
            false
        ));
        assert!(creature_speech_frequency_allows(
            NarrationDisplayFrequency::Sparse,
            odd_id,
            true
        ));

        assert!(!creature_speech_frequency_allows(
            NarrationDisplayFrequency::Off,
            quad_id,
            true
        ));
        assert!(creature_speech_frequency_allows(
            NarrationDisplayFrequency::Frequent,
            odd_id,
            false
        ));
    }

    #[test]
    fn live_speaker_position_prefers_moving_assembly_root_over_stale_launch_scene() {
        #[derive(Resource, Default)]
        struct Resolved(Option<bevy::prelude::Vec3>);

        #[derive(Resource)]
        struct ProbeInput(WorldEntityId, Option<bevy::prelude::Vec3>);

        fn probe_system(
            input: Res<ProbeInput>,
            entity_map: Option<Res<crate::BevyEntityMap>>,
            roots: bevy::prelude::Query<
                (
                    &crate::production_voxel_renderer::ProductionCreatureAssemblyRoot,
                    &Transform,
                ),
                bevy::prelude::Without<ProductionCreatureSpeechBubble>,
            >,
            mut out: ResMut<Resolved>,
        ) {
            out.0 = resolve_live_speaker_position(input.0, entity_map.as_deref(), &roots, input.1);
        }

        let speaker = WorldEntityId(77);
        let stale = Some(bevy::prelude::Vec3::new(1.0, 2.0, 3.0));
        let mut app = App::new();
        let mut entity_map = crate::BevyEntityMap::default();
        let root = app
            .world_mut()
            .spawn((
                crate::production_voxel_renderer::ProductionCreatureAssemblyRoot {
                    stable_id: speaker,
                    organism_id: OrganismId::new(1).unwrap(),
                    display_only: true,
                },
                Transform::from_xyz(9.0, 4.0, -5.0),
            ))
            .id();
        entity_map.bind(root, speaker).unwrap();
        app.insert_resource(entity_map)
            .insert_resource(Resolved::default())
            .insert_resource(ProbeInput(speaker, stale))
            .add_systems(Update, probe_system);
        app.update();
        assert_eq!(
            app.world().resource::<Resolved>().0,
            Some(bevy::prelude::Vec3::new(9.0, 4.0, -5.0))
        );

        app.world_mut().remove_resource::<crate::BevyEntityMap>();
        *app.world_mut().get_mut::<Transform>(root).unwrap() = Transform::from_xyz(12.0, 5.0, -8.0);
        app.update();
        assert_eq!(
            app.world().resource::<Resolved>().0,
            Some(bevy::prelude::Vec3::new(12.0, 5.0, -8.0))
        );

        app.world_mut().despawn(root);
        app.update();
        assert_eq!(app.world().resource::<Resolved>().0, stale);
    }

    #[test]
    fn target_layouts_keep_primary_sections_inside_the_viewport() {
        for (width, height, minimum_rows) in [(1_920, 1_080, 12), (1_366, 768, 8)] {
            let layout = LineageLabLayout::for_resolution(width, height);
            assert!(layout.critical_font_size >= 12.0);
            assert!(layout.visible_rows >= minimum_rows);
            for section in layout.primary_sections() {
                assert!(section.left >= 0.0 && section.top >= 0.0);
                assert!(section.right() <= 100.0, "{section:?}");
                assert!(section.bottom() <= 100.0, "{section:?}");
                assert!(section.width > 0.0 && section.height > 0.0);
            }
            assert!(!layout.primary_sections_overlap());
        }
    }

    #[test]
    fn lineage_enter_maps_only_current_live_agent_bindings() {
        let root = temp_lineage_root("enter-current-live");
        let organism_ids = [4_003, 4_001, 4_002, 4_004];
        let sensor_profile = SensorProfile::PrivilegedAffordanceV1;
        let n512 = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID).unwrap();
        let n512_foundation = FoundationWeightAsset::builtin_nano512_v1(sensor_profile).unwrap();
        let n2048 = BrainCapacityClass::production_for_id(BrainCapacityClass::N2048_ID).unwrap();
        let n2048_foundation = FoundationWeightAsset::builtin_n2048_v1(sensor_profile).unwrap();
        let mut library =
            LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
        let digests = organism_ids
            .iter()
            .copied()
            .map(|raw| {
                archive_agent_record(
                    &mut library,
                    OrganismId::new(raw).unwrap(),
                    &n512,
                    &n512_foundation,
                    sensor_profile,
                )
            })
            .collect::<Vec<_>>();
        let foundation_mismatch_digest = archive_agent_record(
            &mut library,
            OrganismId::new(organism_ids[0]).unwrap(),
            &n2048,
            &n2048_foundation,
            sensor_profile,
        );
        drop(library);

        let world = lineage_test_world(&organism_ids);
        let selections = digests
            .iter()
            .copied()
            .map(|source_manifest_digest| FounderSelection {
                source_manifest_digest,
                mode: FounderMode::GeneticFounder,
            })
            .collect::<Vec<_>>();
        let enter_command = map_lineage_enter_command(
            &root,
            &selections,
            &world,
            "causal-runtime-save",
            913_777,
            sensor_profile,
        )
        .unwrap();
        let ProductionCuratedFounderResetCommand::Attempt(intent) = enter_command else {
            panic!("Enter action core emitted a non-attempt command");
        };
        assert_eq!(intent.final_agents.len(), organism_ids.len());
        assert_eq!(
            intent
                .final_agents
                .iter()
                .map(|agent| agent.organism_id.unwrap().raw())
                .collect::<Vec<_>>(),
            organism_ids
        );
        assert_eq!(
            intent
                .final_agents
                .iter()
                .map(|agent| agent.final_population_slot)
                .collect::<Vec<_>>(),
            (0..organism_ids.len() as u32).collect::<Vec<_>>()
        );
        assert!(intent
            .final_agents
            .iter()
            .all(|agent| agent.legacy_genome_id.is_none()));

        let absent_world = lineage_test_world(&organism_ids[..3]);
        let absent = map_lineage_enter_command(
            &root,
            &selections,
            &absent_world,
            "causal-runtime-save",
            913_777,
            sensor_profile,
        );
        assert!(matches!(
            absent,
            Err(LineageResetMappingError::MissingLiveAgent { .. })
        ));

        let mut non_founder = selections.clone();
        non_founder[0].mode = FounderMode::GeneticOffspring { mutation_seed: 1 };
        let rejected_mode = map_lineage_enter_command(
            &root,
            &non_founder,
            &world,
            "causal-runtime-save",
            913_777,
            sensor_profile,
        );
        assert!(matches!(
            rejected_mode,
            Err(LineageResetMappingError::FounderMode { .. })
        ));

        let mut duplicate = selections.clone();
        duplicate[1] = duplicate[0].clone();
        let rejected_duplicate = map_lineage_enter_command(
            &root,
            &duplicate,
            &world,
            "causal-runtime-save",
            913_777,
            sensor_profile,
        );
        assert!(matches!(
            rejected_duplicate,
            Err(LineageResetMappingError::DuplicateWorldEntityId { .. })
                | Err(LineageResetMappingError::DuplicateOrganismId { .. })
        ));

        let sensor_mismatch = map_lineage_enter_command(
            &root,
            &selections,
            &world,
            "causal-runtime-save",
            913_777,
            SensorProfile::GroundedObjectSlotsV1,
        );
        assert!(matches!(
            sensor_mismatch,
            Err(LineageResetMappingError::SensorProfileMismatch { .. })
        ));

        let mut foundation_mismatch = selections.clone();
        foundation_mismatch[0].source_manifest_digest = foundation_mismatch_digest;
        let foundation_mismatch = map_lineage_enter_command(
            &root,
            &foundation_mismatch,
            &world,
            "causal-runtime-save",
            913_777,
            sensor_profile,
        );
        assert!(matches!(
            foundation_mismatch,
            Err(LineageResetMappingError::FoundationMismatch { .. })
        ));

        let non_agent_world = HeadlessScenarioBuilder::new(913_778)
            .food("lineage-food", Vec3f::ZERO, 1.0)
            .build()
            .unwrap();
        assert!(matches!(
            map_current_live_command(&non_agent_world),
            Err(LineageResetMappingError::NoLiveAgents)
        ));

        let live_command = map_current_live_command(&world).unwrap();
        let ProductionCuratedFounderResetCommand::Attempt(live_intent) = live_command else {
            panic!("current-live action core emitted a non-attempt command");
        };
        assert_eq!(live_intent.final_agents, intent.final_agents);
        assert!(live_intent
            .final_agents
            .iter()
            .all(|agent| agent.legacy_genome_id.is_none()));

        let retryable = CuratedFounderResetDispatchResult::Unknown {
            cause: "durable save conflict".to_string(),
            proposed_save_digest: "proposed".to_string(),
            archive_count: organism_ids.len(),
            save_state: CuratedFounderSaveState::Unknown,
            gpu_residency: CuratedFounderGpuResidencyState::Pending,
            retryable: true,
        };
        assert_eq!(
            retry_command_if_available(&retryable),
            Some(ProductionCuratedFounderResetCommand::Retry)
        );
        let status = curated_founder_reset_status(&retryable);
        assert!(status.contains("Durable publication"));
        assert!(status.contains("GPU residency Pending"));
        assert!(status.contains("Retry [T] available"));
        assert!(!status.contains("live reset complete"));

        let non_retryable = CuratedFounderResetDispatchResult::Unknown {
            cause: "manual recovery required".to_string(),
            proposed_save_digest: "proposed".to_string(),
            archive_count: organism_ids.len(),
            save_state: CuratedFounderSaveState::Unknown,
            gpu_residency: CuratedFounderGpuResidencyState::Pending,
            retryable: false,
        };
        assert_eq!(retry_command_if_available(&non_retryable), None);

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn resolve_live_speech_selection_falls_back_to_hovered_or_followed_creature_when_selected_is_empty_or_consumed(
    ) {
        use alife_world::VoxelTileCoord;

        let organism = OrganismId::new(1).unwrap();
        let mut world = HeadlessScenarioBuilder::new(77)
            .agent("listener", organism, Vec3f::new(4.5, 6.5, 0.0))
            .food("snack", Vec3f::new(2.5, 3.5, 0.0), 1.0)
            .build()
            .unwrap();
        let agent_id = world.entity_id("listener").unwrap();
        let food_id = world.entity_id("snack").unwrap();
        world.consume_object(food_id).unwrap();

        let hovered_tile = StableVoxelObjectRef {
            kind: StableVoxelRefKind::Tile,
            stable_id: None,
            chunk: VoxelChunkCoord::new(0, 0),
            tile: Some(VoxelTileCoord::new(7, 8)),
        };
        let hover_only = Fvr03ProductionVoxelSelectionResource {
            hovered: Some(hovered_tile),
            selected: None,
        };
        let resolved_hover = resolve_live_speech_selection(&hover_only, Some(agent_id), &world);
        assert_eq!(
            player_speech_position(&resolved_hover, &world),
            Ok(Vec3f::new(7.5, 8.5, 0.0))
        );

        let consumed_food = Fvr03ProductionVoxelSelectionResource {
            hovered: None,
            selected: Some(StableVoxelObjectRef {
                kind: StableVoxelRefKind::Resource,
                stable_id: Some(food_id),
                chunk: VoxelChunkCoord::new(0, 0),
                tile: Some(VoxelTileCoord::new(2, 3)),
            }),
        };
        assert!(player_speech_position(&consumed_food, &world).is_err());
        let resolved_follow = resolve_live_speech_selection(&consumed_food, Some(agent_id), &world);
        assert_eq!(
            player_speech_position(&resolved_follow, &world),
            Ok(Vec3f::new(4.5, 6.5, 0.0))
        );
    }
}
