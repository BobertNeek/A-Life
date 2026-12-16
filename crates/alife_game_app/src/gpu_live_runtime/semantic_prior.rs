//! One bounded asynchronous prior service; no action, target or memory authority.
use alife_core::{
    CompressedSemanticCode, Confidence, ContextFeatureFlags, ExperienceSequenceId, NormalizedScalar, PerceptionFrame,
    PerceptionFrameDraft, SemanticContextRef, SemanticPriorPacket, SemanticPriorRequest, BASIC_VOCABULARY_V1,
};
use alife_semantic::{
    BoundedSlmPriorProvider, DeterministicPriorProvider, DevelopmentalPriorController, LlamaCppSlmPriorConfig,
    LocalSlmPriorAsyncQueue, LocalSlmPriorOutput, LocalSlmPriorRequest, LunaPriorConfig, LunaPriorProvider,
    RecordedPriorBank, CA27_UNUSABLE_HINT_FEEDBACK, CA27_UNUSABLE_HINT_FEEDBACK_VERSION,
};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::mpsc::{Receiver, TryRecvError},
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct SemanticPriorMetrics {
    pub backend: String,
    pub context_contract: String,
    pub source_provider_identity: Option<String>,
    pub recorded_bank_digest: Option<String>,
    pub model: String,
    pub provider_identity: String,
    pub model_sha256: String,
    pub deliveries: VecDeque<PriorDelivery>,
    pub requests: u64,
    pub delivered_frames: u64,
    pub cache_hits: u64,
    pub stale_replies: u64,
    pub failures: u64,
    pub dropout_frames: u64,
    pub last_error: Option<String>,
    pub prime_wait_ms: u64,
    pub prime_timeouts: u64,
    pub empty_hint_frames: u64,
    pub rich_information_required: bool,
    pub validated_provider_replies: u64,
    pub decision_inputs: VecDeque<PriorDecisionInput>,
    pub decision_frames: u64,
    pub decision_frames_with_prior: u64,
    pub decision_frames_without_prior: u64,
    pub decision_frames_with_heard_language: u64,
    pub provider_failures: VecDeque<PriorProviderFailure>,
    pub unusable_hint_retry_requests: u64,
    pub unusable_hint_retries: VecDeque<PriorUnusableHintRetry>,
    pub last_priming: Option<PriorPrimingStatus>,
}

const MAX_RECEIPTS: usize = 256;
const MAX_UNUSABLE_RETRY_CONTEXTS: usize = 128;
const PROVIDER_FAILURE_COOLDOWN: Duration = Duration::from_secs(1);

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PriorUnusableHintRetry {
    pub organism: u64,
    pub tick: u64,
    pub context: String,
    pub context_digest: String,
    pub previous_output: LocalSlmPriorOutput,
    pub previous_output_digest: String,
    pub feedback: String,
    pub feedback_version: String,
    pub replacement_output: Option<LocalSlmPriorOutput>,
    pub replacement_output_digest: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PriorPrimingStatus {
    pub organism: u64,
    pub tick: u64,
    pub context: String,
    pub context_digest: String,
    pub status: PriorInputStatus,
    pub developmental_gain: f32,
    pub cache_match: bool,
    pub cache_usable_hints: usize,
    pub cache_output: Option<LocalSlmPriorOutput>,
    pub cache_output_digest: Option<String>,
    pub active_context_match: bool,
    pub pending: bool,
    pub unusable_retry_used: bool,
    pub ready: bool,
    pub exit_reason: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorInputStatus {
    #[default]
    Unavailable,
    Delivered,
    UnsupportedProfile,
    DeliberateDropout,
    Pending,
    ProviderFailure,
    EmptyHints,
    DevelopmentalGainZero,
    NoSemanticEncoder,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PriorDecisionInput {
    pub organism: u64,
    pub sequence: u64,
    pub tick: u64,
    pub dispatch_generation: u64,
    pub frame_digest: alife_core::PerceptionFrameDigest,
    pub sensory_digest: String,
    pub natural_senses_context: String,
    pub heard_tokens: usize,
    pub grounded_object_slots: usize,
    pub semantic_codes: usize,
    pub nonzero_prior_lanes: usize,
    pub semantic_encoder_lanes: usize,
    pub nonzero_encoded_prior_lanes: usize,
    pub gain: f32,
    pub status: PriorInputStatus,
    pub context_digest: Option<String>,
    pub output_digest: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PriorProviderFailure {
    pub organism: u64,
    pub tick: u64,
    pub context_digest: String,
    pub error: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PriorDelivery {
    pub organism: u64,
    pub sequence: u64,
    pub issued_tick: u64,
    pub expires_tick: u64,
    pub context_digest: String,
    pub output_digest: String,
    pub gain: f32,
}

struct Pending {
    key: String,
    reply: Receiver<Result<LocalSlmPriorOutput, String>>,
    unusable_hint_feedback: bool,
    submitted_at: Instant,
}

#[derive(Default)]
struct Life {
    suspended_resume: Option<Vec<u8>>,
    controller: DevelopmentalPriorController,
    pending: Option<Pending>,
    active: Option<(String, SemanticPriorPacket, LocalSlmPriorOutput)>,
    last_request: Option<(String, u64)>,
    recently_heard: Option<(u64, Vec<String>)>,
    last_context: String,
    input_status: PriorInputStatus,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct PriorResume {
    schema: u16,
    provider: String,
    controller: DevelopmentalPriorController,
    active: Option<(String, SemanticPriorPacket, LocalSlmPriorOutput)>,
    last_request: Option<(String, u64)>,
    recently_heard: Option<(u64, Vec<String>)>,
    next_request: u64,
    pending_request: bool,
}

pub(crate) struct RuntimeSemanticPrior {
    queue: Option<LocalSlmPriorAsyncQueue>,
    retry_not_before: Option<Instant>,
    reported_empty_contexts: BTreeSet<String>,
    frozen_recording: bool,
    deterministic: Option<DeterministicPriorProvider>,
    lives: BTreeMap<u64, Life>,
    cache: BTreeMap<String, LocalSlmPriorOutput>,
    unusable_retry_contexts: BTreeSet<String>,
    next_request: u64,
    cache_path: std::path::PathBuf,
    dropout_seed: Option<u64>,
    pub metrics: SemanticPriorMetrics,
}

impl RuntimeSemanticPrior {
    fn empty(
        metrics: SemanticPriorMetrics,
        deterministic: Option<DeterministicPriorProvider>,
        dropout_seed: Option<u64>,
    ) -> Self {
        Self {
            queue: None,
            retry_not_before: None,
            reported_empty_contexts: BTreeSet::new(),
            frozen_recording: false,
            deterministic,
            lives: BTreeMap::new(),
            cache: BTreeMap::new(),
            unusable_retry_contexts: BTreeSet::new(),
            next_request: 1,
            cache_path: std::path::PathBuf::new(),
            dropout_seed,
            metrics,
        }
    }

    #[cfg(feature = "cpu-training")]
    pub(crate) fn deterministic_for_training(seed: u64) -> Self {
        let cc = context_contract();
        let pid = provider_identity("deterministic", alife_semantic::DETERMINISTIC_PRIOR_ID, &cc);
        Self::empty(
            SemanticPriorMetrics {
                backend: "deterministic".into(),
                context_contract: cc,
                model: alife_semantic::DETERMINISTIC_PRIOR_ID.into(),
                provider_identity: pid,
                model_sha256: "unverified-model".into(),
                ..Default::default()
            },
            Some(DeterministicPriorProvider),
            Some(seed),
        )
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn disabled_dormant() -> Self {
        Self::empty(
            SemanticPriorMetrics { backend: "off".into(), provider_identity: "off".into(), ..Default::default() },
            None,
            None,
        )
    }

    pub fn from_environment(seed: u64, training: bool) -> Result<Option<Self>, alife_core::ScaffoldContractError> {
        let backend = if std::env::var("ALIFE_SLM_PRIOR").is_ok_and(|s| s == "off") {
            "off".to_string()
        } else {
            std::env::var("ALIFE_SLM_PRIOR_BACKEND")
                .unwrap_or_else(|_| if training { "deterministic" } else { "local" }.into())
        };
        let context_contract = context_contract();
        let mut config = LlamaCppSlmPriorConfig {
            model: std::env::var("ALIFE_SLM_PRIOR_MODEL").unwrap_or_else(|_| "alife-qwen3.5-0.8b-prior".into()),
            timeout_ms: 30_000,
            association_vocabulary: BASIC_VOCABULARY_V1.iter().map(|(w, _)| (*w).to_string()).collect(),
            ..Default::default()
        };
        let mut model_sha256 = std::env::var("ALIFE_SLM_PRIOR_MODEL_SHA256").unwrap_or_else(|_| {
            if config.model == "alife-qwen3.5-0.8b-prior" {
                "37ae482d336108d23516fa35e8e0c4126688d81018b87178a18d752a1357814f"
            } else {
                "unverified-model"
            }
            .into()
        });
        let (
            mut source_provider_identity,
            mut recorded_bank_digest,
            mut frozen_cache,
            mut setup_error,
            mut deterministic,
        ) = (None, None, BTreeMap::new(), None, None);
        let mut backend_config =
            format!("{}:{}:{}:{}:{}", config.host, config.port, config.model, config.num_predict, model_sha256);
        let queue_res = match backend.as_str() {
            "off" => {
                config.model = "disabled".into();
                model_sha256 = "unverified-model".into();
                backend_config = "disabled".into();
                Ok(None)
            }
            "deterministic" => {
                config.model = alife_semantic::DETERMINISTIC_PRIOR_ID.into();
                model_sha256 = "unverified-model".into();
                backend_config = alife_semantic::DETERMINISTIC_PRIOR_ID.into();
                deterministic = Some(DeterministicPriorProvider);
                Ok(None)
            }
            "local" => LocalSlmPriorAsyncQueue::new(config.clone())
                .map(Some)
                .map_err(|e| format!("local SLM prior initialization failed: {e:?}")),
            "luna" => {
                let luna = LunaPriorConfig {
                    executable: std::env::var_os("ALIFE_SLM_PRIOR_LUNA_EXECUTABLE")
                        .map(std::path::PathBuf::from)
                        .unwrap_or_else(|| "codex".into()),
                    model: std::env::var("ALIFE_SLM_PRIOR_LUNA_MODEL").unwrap_or_else(|_| "gpt-6-luna".into()),
                    timeout_ms: config.timeout_ms,
                    association_vocabulary: config.association_vocabulary.clone(),
                    ..Default::default()
                };
                config.model = luna.source_identity();
                model_sha256 = "unverified-model".into();
                backend_config = serde_json::to_string(&luna).unwrap_or_default();
                LunaPriorProvider::new(luna).and_then(|p| {
                    LocalSlmPriorAsyncQueue::with_provider(config.clone(), Box::new(p))
                        .map(Some)
                        .map_err(|e| format!("Luna prior worker initialization failed: {e:?}"))
                })
            }
            "recorded" => std::env::var_os("ALIFE_SLM_PRIOR_BANK")
                .map(std::path::PathBuf::from)
                .ok_or_else(|| "recorded prior requires ALIFE_SLM_PRIOR_BANK".to_string())
                .and_then(|path| {
                    let bank = RecordedPriorBank::load(&path, &context_contract)?;
                    config.model = bank.origin().model.clone();
                    model_sha256 = bank.origin().model_sha256.clone();
                    source_provider_identity = Some(bank.origin().provider_identity.clone());
                    let digest = blake3::hash(&bank.to_json_vec()?).to_hex().to_string();
                    recorded_bank_digest = Some(digest.clone());
                    backend_config = digest;
                    frozen_cache = bank.entries().clone();
                    Ok(None)
                }),
            _ => Err(format!(
                "unknown semantic prior backend {backend:?}; expected deterministic, local, luna, recorded or off"
            )),
        };
        let queue = match queue_res {
            Ok(q) => q,
            Err(e) => {
                setup_error = Some(e);
                None
            }
        };
        let pid = provider_identity(&backend, &backend_config, &context_contract);
        let cache_path = std::path::PathBuf::from("target/slm-prior/cache").join(format!("{pid}.json"));
        let frozen_recording = backend == "recorded";
        let cache = if frozen_recording {
            frozen_cache
        } else if deterministic.is_some() || backend == "off" {
            BTreeMap::new()
        } else {
            load_live_cache(&cache_path, &config.model, &mut setup_error)
        };
        let mut metrics = SemanticPriorMetrics {
            backend: backend.clone(),
            context_contract,
            source_provider_identity,
            recorded_bank_digest,
            model: config.model,
            provider_identity: pid,
            model_sha256,
            ..Default::default()
        };
        if let Some(error) = setup_error {
            record_provider_failure(&mut metrics, 0, 0, "provider initialization", error);
        }
        let mut out = Self::empty(metrics, deterministic, (training && backend != "off").then_some(seed));
        out.queue = queue;
        out.frozen_recording = frozen_recording;
        out.cache = cache;
        out.cache_path = cache_path;
        Ok(Some(out))
    }

    #[cfg(feature = "foundation-training")]
    pub fn require_rich_information(&mut self) {
        self.dropout_seed = None;
        self.metrics.rich_information_required = true;
    }

    #[cfg(feature = "foundation-training")]
    pub fn ready(&self, id: u64) -> bool {
        self.lives.get(&id).is_some_and(|life| {
            life.controller.developmental_gain() > 0.0
                && (self.cache.get(&life.last_context).is_some_and(has_usable_hints)
                    || life.active.as_ref().is_some_and(|(k, p, o)| {
                        k == &life.last_context && p.plasticity_modulation > 0.0 && has_usable_hints(o)
                    }))
        })
    }

    #[cfg(feature = "foundation-training")]
    pub fn record_priming_status(&mut self, id: u64, tick: u64, exit_reason: &str) {
        let Some(life) = self.lives.get(&id) else { return };
        let output = self.cache.get(&life.last_context);
        let usable = output
            .map_or(0, |o| BASIC_VOCABULARY_V1.iter().filter(|(_, c)| lexicon_slot_salience(o, *c) > 0.0).count());
        self.metrics.last_priming = Some(PriorPrimingStatus {
            organism: id,
            tick,
            context: life.last_context.clone(),
            context_digest: blake3::hash(life.last_context.as_bytes()).to_hex().to_string(),
            status: life.input_status,
            developmental_gain: life.controller.developmental_gain(),
            cache_match: output.is_some(),
            cache_usable_hints: usable,
            cache_output: output.cloned(),
            cache_output_digest: output.map(digest_json),
            active_context_match: life.active.as_ref().is_some_and(|(k, _, _)| k == &life.last_context),
            pending: life.pending.is_some(),
            unusable_retry_used: self.unusable_retry_contexts.contains(&life.last_context),
            ready: self.ready(id),
            exit_reason: exit_reason.into(),
        });
    }

    pub fn record_decision_input(
        &mut self,
        frame: &PerceptionFrame,
        sequence: u64,
        dispatch_generation: u64,
        semantic_encoder_lanes: usize,
        nonzero_encoded_prior_lanes: usize,
    ) {
        let life = self.lives.get(&frame.organism_id().raw());
        let ctx = frame.sensory().semantic_context.as_ref();
        let gain = ctx.map_or(0.0, |p| p.confidence.raw());
        let nonzero_prior_lanes =
            frame.sensory().language_prior_neural_lanes()[128..].iter().filter(|v| **v != 0.0).count();
        let status = if nonzero_prior_lanes > 0 {
            if nonzero_encoded_prior_lanes > 0 {
                PriorInputStatus::Delivered
            } else {
                PriorInputStatus::NoSemanticEncoder
            }
        } else if ctx.is_some() && gain == 0.0 {
            PriorInputStatus::DevelopmentalGainZero
        } else {
            match life.map_or(PriorInputStatus::Unavailable, |l| l.input_status) {
                PriorInputStatus::Delivered => PriorInputStatus::EmptyHints,
                s => s,
            }
        };
        let active = life.and_then(|l| l.active.as_ref());
        let receipt = PriorDecisionInput {
            organism: frame.organism_id().raw(),
            sequence,
            tick: frame.tick().raw(),
            dispatch_generation,
            frame_digest: frame.frame_digest(),
            sensory_digest: digest_json(frame.sensory()),
            natural_senses_context: life.map_or_else(String::new, |l| l.last_context.clone()),
            heard_tokens: frame.sensory().language_context.heard_tokens.iter().flatten().count(),
            grounded_object_slots: frame.grounded_object_slots().len(),
            semantic_codes: ctx.map_or(0, |p| p.compressed_codes.len()),
            nonzero_prior_lanes,
            semantic_encoder_lanes,
            nonzero_encoded_prior_lanes,
            gain,
            status,
            context_digest: active.map(|(k, _, _)| blake3::hash(k.as_bytes()).to_hex().to_string()),
            output_digest: active.map(|(_, _, o)| digest_json(o)),
        };
        self.metrics.decision_frames += 1;
        if status == PriorInputStatus::Delivered {
            self.metrics.decision_frames_with_prior += 1;
        } else {
            self.metrics.decision_frames_without_prior += 1;
        }
        if receipt.heard_tokens > 0 {
            self.metrics.decision_frames_with_heard_language += 1;
        }
        push_bounded(&mut self.metrics.decision_inputs, receipt);
    }

    pub fn record_encoded_decision_input(
        &mut self,
        frame: &PerceptionFrame,
        sequence: u64,
        dispatch_generation: u64,
        phenotype: &alife_core::BrainPhenotype,
    ) {
        let lanes = frame.sensory().language_prior_neural_lanes();
        let (mut count, mut nonzero) = (0usize, 0usize);
        for a in phenotype.sensor_encoder().assignments() {
            if a.source_group() == alife_core::SensorEncoderSourceGroup::SemanticPrior {
                count += 1;
                let source = lanes[128 + usize::from(a.source_index())];
                let (lo, hi) = a.clamp_range();
                if (source * a.scale() + a.bias()).clamp(lo, hi) != a.bias().clamp(lo, hi) {
                    nonzero += 1;
                }
            }
        }
        self.record_decision_input(frame, sequence, dispatch_generation, count, nonzero);
    }

    pub fn prepare(
        &mut self,
        draft: PerceptionFrameDraft,
        sequence: ExperienceSequenceId,
    ) -> Result<PerceptionFrameDraft, alife_core::ScaffoldContractError> {
        self.prepare_inner(draft, sequence, true)
    }

    #[cfg(feature = "foundation-training")]
    pub fn prime(
        &mut self,
        draft: PerceptionFrameDraft,
        sequence: ExperienceSequenceId,
    ) -> Result<(), alife_core::ScaffoldContractError> {
        self.prepare_inner(draft, sequence, false).map(|_| ())
    }

    #[cfg(feature = "foundation-training")]
    pub fn prime_with_receipt(
        &mut self,
        draft: PerceptionFrameDraft,
        sequence: ExperienceSequenceId,
    ) -> Result<(), alife_core::ScaffoldContractError> {
        let (id, tick, started) = (draft.organism_id().raw(), draft.tick().raw(), Instant::now());
        self.prime(draft, sequence)?;
        let reason = if self.pending(id) { "pending_continue_unaided" } else { "no_pending" };
        self.metrics.prime_wait_ms += started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
        self.record_priming_status(id, tick, reason);
        Ok(())
    }

    #[cfg(feature = "foundation-training")]
    pub fn pending(&self, id: u64) -> bool {
        self.lives.get(&id).is_some_and(|l| l.pending.is_some())
    }

    fn prepare_inner(
        &mut self,
        draft: PerceptionFrameDraft,
        sequence: ExperienceSequenceId,
        consume: bool,
    ) -> Result<PerceptionFrameDraft, alife_core::ScaffoldContractError> {
        let (id, tick) = (draft.organism_id(), draft.tick());
        SemanticPriorRequest::new(id, sequence)?;
        if self.lives.get(&id.raw()).is_some_and(|l| l.suspended_resume.is_some()) {
            return Ok(draft);
        }
        if draft.sensor_profile() != alife_core::SensorProfile::GroundedTerrainVisionV1 {
            self.lives.entry(id.raw()).or_default().input_status = PriorInputStatus::UnsupportedProfile;
            return Ok(draft);
        }
        if self.dropout_seed.is_some_and(|seed| (seed ^ id.raw()).is_multiple_of(5)) {
            if consume {
                self.metrics.dropout_frames += 1;
            }
            self.lives.entry(id.raw()).or_default().input_status = PriorInputStatus::DeliberateDropout;
            return Ok(draft);
        }
        let life = self.lives.entry(id.raw()).or_default();
        let heard = heard_words(&draft);
        if !heard.is_empty() {
            life.recently_heard = Some((tick.raw(), heard));
        }
        if life.recently_heard.as_ref().is_some_and(|(at, _)| tick.raw().saturating_sub(*at) >= 32) {
            life.recently_heard = None;
        }
        let key = bounded_context(&draft, life.recently_heard.as_ref().map_or(&[], |(_, w)| w.as_slice()));
        if life.last_context != key {
            life.input_status = PriorInputStatus::Unavailable;
            life.last_context.clone_from(&key);
        }
        if let Some(provider) = self.deterministic.as_ref() {
            if !self.cache.contains_key(&key) {
                match provider.generate_prior(&key, false) {
                    Ok(output) if output.validate().is_ok() => {
                        if self.cache.len() >= 128 {
                            self.cache.pop_first();
                        }
                        self.cache.insert(key.clone(), output);
                        self.metrics.requests += 1;
                        self.metrics.validated_provider_replies += 1;
                    }
                    res => {
                        let err = res.err().unwrap_or_else(|| "deterministic prior failed output validation".into());
                        record_provider_failure(&mut self.metrics, id.raw(), tick.raw(), &key, err);
                        life.active = None;
                        life.input_status = PriorInputStatus::ProviderFailure;
                        if consume {
                            life.controller.record_relevant_exposure(false);
                        }
                        return draft.with_semantic_context(None);
                    }
                }
            }
        }
        if self.queue.is_none() && !self.frozen_recording && self.deterministic.is_none() {
            life.active = None;
            life.input_status = PriorInputStatus::Unavailable;
            if consume {
                life.controller.record_relevant_exposure(false);
            }
            return draft.with_semantic_context(None);
        }
        if let Some(pending) = life.pending.take() {
            let on_fail = |metrics: &mut SemanticPriorMetrics,
                           cache: &mut BTreeMap<String, LocalSlmPriorOutput>,
                           retry_not_before: &mut Option<Instant>,
                           life: &mut Life,
                           err: String| {
                record_provider_failure(metrics, id.raw(), tick.raw(), &pending.key, err);
                life.input_status = PriorInputStatus::ProviderFailure;
                life.active = None;
                cache.remove(&pending.key);
                *retry_not_before = Some(Instant::now() + PROVIDER_FAILURE_COOLDOWN);
            };
            match pending.reply.try_recv() {
                Ok(Ok(output)) => {
                    if let Err(err) = output.validate() {
                        on_fail(
                            &mut self.metrics,
                            &mut self.cache,
                            &mut self.retry_not_before,
                            life,
                            format!("invalid provider output: {err:?}"),
                        );
                        if consume {
                            life.controller.record_relevant_exposure(false);
                        }
                        return draft.with_semantic_context(None);
                    }
                    self.metrics.validated_provider_replies += 1;
                    self.retry_not_before = None;
                    if pending.unusable_hint_feedback {
                        if let Some(r) = self.metrics.unusable_hint_retries.iter_mut().rev().find(|r| {
                            r.organism == id.raw() && r.context == pending.key && r.replacement_output.is_none()
                        }) {
                            r.replacement_output_digest = Some(digest_json(&output));
                            r.replacement_output = Some(output.clone());
                        }
                    }
                    if pending.key != key {
                        self.metrics.stale_replies += 1;
                    }
                    if self.cache.get(&pending.key) != Some(&output) {
                        if self.cache.len() >= 128 && !self.cache.contains_key(&pending.key) {
                            self.cache.pop_first();
                        }
                        self.cache.insert(pending.key, output);
                        if let Some(parent) = self.cache_path.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        if let Ok(bytes) = serde_json::to_vec(&self.cache) {
                            let _ = std::fs::write(&self.cache_path, bytes);
                        }
                    }
                }
                Ok(Err(err)) => on_fail(&mut self.metrics, &mut self.cache, &mut self.retry_not_before, life, err),
                Err(TryRecvError::Empty) => {
                    let timeout = Duration::from_millis(self.queue.as_ref().map_or(30_000, |q| q.timeout_ms()));
                    if pending.submitted_at.elapsed() >= timeout {
                        self.metrics.prime_timeouts += 1;
                        on_fail(
                            &mut self.metrics,
                            &mut self.cache,
                            &mut self.retry_not_before,
                            life,
                            "local SLM prior asynchronous request timed out".into(),
                        );
                    } else {
                        life.pending = Some(pending);
                        life.input_status = PriorInputStatus::Pending;
                    }
                }
                Err(TryRecvError::Disconnected) => on_fail(
                    &mut self.metrics,
                    &mut self.cache,
                    &mut self.retry_not_before,
                    life,
                    "local SLM prior worker disconnected".into(),
                ),
            }
        }
        if life.pending.is_none() && life.input_status == PriorInputStatus::Pending {
            life.input_status = PriorInputStatus::Unavailable;
        }
        if life.active.as_ref().is_some_and(|(c, p, _)| c != &key || tick.raw() >= p.expires_at_tick.raw()) {
            life.active = None;
        }
        if life.active.is_none() {
            if let Some(output) = self.cache.get(&key) {
                let usable = has_usable_hints(output);
                if !usable
                    && self.reported_empty_contexts.len() < MAX_UNUSABLE_RETRY_CONTEXTS
                    && self.reported_empty_contexts.insert(key.clone())
                {
                    record_provider_failure(
                        &mut self.metrics,
                        id.raw(),
                        tick.raw(),
                        &key,
                        "schema-valid semantic prior supplied no usable hints".into(),
                    );
                }
                if !consume {
                    life.input_status = if usable { PriorInputStatus::Delivered } else { PriorInputStatus::EmptyHints };
                    if let Some(queue) = self.queue.as_ref().filter(|_| {
                        !self.frozen_recording
                            && self.metrics.rich_information_required
                            && !usable
                            && life.controller.developmental_gain() > 0.0
                            && life.pending.is_none()
                            && self.retry_not_before.is_none_or(|at| Instant::now() >= at)
                            && self.unusable_retry_contexts.len() < MAX_UNUSABLE_RETRY_CONTEXTS
                            && self.unusable_retry_contexts.insert(key.clone())
                    }) {
                        push_bounded(
                            &mut self.metrics.unusable_hint_retries,
                            PriorUnusableHintRetry {
                                organism: id.raw(),
                                tick: tick.raw(),
                                context: key.clone(),
                                context_digest: blake3::hash(key.as_bytes()).to_hex().to_string(),
                                previous_output: output.clone(),
                                previous_output_digest: digest_json(output),
                                feedback: CA27_UNUSABLE_HINT_FEEDBACK.into(),
                                feedback_version: CA27_UNUSABLE_HINT_FEEDBACK_VERSION.into(),
                                replacement_output: None,
                                replacement_output_digest: None,
                            },
                        );
                        submit_queue_request(
                            queue,
                            &mut self.next_request,
                            &mut self.metrics,
                            &mut self.retry_not_before,
                            life,
                            id.raw(),
                            tick.raw(),
                            &key,
                            true,
                        )?;
                    }
                    return Ok(draft);
                }
                let slots: Vec<u16> = BASIC_VOCABULARY_V1
                    .iter()
                    .filter_map(|(_, c)| (lexicon_slot_salience(output, *c) > 0.0).then_some(*c))
                    .collect();
                if !slots.is_empty() {
                    let packet =
                        life.controller.issue_packet(SemanticPriorRequest::new(id, sequence)?, tick, slots, false)?;
                    push_bounded(
                        &mut self.metrics.deliveries,
                        PriorDelivery {
                            organism: id.raw(),
                            sequence: sequence.raw(),
                            issued_tick: tick.raw(),
                            expires_tick: packet.expires_at_tick.raw(),
                            context_digest: blake3::hash(key.as_bytes()).to_hex().to_string(),
                            output_digest: digest_json(output),
                            gain: packet.plasticity_modulation,
                        },
                    );
                    life.active = Some((key.clone(), packet, output.clone()));
                    self.metrics.cache_hits += 1;
                } else if consume {
                    self.metrics.empty_hint_frames += 1;
                    life.input_status = PriorInputStatus::EmptyHints;
                }
            } else if let Some(queue) = self.queue.as_ref().filter(|_| {
                !self.frozen_recording
                    && life.pending.is_none()
                    && self.retry_not_before.is_none_or(|at| Instant::now() >= at)
                    && life
                        .last_request
                        .as_ref()
                        .is_none_or(|(c, at)| c != &key || tick.raw().saturating_sub(*at) >= 128)
            }) {
                submit_queue_request(
                    queue,
                    &mut self.next_request,
                    &mut self.metrics,
                    &mut self.retry_not_before,
                    life,
                    id.raw(),
                    tick.raw(),
                    &key,
                    false,
                )?;
            }
        }
        if self.frozen_recording
            && life.active.is_none()
            && !self.cache.contains_key(&key)
            && self.reported_empty_contexts.len() < MAX_UNUSABLE_RETRY_CONTEXTS
            && self.reported_empty_contexts.insert(key.clone())
        {
            record_provider_failure(
                &mut self.metrics,
                id.raw(),
                tick.raw(),
                &key,
                "recorded prior has no exact current-context entry".into(),
            );
            life.input_status = PriorInputStatus::Unavailable;
        }
        let context = life.active.as_ref().map(|(_, packet, output)| {
            if consume {
                self.metrics.delivered_frames += 1;
            }
            life.input_status = if packet.plasticity_modulation > 0.0 {
                PriorInputStatus::Delivered
            } else {
                PriorInputStatus::DevelopmentalGainZero
            };
            SemanticContextRef {
                feature_flags: ContextFeatureFlags::NONE,
                confidence: Confidence(packet.plasticity_modulation),
                compressed_codes: packet
                    .lexicon_bias_slots
                    .iter()
                    .map(|slot| CompressedSemanticCode {
                        codebook_id: 1,
                        code: u32::from(*slot),
                        salience: NormalizedScalar(lexicon_slot_salience(output, *slot)),
                    })
                    .collect(),
                salience: Vec::new(),
            }
        });
        if consume {
            life.controller.record_relevant_exposure(context.is_some());
        }
        draft.with_semantic_context(context)
    }

    pub fn snapshot(&self, id: u64) -> Result<Option<Vec<u8>>, alife_core::ScaffoldContractError> {
        let Some(life) = self.lives.get(&id) else { return Ok(None) };
        if let Some(bytes) = &life.suspended_resume {
            return Ok(Some(bytes.clone()));
        }
        let state = PriorResume {
            schema: 1,
            provider: self.metrics.provider_identity.clone(),
            controller: life.controller.clone(),
            active: life.active.clone(),
            last_request: life.last_request.clone(),
            recently_heard: life.recently_heard.clone(),
            next_request: self.next_request,
            pending_request: life.pending.is_some(),
        };
        let bytes =
            serde_json::to_vec(&state).map_err(|_| alife_core::ScaffoldContractError::InvalidSparseProjectionSchema)?;
        if bytes.len() > 16_384 {
            return Err(alife_core::ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        Ok(Some(bytes))
    }

    pub fn restore_life(&mut self, id: u64, tick: u64, bytes: &[u8]) -> Result<(), alife_core::ScaffoldContractError> {
        self.restore_life_options(id, tick, bytes, false)
    }

    pub fn restore_life_preserving_disabled(
        &mut self,
        id: u64,
        tick: u64,
        bytes: &[u8],
    ) -> Result<(), alife_core::ScaffoldContractError> {
        self.restore_life_options(id, tick, bytes, true)
    }

    fn restore_life_options(
        &mut self,
        id: u64,
        tick: u64,
        bytes: &[u8],
        preserve_disabled: bool,
    ) -> Result<(), alife_core::ScaffoldContractError> {
        use alife_core::Validate;
        let inv = || alife_core::ScaffoldContractError::InvalidSparseProjectionSchema;
        if bytes.len() > 16_384 {
            return Err(inv());
        }
        let state: PriorResume = serde_json::from_slice(bytes).map_err(|_| inv())?;
        if state.schema != 1
            || state.provider.is_empty()
            || state.provider.len() > 256
            || state.next_request == 0
            || state.controller.consecutive_passing_probes() > alife_semantic::PASSING_PROBES_TO_ZERO
            || state.last_request.as_ref().is_some_and(|(k, t)| k.len() > 768 || *t > tick)
            || state
                .recently_heard
                .as_ref()
                .is_some_and(|(t, w)| *t > tick || w.len() > 6 || w.iter().any(|w| w.len() > 24))
        {
            return Err(inv());
        }
        state.controller.validate_resume(alife_core::Tick(tick))?;
        if let Some((key, packet, output)) = &state.active {
            packet.validate_contract()?;
            output.validate()?;
            if key.len() > 768 || packet.issued_at_tick.raw() > tick || packet.request.organism_id.raw() != id {
                return Err(inv());
            }
        }
        if preserve_disabled && (self.metrics.backend != "off" || self.queue.is_some() || self.deterministic.is_some())
        {
            return Err(inv());
        }
        self.next_request = self.next_request.max(state.next_request);
        if preserve_disabled {
            self.lives.insert(
                id,
                Life { suspended_resume: Some(bytes.to_vec()), controller: state.controller, ..Default::default() },
            );
            return Ok(());
        }
        let swapped = state.provider != self.metrics.provider_identity;
        if swapped {
            record_provider_failure(
                &mut self.metrics,
                id,
                tick,
                "provider swap",
                "semantic prior provider changed; discarded previous provider hints".into(),
            );
        }
        self.lives.insert(
            id,
            Life {
                suspended_resume: None,
                controller: state.controller,
                pending: None,
                active: (!swapped).then_some(state.active).flatten(),
                last_request: (!(state.pending_request || swapped)).then_some(state.last_request).flatten(),
                recently_heard: state.recently_heard,
                last_context: String::new(),
                input_status: PriorInputStatus::Unavailable,
            },
        );
        Ok(())
    }

    pub fn retain_lives<T>(&mut self, live: &BTreeMap<u64, T>) {
        self.lives.retain(|id, _| live.contains_key(id));
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_queue_request(
    queue: &LocalSlmPriorAsyncQueue,
    next_request: &mut u64,
    metrics: &mut SemanticPriorMetrics,
    retry_not_before: &mut Option<Instant>,
    life: &mut Life,
    id: u64,
    tick: u64,
    key: &str,
    retry: bool,
) -> Result<(), alife_core::ScaffoldContractError> {
    let req = LocalSlmPriorRequest { request_id: *next_request, prompt: key.to_string() };
    let res = if retry { queue.submit_unusable_hint_retry(req) } else { queue.submit(req) };
    match res {
        Ok(reply) => {
            *next_request = next_request.checked_add(1).ok_or(alife_core::ScaffoldContractError::InvalidId)?;
            life.pending = Some(Pending {
                key: key.to_string(),
                reply,
                unusable_hint_feedback: retry,
                submitted_at: Instant::now(),
            });
            life.last_request = Some((key.to_string(), tick));
            metrics.requests += 1;
            if retry {
                metrics.unusable_hint_retry_requests += 1;
            }
            life.input_status = PriorInputStatus::Pending;
        }
        Err(err) => {
            let label = if retry { "unusable-hint retry submit" } else { "submit" };
            record_provider_failure(metrics, id, tick, key, format!("local SLM prior {label} failed: {err:?}"));
            life.input_status = PriorInputStatus::ProviderFailure;
            *retry_not_before = Some(Instant::now() + PROVIDER_FAILURE_COOLDOWN);
        }
    }
    Ok(())
}

fn context_builder_source(source: &str) -> &str {
    let start = source.rfind("\nfn bounded_context(").expect("context builder exists");
    let end = source[start..].find("\nfn lexicon_slot_salience(").expect("context builder end exists") + start;
    &source[start..end]
}

fn provider_identity(backend: &str, backend_config: &str, context_contract: &str) -> String {
    let identity = format!(
        "{backend}:{backend_config}:{context_contract}:{}:{}:{}:{}:{}",
        blake3::hash(include_bytes!("../../../alife_semantic/src/local_slm_prior.rs")).to_hex(),
        blake3::hash(include_bytes!("../../../alife_semantic/src/luna_prior.rs")).to_hex(),
        blake3::hash(include_bytes!("../../../alife_semantic/src/recorded_prior.rs")).to_hex(),
        blake3::hash(include_bytes!("../../../alife_semantic/src/deterministic_prior.rs")).to_hex(),
        blake3::hash(include_bytes!("semantic_prior.rs")).to_hex()
    );
    blake3::hash(identity.as_bytes()).to_hex().to_string()
}

pub(super) fn context_contract() -> String {
    format!(
        "grounded-terrain-language-prior-v1:{}:{}",
        blake3::hash(context_builder_source(include_str!("semantic_prior.rs")).as_bytes()).to_hex(),
        digest_json(&BASIC_VOCABULARY_V1)
    )
}

fn load_live_cache(
    path: &std::path::Path,
    expected_model: &str,
    error: &mut Option<String>,
) -> BTreeMap<String, LocalSlmPriorOutput> {
    let loaded = (|| {
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
            Err(e) => return Err(format!("prior cache unavailable: {e}")),
        };
        if meta.len() > 256 * 1024 {
            return Err("prior cache exceeds byte bound".into());
        }
        let bytes = std::fs::read(path).map_err(|e| format!("prior cache read failed: {e}"))?;
        let cache: BTreeMap<String, LocalSlmPriorOutput> =
            serde_json::from_slice(&bytes).map_err(|e| format!("prior cache parse failed: {e}"))?;
        if cache.len() > 128
            || cache.iter().any(|(k, o)| {
                LocalSlmPriorRequest { request_id: 1, prompt: k.clone() }.validate(768).is_err()
                    || o.validate().is_err()
                    || o.model != expected_model
            })
        {
            return Err("prior cache failed bounded output validation".into());
        }
        Ok(cache)
    })();
    loaded.unwrap_or_else(|e| {
        *error = Some(e);
        BTreeMap::new()
    })
}

fn heard_words(draft: &PerceptionFrameDraft) -> Vec<String> {
    draft
        .sensory()
        .language_context
        .heard_tokens
        .iter()
        .flatten()
        .take(6)
        .map(|h| {
            BASIC_VOCABULARY_V1
                .iter()
                .find(|(_, c)| u32::from(*c) == h.token_id)
                .map_or_else(|| format!("symbol{}", h.token_id), |(w, _)| (*w).to_string())
        })
        .collect()
}

fn bounded_context(draft: &PerceptionFrameDraft, words: &[String]) -> String {
    // Coarse grounded features only; no entity IDs, GPS, legal choices, weights,
    // hidden food locations or teacher goal are available to the provider.
    let mut context = format!(
        "heard words {}; hunger {}; tiredness {}; ",
        words.join(" "),
        if draft.homeostasis().drives.hunger > 0.5 { "high" } else { "low" },
        if draft.homeostasis().drives.fatigue > 0.3 { "high" } else { "low" }
    );
    context.push_str(&format!(
        "smells chemical levels {:.1},{:.1},{:.1}; feels contact pressure {:.1} grip {:.1}; ",
        draft.sensory().channels.smell_chemistry[0],
        draft.sensory().channels.smell_chemistry[1],
        draft.sensory().channels.smell_chemistry[2],
        draft.sensory().channels.tactile_contact[0],
        draft.sensory().channels.tactile_contact[2]
    ));
    for slot in draft.grounded_object_slots().iter().take(2) {
        context.push_str(&format!(
            "sees object color {:.1},{:.1},{:.1} shape {:.1},{:.1},{:.1} chemical {:.1},{:.1},{:.1}; ",
            slot.color[0],
            slot.color[1],
            slot.color[2],
            slot.shape[0],
            slot.shape[1],
            slot.shape[2],
            slot.chemical[0],
            slot.chemical[1],
            slot.chemical[2]
        ));
    }
    if draft.sensory().channels.visual_affordance.iter().any(|range| *range < 0.15) {
        context.push_str("sees nearby terrain surface");
    }
    context
}

fn lexicon_slot_salience(output: &LocalSlmPriorOutput, slot: u16) -> f32 {
    BASIC_VOCABULARY_V1.iter().find(|(_, c)| *c == slot).map_or(0.0, |(word, _)| {
        output.lexicon_associations.iter().filter(|a| a.token == *word).map(|a| a.salience).fold(0.0, f32::max)
    })
}

fn has_usable_hints(output: &LocalSlmPriorOutput) -> bool {
    BASIC_VOCABULARY_V1.iter().any(|(_, c)| lexicon_slot_salience(output, *c) > 0.0)
}

fn digest_json(value: &impl serde::Serialize) -> String {
    blake3::hash(&serde_json::to_vec(value).expect("typed prior receipt serializes")).to_hex().to_string()
}

fn push_bounded<T>(receipts: &mut VecDeque<T>, receipt: T) {
    if receipts.len() >= MAX_RECEIPTS {
        receipts.pop_front();
    }
    receipts.push_back(receipt);
}

fn record_provider_failure(metrics: &mut SemanticPriorMetrics, organism: u64, tick: u64, key: &str, error: String) {
    let error: String = error.chars().take(512).collect();
    eprintln!("warning: semantic prior unavailable; continuing unaided: {error}");
    metrics.failures += 1;
    metrics.last_error = Some(error.clone());
    push_bounded(
        &mut metrics.provider_failures,
        PriorProviderFailure {
            organism,
            tick,
            context_digest: blake3::hash(key.as_bytes()).to_hex().to_string(),
            error,
        },
    );
}

#[cfg(all(test, feature = "foundation-training"))]
mod tests {
    use super::*;
    use alife_core::{HomeostaticSnapshot, OrganismId, PerceptionContextBlock, SensorProfile, Tick, Vec3f};

    fn make_draft(with_teacher: bool, food_x: f32) -> PerceptionFrameDraft {
        let learner = OrganismId(5);
        let mut b = alife_world::HeadlessScenarioBuilder::new(77).agent("learner", learner, Vec3f::ZERO).food(
            "food",
            Vec3f::new(food_x, 0.0, 0.0),
            0.8,
        );
        if with_teacher {
            b = b.social_agent("teacher", OrganismId(6), Vec3f::new(-2.0, 0.0, 0.0), 0.75);
        }
        let mut w = b.build().unwrap();
        if with_teacher {
            let tid = w.entity_id("teacher").unwrap();
            w.grounded_teacher_actor(tid)
                .unwrap()
                .speak(
                    &mut w,
                    Some(learner),
                    vec![alife_core::LanguageTokenId::new(1).unwrap()],
                    alife_core::TeacherPerceptionChannel::Hearing,
                )
                .unwrap();
        }
        w.perception_frame_draft(
            learner,
            Tick::ZERO,
            SensorProfile::GroundedTerrainVisionV1,
            HomeostaticSnapshot::baseline(Tick::ZERO),
        )
        .unwrap()
    }

    fn output() -> LocalSlmPriorOutput {
        LocalSlmPriorOutput {
            schema: "alife.ca27.local_slm_prior_output.v1".into(),
            schema_version: 1,
            model: "test-prior".into(),
            salience_labels: vec!["near".into()],
            context_summary: "nearby observation".into(),
            lexicon_associations: vec![alife_semantic::SlmLexiconAssociation { token: "eat".into(), salience: 0.5 }],
            perception_tags: vec!["near".into()],
            can_issue_actions: false,
            can_rewrite_weights: false,
            can_bypass_arbitration: false,
            hidden_vector_injection: false,
            bounded_context_only: true,
        }
    }

    struct FixtureProvider;
    impl alife_semantic::BoundedSlmPriorProvider for FixtureProvider {
        fn generate_prior(&self, _: &str, _: bool) -> Result<LocalSlmPriorOutput, String> {
            Err("CPU fixture provider unavailable".into())
        }
    }

    fn prior() -> RuntimeSemanticPrior {
        let mut p = RuntimeSemanticPrior::empty(
            SemanticPriorMetrics { provider_identity: "synthetic-cpu-provider".into(), ..Default::default() },
            None,
            Some(5),
        );
        p.queue = Some(
            LocalSlmPriorAsyncQueue::with_provider(LlamaCppSlmPriorConfig::default(), Box::new(FixtureProvider))
                .unwrap(),
        );
        p.cache_path = std::env::temp_dir().join("alife-semantic-receipt-unused-cache.json");
        p
    }

    fn pending_result(
        p: &mut RuntimeSemanticPrior,
        key: &str,
        res: Option<Result<LocalSlmPriorOutput, String>>,
        timeout: bool,
    ) -> std::sync::mpsc::Sender<Result<LocalSlmPriorOutput, String>> {
        let (tx, rx) = std::sync::mpsc::channel();
        if let Some(r) = res {
            tx.send(r).unwrap();
        }
        let life = p.lives.entry(5).or_default();
        life.pending = Some(Pending {
            key: key.into(),
            reply: rx,
            unusable_hint_feedback: false,
            submitted_at: Instant::now() - if timeout { Duration::from_secs(300) } else { Duration::ZERO },
        });
        life.last_request = Some((key.into(), 0));
        tx
    }

    #[test]
    fn ordinary_teacher_hearing_is_independent_of_private_lexicon_associations() {
        let draft = make_draft(true, 3.0);
        let base = draft.sensory().language_prior_neural_lanes();
        assert!(
            base[..128].iter().any(|&v| v != 0.0)
                && base[128..].iter().all(|&v| v == 0.0)
                && !draft.grounded_object_slots().is_empty()
        );
        let heard: Vec<_> = draft.sensory().language_context.heard_tokens.iter().flatten().collect();
        assert_eq!(heard.len(), 1);
        assert_eq!(heard[0].token_id, 1);
        let positive = output();
        let mut invalid_empty = positive.clone();
        invalid_empty.lexicon_associations.clear();
        assert!(invalid_empty.validate().is_err());
        let mut zero = positive.clone();
        zero.lexicon_associations[0].salience = 0.0;
        zero.validate().unwrap();
        assert!(!has_usable_hints(&zero) && has_usable_hints(&positive));
        for (out, exp_ready, exp_codes) in [(zero, false, 0), (positive, true, 1)] {
            let mut p = prior();
            p.dropout_seed = None;
            p.cache.insert(bounded_context(&draft, &heard_words(&draft)), out);
            let prep = p.prepare(draft.clone(), ExperienceSequenceId(1)).unwrap();
            assert_eq!((p.ready(5), p.metrics.requests, p.metrics.decision_frames), (exp_ready, 0, 0));
            assert_eq!(prep.sensory().language_context, draft.sensory().language_context);
            let frame = prep.finalize(PerceptionContextBlock::empty()).unwrap();
            let lanes = frame.sensory().language_prior_neural_lanes();
            assert_eq!(&lanes[..128], &base[..128]);
            assert_eq!(lanes[128..].iter().filter(|&&v| v != 0.0).count(), exp_codes * 8);
            assert_eq!(frame.sensory().semantic_context.as_ref().map_or(0, |c| c.compressed_codes.len()), exp_codes);
        }
    }

    #[test]
    fn every_provider_failure_preserves_ordinary_hearing_and_can_recover() {
        for case in
            ["provider", "parse", "timeout", "disconnect", "invalid_schema", "nonfinite_hint", "forbidden_action"]
        {
            let draft = make_draft(true, 1.0);
            let key = bounded_context(&draft, &heard_words(&draft));
            let mut p = prior();
            p.require_rich_information();
            let res = match case {
                "provider" => Some(Err("provider unavailable".into())),
                "parse" => Some(Err("invalid provider JSON".into())),
                "timeout" | "disconnect" => None,
                _ => {
                    let mut inv = output();
                    match case {
                        "invalid_schema" => inv.schema_version = 0,
                        "nonfinite_hint" => inv.lexicon_associations[0].salience = f32::NAN,
                        "forbidden_action" => inv.can_issue_actions = true,
                        _ => unreachable!(),
                    }
                    Some(Ok(inv))
                }
            };
            let tx = pending_result(&mut p, &key, res, case == "timeout");
            if case == "disconnect" {
                drop(tx);
            }
            let prep = p.prepare(draft.clone(), ExperienceSequenceId(1)).unwrap();
            assert_eq!(prep.sensory().language_context, draft.sensory().language_context, "{case}");
            assert!(prep.sensory().semantic_context.is_none() && p.metrics.failures == 1, "{case}");
            let frame = prep.finalize(PerceptionContextBlock::empty()).unwrap();
            p.record_decision_input(&frame, 1, 1, 128, 0);
            assert_eq!(
                (p.metrics.decision_frames_without_prior, p.metrics.decision_frames_with_heard_language),
                (1, 1)
            );
            pending_result(&mut p, &key, Some(Ok(output())), false);
            assert!(p.prepare(draft, ExperienceSequenceId(2)).unwrap().sensory().semantic_context.is_some(), "{case}");
        }
    }

    #[test]
    fn provider_swap_discards_old_hints_but_preserves_validated_developmental_state() {
        let orig = make_draft(false, 1.0);
        let mut src = prior();
        src.require_rich_information();
        assert!(src.prepare(orig.clone(), ExperienceSequenceId(0)).is_err());
        assert!(src.restore_life(5, 0, b"invalid checkpoint").is_err());
        src.metrics.provider_identity = "old-provider".into();
        src.cache.insert(bounded_context(&orig, &[]), output());
        src.prepare(orig, ExperienceSequenceId(1)).unwrap();
        src.lives.get_mut(&5).unwrap().controller.record_relevant_exposure(false);
        let exp = src.lives[&5].controller.unaided_exposures();
        src.next_request = 7;
        let bytes = src.snapshot(5).unwrap().unwrap();
        let mut rep = prior();
        let next = rep.next_request;
        assert!(rep.restore_life_preserving_disabled(5, 0, &bytes).is_err());
        assert_eq!(rep.next_request, next);
        assert!(!rep.lives.contains_key(&5));
        rep.metrics.provider_identity = "new-provider".into();
        rep.restore_life(5, 0, &bytes).unwrap();
        assert!(rep.lives[&5].active.is_none() && rep.lives[&5].last_request.is_none());
        assert_eq!((rep.lives[&5].controller.unaided_exposures(), rep.metrics.failures), (exp, 1));
        assert!(rep.restore_life(5, 0, b"corrupt checkpoint").is_err());
    }

    #[test]
    fn on_off_save_on_preserves_prior_developmental_state_without_delivering_hints() {
        let orig = make_draft(false, 1.0);
        let mut on = prior();
        on.require_rich_information();
        on.cache.insert(bounded_context(&orig, &[]), output());
        on.prepare(orig.clone(), ExperienceSequenceId(1)).unwrap();
        let c = &mut on.lives.get_mut(&5).unwrap().controller;
        for _ in 0..130 {
            c.record_relevant_exposure(false);
        }
        c.record_unaided_probe(1.0).unwrap();
        let before = c.clone();
        let bytes = on.snapshot(5).unwrap().unwrap();
        let mut off = prior();
        off.queue = None;
        off.dropout_seed = None;
        off.metrics.backend = "off".into();
        off.metrics.provider_identity = "off-state-carrier".into();
        off.restore_life(5, 0, &bytes).unwrap();
        assert_eq!(off.lives[&5].controller, before);
        assert!(off.prepare(orig, ExperienceSequenceId(2)).unwrap().sensory().semantic_context.is_none());
        let preserved = off.lives[&5].controller.clone();
        let bytes2 = off.snapshot(5).unwrap().unwrap();
        let mut re = prior();
        re.restore_life(5, 0, &bytes2).unwrap();
        assert_eq!(re.lives[&5].controller, preserved);
        assert!(
            re.lives[&5].active.is_none()
                && re.lives[&5].controller.developmental_gain() == before.developmental_gain()
        );
    }
}
