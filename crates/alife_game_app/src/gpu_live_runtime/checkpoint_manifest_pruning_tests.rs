//! Each new exact manifest retains current roots without deleting older saves.
use super::*;
use alife_world::persistence::{AssetKind, AssetManifestEntry, AssetPresence};
use std::time::Duration;

#[cfg(feature = "gpu-tests")]
fn gameplay_perception_matches(
    left: &alife_core::PerceptionFrame,
    right: &alife_core::PerceptionFrame,
) -> bool {
    let mut left_sensory = left.sensory().clone();
    let mut right_sensory = right.sensory().clone();
    for sensory in [&mut left_sensory, &mut right_sensory] {
        if sensory.semantic_context.as_ref().is_some_and(|context| {
            context.confidence.0 == 0.0
                && context.feature_flags == alife_core::ContextFeatureFlags::NONE
                && context.salience.is_empty()
        }) {
            sensory.semantic_context = None;
        }
    }
    left.organism_id() == right.organism_id()
        && left.tick() == right.tick()
        && left.profile_provenance() == right.profile_provenance()
        && left.body() == right.body()
        && left.homeostasis() == right.homeostasis()
        && left.grounded_object_slots() == right.grounded_object_slots()
        && left.candidates() == right.candidates()
        && left.context() == right.context()
        && left_sensory == right_sensory
}

#[cfg(feature = "gpu-tests")]
fn gameplay_response_matches(
    left: &alife_core::ExperiencePatch,
    right: &alife_core::ExperiencePatch,
) -> bool {
    use alife_core::DecisionEvidence;
    let evidence_matches = match (&left.decision().evidence, &right.decision().evidence) {
        (
            DecisionEvidence::NeuralClosedLoopGpu(left),
            DecisionEvidence::NeuralClosedLoopGpu(right),
        ) => {
            let mut left = *left;
            left.base_digest = right.base_digest;
            left.frame_digest = right.frame_digest;
            left == *right
        }
        (left, right) => left == right,
    };
    let mut cognitive = left.pre_action().cognitive_context.clone();
    if let (Some(left), Some(right)) = (&mut cognitive, &right.pre_action().cognitive_context) {
        left.prediction.source_digest = right.prediction.source_digest;
        if let (Some(left), Some(right)) =
            (&mut left.cognitive_projection, &right.cognitive_projection)
        {
            left.base_frame_digest = right.base_frame_digest;
            for (left, right) in left.candidates.iter_mut().zip(&right.candidates) {
                left.prediction.source_digest = right.prediction.source_digest;
            }
        }
    }
    let mut prediction_target = left.prediction_target().cloned();
    if let (Some(left), Some(right)) = (&mut prediction_target, right.prediction_target()) {
        left.source_digest = right.source_digest;
    }
    left.header() == right.header()
        && left.pre_action().genome_id == right.pre_action().genome_id
        && left.pre_action().genome_schema_version == right.pre_action().genome_schema_version
        && left.pre_action().development_state == right.pre_action().development_state
        && gameplay_perception_matches(
            left.pre_action().perception(),
            right.pre_action().perception(),
        )
        && left.decision().selected_action == right.decision().selected_action
        && left.decision().selected_bundle == right.decision().selected_bundle
        && left.decision().confidence == right.decision().confidence
        && evidence_matches
        && cognitive == right.pre_action().cognitive_context
        && prediction_target.as_ref() == right.prediction_target()
        && left.outcome() == right.outcome()
        && left.cognitive_work() == right.cognitive_work()
}

fn fixture(label: &str) -> (PathBuf, GpuLiveBrainRuntime, AssetManifestEntry) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../target/founder-training-evidence/manifest-roots-{}-{label}",
        std::process::id()
    ));
    assert!(
        !root.exists(),
        "preserve prior manifest regression evidence"
    );
    let asset_root = root.join("assets");
    std::fs::create_dir_all(&asset_root).unwrap();
    let marker_bytes = b"ordinary non-neural asset retained across checkpoints";
    std::fs::write(asset_root.join("ordinary-marker.txt"), marker_bytes).unwrap();
    let marker = AssetManifestEntry {
        asset_id: "ordinary-marker".to_string(),
        kind: AssetKind::Other,
        relative_path: "ordinary-marker.txt".to_string(),
        digest: PortableAssetDigest::for_bytes(marker_bytes),
        presence: AssetPresence::Required,
        schema_version: 1,
        size_bytes: Some(marker_bytes.len() as u64),
        provenance: Some("independent non-neural fixture asset".to_string()),
    };
    let mut assets = AssetManifest::empty();
    assets.entries.push(marker.clone());
    let readiness = label == "readiness";
    let world_seed = if readiness { 539_363_617 } else { 31_117 };
    let founder = if readiness {
        crate::NewGameFounderSelection::N2048Candidate {
            asset_path: std::env::var_os("ALIFE_READINESS_FOUNDER_ASSET")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                        "../../assets/founders/terrain-care-n2048-v3/trained.alife-foundation",
                    )
                }),
        }
    } else {
        crate::NewGameFounderSelection::BuiltinNano512
    };
    // The launch request uses the canonical base configuration. The explicit
    // founder selection sets the resident class during New Game staging.
    let mut config = RuntimeConfig::deterministic_default(world_seed, BrainScaleTier::Nano512);
    config.features.gpu_backend_enabled = true;
    let mut runtime = crate::create_canonical_new_game_runtime_with_founder(
        crate::CanonicalNewGameLaunchRequest {
            world_seed,
            population: if label == "readiness" { 1 } else { 4 },
            disable_age_death: false,
            save_path: root.join("live.json"),
            asset_root,
            config,
            assets,
        },
        founder,
    )
    .unwrap()
    .runtime;
    println!(
        "MANIFEST_ROOTS_GPU_ADAPTER={} EVIDENCE={}",
        runtime.authority_telemetry().adapter,
        root.display()
    );
    if !readiness {
        assert!(matches!(
            runtime.tick_outcome().unwrap(),
            GpuLiveTickOutcome::Progressed(_)
        ));
    }
    (root, runtime, marker)
}

fn capture(runtime: &mut GpuLiveBrainRuntime) -> PortableSaveFile {
    let tick = runtime.world.tick();
    runtime.request_exact_population_checkpoint().unwrap();
    let deadline = Instant::now() + Duration::from_secs(90);
    while !runtime.persistence_idle_for_shutdown() {
        assert!(
            Instant::now() < deadline,
            "{}",
            runtime.persistence_shutdown_diagnostics()
        );
        runtime.poll_persistence_for_shutdown().unwrap();
        thread::sleep(Duration::from_millis(1));
    }
    let save = runtime
        .checkpoint_durability
        .as_ref()
        .unwrap()
        .published
        .save
        .clone();
    assert_eq!(save.world.tick, tick);
    save
}

fn neural_roots(save: &PortableSaveFile) -> BTreeSet<String> {
    save.creatures
        .iter()
        .flat_map(|creature| {
            creature
                .gpu_brain
                .as_ref()
                .unwrap()
                .asset_references()
                .into_iter()
                .map(|asset| asset.asset_id.clone())
        })
        .collect()
}

fn writer_ids(save: &PortableSaveFile) -> BTreeSet<String> {
    // These entries are emitted by the actual writer in this controlled fixture.
    // Library tests separately cover ambiguous or forged ownership metadata.
    save.assets
        .entries
        .iter()
        .filter(|entry| {
            entry
                .provenance
                .as_deref()
                .is_some_and(|value| value.starts_with("gpu-checkpoint:"))
        })
        .map(|entry| entry.asset_id.clone())
        .collect()
}

fn restore_retained(
    live: &GpuLiveBrainRuntime,
    path: &Path,
    asset_root: &Path,
    expected: &PortableSaveFile,
    marker: &AssetManifestEntry,
) {
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(path, asset_root).unwrap();
    assert_eq!(&loaded.save, expected);
    assert!(loaded.save.assets.entries.contains(marker));
    loaded.save.validate_with_asset_root(asset_root).unwrap();
    let restored = GpuLiveBrainRuntime::restore_loaded_save(
        live.new_staging_like_live().unwrap(),
        manifest,
        loaded,
        expected.deterministic_seed,
        expected.config.brain_class,
    )
    .unwrap();
    assert_eq!(restored.world.tick(), expected.world.tick);
    assert_eq!(restored.residents.len(), 4);
    assert_eq!(restored.memories.len(), 4);
    assert_eq!(restored.topologies.len(), 4);
    restored.world.validate_organism_bindings().unwrap();
    restored.backend.ensure_neural_actions_available().unwrap();
    drop(restored);
}

fn assert_current_roots_and_retained_generation(label: &str) {
    let (root, mut runtime, marker) = fixture(label);
    let asset_root = root.join("assets");
    let first = capture(&mut runtime);
    let first_path = root.join("retained-first.json");
    GpuDurableSaveManifest::publish_snapshot(&first_path, &asset_root, &first).unwrap();
    assert!(matches!(
        runtime.tick_outcome().unwrap(),
        GpuLiveTickOutcome::Progressed(_)
    ));
    let second = capture(&mut runtime);
    assert!(second.world.tick > first.world.tick);
    let first_roots = neural_roots(&first);
    let second_roots = neural_roots(&second);
    let obsolete = first_roots
        .difference(&second_roots)
        .cloned()
        .collect::<BTreeSet<_>>();
    let shared = first_roots
        .intersection(&second_roots)
        .cloned()
        .collect::<BTreeSet<_>>();
    assert!(
        !obsolete.is_empty(),
        "the real tick must change at least one neural asset"
    );
    assert!(
        !shared.is_empty(),
        "unchanged content-addressed roots must also be exercised"
    );
    assert!(obsolete.is_subset(&writer_ids(&first)));

    let second_path = root.join("retained-second.json");
    GpuDurableSaveManifest::publish_snapshot(&second_path, &asset_root, &second).unwrap();
    // Restore and drop each staging runtime serially. Neither save's CAS files
    // are deleted, rewritten, or replaced by a test fixture.
    restore_retained(&runtime, &first_path, &asset_root, &first, &marker);
    restore_retained(&runtime, &second_path, &asset_root, &second, &marker);
    for entry in &first.assets.entries {
        assert!(asset_root.join(&entry.relative_path).exists());
    }
    let manifested = writer_ids(&second);
    println!("MANIFEST_ROOTS kind=Async old={} current={} obsolete={} shared={} manifest={} old_and_new_gpu_restore=true",
        first_roots.len(), second_roots.len(), obsolete.len(), shared.len(), manifested.len());
    assert_eq!(
        manifested, second_roots,
        "new manifest must contain exactly current neural roots"
    );
    assert!(obsolete.is_disjoint(&manifested));
    assert!(shared.is_subset(&manifested));
}

#[test]
fn async_checkpoint_manifest_drops_stale_roots_and_preserves_old_save() {
    assert_current_roots_and_retained_generation("async");
}

#[test]
fn readiness_resume_preserves_external_actors_toys_and_private_prior() {
    let (root, mut runtime, _marker) = fixture("readiness");
    let organism = runtime.world.organism_entity_ids()[0].0;
    let position = runtime.world.object_snapshots()[0].position;
    let teacher = runtime
        .world
        .spawn_social_agent("readiness-teacher", OrganismId(9000001), position, 0.75)
        .unwrap();
    runtime
        .world
        .spawn_toy("readiness-ball", position, true)
        .unwrap();
    runtime
        .world
        .spawn_toy("readiness-station", position, false)
        .unwrap();
    // No server request is needed to exercise the real fading controller.
    let mut prior = semantic_prior::RuntimeSemanticPrior::from_environment(31117, false)
        .unwrap()
        .unwrap();
    prior.seed_resume_check(organism.raw(), runtime.world.tick().raw());
    runtime.semantic_prior = Some(prior);
    let handle = runtime.handles[&organism.raw()];
    assert_eq!(handle.class_id(), BrainCapacityClass::N2048_ID);
    let initial_fast = runtime
        .backend
        .read_active_fast_weights_for_test(handle)
        .unwrap();
    let mut learning_transactions = 0;
    let mut reported_fast_changes = 0;
    let acquisition_deadline = Instant::now() + Duration::from_secs(60);
    for _ in 0..8 {
        readiness_tick(&mut runtime, acquisition_deadline);
        for receipt in runtime.last_learning_receipts() {
            if receipt.handle.organism_id() == organism {
                learning_transactions += 1;
                reported_fast_changes += receipt.fast_weights_changed;
            }
        }
    }
    let learned_fast = runtime
        .backend
        .read_active_fast_weights_for_test(handle)
        .unwrap();
    let learned_lifetime = runtime
        .backend
        .read_active_lifetime_weights_for_test(handle)
        .unwrap();
    let learned_changes = initial_fast
        .iter()
        .zip(&learned_fast)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(
        learning_transactions > 0 && reported_fast_changes > 0 && learned_changes > 0,
        "ordinary N2048 GPU outcomes must produce measured acquired weights: transactions={learning_transactions}, reported_changes={reported_fast_changes}, measured_changes={learned_changes}"
    );
    assert!(runtime.memories[&organism.raw()].bank().fast_len() > 0);

    // This is an explicit public recovery request, not induced biological sleep.
    let before_sleep = runtime.residents[&organism.raw()].sleep_scheduler.state();
    let transition = runtime.request_recovery_sleep(organism).unwrap();
    assert_eq!(transition.from, SleepPhase::Awake);
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut progressed = 0;
    let mut saw_submitted = false;
    let mut saw_completed = false;
    let mut observations = Vec::new();
    let mut previous = None;
    while progressed < 96 && Instant::now() < deadline {
        // Poll as a live tick does. Shutdown finalizes an AwaitingJournal
        // checkpoint without promoting Completed sleep, consuming the permit
        // this running recovery test needs for its next normal tick.
        runtime.poll_sleep_journal_publication().unwrap();
        runtime.poll_exact_population_checkpoint().unwrap();
        let state = runtime.residents[&organism.raw()].sleep_scheduler.state();
        // Completed neural work waits for its normal durable publication permit.
        if matches!(state.consolidation, ConsolidationState::Completed { .. })
            && !runtime
                .durable_completed_sleep_permitted_ids_for_test()
                .contains(&organism)
        {
            thread::sleep(Duration::from_millis(1));
            continue;
        }
        if matches!(
            runtime.tick_outcome().unwrap(),
            GpuLiveTickOutcome::Progressed(_)
        ) {
            progressed += 1;
        }
        let state = runtime.residents[&organism.raw()].sleep_scheduler.state();
        saw_submitted |= matches!(state.consolidation, ConsolidationState::Submitted { .. });
        saw_completed |= matches!(state.consolidation, ConsolidationState::Completed { .. });
        if previous != Some(state) {
            observations.push(serde_json::json!({"tick":runtime.world.tick(),"state":state}));
            previous = Some(state);
        }
        if state.phase == SleepPhase::Awake
            && state.last_consolidated_cycle_id == before_sleep.last_consolidated_cycle_id + 1
        {
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
    let after_sleep = runtime.residents[&organism.raw()].sleep_scheduler.state();
    let slept_lifetime = runtime
        .backend
        .read_active_lifetime_weights_for_test(handle)
        .unwrap();
    let consolidated_changes = learned_lifetime
        .iter()
        .zip(&slept_lifetime)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    std::fs::write(root.join("readiness-learning-sleep.json"), serde_json::to_vec_pretty(
        &serde_json::json!({
            "brain_class":"N2048", "sleep_trigger":"public request_recovery_sleep",
            "prior_coverage":"deterministically seeded private state; no service-delivery claim",
            "learning_transactions":learning_transactions, "reported_fast_changes":reported_fast_changes,
            "measured_fast_entries_changed":learned_changes,
            "measured_lifetime_entries_changed":consolidated_changes,
            "before_sleep":before_sleep,"after_sleep":after_sleep,"progressed_ticks":progressed,
            "saw_submitted":saw_submitted,"saw_completed":saw_completed,"observations":observations,
        })).unwrap()).unwrap();
    assert!(saw_submitted && saw_completed);
    assert_eq!(
        after_sleep.phase,
        SleepPhase::Awake,
        "bounded recovery must actually wake"
    );
    assert_eq!(
        after_sleep.cycles_completed,
        before_sleep.cycles_completed + 1
    );
    assert_eq!(
        after_sleep.last_consolidated_cycle_id,
        before_sleep.last_consolidated_cycle_id + 1
    );
    assert!(
        consolidated_changes > 0,
        "measured waking learning must reach lifetime GPU weights"
    );
    let world = runtime.world.canonical_signature_digest().unwrap();
    let biology = *runtime
        .world
        .organism_registry()
        .get(organism)
        .unwrap()
        .biochemistry();
    let prior = runtime
        .semantic_prior
        .as_ref()
        .unwrap()
        .snapshot(organism.raw())
        .unwrap();
    let saved = capture(&mut runtime);
    let neural = runtime
        .backend
        .snapshot_brain(handle, runtime.world.tick())
        .unwrap();
    let (manifest, loaded) =
        GpuDurableSaveManifest::open_loaded(root.join("live.json"), root.join("assets")).unwrap();
    assert_eq!(loaded.save, saved);
    let mut restored = GpuLiveBrainRuntime::restore_loaded_save(
        runtime.new_staging_like_live().unwrap(),
        manifest,
        loaded,
        saved.deterministic_seed,
        saved.config.brain_class,
    )
    .unwrap();
    let restored_handle = restored.handles[&organism.raw()];
    assert_eq!(restored_handle.class_id(), BrainCapacityClass::N2048_ID);
    assert_eq!(
        restored
            .backend
            .snapshot_brain(restored_handle, restored.world.tick())
            .unwrap(),
        neural
    );
    assert_eq!(restored.world.canonical_signature_digest().unwrap(), world);
    assert_eq!(
        *restored
            .world
            .organism_registry()
            .get(organism)
            .unwrap()
            .biochemistry(),
        biology
    );
    // In-flight service work is deliberately resubmitted after reopen. Compare
    // every durable prior field while requiring the documented queue reset.
    let mut expected_prior: serde_json::Value =
        serde_json::from_slice(prior.as_ref().unwrap()).unwrap();
    if expected_prior["pending_request"] == serde_json::Value::Bool(true) {
        expected_prior["last_request"] = serde_json::Value::Null;
    }
    expected_prior["pending_request"] = serde_json::Value::Bool(false);
    let restored_prior: serde_json::Value = serde_json::from_slice(
        restored
            .semantic_prior
            .as_ref()
            .unwrap()
            .snapshot(organism.raw())
            .unwrap()
            .as_ref()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(restored_prior, expected_prior);
    assert_eq!(restored.world.entity_id("readiness-teacher"), Some(teacher));
    assert!(!restored.handles.contains_key(&9000001));
    assert_eq!(restored.handles.len(), runtime.handles.len());
    assert!(
        runtime
            .memories
            .get(&organism.raw())
            .unwrap()
            .bank()
            .fast_len()
            > 0
    );
    assert_eq!(restored.memories, runtime.memories);
    assert_eq!(restored.topologies, runtime.topologies);
    assert_eq!(
        restored.residents[&organism.raw()].sleep_scheduler.state(),
        after_sleep
    );

    let next_deadline = Instant::now() + Duration::from_secs(60);
    readiness_tick(&mut runtime, next_deadline);
    readiness_tick(&mut restored, next_deadline);
    assert!(!restored.last_sealed_patches.is_empty());
    assert_eq!(
        restored.last_sealed_patches.len(),
        runtime.last_sealed_patches.len()
    );
    for (resumed, uninterrupted) in restored
        .last_sealed_patches
        .iter()
        .zip(&runtime.last_sealed_patches)
    {
        resumed.validate_contract().unwrap();
        uninterrupted.validate_contract().unwrap();
        assert!(
            gameplay_response_matches(resumed, uninterrupted),
            "the first post-wake action, ordinary perception, and outcome must match: resumed={resumed:?}, uninterrupted={uninterrupted:?}"
        );
    }
    assert_eq!(
        restored.world.canonical_signature_digest().unwrap(),
        runtime.world.canonical_signature_digest().unwrap()
    );
    assert_eq!(
        restored.memories.keys().collect::<Vec<_>>(),
        runtime.memories.keys().collect::<Vec<_>>()
    );
    for (id, memory) in &restored.memories {
        let uninterrupted = &runtime.memories[id];
        for memory in [memory, uninterrupted] {
            memory
                .export_active_bank()
                .unwrap()
                .validate_contract()
                .unwrap();
            memory.compaction_checkpoint().validate_contract().unwrap();
        }
        assert_eq!(memory.bank().fast_len(), uninterrupted.bank().fast_len());
        assert_eq!(
            memory.bank().lifetime_len(),
            uninterrupted.bank().lifetime_len()
        );
        assert_eq!(
            memory.latest_durable_sequence_raw(),
            uninterrupted.latest_durable_sequence_raw()
        );
    }
    assert!(restored.last_post_seal_learning_failures.is_empty());
    assert!(runtime.last_post_seal_learning_failures.is_empty());
    assert!(!restored.last_learning_receipts().is_empty());
    let restored_neural = restored
        .backend
        .snapshot_brain(restored_handle, restored.world.tick())
        .unwrap();
    let uninterrupted_neural = runtime
        .backend
        .snapshot_brain(handle, runtime.world.tick())
        .unwrap();
    let resumed_parts = restored_neural.clone().into_parts();
    let uninterrupted_parts = uninterrupted_neural.clone().into_parts();
    assert_eq!(
        resumed_parts.lifetime_bank_0_bits,
        uninterrupted_parts.lifetime_bank_0_bits
    );
    assert_eq!(
        resumed_parts.lifetime_bank_1_bits,
        uninterrupted_parts.lifetime_bank_1_bits
    );
    assert_eq!(
        resumed_parts.fast_bank_0_bits,
        uninterrupted_parts.fast_bank_0_bits
    );
    assert_eq!(
        resumed_parts.fast_bank_1_bits,
        uninterrupted_parts.fast_bank_1_bits
    );
    assert_eq!(
        resumed_parts.active_weight_bank,
        uninterrupted_parts.active_weight_bank
    );
    assert_eq!(
        resumed_parts.active_weight_generation,
        uninterrupted_parts.active_weight_generation
    );
    assert_eq!(
        resumed_parts.last_learning_replay_key,
        uninterrupted_parts.last_learning_replay_key
    );
    assert!(resumed_parts.pending_eligibility.is_none());
    assert!(uninterrupted_parts.pending_eligibility.is_none());
    let exact_patches = restored.last_sealed_patches == runtime.last_sealed_patches;
    let exact_memory = restored.memories == runtime.memories;
    let exact_neural = restored_neural == uninterrupted_neural;
    let exact_diagnostics =
        std::env::var("ALIFE_PERSISTENCE_EXACT_DIAGNOSTICS").is_ok_and(|value| value == "1");
    std::fs::write(root.join("readiness-post-wake.json"), serde_json::to_vec_pretty(&serde_json::json!({
        "gameplay_response_matches":true,"acquired_weight_banks_match":true,"memory_valid_and_sequence_retained":true,
        "exact_patches":exact_patches,"exact_memory":exact_memory,"exact_neural":exact_neural,
        "exact_diagnostics_requested":exact_diagnostics,
    })).unwrap()).unwrap();
    if exact_diagnostics {
        assert_eq!(
            restored.last_sealed_patches, runtime.last_sealed_patches,
            "exact post-wake patch diagnostic"
        );
        assert_eq!(
            restored.memories, runtime.memories,
            "exact post-wake memory diagnostic"
        );
        assert_eq!(
            restored_neural, uninterrupted_neural,
            "exact post-wake neural diagnostic"
        );
    }
    assert!(!restored.handles.contains_key(&9000001));
    println!("READINESS_N2048 learned_fast_changes={learned_changes} consolidated_lifetime_changes={consolidated_changes} sleep_trigger=public_recovery exact_neural_world_memory_restore=true gameplay_response_equal=true exact_patches={exact_patches} exact_memory={exact_memory} exact_neural={exact_neural} EVIDENCE={}", root.display());
}

fn readiness_tick(runtime: &mut GpuLiveBrainRuntime, deadline: Instant) {
    loop {
        assert!(
            Instant::now() < deadline,
            "bounded readiness tick did not progress"
        );
        match runtime.tick_outcome().unwrap() {
            GpuLiveTickOutcome::Progressed(_) => return,
            GpuLiveTickOutcome::NoProgress(_) => {
                runtime.poll_persistence_for_shutdown().unwrap();
                thread::sleep(Duration::from_millis(1));
            }
        }
    }
}
