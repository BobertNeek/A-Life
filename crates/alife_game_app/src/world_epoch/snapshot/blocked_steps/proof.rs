//! Fail closed on configuration, observation and learning gaps. These checks
//! run outside the decision path in both the plain and instrumented children.
use super::{check, drain, LiveBrainTickSummary, Result, Runtime};
use crate::{SemanticPriorMetrics, TopologyObservationDisposition};
use alife_gpu_backend::GpuAuthorityCommitEvidenceV1;
use serde_json::{json, Value};
use std::{collections::BTreeSet, env, path::Path};

pub(super) fn features() -> Result<Value> {
    let frontend = cfg!(feature = "bevy-app") || cfg!(feature = "production-voxel-frontend");
    check(
        cfg!(all(feature = "world-epoch", feature = "gpu-tests", not(feature = "foundation-training"))) && !frontend,
        "blocked steps requires headless world-epoch,gpu-tests without training",
    )?;
    Ok(json!({
        "world-epoch":cfg!(feature = "world-epoch"), "gpu-tests":cfg!(feature = "gpu-tests"),
        "terrain-blockage-recall":cfg!(feature = "terrain-blockage-recall"),
        "frontend":frontend, "bevy-app":cfg!(feature = "bevy-app"),
        "production-voxel-frontend":cfg!(feature = "production-voxel-frontend"),
        "foundation-training":cfg!(feature = "foundation-training"),
    }))
}

pub(super) fn prior_flags() -> Result<Value> {
    let prior = env::var("ALIFE_SLM_PRIOR")?;
    let backend = env::var("ALIFE_SLM_PRIOR_BACKEND")?;
    check(prior == "off" && backend == "off", "both semantic prior flags must be off before restore")?;
    Ok(json!({"ALIFE_SLM_PRIOR":prior, "ALIFE_SLM_PRIOR_BACKEND":backend}))
}

fn provider_record(m: &SemanticPriorMetrics, start: u64) -> Result<Value> {
    check(
        m.backend == "off"
            && m.model == "disabled"
            && blake3::Hash::from_hex(&m.provider_identity).is_ok()
            && !m.context_contract.is_empty()
            && m.source_provider_identity.is_none()
            && m.recorded_bank_digest.is_none(),
        "semantic prior is not the disabled gameplay provider",
    )?;
    check(
        m.requests == 0
            && m.delivered_frames == 0
            && m.deliveries.is_empty()
            && m.cache_hits == 0
            && m.validated_provider_replies == 0
            && m.decision_frames_with_prior == 0
            && m.decision_frames_without_prior == m.decision_frames,
        "semantic prior activity during the blocked-step sample",
    )?;
    // A snapshot from a different provider revision can discard stale hints
    // during restore. Preserve these receipts, never count them as deliveries.
    let swap = blake3::hash(b"provider swap").to_hex().to_string();
    check(
        m.failures == m.provider_failures.len() as u64
            && m.provider_failures.iter().all(|r| r.tick == start && r.context_digest == swap),
        "unexpected semantic prior failure",
    )?;
    Ok(json!({
        "backend":m.backend, "model":m.model, "provider_identity":m.provider_identity,
        "context_contract":m.context_contract, "restore_provider_swaps":m.provider_failures,
        "requests":m.requests, "delivered_frames":m.delivered_frames, "cache_hits":m.cache_hits,
        "validated_provider_replies":m.validated_provider_replies, "decision_frames":m.decision_frames,
        "decision_frames_with_prior":m.decision_frames_with_prior, "decision_frames_without_prior":m.decision_frames_without_prior,
    }))
}

pub(super) fn provider(rt: &Runtime, start: u64) -> Result<Value> {
    provider_record(rt.semantic_prior_metrics().ok_or("missing effective semantic provider")?, start)
}

pub(super) fn residents(rt: &mut Runtime, assets: &Path) -> Result<Vec<(u64, String)>> {
    drain(rt)?;
    let live = rt.world().organism_registry();
    check(live.iter().all(|r| rt.retained_learning_recovery(r.organism_id()).is_none()), "retained learning")?;
    if live.is_empty() {
        // Eggs can remain in the world with no resident brains.
        return Ok(Vec::new());
    }
    let world = rt.world().canonical_signature_digest()?;
    let brains = super::super::restart::exact_brains(rt, assets)?;
    check(rt.world().canonical_signature_digest()? == world, "checkpoint capture changed the world")?;
    Ok(brains)
}

pub(super) fn commits(rt: &Runtime, rows: &[LiveBrainTickSummary]) -> Result<()> {
    check(rt.last_pre_seal_discard_failures().is_empty(), "pre-seal discard failure")?;
    check(rt.last_post_seal_learning_failures().is_empty(), "post-seal learning failure")?;
    check(rt.last_memory_preparation_errors().is_empty(), "memory preparation failure")?;
    check(rt.last_memory_observation_errors().is_empty(), "memory observation failure")?;
    let mut sealed = BTreeSet::new();
    for row in rows.iter().chain(rt.epoch_final_ticks.iter().map(|t| &t.summary)).filter(|r| r.patch_sealed) {
        let key = (row.organism_id.raw(), row.patch_sequence_id.ok_or("missing sealed sequence")?);
        check(sealed.insert(key) && row.learning_updates == 1 && row.memory_updates == 1, "incomplete sealed update")?;
    }
    let authority = rt.last_gpu_authority_receipts();
    let learning = rt.last_learning_receipts();
    let memory = rt.last_memory_update_receipts();
    let topology = rt.last_topology_observations();
    check(
        [authority.len(), learning.len(), memory.len(), topology.len(), rt.last_cognitive_context_digests().len()]
            == [sealed.len(); 5],
        "incomplete observation or learning receipts",
    )?;
    check(
        topology
            .iter()
            .all(|r| r.was_observed() || matches!(r, TopologyObservationDisposition::DeferredRuntimeCadence { .. })),
        "topology observation rejected",
    )?;
    let mut learned = BTreeSet::new();
    for (a, l) in authority.iter().zip(learning) {
        a.validate()?;
        let committed = GpuAuthorityCommitEvidenceV1::LearningCommitted {
            input_fast_generation: l.input_fast_generation,
            output_fast_generation: l.output_fast_generation,
            output_eligibility_generation: l.output_eligibility_generation,
            replay_journal_generation: l.replay_journal_generation,
            transaction_generation: l.transaction_generation,
            hardware_receipt_generation: l.hardware_receipt_generation,
        };
        check(a.evidence() == committed && l.max_abs_delta.is_finite(), "uncommitted or inconsistent GPU learning")?;
        learned.insert((l.handle.organism_id().raw(), l.sequence_id.raw()));
    }
    let observed: BTreeSet<_> = memory.iter().map(|m| (m.organism_id_raw, m.sealed_sequence_id.raw())).collect();
    check(learned == sealed && observed == sealed, "wrong or duplicate learning or observation recipient")?;
    let patches = rt.last_sealed_patches().iter().chain(rt.epoch_final_ticks.iter().filter_map(|t| t.patch.as_ref()));
    for patch in patches.filter(|p| p.outcome().outcome_tick == rt.world().tick()) {
        check(
            patch.pre_action().perception().sensory().semantic_context.is_none(),
            "semantic input in sealed decision",
        )?;
    }
    Ok(())
}

// The first tick uses each resident's restored input. Omit elapsed hardware
// times and their checksums from the exposure record used between builds.
pub(super) fn first_exposure(rt: &Runtime) -> Value {
    Value::Array(rt.last_throttle_decisions().iter().map(|d| json!({
        "id":d.organism_id_raw, "tick":d.tick, "cursor":d.sequence_cursor, "frame":d.frame_digest,
        "dispatch":d.dispatch_generation, "level":d.level, "microsteps":d.microsteps, "routes":d.enabled_route_ids,
    })).collect())
}

pub(super) fn update_learning_digest(rt: &Runtime, digest: &mut blake3::Hasher) {
    digest.update(&rt.world().tick().raw().to_le_bytes());
    digest.update(&(rt.last_learning_receipts().len() as u64).to_le_bytes());
    for (l, context) in rt.last_learning_receipts().iter().zip(rt.last_cognitive_context_digests()) {
        digest.update(&l.handle.organism_id().raw().to_le_bytes());
        digest.update(&l.sequence_id.raw().to_le_bytes());
        digest.update(&l.fast_weights_changed.to_le_bytes());
        digest.update(&l.max_abs_delta.to_bits().to_le_bytes());
        digest.update(&l.output_fast_generation.to_le_bytes());
        for word in context {
            digest.update(&word.to_le_bytes());
        }
    }
}

#[test]
fn disabled_provider_requires_real_identity_and_zero_prior_activity() {
    let mut metrics = SemanticPriorMetrics {
        backend: "off".into(),
        model: "disabled".into(),
        context_contract: "test".into(),
        provider_identity: blake3::hash(b"test").to_hex().to_string(),
        decision_frames: 2,
        decision_frames_without_prior: 2,
        ..Default::default()
    };
    assert!(provider_record(&metrics, 1).is_ok());
    metrics.backend = "recorded".into();
    assert!(provider_record(&metrics, 1).is_err());
    metrics.backend = "off".into();
    metrics.requests = 1;
    assert!(provider_record(&metrics, 1).is_err());
    metrics.requests = 0;
    metrics.decision_frames_with_prior = 1;
    assert!(provider_record(&metrics, 1).is_err());
    metrics.decision_frames_with_prior = 0;
    metrics.provider_identity.clear();
    assert!(provider_record(&metrics, 1).is_err());
}

#[test]
fn only_restore_time_provider_swaps_are_permitted() -> Result<()> {
    let mut metrics: SemanticPriorMetrics = serde_json::from_value(json!({
        "backend":"off","model":"disabled","context_contract":"test",
        "provider_identity":blake3::hash(b"test").to_hex().to_string(),
        "failures":1, "provider_failures":[{
            "organism":5, "tick":90, "error":"discarded hints",
            "context_digest":blake3::hash(b"provider swap").to_hex().to_string(),
        }],
    }))?;
    assert_eq!(provider_record(&metrics, 90)?["restore_provider_swaps"][0]["organism"], 5);
    assert!(provider_record(&metrics, 89).is_err());
    metrics.provider_failures[0].context_digest = blake3::hash(b"provider initialization").to_hex().to_string();
    assert!(provider_record(&metrics, 90).is_err());
    Ok(())
}
