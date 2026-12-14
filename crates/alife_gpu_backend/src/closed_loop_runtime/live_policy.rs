//! Checked live learned-head installation. Recurrent/fast/lifetime/eligibility,
//! homeostasis, structural and sleep state are never reinitialized or uploaded.
use super::*;
use alife_core::N2048LivePolicyTransition;

#[derive(Debug, Clone, PartialEq)]
pub struct GpuLivePolicyInstallReceipt {
    pub previous_handle: GpuBrainHandle,
    pub handle: GpuBrainHandle,
    pub previous_policy: Option<u64>,
    pub policy: u64,
    pub mutable_words_written: u64,
    pub submission_completed: bool,
}

impl GpuClosedLoopBackend {
    pub fn install_live_foundation_policy(
        &mut self,
        handle: GpuBrainHandle,
        transition: &N2048LivePolicyTransition,
    ) -> Result<GpuLivePolicyInstallReceipt, ScaffoldContractError> {
        self.require_production()?;
        self.ensure_ready()?;
        self.validate_handle_backend(handle)?;
        if self.sleep_jobs.values().any(|job| job.handle == handle) {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        // Validate the current portable activity authority (including retained
        // sequence/ATP history) before changing any immutable GPU identity.
        self.snapshot_activity_state(handle)?;
        let class = handle.class_id.raw();
        let pool = self
            .class_buckets
            .get(&class)
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let bucket = pool.bucket_for_handle(handle)?;
        let slot = pool.resident(handle)?;
        if slot.phenotype != *transition.previous_phenotype()
            || slot.pending_eligibility.is_some()
            || slot.pending_eligibility_record.is_some()
            || slot.v11.pending_lifetime_synapse().is_some()
        {
            return Err(ScaffoldContractError::BrainOwnershipMismatch);
        }
        let mut rebound_guard = slot.learning_sequence_guard.clone();
        rebound_guard.rebind_phenotype(
            handle.phenotype_hash,
            transition.next_phenotype().phenotype_hash(),
        )?;
        let rebound_activity = slot
            .last_activity
            .as_ref()
            .map(|activity| {
                let capacity = capacity_for_gpu_class(handle.class_id)?;
                let (throttle, work) = activity.throttle.rebind_weight_only_policy_authority(
                    &activity.work,
                    &self.activity_policy,
                    &slot.phenotype,
                    transition.next_phenotype(),
                    capacity.execution(),
                )?;
                throttle.validate_runtime_binding(handle.slot, handle.generation)?;
                work.validate_runtime_binding(handle.slot, handle.generation)?;
                Ok::<_, ScaffoldContractError>(ResidentActivity { throttle, work })
            })
            .transpose()?;
        // Reconstruct the SAME live structural additions on both immutable
        // plans. Target-major insertions can shift baseline weight coordinates.
        let before =
            compile_v11_slot_upload(&bucket.plan, &slot.brain_slot, &slot.phenotype, &slot.v11)
                .map_err(map_gpu_contract_error)?;
        let after = compile_v11_slot_upload(
            &bucket.plan,
            &slot.brain_slot,
            transition.next_phenotype(),
            &slot.v11,
        )
        .map_err(map_gpu_contract_error)?;
        if before.brain_slot() != &slot.brain_slot {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("same-individual-learned-policy-install"),
            });
        let mut staging = Vec::new();
        bucket
            .buffers
            .record_weight_only_policy_upload(
                &self.device,
                &mut encoder,
                &before,
                &after,
                &mut staging,
            )
            .map_err(map_gpu_contract_error)?;
        let submission = self.queue.submit(Some(encoder.finish()));
        if self
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .is_err()
            || self.device_lost.load(Ordering::Acquire)
        {
            self.mark_device_lost();
            return Err(ScaffoldContractError::NeuralBackendUnavailable);
        }
        // All fallible preparation precedes submission; cut over the exact
        // identity only after confirmed completion. Old handles become stale.
        let new_handle = GpuBrainHandle {
            phenotype_hash: transition.next_phenotype().phenotype_hash(),
            ..handle
        };
        let pool = self
            .class_buckets
            .get_mut(&class)
            .expect("prevalidated class pool");
        let slot = pool.resident_mut(handle).expect("prevalidated resident");
        slot.ownership.phenotype_hash = new_handle.phenotype_hash;
        slot.phenotype = transition.next_phenotype().clone();
        slot.cached_factorized_motor_channels = slot
            .phenotype
            .candidate_decoder()
            .factorized_motor_channels(&slot.phenotype)
            .ok();
        slot.brain_slot = after.brain_slot().clone();
        #[cfg(feature = "training-rollout")]
        {
            slot.training_phenotype = None;
        }
        slot.learning_sequence_guard = rebound_guard;
        slot.last_activity = rebound_activity;
        self.organisms.insert(handle.organism_id.raw(), new_handle);
        #[cfg(feature = "training-rollout")]
        self.training_structural_cache.retain(|key, _| {
            !(key.0 == class && key.1 == handle.slot && key.2 == handle.generation)
        });
        Ok(GpuLivePolicyInstallReceipt {
            previous_handle: handle,
            handle: new_handle,
            previous_policy: transition.previous_policy(),
            policy: transition.next_policy(),
            mutable_words_written: 0,
            submission_completed: true,
        })
    }
}
