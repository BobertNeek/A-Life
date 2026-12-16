//! Same-individual learned policy binding. This does not edit the world record,
//! biological genes, memory, recurrent/lifetime banks or exploration counter.
use super::*;

#[cfg(any(test, feature = "foundation-training"))]
fn sleep_allows_policy_install(state: ConsolidationState) -> bool {
    matches!(state, ConsolidationState::None | ConsolidationState::Committed { .. })
}

#[cfg(feature = "foundation-training")]
pub(super) fn decode_sampling(bytes: &[u8]) -> Result<alife_gpu_backend::GpuTrainingSamplingConfig, GameAppShellError> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Wire {
        seed: u32,
        counter: u32,
        temperature: f32,
        demonstrator: Option<alife_gpu_backend::GpuTrainingDemonstratorAction>,
    }
    if bytes.len() > 4096 {
        return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
    }
    let w: Wire = serde_json::from_slice(bytes)?;
    let s = alife_gpu_backend::GpuTrainingSamplingConfig {
        seed: w.seed,
        counter: w.counter,
        temperature: w.temperature,
        demonstrator: w.demonstrator,
    };
    s.validate()?;
    if s.demonstrator.is_some() {
        return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
    }
    Ok(s)
}

pub(super) fn adopt_exact_live_policy_checkpoint(
    plan: &mut ResidentAuthorityPlan,
    cp: ResidentCheckpointMetadata<'_>,
) -> Result<(), ScaffoldContractError> {
    let prov = cp.compiler_inputs.live_policy().ok_or(ScaffoldContractError::PhenotypeCompile)?;
    let birth = plan.compiler_inputs.n2048_candidate_asset().ok_or(ScaffoldContractError::PhenotypeCompile)?;
    if cp.organism_id != plan.organism_id
        || cp.checkpoint_tick != plan.world_tick
        || cp.capacity_class_id != BrainCapacityClass::N2048_ID
        || cp.compiler_inputs.genome() != plan.compiler_inputs.genome()
        || cp.compiler_inputs.development() != plan.compiler_inputs.development()
        || prov.birth_foundation_digest != birth.digest()
        || cp.legacy_nano512_compatibility_receipt.is_some()
    {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    let verified = PhenotypeCompiler::compile_validated(cp.compiler_inputs, &BrainCapacityClass::n2048())?;
    if verified != *cp.phenotype || verified.phenotype_hash() != cp.phenotype_hash {
        return Err(ScaffoldContractError::PhenotypeCompile);
    }
    alife_core::validate_weight_only_policy_successor(&plan.phenotype, &verified)?;
    plan.phenotype = verified;
    plan.compiler_inputs = cp.compiler_inputs.clone();
    Ok(())
}

impl GpuLiveBrainRuntime {
    pub(super) fn private_training_sampling_for_checkpoint(
        &self,
        organism_id: OrganismId,
    ) -> Result<Option<Vec<u8>>, GameAppShellError> {
        #[cfg(feature = "foundation-training")]
        if let Some(s) = self.training_sampling {
            s.validate()?;
            return Ok(Some(serde_json::to_vec(&s)?));
        }
        Ok(self.training_sampling_resume.get(&organism_id.raw()).cloned())
    }

    pub(super) fn restore_private_training_sampling(
        &mut self,
        organism_id: OrganismId,
        bytes: &Option<Vec<u8>>,
    ) -> Result<(), GameAppShellError> {
        let Some(bytes) = bytes else { return Ok(()) };
        if bytes.len() > 4096 || self.training_sampling_resume.get(&organism_id.raw()).is_some_and(|p| p != bytes) {
            return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
        }
        #[cfg(feature = "foundation-training")]
        if self.training_sampling.is_some() {
            if self.training_sampling_resume.values().any(|p| p != bytes) {
                return Err(ScaffoldContractError::InvalidDecisionEvidence.into());
            }
            self.training_sampling = Some(decode_sampling(bytes)?);
        }
        self.training_sampling_resume.insert(organism_id.raw(), bytes.clone());
        Ok(())
    }

    #[cfg(feature = "foundation-training")]
    pub fn foundation_training_sampling_state(&self) -> Option<alife_gpu_backend::GpuTrainingSamplingConfig> {
        self.training_sampling
    }

    #[cfg(feature = "foundation-training")]
    pub fn foundation_training_sampling_was_restored(&self, organism_id: OrganismId) -> bool {
        self.training_sampling_resume.contains_key(&organism_id.raw())
    }

    #[cfg(feature = "foundation-training")]
    pub fn live_foundation_compiler_inputs(
        &self,
        organism_id: OrganismId,
    ) -> Result<&PhenotypeCompilerInputs, ScaffoldContractError> {
        self.residents
            .get(&organism_id.raw())
            .map(|r| r.compiler_inputs.as_ref())
            .ok_or(ScaffoldContractError::BrainOwnershipMismatch)
    }

    #[cfg(feature = "foundation-training")]
    pub fn quiesce_live_foundation_checkpoint(&mut self, deadline_unix_seconds: u64) -> Result<(), GameAppShellError> {
        self.flush_sleep_journal_publication_blocking()?;
        loop {
            self.poll_persistence_for_shutdown()?;
            if matches!(self.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::Idle)
                && self.sleep_journal_publication_worker.is_none()
                && self.pending_sleep_journal_entries.is_empty()
                && self.pending_exact_sleep_journal_entries.is_empty()
            {
                return Ok(());
            }
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|_| ScaffoldContractError::ConsolidationGenerationMismatch)?
                .as_secs();
            if now >= deadline_unix_seconds {
                return Err(ScaffoldContractError::ConsolidationGenerationMismatch.into());
            }
            std::thread::yield_now();
        }
    }

    #[cfg(feature = "foundation-training")]
    pub fn quiesce_live_foundation_policy_boundary(
        &mut self,
        organism_id: OrganismId,
        deadline_unix_seconds: u64,
    ) -> Result<(), GameAppShellError> {
        self.quiesce_live_foundation_checkpoint(deadline_unix_seconds)?;
        Ok(self.ensure_live_foundation_policy_boundary(organism_id)?)
    }

    #[cfg(feature = "foundation-training")]
    pub fn foundation_training_policy_install_blocked_by_sleep(
        &self,
        organism_id: OrganismId,
    ) -> Result<bool, ScaffoldContractError> {
        let r = self.residents.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        Ok(!sleep_allows_policy_install(r.sleep_scheduler.state().consolidation))
    }

    #[cfg(feature = "foundation-training")]
    pub fn ensure_live_foundation_policy_boundary(&self, organism_id: OrganismId) -> Result<(), ScaffoldContractError> {
        self.backend.ensure_neural_actions_available()?;
        let alive = self.world.organism_registry().get(organism_id).is_some_and(|r| r.lifecycle().is_alive());
        if !alive
            || self.foundation_training_policy_install_blocked_by_sleep(organism_id)?
            || self.training_sampling.is_none()
            || !self.last_foundation_training_steps.is_empty()
            || !self.retained_learning.is_empty()
            || self.sleep_journal_publication_worker.is_some()
            || !self.pending_sleep_journal_entries.is_empty()
            || !self.pending_exact_sleep_journal_entries.is_empty()
            || !matches!(self.exact_checkpoint_work, ExactPopulationCheckpointRuntimeWorkV1::Idle)
        {
            return Err(ScaffoldContractError::ConsolidationGenerationMismatch);
        }
        let handle = *self.handles.get(&organism_id.raw()).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        if self.backend.pending_eligibility(handle)?.is_some() {
            return Err(ScaffoldContractError::InvalidDecisionEvidence);
        }
        Ok(())
    }

    #[cfg(feature = "foundation-training")]
    pub fn install_live_foundation_policy(
        &mut self,
        organism_id: OrganismId,
        transition: &alife_core::N2048LivePolicyTransition,
    ) -> Result<alife_gpu_backend::GpuLivePolicyInstallReceipt, GameAppShellError> {
        self.ensure_live_foundation_policy_boundary(organism_id)?;
        let raw = organism_id.raw();
        let handle = *self.handles.get(&raw).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        let res = self.residents.get(&raw).ok_or(ScaffoldContractError::BrainOwnershipMismatch)?;
        if *res.phenotype != *transition.previous_phenotype()
            || res.compiler_inputs.genome() != transition.next_inputs().genome()
            || res.compiler_inputs.development() != transition.next_inputs().development()
        {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        let receptors = ResidentNeuralReceptors::compile(transition.next_phenotype())?;
        let sampling = self.training_sampling;
        let result = self.backend.install_live_foundation_policy(handle, transition);
        if let Err(err) = &result {
            self.backend.record_contract_failure(err);
        }
        let receipt = result?;
        let res = self.residents.get_mut(&raw).expect("prevalidated resident");
        res.phenotype = std::sync::Arc::new(transition.next_phenotype().clone());
        res.compiler_inputs = std::sync::Arc::new(transition.next_inputs().clone());
        res.neural_receptors = receptors;
        self.live_policy_exact_base_required = true;
        self.handles.insert(raw, receipt.handle);
        if self.sleep_journal_neural_authorities.contains_key(&raw) {
            let auth = match capture_sleep_journal_neural_authority(&mut self.backend, receipt.handle) {
                Ok(a) => a,
                Err(e) => {
                    self.backend.fail_stop(GpuSessionFailStopCause::BackendUnavailable);
                    return Err(e.into());
                }
            };
            self.sleep_journal_neural_authorities.insert(raw, auth);
        }
        debug_assert_eq!(self.training_sampling, sampling);
        Ok(receipt)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn prepared_sleep_request_cannot_cross_a_policy_identity_boundary() {
        let mut req = alife_core::GpuConsolidationRequest {
            schema_version: alife_core::GPU_CONSOLIDATION_REQUEST_SCHEMA_VERSION,
            request_flags: 0,
            cycle_id: 1,
            phenotype_hash: alife_core::PhenotypeHash([1; 4]),
            input_generation: 1,
            expected_output_generation: 2,
            input_digest: [1; 4],
            replay_digest: [2; 4],
            max_replay_events: 1,
            max_replay_eligibility_samples: 1,
            request_digest: [0; 4],
        };
        req.request_digest = req.recompute_request_digest().unwrap();
        assert!(!sleep_allows_policy_install(ConsolidationState::Prepared { request: req }));
        assert!(!sleep_allows_policy_install(ConsolidationState::Submitted {
            request: req,
            job_id: alife_core::ConsolidationJobId::try_from_raw(1).unwrap(),
        }));
        assert!(sleep_allows_policy_install(ConsolidationState::None));
        assert!(sleep_allows_policy_install(ConsolidationState::Committed {
            cycle_id: 1,
            output_generation: 2,
            output_digest: [3; 4]
        }));
    }

    pub(in crate::gpu_live_runtime) fn transition_fixture(
    ) -> (ResidentAuthorityPlan, alife_core::N2048LivePolicyTransition) {
        let cap = BrainCapacityClass::n2048();
        let genome = BrainGenome::scaffold(0x2048_0F03, cap.id());
        let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
        let orig = PhenotypeCompiler::compile_testing_procedural_baseline(
            &genome,
            &cap,
            &dev,
            SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
        let prov = FoundationWeightAsset::from_phenotype_for_genetic_birth(&orig).unwrap();
        let mut cfg = alife_world::CanonicalNewGameConfig::phase3(0x2048_0F03, 1).unwrap();
        cfg.brain_class = BrainScaleTier::Standard2048;
        cfg.sensor_profile = SensorProfile::GroundedObjectSlotsV1;
        let eg = alife_world::create_canonical_new_game_with_n2048_candidate(&cfg, &prov).unwrap();
        let er = eg.world.organism_registry().iter().next().unwrap();
        let e_genome = er.phenotype().brain_genome.clone();
        let e_dev = foundation_construction_development(
            &e_genome,
            &cap,
            &er.phenotype().development_state_at(er.age_at(eg.world.tick()).unwrap()).unwrap(),
        )
        .unwrap();
        let expressed =
            PhenotypeCompiler::compile_testing_procedural_baseline(&e_genome, &cap, &e_dev, cfg.sensor_profile)
                .unwrap();
        let asset = FoundationWeightAsset::from_phenotype_for_genetic_birth(&expressed).unwrap();
        let game = alife_world::create_canonical_new_game_with_n2048_candidate(&cfg, &asset).unwrap();
        let rec = game.world.organism_registry().iter().next().unwrap();
        let plan = resident_authority_plan_from_record(
            rec,
            rec.organism_id(),
            rec.world_entity_id(),
            game.world.tick(),
            BrainScaleTier::Standard2048,
            cfg.sensor_profile,
        )
        .unwrap();
        assert_eq!((plan.compiler_inputs.genome(), plan.compiler_inputs.development()), (&e_genome, &e_dev));
        asset.validate_against(&plan.phenotype).unwrap();
        let mut weights: Vec<_> = plan.phenotype.synapses().iter().map(|s| s.genetic_weight()).collect();
        weights[0] += 0.001;
        let trained = FoundationWeightAsset::from_trained_weights(
            &plan.phenotype,
            weights,
            alife_core::TrainingStageManifest::new(1, 1, 1),
        )
        .unwrap();
        let transition = alife_core::N2048LivePolicyTransition::prepare(&plan.compiler_inputs, 7, trained).unwrap();
        (plan, transition)
    }

    #[test]
    fn exact_live_overlay_restore_preserves_biological_authority_and_birth_genome() {
        let (mut plan, transition) = transition_fixture();
        let (genome, dev, bio) = (plan.genome.clone(), plan.development.clone(), plan.biochemistry);
        let (organism_id, checkpoint_tick) = (plan.organism_id, plan.world_tick);
        adopt_exact_live_policy_checkpoint(
            &mut plan,
            ResidentCheckpointMetadata {
                organism_id,
                checkpoint_tick,
                capacity_class_id: BrainCapacityClass::N2048_ID,
                phenotype_hash: transition.next_phenotype().phenotype_hash(),
                phenotype: transition.next_phenotype(),
                compiler_inputs: transition.next_inputs(),
                legacy_nano512_compatibility_receipt: None,
            },
        )
        .unwrap();
        assert_eq!((plan.genome, plan.development, plan.biochemistry), (genome, dev, bio));
        assert_eq!((&plan.phenotype, &plan.compiler_inputs), (transition.next_phenotype(), transition.next_inputs()));
    }
}
