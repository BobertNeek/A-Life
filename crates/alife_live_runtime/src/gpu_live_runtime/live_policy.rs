//! Same-individual learned policy binding. This does not edit the world record,
//! biological genes, memory, recurrent/lifetime banks or exploration counter.
use super::*;

#[cfg(feature = "hot-weight-workbench")]
pub(super) fn decode_sampling(bytes: &[u8]) -> crate::AppResult<alife_gpu_backend::GpuTrainingSamplingConfig> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Wire {
        seed: u32,
        counter: u32,
        temperature: f32,
        demonstrator: Option<alife_gpu_backend::GpuTrainingDemonstratorAction>,
    }
    bail_if!(bytes.len() > 4096, ContractError::InvalidDecisionEvidence.into());
    let w: Wire = serde_json::from_slice(bytes)?;
    let s = alife_gpu_backend::GpuTrainingSamplingConfig {
        seed: w.seed,
        counter: w.counter,
        temperature: w.temperature,
        demonstrator: w.demonstrator,
    };
    s.validate()?;
    bail_if!(s.demonstrator.is_some(), ContractError::InvalidDecisionEvidence.into());
    Ok(s)
}

pub(super) fn adopt_exact_live_policy_checkpoint(
    plan: &mut ResidentAuthorityPlan,
    cp: ResidentCheckpointMetadata<'_>,
) -> alife_core::ContractResult<()> {
    let prov = cp.compiler_inputs.live_policy().ok_or(ContractError::PhenotypeCompile)?;
    let birth = plan.compiler_inputs.n2048_candidate_asset().ok_or(ContractError::PhenotypeCompile)?;
    bail_if!(
        cp.organism_id != plan.organism_id
            || cp.checkpoint_tick != plan.world_tick
            || cp.capacity_class_id != BrainCapacityClass::N2048_ID
            || cp.compiler_inputs.genome() != plan.compiler_inputs.genome()
            || cp.compiler_inputs.development() != plan.compiler_inputs.development()
            || prov.birth_foundation_digest != birth.digest()
            || cp.legacy_nano512_compatibility_receipt.is_some(),
        ContractError::PhenotypeCompile
    );
    let verified = PhenotypeCompiler::compile_validated(cp.compiler_inputs, &BrainCapacityClass::n2048())?;
    if verified != *cp.phenotype || verified.phenotype_hash() != cp.phenotype_hash {
        return Err(ContractError::PhenotypeCompile);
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
    ) -> crate::AppResult<Option<Vec<u8>>> {
        #[cfg(feature = "hot-weight-workbench")]
        if let Some(s) = self.training.sampling {
            s.validate()?;
            return Ok(Some(serde_json::to_vec(&s)?));
        }
        Ok(self.training_sampling_resume.get(&organism_id.raw()).cloned())
    }

    pub(super) fn restore_private_training_sampling(
        &mut self,
        organism_id: OrganismId,
        bytes: &Option<Vec<u8>>,
    ) -> crate::AppResult<()> {
        let Some(bytes) = bytes else { return Ok(()) };
        if bytes.len() > 4096 || self.training_sampling_resume.get(&organism_id.raw()).is_some_and(|p| p != bytes) {
            return Err(ContractError::InvalidDecisionEvidence.into());
        }
        #[cfg(feature = "hot-weight-workbench")]
        if self.training.sampling.is_some() {
            if self.training_sampling_resume.values().any(|p| p != bytes) {
                return Err(ContractError::InvalidDecisionEvidence.into());
            }
            self.training.sampling = Some(decode_sampling(bytes)?);
        }
        self.training_sampling_resume.insert(organism_id.raw(), bytes.clone());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_live_overlay_restore_preserves_biological_authority_and_birth_genome() {
        let cap = BrainCapacityClass::n2048();
        let seed_genome = BrainGenome::scaffold(0x2048_0F03, cap.id());
        let dev = DevelopmentState::new(seed_genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
        let orig = PhenotypeCompiler::compile_testing_procedural_baseline(
            &seed_genome,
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
        let mut plan = resident_authority_plan_from_record(
            rec,
            rec.organism_id(),
            rec.world_entity_id(),
            game.world.tick(),
            BrainScaleTier::Standard2048,
            cfg.sensor_profile,
        )
        .unwrap();
        let mut weights: Vec<_> = plan.phenotype.synapses().iter().map(|s| s.genetic_weight()).collect();
        weights[0] += 0.001;
        let trained = FoundationWeightAsset::from_trained_weights(
            &plan.phenotype,
            weights,
            alife_core::TrainingStageManifest::new(1, 1, 1),
        )
        .unwrap();
        let transition = alife_core::N2048LivePolicyTransition::prepare(&plan.compiler_inputs, 7, trained).unwrap();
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
