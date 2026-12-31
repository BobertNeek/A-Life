//! Validated phenotype compiler entry points.

use crate::{
    BrainGenome, DevelopmentState, FoundationAbiBinding, FoundationWeightAsset,
    LegacyNano512CompatibilityAbiDescriptor, LegacyNano512CompatibilityAdmission, LegacyNano512CompatibilityReceipt,
    MigratedN2048FoundationV1Descriptor, ScaffoldContractError, SensorProfile,
};

use super::FoundationWeightApplication;
use super::{BrainCapacityClass, BrainPhenotype, PhenotypeCompilerInputs};

pub struct PhenotypeCompiler;

impl PhenotypeCompiler {
    /// Exact, explicit training candidate admission. Builtin compilation and its
    /// inherited coordinate variation retain their existing behavior.
    pub fn compile_n2048_foundation_candidate(
        genome: BrainGenome,
        development: DevelopmentState,
        asset: FoundationWeightAsset,
    ) -> Result<(BrainPhenotype, PhenotypeCompilerInputs), ScaffoldContractError> {
        let capacity = BrainCapacityClass::n2048();
        let inputs = PhenotypeCompilerInputs::try_new_with_n2048_candidate(
            genome,
            &capacity,
            development,
            asset.manifest().sensor_profile(),
            asset,
        )?;
        let phenotype = Self::compile_validated(&inputs, &capacity)?;
        Ok((phenotype, inputs))
    }
    pub fn compile_fixed_legacy_nano512_compatibility_asset(
        sensor_profile: SensorProfile,
        foundation: &FoundationWeightAsset,
    ) -> Result<LegacyNano512CompatibilityAdmission, ScaffoldContractError> {
        let capacity = BrainCapacityClass::n512();
        let genome = BrainGenome::scaffold(crate::LEGACY_NANO512_V1_COORDINATE_SEED, capacity.id());
        let development = DevelopmentState::new(genome.id, crate::Tick::ZERO, crate::NormalizedScalar::new(1.0)?);
        Self::compile_from_legacy_nano512_compatibility_asset(
            &genome,
            &capacity,
            &development,
            sensor_profile,
            foundation,
        )
    }
    pub fn compile_validated(
        inputs: &PhenotypeCompilerInputs,
        capacity: &BrainCapacityClass,
    ) -> Result<BrainPhenotype, ScaffoldContractError> {
        if let Some(asset) = inputs.n2048_candidate_asset() {
            inputs.validate_against(capacity)?;
            return super::construction::compile_with_foundation_asset(inputs, capacity, asset);
        }
        if let Some(descriptor) = inputs.legacy_foundation_compatibility_abi() {
            let foundation = FoundationWeightAsset::builtin_nano512_v1(descriptor.sensor_profile())?;
            if descriptor.source_weight_asset() != foundation.asset_ref() {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            return match inputs.foundation_weight_application() {
                None => super::construction::compile_with_foundation_asset(inputs, capacity, &foundation),
                Some(FoundationWeightApplication::Nano512FounderOverlayV1 { seed }) => {
                    super::construction::compile_with_foundation_asset_and_overlay_seed(
                        inputs,
                        capacity,
                        &foundation,
                        seed,
                    )
                }
            };
        }
        if let Some(descriptor) = inputs.migrated_n2048_foundation_v1() {
            let foundation = FoundationWeightAsset::builtin_n2048_v1(descriptor.sensor_profile())?;
            if descriptor.source_weight_asset() != foundation.asset_ref() {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            return super::construction::compile_with_foundation_asset(inputs, capacity, &foundation);
        }
        let foundation_abi = inputs.foundation_abi().canonical_v2().ok_or(ScaffoldContractError::PhenotypeCompile)?;
        if let Some(expected_digest) = foundation_abi.foundation_payload_digest() {
            let foundation = match capacity.id() {
                BrainCapacityClass::N512_ID => FoundationWeightAsset::builtin_nano512_v1(inputs.sensor_profile())?,
                BrainCapacityClass::N2048_ID => FoundationWeightAsset::builtin_n2048_v1(inputs.sensor_profile())?,
                _ => return Err(ScaffoldContractError::PhenotypeCompile),
            };
            if foundation.digest() != expected_digest
                || foundation_abi.foundation_weight_asset() != Some(foundation.asset_ref())
            {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            super::construction::compile_with_foundation_asset(inputs, capacity, &foundation)
        } else {
            super::construction::compile(inputs, capacity)
        }
    }
    pub fn compile(
        genome: &BrainGenome,
        capacity: &BrainCapacityClass,
        development: &DevelopmentState,
        sensor_profile: SensorProfile,
    ) -> Result<BrainPhenotype, ScaffoldContractError> {
        let inputs = PhenotypeCompilerInputs::try_new(genome.clone(), capacity, development.clone(), sensor_profile)?;
        Self::compile_validated(&inputs, capacity)
    }
    pub fn compile_testing_procedural_baseline(
        genome: &BrainGenome,
        capacity: &BrainCapacityClass,
        development: &DevelopmentState,
        sensor_profile: SensorProfile,
    ) -> Result<BrainPhenotype, ScaffoldContractError> {
        Self::compile(genome, capacity, development, sensor_profile)
    }
    /// Builds the exact validated compiler inputs that `compile_from_foundation_asset`
    /// uses without compiling synapses.
    pub fn compiler_inputs_for_foundation_asset(
        genome: &BrainGenome,
        capacity: &BrainCapacityClass,
        development: &DevelopmentState,
        sensor_profile: SensorProfile,
        foundation: &FoundationWeightAsset,
    ) -> Result<PhenotypeCompilerInputs, ScaffoldContractError> {
        // Archived motion founders have no corresponding built-in to migrate.
        // Reconstruct the exact candidate binding, including its profile and bytes.
        if sensor_profile.uses_gaze_motion() || foundation.manifest().sensor_profile().uses_gaze_motion() {
            return PhenotypeCompilerInputs::try_new_with_n2048_candidate(
                genome.clone(),
                capacity,
                development.clone(),
                sensor_profile,
                foundation.clone(),
            );
        }
        if capacity.id() == BrainCapacityClass::N2048_ID
            && MigratedN2048FoundationV1Descriptor::recognizes_source_asset(sensor_profile, foundation)?
        {
            let descriptor = MigratedN2048FoundationV1Descriptor::for_asset(capacity, sensor_profile, foundation)?;
            return PhenotypeCompilerInputs::try_new_with_migrated_n2048_foundation_v1(
                genome.clone(),
                capacity,
                development.clone(),
                sensor_profile,
                descriptor,
            );
        }
        let foundation_abi = FoundationAbiBinding::canonical_for_foundation_asset(capacity, foundation)?;
        PhenotypeCompilerInputs::try_new_with_foundation_abi(
            genome.clone(),
            capacity,
            development.clone(),
            sensor_profile,
            foundation_abi,
        )
    }
    pub fn compile_from_foundation_asset(
        genome: &BrainGenome,
        capacity: &BrainCapacityClass,
        development: &DevelopmentState,
        sensor_profile: SensorProfile,
        foundation: &FoundationWeightAsset,
    ) -> Result<BrainPhenotype, ScaffoldContractError> {
        let inputs =
            Self::compiler_inputs_for_foundation_asset(genome, capacity, development, sensor_profile, foundation)?;
        if sensor_profile.uses_gaze_motion() || foundation.manifest().sensor_profile().uses_gaze_motion() {
            return Self::compile_validated(&inputs, capacity);
        }
        super::construction::compile_with_foundation_asset(&inputs, capacity, foundation)
    }
    pub fn compile_from_legacy_nano512_compatibility_asset(
        genome: &BrainGenome,
        capacity: &BrainCapacityClass,
        development: &DevelopmentState,
        sensor_profile: SensorProfile,
        foundation: &FoundationWeightAsset,
    ) -> Result<LegacyNano512CompatibilityAdmission, ScaffoldContractError> {
        let descriptor = LegacyNano512CompatibilityAbiDescriptor::for_asset(capacity, sensor_profile, foundation)?;
        let inputs = PhenotypeCompilerInputs::try_new_with_legacy_foundation_compatibility_abi(
            genome.clone(),
            capacity,
            development.clone(),
            sensor_profile,
            descriptor,
        )?;
        let phenotype = super::construction::compile_with_foundation_asset(&inputs, capacity, foundation)?;
        let descriptor =
            phenotype.legacy_foundation_compatibility_abi().ok_or(ScaffoldContractError::PhenotypeCompile)?;
        let receipt = LegacyNano512CompatibilityReceipt::new(descriptor, &phenotype)?;
        Ok(LegacyNano512CompatibilityAdmission::new(phenotype, inputs, receipt))
    }
}
