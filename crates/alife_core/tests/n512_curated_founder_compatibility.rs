//! Explicit Nano512 founder projection compatibility.

use alife_core::{
    BrainCapacityClass, CreatureGenome, CreaturePhenotype, FoundationGeneticIdentity,
    FoundationWeightAsset, N512FounderFoundationProjection, ScaffoldContractError, SensorProfile,
    Tick,
};

const N512_FOUNDATION_ID: u64 = 0x004E_3531_325F_5631;
const N512_FOUNDATION_FAMILY_ID: u64 = 0x4E35_3132_5F00_FA11;
fn n512_founder(seed: u64) -> CreaturePhenotype {
    let foundation = FoundationGeneticIdentity::new(
        N512_FOUNDATION_ID,
        1,
        N512_FOUNDATION_FAMILY_ID,
        BrainCapacityClass::N512_ID,
    )
    .unwrap();
    CreatureGenome::early_mammal_founder(seed, foundation)
        .unwrap()
        .express()
        .unwrap()
}

fn compile(
    phenotype: &CreaturePhenotype,
    sensor_profile: SensorProfile,
) -> Result<N512FounderFoundationProjection, ScaffoldContractError> {
    let foundation = FoundationWeightAsset::builtin_nano512_v1(sensor_profile).unwrap();
    N512FounderFoundationProjection::compile(phenotype, sensor_profile, &foundation)
}

#[test]
fn n512_projection_retains_two_distinct_world_founders_for_both_profiles() {
    let first = n512_founder(0x5120_1001);
    let second = n512_founder(0x5120_1002);

    for sensor_profile in [
        SensorProfile::PrivilegedAffordanceV1,
        SensorProfile::GroundedObjectSlotsV1,
    ] {
        let first_projection = compile(&first, sensor_profile).unwrap();
        let second_projection = compile(&second, sensor_profile).unwrap();

        assert_eq!(first_projection.source_brain_genome(), &first.brain_genome);
        assert_eq!(
            second_projection.source_brain_genome(),
            &second.brain_genome
        );
        assert_eq!(first_projection.source_genome_id(), first.source_genome_id);
        assert_eq!(
            second_projection.source_genome_id(),
            second.source_genome_id
        );
        assert_eq!(first_projection.lineage_id(), first.lineage_id);
        assert_eq!(second_projection.lineage_id(), second.lineage_id);
        assert_eq!(
            first_projection.genetic_provenance(),
            &first.genetic_provenance
        );
        assert_eq!(
            second_projection.genetic_provenance(),
            &second.genetic_provenance
        );
        assert_eq!(
            first_projection.runtime_development_state(),
            &first.development_state_at(Tick::ZERO).unwrap()
        );
        assert_eq!(
            second_projection.runtime_development_state(),
            &second.development_state_at(Tick::ZERO).unwrap()
        );

        assert_eq!(
            first_projection.frozen_abi().layout_digest(),
            second_projection.frozen_abi().layout_digest()
        );
        assert_eq!(
            first_projection.frozen_abi().address_map_digest(),
            second_projection.frozen_abi().address_map_digest()
        );
        assert_eq!(
            first_projection.frozen_abi().decoder_digest(),
            second_projection.frozen_abi().decoder_digest()
        );
        assert_eq!(
            first_projection.frozen_abi().route_abi_digest(),
            second_projection.frozen_abi().route_abi_digest()
        );
        assert_eq!(
            first_projection.frozen_abi().plasticity_abi_digest(),
            second_projection.frozen_abi().plasticity_abi_digest()
        );
        assert_eq!(
            first_projection.foundation_asset_digest(),
            second_projection.foundation_asset_digest()
        );
        assert_eq!(first_projection.sensor_profile(), sensor_profile);
        assert_eq!(second_projection.sensor_profile(), sensor_profile);
        assert_ne!(
            first_projection.overlay_seed(),
            second_projection.overlay_seed()
        );
        assert_ne!(
            first_projection.receipt().digest(),
            second_projection.receipt().digest()
        );
        assert_ne!(
            first_projection.compiled_phenotype().phenotype_hash(),
            second_projection.compiled_phenotype().phenotype_hash()
        );
    }
}

#[test]
fn n512_projection_rejects_forged_cross_class_and_wrong_profile_assets() {
    let source = n512_founder(0x5120_1201);
    let privileged =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::PrivilegedAffordanceV1).unwrap();
    let grounded =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let n2048 =
        FoundationWeightAsset::builtin_n2048_v1(SensorProfile::PrivilegedAffordanceV1).unwrap();

    assert!(N512FounderFoundationProjection::compile(
        &source,
        SensorProfile::GroundedObjectSlotsV1,
        &privileged,
    )
    .is_err());
    assert!(N512FounderFoundationProjection::compile(
        &source,
        SensorProfile::PrivilegedAffordanceV1,
        &n2048,
    )
    .is_err());

    let mut forged = serde_json::to_value(&grounded).unwrap();
    forged["manifest"]["capacity_class_id"] = serde_json::json!(BrainCapacityClass::N1024_ID.raw());
    let forged: FoundationWeightAsset = serde_json::from_value(forged).unwrap();
    assert!(N512FounderFoundationProjection::compile(
        &source,
        SensorProfile::GroundedObjectSlotsV1,
        &forged,
    )
    .is_err());
}
