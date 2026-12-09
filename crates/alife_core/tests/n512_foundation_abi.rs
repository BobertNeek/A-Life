//! Immutable Nano512 bootstrap foundation compatibility.

use std::fs;
use std::path::{Path, PathBuf};

use alife_core::{
    BrainCapacityClass, BrainGenome, DevelopmentState, FoundationWeightAsset, NormalizedScalar,
    PhenotypeCompiler, SensorProfile, Tick,
};

const N512_FOUNDATION_ID: u64 = 0x004E_3531_325F_5631;
const N512_FOUNDATION_FAMILY_ID: u64 = 0x4E35_3132_5F00_FA11;
const FOUNDATION_SEED: u64 = 0x4E35_3132_5F00_0001;

fn asset_path(file_name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/brain_foundations")
        .join(file_name)
}

#[test]
fn checked_n512_assets_are_present_and_canonically_decodable() {
    for (profile, file_name) in [
        (
            SensorProfile::PrivilegedAffordanceV1,
            "n512-v1-privileged.alife-foundation",
        ),
        (
            SensorProfile::GroundedObjectSlotsV1,
            "n512-v1-grounded.alife-foundation",
        ),
    ] {
        let path = asset_path(file_name);
        assert!(path.exists(), "checked Nano512 asset is missing: {path:?}");
        let bytes = fs::read(&path).unwrap();
        let asset = FoundationWeightAsset::decode_canonical(&bytes).unwrap();
        assert_eq!(asset.encode_canonical().unwrap(), bytes);
        assert_eq!(
            FoundationWeightAsset::builtin_nano512_v1(profile)
                .unwrap()
                .encode_canonical()
                .unwrap(),
            bytes,
            "{file_name}"
        );
        assert_ne!(asset.digest().bytes(), &[0; 32]);
        assert!(asset.asset_ref().weight_count() > 0);
        assert_eq!(asset.manifest().training_stage().completed_stage_count(), 0);
        assert!(!asset.manifest().promotion_receipt().is_promoted());
    }
}

#[test]
fn n512_builtins_bind_exact_profiles_and_compile_validated_matches_asset_path() {
    let capacity = BrainCapacityClass::n512();
    for sensor_profile in [
        SensorProfile::PrivilegedAffordanceV1,
        SensorProfile::GroundedObjectSlotsV1,
    ]
    .into_iter()
    {
        let asset = FoundationWeightAsset::builtin_nano512_v1(sensor_profile).unwrap();
        let genome = BrainGenome::scaffold(FOUNDATION_SEED, capacity.id());
        let development =
            DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());

        let (from_asset, inputs, receipt) =
            PhenotypeCompiler::compile_from_legacy_nano512_compatibility_asset(
                &genome,
                &capacity,
                &development,
                sensor_profile,
                &asset,
            )
            .unwrap()
            .into_runtime_parts();
        asset.validate_against(&from_asset).unwrap();
        receipt.validate_against(&from_asset, &asset).unwrap();
        assert_eq!(from_asset.sensor_profile(), sensor_profile);
        assert_eq!(
            from_asset.foundation_abi().capacity_class_id(),
            BrainCapacityClass::N512_ID
        );
        assert_eq!(
            from_asset.foundation_abi().foundation_id().unwrap().raw(),
            N512_FOUNDATION_ID
        );
        assert_eq!(
            from_asset
                .foundation_abi()
                .compatibility_family_id()
                .unwrap()
                .raw(),
            N512_FOUNDATION_FAMILY_ID
        );
        assert_eq!(
            from_asset.foundation_abi().foundation_payload_digest(),
            Some(asset.digest())
        );

        assert_eq!(
            PhenotypeCompiler::compile_validated(&inputs, &capacity).unwrap(),
            from_asset
        );
    }
}

#[test]
fn n2048_builtin_payloads_retain_legacy_digests_and_canonical_bytes() {
    let expected = [
        (
            SensorProfile::PrivilegedAffordanceV1,
            "n2048-v1-privileged.alife-foundation",
            [
                0x54, 0x23, 0x1c, 0xa9, 0x5e, 0x6b, 0x9f, 0x65, 0xb9, 0x6e, 0x8b, 0x09, 0x68, 0x2d,
                0x72, 0x6a, 0x85, 0x60, 0x68, 0xc6, 0xb7, 0xaf, 0xe4, 0x0a, 0x31, 0xa6, 0xf1, 0xda,
                0x4f, 0x76, 0xba, 0x1a,
            ],
        ),
        (
            SensorProfile::GroundedObjectSlotsV1,
            "n2048-v1-grounded.alife-foundation",
            [
                0xd5, 0xc6, 0x9f, 0x36, 0x5b, 0x83, 0xf4, 0x6a, 0xbb, 0xe6, 0x00, 0x43, 0x26, 0x04,
                0x2b, 0x78, 0x05, 0xcf, 0x00, 0x0d, 0x0e, 0x7d, 0x0a, 0x63, 0xf9, 0x19, 0xd6, 0x28,
                0x4d, 0xc6, 0x6e, 0x11,
            ],
        ),
    ];

    for (sensor_profile, file_name, digest) in expected {
        let path = asset_path(file_name);
        let bytes = fs::read(&path).unwrap();
        let asset = FoundationWeightAsset::builtin_n2048_v1(sensor_profile).unwrap();
        assert_eq!(asset.digest().bytes(), &digest);
        assert_eq!(asset.encode_canonical().unwrap(), bytes);
    }
}
