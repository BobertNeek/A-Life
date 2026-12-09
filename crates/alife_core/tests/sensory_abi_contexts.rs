use alife_core::NormalizedScalar;
use alife_core::{
    AffordanceBits, ContextStreams, OrganismId, ScaffoldContractError, SchemaKind,
    SensoryAbiVersion, SensoryChannels, SensorySnapshot, Tick, Validate, Vec3f,
    SENSORY_ABI_CHANNEL_COUNT, SENSORY_AUDITORY_CHANNEL_COUNT, SENSORY_SMELL_CHANNEL_COUNT,
    SENSORY_TACTILE_CHANNEL_COUNT, SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT,
};

fn valid_channels() -> SensoryChannels {
    SensoryChannels::try_from_groups(
        [0.2; SENSORY_VISUAL_AFFORDANCE_CHANNEL_COUNT],
        [0.3; SENSORY_AUDITORY_CHANNEL_COUNT],
        [0.4; SENSORY_SMELL_CHANNEL_COUNT],
        [0.5; SENSORY_TACTILE_CHANNEL_COUNT],
        NormalizedScalar::new(0.1).unwrap(),
        NormalizedScalar::new(0.6).unwrap(),
        AffordanceBits::FOOD | AffordanceBits::SHELTER,
    )
    .unwrap()
}

#[test]
fn sensory_channels_flatten_to_the_runtime_width() {
    assert_eq!(
        valid_channels().as_flat_array().len(),
        SENSORY_ABI_CHANNEL_COUNT
    );
}

#[test]
fn sensory_channels_reject_nan_out_of_bounds_and_bad_versions() {
    let mut channels = valid_channels();
    channels.visual_affordance[0] = f32::NAN;
    assert_eq!(
        channels.validate_contract(),
        Err(ScaffoldContractError::NonFiniteFloat)
    );

    let mut channels = valid_channels();
    channels.auditory_acoustic[1] = 1.1;
    assert_eq!(
        channels.validate_contract(),
        Err(ScaffoldContractError::ScalarOutOfRange)
    );

    let mut snapshot = SensorySnapshot::new(
        OrganismId(1),
        Tick(10),
        Vec3f::ZERO,
        valid_channels(),
        ContextStreams::default(),
    )
    .unwrap();
    snapshot.abi_version = SensoryAbiVersion(99);
    assert_eq!(
        snapshot.validate_contract(),
        Err(ScaffoldContractError::IncompatibleAbi {
            kind: SchemaKind::SensoryAbi,
            expected: 1,
            actual: 99,
        })
    );
}
