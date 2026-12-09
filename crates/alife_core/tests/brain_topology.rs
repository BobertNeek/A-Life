use alife_core::{BrainClassSpec, BrainScaleTier, LobeKind, ScaffoldContractError};

#[test]
fn all_canonical_layouts_cover_neurons_without_overlap_and_align() {
    for tier in [
        BrainScaleTier::Nano512,
        BrainScaleTier::Small1024,
        BrainScaleTier::Standard2048,
        BrainScaleTier::Large4096,
        BrainScaleTier::Cognitive32768,
        BrainScaleTier::Student131k,
        BrainScaleTier::Ascended1M,
        BrainScaleTier::Ascended5M,
    ] {
        let spec = BrainClassSpec::try_for_tier(tier).unwrap();
        spec.validate().unwrap();
        assert_eq!(spec.microtile_edge, 16);
        assert_eq!(spec.supertile_edge, 128);
        assert!(spec.motor_physical_stride >= spec.motor_logical_nodes);
        assert_eq!(spec.motor_logical_nodes % 16, 0);
        assert_eq!(spec.motor_physical_stride % 16, 0);

        let mut cursor = 0;
        for region in spec.lobe_layout.enabled_regions() {
            assert_eq!(region.start, cursor, "{:?} starts after a gap", region.kind);
            assert_eq!(region.start % 16, 0);
            assert_eq!(region.len % 16, 0);
            cursor = region.end_exclusive();
        }
        assert_eq!(cursor, spec.neuron_count);
    }
}

#[test]
fn routing_validation_rejects_missing_founder_lobe_references() {
    let spec = BrainClassSpec::try_for_tier(BrainScaleTier::Nano512).unwrap();
    let mut invalid_layout = spec.lobe_layout.clone();
    invalid_layout
        .regions
        .retain(|region| region.kind != LobeKind::SocialCommunication);

    assert_eq!(
        spec.routing_matrix.validate_for_layout(&invalid_layout),
        Err(ScaffoldContractError::RoutingReferencesDisabledLobe)
    );
}

#[test]
fn malformed_layout_lengths_return_an_error_without_overflowing() {
    let mut layout = BrainClassSpec::for_tier(BrainScaleTier::Nano512).lobe_layout;
    layout.regions[0].len = u32::MAX - 15;
    assert_eq!(
        layout.validate_for_neuron_count(512),
        Err(ScaffoldContractError::LobeTotalMismatch)
    );
}
