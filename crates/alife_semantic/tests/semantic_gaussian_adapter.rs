#[cfg(feature = "gaussian-adapter")]
use alife_core::{ConceptCellId, ScaffoldContractError};
use alife_semantic::{SemanticProviderCapabilityManifest, SemanticProviderKind};

#[cfg(feature = "gaussian-adapter")]
use alife_semantic::{
    build_semantic_context, SemanticCodeDescriptor, SemanticConceptBinding,
    MAX_SEMANTIC_CODE_COUNT, MAX_SEMANTIC_CONTEXT_BINDINGS,
};

#[test]
fn g11_fake_and_external_manifests_preserve_action_weight_boundary() {
    let fake = SemanticProviderCapabilityManifest::fake_local_table();
    fake.validate().unwrap();
    assert!(fake.available);
    assert_eq!(fake.provider_kind, SemanticProviderKind::FakeLocalTable);
    assert!(!fake.requires_external_model);
    assert!(!fake.can_issue_actions);
    assert!(!fake.can_rewrite_weights);

    let external = SemanticProviderCapabilityManifest::external_extension("local-slm", false);
    external.validate().unwrap();
    assert_eq!(
        external.provider_kind,
        SemanticProviderKind::ExternalExtension
    );
    assert!(external.optional_runtime_dependency);
    assert!(external.requires_external_model);
    assert!(external.failure_is_nonfatal);
    assert!(!external.can_issue_actions);
    assert!(!external.can_rewrite_weights);
}

#[test]
fn provider_manifests_reject_contradictory_capability_claims() {
    let mut disabled = SemanticProviderCapabilityManifest::disabled();
    disabled.available = true;
    assert!(disabled.validate().is_err());

    let mut local = SemanticProviderCapabilityManifest::fake_local_table();
    local.requires_external_model = true;
    assert!(local.validate().is_err());

    let mut external = SemanticProviderCapabilityManifest::external_extension("local-slm", true);
    external.optional_runtime_dependency = false;
    assert!(external.validate().is_err());
}

#[cfg(feature = "gaussian-adapter")]
#[test]
fn semantic_context_keeps_external_bindings_opaque_and_caps_codes(
) -> Result<(), ScaffoldContractError> {
    let mut bindings = vec![];
    let mut descriptors = vec![];

    for idx in 0..(MAX_SEMANTIC_CONTEXT_BINDINGS + 2) {
        bindings.push(SemanticConceptBinding {
            concept_id: ConceptCellId(10 + idx as u64),
            salience: 0.95 - idx as f32 * 0.03,
        });
    }
    for idx in 0..(MAX_SEMANTIC_CODE_COUNT + 3) {
        let mut descriptor = [0_i8; 32];
        descriptor[0] = idx as i8;
        descriptors.push(SemanticCodeDescriptor {
            codebook_id: 2,
            descriptor,
            salience: 0.7 - (idx as f32 * 0.01),
        });
    }

    let context = build_semantic_context(&bindings, &descriptors, 0.88)?
        .expect("semantic context should be generated from provided bindings");

    assert!(context.salience.is_empty());
    assert_eq!(context.compressed_codes.len(), MAX_SEMANTIC_CODE_COUNT);
    assert!(context
        .compressed_codes
        .iter()
        .any(|entry| entry.codebook_id == u16::MAX));
    Ok(())
}
