//! Read-only comparison evidence. Never replace the ordinary world identity.

use alife_core::{Blake3Digest, FoundationWeightAsset};
use alife_world::{
    HeadlessFreshFoundationCheckpointComparisonSignatureV1,
    HeadlessPolicyWeightComparisonSignatureV1, HeadlessWorld,
};
use sha2::{Digest, Sha256};

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationProbeComparisonIdentityV1 {
    pub schema_version: u16,
    pub exclusion: String,
    pub world: HeadlessPolicyWeightComparisonSignatureV1,
    pub policy_asset_digest: Blake3Digest,
    pub policy_sha256: String,
    pub executable_sha256: String,
}

/// Additive assessment evidence, emitted only by the fresh foundation pilot
/// before runtime admission. Never inferred from an old receipt or used for
/// ExactResume / DurableLearnedFounder private-state continuation.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationCheckpointAssessmentIdentityV1 {
    pub schema_version: u16,
    pub scope: String,
    pub world: HeadlessFreshFoundationCheckpointComparisonSignatureV1,
    pub policy_asset_digest: Blake3Digest,
    pub policy_sha256: String,
    pub executable_sha256: String,
}

pub(super) fn initial_identities(
    world: &HeadlessWorld,
    asset: &FoundationWeightAsset,
) -> super::Result<(
    FoundationProbeComparisonIdentityV1,
    FoundationCheckpointAssessmentIdentityV1,
)> {
    let bound_policy = initial_identity(world, asset)?;
    let assessment = FoundationCheckpointAssessmentIdentityV1 {
        schema_version: 1,
        scope: "fresh_n2048_foundation_checkpoint_v1".into(),
        world: world
            .fresh_foundation_checkpoint_comparison_signature_v1(bound_policy.world.subject)?,
        policy_asset_digest: bound_policy.policy_asset_digest,
        policy_sha256: bound_policy.policy_sha256.clone(),
        executable_sha256: bound_policy.executable_sha256.clone(),
    };
    Ok((bound_policy, assessment))
}

pub(super) fn initial_identity(
    world: &HeadlessWorld,
    asset: &FoundationWeightAsset,
) -> super::Result<FoundationProbeComparisonIdentityV1> {
    let subject = world
        .organism_entity_ids()
        .first()
        .map(|(id, _)| *id)
        .ok_or_else(super::invalid)?;
    let admitted_asset = world
        .organism_registry()
        .get(subject)
        .and_then(|record| record.genome().n2048_foundation_candidate.as_ref())
        .ok_or_else(super::invalid)?;
    if admitted_asset != asset {
        return Err(super::invalid().into());
    }
    let encoded_asset = asset.encode_canonical()?;
    let signature = world.policy_weight_comparison_signature_v1(subject)?;
    Ok(FoundationProbeComparisonIdentityV1 {
        schema_version: 1,
        exclusion: "subject_n2048_policy_weights_v1".into(),
        world: signature,
        policy_asset_digest: asset.digest(),
        policy_sha256: format!("{:x}", Sha256::digest(&encoded_asset)),
        executable_sha256: format!(
            "{:x}",
            Sha256::digest(std::fs::read(std::env::current_exe()?)?)
        ),
    })
}
