//! Read-only comparison evidence. Never replace the ordinary world identity.
use alife_core::{Blake3Digest, FoundationWeightAsset};
use alife_training::native_receipt::sha256 as sha;
use alife_training::native_receipt::sha256_file;
use alife_world::{
    HeadlessFreshFoundationCheckpointComparisonSignatureV1, HeadlessPolicyWeightComparisonSignatureV1, HeadlessWorld,
};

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
) -> super::Result<(FoundationProbeComparisonIdentityV1, FoundationCheckpointAssessmentIdentityV1)> {
    let bound = initial_identity(world, asset)?;
    let assessment = FoundationCheckpointAssessmentIdentityV1 {
        schema_version: 1,
        scope: "fresh_n2048_foundation_checkpoint_v1".into(),
        world: world.fresh_foundation_checkpoint_comparison_signature_v1(bound.world.subject)?,
        policy_asset_digest: bound.policy_asset_digest,
        policy_sha256: bound.policy_sha256.clone(),
        executable_sha256: bound.executable_sha256.clone(),
    };
    Ok((bound, assessment))
}

pub(super) fn initial_identity(
    world: &HeadlessWorld,
    asset: &FoundationWeightAsset,
) -> super::Result<FoundationProbeComparisonIdentityV1> {
    let subject = world.organism_entity_ids().first().map(|(id, _)| *id).ok_or_else(super::invalid)?;
    let admitted = world
        .organism_registry()
        .get(subject)
        .and_then(|r| r.genome().n2048_foundation_candidate.as_ref())
        .ok_or_else(super::invalid)?;
    if admitted != asset {
        return Err(super::invalid().into());
    }
    Ok(FoundationProbeComparisonIdentityV1 {
        schema_version: 1,
        exclusion: "subject_n2048_policy_weights_v1".into(),
        world: world.policy_weight_comparison_signature_v1(subject)?,
        policy_asset_digest: asset.digest(),
        policy_sha256: sha(&asset.encode_canonical()?),
        executable_sha256: sha256_file(std::env::current_exe()?)?,
    })
}
