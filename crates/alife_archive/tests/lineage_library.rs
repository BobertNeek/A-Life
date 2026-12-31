use alife_archive::{GeneticArchiveInput, LifeArchiveInput, LineageLibrary, LineageLibraryConfig};
use alife_core::{
    ArchiveCheckpointRetention, BrainCapacityClass, BrainGenome, DevelopmentState, FoundationWeightAsset,
    NormalizedScalar, OrganismId, PassiveLifeStatistics, PhenotypeCompiler, SensorProfile, Tick,
};

#[test]
fn birth_life_checkpoint_and_reopen_roundtrip() {
    let dir = alife_storage::TemporaryDirectory::new().unwrap();
    let mut lib = LineageLibrary::open(LineageLibraryConfig::profile_default(dir.path())).unwrap();
    let cap = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(42, cap.id());
    let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.5).unwrap());
    let base = PhenotypeCompiler::compile(&genome, &cap, &dev, SensorProfile::GroundedTerrainVisionV1).unwrap();
    let weights: Vec<f32> = base.synapses().iter().map(|s| s.genetic_weight()).collect();
    let asset = FoundationWeightAsset::from_trained_weights(
        &base,
        weights,
        alife_core::TrainingStageManifest::new(1, 1, 1),
    )
    .unwrap();
    let foundation_bytes = asset.encode_canonical().unwrap();
    let (phenotype, _) = PhenotypeCompiler::compile_n2048_foundation_candidate(genome.clone(), dev, asset).unwrap();
    let org = OrganismId(7);

    let birth = lib
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-1",
            organism_id: org,
            birth_tick: Tick::ZERO,
            genome: &genome,
            phenotype: &phenotype,
            foundation_asset_bytes: Some(&foundation_bytes),
        })
        .unwrap();
    assert_eq!(lib.manifest_count().unwrap(), 1);
    assert_eq!(lib.latest_manifest_for("run-1", org).unwrap(), Some(birth));

    let mut stats = PassiveLifeStatistics::new(org, genome.id, genome.lineage_id, Tick::ZERO);
    stats.record_death(Tick::new(50)).unwrap();
    let stats_bytes = serde_json::to_vec(&stats).unwrap();
    let receipt = lib
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth,
            death_tick: Tick::new(50),
            final_experience_sequence: None,
            statistics_bytes: &stats_bytes,
            learned_checkpoint_bytes: Some(b"learned-blob"),
            checkpoint_retention: ArchiveCheckpointRetention::Automatic,
        })
        .unwrap();
    assert_eq!(lib.manifest_count().unwrap(), 2);
    assert_eq!(lib.unique_life_for("run-1", org).unwrap(), Some(receipt.committed_manifest_digest));

    let reopened = LineageLibrary::open(LineageLibraryConfig::profile_default(dir.path())).unwrap();
    assert_eq!(reopened.manifest_count().unwrap(), 2);
    let life = reopened.load_manifest(receipt.committed_manifest_digest).unwrap();
    assert_eq!(reopened.load_brain_genome(&life).unwrap().id, genome.id);
    assert_eq!(reopened.load_life_statistics(&life).unwrap().death_tick(), Some(Tick::new(50)));
}
