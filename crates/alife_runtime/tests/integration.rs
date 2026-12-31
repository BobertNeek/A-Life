mod suite {
    use alife_core::{BrainCapacityClass, CreatureGenome, CreaturePhenotype, FoundationGeneticIdentity};

    pub(super) fn founder_genome_and_phenotype(seed: u64) -> (CreatureGenome, CreaturePhenotype) {
        let genome = CreatureGenome::early_mammal_founder(
            seed,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        (genome, phenotype)
    }

    mod automatic_sleep_scheduler;
    mod gpu_checkpoint_manifest_cas;
    mod observed_focal_candidates;
    mod session_contract;
}
