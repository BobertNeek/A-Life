use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime},
};

use alife_archive::{
    ArchiveError, CompositeGeneticArchiveBatchInput, CompositeGeneticArchiveInput, GeneticArchiveInput,
    LifeArchiveInput, LineageGenomeDisplayAbi, LineageLibrary, LineageLibraryConfig, ARCHIVE_PAGE_BYTES,
};
use alife_core::{
    ArchiveCheckpointDisposition, ArchiveCheckpointRetention, ArchiveLearnedCapturePolicy, Blake3Digest,
    BrainCapacityClass, BrainGenome, BrainPhenotype, CreatureArchiveManifest, CreatureGenome, DevelopmentState,
    EnvironmentalRegime, ExperienceSequenceId, FoundationGeneticIdentity, FoundationWeightAsset,
    N512FounderProjectionReceipt, NormalizedScalar, OrganismId, PassiveLifeEvent, PassiveLifeStatistics,
    PhenotypeCompiler, SensorProfile, Tick,
};
use rusqlite::{Connection, ErrorCode, OpenFlags, TransactionBehavior};

struct CompositeFixture {
    creature_genome: CreatureGenome,
    phenotype: BrainPhenotype,
    foundation_identity: FoundationGeneticIdentity,
    foundation_content_digest: Blake3Digest,
    foundation_asset_bytes: Vec<u8>,
    projection_receipt: Option<N512FounderProjectionReceipt>,
}

impl CompositeFixture {
    fn input<'a>(
        &'a self,
        source_run_id: &'a str,
        organism_id: OrganismId,
        birth_tick: Tick,
    ) -> CompositeGeneticArchiveBatchInput<'a> {
        CompositeGeneticArchiveBatchInput {
            source_run_id,
            organism_id,
            genome_id: self.creature_genome.id,
            lineage_id: self.creature_genome.lineage_id,
            birth_tick,
            foundation: self.foundation_identity,
            foundation_content_digest: self.foundation_content_digest,
            sensor_profile: self.phenotype.sensor_profile(),
            projection_receipt: self.projection_receipt.as_ref(),
            phenotype_hash: self.phenotype.phenotype_hash(),
            creature_genome: &self.creature_genome,
            phenotype: &self.phenotype,
            foundation_asset_bytes: &self.foundation_asset_bytes,
        }
    }
}

fn generic_composite_fixture(seed: u64, sensor_profile: SensorProfile) -> CompositeFixture {
    let foundation_identity =
        FoundationGeneticIdentity::new(0x4E32_3034_385F_5631, 1, 0x4E32_3034_385F_FA11, BrainCapacityClass::N2048_ID)
            .unwrap();
    let creature_genome = CreatureGenome::early_mammal_founder(seed, foundation_identity).unwrap();
    let expressed = creature_genome.express().unwrap();
    let development =
        expressed.development_state_at(Tick::new(u64::from(expressed.development.maturation_duration_ticks))).unwrap();
    let capacity = BrainCapacityClass::n2048();
    let foundation = FoundationWeightAsset::builtin_n2048_v1(sensor_profile).unwrap();
    let phenotype = PhenotypeCompiler::compile_from_foundation_asset(
        &expressed.brain_genome,
        &capacity,
        &development,
        sensor_profile,
        &foundation,
    )
    .unwrap();
    let foundation_content_digest = foundation.digest();
    let foundation_asset_bytes = foundation.encode_canonical().unwrap();
    CompositeFixture {
        creature_genome,
        phenotype,
        foundation_identity,
        foundation_content_digest,
        foundation_asset_bytes,
        projection_receipt: None,
    }
}

#[cfg(windows)]
fn is_reparse_point(metadata: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;

    metadata.file_attributes() & 0x400 != 0
}

#[cfg(not(windows))]
fn is_reparse_point(_metadata: &fs::Metadata) -> bool {
    false
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ArchiveStateSnapshot {
    manifest_count: u64,
    latest: Vec<Blake3Digest>,
    manifest_rows: Vec<(String, String, String, String, i64, Option<String>)>,
    topology: BTreeSet<String>,
    files: BTreeMap<String, Vec<u8>>,
}

fn snapshot_archive_files(root: &Path) -> (BTreeSet<String>, BTreeMap<String, Vec<u8>>) {
    fn visit(root: &Path, directory: &Path, topology: &mut BTreeSet<String>, files: &mut BTreeMap<String, Vec<u8>>) {
        for entry in fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let relative = path.strip_prefix(root).unwrap().to_string_lossy().to_string();
            let metadata = fs::symlink_metadata(&path).unwrap();
            if metadata.file_type().is_symlink() || is_reparse_point(&metadata) {
                topology.insert(format!("L:{relative}"));
            } else if metadata.is_dir() {
                topology.insert(format!("D:{relative}"));
                visit(root, &path, topology, files);
            } else {
                topology.insert(format!("F:{relative}"));
                files.insert(relative, fs::read(path).unwrap());
            }
        }
    }

    let mut topology = BTreeSet::new();
    let mut files = BTreeMap::new();
    for directory in ["manifests", "assets", "staging"] {
        topology.insert(format!("D:{directory}"));
        visit(root, &root.join(directory), &mut topology, &mut files);
    }
    (topology, files)
}

fn snapshot_manifest_rows(root: &Path) -> Vec<(String, String, String, String, i64, Option<String>)> {
    let connection = Connection::open_with_flags(root.join("lineage.db"), OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    let mut statement = connection
        .prepare(
            "SELECT digest,source_run_id,organism_id,genome_id,is_life,death_tick \
             FROM manifests ORDER BY rowid",
        )
        .unwrap();
    statement
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?)))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

fn snapshot_archive_state(library: &LineageLibrary, root: &Path) -> ArchiveStateSnapshot {
    let manifest_count = library.manifest_count().unwrap();
    let latest = library.latest_manifest_digests().unwrap();
    let manifest_rows = snapshot_manifest_rows(root);
    let (topology, files) = snapshot_archive_files(root);
    ArchiveStateSnapshot { manifest_count, latest, manifest_rows, topology, files }
}

fn digest_hex_for_test(digest: Blake3Digest) -> String {
    digest.bytes().iter().map(|byte| format!("{byte:02x}")).collect()
}

fn temp_root(label: &str) -> PathBuf {
    let nonce = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
    std::env::temp_dir().join(format!("alife-lineage-{label}-{}-{nonce}", std::process::id()))
}

fn install_checked_player_legacy_nano512_v1_archive(root: &Path) -> Blake3Digest {
    fn exact_fixture_bytes(bytes: &'static [u8]) -> &'static [u8] {
        bytes.strip_suffix(b"\r\n").or_else(|| bytes.strip_suffix(b"\n")).unwrap_or(bytes)
    }

    let genome_bytes = exact_fixture_bytes(include_bytes!(
        "fixtures/legacy_nano512_v1/genome-d2ece060feea0150ed2889631ccd826d3115c852024e93f054dc91910c15fb28.json"
    ));
    let manifest_bytes = exact_fixture_bytes(include_bytes!(
        "fixtures/legacy_nano512_v1/manifest-8a77a441ac89ad94c621a33f595c36deb25109d2cc4d04282491209ce7de51dd.json"
    ));
    let genome_digest = Blake3Digest::from_bytes(*blake3::hash(genome_bytes).as_bytes());
    let manifest_digest = Blake3Digest::from_bytes(*blake3::hash(manifest_bytes).as_bytes());
    assert_eq!(digest_hex_for_test(genome_digest), "d2ece060feea0150ed2889631ccd826d3115c852024e93f054dc91910c15fb28");
    assert_eq!(
        digest_hex_for_test(manifest_digest),
        "8a77a441ac89ad94c621a33f595c36deb25109d2cc4d04282491209ce7de51dd"
    );
    let manifest: CreatureArchiveManifest = serde_json::from_slice(manifest_bytes).unwrap();
    assert_eq!(manifest.genetic.genome_asset.digest, genome_digest);

    let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::PrivilegedAffordanceV1).unwrap();
    let foundation_bytes = foundation.encode_canonical().unwrap();
    let foundation_reference = manifest.genetic.foundation_asset.as_ref().unwrap();
    assert_eq!(foundation_reference.digest, Blake3Digest::from_bytes(*blake3::hash(&foundation_bytes).as_bytes()));
    assert_eq!(manifest.genetic.foundation_payload_digest, Some(foundation.digest()));
    assert_eq!(foundation_reference.size_bytes, u64::try_from(foundation_bytes.len()).unwrap());

    let genome_root = root.join("assets").join(digest_hex_for_test(genome_digest));
    let foundation_root = root.join("assets").join(digest_hex_for_test(foundation_reference.digest));
    fs::create_dir_all(&genome_root).unwrap();
    fs::create_dir_all(&foundation_root).unwrap();
    fs::create_dir_all(root.join("manifests")).unwrap();
    fs::write(genome_root.join("payload.bin"), genome_bytes).unwrap();
    fs::write(foundation_root.join("payload.bin"), foundation_bytes).unwrap();
    fs::write(root.join("manifests").join(format!("{}.json", digest_hex_for_test(manifest_digest))), manifest_bytes)
        .unwrap();
    manifest_digest
}

fn fixture(seed: u64, organism_raw: u64) -> (BrainGenome, alife_core::BrainPhenotype) {
    let capacity = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID).unwrap();
    let genome = BrainGenome::scaffold(seed, capacity.id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.25).unwrap());
    let phenotype =
        PhenotypeCompiler::compile(&genome, &capacity, &development, SensorProfile::GroundedObjectSlotsV1).unwrap();
    assert_ne!(organism_raw, 0);
    (genome, phenotype)
}

#[test]
fn genetic_birth_life_checkpoint_and_rebuilt_index_are_durable() {
    let root = temp_root("roundtrip");
    fs::create_dir_all(root.join("staging")).unwrap();
    fs::write(root.join("staging").join("partial.tmp"), b"partial").unwrap();
    let mut library = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
    assert!(fs::read_dir(root.join("staging")).unwrap().next().is_none());

    let (genome, phenotype) = fixture(101, 7);
    let birth = library
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-alpha",
            organism_id: OrganismId(7),
            birth_tick: Tick(4),
            genome: &genome,
            phenotype: &phenotype,
            foundation_asset_bytes: None,
        })
        .unwrap();
    let birth_manifest = library.load_manifest(birth).unwrap();
    assert_eq!(library.load_manifest_if_present(Blake3Digest::from_bytes([0; 32])).unwrap(), None);
    assert_eq!(library.load_manifest_if_present(birth).unwrap(), Some(birth_manifest.clone()));
    assert_eq!(library.unique_life_for("run-alpha", OrganismId(7)).unwrap(), None);
    assert_eq!(library.load_brain_genome(&birth_manifest).unwrap(), genome);
    assert_eq!(library.latest_manifest_digests().unwrap(), vec![birth]);
    let checkpoint_bytes = (0..(ARCHIVE_PAGE_BYTES * 2 + 137)).map(|index| (index % 251) as u8).collect::<Vec<_>>();
    let mut statistics = PassiveLifeStatistics::new(OrganismId(7), Tick(4)).unwrap();
    statistics.finalize(Tick(88), "fixture retirement").unwrap();
    let statistics_bytes = serde_json::to_vec(&statistics).unwrap();
    let receipt = library
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth,
            death_tick: Tick(88),
            final_experience_sequence: None,
            statistics_bytes: &statistics_bytes,
            learned_checkpoint_bytes: Some(&checkpoint_bytes),
            checkpoint_retention: ArchiveCheckpointRetention::TemporaryPeak,
        })
        .unwrap();
    let manifest = library.load_manifest(receipt.committed_manifest_digest).unwrap();
    let life = manifest.life.unwrap();
    let checkpoint = match &life.checkpoint {
        ArchiveCheckpointDisposition::Stored(reference) => reference,
        other => panic!("expected stored checkpoint, got {other:?}"),
    };
    assert_eq!(checkpoint.pages.len(), 3);
    assert_eq!(library.read_checkpoint(checkpoint).unwrap(), checkpoint_bytes);
    assert_eq!(library.manifest_count().unwrap(), 2);
    assert_eq!(library.latest_manifest_digests().unwrap(), vec![receipt.committed_manifest_digest]);
    drop(library);

    fs::remove_file(root.join("lineage.db")).unwrap();
    let mut rebuilt = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
    assert_eq!(rebuilt.manifest_count().unwrap(), 2);
    assert_eq!(
        rebuilt.latest_manifest_for("run-alpha", OrganismId(7)).unwrap(),
        Some(receipt.committed_manifest_digest)
    );
    assert_eq!(rebuilt.unique_life_for("run-alpha", OrganismId(7)).unwrap(), Some(receipt.committed_manifest_digest));
    assert_eq!(rebuilt.unique_life_for("another-run", OrganismId(7)).unwrap(), None);
    assert_eq!(rebuilt.load_manifest_if_present(birth).unwrap(), Some(birth_manifest));
    let mut other = PassiveLifeStatistics::new(OrganismId(7), Tick(4)).unwrap();
    other.finalize(Tick(92), "alternate history").unwrap();
    rebuilt
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth,
            death_tick: Tick(92),
            final_experience_sequence: None,
            statistics_bytes: &serde_json::to_vec(&other).unwrap(),
            learned_checkpoint_bytes: None,
            checkpoint_retention: ArchiveCheckpointRetention::TemporaryPeak,
        })
        .unwrap();
    assert_eq!(rebuilt.unique_life_for("run-alpha", OrganismId(7)).unwrap(), None);
    assert!(rebuilt.load_manifest(receipt.committed_manifest_digest).is_ok());
    fs::write(root.join("manifests").join(format!("{birth}.json")), b"damaged").unwrap();
    assert!(rebuilt.load_manifest_if_present(birth).is_err());
    drop(rebuilt);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn quota_downgrades_automatic_capture_but_never_blocks_genetic_archive_or_pin() {
    assert_eq!(ArchiveLearnedCapturePolicy::GeneticOnly.retention(), None);
    assert_eq!(ArchiveLearnedCapturePolicy::Pinned.retention(), Some(ArchiveCheckpointRetention::Pinned));
    let root = temp_root("quota");
    let mut config = LineageLibraryConfig::profile_default(&root);
    config.full_state_quota_bytes = 1;
    let mut library = LineageLibrary::open(config).unwrap();

    let (genome_a, phenotype_a) = fixture(201, 8);
    let birth_a = library
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-quota",
            organism_id: OrganismId(8),
            birth_tick: Tick::ZERO,
            genome: &genome_a,
            phenotype: &phenotype_a,
            foundation_asset_bytes: None,
        })
        .unwrap();
    let mut statistics_a = PassiveLifeStatistics::new(OrganismId(8), Tick::ZERO).unwrap();
    statistics_a.finalize(Tick(9), "fixture retirement").unwrap();
    let statistics_a_bytes = serde_json::to_vec(&statistics_a).unwrap();
    let automatic = library
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth_a,
            death_tick: Tick(9),
            final_experience_sequence: None,
            statistics_bytes: &statistics_a_bytes,
            learned_checkpoint_bytes: Some(&[7; 1024]),
            checkpoint_retention: ArchiveCheckpointRetention::AutomaticPermanent,
        })
        .unwrap();
    let automatic_manifest = library.load_manifest(automatic.committed_manifest_digest).unwrap();
    assert!(matches!(
        automatic_manifest.life.unwrap().checkpoint,
        ArchiveCheckpointDisposition::DowngradedToGeneticOnly { .. }
    ));

    let (genome_b, phenotype_b) = fixture(202, 9);
    let birth_b = library
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-quota",
            organism_id: OrganismId(9),
            birth_tick: Tick::ZERO,
            genome: &genome_b,
            phenotype: &phenotype_b,
            foundation_asset_bytes: None,
        })
        .unwrap();
    let mut statistics_b = PassiveLifeStatistics::new(OrganismId(9), Tick::ZERO).unwrap();
    statistics_b.finalize(Tick(10), "fixture retirement").unwrap();
    let statistics_b_bytes = serde_json::to_vec(&statistics_b).unwrap();
    let pinned = library
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth_b,
            death_tick: Tick(10),
            final_experience_sequence: None,
            statistics_bytes: &statistics_b_bytes,
            learned_checkpoint_bytes: Some(&[9; 1024]),
            checkpoint_retention: ArchiveCheckpointRetention::Pinned,
        })
        .unwrap();
    let pinned_manifest = library.load_manifest(pinned.committed_manifest_digest).unwrap();
    assert!(matches!(pinned_manifest.life.unwrap().checkpoint, ArchiveCheckpointDisposition::Stored(_)));
    assert_eq!(library.manifest_count().unwrap(), 4);
    drop(library);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn composite_birth_round_trips_complete_creature_genome_provenance() {
    let root = temp_root("composite-genome");
    let mut library = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
    let foundation_identity =
        FoundationGeneticIdentity::new(0x4E32_3034_385F_5631, 1, 0x4E32_3034_385F_FA11, BrainCapacityClass::N2048_ID)
            .unwrap();
    let parent = |seed, value| {
        let mut genome = CreatureGenome::early_mammal_founder(seed, foundation_identity).unwrap();
        genome.kin_scent = Some(alife_core::KinScentLoci::homozygous([value; alife_core::KIN_SCENT_CHANNELS]).unwrap());
        genome.reproduction.mutation_rate = alife_core::ContinuousLocus::mean(1.0, 1.0).unwrap();
        genome
    };
    let maternal = parent(701, 0.25);
    let paternal = parent(702, 0.75);
    let child = CreatureGenome::reproduce(&maternal, &paternal, 703).unwrap();
    let expressed = child.express().unwrap();
    let development =
        expressed.development_state_at(Tick::new(u64::from(expressed.development.maturation_duration_ticks))).unwrap();
    let foundation = FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let phenotype = PhenotypeCompiler::compile_from_foundation_asset(
        &expressed.brain_genome,
        &BrainCapacityClass::n2048(),
        &development,
        SensorProfile::GroundedObjectSlotsV1,
        &foundation,
    )
    .unwrap();
    let manifest_digest = library
        .archive_composite_birth(CompositeGeneticArchiveInput {
            source_run_id: "ei0-composite-roundtrip",
            organism_id: OrganismId(703),
            birth_tick: Tick::new(9),
            creature_genome: &child,
            phenotype: &phenotype,
            foundation_asset_bytes: &foundation.encode_canonical().unwrap(),
        })
        .unwrap();
    let manifest = library.load_manifest(manifest_digest).unwrap();
    let restored = library.load_creature_genome(&manifest).unwrap();

    assert_eq!(restored, child);
    assert_eq!(restored.parent_genome_ids, vec![maternal.id, paternal.id]);
    assert_eq!(restored.lineage_id, child.lineage_id);
    assert_eq!(restored.provenance, child.provenance);
    assert_eq!(restored.provenance.kin_scent_mutations().count(), 2 * alife_core::KIN_SCENT_CHANNELS);
    assert_eq!(restored.express().unwrap().genetic_provenance, child.provenance);
    assert_eq!(restored.foundation, foundation_identity);
    assert!(manifest.genetic.composite_genome_asset.is_some());

    drop(library);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn load_manifest_rejects_corrupted_referenced_composite_cas_payload() {
    let root = temp_root("load-manifest-corrupt-cas");
    let mut library = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
    let fixture = generic_composite_fixture(704, SensorProfile::GroundedObjectSlotsV1);
    let manifest_digest = library
        .archive_composite_birth(CompositeGeneticArchiveInput {
            source_run_id: "load-manifest-corrupt-cas",
            organism_id: OrganismId(704),
            birth_tick: Tick::new(10),
            creature_genome: &fixture.creature_genome,
            phenotype: &fixture.phenotype,
            foundation_asset_bytes: &fixture.foundation_asset_bytes,
        })
        .unwrap();
    let manifest = library.load_manifest(manifest_digest).unwrap();
    let foundation_digest = manifest.genetic.foundation_asset.as_ref().unwrap().digest;
    let cas_path = root.join("assets").join(digest_hex_for_test(foundation_digest)).join("payload.bin");
    fs::write(&cas_path, b"corrupted composite foundation bytes").unwrap();

    let error = library.load_manifest(manifest_digest).unwrap_err();

    assert!(error.to_string().contains("digest") || error.to_string().contains("foundation"));
    drop(library);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn composite_birth_batch_commit_rolls_back_after_a_real_sqlite_trigger_failure() {
    let root = temp_root("batch-commit-sql-trigger");
    let library = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
    let first = generic_composite_fixture(938, SensorProfile::GroundedObjectSlotsV1);
    let second = generic_composite_fixture(939, SensorProfile::GroundedObjectSlotsV1);
    let prepared = library
        .prepare_composite_birth_batch(&[
            first.input("batch-commit-sql-trigger", OrganismId(938), Tick::new(38)),
            second.input("batch-commit-sql-trigger", OrganismId(939), Tick::new(39)),
        ])
        .unwrap();
    let before = snapshot_archive_state(&library, &root);

    let connection = Connection::open(root.join("lineage.db")).unwrap();
    connection
        .execute_batch(
            "CREATE TRIGGER reject_second_founder BEFORE INSERT ON manifests
             WHEN NEW.organism_id = '939'
             BEGIN
               SELECT RAISE(ABORT, 'second-founder trigger');
             END;",
        )
        .unwrap();

    let error = library.commit_composite_birth_batch(prepared).unwrap_err();
    assert!(error.to_string().contains("second-founder trigger"));
    assert_eq!(snapshot_archive_state(&library, &root), before);
    assert_eq!(library.manifest_count().unwrap(), 0);
    let trigger_count: i64 = connection
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND name='reject_second_founder'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(trigger_count, 1);
    let database_usable: i64 = connection.query_row("SELECT COUNT(*) FROM manifests", [], |row| row.get(0)).unwrap();
    assert_eq!(database_usable, 0);
    drop(connection);

    drop(library);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn legacy_nano512_v1_founder_archive_opens_for_display_but_not_runtime_admission() {
    let root = temp_root("legacy-nano512-display");
    let digest = install_checked_player_legacy_nano512_v1_archive(&root);

    let library = LineageLibrary::open(LineageLibraryConfig::profile_default(&root))
        .expect("explicit Nano512 v1 founder provenance is valid display-only archive data");
    let manifest = library.load_manifest(digest).unwrap();
    assert_eq!(
        manifest.genetic.source_run_id,
        "runtime-save-v1-d09bc57e32aae724758430065de89a3a702073132557768d13923ad429ec6250"
    );
    let display_abi = library.lineage_genome_display_abi(&manifest).unwrap();
    assert_eq!(display_abi, LineageGenomeDisplayAbi::LegacyNano512FounderV1);
    assert_eq!(display_abi.label(), "Legacy Nano512 founder v1 (display only)");
    assert!(!display_abi.runtime_admissible());
    assert!(
        library.load_brain_genome(&manifest).is_err(),
        "legacy display compatibility must not become canonical runtime admission"
    );

    drop(library);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn typed_life_statistics_round_trip_from_the_content_store() {
    let root = temp_root("statistics");
    let mut library = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
    let (genome, phenotype) = fixture(151, 77);
    let birth = library
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-statistics",
            organism_id: OrganismId(77),
            birth_tick: Tick(2),
            genome: &genome,
            phenotype: &phenotype,
            foundation_asset_bytes: None,
        })
        .unwrap();
    let mut statistics = PassiveLifeStatistics::new(OrganismId(77), Tick(2)).unwrap();
    statistics.observe(PassiveLifeEvent::FoodOutcome { beneficial: true }).unwrap();
    statistics.finalize(Tick(9), "hazard").unwrap();
    let bytes = serde_json::to_vec(&statistics).unwrap();
    let receipt = library
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth,
            death_tick: Tick(9),
            final_experience_sequence: None,
            statistics_bytes: &bytes,
            learned_checkpoint_bytes: None,
            checkpoint_retention: ArchiveCheckpointRetention::TemporaryPeak,
        })
        .unwrap();
    let manifest = library.load_manifest(receipt.committed_manifest_digest).unwrap();
    assert_eq!(library.load_life_statistics(&manifest).unwrap(), statistics);
    assert_eq!(library.life_manifest_digests().unwrap(), vec![receipt.committed_manifest_digest]);
    drop(library);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn reused_checkpoint_must_retain_every_original_page() {
    for missing in [false, true] {
        let root = temp_root("corrupt-shared-checkpoint");
        let mut library = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
        let (genome, phenotype) = fixture(523, 23);
        let birth = library
            .archive_birth(GeneticArchiveInput {
                source_run_id: "run-checkpoint-reuse",
                organism_id: OrganismId(23),
                birth_tick: Tick::ZERO,
                genome: &genome,
                phenotype: &phenotype,
                foundation_asset_bytes: None,
            })
            .unwrap();
        let mut statistics = PassiveLifeStatistics::new(OrganismId(23), Tick::ZERO).unwrap();
        statistics.finalize(Tick(10), "fixture retirement").unwrap();
        let statistics_bytes = serde_json::to_vec(&statistics).unwrap();
        let checkpoint_bytes = vec![5_u8; ARCHIVE_PAGE_BYTES + 1];
        let input = || LifeArchiveInput {
            birth_manifest_digest: birth,
            death_tick: Tick(10),
            final_experience_sequence: None,
            statistics_bytes: &statistics_bytes,
            learned_checkpoint_bytes: Some(&checkpoint_bytes),
            checkpoint_retention: ArchiveCheckpointRetention::Pinned,
        };
        let receipt = library.archive_life(input()).unwrap();
        let manifest = library.load_manifest(receipt.committed_manifest_digest).unwrap();
        let checkpoint = match manifest.life.unwrap().checkpoint {
            ArchiveCheckpointDisposition::Stored(reference) => reference,
            other => panic!("expected stored checkpoint, got {other:?}"),
        };
        let page = root
            .join("checkpoints")
            .join(digest_hex_for_test(checkpoint.digest))
            .join(format!("00000000-{}.zst", digest_hex_for_test(checkpoint.pages[0].digest)));
        if missing {
            fs::remove_file(&page).unwrap();
        } else {
            fs::write(&page, b"damaged acquired state").unwrap();
        }
        let committed_before = library.manifest_count().unwrap();

        assert!(library.archive_life(input()).is_err());
        assert_eq!(library.manifest_count().unwrap(), committed_before);
        assert!(library.read_checkpoint(&checkpoint).is_err());
        drop(library);
        fs::remove_dir_all(root).unwrap();
    }
}

fn assert_sqlite_integrity_ok(root: &Path) {
    let connection = Connection::open(root.join("lineage.db")).unwrap();
    let status: String = connection.query_row("PRAGMA integrity_check", [], |row| row.get(0)).unwrap();
    assert_eq!(status, "ok");
}

fn capture_stale_wal_and_shm(root: &Path) -> (Vec<u8>, Vec<u8>) {
    let conn = Connection::open(root.join("lineage.db")).unwrap();
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;
         PRAGMA wal_autocheckpoint=0;
         INSERT OR REPLACE INTO manifests(digest,source_run_id,organism_id,genome_id,is_life,death_tick)
         VALUES('ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff','stale-wal-run','999999','999999',0,NULL);",
    )
    .unwrap();
    let wal_bytes = fs::read(root.join("lineage.db-wal")).unwrap();
    let shm_bytes = fs::read(root.join("lineage.db-shm")).unwrap();
    assert!(!wal_bytes.is_empty(), "expected non-empty WAL frames for stale WAL fixture");
    assert!(!shm_bytes.is_empty(), "expected non-empty SHM header for stale SHM fixture");
    drop(conn);
    (wal_bytes, shm_bytes)
}

#[test]
fn corrupt_and_missing_index_with_stale_wal_shm_reconstruct_full_ageing_and_death_history() {
    let root = temp_root("recover-index-history");
    let legacy_digest = install_checked_player_legacy_nano512_v1_archive(&root);

    let mut config = LineageLibraryConfig::profile_default(&root);
    config.max_temporary_per_run = 1;
    let mut library = LineageLibrary::open(config.clone()).unwrap();

    // Organism 11: genetic birth -> multi-tick ageing -> death with multi-page TemporaryPeak checkpoint.
    let (genome_1, phenotype_1) = fixture(711, 11);
    let birth_1 = library
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-history",
            organism_id: OrganismId(11),
            birth_tick: Tick(4),
            genome: &genome_1,
            phenotype: &phenotype_1,
            foundation_asset_bytes: None,
        })
        .unwrap();
    let mut stats_1 = PassiveLifeStatistics::new(OrganismId(11), Tick(4)).unwrap();
    for step in 5..=20 {
        stats_1
            .observe(PassiveLifeEvent::SurvivalTick {
                tick: Tick(step),
                regime: EnvironmentalRegime::Temperate,
                energy_q16: 48_000,
                movement_distance_q16: 12_000,
                gpu_dispatched: true,
                gpu_throttled: false,
            })
            .unwrap();
    }
    stats_1.observe(PassiveLifeEvent::FoodOutcome { beneficial: true }).unwrap();
    stats_1.observe(PassiveLifeEvent::FoodOutcome { beneficial: false }).unwrap();
    stats_1.finalize(Tick(88), "old age retirement").unwrap();
    let stats_1_bytes = serde_json::to_vec(&stats_1).unwrap();
    let cp_1_bytes = (0..(ARCHIVE_PAGE_BYTES * 2 + 97)).map(|i| ((i * 31) % 251) as u8).collect::<Vec<_>>();
    let receipt_1 = library
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth_1,
            death_tick: Tick(88),
            final_experience_sequence: Some(ExperienceSequenceId(42)),
            statistics_bytes: &stats_1_bytes,
            learned_checkpoint_bytes: Some(&cp_1_bytes),
            checkpoint_retention: ArchiveCheckpointRetention::TemporaryPeak,
        })
        .unwrap();

    // Organism 12: composite birth -> ageing -> death with Pinned checkpoint.
    let composite_2 = generic_composite_fixture(1102, SensorProfile::GroundedObjectSlotsV1);
    let birth_2 = library
        .archive_composite_birth(CompositeGeneticArchiveInput {
            source_run_id: "run-history",
            organism_id: OrganismId(12),
            birth_tick: Tick(10),
            creature_genome: &composite_2.creature_genome,
            phenotype: &composite_2.phenotype,
            foundation_asset_bytes: &composite_2.foundation_asset_bytes,
        })
        .unwrap();
    let mut stats_2 = PassiveLifeStatistics::new(OrganismId(12), Tick(10)).unwrap();
    for step in 11..=18 {
        stats_2
            .observe(PassiveLifeEvent::SurvivalTick {
                tick: Tick(step),
                regime: EnvironmentalRegime::Social,
                energy_q16: 52_000,
                movement_distance_q16: 16_000,
                gpu_dispatched: true,
                gpu_throttled: false,
            })
            .unwrap();
    }
    stats_2.finalize(Tick(140), "composite retirement").unwrap();
    let stats_2_bytes = serde_json::to_vec(&stats_2).unwrap();
    let cp_2_bytes = (0..(ARCHIVE_PAGE_BYTES + 73)).map(|i| ((i * 17) % 239) as u8).collect::<Vec<_>>();
    let receipt_2 = library
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth_2,
            death_tick: Tick(140),
            final_experience_sequence: Some(ExperienceSequenceId(99)),
            statistics_bytes: &stats_2_bytes,
            learned_checkpoint_bytes: Some(&cp_2_bytes),
            checkpoint_retention: ArchiveCheckpointRetention::Pinned,
        })
        .unwrap();

    // Organism 13: living composite creature (birth manifest only).
    let composite_3 = generic_composite_fixture(1103, SensorProfile::GroundedObjectSlotsV1);
    let birth_3 = library
        .archive_composite_birth(CompositeGeneticArchiveInput {
            source_run_id: "run-history",
            organism_id: OrganismId(13),
            birth_tick: Tick(20),
            creature_genome: &composite_3.creature_genome,
            phenotype: &composite_3.phenotype,
            foundation_asset_bytes: &composite_3.foundation_asset_bytes,
        })
        .unwrap();

    // Organism 14: dual history after rewind (two distinct deaths for the same birth).
    let (genome_4, phenotype_4) = fixture(714, 14);
    let birth_4 = library
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-rewind",
            organism_id: OrganismId(14),
            birth_tick: Tick(5),
            genome: &genome_4,
            phenotype: &phenotype_4,
            foundation_asset_bytes: None,
        })
        .unwrap();
    let mut stats_4_early = PassiveLifeStatistics::new(OrganismId(14), Tick(5)).unwrap();
    stats_4_early.finalize(Tick(50), "first timeline").unwrap();
    let receipt_4_early = library
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth_4,
            death_tick: Tick(50),
            final_experience_sequence: None,
            statistics_bytes: &serde_json::to_vec(&stats_4_early).unwrap(),
            learned_checkpoint_bytes: None,
            checkpoint_retention: ArchiveCheckpointRetention::TemporaryPeak,
        })
        .unwrap();
    let mut stats_4_late = PassiveLifeStatistics::new(OrganismId(14), Tick(5)).unwrap();
    stats_4_late.finalize(Tick(75), "rewound timeline").unwrap();
    let receipt_4_late = library
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth_4,
            death_tick: Tick(75),
            final_experience_sequence: None,
            statistics_bytes: &serde_json::to_vec(&stats_4_late).unwrap(),
            learned_checkpoint_bytes: None,
            checkpoint_retention: ArchiveCheckpointRetention::TemporaryPeak,
        })
        .unwrap();
    drop(library);

    // Baseline healthy reopen captures canonical post-rebuild index order and authoritative files.
    let healthy = LineageLibrary::open(config.clone()).unwrap();
    let expected_snapshot = snapshot_archive_state(&healthy, &root);
    let expected_latest = healthy.latest_manifest_digests().unwrap();
    let expected_lives = healthy.life_manifest_digests().unwrap();
    assert_eq!(healthy.manifest_count().unwrap(), 9);
    assert_eq!(expected_lives.len(), 4);
    assert_eq!(expected_latest.len(), 5);
    drop(healthy);

    let db = root.join("lineage.db");
    let healthy_db_bytes = fs::read(&db).unwrap();
    assert!(healthy_db_bytes.len() >= 8192, "expected multi-page SQLite index");
    let (stale_wal, stale_shm) = capture_stale_wal_and_shm(&root);

    let assert_full_history = |rebuilt: &LineageLibrary, label: &str| {
        assert!(!root.join("lineage.db-journal").exists(), "{label}: stale rollback journal remained");
        assert_eq!(
            rebuilt.load_manifest_if_present(Blake3Digest::from_bytes([0xFF; 32])).unwrap(),
            None,
            "{label}: stale WAL phantom manifest leaked into rebuilt index"
        );
        assert_eq!(snapshot_archive_state(rebuilt, &root), expected_snapshot, "{label}: snapshot drifted");
        assert_eq!(rebuilt.manifest_count().unwrap(), 9, "{label}: manifest_count mismatch");
        assert_eq!(rebuilt.latest_manifest_digests().unwrap(), expected_latest, "{label}: latest digests mismatch");
        assert_eq!(rebuilt.life_manifest_digests().unwrap(), expected_lives, "{label}: life digests mismatch");

        assert_eq!(
            rebuilt.latest_manifest_for("run-history", OrganismId(11)).unwrap(),
            Some(receipt_1.committed_manifest_digest),
            "{label}: organism 11 latest"
        );
        assert_eq!(
            rebuilt.unique_life_for("run-history", OrganismId(11)).unwrap(),
            Some(receipt_1.committed_manifest_digest),
            "{label}: organism 11 unique life"
        );
        let life_1 = rebuilt.load_manifest(receipt_1.committed_manifest_digest).unwrap();
        assert_eq!(life_1.previous_manifest_digest, Some(birth_1));
        assert_eq!(life_1.life.as_ref().unwrap().final_experience_sequence, Some(ExperienceSequenceId(42)));
        assert_eq!(rebuilt.load_life_statistics(&life_1).unwrap(), stats_1);
        assert_eq!(rebuilt.load_brain_genome(&life_1).unwrap(), genome_1);
        let cp_1 = match &life_1.life.as_ref().unwrap().checkpoint {
            ArchiveCheckpointDisposition::Stored(r) => r,
            other => panic!("{label}: expected stored checkpoint for organism 11, got {other:?}"),
        };
        assert_eq!(rebuilt.read_checkpoint(cp_1).unwrap(), cp_1_bytes);

        assert_eq!(
            rebuilt.latest_manifest_for("run-history", OrganismId(12)).unwrap(),
            Some(receipt_2.committed_manifest_digest)
        );
        assert_eq!(
            rebuilt.unique_life_for("run-history", OrganismId(12)).unwrap(),
            Some(receipt_2.committed_manifest_digest)
        );
        let life_2 = rebuilt.load_manifest(receipt_2.committed_manifest_digest).unwrap();
        assert_eq!(life_2.previous_manifest_digest, Some(birth_2));
        assert_eq!(rebuilt.load_creature_genome(&life_2).unwrap(), composite_2.creature_genome);
        assert_eq!(rebuilt.load_life_statistics(&life_2).unwrap(), stats_2);
        let cp_2 = match &life_2.life.as_ref().unwrap().checkpoint {
            ArchiveCheckpointDisposition::Stored(r) => r,
            other => panic!("{label}: expected stored checkpoint for organism 12, got {other:?}"),
        };
        assert_eq!(rebuilt.read_checkpoint(cp_2).unwrap(), cp_2_bytes);

        assert_eq!(rebuilt.latest_manifest_for("run-history", OrganismId(13)).unwrap(), Some(birth_3));
        assert_eq!(rebuilt.unique_life_for("run-history", OrganismId(13)).unwrap(), None);
        let living_3 = rebuilt.load_manifest(birth_3).unwrap();
        assert_eq!(rebuilt.load_creature_genome(&living_3).unwrap(), composite_3.creature_genome);

        assert_eq!(
            rebuilt.latest_manifest_for("run-rewind", OrganismId(14)).unwrap(),
            Some(receipt_4_late.committed_manifest_digest)
        );
        assert_eq!(rebuilt.unique_life_for("run-rewind", OrganismId(14)).unwrap(), None);
        let life_4_early = rebuilt.load_manifest(receipt_4_early.committed_manifest_digest).unwrap();
        let life_4_late = rebuilt.load_manifest(receipt_4_late.committed_manifest_digest).unwrap();
        assert_eq!(life_4_early.previous_manifest_digest, Some(birth_4));
        assert_eq!(life_4_late.previous_manifest_digest, Some(birth_4));
        assert_eq!(rebuilt.load_life_statistics(&life_4_early).unwrap(), stats_4_early);
        assert_eq!(rebuilt.load_life_statistics(&life_4_late).unwrap(), stats_4_late);

        let legacy = rebuilt.load_manifest_if_present(legacy_digest).unwrap().unwrap();
        assert_eq!(
            rebuilt.lineage_genome_display_abi(&legacy).unwrap(),
            LineageGenomeDisplayAbi::LegacyNano512FounderV1
        );
    };

    for scenario in ["missing", "garbage", "truncated", "corrupt-page-2", "wrong-schema", "wrong-checkpoint-schema"] {
        match scenario {
            "missing" => {
                fs::remove_file(&db).unwrap();
                fs::write(root.join("lineage.db-wal"), &stale_wal).unwrap();
                fs::write(root.join("lineage.db-shm"), &stale_shm).unwrap();
                fs::write(root.join("lineage.db-journal"), b"stale rollback journal").unwrap();
            }
            "garbage" => {
                fs::write(&db, b"bad derived index").unwrap();
                fs::write(root.join("lineage.db-wal"), &stale_wal).unwrap();
                fs::write(root.join("lineage.db-shm"), &stale_shm).unwrap();
                fs::write(root.join("lineage.db-journal"), b"stale rollback journal").unwrap();
            }
            "truncated" => {
                fs::write(&db, &healthy_db_bytes[..64]).unwrap();
                fs::write(root.join("lineage.db-wal"), &stale_wal).unwrap();
                fs::write(root.join("lineage.db-shm"), &stale_shm).unwrap();
            }
            "corrupt-page-2" => {
                let mut damaged = healthy_db_bytes.clone();
                damaged[4096..8192].fill(0xFF);
                fs::write(&db, &damaged).unwrap();
                fs::write(root.join("lineage.db-wal"), b"corrupt wal sidecar").unwrap();
                fs::write(root.join("lineage.db-shm"), b"corrupt shm sidecar").unwrap();
            }
            "wrong-schema" => {
                fs::remove_file(&db).unwrap();
                let bad_schema = Connection::open(&db).unwrap();
                bad_schema.execute_batch("CREATE TABLE manifests(broken INTEGER);").unwrap();
                drop(bad_schema);
                fs::write(root.join("lineage.db-wal"), b"corrupt wal sidecar").unwrap();
                fs::write(root.join("lineage.db-shm"), b"corrupt shm sidecar").unwrap();
            }
            "wrong-checkpoint-schema" => {
                fs::remove_file(&db).unwrap();
                let bad_schema = Connection::open(&db).unwrap();
                bad_schema.execute_batch("CREATE TABLE checkpoint_manifests(broken INTEGER);").unwrap();
                drop(bad_schema);
                fs::write(root.join("lineage.db-wal"), b"corrupt wal sidecar").unwrap();
                fs::write(root.join("lineage.db-shm"), b"corrupt shm sidecar").unwrap();
            }
            _ => unreachable!(),
        }

        let rebuilt = LineageLibrary::open(config.clone()).unwrap();
        assert_full_history(&rebuilt, scenario);
        drop(rebuilt);
        assert_sqlite_integrity_ok(&root);
    }

    // Verify reconstructed checkpoint_manifests still enforces per-run temporary checkpoint limits on later deaths.
    let mut after_recovery = LineageLibrary::open(config.clone()).unwrap();
    let mut stats_3 = PassiveLifeStatistics::new(OrganismId(13), Tick(20)).unwrap();
    stats_3.finalize(Tick(210), "post-recovery retirement").unwrap();
    let stats_3_bytes = serde_json::to_vec(&stats_3).unwrap();
    let receipt_3 = after_recovery
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth_3,
            death_tick: Tick(210),
            final_experience_sequence: None,
            statistics_bytes: &stats_3_bytes,
            learned_checkpoint_bytes: Some(&[0x55; 1024]),
            checkpoint_retention: ArchiveCheckpointRetention::TemporaryPeak,
        })
        .unwrap();
    let life_3 = after_recovery.load_manifest(receipt_3.committed_manifest_digest).unwrap();
    assert!(matches!(
        life_3.life.as_ref().unwrap().checkpoint,
        ArchiveCheckpointDisposition::DowngradedToGeneticOnly { .. }
    ));
    drop(after_recovery);

    let final_open = LineageLibrary::open(config).unwrap();
    assert_eq!(final_open.manifest_count().unwrap(), 10);
    assert_eq!(final_open.life_manifest_digests().unwrap().len(), 5);
    assert_eq!(
        final_open
            .load_life_statistics(&final_open.load_manifest(receipt_3.committed_manifest_digest).unwrap())
            .unwrap(),
        stats_3
    );
    drop(final_open);
    assert_sqlite_integrity_ok(&root);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn locked_index_is_not_treated_as_corruption_and_fails_boundedly() {
    let root = temp_root("locked-index");
    let config = LineageLibraryConfig::profile_default(&root);
    let mut library = LineageLibrary::open(config.clone()).unwrap();
    let (genome, phenotype) = fixture(601, 61);
    let birth = library
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-locked",
            organism_id: OrganismId(61),
            birth_tick: Tick(3),
            genome: &genome,
            phenotype: &phenotype,
            foundation_asset_bytes: None,
        })
        .unwrap();
    let mut stats = PassiveLifeStatistics::new(OrganismId(61), Tick(3)).unwrap();
    stats.finalize(Tick(33), "locked retirement").unwrap();
    let stats_bytes = serde_json::to_vec(&stats).unwrap();
    let checkpoint_bytes = vec![0xA5_u8; ARCHIVE_PAGE_BYTES + 19];
    let receipt = library
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth,
            death_tick: Tick(33),
            final_experience_sequence: Some(ExperienceSequenceId(9)),
            statistics_bytes: &stats_bytes,
            learned_checkpoint_bytes: Some(&checkpoint_bytes),
            checkpoint_retention: ArchiveCheckpointRetention::Pinned,
        })
        .unwrap();
    drop(library);

    let db = root.join("lineage.db");
    let staging_marker = root.join("staging").join("in-flight.tmp");
    fs::write(&staging_marker, b"active-writer").unwrap();

    // Case 1: EXCLUSIVE lock blocks open_index itself.
    let exclusive_locker = Connection::open(&db).unwrap();
    exclusive_locker
        .execute_batch("PRAGMA locking_mode=EXCLUSIVE; BEGIN EXCLUSIVE; DELETE FROM manifests WHERE 0;")
        .unwrap();
    let started = Instant::now();
    let err = LineageLibrary::open(config.clone()).err().expect("exclusive lock must fail open");
    let elapsed = started.elapsed();
    assert!(
        matches!(&err, ArchiveError::Sqlite(sql) if sql.sqlite_error_code() == Some(ErrorCode::DatabaseBusy)),
        "expected SQLite busy error under exclusive lock, got {err:?}"
    );
    assert!(elapsed < Duration::from_secs(3), "busy open took too long: {elapsed:?}");
    assert!(db.is_file(), "exclusive lock must not delete lineage.db");
    assert!(staging_marker.is_file(), "failed locked open must not wipe active staging files");
    exclusive_locker.execute_batch("ROLLBACK;").unwrap();
    drop(exclusive_locker);

    // Case 2: WAL write lock (BEGIN IMMEDIATE) blocks index rebuild without treating the DB as corrupt.
    let mut wal_locker = Connection::open(&db).unwrap();
    let tx = wal_locker.transaction_with_behavior(TransactionBehavior::Immediate).unwrap();
    tx.execute("DELETE FROM manifests WHERE 0", []).unwrap();
    let started = Instant::now();
    let err = LineageLibrary::open(config.clone()).err().expect("WAL write lock must fail open");
    let elapsed = started.elapsed();
    assert!(
        matches!(&err, ArchiveError::Sqlite(sql) if sql.sqlite_error_code() == Some(ErrorCode::DatabaseBusy)),
        "expected SQLite busy error under WAL write lock, got {err:?}"
    );
    assert!(elapsed < Duration::from_secs(3), "busy WAL open took too long: {elapsed:?}");
    assert!(db.is_file(), "WAL write lock must not delete lineage.db");
    assert!(staging_marker.is_file(), "failed WAL-locked open must not wipe active staging files");
    tx.commit().unwrap();
    drop(wal_locker);

    let reopened = LineageLibrary::open(config).unwrap();
    assert!(!staging_marker.exists(), "successful reopen should clear stale staging files");
    assert_eq!(reopened.manifest_count().unwrap(), 2);
    assert_eq!(
        reopened.latest_manifest_for("run-locked", OrganismId(61)).unwrap(),
        Some(receipt.committed_manifest_digest)
    );
    let life = reopened.load_manifest(receipt.committed_manifest_digest).unwrap();
    assert_eq!(reopened.load_life_statistics(&life).unwrap(), stats);
    let checkpoint = match &life.life.as_ref().unwrap().checkpoint {
        ArchiveCheckpointDisposition::Stored(r) => r,
        other => panic!("expected stored checkpoint, got {other:?}"),
    };
    assert_eq!(reopened.read_checkpoint(checkpoint).unwrap(), checkpoint_bytes);
    drop(reopened);
    assert_sqlite_integrity_ok(&root);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn permission_and_unopenable_index_failures_preserve_existing_index_and_archive() {
    let root = temp_root("permission-index");
    let config = LineageLibraryConfig::profile_default(&root);
    let mut library = LineageLibrary::open(config.clone()).unwrap();
    let (genome, phenotype) = fixture(602, 62);
    let birth = library
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-perm",
            organism_id: OrganismId(62),
            birth_tick: Tick(1),
            genome: &genome,
            phenotype: &phenotype,
            foundation_asset_bytes: None,
        })
        .unwrap();
    let mut stats = PassiveLifeStatistics::new(OrganismId(62), Tick(1)).unwrap();
    stats.finalize(Tick(21), "permission fixture").unwrap();
    let stats_bytes = serde_json::to_vec(&stats).unwrap();
    let receipt = library
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth,
            death_tick: Tick(21),
            final_experience_sequence: None,
            statistics_bytes: &stats_bytes,
            learned_checkpoint_bytes: None,
            checkpoint_retention: ArchiveCheckpointRetention::TemporaryPeak,
        })
        .unwrap();
    drop(library);

    let db = root.join("lineage.db");
    let original_db_bytes = fs::read(&db).unwrap();
    let original_perms = fs::metadata(&db).unwrap().permissions();
    let staging_marker = root.join("staging").join("preserve.tmp");
    fs::write(&staging_marker, b"keep-staging").unwrap();

    // Case 1: Read-only lineage.db must fail cleanly without deleting or replacing the file.
    // On Unix running as root (CAP_DAC_OVERRIDE), chmod 0444 does not block writes; probe enforcement first.
    let mut readonly_perms = original_perms.clone();
    readonly_perms.set_readonly(true);
    fs::set_permissions(&db, readonly_perms).unwrap();
    let readonly_enforced = fs::OpenOptions::new().write(true).open(&db).is_err();
    #[cfg(windows)]
    assert!(readonly_enforced, "Windows must enforce read-only attribute on lineage.db");
    if readonly_enforced {
        let readonly_err = LineageLibrary::open(config.clone()).err().expect("read-only index must fail open");
        assert!(
            matches!(
                &readonly_err,
                ArchiveError::Sqlite(sql)
                    if matches!(
                        sql.sqlite_error_code(),
                        Some(ErrorCode::ReadOnly | ErrorCode::PermissionDenied | ErrorCode::CannotOpen)
                    )
            ),
            "expected SQLite read-only/permission error, got {readonly_err:?}"
        );
        assert!(db.is_file(), "read-only lineage.db must not be deleted");
        assert_eq!(fs::read(&db).unwrap(), original_db_bytes, "read-only lineage.db bytes must stay intact");
        assert!(staging_marker.is_file(), "failed permission open must not wipe staging");
    }

    fs::set_permissions(&db, original_perms).unwrap();

    // Case 2: Unopenable non-file path (directory at lineage.db) must fail without deleting it.
    fs::remove_file(&db).unwrap();
    fs::create_dir(&db).unwrap();
    let dir_sentinel = db.join("keep.txt");
    fs::write(&dir_sentinel, b"do-not-delete").unwrap();

    let dir_err = LineageLibrary::open(config.clone()).err().expect("directory at lineage.db must fail open");
    assert!(
        matches!(&dir_err, ArchiveError::Sqlite(sql) if sql.sqlite_error_code() == Some(ErrorCode::CannotOpen)),
        "expected SQLite CannotOpen when lineage.db is a directory, got {dir_err:?}"
    );
    assert!(dir_sentinel.is_file(), "directory at lineage.db must not be removed");
    assert!(staging_marker.is_file(), "failed unopenable open must not wipe staging");

    fs::remove_dir_all(db).unwrap();

    let reopened = LineageLibrary::open(config).unwrap();
    assert!(!staging_marker.exists());
    assert_eq!(reopened.manifest_count().unwrap(), 2);
    assert_eq!(
        reopened.latest_manifest_for("run-perm", OrganismId(62)).unwrap(),
        Some(receipt.committed_manifest_digest)
    );
    assert_eq!(reopened.unique_life_for("run-perm", OrganismId(62)).unwrap(), Some(receipt.committed_manifest_digest));
    let life = reopened.load_manifest(receipt.committed_manifest_digest).unwrap();
    assert_eq!(reopened.load_life_statistics(&life).unwrap(), stats);
    drop(reopened);
    assert_sqlite_integrity_ok(&root);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn healthy_archive_reopen_and_concurrent_reader_preserve_history() {
    let root = temp_root("healthy-concurrent");
    let config = LineageLibraryConfig::profile_default(&root);
    let mut primary = LineageLibrary::open(config.clone()).unwrap();

    let (genome_1, phenotype_1) = fixture(603, 71);
    let birth_1 = primary
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-healthy",
            organism_id: OrganismId(71),
            birth_tick: Tick(2),
            genome: &genome_1,
            phenotype: &phenotype_1,
            foundation_asset_bytes: None,
        })
        .unwrap();
    let mut stats_1 = PassiveLifeStatistics::new(OrganismId(71), Tick(2)).unwrap();
    stats_1.observe(PassiveLifeEvent::FoodOutcome { beneficial: true }).unwrap();
    stats_1.finalize(Tick(40), "healthy retirement 1").unwrap();
    let cp_1_bytes = vec![0x3C_u8; ARCHIVE_PAGE_BYTES + 11];
    let receipt_1 = primary
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth_1,
            death_tick: Tick(40),
            final_experience_sequence: Some(ExperienceSequenceId(15)),
            statistics_bytes: &serde_json::to_vec(&stats_1).unwrap(),
            learned_checkpoint_bytes: Some(&cp_1_bytes),
            checkpoint_retention: ArchiveCheckpointRetention::AutomaticPermanent,
        })
        .unwrap();

    // Opening a second handle while the primary handle stays open (as the lineage UI panel does) must succeed cleanly.
    let secondary = LineageLibrary::open(config.clone()).unwrap();
    assert_eq!(secondary.manifest_count().unwrap(), 2);
    assert_eq!(
        secondary.latest_manifest_for("run-healthy", OrganismId(71)).unwrap(),
        Some(receipt_1.committed_manifest_digest)
    );
    let life_1_view = secondary.load_manifest(receipt_1.committed_manifest_digest).unwrap();
    assert_eq!(secondary.load_life_statistics(&life_1_view).unwrap(), stats_1);
    let cp_1_ref = match &life_1_view.life.as_ref().unwrap().checkpoint {
        ArchiveCheckpointDisposition::Stored(r) => r,
        other => panic!("expected stored checkpoint, got {other:?}"),
    };
    assert_eq!(secondary.read_checkpoint(cp_1_ref).unwrap(), cp_1_bytes);
    drop(secondary);

    // Primary handle remains fully usable for subsequent ageing and death archiving.
    let (genome_2, phenotype_2) = fixture(604, 72);
    let birth_2 = primary
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-healthy",
            organism_id: OrganismId(72),
            birth_tick: Tick(41),
            genome: &genome_2,
            phenotype: &phenotype_2,
            foundation_asset_bytes: None,
        })
        .unwrap();
    let mut stats_2 = PassiveLifeStatistics::new(OrganismId(72), Tick(41)).unwrap();
    stats_2.finalize(Tick(95), "healthy retirement 2").unwrap();
    let receipt_2 = primary
        .archive_life(LifeArchiveInput {
            birth_manifest_digest: birth_2,
            death_tick: Tick(95),
            final_experience_sequence: None,
            statistics_bytes: &serde_json::to_vec(&stats_2).unwrap(),
            learned_checkpoint_bytes: None,
            checkpoint_retention: ArchiveCheckpointRetention::TemporaryPeak,
        })
        .unwrap();
    drop(primary);

    let reopened = LineageLibrary::open(config).unwrap();
    assert_eq!(reopened.manifest_count().unwrap(), 4);
    assert_eq!(reopened.life_manifest_digests().unwrap().len(), 2);
    assert_eq!(
        reopened.unique_life_for("run-healthy", OrganismId(71)).unwrap(),
        Some(receipt_1.committed_manifest_digest)
    );
    assert_eq!(
        reopened.unique_life_for("run-healthy", OrganismId(72)).unwrap(),
        Some(receipt_2.committed_manifest_digest)
    );
    let life_1 = reopened.load_manifest(receipt_1.committed_manifest_digest).unwrap();
    let life_2 = reopened.load_manifest(receipt_2.committed_manifest_digest).unwrap();
    assert_eq!(reopened.load_life_statistics(&life_1).unwrap(), stats_1);
    assert_eq!(reopened.load_life_statistics(&life_2).unwrap(), stats_2);
    drop(reopened);
    assert_sqlite_integrity_ok(&root);
    fs::remove_dir_all(root).unwrap();
}
