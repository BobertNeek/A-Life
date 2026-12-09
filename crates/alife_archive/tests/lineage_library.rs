use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

use alife_archive::{
    CompositeGeneticArchiveBatchInput, CompositeGeneticArchiveInput, GeneticArchiveInput,
    LifeArchiveInput, LineageGenomeDisplayAbi, LineageLibrary, LineageLibraryConfig,
    ARCHIVE_PAGE_BYTES,
};
use alife_core::{
    ArchiveCheckpointDisposition, ArchiveCheckpointRetention, ArchiveLearnedCapturePolicy,
    Blake3Digest, BrainCapacityClass, BrainGenome, BrainPhenotype, CreatureArchiveManifest,
    CreatureGenome, DevelopmentState, FoundationGeneticIdentity, FoundationWeightAsset,
    N512FounderProjectionReceipt, NormalizedScalar, OrganismId, PassiveLifeEvent,
    PassiveLifeStatistics, PhenotypeCompiler, SensorProfile, Tick,
};
use rusqlite::{Connection, OpenFlags};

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
    let foundation_identity = FoundationGeneticIdentity::new(
        0x4E32_3034_385F_5631,
        1,
        0x4E32_3034_385F_FA11,
        BrainCapacityClass::N2048_ID,
    )
    .unwrap();
    let creature_genome = CreatureGenome::early_mammal_founder(seed, foundation_identity).unwrap();
    let expressed = creature_genome.express().unwrap();
    let development = expressed
        .development_state_at(Tick::new(u64::from(
            expressed.development.maturation_duration_ticks,
        )))
        .unwrap();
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
    fn visit(
        root: &Path,
        directory: &Path,
        topology: &mut BTreeSet<String>,
        files: &mut BTreeMap<String, Vec<u8>>,
    ) {
        for entry in fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let relative = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .to_string();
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

fn snapshot_manifest_rows(
    root: &Path,
) -> Vec<(String, String, String, String, i64, Option<String>)> {
    let connection =
        Connection::open_with_flags(root.join("lineage.db"), OpenFlags::SQLITE_OPEN_READ_ONLY)
            .unwrap();
    let mut statement = connection
        .prepare(
            "SELECT digest,source_run_id,organism_id,genome_id,is_life,death_tick \
             FROM manifests ORDER BY rowid",
        )
        .unwrap();
    statement
        .query_map([], |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get(3)?,
                row.get(4)?,
                row.get(5)?,
            ))
        })
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

fn snapshot_archive_state(library: &LineageLibrary, root: &Path) -> ArchiveStateSnapshot {
    let manifest_count = library.manifest_count().unwrap();
    let latest = library.latest_manifest_digests().unwrap();
    let manifest_rows = snapshot_manifest_rows(root);
    let (topology, files) = snapshot_archive_files(root);
    ArchiveStateSnapshot {
        manifest_count,
        latest,
        manifest_rows,
        topology,
        files,
    }
}

fn digest_hex_for_test(digest: Blake3Digest) -> String {
    digest
        .bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn temp_root(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "alife-lineage-{label}-{}-{nonce}",
        std::process::id()
    ))
}

fn install_checked_player_legacy_nano512_v1_archive(root: &Path) -> Blake3Digest {
    fn exact_fixture_bytes(bytes: &'static [u8]) -> &'static [u8] {
        bytes
            .strip_suffix(b"\r\n")
            .or_else(|| bytes.strip_suffix(b"\n"))
            .unwrap_or(bytes)
    }

    let genome_bytes = exact_fixture_bytes(include_bytes!(
        "fixtures/legacy_nano512_v1/genome-d2ece060feea0150ed2889631ccd826d3115c852024e93f054dc91910c15fb28.json"
    ));
    let manifest_bytes = exact_fixture_bytes(include_bytes!(
        "fixtures/legacy_nano512_v1/manifest-8a77a441ac89ad94c621a33f595c36deb25109d2cc4d04282491209ce7de51dd.json"
    ));
    let genome_digest = Blake3Digest::from_bytes(*blake3::hash(genome_bytes).as_bytes());
    let manifest_digest = Blake3Digest::from_bytes(*blake3::hash(manifest_bytes).as_bytes());
    assert_eq!(
        digest_hex_for_test(genome_digest),
        "d2ece060feea0150ed2889631ccd826d3115c852024e93f054dc91910c15fb28"
    );
    assert_eq!(
        digest_hex_for_test(manifest_digest),
        "8a77a441ac89ad94c621a33f595c36deb25109d2cc4d04282491209ce7de51dd"
    );
    let manifest: CreatureArchiveManifest = serde_json::from_slice(manifest_bytes).unwrap();
    assert_eq!(manifest.genetic.genome_asset.digest, genome_digest);

    let foundation =
        FoundationWeightAsset::builtin_nano512_v1(SensorProfile::PrivilegedAffordanceV1).unwrap();
    let foundation_bytes = foundation.encode_canonical().unwrap();
    let foundation_reference = manifest.genetic.foundation_asset.as_ref().unwrap();
    assert_eq!(
        foundation_reference.digest,
        Blake3Digest::from_bytes(*blake3::hash(&foundation_bytes).as_bytes())
    );
    assert_eq!(
        manifest.genetic.foundation_payload_digest,
        Some(foundation.digest())
    );
    assert_eq!(
        foundation_reference.size_bytes,
        u64::try_from(foundation_bytes.len()).unwrap()
    );

    let genome_root = root.join("assets").join(digest_hex_for_test(genome_digest));
    let foundation_root = root
        .join("assets")
        .join(digest_hex_for_test(foundation_reference.digest));
    fs::create_dir_all(&genome_root).unwrap();
    fs::create_dir_all(&foundation_root).unwrap();
    fs::create_dir_all(root.join("manifests")).unwrap();
    fs::write(genome_root.join("payload.bin"), genome_bytes).unwrap();
    fs::write(foundation_root.join("payload.bin"), foundation_bytes).unwrap();
    fs::write(
        root.join("manifests")
            .join(format!("{}.json", digest_hex_for_test(manifest_digest))),
        manifest_bytes,
    )
    .unwrap();
    manifest_digest
}

fn fixture(seed: u64, organism_raw: u64) -> (BrainGenome, alife_core::BrainPhenotype) {
    let capacity = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID).unwrap();
    let genome = BrainGenome::scaffold(seed, capacity.id());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.25).unwrap());
    let phenotype = PhenotypeCompiler::compile(
        &genome,
        &capacity,
        &development,
        SensorProfile::GroundedObjectSlotsV1,
    )
    .unwrap();
    assert_ne!(organism_raw, 0);
    (genome, phenotype)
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
    assert_eq!(
        display_abi.label(),
        "Legacy Nano512 founder v1 (display only)"
    );
    assert!(!display_abi.runtime_admissible());
    assert!(
        library.load_brain_genome(&manifest).is_err(),
        "legacy display compatibility must not become canonical runtime admission"
    );

    drop(library);
    fs::remove_dir_all(root).unwrap();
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
    assert_eq!(library.load_brain_genome(&birth_manifest).unwrap(), genome);
    assert_eq!(library.latest_manifest_digests().unwrap(), vec![birth]);
    let checkpoint_bytes = (0..(ARCHIVE_PAGE_BYTES * 2 + 137))
        .map(|index| (index % 251) as u8)
        .collect::<Vec<_>>();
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
    let manifest = library
        .load_manifest(receipt.committed_manifest_digest)
        .unwrap();
    let life = manifest.life.unwrap();
    let checkpoint = match &life.checkpoint {
        ArchiveCheckpointDisposition::Stored(reference) => reference,
        other => panic!("expected stored checkpoint, got {other:?}"),
    };
    assert_eq!(checkpoint.pages.len(), 3);
    assert_eq!(
        library.read_checkpoint(checkpoint).unwrap(),
        checkpoint_bytes
    );
    assert_eq!(library.manifest_count().unwrap(), 2);
    assert_eq!(
        library.latest_manifest_digests().unwrap(),
        vec![receipt.committed_manifest_digest]
    );
    drop(library);

    fs::remove_file(root.join("lineage.db")).unwrap();
    let rebuilt = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
    assert_eq!(rebuilt.manifest_count().unwrap(), 2);
    assert_eq!(
        rebuilt
            .latest_manifest_for("run-alpha", OrganismId(7))
            .unwrap(),
        Some(receipt.committed_manifest_digest)
    );
    drop(rebuilt);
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
    statistics
        .observe(PassiveLifeEvent::FoodOutcome { beneficial: true })
        .unwrap();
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
    let manifest = library
        .load_manifest(receipt.committed_manifest_digest)
        .unwrap();
    assert_eq!(library.load_life_statistics(&manifest).unwrap(), statistics);
    assert_eq!(
        library.life_manifest_digests().unwrap(),
        vec![receipt.committed_manifest_digest]
    );
    drop(library);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn quota_downgrades_automatic_capture_but_never_blocks_genetic_archive_or_pin() {
    assert_eq!(ArchiveLearnedCapturePolicy::GeneticOnly.retention(), None);
    assert_eq!(
        ArchiveLearnedCapturePolicy::Pinned.retention(),
        Some(ArchiveCheckpointRetention::Pinned)
    );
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
    statistics_a
        .finalize(Tick(9), "fixture retirement")
        .unwrap();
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
    let automatic_manifest = library
        .load_manifest(automatic.committed_manifest_digest)
        .unwrap();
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
    statistics_b
        .finalize(Tick(10), "fixture retirement")
        .unwrap();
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
    let pinned_manifest = library
        .load_manifest(pinned.committed_manifest_digest)
        .unwrap();
    assert!(matches!(
        pinned_manifest.life.unwrap().checkpoint,
        ArchiveCheckpointDisposition::Stored(_)
    ));
    assert_eq!(library.manifest_count().unwrap(), 4);
    drop(library);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn reused_checkpoint_must_retain_every_original_page() {
    for missing in [false, true] {
        let root = temp_root("corrupt-shared-checkpoint");
        let mut library =
            LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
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
        let manifest = library
            .load_manifest(receipt.committed_manifest_digest)
            .unwrap();
        let checkpoint = match manifest.life.unwrap().checkpoint {
            ArchiveCheckpointDisposition::Stored(reference) => reference,
            other => panic!("expected stored checkpoint, got {other:?}"),
        };
        let page = root
            .join("checkpoints")
            .join(digest_hex_for_test(checkpoint.digest))
            .join(format!(
                "00000000-{}.zst",
                digest_hex_for_test(checkpoint.pages[0].digest)
            ));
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

#[test]
fn n2048_birth_copies_the_exact_shipped_foundation_asset() {
    let root = temp_root("foundation");
    let mut library = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
    let capacity = BrainCapacityClass::n2048();
    let genome = BrainGenome::scaffold(303, capacity.id());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.25).unwrap());
    let foundation =
        FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let phenotype = PhenotypeCompiler::compile_from_foundation_asset(
        &genome,
        &capacity,
        &development,
        SensorProfile::GroundedObjectSlotsV1,
        &foundation,
    )
    .unwrap();
    let foundation_bytes = foundation.encode_canonical().unwrap();
    let birth = library
        .archive_birth(GeneticArchiveInput {
            source_run_id: "run-foundation",
            organism_id: OrganismId(10),
            birth_tick: Tick::ZERO,
            genome: &genome,
            phenotype: &phenotype,
            foundation_asset_bytes: Some(&foundation_bytes),
        })
        .unwrap();
    let manifest = library.load_manifest(birth).unwrap();
    assert_eq!(
        manifest.genetic.foundation_payload_digest,
        Some(foundation.digest())
    );
    assert_eq!(
        manifest.genetic.foundation_asset.unwrap().size_bytes,
        foundation_bytes.len() as u64
    );
    assert_eq!(fs::read_dir(root.join("assets")).unwrap().count(), 2);
    drop(library);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn composite_birth_round_trips_complete_creature_genome_provenance() {
    let root = temp_root("composite-genome");
    let mut library = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
    let foundation_identity = FoundationGeneticIdentity::new(
        0x4E32_3034_385F_5631,
        1,
        0x4E32_3034_385F_FA11,
        BrainCapacityClass::N2048_ID,
    )
    .unwrap();
    let maternal = CreatureGenome::early_mammal_founder(701, foundation_identity).unwrap();
    let paternal = CreatureGenome::early_mammal_founder(702, foundation_identity).unwrap();
    let child = CreatureGenome::reproduce(&maternal, &paternal, 703).unwrap();
    let expressed = child.express().unwrap();
    let development = expressed
        .development_state_at(Tick::new(u64::from(
            expressed.development.maturation_duration_ticks,
        )))
        .unwrap();
    let foundation =
        FoundationWeightAsset::builtin_n2048_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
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
    assert_eq!(restored.foundation, foundation_identity);
    assert!(manifest.genetic.composite_genome_asset.is_some());

    drop(library);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn composite_creature_bundle_round_trip_preserves_the_composite_genome_asset() {
    let source_root = temp_root("composite-bundle-source");
    let import_root = temp_root("composite-bundle-import");
    let bundle_path = temp_root("composite-bundle").with_extension("alife-creature");
    let mut source =
        LineageLibrary::open(LineageLibraryConfig::profile_default(&source_root)).unwrap();
    let fixture = generic_composite_fixture(705, SensorProfile::GroundedObjectSlotsV1);
    let manifest_digest = source
        .archive_composite_birth(CompositeGeneticArchiveInput {
            source_run_id: "composite-bundle-source",
            organism_id: OrganismId(705),
            birth_tick: Tick::new(10),
            creature_genome: &fixture.creature_genome,
            phenotype: &fixture.phenotype,
            foundation_asset_bytes: &fixture.foundation_asset_bytes,
        })
        .unwrap();
    source
        .export_creature_bundle(manifest_digest, &bundle_path)
        .unwrap();
    let mut imported =
        LineageLibrary::open(LineageLibraryConfig::profile_default(&import_root)).unwrap();

    let receipt = imported.import_bundle(&bundle_path).unwrap();
    let manifest = imported.load_manifest(receipt.manifest_digests[0]).unwrap();

    assert_eq!(receipt.manifest_digests, vec![manifest_digest]);
    assert!(manifest.genetic.composite_genome_asset.is_some());
    assert_eq!(
        imported.load_creature_genome(&manifest).unwrap(),
        fixture.creature_genome
    );
    drop(imported);
    drop(source);
    fs::remove_dir_all(source_root).unwrap();
    fs::remove_dir_all(import_root).unwrap();
    fs::remove_file(bundle_path).unwrap();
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
    let cas_path = root
        .join("assets")
        .join(digest_hex_for_test(foundation_digest))
        .join("payload.bin");
    fs::write(&cas_path, b"corrupted composite foundation bytes").unwrap();

    let error = library.load_manifest(manifest_digest).unwrap_err();

    assert!(error.to_string().contains("digest") || error.to_string().contains("foundation"));
    drop(library);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn composite_birth_batch_commit_publishes_every_founder_in_input_order() {
    let root = temp_root("batch-commit-order");
    let library = LineageLibrary::open(LineageLibraryConfig::profile_default(&root)).unwrap();
    let first = generic_composite_fixture(930, SensorProfile::GroundedObjectSlotsV1);
    let second = generic_composite_fixture(931, SensorProfile::GroundedObjectSlotsV1);
    let prepared = library
        .prepare_composite_birth_batch(&[
            first.input("batch-commit-order", OrganismId(930), Tick::new(30)),
            second.input("batch-commit-order", OrganismId(931), Tick::new(31)),
        ])
        .unwrap();
    let expected = prepared.manifest_digests();

    assert_eq!(library.manifest_count().unwrap(), 0);
    assert!(root.join("manifests").read_dir().unwrap().next().is_none());

    let committed = library.commit_composite_birth_batch(prepared).unwrap();
    assert_eq!(committed.len(), 2);
    assert_eq!(committed.manifest_digests(), expected);
    assert_eq!(committed.entries()[0].organism_id(), OrganismId(930));
    assert_eq!(committed.entries()[1].organism_id(), OrganismId(931));
    assert_eq!(library.manifest_count().unwrap(), 2);
    for digest in expected {
        assert_eq!(library.load_manifest(digest).unwrap().life, None);
    }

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
    let database_usable: i64 = connection
        .query_row("SELECT COUNT(*) FROM manifests", [], |row| row.get(0))
        .unwrap();
    assert_eq!(database_usable, 0);
    drop(connection);

    drop(library);
    fs::remove_dir_all(root).unwrap();
}
