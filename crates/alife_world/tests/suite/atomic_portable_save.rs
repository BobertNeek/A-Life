use std::fs;

use alife_core::{BrainScaleTier, OrganismId, Vec3f};
use alife_world::{
    persistence::{PersistenceError, PortableSaveFile},
    HeadlessScenarioBuilder,
};

use crate::fx;

fn fixture(name: &str) -> PortableSaveFile {
    let world = HeadlessScenarioBuilder::new(4242)
        .agent("creature", OrganismId(1), Vec3f::ZERO)
        .food("berry", Vec3f::new(1.0, 0.0, 0.0), 0.75)
        .build()
        .unwrap();
    fx::save_world(name, &world, BrainScaleTier::Nano512, vec![])
}

#[test]
fn save_creation_and_replacement_preserve_exact_world_state_and_budget() {
    let root = fx::temp_root("alife-atomic-portable-save", "replace");
    let budget = alife_storage::OutputBudget::register(&root, 8 * 1024 * 1024).unwrap();
    let path = root.join("creature.alife.json");
    let mut save = fixture("first");
    save.to_json_file(&path).unwrap();
    save.save_id = "replacement \"\r\n\u{1f340}".repeat(8_192);
    save.to_json_file(&path).unwrap();
    let bytes = fs::read(&path).unwrap();
    assert_eq!(bytes, save.to_json_string_pretty().unwrap().as_bytes());
    let restored = PortableSaveFile::from_json_file(&path).unwrap();
    assert_eq!(restored, save);
    assert_eq!(
        restored.restore_headless_world().unwrap().canonical_signature_digest().unwrap(),
        save.restore_headless_world().unwrap().canonical_signature_digest().unwrap()
    );
    assert_eq!((fs::read_dir(&root).unwrap().count(), budget.usage().unwrap().used), (1, bytes.len() as u64));
    alife_storage::remove_dir_all(&root).unwrap();
    assert_eq!(budget.usage().unwrap().used, 0);
}

#[test]
fn failed_save_write_keeps_previous_save_readable_and_releases_staging_budget() {
    let root = fx::temp_root("alife-atomic-portable-save", "write-failure");
    let original = fixture("previous");
    let bytes = original.to_json_string_pretty().unwrap().into_bytes();
    let budget = alife_storage::OutputBudget::register(&root, bytes.len() as u64 + 64 * 1024).unwrap();
    let path = root.join("creature.alife.json");
    alife_storage::write(&path, &bytes).unwrap();
    let mut replacement = original.clone();
    replacement.save_id = "larger\nreplacement".repeat(8_192);
    assert!(matches!(replacement.to_json_file(&path), Err(PersistenceError::Io(_))));
    assert_eq!(fs::read(&path).unwrap(), bytes);
    let restored = PortableSaveFile::from_json_file(&path).unwrap();
    assert_eq!((restored.save_id, restored.world), (original.save_id, original.world));
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    let u = budget.usage().unwrap();
    assert!(u.used == bytes.len() as u64 && u.reserved == 0 && u.high_water > u.used && u.high_water <= u.limit);
    alife_storage::remove_dir_all(&root).unwrap();
}

#[test]
fn failed_save_publication_preserves_destination_and_cleans_its_staged_file() {
    let root = fx::temp_root("alife-atomic-portable-save", "publication-failure");
    let budget = alife_storage::OutputBudget::register(&root, 8 * 1024 * 1024).unwrap();
    let path = root.join("creature.alife.json");
    fs::create_dir(&path).unwrap();
    let sentinel = path.join("recoverable-state");
    alife_storage::write(&sentinel, b"preserve this").unwrap();
    assert!(fixture("replacement").to_json_file(&path).is_err());
    assert_eq!(
        (fs::read(&sentinel).unwrap(), fs::read_dir(&root).unwrap().count(), budget.usage().unwrap().used),
        (b"preserve this".to_vec(), 1, 13)
    );
    alife_storage::remove_dir_all(&root).unwrap();
}
