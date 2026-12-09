use super::*;
use std::sync::{atomic::AtomicU64, Barrier};

static SEQUENCE: AtomicU64 = AtomicU64::new(1);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "alife-output-budget-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn rejects_growth_before_the_underlying_write_and_releases_failed_staging() {
    let f = Fixture::new();
    let b = OutputBudget::register(&f.0, 4).unwrap();
    let path = f.0.join("payload");
    let file = File::create(&path).unwrap();
    let mut w = writer(&path, file).unwrap();
    assert_eq!(
        w.write(b"12345").unwrap_err().kind(),
        io::ErrorKind::StorageFull
    );
    assert_eq!(fs::metadata(&path).unwrap().len(), 0);
    assert_eq!(b.usage().unwrap().used, 0);
    w.write_all(b"1234").unwrap();
    drop(w);
    assert_eq!(b.usage().unwrap().used, 4);
    remove_file(&path).unwrap();
    assert_eq!(b.usage().unwrap().used, 0);
    write(&path, b"next").unwrap();
    assert!(b.usage().unwrap().high_water <= 4);
}

#[test]
fn concurrent_writers_share_one_cap() {
    let f = Fixture::new();
    let b = OutputBudget::register(&f.0, 8).unwrap();
    let gate = Arc::new(Barrier::new(3));
    let jobs = (0..2)
        .map(|i| {
            let path = f.0.join(format!("worker-{i}"));
            let gate = gate.clone();
            std::thread::spawn(move || {
                let file = File::create(&path).unwrap();
                let mut w = writer(path, file).unwrap();
                gate.wait();
                w.write_all(b"12345678")
            })
        })
        .collect::<Vec<_>>();
    gate.wait();
    let success = jobs
        .into_iter()
        .map(|j| j.join().unwrap().is_ok())
        .filter(|ok| *ok)
        .count();
    assert_eq!(success, 1);
    assert_eq!(b.usage().unwrap().used, 8);
    assert!(b.usage().unwrap().high_water <= 8);
}

#[test]
fn hard_link_staging_is_counted_and_duplicate_publication_does_not_charge_again() {
    let f = Fixture::new();
    let b = OutputBudget::register(&f.0, 12).unwrap();
    let staged = f.0.join("staged");
    let final_path = f.0.join("final");
    write(&staged, b"123456").unwrap();
    hard_link(&staged, &final_path).unwrap();
    assert_eq!(b.usage().unwrap().used, 12);
    assert_eq!(
        hard_link(&staged, &final_path).unwrap_err().kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(b.usage().unwrap().used, 12);
    remove_file(staged).unwrap();
    assert_eq!(b.usage().unwrap().used, 6);
    assert!(write(&final_path, b"changed").is_err());
    assert_eq!(fs::read(final_path).unwrap(), b"123456");
}

#[test]
fn staged_replace_preserves_existing_bytes_on_quota_error() {
    let f = Fixture::new();
    let original = f.0.join("current");
    fs::write(&original, b"saved").unwrap();
    let b = OutputBudget::register(&f.0, 9).unwrap();
    let staged = f.0.join("pending");
    assert!(write(&staged, b"oversize").is_err());
    assert_eq!(fs::read(&original).unwrap(), b"saved");
    write(&staged, b"next").unwrap();
    rename(&staged, &original).unwrap();
    assert_eq!(b.usage().unwrap().used, 4);
    assert_eq!(fs::read(original).unwrap(), b"next");
}

#[test]
fn rename_cannot_unlink_a_live_destination_writer() {
    let f = Fixture::new();
    let budget = OutputBudget::register(&f.0, 16).unwrap();
    let destination = f.0.join("destination");
    let staged = f.0.join("staged");
    let mut active = writer(&destination, File::create(&destination).unwrap()).unwrap();
    active.write_all(b"old").unwrap();
    write(&staged, b"replacement").unwrap();
    let before = budget.usage().unwrap();
    assert!(rename(&staged, &destination).is_err());
    assert_eq!(fs::read(&staged).unwrap(), b"replacement");
    assert_eq!(fs::read(&destination).unwrap(), b"old");
    assert_eq!(budget.usage().unwrap(), before);
    drop(active);
    rename(&staged, &destination).unwrap();
    assert_eq!(fs::read(destination).unwrap(), b"replacement");
    assert_eq!(budget.usage().unwrap().used, 11);
}

#[cfg(windows)]
#[test]
fn windows_verbatim_and_case_variants_resolve_to_same_scope() {
    let f = Fixture::new();
    let b = OutputBudget::register(&f.0, 4).unwrap();
    let canonical = fs::canonicalize(&f.0).unwrap();
    let text = canonical.to_str().unwrap();
    let ordinary = text
        .strip_prefix(r"\\?\")
        .unwrap_or(text)
        .to_ascii_lowercase();
    write(PathBuf::from(ordinary).join("payload"), b"1234").unwrap();
    assert_eq!(b.usage().unwrap().used, 4);
    assert!(write(canonical.join("other"), b"x").is_err());
}
