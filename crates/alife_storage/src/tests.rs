use super::*;
use std::sync::Barrier;

#[cfg(feature = "write-receipts")]
#[test]
fn write_receipts_are_scoped_to_one_tree_and_subscription_lifetime() {
    let temp = TemporaryDirectory::new().unwrap();
    let root = temp.path().join("private");
    fs::create_dir(&root).unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = seen.clone();
    let guard = write_receipts::subscribe(root.clone(), move |path, handle, bytes| {
        sink.lock().unwrap().push((path.to_owned(), handle.metadata().unwrap().len(), bytes.to_vec()));
    })
    .unwrap();
    assert!(write_receipts::subscribe(root.clone(), |_, _, _| {}).is_none());
    let write = |path: PathBuf| write_all(&path, &mut File::create_new(&path).unwrap(), b"receipt").unwrap();
    write(temp.path().join("outside"));
    write(root.join("owned"));
    drop(guard);
    write(root.join("after"));
    assert_eq!(*seen.lock().unwrap(), [(PathBuf::from("owned"), 7, b"receipt".to_vec())]);
}

#[test]
fn scratch_directories_own_only_their_tree_and_release_their_quota() {
    let parent = TemporaryDirectory::new().unwrap();
    let budget = OutputBudget::register(parent.path(), 32).unwrap();
    let sibling = TemporaryDirectory::new_in(parent.path()).unwrap();
    let staged = TemporaryDirectory::new_in(parent.path()).unwrap();
    let path = staged.path().join("payload");
    let mut file = writer(&path, File::create(&path).unwrap()).unwrap();
    file.write_all(b"1234").unwrap();
    drop(file);
    assert_eq!(budget.usage().unwrap().used, 4);
    drop(staged);
    assert!(!path.parent().unwrap().exists());
    assert_eq!(budget.usage().unwrap().used, 0);
    assert!(sibling.path().is_dir());
}

#[test]
fn rejects_growth_before_the_underlying_write_and_releases_failed_staging() {
    let f = TemporaryDirectory::new().unwrap();
    let b = OutputBudget::register(f.path(), 4).unwrap();
    let path = f.path().join("payload");
    let mut w = writer(&path, File::create(&path).unwrap()).unwrap();
    assert_eq!(w.write(b"12345").unwrap_err().kind(), io::ErrorKind::StorageFull);
    assert_eq!((fs::metadata(&path).unwrap().len(), b.usage().unwrap().used), (0, 0));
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
    let f = TemporaryDirectory::new().unwrap();
    let b = OutputBudget::register(f.path(), 8).unwrap();
    let gate = Arc::new(Barrier::new(3));
    let jobs: Vec<_> = (0..2)
        .map(|i| {
            let (path, gate) = (f.path().join(format!("worker-{i}")), gate.clone());
            std::thread::spawn(move || {
                let mut w = writer(&path, File::create(&path).unwrap()).unwrap();
                gate.wait();
                w.write_all(b"12345678")
            })
        })
        .collect();
    gate.wait();
    assert_eq!(jobs.into_iter().map(|j| j.join().unwrap()).filter(Result::is_ok).count(), 1);
    assert_eq!(b.usage().unwrap().used, 8);
    assert!(b.usage().unwrap().high_water <= 8);
}

#[test]
fn hard_link_staging_is_counted_and_duplicate_publication_does_not_charge_again() {
    let f = TemporaryDirectory::new().unwrap();
    let b = OutputBudget::register(f.path(), 12).unwrap();
    let (staged, final_path) = (f.path().join("staged"), f.path().join("final"));
    write(&staged, b"123456").unwrap();
    hard_link(&staged, &final_path).unwrap();
    assert_eq!(b.usage().unwrap().used, 12);
    assert_eq!(hard_link(&staged, &final_path).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(b.usage().unwrap().used, 12);
    remove_file(staged).unwrap();
    assert_eq!(b.usage().unwrap().used, 6);
    assert!(write(&final_path, b"changed").is_err());
    assert_eq!(fs::read(final_path).unwrap(), b"123456");
}

#[test]
fn staged_replace_preserves_existing_bytes_on_quota_error() {
    let f = TemporaryDirectory::new().unwrap();
    let (orig, staged) = (f.path().join("current"), f.path().join("pending"));
    fs::write(&orig, b"saved").unwrap();
    let b = OutputBudget::register(f.path(), 9).unwrap();
    assert!(write(&staged, b"oversize").is_err());
    assert_eq!(fs::read(&orig).unwrap(), b"saved");
    write(&staged, b"next").unwrap();
    rename(&staged, &orig).unwrap();
    assert_eq!(b.usage().unwrap().used, 4);
    assert_eq!(fs::read(orig).unwrap(), b"next");
}

#[test]
fn rename_cannot_unlink_a_live_destination_writer() {
    let f = TemporaryDirectory::new().unwrap();
    let b = OutputBudget::register(f.path(), 16).unwrap();
    let (dest, staged) = (f.path().join("destination"), f.path().join("staged"));
    let mut active = writer(&dest, File::create(&dest).unwrap()).unwrap();
    active.write_all(b"old").unwrap();
    write(&staged, b"replacement").unwrap();
    let before = b.usage().unwrap();
    assert!(rename(&staged, &dest).is_err());
    assert_eq!(
        (fs::read(&staged).unwrap(), fs::read(&dest).unwrap(), b.usage().unwrap()),
        (b"replacement".to_vec(), b"old".to_vec(), before)
    );
    drop(active);
    rename(&staged, &dest).unwrap();
    assert_eq!((fs::read(dest).unwrap(), b.usage().unwrap().used), (b"replacement".to_vec(), 11));
}

#[cfg(windows)]
#[test]
fn windows_verbatim_and_case_variants_resolve_to_same_scope() {
    let f = TemporaryDirectory::new().unwrap();
    let b = OutputBudget::register(f.path(), 4).unwrap();
    let canonical = fs::canonicalize(f.path()).unwrap();
    let text = canonical.to_str().unwrap();
    let ordinary = text.strip_prefix(r"\\?\").unwrap_or(text).to_ascii_lowercase();
    write(PathBuf::from(ordinary).join("payload"), b"1234").unwrap();
    assert_eq!(b.usage().unwrap().used, 4);
    assert!(write(canonical.join("other"), b"x").is_err());
}
