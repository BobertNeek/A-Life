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
    let stage = root.join("stage");
    let mut file = File::create_new(&stage).unwrap();
    drop(prepare_write_all(&stage, &mut file).unwrap());
    prepare_write_all(&stage, &mut file).unwrap()(b"asset").unwrap();
    let mut read_only = File::open(&stage).unwrap();
    assert!(prepare_write_all(&stage, &mut read_only).unwrap()(b"failure").is_err());
    drop(guard);
    write(root.join("after"));
    assert_eq!(
        *seen.lock().unwrap(),
        [(PathBuf::from("owned"), 7, b"receipt".to_vec()), (PathBuf::from("stage"), 5, b"asset".to_vec())]
    );
}

#[test]
fn prepared_write_distinguishes_writer_conflict_from_quota_exhaustion() {
    let temp = TemporaryDirectory::new().unwrap();
    let budget = OutputBudget::register(temp.path(), 4).unwrap();
    let path = temp.path().join("asset");
    let mut first = File::create_new(&path).unwrap();
    let mut other = first.try_clone().unwrap();
    let operation = prepare_write_all(&path, &mut first).unwrap();
    assert!(prepare_write_all(&path, &mut other).is_err());
    let error = operation(b"large").unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::StorageFull);
    assert_eq!(error.raw_os_error(), None);
    assert_eq!(budget.usage().unwrap().used, 0);
    prepare_write_all(&path, &mut other).unwrap()(b"next").unwrap();
    assert_eq!(budget.usage().unwrap().used, 4);
    assert_eq!(fs::read(path).unwrap(), b"next");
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

#[test]
fn write_atomic_preserves_prior_file_on_budget_error_and_skips_stale_pid_staging() {
    let f = TemporaryDirectory::new().unwrap();
    let dest = f.path().join("sanctuary.json");
    let b = OutputBudget::register(f.path(), 12).unwrap();
    write_atomic(&dest, b"saved").unwrap();
    assert_eq!((fs::read(&dest).unwrap(), b.usage().unwrap().used), (b"saved".to_vec(), 5));

    // Oversize replacement fails during staging, cleans up its temp sibling,
    // releases quota, and leaves the acknowledged file untouched.
    assert_eq!(write_atomic(&dest, b"0123456789").unwrap_err().kind(), io::ErrorKind::StorageFull);
    assert_eq!((fs::read(&dest).unwrap(), b.usage().unwrap().used), (b"saved".to_vec(), 5));
    assert_eq!(fs::read_dir(f.path()).unwrap().count(), 1);

    write_atomic(&dest, b"updated").unwrap();
    assert_eq!((fs::read(&dest).unwrap(), b.usage().unwrap().used), (b"updated".to_vec(), 7));
    assert_eq!(fs::read_dir(f.path()).unwrap().count(), 1);

    // Pre-existing staging siblings from a reused PID must stay intact and not
    // block the next atomic write.
    let reused = TemporaryDirectory::new().unwrap();
    let target = reused.path().join("profile.json");
    let pid = std::process::id();
    let sentinels: Vec<_> = (0..16)
        .map(|seq| {
            let stale = reused.path().join(format!(".profile.json.alife-atomic-{pid}-{seq}.tmp"));
            fs::write(&stale, format!("stale-{seq}")).unwrap();
            stale
        })
        .collect();
    write_atomic(&target, b"fresh").unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"fresh");
    for (seq, stale) in sentinels.iter().enumerate() {
        assert_eq!(fs::read(stale).unwrap(), format!("stale-{seq}").as_bytes());
    }
}

#[test]
fn write_new_atomic_refuses_overwrite_and_leaves_no_partial_file_on_error() {
    let f = TemporaryDirectory::new().unwrap();
    let target = f.path().join("backup.invalid");
    let b = OutputBudget::register(f.path(), 8).unwrap();
    assert_eq!(write_new_atomic(&target, b"123456789").unwrap_err().kind(), io::ErrorKind::StorageFull);
    assert!(!target.exists());
    assert_eq!((b.usage().unwrap().used, fs::read_dir(f.path()).unwrap().count()), (0, 0));

    write_new_atomic(&target, b"orig").unwrap();
    assert_eq!((fs::read(&target).unwrap(), b.usage().unwrap().used), (b"orig".to_vec(), 4));

    assert_eq!(write_new_atomic(&target, b"diff").unwrap_err().kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(write_new_atomic(&target, b"oversize-replacement").unwrap_err().kind(), io::ErrorKind::AlreadyExists);
    assert_eq!((fs::read(&target).unwrap(), b.usage().unwrap().used), (b"orig".to_vec(), 4));
    assert_eq!(fs::read_dir(f.path()).unwrap().count(), 1);

    let unbudgeted = TemporaryDirectory::new().unwrap();
    let other = unbudgeted.path().join("evidence");
    write_new_atomic(&other, b"first").unwrap();
    assert_eq!(write_new_atomic(&other, b"second").unwrap_err().kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&other).unwrap(), b"first");
    assert_eq!(fs::read_dir(unbudgeted.path()).unwrap().count(), 1);
}

#[test]
fn write_and_copy_refuse_oversize_before_truncating_existing_mutable_file() {
    let f = TemporaryDirectory::new().unwrap();
    let b = OutputBudget::register(f.path(), 8).unwrap();
    let target = f.path().join("mutable");
    write(&target, b"keep").unwrap();
    assert_eq!(b.usage().unwrap().used, 4);
    assert_eq!(write(&target, b"123456789").unwrap_err().kind(), io::ErrorKind::StorageFull);
    assert_eq!((fs::read(&target).unwrap(), b.usage().unwrap().used), (b"keep".to_vec(), 4));

    let src_dir = TemporaryDirectory::new().unwrap();
    let big_src = src_dir.path().join("big");
    fs::write(&big_src, b"123456789").unwrap();
    assert_eq!(copy(&big_src, &target).unwrap_err().kind(), io::ErrorKind::StorageFull);
    assert_eq!((fs::read(&target).unwrap(), b.usage().unwrap().used), (b"keep".to_vec(), 4));
}

#[test]
fn replace_with_poisons_budget_if_destination_is_missing_after_move() {
    let f = TemporaryDirectory::new().unwrap();
    let b = OutputBudget::register(f.path(), 16).unwrap();
    let (src, dst) = (f.path().join("staged"), f.path().join("dest"));
    write(&src, b"1234").unwrap();
    assert_eq!(b.usage().unwrap().used, 4);
    let err = replace_with(&src, &dst, || fs::remove_file(&src)).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::NotFound);
    assert_eq!(write(f.path().join("after"), b"x").unwrap_err().kind(), io::ErrorKind::InvalidData);
}

#[cfg(windows)]
#[test]
fn windows_case_changing_rename_and_replace_keep_budget_accounting_exact() {
    let f = TemporaryDirectory::new().unwrap();
    let b = OutputBudget::register(f.path(), 16).unwrap();
    let lower = f.path().join("dest.json");
    let upper = f.path().join("DEST.json");
    let staged = f.path().join("staged.tmp");
    write(&lower, b"1234").unwrap();
    write(&staged, b"12345").unwrap();
    rename(&staged, &upper).unwrap();
    assert_eq!((fs::read(&upper).unwrap(), b.usage().unwrap().used), (b"12345".to_vec(), 5));
    remove_file(&upper).unwrap();
    assert_eq!(b.usage().unwrap().used, 0);

    let foo = f.path().join("foo.json");
    let foo_upper = f.path().join("FOO.json");
    write(&foo, b"abcd").unwrap();
    rename(&foo, &foo_upper).unwrap();
    assert_eq!(b.usage().unwrap().used, 4);
    remove_file(&foo_upper).unwrap();
    assert_eq!(b.usage().unwrap().used, 0);
}
