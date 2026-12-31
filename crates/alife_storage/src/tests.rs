use super::*;
use std::sync::Barrier;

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

