//! Process-local protection for one opt-in, private World Epoch scratch root.
//! Loading needs a reservation before opening the pointer. Once decoded, each
//! manifest and its clones retain only the paths needed by that generation.
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, Weak},
};

static ACTIVE: Mutex<Weak<Readers>> = Mutex::new(Weak::new());
type Assets = Option<Vec<String>>; // None while the pointer is being decoded.
type Live = Vec<Weak<Assets>>;

pub struct Readers {
    root: PathBuf,
    live: Mutex<Live>,
}

impl Readers {
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The caller owns a new canonical directory and the only write observer.
    pub fn subscribe(root: PathBuf) -> Option<Arc<Self>> {
        let mut slot = ACTIVE.lock().ok()?;
        if !root.is_absolute() || slot.upgrade().is_some() {
            return None;
        }
        let readers = Arc::new(Self { root, live: Mutex::new(Vec::new()) });
        *slot = Arc::downgrade(&readers);
        Some(readers)
    }

    /// Called under the publication lock, after reopening the working head.
    /// New loads cannot begin until this guard is dropped after retirement.
    pub fn try_protect(&self) -> Option<Protected<'_>> {
        if ACTIVE.is_poisoned() {
            return None;
        }
        let mut guard = self.live.try_lock().ok()?;
        guard.retain(|w| w.strong_count() != 0);
        let live: Vec<_> = guard.iter().filter_map(Weak::upgrade).collect();
        if live.iter().any(|assets| assets.is_none()) {
            return None;
        }
        Some(Protected { _guard: guard, live })
    }
}

pub struct Protected<'a> {
    _guard: MutexGuard<'a, Live>,
    live: Vec<Arc<Assets>>,
}

impl Protected<'_> {
    pub fn paths(&self) -> impl Iterator<Item = &str> {
        self.live.iter().flat_map(|assets| assets.iter().flatten()).map(String::as_str)
    }
}

/// Runs `f` while holding the active `Protected` guard for `root` (when a
/// process-local `Readers` subscription matches `root`), blocking new
/// `Lease::reserve` decodes until `f` completes. Returns `Err` if the reader
/// registry is poisoned or a decode is currently in progress.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn with_active_protected<T>(
    root: &Path,
    f: impl FnOnce(Option<&Protected<'_>>) -> Result<T, &'static str>,
) -> Result<T, &'static str> {
    let readers = match ACTIVE.lock() {
        Ok(slot) => slot.upgrade(),
        Err(_) => return Err("epoch reader registry is poisoned"),
    };
    let Some(readers) = readers
        .filter(|r| r.root == root || (cfg!(windows) && r.root.as_os_str().eq_ignore_ascii_case(root.as_os_str())))
    else {
        return f(None);
    };
    let Some(protected) = readers.try_protect() else {
        return Err("epoch reader decode in progress");
    };
    f(Some(&protected))
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Lease {
    _assets: Option<Arc<Assets>>,
}

// A process-local lifetime has no bearing on checkpoint equality.
impl PartialEq for Lease {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Lease {
    pub(crate) fn from_save(root: &Path, save: &alife_world::PortableSaveFile) -> Self {
        Self::reserve(root, || Some(save.assets.entries.iter().map(|e| e.relative_path.clone()).collect()))
    }

    pub(crate) fn reserve(root: &Path, assets: impl FnOnce() -> Assets) -> Self {
        let readers = ACTIVE.lock().ok().and_then(|slot| slot.upgrade());
        let Some(readers) = readers
            .filter(|r| r.root == root || (cfg!(windows) && r.root.as_os_str().eq_ignore_ascii_case(root.as_os_str())))
        else {
            return Self { _assets: None };
        };
        let assets = Arc::new(assets());
        if let Ok(mut live) = readers.live.lock() {
            live.retain(|w| w.strong_count() != 0);
            live.push(Arc::downgrade(&assets));
        }
        Self { _assets: Some(assets) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readers_cover_decode_and_last_clone_only_in_the_private_root() {
        let root = std::env::temp_dir().join("epoch-readers");
        let readers = Readers::subscribe(root.clone()).unwrap();
        let _other = Lease::reserve(&root.join("elsewhere"), || panic!("tracked another root"));
        let loading = Lease::reserve(&root, || None);
        assert!(readers.try_protect().is_none());
        let reader = Lease::reserve(&root, || Some(vec!["gpu-brain/old.json".into()]));
        let last = reader.clone();
        drop((loading, reader));
        let protected = readers.try_protect().unwrap();
        assert_eq!(protected.paths().collect::<Vec<_>>(), ["gpu-brain/old.json"]);
        assert!(readers.live.try_lock().is_err());
        drop((last, protected));
        assert_eq!(readers.try_protect().unwrap().paths().count(), 0);
        assert!(readers.live.lock().unwrap().is_empty());

        let reader = Lease::reserve(&root, || Some(vec!["gpu-brain/live.json".into()]));
        let held = with_active_protected(&root, |protected| {
            let protected = protected.expect("subscribed root must hold Protected guard");
            assert!(readers.live.try_lock().is_err(), "Protected guard must stay locked across closure");
            Ok(protected.paths().map(str::to_owned).collect::<Vec<_>>())
        })
        .unwrap();
        assert_eq!(held, vec!["gpu-brain/live.json".to_string()]);
        let decoding = Lease::reserve(&root, || None);
        assert!(with_active_protected(&root, |_| Ok(())).is_err());
        drop((decoding, reader));
        assert!(with_active_protected(&root.join("other"), |p| Ok(p.is_none())).unwrap());
    }
}
