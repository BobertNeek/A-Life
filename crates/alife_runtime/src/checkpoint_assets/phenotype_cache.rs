//! Reuse compilation only for the exact immutable inputs held by live residents.
//! All mutable state still goes through the full capture path on every save.

use std::{
    fs::File,
    io,
    sync::{Arc, Mutex, Weak},
};

use alife_core::{
    Blake3Digest, BrainCapacityClass, BrainClassId, BrainPhenotype, PhenotypeCompiler, PhenotypeCompilerInputs,
    ScaffoldContractError,
};
use alife_world::persistence::{AssetManifestEntry, GpuBrainAssetRef};

use super::content_store::GpuCheckpointAssetStore;
use crate::GameAppShellError;

#[derive(Debug, Default, Clone)]
pub(super) struct PhenotypeCache(Arc<Mutex<Vec<Cached>>>);

#[derive(Debug, Clone)]
struct Cached {
    phenotype: Weak<BrainPhenotype>,
    inputs: Weak<PhenotypeCompilerInputs>,
    capacity: BrainClassId,
    assets: Assets,
    phenotype_digest: Blake3Digest,
    inputs_digest: Blake3Digest,
}

type Asset = (GpuBrainAssetRef, AssetManifestEntry);

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Assets {
    pub(super) phenotype: Asset,
    pub(super) inputs: Asset,
}

#[derive(Clone, Copy)]
pub(super) enum Source<'a> {
    Borrowed(&'a BrainPhenotype, &'a PhenotypeCompilerInputs),
    Shared(&'a Arc<BrainPhenotype>, &'a Arc<PhenotypeCompilerInputs>),
}

pub(super) enum Prepared<'a> {
    Validated(Box<Assets>),
    Fresh { source: Source<'a>, phenotype_bytes: Vec<u8> },
}

impl<'a> Source<'a> {
    pub(super) fn parts(self) -> (&'a BrainPhenotype, &'a PhenotypeCompilerInputs) {
        match self {
            Self::Borrowed(phenotype, inputs) => (phenotype, inputs),
            Self::Shared(phenotype, inputs) => (phenotype, inputs),
        }
    }

    pub(super) fn prepare(
        self,
        store: &GpuCheckpointAssetStore,
        capacity: &BrainCapacityClass,
    ) -> Result<Prepared<'a>, GameAppShellError> {
        if let Self::Shared(phenotype, inputs) = self {
            let hit = store.phenotypes.lookup(phenotype, inputs, capacity.id());
            // Keep I/O outside the lock. Missing immutable files can be reconstructed.
            // An existing file with different bytes must never be accepted or replaced.
            if let Some(hit) = hit {
                if verify(store, &hit.assets.phenotype.1, hit.phenotype_digest)?
                    && verify(store, &hit.assets.inputs.1, hit.inputs_digest)?
                {
                    return Ok(Prepared::Validated(Box::new(hit.assets)));
                }
            }
        }
        let (phenotype, inputs) = self.parts();
        inputs.validate_against(capacity)?;
        phenotype.validate_against(capacity)?;
        let recompiled = PhenotypeCompiler::compile_validated(inputs, capacity)?;
        let phenotype_bytes = serde_json::to_vec(phenotype)?;
        if recompiled != *phenotype || !serialized_json_equals(&recompiled, &phenotype_bytes)? {
            return Err(ScaffoldContractError::PhenotypeCompile.into());
        }
        Ok(Prepared::Fresh { source: self, phenotype_bytes })
    }
}

impl Prepared<'_> {
    pub(super) fn write(self, store: &GpuCheckpointAssetStore) -> Result<Assets, GameAppShellError> {
        match self {
            Self::Validated(assets) => Ok(*assets),
            Self::Fresh { source, phenotype_bytes } => {
                let inputs_bytes = serde_json::to_vec(source.parts().1)?;
                let assets = Assets {
                    phenotype: store.write_serialized_json("phenotype", &phenotype_bytes)?,
                    inputs: store.write_serialized_json("compiler-inputs", &inputs_bytes)?,
                };
                // Never put provisional asset references in the shared cache.
                if store.stage_refused() {
                    return Ok(assets);
                }
                if let Source::Shared(phenotype, inputs) = source {
                    let item = Cached {
                        phenotype: Arc::downgrade(phenotype),
                        inputs: Arc::downgrade(inputs),
                        capacity: phenotype.brain_class_id(),
                        assets: assets.clone(),
                        phenotype_digest: Blake3Digest::for_bytes(&phenotype_bytes),
                        inputs_digest: Blake3Digest::for_bytes(&inputs_bytes),
                    };
                    store.phenotypes.insert(item);
                }
                Ok(assets)
            }
        }
    }
}

impl PhenotypeCache {
    fn lookup(
        &self,
        phenotype: &Arc<BrainPhenotype>,
        inputs: &Arc<PhenotypeCompilerInputs>,
        capacity: BrainClassId,
    ) -> Option<Cached> {
        let mut cache = self.0.lock().ok()?;
        cache.retain(|e| e.phenotype.strong_count() > 0 && e.inputs.strong_count() > 0);
        // Equal values in different allocations can belong to different residents.
        cache
            .iter()
            .find(|e| {
                e.capacity == capacity
                    && e.phenotype.upgrade().is_some_and(|p| Arc::ptr_eq(&p, phenotype))
                    && e.inputs.upgrade().is_some_and(|i| Arc::ptr_eq(&i, inputs))
            })
            .cloned()
    }

    fn insert(&self, item: Cached) {
        if let Ok(mut cache) = self.0.lock() {
            cache.retain(|e| {
                e.phenotype.strong_count() > 0
                    && e.inputs.strong_count() > 0
                    && !(e.phenotype.ptr_eq(&item.phenotype) && e.inputs.ptr_eq(&item.inputs))
            });
            cache.push(item);
        }
    }
}

fn verify(
    store: &GpuCheckpointAssetStore,
    entry: &AssetManifestEntry,
    digest: Blake3Digest,
) -> Result<bool, GameAppShellError> {
    let path = store.root().join(&entry.relative_path);
    let mut file = match File::open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    if Some(file.metadata()?.len()) != entry.size_bytes || Blake3Digest::for_reader(&mut file)? != digest {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: format!("content-addressed GPU checkpoint collision at {}", path.display()),
        });
    }
    Ok(true)
}

/// Compare against the canonical JSON bytes without allocating a second full copy.
/// Direct PartialEq alone would treat -0.0 and +0.0 as interchangeable.
pub(super) fn serialized_json_equals<T: serde::Serialize>(
    value: &T,
    expected: &[u8],
) -> Result<bool, serde_json::Error> {
    struct Compare<'a> {
        rest: &'a [u8],
        mismatch: bool,
    }
    impl io::Write for Compare<'_> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let Some(rest) = self.rest.strip_prefix(buf) else {
                self.mismatch = true;
                return Err(io::ErrorKind::InvalidData.into());
            };
            self.rest = rest;
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut writer = Compare { rest: expected, mismatch: false };
    match serde_json::to_writer(&mut writer, value) {
        Ok(()) => Ok(writer.rest.is_empty()),
        Err(_) if writer.mismatch => Ok(false),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::{BrainGenome, DevelopmentState, NormalizedScalar, SensorProfile, Tick};

    #[test]
    fn shared_capture_revalidates_both_files_and_matches_an_uncached_capture() {
        let dir = std::env::temp_dir().join(format!(
            "alife-phenotype-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let store = GpuCheckpointAssetStore::new(&dir).unwrap();
        let clone = store.clone();
        let capacity = BrainCapacityClass::production_for_id(BrainCapacityClass::N512_ID).unwrap();
        let genome = BrainGenome::scaffold(50_001, capacity.id());
        let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
        let inputs = Arc::new(
            PhenotypeCompilerInputs::try_new(genome, &capacity, development, SensorProfile::PrivilegedAffordanceV1)
                .unwrap(),
        );
        let phenotype = Arc::new(PhenotypeCompiler::compile_validated(&inputs, &capacity).unwrap());

        let capture = |source: Source<'_>, store: &GpuCheckpointAssetStore, cached: bool| {
            let prepared = source.prepare(store, &capacity).unwrap();
            assert_eq!(matches!(prepared, Prepared::Validated(_)), cached);
            prepared.write(store).unwrap()
        };
        let resident = Source::Shared(&phenotype, &inputs);
        let original = capture(Source::Borrowed(&phenotype, &inputs), &store, false);
        assert_eq!(capture(resident, &store, false), original);
        assert_eq!(capture(resident, &clone, true), original);
        let fresh_store = GpuCheckpointAssetStore::new(&dir).unwrap();
        assert_eq!(store, fresh_store);
        assert_eq!(capture(resident, &fresh_store, false), original);
        // Distinct allocations must neither hit nor evict a live matching resident.
        let p2 = Arc::new((*phenotype).clone());
        let i2 = Arc::new((*inputs).clone());
        assert_eq!(capture(Source::Shared(&p2, &inputs), &store, false), original);
        assert_eq!(capture(Source::Shared(&phenotype, &i2), &store, false), original);
        assert_eq!(capture(resident, &clone, true), original);
        drop(p2);
        drop(i2);
        assert_eq!(capture(resident, &store, true), original);
        assert_eq!(store.phenotypes.0.lock().unwrap().len(), 1);

        for entry in [&original.phenotype.1, &original.inputs.1] {
            let path = dir.join(&entry.relative_path);
            let bytes = std::fs::read(&path).unwrap();
            let mut corrupt = bytes.clone();
            corrupt[0] ^= 1;
            alife_storage::write(&path, &corrupt).unwrap();
            assert!(resident.prepare(&clone, &capacity).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), corrupt);
            alife_storage::write(&path, b"damaged").unwrap();
            assert!(resident.prepare(&store, &capacity).is_err());
            alife_storage::remove_file(&path).unwrap();
            assert_eq!(capture(resident, &clone, false), original);
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert_eq!(capture(resident, &store, true), original);
        }
        alife_storage::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serialized_json_equals_checks_exact_bytes_including_float_sign_bits() {
        let value = [-0.0_f32, 0.0_f32, 1.5_f32];
        let expected = serde_json::to_vec(&value).unwrap();
        assert!(serialized_json_equals(&value, &expected).unwrap());
        assert!(!serialized_json_equals(&[0.0_f32, 0.0_f32, 1.5_f32], &expected).unwrap());
        assert!(!serialized_json_equals(&value, &expected[..expected.len() - 1]).unwrap());
        let mut longer = expected.clone();
        longer.push(b' ');
        assert!(!serialized_json_equals(&value, &longer).unwrap());
        let mut flipped = expected;
        flipped[1] = b'+';
        assert!(!serialized_json_equals(&value, &flipped).unwrap());
    }
}
