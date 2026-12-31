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

