//! Admission for read-only, public, matched birth comparisons. No optimizer,
//! same-individual checkpoint label, saved personal sampler or teacher.
use super::*;
use crate::generational_survivor::{
    build_cohort_world, load_checkpoint_germline, GenerationalSurvivorConfig, LoadedCheckpointGermline,
};
use crate::{CanonicalNewGameLaunchResult, CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256};
use alife_core::SensorProfile;
use alife_gpu_backend::{GpuRuntimeProfile, GpuTrainingSamplingConfig};
use alife_training::{native_receipt::sha256, CurrentTrainingCheckpointV1};
use alife_world::PortableSaveFile;
use serde_json::{json, Value};
use std::path::PathBuf;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const TIER: BrainScaleTier = BrainScaleTier::Standard2048;
const PROFILE: SensorProfile = SensorProfile::GroundedTerrainVisionV1;
pub(crate) const RECEIVER: OrganismId = OrganismId(3);

pub(crate) struct Subject {
    parent: PathBuf,
    pub(crate) path: PathBuf,
    pub(crate) loaded: LoadedCheckpointGermline,
    promotion: Option<(PathBuf, Breed)>,
    expected: Option<Vec<u32>>,
    selected_adult: Option<(OrganismId, Tick)>,
    sha: String,
}

impl Subject {
    pub(crate) fn open(parent: &Path, candidate: Option<&Path>) -> Result<Self> {
        let loaded = load_checkpoint_germline(parent)?;
        if loaded.sha256 != CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256 || loaded.sensor_profile != PROFILE {
            return Err("Expected the certified Standard2048 parent".into());
        }
        let path = candidate.unwrap_or(parent).to_owned();
        let sha = sha256(&fs::read(&path)?);
        let mut expected = None;
        let mut selected_adult = None;
        let promotion = if let Some(p) = candidate {
            let breed = read(p)?;
            let origin = breed.origin.as_ref().ok_or("Missing fresh-life promotion evidence")?;
            if breed.brain_scale_tier()? != TIER
                || breed.sensor_profile()? != PROFILE
                || origin.last_consolidated_cycle_id == 0
                || origin.completed_sleep_cycles == 0
            {
                return Err("Expected a consolidated Standard2048 breed with the certified sensor profile".into());
            }
            let store = GpuCheckpointAssetStore::new(p.parent().ok_or("Missing catalog directory")?)?;
            let donor = store.read_durable_founder_state(&breed.assets, &breed.learned)?;
            selected_adult = Some((donor.source_organism_id, donor.source_checkpoint_tick));
            let bits = store.active_lifetime_bits(&breed.assets, &breed.checkpoint)?;
            if !bits.iter().any(|&b| f32::from_bits(b) != 0.) {
                return Err("A genetic-only foundation cannot supply learned-breed evidence".into());
            }
            expected = Some(bits);
            Some((p.to_owned(), breed))
        } else {
            None
        };
        let result = Self { parent: parent.to_owned(), path, loaded, promotion, expected, selected_adult, sha };
        result.check_files()?;
        Ok(result)
    }

    pub(crate) fn check_files(&self) -> Result<()> {
        if sha256(&fs::read(&self.path)?) != self.sha
            || sha256(&fs::read(&self.parent)?) != CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256
        {
            return Err("Comparison source changed".into());
        }
        if let Some((path, _)) = &self.promotion {
            read(path)?;
        }
        Ok(())
    }

    /// Check readback at the actual admission boundary, before the first decision.
    pub(crate) fn receipt(&self, record: &WorldOrganismRecord, bits: &[u32]) -> Result<Value> {
        let role = if let Some((_, breed)) = &self.promotion {
            if record.genome() != &breed.genome || self.expected.as_deref() != Some(bits) {
                return Err("Selected genome or committed weight bank changed during admission".into());
            }
            "candidate"
        } else {
            if bits.is_empty() || bits.iter().any(|&b| f32::from_bits(b) != 0.) {
                return Err("Certified genetic control has lifetime weights".into());
            }
            "parent"
        };
        Ok(json!({
            "role": role, "source_sha256": self.sha,
            "source_blake3": blake3::hash(&fs::read(&self.path)?).to_hex().to_string(),
            "parent_sha256": CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256,
            "selected_adult":self.selected_adult.map(|(id, tick)| json!({"organism_id":id.raw(), "source_tick":tick.raw()})),
            "genome_blake3": digest(record.genome())?,
            "lifetime_blake3": digest(&bits)?,
            "nonzero_lifetime_weights": bits.iter().filter(|&&b| f32::from_bits(b) != 0.).count(),
            "organism_id":record.organism_id().raw(), "birth_tick":record.birth_tick().raw(),
        }))
    }

    /// Use the certified world's room geometry and receiver pose, which the
    /// published openings require. Neither arm receives that animal's mind.
    pub(crate) fn room(&self, backend: GpuClosedLoopBackend) -> Result<GpuLiveBrainRuntime> {
        let current = CurrentTrainingCheckpointV1::decode(&fs::read(&self.parent)?)?;
        let temperature = current.saved_training_sampling()?.ok_or("Missing room temperature")?.temperature;
        let save = PortableSaveFile::from_json_str(&current.life.as_ref().ok_or("Missing room template")?.world_json)?;
        let mut world = save.restore_headless_world()?;
        let seed = world.seed();
        if world.tick().raw() != 3074 || world.organism_registry().len() != 1 || !world.audible_utterances().is_empty()
        {
            return Err("Wrong published room opening".into());
        }
        let entity = world.organism_registry().get(RECEIVER).ok_or("Missing room receiver")?.world_entity_id();
        let genome = match &self.promotion {
            Some((_, breed)) => breed.genome.clone(),
            None => {
                let mut cfg = GenerationalSurvivorConfig::new(self.parent.clone());
                cfg.seed = seed;
                let control = build_cohort_world(&cfg, &self.loaded)?;
                control.world.organism_registry().get(RECEIVER).ok_or("Missing control")?.genome().clone()
            }
        };
        let phenotype = genome.express()?;
        let fresh = WorldOrganismRecord::newborn(RECEIVER, entity, genome, phenotype, world.tick())?;
        world.replace_organism_record_exact(fresh)?;
        world.restore_tracked_object_states(std::iter::empty())?;
        world.validate_organism_bindings()?;
        let scratch = alife_storage::TemporaryDirectory::new()?;
        let store = GpuCheckpointAssetStore::new(scratch.path())?;
        let mut birth =
            GpuLiveBrainRuntime::new_profiled(backend.new_staging_like_live()?, world, seed, TIER, PROFILE)?;
        birth.disable_semantic_prior();
        let mut cp = birth.checkpoint_brain(RECEIVER, &store)?;
        let world = birth.world_snapshot();
        drop(birth);
        let mut assets = AssetManifest::empty();
        merge_gpu_checkpoint_manifest_entries(&mut assets, std::mem::take(&mut cp.manifest_entries))?;
        // Ordinary New Game begins at zero. In a published probe only the
        // environment clock is advanced. Anchor both fresh schedulers to the
        // receiver's actual birth time, including the exact-state copy.
        if cp.save_state.sleep != alife_core::SleepState::awake_at(Tick::ZERO) {
            return Err("Unexpected personal sleep state in a new receiver".into());
        }
        let mut fresh = store.read_exact_cognitive_state(
            &assets,
            cp.save_state.exact_cognitive_state.as_ref().ok_or("No receiver birth state")?,
        )?;
        cp.save_state.sleep = alife_core::SleepState::awake_at(world.tick());
        fresh.sleep_state = cp.save_state.sleep;
        cp.attach_exact_cognitive_state(&store, &fresh)?;
        merge_gpu_checkpoint_manifest_entries(&mut assets, std::mem::take(&mut cp.manifest_entries))?;
        if let Some((path, breed)) = &self.promotion {
            let mut session =
                GpuAuthoritativeSession::new(backend.new_staging_like_live()?, GpuSessionConsumerKind::Gameplay);
            cp = birth_checkpoint(path, breed, &store, &mut session, &assets, &cp.save_state, seed)?;
            merge_gpu_checkpoint_manifest_entries(&mut assets, cp.manifest_entries)?;
        }
        let sampling = GpuTrainingSamplingConfig { seed: seed as u32, counter: 0, temperature, demonstrator: None };
        let mut runtime = GpuLiveBrainRuntime::restore_foundation_observation(
            backend,
            world,
            seed,
            TIER,
            &store,
            &assets,
            &[cp.save_state],
            sampling,
        )?;
        runtime.disable_semantic_prior();
        Ok(runtime)
    }

    /// The standard world builder fixes the four juvenile spawn locations and
    /// natural Island supplies. Replace all founder records before GPU admission.
    pub(crate) fn island(
        &mut self,
        cfg: &GenerationalSurvivorConfig,
        root: &Path,
    ) -> Result<(CanonicalNewGameLaunchResult, Vec<Value>)> {
        let game = build_cohort_world(cfg, &self.loaded)?;
        let settings = crate::new_game_lifecycle::gpu_new_game_config_for_tier(cfg.seed, TIER);
        let save = PortableSaveFile::from_headless_world(
            format!("phase3-new-game-{}", cfg.seed),
            &game.world,
            settings,
            AssetManifest::empty(),
            game.creatures,
        )?;
        let mut staged = StagedCanonicalNewGame {
            world: game.world,
            save,
            receipt: game.receipt,
            save_path: root.join("world.json"),
            asset_root: root.to_owned(),
        };
        if let Some((_, breed)) = &self.promotion {
            stage(&mut staged, breed)?;
        }
        let target =
            crate::new_game_lifecycle::admit_staged_new_game(staged, PROFILE, self.promotion.clone(), false, || {
                GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())
            })?;
        let save = &target.exact_save;
        if save.creatures.len() != 4 || target.runtime.world().tick() != Tick::ZERO {
            return Err("Expected four juvenile founders at tick zero".into());
        }
        let store = GpuCheckpointAssetStore::new(root)?;
        let mut subjects = vec![];
        for c in &save.creatures {
            let r = target.runtime.world().organism_registry().get(c.organism_id).ok_or("Missing founder")?;
            let cp = c.gpu_brain.as_ref().ok_or("Missing GPU checkpoint")?;
            let bits = store.active_lifetime_bits(&save.assets, cp)?;
            subjects.push(self.receipt(r, &bits)?);
        }
        if let Some((path, breed)) = &self.promotion {
            saved_adult::verify_newborn(
                breed,
                path,
                save,
                root,
                self.expected.as_deref().ok_or("No committed weights")?,
            )?;
            let inputs = target.runtime.live_foundation_compiler_inputs(save.creatures[0].organism_id)?.clone();
            // The report identifies the breed. No policy version or germline
            // from the room template can stand in for this newly born life.
            self.loaded.sha256.clone_from(&self.sha);
            self.loaded.policy_version = 0;
            self.loaded.germline_v11 = inputs.genome().inherited_wiring.as_deref().cloned();
            self.loaded.compiler_inputs = inputs;
            self.loaded.donor = Some(breed.genome.clone());
            self.loaded.germline_source = "durable_learned_founder";
        }
        Ok((target, subjects))
    }
}
