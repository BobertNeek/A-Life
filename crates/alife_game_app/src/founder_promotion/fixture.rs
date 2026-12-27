//! Production-codec fixture with controlled age and fatigue. No colony animal
//! receives either intervention.
//! Neural learning, sleep, consolidation, publication and re-entry are native.
use super::*;
use crate::{CanonicalNewGameLaunchRequest, GpuDurableSaveManifest};
use alife_core::{SensorProfile, SleepPhase};
use alife_gpu_backend::GpuRuntimeProfile;
use alife_world::persistence::PortableAssetDigest;
use std::time::{Duration, Instant};

pub fn create_breeding_fixture(directory: &Path) -> Result<serde_json::Value, GameAppShellError> {
    fs::create_dir(directory)?;
    let assets = directory.join("world-assets");
    fs::create_dir(&assets)?;
    let seed = 61429;
    let tier = BrainScaleTier::Standard2048;
    let config = crate::new_game_lifecycle::gpu_new_game_config_for_tier(seed, tier);
    let mut game = crate::stage_phase3_new_game(CanonicalNewGameLaunchRequest {
        world_seed: seed,
        population: 2,
        disable_age_death: false,
        save_path: directory.join("world.json"),
        asset_root: assets.clone(),
        config,
        assets: AssetManifest::empty(),
    })?;
    let id = OrganismId(2);
    let first = OrganismId(1);
    let reg = game.world.organism_registry();
    let child = CreatureGenome::reproduce(reg.get(first).unwrap().genome(), reg.get(id).unwrap().genome(), seed + 10)?;
    let phenotype = child.express()?;
    let selected = game
        .save
        .creatures
        .iter_mut()
        .find(|c| c.organism_id == id)
        .ok_or_else(|| invalid("Missing descendant slot"))?;
    selected.appearance = selected.appearance.with_body_phenotype(&phenotype.body);
    let descendant =
        WorldOrganismRecord::newborn(id, reg.get(id).unwrap().world_entity_id(), child, phenotype, Tick::ZERO)
            .map_err(|e| invalid(e.to_string()))?
            .with_missing_birth_appearance(selected.appearance);
    game.world.replace_organism_record_exact(descendant)?;
    game.world.start_with_adult_founders()?;
    // Leave one non-adult in this same save to verify exact ID selection.
    let a = game.world.organism_registry().get(first).unwrap();
    let juvenile = WorldOrganismRecord::newborn(
        first,
        a.world_entity_id(),
        a.genome().clone(),
        a.phenotype().clone(),
        game.world.tick(),
    )
    .map_err(|e| invalid(e.to_string()))?
    .with_missing_birth_appearance(
        game.save
            .creatures
            .iter()
            .find(|c| c.organism_id == first)
            .ok_or_else(|| invalid("Missing juvenile slot"))?
            .appearance,
    );
    game.world.replace_organism_record_exact(juvenile)?;
    game.save.save_id = "breed-fixture".into();
    let mut source = admit_aged_game(game)?;
    if source.runtime.active_lifetime_weights_for_test(id)?.iter().any(|w| *w != 0.) {
        return Err(invalid("Ordinary genetic birth unexpectedly has learned weights"));
    }
    // Keep the untouched genetic control in a separate slot. Sleep owns the
    // live slot's exact checkpoint and journal until publication completes.
    GpuDurableSaveManifest::publish_snapshot(directory.join("genetic.json"), &assets, &source.exact_save)?;
    exercise_fatigue_sleep(&mut source.runtime, id)?;
    let path = source.save_path.clone();
    let published = saved_adult::publish_after_sleep(&mut source.runtime, &path, &assets)?;
    let world = published.restore_headless_world()?;
    let resident = world.organism_registry().get(id).ok_or_else(|| invalid("Missing selected descendant"))?;
    let brain = published
        .creatures
        .iter()
        .find(|c| c.organism_id == id)
        .and_then(|c| c.gpu_brain.as_ref())
        .ok_or_else(|| invalid("The selected descendant did not survive"))?;
    saved_adult::inspect_brain(resident, brain, world.tick())?;
    let bits = GpuCheckpointAssetStore::new(&assets)?.active_lifetime_bits(&published.assets, brain)?;
    saved_adult::require_consolidation(brain, &bits)?;
    if source.runtime.active_lifetime_weights_for_test(id)?.iter().map(|w| w.to_bits()).ne(bits) {
        return Err(invalid("Published lifetime weights differ from the trained descendant"));
    }
    drop(source);
    inspect_breeding_save(&path, &assets)
}

// Both fixtures change the ages of an already staged Island. Keep the real
// roster and habitat membership together through ordinary New Game admission.
pub(super) fn admit_aged_game(
    mut game: StagedCanonicalNewGame,
) -> Result<crate::CanonicalNewGameLaunchResult, GameAppShellError> {
    for c in &mut game.save.creatures {
        let r = game.world.organism_registry().get(c.organism_id).ok_or_else(|| invalid("Missing staged resident"))?;
        let receipt = game
            .receipt
            .founders
            .iter_mut()
            .find(|f| f.organism_id == c.organism_id && f.world_entity_id == r.world_entity_id())
            .ok_or_else(|| invalid("Missing staged founder receipt"))?;
        receipt.genome_id = r.genome().id;
        receipt.lineage_id = r.genome().lineage_id;
        c.genome_id = r.genome().id;
        c.weights.genetic_fixed_digest =
            PortableAssetDigest::for_bytes(&serde_json::to_vec(r.genome()).map_err(|e| invalid(e.to_string()))?).0;
        c.mind.homeostasis = r.biochemistry().homeostasis;
        c.mind.tick = r.biochemistry().tick;
        c.development_tick = r.biochemistry().development.last_update_tick;
        if r.birth_appearance().is_none() {
            game.world.replace_organism_record_exact(r.clone().with_missing_birth_appearance(c.appearance))?;
        }
    }
    game.save.replace_headless_world_snapshot(&game.world)?;
    game.save.validate_with_asset_root(&game.asset_root)?;
    crate::new_game_lifecycle::admit_staged_new_game(game, SensorProfile::GroundedTerrainVisionV1, None, false, || {
        GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())
    })
}

pub(super) fn exercise_fatigue_sleep(
    runtime: &mut GpuLiveBrainRuntime,
    id: OrganismId,
) -> Result<(), GameAppShellError> {
    for _ in 0..8 {
        saved_adult::advance_sleep_tick(runtime)?;
    }
    // Drive the normal fatigue threshold in this synthetic test only. The
    // separate recovery diagnostic cannot export a breed.
    let mut sleepy = runtime.world().organism_registry().get(id).unwrap().biochemistry().homeostasis;
    sleepy.drives.fatigue = 0.99;
    sleepy.hormones.sleep_pressure = 0.99;
    runtime.evidence_set_homeostasis(id, sleepy)?;
    // Journal publication and GPU readback can each take minutes on a busy
    // debug build. Bound a stalled phase, not the duration of the whole cycle.
    let mut phase = SleepPhase::Awake;
    let mut progress = Instant::now();
    loop {
        saved_adult::advance_sleep_tick(runtime)?;
        let sleep = runtime.sleep_state_for_test(id)?;
        if sleep.phase != phase {
            phase = sleep.phase;
            progress = Instant::now();
        } else if progress.elapsed() > Duration::from_secs(900) {
            return Err(invalid(format!("Fixture sleep stalled in {phase:?} at {:?}", runtime.world().tick())));
        }
        if sleep.phase == SleepPhase::Awake && sleep.last_consolidated_cycle_id != 0 {
            if sleep.last_trigger != Some(alife_core::sleep::SleepTrigger::FatigueThreshold) {
                return Err(invalid("Expected the ordinary fatigue sleep path"));
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn saved_descendant_survives_breed_export_and_cold_readmission() {
        let root = alife_storage::TemporaryDirectory::new().unwrap();
        let world = root.path().join("fixture");
        let assets = world.join("world-assets");
        let source = world.join("world.json");
        let output = root.path().join("breed-test");
        let inspection = create_breeding_fixture(&world).unwrap();
        assert_eq!(inspection["journal_entries_after_base"], 0);
        assert_eq!(inspection["residents"].as_array().unwrap().len(), 2);
        let adult = inspection["residents"].as_array().unwrap().iter().find(|r| r["organism_id"] == 2).unwrap();
        assert_eq!(adult["eligible"], true);
        assert_eq!(adult["gpu_cycles_completed"], 1);
        assert_eq!(adult["gpu_last_trigger"], "FatigueThreshold");
        assert!(adult["nonzero_lifetime_weights"].as_u64().unwrap() > 0);
        assert_eq!(adult["parent_genome_ids"].as_array().unwrap().len(), 2);
        let original = fs::read(&source).unwrap();
        let select = |id, seed| promote_saved_adult(&source, &assets, OrganismId(id), "Test Line", &output, seed);
        assert!(select(1, 61430).is_err());
        assert!(select(99, 61430).is_err());
        assert!(select(2, 61429).is_err());
        let genetic = world.join("genetic.json");
        let before_sleep = inspect_breeding_save(&genetic, &assets).unwrap();
        let control = before_sleep["residents"].as_array().unwrap().iter().find(|r| r["organism_id"] == 2).unwrap();
        assert_eq!(control["genome_blake3"], adult["genome_blake3"]);
        assert_eq!(control["nonzero_lifetime_weights"], 0);
        assert_eq!(control["eligible"], false);
        assert!(promote_saved_adult(&genetic, &assets, OrganismId(2), "Genetic", &output, 61430).is_err());
        assert!(!output.exists());
        let receipt = select(2, 61430).unwrap();
        assert_eq!(receipt["test_fixture"], true);
        assert_eq!(receipt["source_tick"], inspection["tick"]);
        assert_eq!(receipt["organism_id"], adult["organism_id"]);
        assert_eq!(receipt["lifetime_blake3"], adult["lifetime_blake3"]);
        assert_eq!(receipt["verified_birth"]["cold_admission_verified"], true);
        assert_ne!(receipt["verified_birth"]["organism_id"], receipt["organism_id"]);
        assert_ne!(receipt["verified_birth"]["world_seed"], receipt["source_seed"]);
        assert_eq!(
            receipt["verified_birth"]["nonzero_lifetime_after_durable_admission"],
            adult["nonzero_lifetime_weights"]
        );
        assert_eq!(receipt["verified_birth"]["sealed_tick"], 1);
        assert!(select(2, 61431).is_err());
        assert_eq!(original, fs::read(&source).unwrap());
        let manifest = output.join("breed.json");
        let breed = read(&manifest).unwrap();
        assert_eq!(breed.genome.id, serde_json::from_value(adult["genome_id"].clone()).unwrap());
        assert_eq!(fs::read_dir(output.join("gpu-brain")).unwrap().count(), breed.assets.entries.len());
        assert!(breed.assets.entries.iter().all(|e| !e.relative_path.contains("exact-cognitive")));
        assert_eq!(breed.checkpoint.tracked_objects.world_seed, 1);
        let (_, loaded) = GpuDurableSaveManifest::open_loaded(&source, &assets).unwrap();
        let cp =
            loaded.save.creatures.iter().find(|c| c.organism_id == OrganismId(2)).unwrap().gpu_brain.as_ref().unwrap();
        assert_eq!(cp.checkpoint_tick, loaded.save.world.tick);
        assert_ne!(breed.checkpoint.organism_id, cp.organism_id);
        assert!(cp.memory.summary.record_count > 0);
        let store = GpuCheckpointAssetStore::new(&assets).unwrap();
        let original_cognition =
            store.read_exact_cognitive_state(&loaded.save.assets, cp.exact_cognitive_state.as_ref().unwrap()).unwrap();
        // ExactResume keeps this adult, its clock, observations and personal
        // memory. Re-checkpoint to separate scratch so the source is read-only.
        let checkpoints: Vec<_> = loaded.save.creatures.iter().map(|c| c.gpu_brain.clone().unwrap()).collect();
        let mut same_life = GpuLiveBrainRuntime::restore_with_checkpoints(
            GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap(),
            loaded.save.restore_headless_world().unwrap(),
            loaded.save.deterministic_seed,
            BrainScaleTier::Standard2048,
            &store,
            &loaded.save.assets,
            &checkpoints,
        )
        .unwrap();
        assert_eq!(same_life.world().tick(), cp.checkpoint_tick);
        assert!(super::adult(same_life.world().organism_registry().get(cp.organism_id).unwrap()));
        let exact_root = root.path().join("exact-resume");
        fs::create_dir(&exact_root).unwrap();
        let exact = GpuCheckpointAssetStore::new(&exact_root).unwrap();
        let replay = same_life.checkpoint_brain(cp.organism_id, &exact).unwrap();
        drop(same_life);
        assert_eq!(replay.save_state.memory.summary, cp.memory.summary);
        assert_eq!(replay.save_state.sleep, cp.sleep);
        assert_eq!(replay.save_state.fast_weights.digest, cp.fast_weights.digest);
        let mut exact_assets = AssetManifest::empty();
        merge_gpu_checkpoint_manifest_entries(&mut exact_assets, replay.manifest_entries).unwrap();
        assert_eq!(
            exact.active_lifetime_bits(&exact_assets, &replay.save_state).unwrap(),
            store.active_lifetime_bits(&loaded.save.assets, cp).unwrap()
        );
        let recovered = exact
            .read_exact_cognitive_state(&exact_assets, replay.save_state.exact_cognitive_state.as_ref().unwrap())
            .unwrap();
        assert_eq!(recovered.predictor, original_cognition.predictor);
        assert_eq!(recovered.last_sleep_report, original_cognition.last_sleep_report);
        assert_eq!(recovered.last_sleep_work, original_cognition.last_sleep_work);
        assert!(original_cognition.predictor.has_acquired_state());
        assert!(original_cognition.predictor.last_update().is_some());
        let learned = GpuCheckpointAssetStore::new(&output)
            .unwrap()
            .read_durable_founder_state(&breed.assets, &breed.learned)
            .unwrap();
        assert_eq!(learned.predictor, original_cognition.predictor.for_promoted_founder());
        assert!(learned.predictor.has_acquired_state());
        assert!(learned.predictor.last_update().is_none());
        let mut private = original_cognition;
        private.private_semantic_prior = Some(b"private conversation".to_vec());
        private.private_training_sampling = Some(b"prior-life sampling state".to_vec());
        assert_eq!(learned, private.to_durable_founder().unwrap());
        assert_eq!(learned.source_organism_id, cp.organism_id);
        assert_eq!(learned.source_checkpoint_tick, cp.checkpoint_tick);
        let entry =
            breed.assets.entries.iter().find(|e| e.asset_id == breed.checkpoint.lifetime_weights.asset_id).unwrap();
        let weights = output.join(&entry.relative_path);
        let original_weights = fs::read(&weights).unwrap();
        let mut corrupted = original_weights.clone();
        corrupted[0] ^= 1;
        fs::write(&weights, corrupted).unwrap();
        assert!(read(&manifest).is_err());
        fs::write(&weights, original_weights).unwrap();
        read(&manifest).unwrap();
        let mut tampered = breed.clone();
        tampered.origin.as_mut().unwrap().last_consolidated_cycle_id = 0;
        // Even a consistent payload digest cannot substitute for consolidation.
        let recomputed = tampered.payload_digest(tampered.origin.as_ref().unwrap()).unwrap();
        tampered.origin.as_mut().unwrap().payload_blake3 = recomputed;
        fs::write(&manifest, serde_json::to_vec(&tampered).unwrap()).unwrap();
        assert!(read(&manifest).is_err());
        for invalid_mode in ["genetic-rebuild", "exact-resume"] {
            let mut val = serde_json::to_value(&breed).unwrap();
            val["mode"] = json!(invalid_mode);
            fs::write(&manifest, serde_json::to_vec(&val).unwrap()).unwrap();
            assert!(read(&manifest).is_err());
        }
        let mut invalid_breed = breed;
        invalid_breed.learned = invalid_breed.checkpoint.fast_weights.clone();
        fs::write(&manifest, serde_json::to_vec(&invalid_breed).unwrap()).unwrap();
        assert!(read(&manifest).is_err());
    }
}
