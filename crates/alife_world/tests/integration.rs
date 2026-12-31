//! Consolidated alife_world integration test suite.

pub(crate) mod fx {
    use std::{fs, path::PathBuf};

    use alife_core::*;
    use alife_world::persistence::{AssetManifest, CreatureSaveState, PortableSaveFile, RuntimeConfig};
    use alife_world::*;

    pub fn register_founder(world: &mut HeadlessWorld, seed: u64, organism: OrganismId, label: &str) -> WorldEntityId {
        let entity = world.entity_id(label).unwrap();
        let genome = CreatureGenome::early_mammal_founder(
            seed,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::newborn(organism, entity, genome, phenotype, world.tick()).unwrap(),
            )
            .unwrap();
        entity
    }

    pub fn cmd(
        organism: OrganismId,
        action_id: ActionId,
        kind: ActionKind,
        target: ActionTarget,
        intensity: f32,
    ) -> ActionCommand {
        ActionCommand::structured(
            organism,
            action_id,
            kind,
            target,
            Intensity::new(intensity).unwrap(),
            DurationTicks::new(1),
            Confidence::new(1.0).unwrap(),
            0,
            None,
            None,
            None,
        )
        .unwrap()
    }

    pub fn ch_cmd(channel: MotorChannel, primitive: ActionId, target: Option<ActionTarget>) -> ChannelCommand {
        ChannelCommand::new(
            channel,
            primitive,
            target,
            Vec3f::ZERO,
            Intensity::new(1.0).unwrap(),
            DurationTicks::new(1),
            0.0,
            Confidence::new(1.0).unwrap(),
            0,
        )
        .unwrap()
    }

    pub fn bundle(
        organism: OrganismId,
        tick: Tick,
        channel: MotorChannel,
        primitive: ActionId,
        target: Option<WorldEntityId>,
    ) -> MotorCommandBundle {
        MotorCommandBundle::new(
            organism,
            ExperienceSequenceId(tick.raw() + 1),
            tick,
            vec![ch_cmd(channel, primitive, target.map(|e| ActionTarget::new(Some(e), None)))],
        )
        .unwrap()
    }

    pub fn phase3_game(seed: u64, population: u16) -> CanonicalNewGame {
        let foundation = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
        create_canonical_new_game(&CanonicalNewGameConfig::phase3(seed, population).unwrap(), &foundation).unwrap()
    }

    pub fn save_world(
        save_id: &str,
        world: &HeadlessWorld,
        brain_class: BrainScaleTier,
        creatures: Vec<CreatureSaveState>,
    ) -> PortableSaveFile {
        PortableSaveFile::from_headless_world(
            save_id,
            world,
            RuntimeConfig::deterministic_default(world.seed(), brain_class),
            AssetManifest::empty(),
            creatures,
        )
        .unwrap()
    }

    pub fn roundtrip_world(
        save_id: &str,
        world: &HeadlessWorld,
        brain_class: BrainScaleTier,
        creatures: Vec<CreatureSaveState>,
    ) -> HeadlessWorld {
        let json = save_world(save_id, world, brain_class, creatures).to_json_string_pretty().unwrap();
        PortableSaveFile::from_json_str(&json).unwrap().restore_headless_world().unwrap()
    }

    pub fn sync_creatures(world: &HeadlessWorld, creatures: &[CreatureSaveState]) -> Vec<CreatureSaveState> {
        creatures
            .iter()
            .cloned()
            .map(|mut c| {
                let bio = world.organism_registry().get(c.organism_id).unwrap().biochemistry();

                c.mind.homeostasis = bio.homeostasis;
                c.development_tick = bio.development.last_update_tick;
                c
            })
            .collect()
    }

    pub fn terrain_with(
        [width, depth]: [usize; 2],
        [origin_x, origin_z]: [f32; 2],
        spacing: f32,
        heights: Vec<f32>,
        obstacles: Vec<[f32; 6]>,
        water_level: Option<f32>,
    ) -> WorldTerrain {
        WorldTerrain::new(
            TerrainData { width, depth, origin_x, origin_z, spacing, heights, obstacles, water_level },
            LocomotionLimits::default(),
        )
        .unwrap()
    }

    pub fn temp_root(prefix: &str, name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(prefix).join(format!("{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }
}

#[path = "suite/atomic_portable_save.rs"]
mod atomic_portable_save;
#[path = "suite/biology_audit_taste.rs"]
mod biology_audit_taste;
#[path = "suite/biology_injury_terminal.rs"]
mod biology_injury_terminal;
#[path = "suite/body_only_hazard_contact.rs"]
mod body_only_hazard_contact;
#[path = "suite/canonical_new_game.rs"]
mod canonical_new_game;
#[path = "suite/cpu_policy_config.rs"]
mod cpu_policy_config;
#[path = "suite/fvr02_persistent_voxel_backend.rs"]
mod fvr02_persistent_voxel_backend;
#[path = "suite/gameplay_rules.rs"]
mod gameplay_rules;
#[path = "suite/generational_survivor_loop.rs"]
mod generational_survivor_loop;
#[path = "suite/gpu_brain_persistence.rs"]
mod gpu_brain_persistence;
#[path = "suite/grounded_contact_sensing.rs"]
mod grounded_contact_sensing;
#[path = "suite/grounded_motion.rs"]
mod grounded_motion;
#[path = "suite/habitat_authority.rs"]
mod habitat_authority;
#[path = "suite/headless_world_signature.rs"]
mod headless_world_signature;
#[path = "suite/movement_blocking_contact.rs"]
mod movement_blocking_contact;
#[path = "suite/perception_candidates.rs"]
mod perception_candidates;
#[path = "suite/player_interaction_v1.rs"]
mod player_interaction_v1;
#[path = "suite/save_load_roundtrip.rs"]
mod save_load_roundtrip;
#[path = "suite/sloped_carry_grip.rs"]
mod sloped_carry_grip;
#[path = "suite/spatial_speech.rs"]
mod spatial_speech;
#[path = "suite/task_3_2a_atomic_action.rs"]
mod task_3_2a_atomic_action;
#[path = "suite/terrain_sweep.rs"]
mod terrain_sweep;
