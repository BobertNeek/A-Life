//! Headless, no device or Current required. Use the real surface, Island
//! supplies, native candidate transport and both V1 and V3 sensory guards.
use super::*;

fn calibrated(source: &LoadedCheckpointGermline, seed: u64, layout_seed: u64, mirror: bool) -> Result<layout::Opening> {
    let mut game = cohort(source, seed)?;
    let terrain = game.world.terrain_binding();
    let supply = super::super::count_edible_foods(&game.world);
    // The restored registry is a fresh HashMap. Match each entire genome to its original owner.
    let genomes: Vec<_> = game.world.organism_registry().iter().map(|o| (o.organism_id(), o.genome_arc())).collect();
    let opening = layout::arrange(&mut game.world, layout_seed, mirror)?;
    // In-memory staging only. The hardware test owns its own private archive.
    let mut staged = stage(game, Path::new("."))?;
    opening.verify(&staged.world)?;
    assert_eq!(staged.world.terrain_binding(), terrain);
    assert_eq!(staged.world.seed(), seed);
    assert_eq!(super::super::count_edible_foods(&staged.world), supply);
    let admitted = staged.world.organism_registry();
    assert_eq!(admitted.len(), genomes.len());
    for (id, genome) in genomes {
        let founder = admitted.get(id).expect("missing founder after staging");
        assert!(founder.genome() == genome.as_ref(), "genome changed for founder {}", id.raw());
    }
    for s in &opening.stations {
        let actor = staged.world.entity(s.body).unwrap();
        assert_eq!(actor.position, s.position);
        assert_eq!(actor.body_yaw, s.yaw);
        assert!(layout::horizontal(s.position, alife_world::NURSERY_CENTER) >= 32.);
        let vitals = serde_json::to_value(staged.world.island_vitals(s.id).unwrap())?;
        assert_eq!(vitals["last_position"], json!(s.position));
        for entity in [s.body, s.food.id, s.distractor.id] {
            assert_eq!(staged.world.entity(entity).unwrap().grounded_physical.velocity, Vec3f::ZERO);
        }
        for obj in staged.world.object_snapshot_map().values().filter(|o| o.kind == WorldObjectKind::Food) {
            assert!(!staged.world.can_acquire_with_grab(s.id, obj.id));
            assert!(!staged.world.safe_food_eat_is_available(s.id, obj.id));
        }
        let left = s.food.position;
        let right = s.distractor.position;
        let range = |p| layout::horizontal(s.position, p);
        assert!((range(left) - range(right)).abs() < 0.0001);
        let lateral = |p: Vec3f| (p.z - s.position.z) * s.yaw.cos() - (p.x - s.position.x) * s.yaw.sin();
        assert!((lateral(left) - 1.25 * f32::from(s.food_side)).abs() < 0.0001);
        assert!((lateral(left) + lateral(right)).abs() < 0.0001);
    }
    // Running the perception probe on the real world would seed V3 tracking.
    // Refuse such a trial even if all poses are unchanged.
    let s = &opening.stations[0];
    let home = staged.world.organism_registry().get(s.id).unwrap().biochemistry().homeostasis;
    let draft = staged.world.perception_frame_draft(s.id, Tick::ZERO, PROFILES[1], home)?;
    assert!(opening.verify(&staged.world).is_err());
    let indices = s.slots_v1_v3[1];
    let ids = [s.food.id, s.distractor.id];
    let valid = |slots: &[alife_core::GroundedObjectSlotV1]| {
        layout::pair_slots(slots, draft.candidates(), indices, ids).is_some()
    };
    let mut slots = draft.grounded_object_slots().to_vec();
    assert!(valid(&slots));
    let [pear, other] = indices;
    slots[pear].relative_velocity[0] = 0.1;
    assert!(!valid(&slots));
    slots[pear].relative_velocity[0] = 0.;
    slots[other].contact = 1.;
    assert!(!valid(&slots));
    slots[other].contact = 0.;
    slots[other].color = slots[pear].color;
    slots[other].material = slots[pear].material;
    slots[other].shape = slots[pear].shape;
    slots[other].chemical = slots[pear].chemical;
    assert!(!valid(&slots));
    Ok(opening)
}

#[test]
fn natural_anchors_repeat_across_biology_and_swap_only_the_matched_sides() -> Result<()> {
    let (source, identity) = subject(R86)?;
    assert_eq!(identity["checkpoint_sha256"], crate::CERTIFIED_N2048_SOURCE_CHECKPOINT_SHA256);
    assert_eq!(identity["sensor_profile_raw"], PROFILES[0].raw());
    assert!(identity["policy_version"].is_null());
    let left = calibrated(&source, 21419, 101, false)?;
    let replay = calibrated(&source, 53047, 101, false)?;
    let mirror = calibrated(&source, 21419, 101, true)?;
    let next = calibrated(&source, 21419, 102, false)?;
    assert_eq!(left.draw, replay.draw);
    assert_eq!(left.pair_blake3, replay.pair_blake3);
    assert_eq!(left.geometry_blake3, replay.geometry_blake3);
    assert_eq!(left.pair_blake3, mirror.pair_blake3);
    assert_ne!(left.geometry_blake3, mirror.geometry_blake3);
    for ((a, b), c) in left.stations.iter().zip(&mirror.stations).zip(&next.stations) {
        assert_eq!((a.id, a.position, a.yaw), (b.id, b.position, b.yaw));
        assert_eq!((a.food.id, a.distractor.id), (b.food.id, b.distractor.id));
        assert_eq!(a.food.position, b.distractor.position);
        assert_eq!(a.distractor.position, b.food.position);
        assert_ne!(a.position, c.position);
        assert_ne!(a.yaw, c.yaw);
    }
    Ok(())
}
