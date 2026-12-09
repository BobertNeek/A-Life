use alife_core::{Vec3f, WorldEntityId};
use alife_world::{
    activate_procedural_chunks_around_creatures, generate_procedural_world_content,
    CreatureWorldAnchor, ProceduralTileCoord, ProceduralWorldConfig, PROCEDURAL_CONTENT_ID_BASE,
    PROCEDURAL_WORLD_CONTENT_SCHEMA,
};

fn anchor(id: u64, x: f32, z: f32) -> CreatureWorldAnchor {
    CreatureWorldAnchor::new(WorldEntityId(id), Vec3f::new(x, 0.0, z)).unwrap()
}

#[test]
fn procedural_chunks_follow_creature_travel_from_same_seed() {
    let config = ProceduralWorldConfig::with_seed(4242);

    let origin_report =
        activate_procedural_chunks_around_creatures(config, &[anchor(1, 0.0, 0.0)]).unwrap();
    let traveled_report =
        activate_procedural_chunks_around_creatures(config, &[anchor(1, 96.0, -64.0)]).unwrap();
    let repeated_traveled_report =
        activate_procedural_chunks_around_creatures(config, &[anchor(1, 96.0, -64.0)]).unwrap();

    assert_eq!(traveled_report, repeated_traveled_report);
    assert_eq!(origin_report.seed, traveled_report.seed);
    assert_ne!(
        origin_report.active_chunks, traveled_report.active_chunks,
        "creature travel should materialize a new deterministic active chunk window instead of reusing a single screen"
    );
    assert!(origin_report
        .active_chunks
        .iter()
        .all(|chunk| chunk.anchor_stable_id == WorldEntityId(1)));
    assert!(traveled_report
        .active_chunks
        .iter()
        .all(|chunk| chunk.anchor_stable_id == WorldEntityId(1)));
    assert!(traveled_report.active_chunks.iter().any(|chunk| {
        chunk.anchor_tile == ProceduralTileCoord::new(96, -64)
            && chunk.anchor_stable_id == WorldEntityId(1)
    }));
    origin_report.validate(config).unwrap();
    traveled_report.validate(config).unwrap();
}

#[test]
fn procedural_world_content_is_deterministic_and_creature_anchored() {
    let config = ProceduralWorldConfig::with_seed(4242);
    let anchors = [anchor(1, 0.0, 0.0), anchor(6, 34.0, -18.0)];
    let activation = activate_procedural_chunks_around_creatures(config, &anchors).unwrap();

    let first = generate_procedural_world_content(config, &activation).unwrap();
    let second = generate_procedural_world_content(config, &activation).unwrap();

    first.validate(config).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.schema, PROCEDURAL_WORLD_CONTENT_SCHEMA);
    assert!(first.candidate_count > 0);
    assert!(first
        .candidates
        .iter()
        .all(|candidate| candidate.stable_id.raw() >= PROCEDURAL_CONTENT_ID_BASE));
    assert!(first.candidates.iter().all(|candidate| {
        anchors
            .iter()
            .any(|anchor| anchor.stable_id == candidate.anchor_stable_id)
    }));
}
