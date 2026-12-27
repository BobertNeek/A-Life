//! Compare the complete checkpoint with the independently running world.
use super::digest;
use alife_world::{HeadlessWorld, HeadlessWorldSignatureDigest, PortableSaveFile, TrackedObjectRegistrySaveState};
use serde::Serialize;
use serde_json::Value;

fn reconstruct(
    saved: &PortableSaveFile,
    tracking: impl IntoIterator<Item = TrackedObjectRegistrySaveState>,
) -> (HeadlessWorldSignatureDigest, HeadlessWorld) {
    // WorldSaveState owns the scene. Each GPU brain owns its observer's tracking
    // registry. Live admission installs those registries after loading the scene.
    let mut world = saved.restore_headless_world().unwrap();
    let scene = world.canonical_signature_digest().unwrap();
    world.restore_tracked_object_states(tracking).unwrap();
    (scene, world)
}

pub(super) fn verify(saved: &PortableSaveFile, boundaries: &[(&str, &HeadlessWorld)]) -> HeadlessWorld {
    let mut records = 0usize;
    let tracking = saved.creatures.iter().map(|creature| {
        let brain = creature.gpu_brain.as_ref().expect("exact checkpoint requires a brain for every resident");
        assert_eq!(brain.organism_id, creature.organism_id);
        assert_eq!(brain.checkpoint_tick, saved.world.tick);
        assert_eq!(brain.tracked_objects.organism_id, creature.organism_id);
        records += brain.tracked_objects.records.len();
        brain.tracked_objects.clone()
    });
    let (scene, disk) = reconstruct(saved, tracking);
    let complete = disk.canonical_signature_digest().unwrap();
    assert_eq!(saved.creatures.len(), disk.organism_registry().len());
    assert!(records > 0, "the live cohort must exercise grounded object tracking");
    println!(
        "checkpoint tick={} residents={} tracked_records={records} scene_only={scene:?} complete={complete:?}",
        saved.world.tick.raw(),
        saved.creatures.len()
    );
    for creature in &saved.creatures {
        let id = creature.organism_id;
        let tracking = &creature.gpu_brain.as_ref().unwrap().tracked_objects;
        let field = format!("creature {} tracking", id.raw());
        assert_serialized(
            "reconstructed checkpoint",
            &field,
            tracking,
            &disk.tracked_objects().save_state(id).unwrap(),
        );
        for &(phase, live) in boundaries {
            assert!(live.organism_registry().get(id).is_some(), "{phase} missing {id:?}");
            assert_serialized(phase, &field, tracking, &live.tracked_objects().save_state(id).unwrap());
        }
    }
    for &(phase, live) in boundaries {
        assert_eq!(saved.creatures.len(), live.organism_registry().len(), "{phase} roster");
        assert_eq!(
            complete,
            live.canonical_signature_digest().unwrap(),
            "{phase} canonical mismatch. Disk to reconstructed [{}], disk to live [{}]",
            world_diff(saved, &disk),
            world_diff(saved, live)
        );
        println!("verified {phase} canonical signature at tick={}", live.tick().raw());
    }
    disk
}

pub(super) fn assert_serialized<T: Serialize>(phase: &str, field: &str, saved: &T, actual: &T) {
    assert_eq!(digest(saved), digest(actual), "{phase} {field} changed [{}]", field_diff(saved, actual));
}

// Failure only. Use a disposable copy so diagnostics never mutate the authority.
fn world_diff(saved: &PortableSaveFile, world: &HeadlessWorld) -> String {
    let mut probe = saved.clone();
    if let Err(error) = probe.replace_headless_world_snapshot(world) {
        return format!("snapshot rejected {error}").chars().take(1024).collect();
    }
    field_diff(&saved.world, &probe.world)
}

fn field_diff<T: Serialize>(left: &T, right: &T) -> String {
    fn brief(value: &Value) -> String {
        match value {
            Value::Array(a) => format!("array({})", a.len()),
            Value::Object(o) => format!("object({})", o.len()),
            _ => value.to_string().chars().take(80).collect(),
        }
    }
    fn visit(path: &str, a: &Value, b: &Value, out: &mut Vec<String>) {
        if out.len() >= 4 || a == b {
            return;
        }
        match (a, b) {
            (Value::Object(x), Value::Object(y)) => {
                for key in x.keys().chain(y.keys().filter(|k| !x.contains_key(*k))) {
                    if out.len() >= 4 {
                        break;
                    }
                    let path = format!("{path}.{key}");
                    match (x.get(key), y.get(key)) {
                        (Some(l), Some(r)) => visit(&path, l, r, out),
                        (Some(_), None) => out.push(format!("{path} removed")),
                        _ => out.push(format!("{path} added")),
                    }
                }
            }
            (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
                for (i, (l, r)) in x.iter().zip(y).enumerate() {
                    if out.len() >= 4 {
                        break;
                    }
                    if l != r {
                        visit(&format!("{path}[{i}]"), l, r, out);
                    }
                }
            }
            _ => out.push(format!("{path} {} -> {}", brief(a), brief(b))),
        }
    }
    let mut fields = Vec::new();
    visit("$", &serde_json::to_value(left).unwrap(), &serde_json::to_value(right).unwrap(), &mut fields);
    if fields.is_empty() {
        return "no differing JSON values".into();
    }
    fields.join(", ").chars().take(1024).collect()
}

#[test]
fn lifecycle_signature_requires_every_observer_registry() {
    use alife_core::{BrainScaleTier, HomeostaticSnapshot, OrganismId, SensorProfile, Tick, Vec3f};
    use alife_world::{AssetManifest, HeadlessScenarioBuilder, RuntimeConfig};

    // Exercise real sensing and serialization without a GPU or a synthetic brain.
    let observers = [OrganismId(1), OrganismId(5)];
    let mut world = HeadlessScenarioBuilder::new(super::SEED)
        .agent("first", observers[0], Vec3f::ZERO)
        .food("near first", Vec3f::new(0.5, 0.0, 0.0), 0.5)
        .agent("second", observers[1], Vec3f::new(4.0, 0.0, 0.0))
        .food("near second", Vec3f::new(4.5, 0.0, 0.0), 0.5)
        .build()
        .unwrap();
    let rows = observers.map(|id| {
        world
            .perception_frame_draft(
                id,
                Tick::ZERO,
                SensorProfile::GroundedTerrainVisionV1,
                HomeostaticSnapshot::baseline(Tick::ZERO),
            )
            .unwrap();
        let row = world.tracked_objects().save_state(id).unwrap();
        assert!(!row.records.is_empty());
        row
    });
    let expected = world.canonical_signature_digest().unwrap();
    let scene = PortableSaveFile::from_headless_world(
        "tracking",
        &world,
        RuntimeConfig::deterministic_default(world.seed(), BrainScaleTier::Standard2048),
        AssetManifest::empty(),
        Vec::new(),
    )
    .unwrap();
    let bytes = serde_json::to_vec(&(scene, rows)).unwrap();
    let (saved, rows): (PortableSaveFile, [TrackedObjectRegistrySaveState; 2]) =
        serde_json::from_slice(&bytes).unwrap();
    let (fragment, partial) = reconstruct(&saved, [rows[0].clone()]);
    assert_ne!(fragment, expected);
    assert_ne!(partial.canonical_signature_digest().unwrap(), expected);
    let mut changed = rows.clone();
    changed[1].next_id += 1;
    assert!(field_diff(&rows, &changed).starts_with("$[1].next_id "));
    let (_, mutated) = reconstruct(&saved, changed);
    assert_ne!(mutated.canonical_signature_digest().unwrap(), expected);
    let (_, complete) = reconstruct(&saved, rows);
    assert_eq!(complete.canonical_signature_digest().unwrap(), expected);
}

#[test]
fn lifecycle_field_diff_bounds_checkpoint_output() {
    let old = serde_json::json!({"rows": [0, 1, 2, 3, 4, 5]});
    let new = serde_json::json!({"rows": ["x".repeat(8192), 9, 8, 7, 6, 5]});
    let detail = field_diff(&old, &new);
    assert!(detail.starts_with("$.rows[0] 0 -> ") && detail.contains("$.rows[3] 3 -> 7"));
    assert!(!detail.contains("$.rows[4]") && detail.len() <= 1024);
}
