//! Build smaller CPU test scenes from the same newborns and objects as the shipped demo.
use std::path::Path;

use alife_world::{HeadlessScenarioBuilder, PortableSaveFile, WorldObjectKind};

pub(crate) fn current_scene_save(root: &Path, population: usize) -> PortableSaveFile {
    let mut scene = PortableSaveFile::from_json_file(root.join("tiny_save.json")).unwrap();
    let original = scene.restore_headless_world().unwrap();
    assert!(population <= scene.creatures.len());
    scene.creatures.truncate(population);
    let mut builder = HeadlessScenarioBuilder::new(scene.deterministic_seed);
    for object in scene.world.objects {
        let label = &object.label;
        let position = object.position;
        builder = match object.kind {
            WorldObjectKind::Agent => {
                let id = object.organism_id.unwrap();
                if !scene.creatures.iter().any(|creature| creature.organism_id == id) {
                    continue;
                }
                builder.agent(label, id, position)
            }
            WorldObjectKind::Food => builder.food(label, position, object.nutrition),
            WorldObjectKind::Hazard => builder.hazard(label, position, object.hazard_pain),
            WorldObjectKind::Obstacle => builder.obstacle(label, position, object.radius),
            kind => panic!("unsupported test scene object kind {kind:?}"),
        };
    }
    let mut world = builder.build().unwrap();
    for creature in &scene.creatures {
        let record = original.organism_registry().get(creature.organism_id).unwrap();
        world.register_organism_record(record.clone()).unwrap();
    }
    let save = PortableSaveFile::from_headless_world(
        "current-app-test-scene",
        &world,
        scene.config,
        scene.assets,
        scene.creatures,
    )
    .unwrap();
    save.validate_with_asset_root(root).unwrap();
    save
}
