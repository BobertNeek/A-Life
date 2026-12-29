use super::*;
use crate::player_settings::BindingSlotIndex::{Primary, Secondary};
use crate::production_voxel_renderer::{care_dock, LiveBrainPresentationFrame};
use alife_core::{
    BiochemistryState, BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, OrganismId, Tick, Vec3f,
};
use alife_world::{HeadlessScenarioBuilder, WorldOrganismRecord};

fn residents() -> LiveBrainPresentationFrame {
    let mut world = HeadlessScenarioBuilder::new(21)
        .agent("Pip", OrganismId(1), Vec3f::ZERO)
        .agent("Fern", OrganismId(2), Vec3f::new(3., 0., 0.))
        .build()
        .unwrap();
    let genome = CreatureGenome::early_mammal_founder(
        21,
        FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
    )
    .unwrap();
    let phenotype = genome.express().unwrap();
    for (name, id, hunger, pain) in [("Pip", OrganismId(1), 0.65, 0.), ("Fern", OrganismId(2), 0.85, 0.95)] {
        let mut bio = BiochemistryState::new_with_age(&phenotype, Tick::ZERO, Tick::ZERO).unwrap();
        bio.homeostasis.drives.hunger = hunger;
        bio.homeostasis.drives.pain = pain;
        let entity = world.entity_id(name).unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::new(id, entity, genome.clone(), phenotype.clone(), bio, Tick::ZERO).unwrap(),
            )
            .unwrap();
    }
    LiveBrainPresentationFrame::from_authoritative_world(vec![], &world).unwrap()
}

#[test]
fn urgent_resident_and_dominant_need_outrank_the_first_early_advisory() {
    let frame = residents();
    let fern = frame.organisms().find(|r| r.organism_id == OrganismId(2)).unwrap().world_entity_id;
    assert_eq!(
        urgent_caption(&frame, Some(fern), Some(BindableKey::KeyN), |_| true).as_deref(),
        Some("! Fern is in pain (Press N)")
    );
    assert_eq!(urgent_caption(&frame, Some(fern), None, |_| true).as_deref(), Some("! Fern is in pain"));
}

#[test]
fn visible_absent_or_no_longer_urgent_target_leaves_the_early_advisory_unbound() {
    let frame = residents();
    let pip = frame.organisms().next().unwrap().world_entity_id;
    let fern = frame.organisms().last().unwrap().world_entity_id;
    let key = Some(BindableKey::KeyN);
    for caption in [
        urgent_caption(&frame, Some(fern), key, |r| r.world_entity_id != fern),
        urgent_caption(&frame, None, key, |_| true),
        urgent_caption(&frame, Some(pip), key, |_| true),
    ] {
        assert_eq!(caption.as_deref(), Some("! Pip needs food"));
    }
    assert_eq!(urgent_caption(&frame, Some(fern), key, |_| false), None);
}

#[test]
fn shortcut_follows_secondary_binding_and_disappears_during_capture_or_when_cleared() {
    fn key(nav: CaptionNavigation, settings: Res<PlayerSettingsState>) -> Option<BindableKey> {
        nav.shortcut(settings.live_preview())
    }
    let mut world = World::new();
    let mut settings = tests::test_state(std::path::Path::new("."));
    let action = GameAction::UrgentCreature;
    settings.draft.kbm.clear_key(action, Primary);
    settings.draft.kbm.rebind_key(action, Secondary, BindableKey::KeyQ);
    world.insert_resource(settings);
    world.init_resource::<status_hud::HudInput>();
    assert_eq!(world.run_system_cached(key).unwrap(), None);
    world.resource_mut::<status_hud::HudInput>().urgent = Some(alife_core::WorldEntityId(2));
    assert_eq!(world.run_system_cached(key).unwrap(), Some(BindableKey::KeyQ));
    world.init_resource::<menu::MenuState>();
    world.resource_mut::<menu::MenuState>().open_for_settings_test();
    assert_eq!(world.run_system_cached(key).unwrap(), None);
    world.remove_resource::<menu::MenuState>();
    world.init_resource::<care_dock::State>();
    world.resource_mut::<care_dock::State>().tools_suspended = true;
    assert_eq!(world.run_system_cached(key).unwrap(), None);
    world.remove_resource::<care_dock::State>();
    world.resource_mut::<PlayerSettingsState>().draft.kbm.clear_key(action, Secondary);
    assert_eq!(world.run_system_cached(key).unwrap(), None);
}
