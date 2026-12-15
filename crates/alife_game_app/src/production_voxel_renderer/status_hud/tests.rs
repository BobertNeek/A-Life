use super::*;
use alife_core::{BrainCapacityClass, CreatureGenome, FoundationGeneticIdentity, Tick, Vec3f};
use alife_world::{HeadlessScenarioBuilder, PlayerCareKindSet, WorldOrganismRecord};

fn authoritative_world() -> HeadlessWorld {
    authoritative_world_with_energy(None)
}
fn authoritative_world_with_energy(energy: Option<f32>) -> HeadlessWorld {
    let id = OrganismId(1);
    let mut world = HeadlessScenarioBuilder::new(21)
        .agent("agent", id, Vec3f::ZERO)
        .agent("other", OrganismId(2), Vec3f::new(3.0, 0.0, 0.0))
        .food("food", Vec3f::new(0.0, 0.0, 0.5), 0.8)
        .build()
        .unwrap();
    for (label, id) in [("agent", id), ("other", OrganismId(2))] {
        let entity = world.entity_id(label).unwrap();
        let genome = CreatureGenome::early_mammal_founder(
            21,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        let mut chemistry =
            alife_core::BiochemistryState::new_with_age(&phenotype, Tick::ZERO, Tick::ZERO)
                .unwrap();
        if let Some(energy) = energy {
            chemistry.body.set_energy(energy).unwrap();
        }
        world
            .register_organism_record(
                WorldOrganismRecord::new(id, entity, genome, phenotype, chemistry, Tick::ZERO)
                    .unwrap(),
            )
            .unwrap();
    }
    world
}
pub(super) fn row() -> WorldOrganismPresentationRow {
    authoritative_world()
        .presentation_snapshot()
        .organisms
        .remove(0)
}

#[test]
fn pregnant_creature_card_uses_simulation_time_until_delivery() {
    let mut person = row();
    person.pregnancy_due = Some(Tick::new(601));
    assert_eq!(
        stage_and_age(&person, Tick::new(1)),
        ("Pregnant", "Due in 30s".into())
    );
    assert_eq!(
        stage_and_age(&person, Tick::new(601)),
        ("Pregnant", "Due now".into())
    );
}

#[test]
fn debug_care_line_reports_the_last_observed_response_and_marks_unknown_as_unknown() {
    // No receipt is unknown, never a definite absence: an old save with no
    // recorded receipt reads exactly like a creature never yet cared for.
    assert_eq!(
        debug_care_line(&PresentationEvidence::Unknown),
        "care: unknown (no receipt recorded)"
    );
    let observed = |kinds: PlayerCareKindSet| PresentationEvidence::Observed {
        value: PlayerCareReceipt {
            kinds,
            applied_tick: Tick::new(7),
            praise_signal_before: 0.10,
            praise_signal_after: 0.42,
            loneliness_before: 0.61,
            loneliness_after: 0.55,
        },
        tick: Tick::new(7),
    };
    let single = |kind: PlayerCareKind| PlayerCareKindSet::single(kind);
    assert_eq!(
        debug_care_line(&observed(single(PlayerCareKind::Pet))),
        "Petted, applied at tick 7, whole-tick snapshots: loneliness 0.61 to 0.55"
    );
    assert_eq!(
        debug_care_line(&observed(single(PlayerCareKind::Praise))),
        "Praised, applied at tick 7, whole-tick snapshots: praise 0.10 to 0.42"
    );
    assert_eq!(
        debug_care_line(&observed(single(PlayerCareKind::Scold))),
        "Scolded, applied at tick 7"
    );
    assert_eq!(
        debug_care_line(&observed(single(PlayerCareKind::Slap))),
        "Slapped, applied at tick 7"
    );
    // Mixed sets name every kind; only positive channels with recorded
    // snapshots are shown, explicitly as whole-tick observations.
    let mut pet_and_praise = PlayerCareKindSet::empty();
    pet_and_praise.insert(PlayerCareKind::Pet);
    pet_and_praise.insert(PlayerCareKind::Praise);
    assert_eq!(
        debug_care_line(&observed(pet_and_praise)),
        "Petted and Praised, applied at tick 7, whole-tick snapshots: praise 0.10 to 0.42, loneliness 0.61 to 0.55"
    );
    let mut scold_and_slap = PlayerCareKindSet::empty();
    scold_and_slap.insert(PlayerCareKind::Scold);
    scold_and_slap.insert(PlayerCareKind::Slap);
    assert_eq!(
        debug_care_line(&observed(scold_and_slap)),
        "Scolded and Slapped, applied at tick 7"
    );
    let mut pet_and_scold = PlayerCareKindSet::empty();
    pet_and_scold.insert(PlayerCareKind::Pet);
    pet_and_scold.insert(PlayerCareKind::Scold);
    assert_eq!(
        debug_care_line(&observed(pet_and_scold)),
        "Petted and Scolded, applied at tick 7, whole-tick snapshots: loneliness 0.61 to 0.55"
    );
}

#[test]
fn debug_familiarity_line_reports_the_band_and_marks_unknown_as_unknown() {
    // No record is unknown, never a definite absence: an old save with no
    // recorded familiarity reads exactly like a creature never yet cared for.
    assert_eq!(
        debug_familiarity_line(&PresentationEvidence::Unknown),
        "familiarity: unknown (no interaction history)"
    );
    let observed = |value: f32, interactions: u32| PresentationEvidence::Observed {
        value: PlayerFamiliarity {
            value,
            last_interaction_tick: Tick::new(7),
            interactions,
        },
        tick: Tick::new(7),
    };
    // The band is vocabulary, not a measurement: the line carries the
    // exact value alongside it.
    assert_eq!(
        debug_familiarity_line(&observed(0.6, 12)),
        "familiarity: trusting (0.60, 12 interactions, last at tick 7)"
    );
    assert_eq!(
        debug_familiarity_line(&observed(0.0, 4)),
        "familiarity: stranger (0.00, 4 interactions, last at tick 7)"
    );
    assert_eq!(
        debug_familiarity_line(&observed(-0.8, 3)),
        "familiarity: wary (-0.80, 3 interactions, last at tick 7)"
    );
}

#[test]
fn values_use_measured_world_fields_and_leave_missing_channels_unknown() {
    let mut row = row();
    row.biochemistry.homeostasis.drives.hunger = 0.11;
    row.biochemistry.homeostasis.drives.fear = 0.44;
    row.body.energy = 0.22;
    row.body.health = 0.47;
    row.body.temperature_stress = 0.93;
    assert_eq!(
        QUANTITIES.map(|quantity| quantity.value(&row)),
        [Some(1. - 0.11), Some(0.22), None, Some(0.47), None]
    );
    row.body.energy = f32::NAN;
    assert_eq!(Quantity::Energy.value(&row), None);
}

#[test]
fn hunger_fullness_and_meter_color_fall_as_deficit_rises() {
    let mut row = row();
    for (hunger, color) in [(0., paper::SAGE), (0.7, paper::AMBER), (1., paper::CORAL)] {
        row.biochemistry.homeostasis.drives.hunger = hunger;
        let fullness = Quantity::Hunger.value(&row).unwrap();
        assert_eq!(fullness, 1. - hunger);
        assert_eq!(Quantity::fill(fullness), color);
    }
    row.biochemistry.homeostasis.drives.hunger = 1.2;
    assert_eq!(Quantity::Hunger.value(&row), None);
}

#[test]
fn urgent_alert_requires_living_creature_and_confirmed_distress() {
    let mut row = row();
    row.biochemistry.homeostasis.drives.hunger = 0.15;
    row.biochemistry.homeostasis.drives.pain = 0.1;
    row.body.health = 0.8;
    row.body.energy = 0.1;
    assert_eq!(urgent_need(&row), None);
    row.biochemistry.homeostasis.drives.hunger = 0.87;
    assert_eq!(urgent_need(&row), Some(("Hunger", 0.87)));
    row.biochemistry.homeostasis.drives.pain = 0.92;
    assert_eq!(urgent_need(&row), Some(("Health", 0.92)));
    row.object.consumed = true;
    assert_eq!(urgent_need(&row), None);
}

#[test]
fn gameplay_hud_reserves_less_than_twelve_percent_at_1080p() {
    let size = Vec2::new(1920., 1080.);
    let mut app = care_dock::tests::layout_app(size);
    let world = authoritative_world();
    let id = world.entity_id("agent").unwrap();
    app.insert_resource(
        LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap(),
    );
    spawn(app.world_mut());
    sync(app.world_mut());
    app.update();
    let w = app.world_mut();
    let card = w.query_filtered::<Entity, With<Card>>().single(w).unwrap();
    let strip = w.query_filtered::<Entity, With<Strip>>().single(w).unwrap();
    assert_eq!(w.get::<Visibility>(card), Some(&Visibility::Hidden));
    let alert = w.query_filtered::<Entity, With<Alert>>().single(w).unwrap();
    assert_eq!(w.get::<Visibility>(alert), Some(&Visibility::Hidden));
    assert_eq!(w.query::<&Meter>().iter(w).count(), 5);
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>()
        .selected = Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        tile: None,
        chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(0, 0)),
    });
    sync(w);
    app.update();
    let w = app.world();
    let card_size = w.get::<ComputedNode>(card).unwrap().size();
    let strip_size = w.get::<ComputedNode>(strip).unwrap().size();
    let dock = care_dock::dock_size(size);
    assert!(card_size.x > 0. && card_size.x <= 248. && card_size.y <= 192.);
    assert!(strip_size.y > 0. && strip_size.y <= 42.);
    assert!(dock.y <= 56.);
    assert!(
        card_size.element_product() + strip_size.element_product() + dock.element_product()
            < 0.12 * size.element_product()
    );
    assert_eq!(
        w.get::<AccessibilityNode>(card).unwrap().role(),
        Role::Group
    );
}

#[test]
fn strip_and_card_tooltips_fit_the_view_and_keep_their_one_word_labels() {
    for size in [Vec2::new(1920., 1080.), Vec2::new(320., 480.)] {
        let mut app = care_dock::tests::layout_app(size);
        let world = authoritative_world();
        let id = world.entity_id("agent").unwrap();
        app.insert_resource(
            LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap(),
        );
        let w = app.world_mut();
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>()
            .selected = Some(StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(id),
            tile: None,
            chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(0, 0)),
        });
        spawn(w);
        sync(w);

        let controls = w
            .query::<(Entity, &Control)>()
            .iter(w)
            .filter_map(|(entity, action)| {
                let label = match action {
                    Control::Map => "Map",
                    Control::Family => "Family",
                    Control::Garden => "Garden",
                    Control::Photos => "Photos",
                    Control::Menu => "Menu",
                    Control::Follow => "Follow",
                    Control::Talk => "Talk",
                    Control::Next => "Next",
                    _ => return None,
                };
                Some((entity, label))
            })
            .collect::<Vec<_>>();
        assert_eq!(controls.len(), 9);
        for &(entity, _) in &controls {
            w.entity_mut(entity).insert(Interaction::Hovered);
        }
        app.add_systems(Update, paper::sync_tooltips);
        app.update();
        app.update();

        let w = app.world_mut();
        for (entity, label) in controls {
            let tip = w
                .get::<Children>(entity)
                .unwrap()
                .iter()
                .find(|&child| w.get::<paper::Tooltip>(child).is_some())
                .unwrap();
            let text = w.get::<Children>(tip).unwrap()[0];
            assert_eq!(w.get::<Text>(text).unwrap().0, label);
            assert_eq!(w.get::<Visibility>(tip), Some(&Visibility::Inherited));
            let center = w
                .get::<bevy::ui::UiGlobalTransform>(tip)
                .unwrap()
                .affine()
                .translation;
            let extent = w.get::<ComputedNode>(tip).unwrap().size() * 0.5;
            assert!(
                extent.x > 0.
                    && (center - extent).cmpge(Vec2::ZERO).all()
                    && (center + extent).cmple(size).all(),
                "{label} tooltip outside {size:?}: center={center:?} extent={extent:?}"
            );
        }
    }
}

#[test]
fn bio_lens_drawer_is_hidden_by_default_and_displays_live_16_channel_bus_when_opened() {
    let mut app = care_dock::tests::layout_app(Vec2::new(1920., 1080.));
    let world = authoritative_world();
    let id = world.entity_id("agent").unwrap();
    app.insert_resource(
        LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap(),
    );
    let w = app.world_mut();
    spawn(w);
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>()
        .selected = Some(StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        tile: None,
        chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(0, 0)),
    });
    sync(w);
    let drawer = w
        .query_filtered::<Entity, With<BioLensDrawer>>()
        .single(w)
        .unwrap();
    assert_eq!(w.get::<Visibility>(drawer), Some(&Visibility::Hidden));
    assert_eq!(w.get::<Node>(drawer).unwrap().display, Display::None);

    w.resource_mut::<HudInput>().bio_lens_open = true;
    sync(w);
    assert_eq!(w.get::<Visibility>(drawer), Some(&Visibility::Inherited));
    assert_eq!(w.get::<Node>(drawer).unwrap().display, Display::Flex);
    let retired = w
        .query::<(&BioLensValue, &Text)>()
        .iter(w)
        .find_map(|(v, text)| (v.0 == BioChannel::Ext1Retired).then_some(text.0.as_str()));
    assert_eq!(retired, Some("ret"));
    assert_eq!(w.query::<&BioLensFill>().iter(w).count(), 16);
}

#[test]
fn canonical_name_changes_while_frame_is_paused_and_invalid_targets_never_use_stale_names() {
    let mut canonical = authoritative_world();
    let row = canonical.presentation_snapshot().organisms.remove(0);
    let stable = row.world_entity_id;
    let organism = row.organism_id;
    let original = row.object.label.clone();
    assert_eq!(
        selected_name(None, stable, organism, Some(&row)),
        Some(original.clone())
    );
    canonical.rename_agent(stable, "Étoile 🌙").unwrap();
    assert_eq!(
        selected_name(Some(&canonical), stable, organism, Some(&row)),
        Some("Étoile 🌙".to_owned()),
        "a paused presentation row must not mask a canonical rename"
    );
    assert_eq!(row.object.label, original);
    assert_eq!(
        selected_name(Some(&canonical), stable, OrganismId(2), Some(&row)),
        None,
        "another living organism cannot claim the selected object's name"
    );
    let missing = HeadlessWorld::new(21);
    assert_eq!(
        selected_name(Some(&missing), stable, organism, Some(&row)),
        None,
        "load/removal must not resurrect the old frame name"
    );
    let mut stale = row.clone();
    stale.lifecycle = alife_world::OrganismLifecycle::Dead {
        death_tick: Tick(1),
    };
    assert_eq!(selected_name(None, stable, organism, Some(&stale)), None);
    stale = row;
    stale.object.organism_id = Some(OrganismId(2));
    assert_eq!(selected_name(None, stable, organism, Some(&stale)), None);
}

#[test]
fn strip_corner_buttons_and_shortcut_labels_follow_player_settings() {
    let dir = std::env::temp_dir().join(format!("alife-hud-ps-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (loaded, _) = crate::player_settings::PlayerSettings::load_or_recover(
        &dir.join("player_settings.json"),
        None,
        None,
        None,
        ProductionFrontendProfileId::MinSpecComfort1080p,
    );
    let mut ps = crate::production_voxel_renderer::settings_runtime::PlayerSettingsState {
        path: dir.join("player_settings.json"),
        applied: loaded.clone(),
        draft: loaded,
        hardware_preset: crate::player_settings::GraphicsPreset::High,
        default_profile: ProductionFrontendProfileId::MinSpecComfort1080p,
        launch_profile: ProductionFrontendProfileId::MinSpecComfort1080p,
        recovery_notice: None,
        status_notice: None,
        save_error_notice: None,
        pending_display_revert: None,
        restart_required_pending: false,
        active_input:
            crate::production_voxel_renderer::settings_runtime::ActiveInputKind::KeyboardMouse,
        detected_vendor_style: crate::player_settings::ControllerPromptStyle::Xbox,
        vendor_detected: false,
        monitors: vec![],
        detected_monitors_validated: false,
        dirty_display_apply: false,
        dirty_graphics_apply: false,
        auto_save_elapsed_secs: 0.0,
        record_performance: false,
        dry_run: true,
        adapter_name: None,
        backend_api: None,
        test_rumble_requested: false,
    };
    ps.draft.interface.show_corner_buttons = false;
    ps.draft.kbm.rebind_key(
        crate::player_settings::GameAction::PhotoShutter,
        crate::player_settings::BindingSlotIndex::Primary,
        crate::player_settings::BindableKey::KeyP,
    );

    let mut app = care_dock::tests::layout_app(Vec2::new(1280., 720.));
    app.insert_resource(ps);
    spawn(app.world_mut());
    sync(app.world_mut());

    let w = app.world_mut();
    for (control, node, vis, acc) in w
        .query::<(&Control, &Node, &Visibility, &AccessibilityNode)>()
        .iter(w)
    {
        if matches!(
            control,
            Control::Menu | Control::Photos | Control::Garden | Control::Map
        ) {
            assert_eq!(node.display, Display::None);
            assert_eq!(*vis, Visibility::Hidden);
            assert!(acc.is_hidden());
        }
        if *control == Control::Photos {
            assert!(acc.label().is_some_and(|l| l.contains("P.")));
        }
    }

    w.resource_mut::<crate::production_voxel_renderer::settings_runtime::PlayerSettingsState>()
        .draft
        .interface
        .show_corner_buttons = true;
    sync(w);
    let w = app.world_mut();
    for (control, node, vis, acc) in w
        .query::<(&Control, &Node, &Visibility, &AccessibilityNode)>()
        .iter(w)
    {
        if matches!(
            control,
            Control::Menu | Control::Photos | Control::Garden | Control::Map
        ) {
            assert_eq!(node.display, Display::Flex);
            assert_eq!(*vis, Visibility::Inherited);
            assert!(!acc.is_hidden());
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
