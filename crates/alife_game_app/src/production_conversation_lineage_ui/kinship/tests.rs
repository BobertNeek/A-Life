use super::*;

fn member(id: u64, genome: u64, born: u64, parents: &[u64]) -> Member {
    Member {
        id,
        genome,
        born,
        parents: parents.to_vec(),
        founder: parents.is_empty(),
        alive: true,
        name: format!("Individual {id}"),
        brain_tier: "N512",
        promotion: pedigree::PromotionEligibility::Eligible,
    }
}

pub(super) fn family() -> Album {
    Album::new(
        [
            member(1, 101, 0, &[]),
            Member { alive: false, ..member(2, 102, 0, &[]) },
            member(3, 103, 12, &[101, 102]),
            member(4, 104, 13, &[101, 102]),
            member(5, 105, 14, &[101, 102]),
            member(6, 106, 15, &[101, 102]),
            member(7, 107, 6, &[]),
            member(8, 108, 22, &[103, 107]),
        ],
        Some(3),
    )
    .unwrap()
}

#[test]
fn kinship_pedigree_resolution_navigation_promotion_and_chronicle() {
    use pedigree::PromotionEligibility;

    let mut a = family();
    assert_eq!(a.parent(&a.members[&3], 101), Relative::Individual(1));
    assert_eq!(a.parent(&a.members[&3], 102), Relative::Individual(2));
    assert!(!a.members[&2].alive && a.children() == [8]);
    assert_eq!((a.generation_of(1), a.generation_of(3), a.generation_of(8), a.max_generation()), (1, 2, 3, 3));
    a.visit(1);
    assert_eq!(a.children(), [3, 4, 5, 6]);
    a.activate(Control::Later);
    assert_eq!(a.page, 1);
    a.activate(Control::Later);
    assert_eq!(a.page, 1);
    a.visit(6);
    assert_eq!(a.page, 0);
    a.activate(Control::Back);
    assert_eq!(a.focus, 1);
    a.activate(Control::Back);
    assert_eq!(a.focus, 3);

    let mut amb = Album::new(
        [
            member(1, 90, 0, &[]),
            member(2, 90, 0, &[]),
            member(3, 92, 5, &[90, 91]),
            member(4, 91, 6, &[]),
            member(7, 93, 8, &[91, 94]),
        ],
        Some(3),
    )
    .unwrap();
    assert_eq!(amb.parent(&amb.members[&3], 90), Relative::Unresolved(90));
    assert_eq!(amb.parent(&amb.members[&3], 91), Relative::Unresolved(91));
    assert_eq!(amb.parent(&amb.members[&7], 94), Relative::Unresolved(94));
    amb.visit(1);
    assert!(amb.children().is_empty());
    assert!(Album::new([member(1, 42, 0, &[])], Some(99)).is_none() && Album::new([], None).is_none());

    let promo = Album::new(
        [
            Member { brain_tier: "N2048", promotion: PromotionEligibility::Eligible, ..member(10, 210, 0, &[]) },
            Member { brain_tier: "N2048", promotion: PromotionEligibility::Immature, ..member(11, 211, 5, &[210]) },
            Member { alive: false, promotion: PromotionEligibility::NoRetainedCheckpoint, ..member(12, 212, 0, &[]) },
        ],
        Some(10),
    )
    .unwrap();
    assert_eq!((promo.members[&10].brain_tier, promo.members[&10].promotion.label()), ("N2048", "Eligible to promote"));
    assert_eq!(
        (promo.members[&11].brain_tier, promo.members[&11].promotion.label()),
        ("N2048", "Juvenile · adult required")
    );
    assert_eq!(
        (promo.members[&12].brain_tier, promo.members[&12].promotion.label()),
        ("N512", "No retained checkpoint")
    );
    assert_eq!(PromotionEligibility::UnsupportedTier.label(), "Unsupported tier");

    assert_eq!(TraitBand::format_band(TraitBand::from_samples([])), "—");
    let band = TraitBand::from_samples([0.40, 0.50, 0.60]).unwrap();
    assert!((band.mean - 0.50).abs() < 1e-6 && (band.min - 0.40).abs() < 1e-6 && (band.max - 0.60).abs() < 1e-6);
    assert_eq!(TraitBand::format_band(Some(band)), "0.50 (0.40–0.60)");
}

#[test]
fn mouse_visits_keep_the_youngest_child_on_the_parents_page() {
    use alife_world::{StableVoxelObjectRef, VoxelChunkCoord, VoxelTileCoord};
    use bevy::{
        camera::NormalizedRenderTarget,
        picking::{
            backend::HitData,
            events::{Pointer, PointerPress, PointerState},
            hover::{HoverMap, Hovered},
            pointer::{Location, PointerButton, PointerId},
        },
    };

    let tile = VoxelTileCoord::new(0, 0);
    let selected = StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(WorldEntityId(1)),
        chunk: VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    };
    let mut app = App::new();
    app.init_resource::<PointerState>()
        .init_resource::<HoverMap>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .add_message::<PointerPress>()
        .insert_resource(Fvr03ProductionVoxelSelectionResource { hovered: None, selected: Some(selected) })
        .insert_resource(State { album: Album::new(family().members.into_values(), Some(1)), dirty: true, ..default() })
        .add_systems(PreUpdate, ui_kit::update_pointer)
        .add_systems(Update, (input, draw).chain());
    app.update();

    let mut click = |action: Control, expected| {
        let w = app.world_mut();
        let button = w
            .query::<(Entity, &Control)>()
            .iter(w)
            .find_map(|(e, c)| (*c == action).then_some(e))
            .unwrap_or_else(|| panic!("missing album control {action:?}"));
        w.entity_mut(button).insert((Hovered(true), InheritedVisibility::VISIBLE));
        let location =
            Location { target: NormalizedRenderTarget::None { width: 420, height: 320 }, position: Vec2::ZERO };
        w.write_message(PointerPress {
            entity: button,
            pointer: Pointer::new(PointerId::Mouse, location),
            button: PointerButton::Primary,
            hit: HitData::new(Entity::PLACEHOLDER, 0.0, None, None),
            count: 1,
        });
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        app.update();
        app.world_mut().resource_mut::<ButtonInput<MouseButton>>().reset_all();
        app.update();
        let album = app.world().resource::<State>().album.as_ref().unwrap();
        assert_eq!((album.focus, album.page), expected, "{action:?}");
        assert_eq!(app.world().resource::<Fvr03ProductionVoxelSelectionResource>().selected, Some(selected));
    };

    click(Control::Later, (1, 1));
    click(Control::Visit(6), (6, 0));
    click(Control::Back, (1, 1));
    click(Control::Visit(6), (6, 0));
    click(Control::Visit(1), (1, 1));
    click(Control::Visit(6), (6, 0));
    // The other parent is deceased and has not been visited yet.
    click(Control::Visit(2), (2, 1));
    click(Control::Visit(6), (6, 0));
}

#[test]
fn switching_windows_preserves_name_and_discards_background_requests() {
    let mut world = World::new();
    let primary = world.spawn((Window::default(), PrimaryWindow)).id();
    let other = world.spawn(Window::default()).id();
    let field = world.spawn(Control::BreedName).id();
    let cancel = world.spawn(Control::CancelBreed).id();
    world.init_resource::<InputFocus>();
    world.resource_mut::<InputFocus>().set(field, bevy::input_focus::FocusCause::Navigated);
    world.init_resource::<ButtonInput<KeyCode>>();
    world.init_resource::<ButtonInput<MouseButton>>();
    world.init_resource::<Messages<KeyboardInput>>();
    world.init_resource::<Messages<ActionRequest>>();
    world.insert_resource(State { album: Some(family()), promotion_name: Some("Birch".into()), ..default() });

    let type_y = |w: &mut World, window| {
        w.write_message(KeyboardInput {
            key_code: KeyCode::KeyY,
            logical_key: bevy::input::keyboard::Key::Character("y".into()),
            text: Some("y".into()),
            state: ButtonState::Pressed,
            repeat: false,
            window,
        });
    };
    world.get_mut::<Window>(primary).unwrap().focused = false;
    type_y(&mut world, primary);
    world.write_message(ActionRequest(accesskit::ActionRequest {
        action: A11yAction::Click,
        target_tree: accesskit::TreeId::ROOT,
        target_node: accesskit::NodeId(cancel.to_bits()),
        data: None,
    }));
    input(&mut world);
    world.get_mut::<Window>(primary).unwrap().focused = true;
    type_y(&mut world, other);
    input(&mut world);
    assert_eq!(world.resource::<State>().promotion_name.as_deref(), Some("Birch"));
    assert_eq!(world.resource::<State>().album.as_ref().unwrap().focus, 3);
    type_y(&mut world, primary);
    input(&mut world);
    assert_eq!(world.resource::<State>().promotion_name.as_deref(), Some("Birchy"));
}

#[test]
fn opening_menu_play_release_gate_clears_on_idle_update_before_family_shortcut() {
    let mut world = World::new();
    world.init_resource::<menu::MenuState>();
    world.init_resource::<ButtonInput<KeyCode>>();
    world.init_resource::<ButtonInput<MouseButton>>();
    world.init_resource::<Messages<KeyboardInput>>();

    // Open Main via Escape, then clear the key on an idle frame.
    world.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Escape);
    menu::handle_input(&mut world);
    world.resource_mut::<ButtonInput<KeyCode>>().reset_all();
    menu::handle_input(&mut world);
    assert!(menu::is_open(world.resource::<menu::MenuState>()));

    // Enter activates Play (index 0), closing Main behind a release gate.
    world.write_message(KeyboardInput {
        key_code: KeyCode::Enter,
        logical_key: bevy::input::keyboard::Key::Enter,
        state: ButtonState::Pressed,
        text: None,
        repeat: false,
        window: Entity::PLACEHOLDER,
    });
    world.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::Enter);
    menu::handle_input(&mut world);
    world.resource_mut::<ButtonInput<KeyCode>>().reset_all();
    assert!(!menu::is_open(world.resource::<menu::MenuState>()));
    assert!(menu::captures_input_state(world.resource::<menu::MenuState>()));

    // Pressing Y immediately without an idle release frame stays gated.
    world.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyY);
    menu::handle_input(&mut world);
    assert!(menu::captures_input_state(world.resource::<menu::MenuState>()));

    // One idle frame with no keys held clears the release gate so Y can open the album.
    world.resource_mut::<ButtonInput<KeyCode>>().reset_all();
    menu::handle_input(&mut world);
    assert!(!menu::captures_input_state(world.resource::<menu::MenuState>()));
}
