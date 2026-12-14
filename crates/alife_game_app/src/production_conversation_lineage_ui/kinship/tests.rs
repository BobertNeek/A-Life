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
            Member {
                alive: false,
                ..member(2, 102, 0, &[])
            },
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
fn unambiguous_recorded_genomes_link_parents_and_children_in_birth_order() {
    let mut a = family();
    assert_eq!(a.parent(&a.members[&3], 101), Relative::Individual(1));
    assert_eq!(a.parent(&a.members[&3], 102), Relative::Individual(2));
    assert!(!a.members[&2].alive);
    assert_eq!(a.children(), [8]);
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
}

#[test]
fn missing_future_and_shared_genomes_never_identify_a_parent() {
    let mut a = Album::new(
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
    let child = &a.members[&3];
    assert_eq!(a.parent(child, 90), Relative::Unresolved(90));
    assert_eq!(a.parent(child, 91), Relative::Unresolved(91));
    assert_eq!(a.parent(&a.members[&7], 94), Relative::Unresolved(94));
    a.visit(1);
    assert!(a.children().is_empty());
    assert!(Album::new([member(1, 42, 0, &[])], Some(99)).is_none());
    assert!(Album::new([], None).is_none());
}

#[test]
fn switching_windows_preserves_name_and_discards_background_requests() {
    let mut world = World::new();
    let primary = world.spawn((Window::default(), PrimaryWindow)).id();
    let other = world.spawn(Window::default()).id();
    let field = world.spawn(Control::BreedName).id();
    let cancel = world.spawn(Control::CancelBreed).id();
    world.init_resource::<InputFocus>();
    world.resource_mut::<InputFocus>().set(field);
    world.init_resource::<ButtonInput<KeyCode>>();
    world.init_resource::<ButtonInput<MouseButton>>();
    world.init_resource::<Messages<KeyboardInput>>();
    world.init_resource::<Messages<ActionRequest>>();
    world.insert_resource(State {
        album: Some(family()),
        promotion_name: Some("Birch".into()),
        ..default()
    });
    let type_letter = |world: &mut World, window| {
        world.write_message(KeyboardInput {
            key_code: KeyCode::KeyY,
            logical_key: bevy::input::keyboard::Key::Character("y".into()),
            text: Some("y".into()),
            state: ButtonState::Pressed,
            repeat: false,
            window,
        });
    };
    world.get_mut::<Window>(primary).unwrap().focused = false;
    type_letter(&mut world, primary);
    world.write_message(ActionRequest(accesskit::ActionRequest {
        action: A11yAction::Click,
        target: accesskit::NodeId(cancel.to_bits()),
        data: None,
    }));
    input(&mut world);
    world.get_mut::<Window>(primary).unwrap().focused = true;
    type_letter(&mut world, other);
    input(&mut world);
    assert_eq!(
        world.resource::<State>().promotion_name.as_deref(),
        Some("Birch")
    );
    assert_eq!(world.resource::<State>().album.as_ref().unwrap().focus, 3);
    type_letter(&mut world, primary);
    input(&mut world);
    assert_eq!(
        world.resource::<State>().promotion_name.as_deref(),
        Some("Birchy")
    );
}

#[test]
fn promotion_eligibility_and_tier_badges_distinguish_n512_n2048_and_ineligible_states() {
    use pedigree::PromotionEligibility;

    let mut n2048_adult = member(10, 210, 0, &[]);
    n2048_adult.brain_tier = "N2048";
    n2048_adult.promotion = PromotionEligibility::Eligible;

    let mut n2048_juvenile = member(11, 211, 5, &[210]);
    n2048_juvenile.brain_tier = "N2048";
    n2048_juvenile.promotion = PromotionEligibility::Immature;

    let mut archived_no_ckpt = member(12, 212, 0, &[]);
    archived_no_ckpt.alive = false;
    archived_no_ckpt.brain_tier = "N512";
    archived_no_ckpt.promotion = PromotionEligibility::NoRetainedCheckpoint;

    let album = Album::new([n2048_adult, n2048_juvenile, archived_no_ckpt], Some(10)).unwrap();
    assert_eq!(album.members[&10].brain_tier, "N2048");
    assert_eq!(album.members[&10].promotion.label(), "Eligible to promote");
    assert_eq!(album.members[&11].brain_tier, "N2048");
    assert_eq!(
        album.members[&11].promotion.label(),
        "Juvenile · adult required"
    );
    assert_eq!(album.members[&12].brain_tier, "N512");
    assert_eq!(
        album.members[&12].promotion.label(),
        "No retained checkpoint"
    );
    assert_eq!(
        PromotionEligibility::UnsupportedTier.label(),
        "Unsupported tier"
    );
}

#[test]
fn colony_chronicle_computes_generation_depth_and_honest_trait_bands() {
    let album = family();
    assert_eq!(album.generation_of(1), 1);
    assert_eq!(album.generation_of(3), 2);
    assert_eq!(album.generation_of(8), 3);
    assert_eq!(album.max_generation(), 3);

    assert_eq!(TraitBand::format_band(TraitBand::from_samples([])), "—");
    let band = TraitBand::from_samples([0.40, 0.50, 0.60]).unwrap();
    assert!((band.mean - 0.50).abs() < 1e-6);
    assert!((band.min - 0.40).abs() < 1e-6);
    assert!((band.max - 0.60).abs() < 1e-6);
    assert_eq!(TraitBand::format_band(Some(band)), "0.50 (0.40–0.60)");
}
