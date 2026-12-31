use alife_core::{FoundationId, OrganismId, Tick};
use alife_world::*;

fn org(raw: u64) -> OrganismId {
    OrganismId::new(raw).unwrap()
}
fn hab(raw: u64) -> HabitatId {
    HabitatId::new(raw).unwrap()
}
fn habitats() -> Vec<Habitat> {
    [
        (1, "Wild North", HabitatMode::Wild),
        (2, "Oak Reserve", HabitatMode::Reserve),
        (3, "Managed Meadow", HabitatMode::Managed),
        (4, "Nursery School", HabitatMode::School),
    ]
    .into_iter()
    .map(|(id, name, mode)| Habitat::new(hab(id), name, mode).unwrap())
    .collect()
}
fn complete_provenance() -> HabitatTransferProvenance {
    HabitatTransferProvenance {
        actor: Some(HabitatActor::Player),
        authority: Some(HabitatAuthorityKind::ReserveKeeper),
        quarantine: Some(QuarantineProvenance::RequiredUntil(Tick::new(25))),
        assistance: Some(AssistanceProvenance::CaptureTransport),
        foundation: Some(FoundationProvenance::Known(FoundationId::N2048_V1)),
        possession: Some(PossessionProvenance::NotPossessed),
        selection_exposure: Some(SelectionExposureProvenance::Exposed {
            evaluation_id: "reserve-entry-v1".into(),
            exposure_tick: Tick::new(10),
        }),
    }
}

#[test]
fn transfers_are_append_only_deterministic_and_preserve_complete_provenance() {
    let mut authority = HabitatAuthority::new(habitats()).unwrap();
    authority.register_creature(org(11), hab(1), Tick::new(3)).unwrap();
    authority.tag_creature(hab(2), org(11), Tick::new(4), HabitatActor::Player).unwrap();
    let prov = complete_provenance();
    let first = authority
        .transfer(HabitatTransferRequest {
            organism_id: org(11),
            expected_prior_habitat_id: hab(1),
            new_habitat_id: hab(2),
            tick: Tick::new(10),
            provenance: prov.clone(),
        })
        .unwrap();
    assert_eq!(
        (first.sequence, first.prior_habitat_id, first.new_habitat_id, first.tick, &first.provenance),
        (1, hab(1), hab(2), Tick::new(10), &prov)
    );
    assert_eq!(
        authority.membership(org(11)).unwrap(),
        &HabitatMembership {
            organism_id: org(11),
            habitat_id: hab(2),
            entered_tick: Tick::new(10),
            origin_habitat_id: hab(1),
            origin_tick: Tick::new(3),
            last_transfer_sequence: Some(1),
            quarantine_until: Some(Tick::new(25))
        }
    );
    let second = authority
        .transfer(HabitatTransferRequest {
            organism_id: org(11),
            expected_prior_habitat_id: hab(2),
            new_habitat_id: hab(3),
            tick: Tick::new(12),
            provenance: HabitatTransferProvenance {
                actor: Some(HabitatActor::Player),
                authority: Some(HabitatAuthorityKind::ManagedController),
                quarantine: Some(QuarantineProvenance::NotRequired),
                assistance: Some(AssistanceProvenance::Unassisted),
                foundation: Some(FoundationProvenance::Known(FoundationId::N2048_V1)),
                possession: Some(PossessionProvenance::NotPossessed),
                selection_exposure: Some(SelectionExposureProvenance::Unexposed),
            },
        })
        .unwrap();
    assert_eq!(second.sequence, 2);
    assert_eq!(authority.transfers(), &[first, second]);
    assert_eq!(authority.validate(&[org(11)]), Ok(()));
}

#[test]
fn restore_validation_rejects_duplicate_membership_and_broken_transfer_chains() {
    let mem = HabitatMembership {
        organism_id: org(11),
        habitat_id: hab(2),
        entered_tick: Tick::new(10),
        origin_habitat_id: hab(1),
        origin_tick: Tick::new(3),
        last_transfer_sequence: Some(1),
        quarantine_until: Some(Tick::new(25)),
    };
    let transfer = HabitatTransferRecord {
        sequence: 1,
        organism_id: org(11),
        prior_habitat_id: hab(1),
        new_habitat_id: hab(2),
        tick: Tick::new(10),
        provenance: complete_provenance(),
    };
    let tag = HabitatTagRecord {
        sequence: 1,
        reserve_id: hab(2),
        organism_id: org(11),
        tick: Tick::new(4),
        actor: HabitatActor::Player,
    };
    let base = HabitatAuthoritySnapshot {
        next_transfer_sequence: 2,
        next_tag_sequence: 2,
        habitats: habitats(),
        memberships: vec![mem.clone()],
        tags: vec![tag],
        transfers: vec![transfer.clone()],
    };

    let mut duplicate = base.clone();
    duplicate.memberships.push(mem);
    assert_eq!(
        HabitatAuthority::restore(duplicate, &[org(11)]),
        Err(HabitatAuthorityError::DuplicateMembership(org(11)))
    );

    let mut broken = base;
    broken.transfers[0].prior_habitat_id = hab(3);
    assert_eq!(
        HabitatAuthority::restore(broken, &[org(11)]),
        Err(HabitatAuthorityError::StaleTransfer { sequence: 1, organism_id: org(11) })
    );

    let unknown = HabitatAuthoritySnapshot {
        next_transfer_sequence: 1,
        next_tag_sequence: 1,
        habitats: habitats(),
        memberships: vec![HabitatMembership {
            organism_id: org(99),
            habitat_id: hab(1),
            entered_tick: Tick::ZERO,
            origin_habitat_id: hab(1),
            origin_tick: Tick::ZERO,
            last_transfer_sequence: None,
            quarantine_until: None,
        }],
        tags: Vec::new(),
        transfers: Vec::new(),
    };
    assert_eq!(HabitatAuthority::restore(unknown, &[org(11)]), Err(HabitatAuthorityError::UnknownCreature(org(99))));
}

#[test]
fn wild_breeding_is_creature_chosen_and_player_breeding_is_rejected() {
    let mut authority = HabitatAuthority::new(habitats()).unwrap();
    for id in [org(11), org(12)] {
        authority.register_creature(id, hab(1), Tick::new(1)).unwrap();
    }
    let req = |kind, actor| HabitatBreedingRequest {
        habitat_id: hab(1),
        first_parent: org(11),
        second_parent: org(12),
        kind,
        actor,
        tick: Tick::new(8),
    };
    assert!(authority
        .authorize_breeding(req(HabitatBreedingKind::CreatureChosen, HabitatActor::Organism(org(11))))
        .is_ok());
    assert_eq!(
        authority.authorize_breeding(req(HabitatBreedingKind::Explicit, HabitatActor::Player)),
        Err(HabitatAuthorityError::IllegalBreeding { mode: HabitatMode::Wild, kind: HabitatBreedingKind::Explicit })
    );
}
