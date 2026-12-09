use alife_core::{FoundationId, OrganismId, Tick};
use alife_world::{
    AssistanceProvenance, FoundationProvenance, Habitat, HabitatActor, HabitatAuthority,
    HabitatAuthorityError, HabitatAuthorityKind, HabitatAuthoritySnapshot, HabitatBreedingKind,
    HabitatBreedingRequest, HabitatId, HabitatMembership, HabitatMode, HabitatTagRecord,
    HabitatTransferProvenance, HabitatTransferRecord, HabitatTransferRequest, PossessionProvenance,
    QuarantineProvenance, SelectionExposureProvenance,
};

fn organism(raw: u64) -> OrganismId {
    OrganismId::new(raw).unwrap()
}

fn habitat(raw: u64) -> HabitatId {
    HabitatId::new(raw).unwrap()
}

fn habitats() -> Vec<Habitat> {
    vec![
        Habitat::new(habitat(1), "Wild North", HabitatMode::Wild).unwrap(),
        Habitat::new(habitat(2), "Oak Reserve", HabitatMode::Reserve).unwrap(),
        Habitat::new(habitat(3), "Managed Meadow", HabitatMode::Managed).unwrap(),
        Habitat::new(habitat(4), "Nursery School", HabitatMode::School).unwrap(),
    ]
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
            evaluation_id: "reserve-entry-v1".to_string(),
            exposure_tick: Tick::new(10),
        }),
    }
}

fn tag_for_reserve(authority: &mut HabitatAuthority, organism_id: OrganismId) {
    authority
        .tag_creature(habitat(2), organism_id, Tick::new(4), HabitatActor::Player)
        .unwrap();
}

#[test]
fn transfers_are_append_only_deterministic_and_preserve_complete_provenance() {
    let mut authority = HabitatAuthority::new(habitats()).unwrap();
    authority
        .register_creature(organism(11), habitat(1), Tick::new(3))
        .unwrap();
    tag_for_reserve(&mut authority, organism(11));
    let provenance = complete_provenance();

    let first = authority
        .transfer(HabitatTransferRequest {
            organism_id: organism(11),
            expected_prior_habitat_id: habitat(1),
            new_habitat_id: habitat(2),
            tick: Tick::new(10),
            provenance: provenance.clone(),
        })
        .unwrap();

    assert_eq!(first.sequence, 1);
    assert_eq!(first.prior_habitat_id, habitat(1));
    assert_eq!(first.new_habitat_id, habitat(2));
    assert_eq!(first.tick, Tick::new(10));
    assert_eq!(first.provenance, provenance);
    assert_eq!(
        authority.membership(organism(11)).unwrap(),
        &HabitatMembership {
            organism_id: organism(11),
            habitat_id: habitat(2),
            entered_tick: Tick::new(10),
            origin_habitat_id: habitat(1),
            origin_tick: Tick::new(3),
            last_transfer_sequence: Some(1),
            quarantine_until: Some(Tick::new(25)),
        }
    );

    let second = authority
        .transfer(HabitatTransferRequest {
            organism_id: organism(11),
            expected_prior_habitat_id: habitat(2),
            new_habitat_id: habitat(3),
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
    assert_eq!(authority.validate(&[organism(11)]), Ok(()));
}

#[test]
fn restore_validation_rejects_duplicate_membership_and_broken_transfer_chains() {
    let base_membership = HabitatMembership {
        organism_id: organism(11),
        habitat_id: habitat(2),
        entered_tick: Tick::new(10),
        origin_habitat_id: habitat(1),
        origin_tick: Tick::new(3),
        last_transfer_sequence: Some(1),
        quarantine_until: Some(Tick::new(25)),
    };
    let transfer = HabitatTransferRecord {
        sequence: 1,
        organism_id: organism(11),
        prior_habitat_id: habitat(1),
        new_habitat_id: habitat(2),
        tick: Tick::new(10),
        provenance: complete_provenance(),
    };

    let duplicate = HabitatAuthoritySnapshot {
        next_transfer_sequence: 2,
        next_tag_sequence: 2,
        habitats: habitats(),
        memberships: vec![base_membership.clone(), base_membership.clone()],
        tags: vec![HabitatTagRecord {
            sequence: 1,
            reserve_id: habitat(2),
            organism_id: organism(11),
            tick: Tick::new(4),
            actor: HabitatActor::Player,
        }],
        transfers: vec![transfer.clone()],
    };
    assert_eq!(
        HabitatAuthority::restore(duplicate, &[organism(11)]),
        Err(HabitatAuthorityError::DuplicateMembership(organism(11)))
    );

    let mut stale = transfer.clone();
    stale.prior_habitat_id = habitat(3);
    let broken_chain = HabitatAuthoritySnapshot {
        next_transfer_sequence: 2,
        next_tag_sequence: 2,
        habitats: habitats(),
        memberships: vec![base_membership],
        tags: vec![HabitatTagRecord {
            sequence: 1,
            reserve_id: habitat(2),
            organism_id: organism(11),
            tick: Tick::new(4),
            actor: HabitatActor::Player,
        }],
        transfers: vec![stale],
    };
    assert_eq!(
        HabitatAuthority::restore(broken_chain, &[organism(11)]),
        Err(HabitatAuthorityError::StaleTransfer {
            sequence: 1,
            organism_id: organism(11),
        })
    );

    let unknown_membership = HabitatAuthoritySnapshot {
        next_transfer_sequence: 1,
        next_tag_sequence: 1,
        habitats: habitats(),
        memberships: vec![HabitatMembership {
            organism_id: organism(99),
            habitat_id: habitat(1),
            entered_tick: Tick::ZERO,
            origin_habitat_id: habitat(1),
            origin_tick: Tick::ZERO,
            last_transfer_sequence: None,
            quarantine_until: None,
        }],
        tags: Vec::new(),
        transfers: Vec::new(),
    };
    assert_eq!(
        HabitatAuthority::restore(unknown_membership, &[organism(11)]),
        Err(HabitatAuthorityError::UnknownCreature(organism(99)))
    );
}

#[test]
fn wild_breeding_is_creature_chosen_and_player_breeding_is_rejected() {
    let mut authority = HabitatAuthority::new(habitats()).unwrap();
    for id in [organism(11), organism(12)] {
        authority
            .register_creature(id, habitat(1), Tick::new(1))
            .unwrap();
    }

    assert!(authority
        .authorize_breeding(HabitatBreedingRequest {
            habitat_id: habitat(1),
            first_parent: organism(11),
            second_parent: organism(12),
            kind: HabitatBreedingKind::CreatureChosen,
            actor: HabitatActor::Organism(organism(11)),
            tick: Tick::new(8),
        })
        .is_ok());
    assert_eq!(
        authority.authorize_breeding(HabitatBreedingRequest {
            habitat_id: habitat(1),
            first_parent: organism(11),
            second_parent: organism(12),
            kind: HabitatBreedingKind::Explicit,
            actor: HabitatActor::Player,
            tick: Tick::new(8),
        }),
        Err(HabitatAuthorityError::IllegalBreeding {
            mode: HabitatMode::Wild,
            kind: HabitatBreedingKind::Explicit,
        })
    );
}
