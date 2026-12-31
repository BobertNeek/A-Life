//! Engine-neutral habitat membership and transfer authority.

use std::collections::{BTreeMap, BTreeSet};

use alife_core::{FoundationId, OrganismId, PolicyBackend, Tick};
use serde::{Deserialize, Serialize};
use HabitatAuthorityError as E;

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct HabitatId(u64);

impl HabitatId {
    pub const DEFAULT_WILD: Self = Self(1);
    pub const fn new(raw: u64) -> Option<Self> {
        if raw == 0 {
            None
        } else {
            Some(Self(raw))
        }
    }
    pub const fn raw(self) -> u64 {
        self.0
    }
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HabitatMode {
    Wild,
    Reserve,
    Managed,
    School,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HabitatOperation {
    Tag,
    Capture,
    Test,
    Reintroduce,
    MembershipControl,
    StructuredEducation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HabitatBreedingKind {
    CreatureChosen,
    Explicit,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Habitat {
    pub id: HabitatId,
    pub label: String,
    pub mode: HabitatMode,
}

impl Habitat {
    pub fn new(id: HabitatId, label: impl Into<String>, mode: HabitatMode) -> Result<Self, HabitatAuthorityError> {
        let habitat = Self { id, label: label.into(), mode };
        habitat.validate()?;
        Ok(habitat)
    }
    fn validate(&self) -> Result<(), HabitatAuthorityError> {
        bail_if!(!self.id.is_valid(), E::InvalidHabitatId(self.id.raw()));
        bail_if!(self.label.trim().is_empty(), E::MalformedHabitat("habitat label is required"));
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HabitatActor {
    Organism(OrganismId),
    Player,
    Teacher,
    WorldAuthority,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HabitatAuthorityKind {
    CreatureChoice,
    ReserveKeeper,
    ManagedController,
    SchoolAdministrator,
    WorldSystem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuarantineProvenance {
    NotRequired,
    RequiredUntil(Tick),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssistanceProvenance {
    Unassisted,
    CaptureTransport,
    StructuredEducation,
    PlayerPossession,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FoundationProvenance {
    Unknown,
    Known(FoundationId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PossessionProvenance {
    NotPossessed,
    Assisted { started_tick: Tick },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SelectionExposureProvenance {
    Unknown,
    Unexposed,
    Exposed { evaluation_id: String, exposure_tick: Tick },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HabitatTransferProvenance {
    pub actor: Option<HabitatActor>,
    pub authority: Option<HabitatAuthorityKind>,
    pub quarantine: Option<QuarantineProvenance>,
    pub assistance: Option<AssistanceProvenance>,
    pub foundation: Option<FoundationProvenance>,
    pub possession: Option<PossessionProvenance>,
    pub selection_exposure: Option<SelectionExposureProvenance>,
}

impl HabitatTransferProvenance {
    fn validate(&self, transfer_tick: Tick) -> Result<(), HabitatAuthorityError> {
        let actor = self.actor.ok_or(E::MissingProvenance("actor"))?;
        self.authority.ok_or(E::MissingProvenance("authority"))?;
        let quarantine = self.quarantine.ok_or(E::MissingProvenance("quarantine"))?;
        let assistance = self.assistance.ok_or(E::MissingProvenance("assistance"))?;
        let foundation = self.foundation.ok_or(E::MissingProvenance("foundation"))?;
        let possession = self.possession.ok_or(E::MissingProvenance("possession"))?;
        let selection_exposure = self.selection_exposure.as_ref().ok_or(E::MissingProvenance("selection_exposure"))?;
        bail_if!(matches!(actor, HabitatActor::Organism(id) if !id.is_valid()), E::MissingProvenance("actor"));
        bail_if!(
            matches!(quarantine, QuarantineProvenance::RequiredUntil(u) if u.raw() <= transfer_tick.raw()),
            E::MalformedProvenance("quarantine release must follow the transfer tick"),
        );
        bail_if!(
            matches!(foundation, FoundationProvenance::Known(id) if id.raw() == 0),
            E::MalformedProvenance("foundation id must be nonzero"),
        );
        bail_if!(
            matches!(possession, PossessionProvenance::Assisted { started_tick } if started_tick.raw() > transfer_tick.raw()),
            E::MalformedProvenance("possession cannot start after the transfer"),
        );
        bail_if!(
            matches!(selection_exposure, SelectionExposureProvenance::Exposed { evaluation_id, exposure_tick } if evaluation_id.trim().is_empty() || exposure_tick.raw() > transfer_tick.raw()),
            E::MalformedProvenance("selection exposure requires an id at or before transfer"),
        );
        bail_if!(
            matches!(assistance, AssistanceProvenance::PlayerPossession)
                != matches!(possession, PossessionProvenance::Assisted { .. }),
            E::MalformedProvenance("possession assistance and possession state must agree"),
        );
        Ok(())
    }
    fn quarantine_until(&self) -> Option<Tick> {
        match self.quarantine {
            Some(QuarantineProvenance::RequiredUntil(until)) => Some(until),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HabitatMembership {
    pub organism_id: OrganismId,
    pub habitat_id: HabitatId,
    pub entered_tick: Tick,
    pub origin_habitat_id: HabitatId,
    pub origin_tick: Tick,
    pub last_transfer_sequence: Option<u64>,
    pub quarantine_until: Option<Tick>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HabitatTransferRecord {
    pub sequence: u64,
    pub organism_id: OrganismId,
    pub prior_habitat_id: HabitatId,
    pub new_habitat_id: HabitatId,
    pub tick: Tick,
    pub provenance: HabitatTransferProvenance,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HabitatTransferRequest {
    pub organism_id: OrganismId,
    pub expected_prior_habitat_id: HabitatId,
    pub new_habitat_id: HabitatId,
    pub tick: Tick,
    pub provenance: HabitatTransferProvenance,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HabitatTagRecord {
    pub sequence: u64,
    pub reserve_id: HabitatId,
    pub organism_id: OrganismId,
    pub tick: Tick,
    pub actor: HabitatActor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HabitatOperationRequest {
    pub habitat_id: HabitatId,
    pub organism_id: OrganismId,
    pub operation: HabitatOperation,
    pub actor: HabitatActor,
    pub tick: Tick,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HabitatPermissionReceipt {
    pub habitat_id: HabitatId,
    pub organism_id: OrganismId,
    pub mode: HabitatMode,
    pub operation: HabitatOperation,
    pub actor: HabitatActor,
    pub tick: Tick,
    pub cognition_policy: PolicyBackend,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HabitatBreedingRequest {
    pub habitat_id: HabitatId,
    pub first_parent: OrganismId,
    pub second_parent: OrganismId,
    pub kind: HabitatBreedingKind,
    pub actor: HabitatActor,
    pub tick: Tick,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HabitatBreedingReceipt {
    pub habitat_id: HabitatId,
    pub first_parent: OrganismId,
    pub second_parent: OrganismId,
    pub mode: HabitatMode,
    pub kind: HabitatBreedingKind,
    pub actor: HabitatActor,
    pub tick: Tick,
    pub cognition_policy: PolicyBackend,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HabitatAuthoritySnapshot {
    pub next_transfer_sequence: u64,
    pub next_tag_sequence: u64,
    pub habitats: Vec<Habitat>,
    pub memberships: Vec<HabitatMembership>,
    pub tags: Vec<HabitatTagRecord>,
    pub transfers: Vec<HabitatTransferRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HabitatAuthority {
    next_transfer_sequence: u64,
    next_tag_sequence: u64,
    habitats: Vec<Habitat>,
    memberships: Vec<HabitatMembership>,
    tags: Vec<HabitatTagRecord>,
    transfers: Vec<HabitatTransferRecord>,
}

impl Default for HabitatAuthority {
    fn default() -> Self {
        Self {
            next_transfer_sequence: 1,
            next_tag_sequence: 1,
            habitats: vec![Habitat { id: HabitatId::DEFAULT_WILD, label: "Wild".into(), mode: HabitatMode::Wild }],
            memberships: Vec::new(),
            tags: Vec::new(),
            transfers: Vec::new(),
        }
    }
}

fn is_keeper_actor(actor: HabitatActor) -> bool {
    matches!(actor, HabitatActor::Player | HabitatActor::WorldAuthority)
}
fn is_educator_actor(actor: HabitatActor) -> bool {
    matches!(actor, HabitatActor::Player | HabitatActor::Teacher | HabitatActor::WorldAuthority)
}

impl HabitatAuthority {
    pub fn new(habitats: Vec<Habitat>) -> Result<Self, HabitatAuthorityError> {
        Self::restore(
            HabitatAuthoritySnapshot {
                next_transfer_sequence: 1,
                next_tag_sequence: 1,
                habitats,
                memberships: Vec::new(),
                tags: Vec::new(),
                transfers: Vec::new(),
            },
            &[],
        )
    }
    pub fn restore(
        mut snapshot: HabitatAuthoritySnapshot,
        known_creatures: &[OrganismId],
    ) -> Result<Self, HabitatAuthorityError> {
        snapshot.habitats.sort_by_key(|h| h.id.raw());
        snapshot.memberships.sort_by_key(|m| m.organism_id.raw());
        let authority = Self {
            next_transfer_sequence: snapshot.next_transfer_sequence,
            next_tag_sequence: snapshot.next_tag_sequence,
            habitats: snapshot.habitats,
            memberships: snapshot.memberships,
            tags: snapshot.tags,
            transfers: snapshot.transfers,
        };
        authority.validate(known_creatures)?;
        Ok(authority)
    }
    slice_getters! {
        habitats: &[Habitat],
        memberships: &[HabitatMembership],
        transfers: &[HabitatTransferRecord],
        tags: &[HabitatTagRecord],
    }
    pub(crate) fn retire_creature(&mut self, organism_id: OrganismId) {
        self.memberships.retain(|row| row.organism_id != organism_id);
        self.tags.retain(|row| row.organism_id != organism_id);
        self.transfers.retain(|row| row.organism_id != organism_id);
    }
    pub(crate) fn is_unassigned_default(&self) -> bool {
        self.habitats.len() == 1
            && self.habitats[0].id == HabitatId::DEFAULT_WILD
            && self.habitats[0].mode == HabitatMode::Wild
            && self.memberships.is_empty()
            && self.tags.is_empty()
            && self.transfers.is_empty()
    }
    pub fn habitat(&self, habitat_id: HabitatId) -> Option<&Habitat> {
        self.habitats.binary_search_by_key(&habitat_id.raw(), |h| h.id.raw()).ok().map(|i| &self.habitats[i])
    }
    pub fn membership(&self, organism_id: OrganismId) -> Option<&HabitatMembership> {
        self.memberships
            .binary_search_by_key(&organism_id.raw(), |m| m.organism_id.raw())
            .ok()
            .map(|i| &self.memberships[i])
    }
    pub fn cognition_policy(&self, habitat_id: HabitatId) -> Result<PolicyBackend, HabitatAuthorityError> {
        self.habitat(habitat_id).ok_or(E::UnknownHabitat(habitat_id))?;
        Ok(PolicyBackend::NeuralClosedLoopGpu)
    }
    pub fn tag_creature(
        &mut self,
        reserve_id: HabitatId,
        organism_id: OrganismId,
        tick: Tick,
        actor: HabitatActor,
    ) -> Result<HabitatTagRecord, HabitatAuthorityError> {
        let reserve = self.habitat(reserve_id).ok_or(E::UnknownHabitat(reserve_id))?;
        bail_if!(
            reserve.mode != HabitatMode::Reserve,
            E::IllegalModeOperation { mode: reserve.mode, operation: HabitatOperation::Tag }
        );
        let membership = self.membership(organism_id).ok_or(E::UnknownCreature(organism_id))?;
        bail_if!(
            tick.raw() < membership.origin_tick.raw(),
            E::StaleTag { sequence: self.next_tag_sequence, organism_id }
        );
        self.validate_actor_known(actor)?;
        bail_if!(!is_keeper_actor(actor), E::InvalidActor { actor, context: "reserve tag" });
        bail_if!(self.is_tagged(reserve_id, organism_id), E::DuplicateTag { organism_id, reserve_id });
        let sequence = self.next_tag_sequence;
        self.next_tag_sequence = sequence.checked_add(1).ok_or(E::MalformedTag("tag sequence exhausted"))?;
        let record = HabitatTagRecord { sequence, reserve_id, organism_id, tick, actor };
        self.tags.push(record.clone());
        Ok(record)
    }
    pub fn authorize_operation(
        &self,
        req: HabitatOperationRequest,
    ) -> Result<HabitatPermissionReceipt, HabitatAuthorityError> {
        use HabitatMode::*;
        use HabitatOperation::*;
        let habitat = self.habitat(req.habitat_id).ok_or(E::UnknownHabitat(req.habitat_id))?;
        let membership = self.membership(req.organism_id).ok_or(E::UnknownCreature(req.organism_id))?;
        self.validate_actor_known(req.actor)?;
        bail_if!(
            req.tick.raw() < membership.entered_tick.raw(),
            E::MalformedOperation("operation tick precedes current membership")
        );
        if matches!(req.operation, Test | StructuredEducation) {
            if let Some(until) = membership.quarantine_until.filter(|u| req.tick.raw() < u.raw()) {
                return Err(E::QuarantinedUntil { organism_id: req.organism_id, until });
            }
        }
        let (actor_ok, ctx) = match habitat.mode {
            Wild => (false, "wild operation"),
            Reserve => (is_keeper_actor(req.actor), "reserve operation"),
            Managed => (
                if req.operation == StructuredEducation {
                    is_educator_actor(req.actor)
                } else {
                    is_keeper_actor(req.actor)
                },
                "managed operation",
            ),
            School => (is_educator_actor(req.actor), "school operation"),
        };
        bail_if!(!actor_ok, E::InvalidActor { actor: req.actor, context: ctx });
        let op_ok = match habitat.mode {
            Wild => false,
            Reserve => matches!(req.operation, Capture | Test | Reintroduce),
            Managed => matches!(req.operation, Test | MembershipControl | StructuredEducation),
            School => matches!(req.operation, MembershipControl | StructuredEducation),
        };
        bail_if!(!op_ok, E::IllegalModeOperation { mode: habitat.mode, operation: req.operation });
        if habitat.mode == Reserve {
            bail_if!(
                !self.is_tagged(req.habitat_id, req.organism_id),
                E::CreatureNotTagged { organism_id: req.organism_id, reserve_id: req.habitat_id }
            );
            bail_if!(
                req.operation != Capture && membership.habitat_id != req.habitat_id,
                E::IllegalModeOperation { mode: habitat.mode, operation: req.operation }
            );
        } else {
            bail_if!(
                req.operation != MembershipControl && membership.habitat_id != req.habitat_id,
                E::IllegalModeOperation { mode: habitat.mode, operation: req.operation }
            );
        }
        Ok(HabitatPermissionReceipt {
            habitat_id: req.habitat_id,
            organism_id: req.organism_id,
            mode: habitat.mode,
            operation: req.operation,
            actor: req.actor,
            tick: req.tick,
            cognition_policy: PolicyBackend::NeuralClosedLoopGpu,
        })
    }
    pub fn authorize_breeding(
        &self,
        req: HabitatBreedingRequest,
    ) -> Result<HabitatBreedingReceipt, HabitatAuthorityError> {
        use HabitatBreedingKind::*;
        use HabitatMode::*;
        bail_if!(
            req.first_parent == req.second_parent,
            E::MalformedOperation("breeding requires two distinct parents")
        );
        let habitat = self.habitat(req.habitat_id).ok_or(E::UnknownHabitat(req.habitat_id))?;
        let first = self.membership(req.first_parent).ok_or(E::UnknownCreature(req.first_parent))?;
        let second = self.membership(req.second_parent).ok_or(E::UnknownCreature(req.second_parent))?;
        self.validate_actor_known(req.actor)?;
        bail_if!(
            first.habitat_id != req.habitat_id
                || second.habitat_id != req.habitat_id
                || req.tick.raw() < first.entered_tick.raw()
                || req.tick.raw() < second.entered_tick.raw(),
            E::IllegalBreeding { mode: habitat.mode, kind: req.kind },
        );
        for m in [first, second] {
            if let Some(until) = m.quarantine_until.filter(|u| req.tick.raw() < u.raw()) {
                return Err(E::QuarantinedUntil { organism_id: m.organism_id, until });
            }
        }
        let allowed = match (habitat.mode, req.kind) {
            (Wild | Reserve, CreatureChosen) => {
                matches!(req.actor, HabitatActor::Organism(id) if id == req.first_parent || id == req.second_parent)
            }
            (Reserve, Explicit) => {
                is_keeper_actor(req.actor)
                    && self.is_tagged(req.habitat_id, req.first_parent)
                    && self.is_tagged(req.habitat_id, req.second_parent)
            }
            (Managed, Explicit) => is_keeper_actor(req.actor),
            _ => false,
        };
        if !allowed {
            if matches!((habitat.mode, req.kind), (Wild | Reserve, CreatureChosen) | (Reserve | Managed, Explicit)) {
                if habitat.mode == Reserve && req.kind == Explicit {
                    for organism_id in [req.first_parent, req.second_parent] {
                        bail_if!(
                            !self.is_tagged(req.habitat_id, organism_id),
                            E::CreatureNotTagged { organism_id, reserve_id: req.habitat_id }
                        );
                    }
                }
                return Err(E::InvalidActor { actor: req.actor, context: "breeding permission" });
            }
            return Err(E::IllegalBreeding { mode: habitat.mode, kind: req.kind });
        }
        Ok(HabitatBreedingReceipt {
            habitat_id: req.habitat_id,
            first_parent: req.first_parent,
            second_parent: req.second_parent,
            mode: habitat.mode,
            kind: req.kind,
            actor: req.actor,
            tick: req.tick,
            cognition_policy: PolicyBackend::NeuralClosedLoopGpu,
        })
    }
    fn is_tagged(&self, reserve_id: HabitatId, organism_id: OrganismId) -> bool {
        self.tags.iter().any(|t| t.reserve_id == reserve_id && t.organism_id == organism_id)
    }
    fn validate_actor_known(&self, actor: HabitatActor) -> Result<(), HabitatAuthorityError> {
        if let HabitatActor::Organism(id) = actor {
            bail_if!(self.membership(id).is_none(), E::UnknownCreature(id));
        }
        Ok(())
    }
    pub fn register_creature(
        &mut self,
        organism_id: OrganismId,
        habitat_id: HabitatId,
        tick: Tick,
    ) -> Result<(), HabitatAuthorityError> {
        bail_if!(!organism_id.is_valid(), E::UnknownCreature(organism_id));
        bail_if!(self.habitat(habitat_id).is_none(), E::UnknownHabitat(habitat_id));
        match self.memberships.binary_search_by_key(&organism_id.raw(), |m| m.organism_id.raw()) {
            Ok(_) => Err(E::DuplicateMembership(organism_id)),
            Err(index) => {
                self.memberships.insert(
                    index,
                    HabitatMembership {
                        organism_id,
                        habitat_id,
                        entered_tick: tick,
                        origin_habitat_id: habitat_id,
                        origin_tick: tick,
                        last_transfer_sequence: None,
                        quarantine_until: None,
                    },
                );
                Ok(())
            }
        }
    }
    pub fn transfer(&mut self, req: HabitatTransferRequest) -> Result<HabitatTransferRecord, HabitatAuthorityError> {
        bail_if!(!req.organism_id.is_valid(), E::UnknownCreature(req.organism_id));
        bail_if!(self.habitat(req.new_habitat_id).is_none(), E::UnknownHabitat(req.new_habitat_id));
        bail_if!(
            req.expected_prior_habitat_id == req.new_habitat_id,
            E::MalformedTransfer("prior and new habitat must differ")
        );
        req.provenance.validate(req.tick)?;
        let idx = self
            .memberships
            .binary_search_by_key(&req.organism_id.raw(), |m| m.organism_id.raw())
            .map_err(|_| E::UnknownCreature(req.organism_id))?;
        let current = self.memberships[idx].habitat_id;
        bail_if!(
            current != req.expected_prior_habitat_id,
            E::StalePriorHabitat {
                organism_id: req.organism_id,
                expected: req.expected_prior_habitat_id,
                actual: current,
            }
        );
        bail_if!(
            req.tick.raw() < self.memberships[idx].entered_tick.raw(),
            E::StaleTransfer { sequence: self.next_transfer_sequence, organism_id: req.organism_id }
        );
        self.validate_transfer_authority(
            req.organism_id,
            req.expected_prior_habitat_id,
            req.new_habitat_id,
            &req.provenance,
        )?;
        let sequence = self.next_transfer_sequence;
        let next_seq = sequence.checked_add(1).ok_or(E::MalformedTransfer("transfer sequence exhausted"))?;
        let record = HabitatTransferRecord {
            sequence,
            organism_id: req.organism_id,
            prior_habitat_id: req.expected_prior_habitat_id,
            new_habitat_id: req.new_habitat_id,
            tick: req.tick,
            provenance: req.provenance,
        };
        self.transfers.push(record.clone());
        self.next_transfer_sequence = next_seq;
        let m = &mut self.memberships[idx];
        m.habitat_id = record.new_habitat_id;
        m.entered_tick = record.tick;
        m.last_transfer_sequence = Some(record.sequence);
        m.quarantine_until = record.provenance.quarantine_until();
        Ok(record)
    }
    fn validate_transfer_authority(
        &self,
        organism_id: OrganismId,
        prior_id: HabitatId,
        new_id: HabitatId,
        provenance: &HabitatTransferProvenance,
    ) -> Result<(), HabitatAuthorityError> {
        use HabitatAuthorityKind::*;
        use HabitatMode::*;
        let prior_mode = self.habitat(prior_id).ok_or(E::UnknownHabitat(prior_id))?.mode;
        let new_mode = self.habitat(new_id).ok_or(E::UnknownHabitat(new_id))?.mode;
        let actor = provenance.actor.ok_or(E::MissingProvenance("actor"))?;
        let authority = provenance.authority.ok_or(E::MissingProvenance("authority"))?;
        self.validate_actor_known(actor)?;
        let (mode_ok, actor_ok, ctx) = match authority {
            CreatureChoice => {
                (prior_mode == Wild && new_mode == Wild, actor == HabitatActor::Organism(organism_id), "wild transfer")
            }
            ReserveKeeper => (prior_mode == Reserve || new_mode == Reserve, is_keeper_actor(actor), "reserve transfer"),
            ManagedController => {
                (prior_mode == Managed || new_mode == Managed, is_keeper_actor(actor), "managed transfer")
            }
            SchoolAdministrator => {
                (prior_mode == School || new_mode == School, is_educator_actor(actor), "school transfer")
            }
            WorldSystem => (true, actor == HabitatActor::WorldAuthority, "world transfer"),
        };
        bail_if!(!mode_ok, E::IllegalTransferAuthority { prior_mode, new_mode, authority });
        bail_if!(!actor_ok, E::InvalidActor { actor, context: ctx });
        if authority == ReserveKeeper {
            let reserve_id = if new_mode == Reserve { new_id } else { prior_id };
            bail_if!(!self.is_tagged(reserve_id, organism_id), E::CreatureNotTagged { organism_id, reserve_id });
        }
        Ok(())
    }
    pub fn validate(&self, known_creatures: &[OrganismId]) -> Result<(), HabitatAuthorityError> {
        bail_if!(self.habitats.is_empty(), E::MalformedHabitat("at least one habitat is required"));
        let mut habitat_ids = BTreeSet::new();
        for h in &self.habitats {
            h.validate()?;
            bail_if!(!habitat_ids.insert(h.id.raw()), E::DuplicateHabitat(h.id));
        }
        let known: BTreeSet<_> = known_creatures.iter().map(|id| id.raw()).collect();
        let mut membership_ids = BTreeSet::new();
        for m in &self.memberships {
            bail_if!(!membership_ids.insert(m.organism_id.raw()), E::DuplicateMembership(m.organism_id));
            bail_if!(
                !m.organism_id.is_valid() || !known.contains(&m.organism_id.raw()),
                E::UnknownCreature(m.organism_id)
            );
            for hid in [m.habitat_id, m.origin_habitat_id] {
                bail_if!(!habitat_ids.contains(&hid.raw()), E::UnknownHabitat(hid));
            }
        }
        for &id in known_creatures {
            bail_if!(!id.is_valid(), E::UnknownCreature(id));
            bail_if!(!membership_ids.contains(&id.raw()), E::MissingMembership(id));
        }
        bail_if!(self.next_tag_sequence == 0, E::MalformedTag("next tag sequence must be nonzero"));
        let (mut tagged, mut prev_tag) = (BTreeSet::new(), 0);
        for tag in &self.tags {
            bail_if!(
                tag.sequence <= prev_tag || tag.sequence >= self.next_tag_sequence,
                E::MalformedTag("tag sequences must increase below the next sequence")
            );
            prev_tag = tag.sequence;
            let reserve = self.habitat(tag.reserve_id).ok_or(E::UnknownHabitat(tag.reserve_id))?;
            bail_if!(
                reserve.mode != HabitatMode::Reserve,
                E::IllegalModeOperation { mode: reserve.mode, operation: HabitatOperation::Tag }
            );
            let m = self.membership(tag.organism_id).ok_or(E::UnknownCreature(tag.organism_id))?;
            self.validate_actor_known(tag.actor)?;
            bail_if!(!is_keeper_actor(tag.actor), E::InvalidActor { actor: tag.actor, context: "reserve tag" });
            bail_if!(
                tag.tick.raw() < m.origin_tick.raw(),
                E::StaleTag { sequence: tag.sequence, organism_id: tag.organism_id }
            );
            bail_if!(
                !tagged.insert((tag.reserve_id.raw(), tag.organism_id.raw())),
                E::DuplicateTag { organism_id: tag.organism_id, reserve_id: tag.reserve_id }
            );
        }
        bail_if!(self.next_transfer_sequence == 0, E::MalformedTransfer("next transfer sequence must be nonzero"));
        let mut chains = BTreeMap::<u64, (HabitatId, Tick, u64, Option<Tick>)>::new();
        let mut prev_xfer = 0;
        for xfer in &self.transfers {
            bail_if!(
                xfer.sequence <= prev_xfer
                    || xfer.sequence >= self.next_transfer_sequence
                    || xfer.prior_habitat_id == xfer.new_habitat_id,
                E::MalformedTransfer("transfer sequences must increase below the next sequence and change habitat"),
            );
            prev_xfer = xfer.sequence;
            bail_if!(!known.contains(&xfer.organism_id.raw()), E::UnknownCreature(xfer.organism_id));
            for hid in [xfer.prior_habitat_id, xfer.new_habitat_id] {
                bail_if!(!habitat_ids.contains(&hid.raw()), E::UnknownHabitat(hid));
            }
            xfer.provenance.validate(xfer.tick)?;
            if let Some(HabitatActor::Organism(actor_id)) = xfer.provenance.actor {
                bail_if!(!known.contains(&actor_id.raw()), E::UnknownCreature(actor_id));
            }
            self.validate_transfer_authority(
                xfer.organism_id,
                xfer.prior_habitat_id,
                xfer.new_habitat_id,
                &xfer.provenance,
            )?;
            let m = self.membership(xfer.organism_id).ok_or(E::UnknownCreature(xfer.organism_id))?;
            let (exp_prior, min_tick) = chains
                .get(&xfer.organism_id.raw())
                .map(|&(h, t, _, _)| (h, t))
                .unwrap_or((m.origin_habitat_id, m.origin_tick));
            bail_if!(
                xfer.prior_habitat_id != exp_prior || xfer.tick.raw() < min_tick.raw(),
                E::StaleTransfer { sequence: xfer.sequence, organism_id: xfer.organism_id }
            );
            chains.insert(
                xfer.organism_id.raw(),
                (xfer.new_habitat_id, xfer.tick, xfer.sequence, xfer.provenance.quarantine_until()),
            );
        }
        for m in &self.memberships {
            match chains.get(&m.organism_id.raw()) {
                Some(&(hid, tick, seq, q)) => bail_if!(
                    (m.habitat_id, m.entered_tick, m.last_transfer_sequence, m.quarantine_until)
                        != (hid, tick, Some(seq), q),
                    E::StaleTransfer { sequence: seq, organism_id: m.organism_id }
                ),
                None => bail_if!(
                    (m.habitat_id, m.entered_tick, m.last_transfer_sequence, m.quarantine_until)
                        != (m.origin_habitat_id, m.origin_tick, None, None),
                    E::MalformedTransfer("untransferred membership must match its origin")
                ),
            }
        }
        Ok(())
    }
    pub fn validate_at_tick(
        &self,
        known_creatures: &[OrganismId],
        world_tick: Tick,
    ) -> Result<(), HabitatAuthorityError> {
        self.validate(known_creatures)?;
        bail_if!(
            self.memberships
                .iter()
                .any(|m| m.origin_tick.raw() > world_tick.raw() || m.entered_tick.raw() > world_tick.raw()),
            E::MalformedTransfer("membership tick cannot exceed the world tick"),
        );
        for tag in &self.tags {
            bail_if!(
                tag.tick.raw() > world_tick.raw(),
                E::StaleTag { sequence: tag.sequence, organism_id: tag.organism_id }
            );
        }
        for xfer in &self.transfers {
            bail_if!(
                xfer.tick.raw() > world_tick.raw(),
                E::StaleTransfer { sequence: xfer.sequence, organism_id: xfer.organism_id }
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HabitatAuthorityError {
    #[error("invalid habitat id {0}")]
    InvalidHabitatId(u64),
    #[error("malformed habitat: {0}")]
    MalformedHabitat(&'static str),
    #[error("duplicate habitat {0:?}")]
    DuplicateHabitat(HabitatId),
    #[error("duplicate membership for {0:?}")]
    DuplicateMembership(OrganismId),
    #[error("duplicate reserve tag for {organism_id:?} in {reserve_id:?}")]
    DuplicateTag { organism_id: OrganismId, reserve_id: HabitatId },
    #[error("missing membership for {0:?}")]
    MissingMembership(OrganismId),
    #[error("unknown habitat {0:?}")]
    UnknownHabitat(HabitatId),
    #[error("unknown creature {0:?}")]
    UnknownCreature(OrganismId),
    #[error("stale prior habitat for {organism_id:?}: expected {expected:?}, actual {actual:?}")]
    StalePriorHabitat { organism_id: OrganismId, expected: HabitatId, actual: HabitatId },
    #[error("stale transfer {sequence} for {organism_id:?}")]
    StaleTransfer { sequence: u64, organism_id: OrganismId },
    #[error("stale reserve tag {sequence} for {organism_id:?}")]
    StaleTag { sequence: u64, organism_id: OrganismId },
    #[error("malformed transfer: {0}")]
    MalformedTransfer(&'static str),
    #[error("missing transfer provenance: {0}")]
    MissingProvenance(&'static str),
    #[error("malformed transfer provenance: {0}")]
    MalformedProvenance(&'static str),
    #[error("malformed reserve tag: {0}")]
    MalformedTag(&'static str),
    #[error("malformed habitat operation: {0}")]
    MalformedOperation(&'static str),
    #[error("{operation:?} is illegal in {mode:?} mode")]
    IllegalModeOperation { mode: HabitatMode, operation: HabitatOperation },
    #[error("{kind:?} breeding is illegal in {mode:?} mode")]
    IllegalBreeding { mode: HabitatMode, kind: HabitatBreedingKind },
    #[error("{organism_id:?} is not tagged by reserve {reserve_id:?}")]
    CreatureNotTagged { organism_id: OrganismId, reserve_id: HabitatId },
    #[error("{organism_id:?} is quarantined until {until:?}")]
    QuarantinedUntil { organism_id: OrganismId, until: Tick },
    #[error("invalid actor {actor:?} for {context}")]
    InvalidActor { actor: HabitatActor, context: &'static str },
    #[error("{authority:?} cannot transfer between {prior_mode:?} and {new_mode:?} habitats")]
    IllegalTransferAuthority { prior_mode: HabitatMode, new_mode: HabitatMode, authority: HabitatAuthorityKind },
}
