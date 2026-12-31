//! Lobe-to-lobe routing masks and sparse projection policies.

use serde::{Deserialize, Serialize};

use crate::{ContractError, LobeKind, LobeLayout, UpdateCadence};

macro_rules! raw_u8_enum {
    ($name:ident { $($variant:ident = $val:expr),+ $(,)? }) => {
        #[repr(u8)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum $name { $($variant = $val,)+ }
        impl $name {
            pub const fn raw(self) -> u8 { self as u8 }
            pub fn try_from_raw(raw: u8) -> Result<Self, ContractError> {
                match raw { $($val => Ok(Self::$variant),)+ _ => Err(ContractError::PhenotypeCompile) }
            }
        }
    };
}

raw_u8_enum!(ProjectionType {
    FeedForward = 0, Feedback = 1, Recurrent = 2, Modulatory = 3,
    MotorProposal = 4, Homeostatic = 5, LateralInhibition = 6,
});
raw_u8_enum!(ActiveTilePolicy { EssentialReservation = 0, SalienceGated = 1, Decimated = 2, SleepQueued = 3 });
raw_u8_enum!(BiologicalPriority { Essential = 0, High = 1, Normal = 2, NonEssential = 3 });

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RoutingMask {
    pub source_lobe: LobeKind,
    pub target_lobe: LobeKind,
    pub projection_type: ProjectionType,
    pub active_tile_policy: ActiveTilePolicy,
    pub update_cadence: UpdateCadence,
    pub priority: BiologicalPriority,
}

impl RoutingMask {
    pub const fn new(
        source_lobe: LobeKind,
        target_lobe: LobeKind,
        projection_type: ProjectionType,
        active_tile_policy: ActiveTilePolicy,
        update_cadence: UpdateCadence,
        priority: BiologicalPriority,
    ) -> Self {
        Self { source_lobe, target_lobe, projection_type, active_tile_policy, update_cadence, priority }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingMatrix {
    routes: Vec<RoutingMask>,
}

impl RoutingMatrix {
    pub fn canonical_for_layout(layout: &LobeLayout) -> Self {
        let enabled = |lobe| layout.region(lobe).is_some_and(|r| r.enabled);
        Self {
            routes: CANONICAL_ROUTING_MASKS
                .iter()
                .copied()
                .filter(|m| enabled(m.source_lobe) && enabled(m.target_lobe))
                .collect(),
        }
    }
    pub fn masks(&self) -> &[RoutingMask] {
        &self.routes
    }
    pub fn push(&mut self, mask: RoutingMask) {
        self.routes.push(mask);
    }
    pub fn route(&self, source_lobe: LobeKind, target_lobe: LobeKind) -> Option<&RoutingMask> {
        self.routes.iter().find(|m| m.source_lobe == source_lobe && m.target_lobe == target_lobe)
    }
    pub fn iter(&self) -> impl Iterator<Item = &RoutingMask> {
        self.routes.iter()
    }
    pub fn validate_for_layout(&self, layout: &LobeLayout) -> crate::ContractResult<()> {
        for (index, mask) in self.routes.iter().enumerate() {
            bail_if!(
                !layout.region(mask.source_lobe).is_some_and(|r| r.enabled)
                    || !layout.region(mask.target_lobe).is_some_and(|r| r.enabled),
                ContractError::RoutingReferencesDisabledLobe
            );
            bail_if!(
                self.routes[index + 1..].iter().any(|o| {
                    o.source_lobe == mask.source_lobe
                        && o.target_lobe == mask.target_lobe
                        && o.projection_type == mask.projection_type
                }),
                ContractError::RoutingDuplicateMask
            );
        }
        Ok(())
    }
}

macro_rules! mask {
    ($src:ident => $dst:ident, $proj:ident, $tile:ident, $cad:ident, $pri:ident) => {
        RoutingMask::new(
            LobeKind::$src,
            LobeKind::$dst,
            ProjectionType::$proj,
            ActiveTilePolicy::$tile,
            UpdateCadence::$cad,
            BiologicalPriority::$pri,
        )
    };
}

const CANONICAL_ROUTING_MASKS: &[RoutingMask] = &[
    mask!(PerceptualIntegration => TemporalPredictive, FeedForward, EssentialReservation, Hot60Hz, Essential),
    mask!(InteroceptiveMotivational => FlexibleReserve, Homeostatic, EssentialReservation, Hot10To30Hz, Essential),
    mask!(InteroceptiveMotivational => TemporalPredictive, Modulatory, EssentialReservation, Hot10To30Hz, Essential),
    mask!(SocialCommunication => MultimodalAssociation, FeedForward, SalienceGated, Hot10To30Hz, High),
    mask!(MultimodalAssociation => TemporalPredictive, Modulatory, SalienceGated, Hot5To15Hz, Normal),
    mask!(TemporalPredictive => MemoryInterface, FeedForward, SalienceGated, Hot5To15Hz, NonEssential),
    mask!(MemoryInterface => TemporalPredictive, Feedback, SalienceGated, Hot5To15Hz, NonEssential),
    mask!(TemporalPredictive => WorkingContextExecutive, Recurrent, Decimated, Hot15To60Hz, High),
    mask!(WorkingContextExecutive => ActionPlanning, MotorProposal, EssentialReservation, Hot60Hz, Essential),
    mask!(TemporalPredictive => ActionPlanning, MotorProposal, EssentialReservation, Hot60Hz, Essential),
    mask!(ActionPlanning => ActionPlanning, LateralInhibition, EssentialReservation, Hot60Hz, Essential),
    mask!(ActionPlanning => FlexibleReserve, Feedback, EssentialReservation, Hot10To30Hz, Essential),
    mask!(FlexibleReserve => InteroceptiveMotivational, Homeostatic, EssentialReservation, Hot10To30Hz, Essential),
    mask!(FlexibleReserve => TemporalPredictive, Modulatory, EssentialReservation, Hot10To30Hz, Essential),
];
