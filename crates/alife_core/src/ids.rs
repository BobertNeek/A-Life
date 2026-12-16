//! Stable IDs shared across A-Life.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

macro_rules! define_pod_nonzero_id {
    ($name:ident, $raw:ty $(, $extra:ident)*) => {
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, $($extra,)* Serialize, Deserialize, Pod, Zeroable)]
        pub struct $name(pub $raw);
        impl $name {
            pub const INVALID: Self = Self(0);
            pub const fn new(raw: $raw) -> Option<Self> { if raw == 0 { None } else { Some(Self(raw)) } }
            pub const fn raw(self) -> $raw { self.0 }
            pub const fn is_valid(self) -> bool { self.0 != 0 }
            pub fn validate(self) -> Result<Self, crate::ScaffoldContractError> {
                if self.is_valid() { Ok(self) } else { Err(crate::ScaffoldContractError::InvalidId) }
            }
        }
    };
}

define_pod_nonzero_id!(BrainClassId, u16);
define_pod_nonzero_id!(GenomeId, u64);
define_pod_nonzero_id!(CreatureId, u64);
define_pod_nonzero_id!(OrganismId, u64);
define_pod_nonzero_id!(WorldEntityId, u64);
define_pod_nonzero_id!(LineageId, u64);
define_pod_nonzero_id!(GaussianClusterId, u64);
define_pod_nonzero_id!(ConceptCellId, u64);
define_pod_nonzero_id!(MemoryId, u64);
define_pod_nonzero_id!(TrackedObjectId, u64, PartialOrd, Ord);
define_pod_nonzero_id!(ActionId, u32);
define_pod_nonzero_id!(ExperienceSequenceId, u64);

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Pod, Zeroable)]
pub struct NeuronIndex(pub u32);
impl NeuronIndex {
    pub const fn raw(self) -> u32 {
        self.0
    }
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Pod, Zeroable)]
pub struct LobeIndex(pub u16);
impl LobeIndex {
    pub const fn raw(self) -> u16 {
        self.0
    }
}

impl From<CreatureId> for OrganismId {
    fn from(value: CreatureId) -> Self {
        Self(value.0)
    }
}
impl From<OrganismId> for CreatureId {
    fn from(value: OrganismId) -> Self {
        Self(value.0)
    }
}

pub fn validate_optional_target(
    target: Option<WorldEntityId>,
) -> Result<Option<WorldEntityId>, crate::ScaffoldContractError> {
    target.map(WorldEntityId::validate).transpose()
}
