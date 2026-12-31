//! Aligned lobe layouts, independent of runtime allocation.

use serde::{Deserialize, Serialize};

use crate::{ContractError, ContractResult, LobeIndex};

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LobeKind {
    PerceptualIntegration = 1,
    InteroceptiveMotivational = 2,
    MultimodalAssociation = 3,
    TemporalPredictive = 4,
    WorkingContextExecutive = 5,
    MemoryInterface = 6,
    ActionPlanning = 7,
    SocialCommunication = 8,
    FlexibleReserve = 9,
}

impl LobeKind {
    pub const CORE: [LobeKind; 9] = Self::ALL;
    pub const ALL: [LobeKind; 9] = [
        Self::PerceptualIntegration,
        Self::InteroceptiveMotivational,
        Self::MultimodalAssociation,
        Self::TemporalPredictive,
        Self::WorkingContextExecutive,
        Self::MemoryInterface,
        Self::ActionPlanning,
        Self::SocialCommunication,
        Self::FlexibleReserve,
    ];
    pub const fn stable_id(self) -> LobeIndex {
        LobeIndex(self.raw())
    }
    pub const fn raw(self) -> u16 {
        self as u16
    }
    pub fn try_from_raw(raw: u16) -> ContractResult<Self> {
        Self::ALL.get((raw as usize).wrapping_sub(1)).copied().ok_or(ContractError::PhenotypeCompile)
    }
    pub const fn default_update_cadence(self) -> UpdateCadence {
        match self {
            Self::PerceptualIntegration | Self::ActionPlanning => UpdateCadence::Hot60Hz,
            Self::InteroceptiveMotivational => UpdateCadence::Hot10To30Hz,
            Self::MultimodalAssociation
            | Self::TemporalPredictive
            | Self::WorkingContextExecutive
            | Self::SocialCommunication => UpdateCadence::Hot15To60Hz,
            Self::MemoryInterface | Self::FlexibleReserve => UpdateCadence::Hot5To15Hz,
        }
    }
    pub const fn default_plasticity_policy(self) -> PlasticityPolicy {
        match self {
            Self::PerceptualIntegration
            | Self::InteroceptiveMotivational
            | Self::ActionPlanning
            | Self::SocialCommunication => PlasticityPolicy::Modulated,
            Self::MultimodalAssociation | Self::TemporalPredictive | Self::WorkingContextExecutive => {
                PlasticityPolicy::FastOjaHebbian
            }
            Self::MemoryInterface | Self::FlexibleReserve => PlasticityPolicy::DecimatedOjaHebbian,
        }
    }
    pub const fn default_activation_policy(self) -> ActivationPolicy {
        match self {
            Self::PerceptualIntegration | Self::InteroceptiveMotivational | Self::SocialCommunication => {
                ActivationPolicy::InputCoupled
            }
            Self::ActionPlanning => ActivationPolicy::OutputCoupled,
            _ => ActivationPolicy::Recurrent,
        }
    }
    pub const fn default_essentiality(self) -> LobeEssentiality {
        match self {
            Self::PerceptualIntegration | Self::InteroceptiveMotivational | Self::ActionPlanning => {
                LobeEssentiality::Essential
            }
            _ => LobeEssentiality::NonEssential,
        }
    }
    pub const fn default_throttle_priority(self) -> LobeThrottlePriority {
        match self {
            Self::PerceptualIntegration | Self::InteroceptiveMotivational | Self::ActionPlanning => {
                LobeThrottlePriority::Critical
            }
            Self::MultimodalAssociation | Self::TemporalPredictive | Self::WorkingContextExecutive => {
                LobeThrottlePriority::High
            }
            Self::SocialCommunication => LobeThrottlePriority::Medium,
            Self::MemoryInterface => LobeThrottlePriority::Low,
            Self::FlexibleReserve => LobeThrottlePriority::SleepOnly,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UpdateCadence {
    Hot60Hz = 0,
    Hot15To60Hz = 1,
    Hot10To30Hz = 2,
    Hot5To15Hz = 3,
    Hot1To5Hz = 4,
    SleepOrOffline = 5,
    Disabled = 6,
}

impl UpdateCadence {
    pub const fn raw(self) -> u8 {
        self as u8
    }
    pub fn try_from_raw(raw: u8) -> ContractResult<Self> {
        const ALL: [UpdateCadence; 7] = [
            UpdateCadence::Hot60Hz,
            UpdateCadence::Hot15To60Hz,
            UpdateCadence::Hot10To30Hz,
            UpdateCadence::Hot5To15Hz,
            UpdateCadence::Hot1To5Hz,
            UpdateCadence::SleepOrOffline,
            UpdateCadence::Disabled,
        ];
        ALL.get(usize::from(raw)).copied().ok_or(ContractError::PhenotypeCompile)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlasticityPolicy {
    Fixed,
    Modulated,
    FastOjaHebbian,
    DecimatedOjaHebbian,
    SleepConsolidationOnly,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActivationPolicy {
    InputCoupled,
    Recurrent,
    OutputCoupled,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LobeEssentiality {
    Essential,
    NonEssential,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LobeThrottlePriority {
    Critical,
    High,
    Medium,
    Low,
    SleepOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LobeRegion {
    pub id: LobeIndex,
    pub kind: LobeKind,
    pub start: u32,
    pub len: u32,
    pub enabled: bool,
    pub update_cadence: UpdateCadence,
    pub plasticity_policy: PlasticityPolicy,
    pub activation_policy: ActivationPolicy,
    pub essentiality: LobeEssentiality,
    pub throttle_priority: LobeThrottlePriority,
}

impl LobeRegion {
    pub fn enabled(kind: LobeKind, start: u32, len: u32) -> Self {
        Self {
            id: kind.stable_id(),
            kind,
            start,
            len,
            enabled: true,
            update_cadence: kind.default_update_cadence(),
            plasticity_policy: kind.default_plasticity_policy(),
            activation_policy: kind.default_activation_policy(),
            essentiality: kind.default_essentiality(),
            throttle_priority: kind.default_throttle_priority(),
        }
    }
    pub fn disabled(kind: LobeKind, start: u32) -> Self {
        Self {
            id: kind.stable_id(),
            kind,
            start,
            len: 0,
            enabled: false,
            update_cadence: UpdateCadence::Disabled,
            plasticity_policy: PlasticityPolicy::Disabled,
            activation_policy: ActivationPolicy::Disabled,
            essentiality: LobeEssentiality::NonEssential,
            throttle_priority: LobeThrottlePriority::SleepOnly,
        }
    }
    pub const fn end(self) -> u32 {
        self.start + self.len
    }
    pub const fn contains_neuron(self, neuron_index: u32) -> bool {
        self.enabled && self.start <= neuron_index && neuron_index < self.end()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LobeLayout {
    pub regions: Vec<LobeRegion>,
}

impl LobeLayout {
    pub fn reference_for_neuron_count(neuron_count: u32) -> ContractResult<Self> {
        let lengths = founder_floor_share_lengths(neuron_count)?;
        let mut start = 0;
        let regions = LobeKind::CORE
            .into_iter()
            .zip(lengths)
            .map(|(kind, len)| {
                let r = LobeRegion::enabled(kind, start, len);
                start += len;
                r
            })
            .collect();
        let layout = Self { regions };
        layout.validate_for_neuron_count(neuron_count)?;
        Ok(layout)
    }
    pub fn total_neurons(&self) -> u32 {
        self.regions.iter().map(|r| r.len).sum()
    }
    pub fn region(&self, kind: LobeKind) -> Option<&LobeRegion> {
        self.regions.iter().find(|r| r.kind == kind)
    }
    pub fn lobe_by_neuron_index(&self, neuron_index: u32) -> Option<&LobeRegion> {
        self.enabled_regions().find(|r| r.contains_neuron(neuron_index))
    }
    pub fn iter_regions(&self) -> impl Iterator<Item = &LobeRegion> {
        self.regions.iter()
    }
    pub fn enabled_regions(&self) -> impl Iterator<Item = &LobeRegion> {
        self.regions.iter().filter(|r| r.enabled)
    }
    pub fn regions_are_aligned(&self, alignment: u32) -> bool {
        alignment != 0 && self.regions.iter().all(|r| r.start % alignment == 0 && r.len % alignment == 0)
    }
    pub fn validate_for_neuron_count(&self, neuron_count: u32) -> ContractResult<()> {
        let total = self.regions.iter().try_fold(0_u32, |acc, r| acc.checked_add(r.len));
        bail_if!(total != Some(neuron_count), ContractError::LobeTotalMismatch);
        bail_if!(!self.regions_are_aligned(16), ContractError::LobeAlignment);
        let mut cursor = 0;
        for region in self.enabled_regions() {
            let end = region.start.checked_add(region.len).ok_or(ContractError::LobeRangeCoverage)?;
            bail_if!(region.len == 0 || region.start != cursor || end > neuron_count, ContractError::LobeRangeCoverage);
            cursor = end;
        }
        bail_if!(cursor != neuron_count, ContractError::LobeRangeCoverage);
        for kind in LobeKind::ALL {
            bail_if!(self.regions.iter().filter(|r| r.kind == kind).count() != 1, ContractError::LobeRangeCoverage);
        }
        Ok(())
    }
}

fn founder_floor_share_lengths(neuron_count: u32) -> ContractResult<[u32; 9]> {
    bail_if!(neuron_count < 512, ContractError::BrainClassTooSmall);
    bail_if!(!neuron_count.is_multiple_of(16), ContractError::LobeAlignment);
    const FLOORS: [u32; 9] = [64, 32, 64, 48, 48, 32, 48, 32, 32];
    const SHARES: [u32; 9] = [16, 6, 23, 13, 10, 7, 10, 8, 7];
    let remainder_blocks = (neuron_count - FLOORS.iter().sum::<u32>()) / 16;
    let mut lengths = FLOORS;
    let mut assigned_blocks = 0_u32;
    let mut remainders = [(0_u32, 0_usize); 9];
    for index in 0..9 {
        let weighted = u64::from(remainder_blocks) * u64::from(SHARES[index]);
        let blocks = (weighted / 100) as u32;
        lengths[index] += blocks * 16;
        assigned_blocks += blocks;
        remainders[index] = ((weighted % 100) as u32, index);
    }
    remainders.sort_by(|l, r| r.cmp(l));
    for (_, index) in remainders.into_iter().take((remainder_blocks - assigned_blocks) as usize) {
        lengths[index] += 16;
    }
    debug_assert_eq!(lengths.iter().sum::<u32>(), neuron_count);
    Ok(lengths)
}
