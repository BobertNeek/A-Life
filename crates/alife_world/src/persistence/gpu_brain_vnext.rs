//! Strict portable GPU provenance, throttle replay, and inspection-only records.

use alife_core::{BrainActivityPolicyV1, CanonicalDigestBuilder, ContractError, BRAIN_ATP_Q16_MAX};
use serde::{de::Error as _, Deserialize, Deserializer, Serialize, Serializer};

use super::{GpuBrainAssetRef, PersistenceError};
pub use alife_core::activity::{PortableThrottleCheckpoint, PORTABLE_THROTTLE_CHECKPOINT_SCHEMA_VERSION};

pub const GPU_BACKEND_PROVENANCE_SAVE_SCHEMA_VERSION: u16 = 1;
pub const THROTTLE_REPLAY_SAVE_SCHEMA_VERSION: u16 = 1;

const PORTABLE_PROVENANCE_DOMAIN: &[u8] = b"alife.gpu.backend.portable-compatibility.v1";
const SAME_ADAPTER_DOMAIN: &[u8] = b"alife.gpu.backend.same-adapter.v1";
const THROTTLE_SEQUENCE_DOMAIN: &[u8] = b"alife.gpu.throttle-sequence.v1";

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeuralGpuBackendApi {
    Vulkan = 1,
    Dx12 = 2,
}

impl NeuralGpuBackendApi {
    pub const fn raw(self) -> u16 {
        self as u16
    }
    pub fn try_from_raw(raw: u16) -> alife_core::ContractResult<Self> {
        match raw {
            1 => Ok(Self::Vulkan),
            2 => Ok(Self::Dx12),
            _ => Err(ContractError::NeuralBackendUnavailable),
        }
    }
    pub fn try_from_slug(slug: &str) -> alife_core::ContractResult<Self> {
        match slug {
            "vulkan" => Ok(Self::Vulkan),
            "dx12" => Ok(Self::Dx12),
            _ => Err(ContractError::NeuralBackendUnavailable),
        }
    }
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan",
            Self::Dx12 => "dx12",
        }
    }
}

impl Serialize for NeuralGpuBackendApi {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u16(self.raw())
    }
}
impl<'de> Deserialize<'de> for NeuralGpuBackendApi {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::try_from_raw(u16::deserialize(d)?).map_err(D::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuBackendProvenanceSave {
    pub schema_version: u16,
    pub backend_api_raw: u16,
    pub vendor_id: u32,
    pub device_id: u32,
    pub backend_version_major: u16,
    pub backend_version_minor: u16,
    pub backend_version_patch: u16,
    pub adapter_name_len: u16,
    #[serde(with = "fixed_bytes_128")]
    pub adapter_name_utf8: [u8; 128],
    pub driver_digest: [u64; 4],
    pub required_features_digest: [u64; 4],
    pub required_limits_digest: [u64; 4],
    pub available_features_digest: [u64; 4],
    pub adapter_limits_digest: [u64; 4],
}

impl GpuBackendProvenanceSave {
    pub fn set_adapter_name(&mut self, adapter_name: &str) -> Result<(), PersistenceError> {
        let bytes = adapter_name.as_bytes();
        bail_if!(bytes.len() > self.adapter_name_utf8.len(), invalid_provenance());
        self.adapter_name_utf8.fill(0);
        self.adapter_name_utf8[..bytes.len()].copy_from_slice(bytes);
        self.adapter_name_len = u16::try_from(bytes.len()).map_err(|_| invalid_provenance())?;
        self.validate()
    }
    pub fn adapter_name(&self) -> Result<&str, PersistenceError> {
        self.validate()?;
        std::str::from_utf8(&self.adapter_name_utf8[..usize::from(self.adapter_name_len)])
            .map_err(|_| invalid_provenance())
    }
    pub fn validate(&self) -> Result<(), PersistenceError> {
        let len = usize::from(self.adapter_name_len);
        bail_if!(
            self.schema_version != GPU_BACKEND_PROVENANCE_SAVE_SCHEMA_VERSION
                || NeuralGpuBackendApi::try_from_raw(self.backend_api_raw).is_err()
                || len > self.adapter_name_utf8.len()
                || std::str::from_utf8(&self.adapter_name_utf8[..len]).is_err()
                || self.adapter_name_utf8[len..].iter().any(|&b| b != 0)
                || [
                    self.driver_digest,
                    self.required_features_digest,
                    self.required_limits_digest,
                    self.available_features_digest,
                    self.adapter_limits_digest,
                ]
                .into_iter()
                .any(|d| d == [0; 4]),
            invalid_provenance()
        );
        Ok(())
    }
    pub fn portable_compatibility_digest(&self) -> Result<[u64; 4], PersistenceError> {
        self.validate()?;
        let mut d = CanonicalDigestBuilder::new(PORTABLE_PROVENANCE_DOMAIN);
        d.write_u16s(&[
            self.schema_version,
            self.backend_api_raw,
            self.backend_version_major,
            self.backend_version_minor,
            self.backend_version_patch,
        ]);
        d.write_u64s(&self.required_features_digest);
        d.write_u64s(&self.required_limits_digest);
        Ok(d.finish256())
    }
    pub fn same_adapter_digest(&self) -> Result<[u64; 4], PersistenceError> {
        self.validate()?;
        let mut d = CanonicalDigestBuilder::new(SAME_ADAPTER_DOMAIN);
        d.write_u64s(&self.portable_compatibility_digest()?);
        d.write_u32s(&[self.vendor_id, self.device_id]);
        d.write_u64s(&self.driver_digest);
        d.write_u64s(&self.available_features_digest);
        d.write_u64s(&self.adapter_limits_digest);
        Ok(d.finish256())
    }
    pub fn validate_portable_restore_against(&self, current: &Self) -> Result<(), PersistenceError> {
        bail_if!(
            self.portable_compatibility_digest()? != current.portable_compatibility_digest()?,
            invalid_provenance()
        );
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThrottleReplaySaveState {
    pub schema_version: u16,
    pub policy_version: u16,
    pub next_sequence_cursor: u64,
    pub last_committed_sequence_cursor: Option<u64>,
    pub policy_digest: [u64; 4],
    pub sequence_digest: [u64; 4],
    pub sequence_asset: GpuBrainAssetRef,
    pub last_checkpoint: Option<PortableThrottleCheckpoint>,
    pub next_completed_gpu_time_ns: u64,
    pub brain_atp_q16: u32,
    pub last_world_atp_tick: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThrottleReplaySaveInput {
    pub schema_version: u16,
    pub policy_version: u16,
    pub next_sequence_cursor: u64,
    pub last_committed_sequence_cursor: Option<u64>,
    pub policy_digest: [u64; 4],
    pub next_completed_gpu_time_ns: u64,
    pub brain_atp_q16: u32,
    pub last_world_atp_tick: Option<u64>,
}

impl ThrottleReplaySaveState {
    pub fn try_new(
        input: ThrottleReplaySaveInput,
        sequence_asset: GpuBrainAssetRef,
        last_checkpoint: Option<PortableThrottleCheckpoint>,
    ) -> Result<Self, PersistenceError> {
        let mut value = Self {
            schema_version: input.schema_version,
            policy_version: input.policy_version,
            next_sequence_cursor: input.next_sequence_cursor,
            last_committed_sequence_cursor: input.last_committed_sequence_cursor,
            policy_digest: input.policy_digest,
            sequence_digest: [0; 4],
            sequence_asset,
            last_checkpoint,
            next_completed_gpu_time_ns: input.next_completed_gpu_time_ns,
            brain_atp_q16: input.brain_atp_q16,
            last_world_atp_tick: input.last_world_atp_tick,
        };
        value.sequence_digest = value.recompute_digest()?;
        value.validate()?;
        Ok(value)
    }
    pub fn bootstrap(sequence_asset: GpuBrainAssetRef) -> Result<Self, PersistenceError> {
        let policy = BrainActivityPolicyV1::production_current();
        Self::try_new(
            ThrottleReplaySaveInput {
                schema_version: THROTTLE_REPLAY_SAVE_SCHEMA_VERSION,
                policy_version: policy.policy_version,
                next_sequence_cursor: 1,
                last_committed_sequence_cursor: None,
                policy_digest: policy.policy_digest,
                next_completed_gpu_time_ns: 0,
                brain_atp_q16: BRAIN_ATP_Q16_MAX,
                last_world_atp_tick: None,
            },
            sequence_asset,
            None,
        )
    }
    pub fn validate(&self) -> Result<(), PersistenceError> {
        let policy = BrainActivityPolicyV1::for_version_and_digest(self.policy_version, self.policy_digest)?;
        self.sequence_asset.validate()?;
        let checkpoint_valid = match (&self.last_checkpoint, self.last_committed_sequence_cursor) {
            (None, None) => self.next_sequence_cursor == 1,
            (Some(c), Some(last)) => {
                c.validate().is_ok()
                    && last == c.sequence_cursor
                    && self.next_sequence_cursor == last.checked_add(1).unwrap_or(0)
                    && c.policy_version <= self.policy_version
                    && (c.policy_version < self.policy_version || c.policy_digest == self.policy_digest)
            }
            _ => false,
        };
        bail_if!(
            self.schema_version != THROTTLE_REPLAY_SAVE_SCHEMA_VERSION
                || self.policy_version != policy.policy_version
                || self.policy_digest != policy.policy_digest
                || self.next_sequence_cursor == 0
                || self.brain_atp_q16 > BRAIN_ATP_Q16_MAX
                || (self.last_checkpoint.is_none() && self.next_completed_gpu_time_ns != 0)
                || !checkpoint_valid
                || self.sequence_digest == [0; 4]
                || self.sequence_digest != self.recompute_digest()?,
            activity_sequence_error()
        );
        Ok(())
    }
    fn recompute_digest(&self) -> Result<[u64; 4], PersistenceError> {
        self.sequence_asset.validate()?;
        let mut d = CanonicalDigestBuilder::new(THROTTLE_SEQUENCE_DOMAIN);
        d.write_u16s(&[self.schema_version, self.policy_version]);
        d.write_u64(self.next_sequence_cursor);
        d.write_u8(u8::from(self.last_committed_sequence_cursor.is_some()));
        if let Some(c) = self.last_committed_sequence_cursor {
            d.write_u64(c);
        }
        d.write_u64s(&self.policy_digest);
        d.write_utf8(&self.sequence_asset.asset_id);
        d.write_utf8(&self.sequence_asset.digest.0);
        d.write_u8(u8::from(self.last_checkpoint.is_some()));
        if let Some(c) = &self.last_checkpoint {
            d.write_u64s(&c.portable_digest);
        }
        d.write_u64(self.next_completed_gpu_time_ns);
        d.write_u32(self.brain_atp_q16);
        d.write_u8(u8::from(self.last_world_atp_tick.is_some()));
        if let Some(tick) = self.last_world_atp_tick {
            d.write_u64(tick);
        }
        Ok(d.finish256())
    }
}

fn invalid_provenance() -> PersistenceError {
    PersistenceError::Contract(ContractError::NeuralBackendUnavailable)
}
fn activity_sequence_error() -> PersistenceError {
    PersistenceError::Contract(ContractError::BrainActivitySequenceMismatch)
}

mod fixed_bytes_128 {
    use serde::{de::Error as _, Deserialize, Deserializer, Serializer};
    pub fn serialize<S: Serializer>(bytes: &[u8; 128], s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(bytes)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 128], D::Error> {
        Vec::<u8>::deserialize(d)?.try_into().map_err(|b: Vec<u8>| D::Error::invalid_length(b.len(), &"128 bytes"))
    }
}
