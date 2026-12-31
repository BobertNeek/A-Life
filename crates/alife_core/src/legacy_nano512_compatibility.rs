//! Projection of the fixed Nano512 foundation.

use std::sync::OnceLock;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    foundation::layout_digest, reject_if, Blake3Digest, BrainCapacityClass, BrainPhenotype, CanonicalDigestBuilder,
    CompiledSynapseKind, ContractError, ContractError::PhenotypeCompile, ContractResult, FoundationAbiBinding,
    FoundationCompatibilityFamilyId, FoundationId, FoundationVersion, FoundationWeightAsset, FoundationWeightAssetRef,
    LanguageCodebookV1, LobeKind, LobeLayout, LobeRegion, PhenotypeHash, SensorProfile,
};

const DESCRIPTOR_DOMAIN: &[u8] = b"alife.foundation.compatibility.nano512.v1";
const SELECTION_DOMAIN: &[u8] = b"alife.foundation.abi-selection.v1";
const RECEIPT_DOMAIN: &[u8] = b"alife.foundation.compatibility.receipt.nano512.v1";
const ENDPOINT_AUDIT_DOMAIN: &[u8] = b"alife.audit.nano512.endpoints.v1";
const GRAPH_WEIGHT_AUDIT_DOMAIN: &[u8] = b"alife.audit.nano512.graph-and-weights.v1";

const EXPECTED_N2048_V1_TO_V2_MIGRATION_RECIPE_DIGEST: [u64; 4] =
    [0x0ed9_76a6_7662_5381, 0x7f63_ccf0_ce75_07df, 0x8a99_0a43_017d_da13, 0x6323_baab_7821_2ea6];

pub const LEGACY_NANO512_V1_COORDINATE_SEED: u64 = 0x4E35_3132_5F00_0001;

const EXPECTED_ENDPOINT_DIGEST: Blake3Digest = Blake3Digest::from_bytes([
    0xd5, 0x65, 0xd5, 0xb4, 0xb4, 0x1f, 0x6f, 0xbc, 0x90, 0x6f, 0x58, 0xdd, 0xab, 0x6e, 0xd6, 0xe3, 0xe6, 0x3d, 0x48,
    0xdb, 0x9f, 0x26, 0xb8, 0x2c, 0x3e, 0xae, 0xa8, 0xca, 0xdf, 0xef, 0xc0, 0xe9,
]);
const EXPECTED_GRAPH_WEIGHT_DIGEST: Blake3Digest = Blake3Digest::from_bytes([
    0x25, 0xde, 0x49, 0xf6, 0xa7, 0xc8, 0xe5, 0xa1, 0xac, 0x02, 0x21, 0xe2, 0x26, 0x69, 0xb0, 0xb5, 0x2f, 0x5a, 0xf5,
    0x67, 0xf6, 0xf1, 0x86, 0x78, 0x38, 0x3a, 0x1e, 0x10, 0xfc, 0x63, 0x54, 0x7c,
]);

macro_rules! raw_id_newtype {
    ($name:ident($ty:ty), $const_name:ident = $val:expr) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub struct $name($ty);
        impl $name {
            pub const $const_name: Self = Self($val);
            pub const fn raw(self) -> $ty {
                self.0
            }
        }
    };
}

raw_id_newtype!(LegacyFoundationAbiId(u64), NANO512_V1 = 0x4C4E_3531_325F_5631);
raw_id_newtype!(ProductionRuntimeAbiId(u32), V2 = 2);
raw_id_newtype!(ProductionRuntimePath(u32), ORDINARY_GPU_ORGANISM_V2 = 1);

/// Wire-visible, mutually exclusive foundation ABI dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "abi_selection", content = "contract")]
pub enum FoundationAbiSelection {
    CanonicalV2(FoundationAbiBinding),
    LegacyNano512CompatibilityV1(LegacyNano512CompatibilityAbiDescriptor),
    MigratedN2048FoundationV1(MigratedN2048FoundationV1Descriptor),
}

impl FoundationAbiSelection {
    pub(crate) fn legacy_nano512(descriptor: LegacyNano512CompatibilityAbiDescriptor) -> Self {
        Self::LegacyNano512CompatibilityV1(descriptor)
    }
    pub(crate) fn migrated_n2048(descriptor: MigratedN2048FoundationV1Descriptor) -> Self {
        Self::MigratedN2048FoundationV1(descriptor)
    }
    pub const fn canonical_v2(&self) -> Option<&FoundationAbiBinding> {
        match self {
            Self::CanonicalV2(binding) => Some(binding),
            Self::LegacyNano512CompatibilityV1(_) | Self::MigratedN2048FoundationV1(_) => None,
        }
    }
    pub const fn legacy_nano512_compatibility_v1(&self) -> Option<&LegacyNano512CompatibilityAbiDescriptor> {
        match self {
            Self::LegacyNano512CompatibilityV1(descriptor) => Some(descriptor),
            Self::CanonicalV2(_) | Self::MigratedN2048FoundationV1(_) => None,
        }
    }
    pub const fn migrated_n2048_foundation_v1(&self) -> Option<&MigratedN2048FoundationV1Descriptor> {
        match self {
            Self::MigratedN2048FoundationV1(descriptor) => Some(descriptor),
            Self::CanonicalV2(_) | Self::LegacyNano512CompatibilityV1(_) => None,
        }
    }
    pub(crate) fn validate_against(
        &self,
        capacity: &BrainCapacityClass,
        sensor_profile: SensorProfile,
    ) -> ContractResult<()> {
        match self {
            Self::CanonicalV2(binding) => binding.validate_against(capacity),
            Self::LegacyNano512CompatibilityV1(descriptor) => {
                descriptor.validate_contract()?;
                if capacity.id() != BrainCapacityClass::N512_ID || descriptor.sensor_profile() != sensor_profile {
                    return Err(PhenotypeCompile);
                }
                Ok(())
            }
            Self::MigratedN2048FoundationV1(descriptor) => {
                descriptor.validate_contract()?;
                if capacity.id() != BrainCapacityClass::N2048_ID || descriptor.sensor_profile() != sensor_profile {
                    return Err(PhenotypeCompile);
                }
                Ok(())
            }
        }
    }
    pub(crate) fn language_codebook(&self) -> LanguageCodebookV1 {
        match self {
            Self::CanonicalV2(binding) => binding.language_codebook().clone(),
            Self::LegacyNano512CompatibilityV1(_) | Self::MigratedN2048FoundationV1(_) => {
                LanguageCodebookV1::canonical()
            }
        }
    }
    pub const fn capacity_class_id(&self) -> crate::BrainClassId {
        match self {
            Self::CanonicalV2(binding) => binding.capacity_class_id(),
            Self::LegacyNano512CompatibilityV1(_) => BrainCapacityClass::N512_ID,
            Self::MigratedN2048FoundationV1(_) => BrainCapacityClass::N2048_ID,
        }
    }
    pub const fn foundation_id(&self) -> Option<FoundationId> {
        match self {
            Self::CanonicalV2(binding) => binding.foundation_id(),
            Self::LegacyNano512CompatibilityV1(descriptor) => Some(descriptor.source_foundation_id),
            Self::MigratedN2048FoundationV1(descriptor) => Some(descriptor.source_foundation_id),
        }
    }
    pub const fn foundation_version(&self) -> Option<FoundationVersion> {
        match self {
            Self::CanonicalV2(binding) => binding.foundation_version(),
            Self::LegacyNano512CompatibilityV1(descriptor) => Some(descriptor.source_foundation_version),
            Self::MigratedN2048FoundationV1(descriptor) => Some(descriptor.source_foundation_version),
        }
    }
    pub const fn compatibility_family_id(&self) -> Option<FoundationCompatibilityFamilyId> {
        match self {
            Self::CanonicalV2(binding) => binding.compatibility_family_id(),
            Self::LegacyNano512CompatibilityV1(descriptor) => Some(descriptor.source_compatibility_family_id),
            Self::MigratedN2048FoundationV1(descriptor) => Some(descriptor.source_compatibility_family_id),
        }
    }
    pub fn foundation_weight_asset(&self) -> Option<FoundationWeightAssetRef> {
        match self {
            Self::CanonicalV2(binding) => binding.foundation_weight_asset(),
            Self::LegacyNano512CompatibilityV1(descriptor) => Some(descriptor.source_weight_asset),
            Self::MigratedN2048FoundationV1(descriptor) => Some(descriptor.source_weight_asset),
        }
    }
    pub fn foundation_payload_digest(&self) -> Option<Blake3Digest> {
        self.foundation_weight_asset().map(|asset| asset.digest())
    }
    pub fn selector_digest(&self) -> [u64; 4] {
        let mut digest = CanonicalDigestBuilder::new(SELECTION_DOMAIN);
        self.write_canonical(&mut digest);
        digest.finish256()
    }
    pub(crate) fn write_canonical(&self, d: &mut CanonicalDigestBuilder) {
        match self {
            Self::CanonicalV2(b) => {
                d.write_u8(1);
                d.write_u16(b.capacity_class_id().raw());
                d.write_u64(b.layout_id().0);
                d.write_blake3_u8s(b.layout_digest());
                if let (Some(id), Some(version), Some(family), Some(asset)) = (
                    b.foundation_id(),
                    b.foundation_version(),
                    b.compatibility_family_id(),
                    b.foundation_weight_asset(),
                ) {
                    d.write_some();
                    d.write_u64(id.raw());
                    d.write_u32(version.raw());
                    d.write_u64(family.raw());
                    d.write_blake3_u8s(asset.digest());
                    d.write_u32(asset.weight_count());
                } else {
                    d.write_none();
                }
            }
            Self::LegacyNano512CompatibilityV1(desc) => {
                d.write_u8(2);
                d.write_u64s(&desc.canonical_digest());
            }
            Self::MigratedN2048FoundationV1(desc) => {
                d.write_u8(3);
                d.write_u64s(&desc.canonical_digest());
            }
        }
    }
}

validated_record! {
    /// Authenticated admission of the immutable pre-v2 N2048 payload into the
    /// current nine-homologue runtime. Source and target ABIs remain distinct.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    pub struct MigratedN2048FoundationV1Descriptor {
        schema_version: u16,
        source_foundation_id: FoundationId,
        source_foundation_version: FoundationVersion,
        source_compatibility_family_id: FoundationCompatibilityFamilyId,
        source_sensor_profile: SensorProfile,
        source_weight_asset: FoundationWeightAssetRef,
        source_layout_digest: Blake3Digest,
        source_route_abi_digest: Blake3Digest,
        source_plasticity_abi_digest: Blake3Digest,
        source_address_map_digest: Blake3Digest,
        runtime_abi_id: ProductionRuntimeAbiId,
        runtime_path: ProductionRuntimePath,
        runtime_layout_digest: Blake3Digest,
        runtime_route_abi_digest: Blake3Digest,
        runtime_plasticity_abi_digest: Blake3Digest,
        runtime_address_map_digest: Blake3Digest,
        migration_recipe_digest: [u64; 4],
        descriptor_digest: [u64; 4],
    } => validate_contract
}

impl MigratedN2048FoundationV1Descriptor {
    pub(crate) fn recognizes_source_asset(
        sensor_profile: SensorProfile,
        asset: &FoundationWeightAsset,
    ) -> ContractResult<bool> {
        asset.validate_self_contained()?;
        let expected = FoundationWeightAsset::builtin_n2048_v1(sensor_profile)?;
        let manifest = asset.manifest();
        let expected_manifest = expected.manifest();
        Ok(manifest.foundation_id() == expected_manifest.foundation_id()
            && manifest.foundation_version() == expected_manifest.foundation_version()
            && manifest.compatibility_family_id() == expected_manifest.compatibility_family_id()
            && manifest.capacity_class_id() == expected_manifest.capacity_class_id()
            && manifest.layout_digest() == expected_manifest.layout_digest()
            && manifest.route_abi_digest() == expected_manifest.route_abi_digest()
            && manifest.plasticity_abi_digest() == expected_manifest.plasticity_abi_digest()
            && manifest.address_map_digest() == expected_manifest.address_map_digest())
    }
    pub(crate) fn for_asset(
        capacity: &BrainCapacityClass,
        sensor_profile: SensorProfile,
        asset: &FoundationWeightAsset,
    ) -> ContractResult<Self> {
        capacity.validate_contract()?;
        asset.validate_self_contained()?;
        let expected = FoundationWeightAsset::builtin_n2048_v1(sensor_profile)?;
        if capacity.id() != BrainCapacityClass::N2048_ID || asset != &expected {
            return Err(PhenotypeCompile);
        }
        let manifest = asset.manifest();
        let runtime_layout = crate::N2048FoundationLayoutV1::lobe_layout();
        bail_if!(
            crate::foundation::n2048_coordinate_migration_recipe_digest()
                != EXPECTED_N2048_V1_TO_V2_MIGRATION_RECIPE_DIGEST,
            PhenotypeCompile
        );
        let mut value = Self {
            schema_version: 1,
            source_foundation_id: manifest.foundation_id(),
            source_foundation_version: manifest.foundation_version(),
            source_compatibility_family_id: manifest.compatibility_family_id(),
            source_sensor_profile: sensor_profile,
            source_weight_asset: asset.asset_ref(),
            source_layout_digest: manifest.layout_digest(),
            source_route_abi_digest: manifest.route_abi_digest(),
            source_plasticity_abi_digest: manifest.plasticity_abi_digest(),
            source_address_map_digest: manifest.address_map_digest(),
            runtime_abi_id: ProductionRuntimeAbiId::V2,
            runtime_path: ProductionRuntimePath::ORDINARY_GPU_ORGANISM_V2,
            runtime_layout_digest: layout_digest(&runtime_layout),
            runtime_route_abi_digest: crate::N2048FoundationLayoutV1::route_abi_digest(),
            runtime_plasticity_abi_digest: crate::N2048FoundationLayoutV1::plasticity_abi_digest(),
            runtime_address_map_digest: canonical_n2048_runtime_address_digest(sensor_profile)?,
            migration_recipe_digest: EXPECTED_N2048_V1_TO_V2_MIGRATION_RECIPE_DIGEST,
            descriptor_digest: [0; 4],
        };
        value.descriptor_digest = value.recompute_digest();
        value.validate_contract()?;
        Ok(value)
    }
    copy_getters! {
        source_weight_asset: FoundationWeightAssetRef,
        runtime_address_map_digest: Blake3Digest,
        migration_recipe_digest: [u64; 4],
    }
    pub const fn sensor_profile(&self) -> SensorProfile {
        self.source_sensor_profile
    }
    pub const fn canonical_digest(&self) -> [u64; 4] {
        self.descriptor_digest
    }
    pub(crate) fn validate_source_asset(&self, asset: &FoundationWeightAsset) -> ContractResult<()> {
        self.validate_contract()?;
        let expected = FoundationWeightAsset::builtin_n2048_v1(self.source_sensor_profile)?;
        if asset != &expected || asset.asset_ref() != self.source_weight_asset {
            return Err(PhenotypeCompile);
        }
        Ok(())
    }
    pub(crate) fn validate_contract(&self) -> ContractResult<()> {
        let expected_asset = FoundationWeightAsset::builtin_n2048_v1(self.source_sensor_profile)?;
        let manifest = expected_asset.manifest();
        let runtime_layout = crate::N2048FoundationLayoutV1::lobe_layout();
        reject_if(
            self.schema_version != 1
                || self.source_foundation_id != FoundationId::N2048_V1
                || self.source_foundation_version != FoundationVersion::V1
                || self.source_compatibility_family_id != FoundationCompatibilityFamilyId::N2048_FOUNDATION
                || self.source_foundation_id != manifest.foundation_id()
                || self.source_foundation_version != manifest.foundation_version()
                || self.source_compatibility_family_id != manifest.compatibility_family_id()
                || self.source_weight_asset != expected_asset.asset_ref()
                || self.source_layout_digest != manifest.layout_digest()
                || self.source_route_abi_digest != manifest.route_abi_digest()
                || self.source_plasticity_abi_digest != manifest.plasticity_abi_digest()
                || self.source_address_map_digest != manifest.address_map_digest()
                || self.runtime_abi_id != ProductionRuntimeAbiId::V2
                || self.runtime_path != ProductionRuntimePath::ORDINARY_GPU_ORGANISM_V2
                || self.runtime_layout_digest != layout_digest(&runtime_layout)
                || self.runtime_route_abi_digest != crate::N2048FoundationLayoutV1::route_abi_digest()
                || self.runtime_plasticity_abi_digest != crate::N2048FoundationLayoutV1::plasticity_abi_digest()
                || self.runtime_address_map_digest
                    != canonical_n2048_runtime_address_digest(self.source_sensor_profile)?
                || self.migration_recipe_digest != EXPECTED_N2048_V1_TO_V2_MIGRATION_RECIPE_DIGEST
                || crate::foundation::n2048_coordinate_migration_recipe_digest()
                    != EXPECTED_N2048_V1_TO_V2_MIGRATION_RECIPE_DIGEST
                || self.descriptor_digest != self.recompute_digest(),
            PhenotypeCompile,
        )
    }
    pub(crate) fn validate_for_phenotype(&self, phenotype: &BrainPhenotype) -> ContractResult<()> {
        self.validate_contract()?;
        reject_if(
            phenotype.brain_class_id() != BrainCapacityClass::N2048_ID
                || phenotype.sensor_profile() != self.source_sensor_profile
                || phenotype.lobe_layout() != &crate::N2048FoundationLayoutV1::lobe_layout()
                || phenotype.route_abi_digest() != crate::N2048FoundationLayoutV1::route_abi_digest()
                || phenotype.plasticity_abi_digest() != crate::N2048FoundationLayoutV1::plasticity_abi_digest()
                || phenotype.persistent_address_map().digest() != self.runtime_address_map_digest
                || phenotype.synapses().len() != self.source_weight_asset.weight_count() as usize
                || phenotype.foundation_abi().migrated_n2048_foundation_v1() != Some(self),
            PhenotypeCompile,
        )
    }
    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(b"alife.foundation.migration.n2048-v1-to-v2.v1");
        d.write_u16(self.schema_version);
        d.write_u64(self.source_foundation_id.raw());
        d.write_u32(self.source_foundation_version.raw());
        d.write_u64(self.source_compatibility_family_id.raw());
        d.write_u16(self.source_sensor_profile.raw());
        d.write_blake3_u8s(self.source_weight_asset.digest());
        d.write_u32(self.source_weight_asset.weight_count());
        for value in [
            self.source_layout_digest,
            self.source_route_abi_digest,
            self.source_plasticity_abi_digest,
            self.source_address_map_digest,
            self.runtime_layout_digest,
            self.runtime_route_abi_digest,
            self.runtime_plasticity_abi_digest,
            self.runtime_address_map_digest,
        ] {
            d.write_blake3_u8s(value);
        }
        d.write_u32s(&[self.runtime_abi_id.raw(), self.runtime_path.raw()]);
        d.write_u64s(&self.migration_recipe_digest);
        d.finish256()
    }
}

fn canonical_n2048_runtime_address_digest(sensor_profile: SensorProfile) -> ContractResult<Blake3Digest> {
    static PRIVILEGED: OnceLock<Option<Blake3Digest>> = OnceLock::new();
    static GROUNDED: OnceLock<Option<Blake3Digest>> = OnceLock::new();
    static TERRAIN_VISION: OnceLock<Option<Blake3Digest>> = OnceLock::new();
    let cache = match sensor_profile {
        SensorProfile::PrivilegedAffordanceV1 => &PRIVILEGED,
        SensorProfile::GroundedObjectSlotsV1 => &GROUNDED,
        SensorProfile::GroundedTerrainVisionV1 => &TERRAIN_VISION,
        SensorProfile::GroundedTerrainObjectPortsV2 | SensorProfile::GroundedTerrainMotionV3 => {
            return Err(ContractError::SensorProfileMismatch);
        }
    };
    cache
        .get_or_init(|| compute_canonical_n2048_runtime_address_digest(sensor_profile).ok())
        .as_ref()
        .copied()
        .ok_or(PhenotypeCompile)
}

fn compute_canonical_n2048_runtime_address_digest(sensor_profile: SensorProfile) -> ContractResult<Blake3Digest> {
    let capacity = BrainCapacityClass::n2048();
    let genome = crate::BrainGenome::scaffold(0x4E32_3034_385F_5632, capacity.id());
    let development = crate::DevelopmentState::new(genome.id, crate::Tick::ZERO, crate::NormalizedScalar::new(1.0)?);
    let inputs = crate::PhenotypeCompilerInputs::try_new(genome, &capacity, development, sensor_profile)?;
    let phenotype = crate::PhenotypeCompiler::compile_validated(&inputs, &capacity)?;
    Ok(phenotype.persistent_address_map().digest())
}

validated_record! {
    /// Separately typed source ABI selected only from exact asset metadata.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    pub struct LegacyNano512CompatibilityAbiDescriptor {
        schema_version: u16,
        source_abi_id: LegacyFoundationAbiId,
        source_foundation_id: FoundationId,
        source_foundation_version: FoundationVersion,
        source_compatibility_family_id: FoundationCompatibilityFamilyId,
        source_sensor_profile: SensorProfile,
        source_weight_asset: FoundationWeightAssetRef,
        source_layout_digest: Blake3Digest,
        source_route_abi_digest: Blake3Digest,
        source_address_map_digest: Blake3Digest,
        runtime_abi_id: ProductionRuntimeAbiId,
        runtime_path: ProductionRuntimePath,
        runtime_layout_digest: Blake3Digest,
        descriptor_digest: [u64; 4],
    } => validate_contract
}

impl LegacyNano512CompatibilityAbiDescriptor {
    pub(crate) fn for_asset(
        capacity: &BrainCapacityClass,
        sensor_profile: SensorProfile,
        asset: &FoundationWeightAsset,
    ) -> ContractResult<Self> {
        capacity.validate_contract()?;
        asset.validate_self_contained()?;
        let expected = FoundationWeightAsset::builtin_nano512_v1(sensor_profile)?;
        bail_if!(capacity.id() != BrainCapacityClass::N512_ID || asset != &expected, PhenotypeCompile);
        let manifest = asset.manifest();
        let mut value = Self {
            schema_version: 1,
            source_abi_id: LegacyFoundationAbiId::NANO512_V1,
            source_foundation_id: manifest.foundation_id(),
            source_foundation_version: manifest.foundation_version(),
            source_compatibility_family_id: manifest.compatibility_family_id(),
            source_sensor_profile: sensor_profile,
            source_weight_asset: asset.asset_ref(),
            source_layout_digest: manifest.layout_digest(),
            source_route_abi_digest: manifest.route_abi_digest(),
            source_address_map_digest: manifest.address_map_digest(),
            runtime_abi_id: ProductionRuntimeAbiId::V2,
            runtime_path: ProductionRuntimePath::ORDINARY_GPU_ORGANISM_V2,
            runtime_layout_digest: layout_digest(&legacy_nano512_runtime_layout()?),
            descriptor_digest: [0; 4],
        };
        value.descriptor_digest = value.recompute_digest();
        value.validate_contract()?;
        Ok(value)
    }
    copy_getters! {
        source_abi_id: LegacyFoundationAbiId,
        source_weight_asset: FoundationWeightAssetRef,
        runtime_abi_id: ProductionRuntimeAbiId,
        runtime_path: ProductionRuntimePath,
    }
    pub const fn canonical_digest(&self) -> [u64; 4] {
        self.descriptor_digest
    }
    pub const fn sensor_profile(&self) -> SensorProfile {
        self.source_sensor_profile
    }
    pub(crate) const fn runtime_layout_digest(&self) -> Blake3Digest {
        self.runtime_layout_digest
    }
    pub(crate) fn validate_contract(&self) -> ContractResult<()> {
        let expected_asset = FoundationWeightAsset::builtin_nano512_v1(self.source_sensor_profile)?;
        let manifest = expected_asset.manifest();
        reject_if(
            self.schema_version != 1
                || self.source_abi_id != LegacyFoundationAbiId::NANO512_V1
                || self.source_foundation_id != FoundationId::N512_V1
                || self.source_foundation_version != FoundationVersion::V1
                || self.source_compatibility_family_id != FoundationCompatibilityFamilyId::N512_FOUNDATION
                || self.source_foundation_id != manifest.foundation_id()
                || self.source_foundation_version != manifest.foundation_version()
                || self.source_compatibility_family_id != manifest.compatibility_family_id()
                || self.source_weight_asset != expected_asset.asset_ref()
                || self.source_layout_digest != manifest.layout_digest()
                || self.source_route_abi_digest != manifest.route_abi_digest()
                || self.source_address_map_digest != manifest.address_map_digest()
                || self.runtime_abi_id != ProductionRuntimeAbiId::V2
                || self.runtime_path != ProductionRuntimePath::ORDINARY_GPU_ORGANISM_V2
                || self.runtime_layout_digest != layout_digest(&legacy_nano512_runtime_layout()?)
                || self.descriptor_digest != self.recompute_digest(),
            PhenotypeCompile,
        )
    }
    pub(crate) fn validate_for_phenotype(&self, phenotype: &BrainPhenotype) -> ContractResult<()> {
        self.validate_contract()?;
        bail_if!(
            phenotype.brain_class_id() != BrainCapacityClass::N512_ID
                || phenotype.sensor_profile() != self.source_sensor_profile
                || phenotype.lobe_layout() != &legacy_nano512_runtime_layout()?
                || phenotype.synapses().len() != self.source_weight_asset.weight_count() as usize
                || phenotype.legacy_foundation_compatibility_abi() != Some(self),
            PhenotypeCompile
        );
        let (endpoint_digest, _) = compatibility_graph_digests(phenotype)?;
        reject_if(endpoint_digest != EXPECTED_ENDPOINT_DIGEST, PhenotypeCompile)
    }
    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(DESCRIPTOR_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u64s(&[self.source_abi_id.raw(), self.source_foundation_id.raw()]);
        d.write_u32(self.source_foundation_version.raw());
        d.write_u64(self.source_compatibility_family_id.raw());
        d.write_u16(self.source_sensor_profile.raw());
        d.write_blake3_u8s(self.source_weight_asset.digest());
        d.write_u32(self.source_weight_asset.weight_count());
        for v in [self.source_layout_digest, self.source_route_abi_digest, self.source_address_map_digest] {
            d.write_blake3_u8s(v);
        }
        d.write_u32s(&[self.runtime_abi_id.raw(), self.runtime_path.raw()]);
        d.write_blake3_u8s(self.runtime_layout_digest);
        d.finish256()
    }
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    pub struct LegacyNano512CompatibilityReceipt {
        schema_version: u16,
        descriptor: LegacyNano512CompatibilityAbiDescriptor,
        runtime_phenotype_hash: PhenotypeHash,
        runtime_route_abi_digest: Blake3Digest,
        runtime_address_map_digest: Blake3Digest,
        endpoint_digest: Blake3Digest,
        graph_weight_digest: Blake3Digest,
        receipt_digest: [u64; 4],
    } => validate_contract
}

impl LegacyNano512CompatibilityReceipt {
    pub(crate) fn new(
        descriptor: &LegacyNano512CompatibilityAbiDescriptor,
        phenotype: &BrainPhenotype,
    ) -> ContractResult<Self> {
        descriptor.validate_for_phenotype(phenotype)?;
        let (endpoint_digest, graph_weight_digest) = compatibility_graph_digests(phenotype)?;
        let mut value = Self {
            schema_version: 1,
            descriptor: descriptor.clone(),
            runtime_phenotype_hash: phenotype.phenotype_hash(),
            runtime_route_abi_digest: phenotype.route_abi_digest(),
            runtime_address_map_digest: phenotype.persistent_address_map().digest(),
            endpoint_digest,
            graph_weight_digest,
            receipt_digest: [0; 4],
        };
        value.receipt_digest = value.recompute_digest();
        value.validate_contract()?;
        Ok(value)
    }
    delegate_getters! {
        descriptor =>
        source_abi_id: LegacyFoundationAbiId,
        runtime_abi_id: ProductionRuntimeAbiId,
        runtime_path: ProductionRuntimePath,
    }
    pub const fn canonical_digest(&self) -> [u64; 4] {
        self.receipt_digest
    }
    pub fn validate_against(&self, phenotype: &BrainPhenotype, asset: &FoundationWeightAsset) -> ContractResult<()> {
        asset.validate_self_contained()?;
        let expected_asset = FoundationWeightAsset::builtin_nano512_v1(self.descriptor.sensor_profile())?;
        let descriptor = phenotype.legacy_foundation_compatibility_abi().ok_or(PhenotypeCompile)?;
        descriptor.validate_for_phenotype(phenotype)?;
        let expected = Self::new(descriptor, phenotype)?;
        if asset != &expected_asset || asset.asset_ref() != self.descriptor.source_weight_asset() || self != &expected {
            return Err(PhenotypeCompile);
        }
        Ok(())
    }
    fn validate_contract(&self) -> ContractResult<()> {
        self.descriptor.validate_contract()?;
        reject_if(
            self.schema_version != 1
                || self.runtime_phenotype_hash == PhenotypeHash::default()
                || self.runtime_route_abi_digest == Blake3Digest::default()
                || self.runtime_address_map_digest == Blake3Digest::default()
                || self.endpoint_digest != EXPECTED_ENDPOINT_DIGEST
                || self.graph_weight_digest != EXPECTED_GRAPH_WEIGHT_DIGEST
                || self.receipt_digest != self.recompute_digest(),
            PhenotypeCompile,
        )
    }
    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(RECEIPT_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u64s(&self.descriptor.canonical_digest());
        d.write_u64s(&self.runtime_phenotype_hash.0);
        for v in [
            self.runtime_route_abi_digest,
            self.runtime_address_map_digest,
            self.endpoint_digest,
            self.graph_weight_digest,
        ] {
            d.write_blake3_u8s(v);
        }
        d.finish256()
    }
}

pub struct LegacyNano512CompatibilityAdmission {
    phenotype: BrainPhenotype,
    compiler_inputs: crate::PhenotypeCompilerInputs,
    receipt: LegacyNano512CompatibilityReceipt,
}

impl LegacyNano512CompatibilityAdmission {
    pub(crate) fn new(
        phenotype: BrainPhenotype,
        compiler_inputs: crate::PhenotypeCompilerInputs,
        receipt: LegacyNano512CompatibilityReceipt,
    ) -> Self {
        Self { phenotype, compiler_inputs, receipt }
    }
    pub fn into_parts(self) -> (BrainPhenotype, LegacyNano512CompatibilityReceipt) {
        (self.phenotype, self.receipt)
    }
    pub fn into_runtime_parts(
        self,
    ) -> (BrainPhenotype, crate::PhenotypeCompilerInputs, LegacyNano512CompatibilityReceipt) {
        (self.phenotype, self.compiler_inputs, self.receipt)
    }
}

pub(crate) fn legacy_nano512_runtime_layout() -> ContractResult<LobeLayout> {
    let mut cursor = 0_u32;
    let regions = [
        (LobeKind::PerceptualIntegration, 64),
        (LobeKind::InteroceptiveMotivational, 32),
        (LobeKind::SocialCommunication, 64),
        (LobeKind::MultimodalAssociation, 64),
        (LobeKind::TemporalPredictive, 112),
        (LobeKind::MemoryInterface, 64),
        (LobeKind::WorkingContextExecutive, 32),
        (LobeKind::ActionPlanning, 64),
        (LobeKind::FlexibleReserve, 16),
    ]
    .into_iter()
    .map(|(kind, len)| {
        let r = LobeRegion::enabled(kind, cursor, len);
        cursor += len;
        r
    })
    .collect();
    let layout = LobeLayout { regions };
    layout.validate_for_neuron_count(512)?;
    Ok(layout)
}

fn compatibility_graph_digests(phenotype: &BrainPhenotype) -> ContractResult<(Blake3Digest, Blake3Digest)> {
    let (mut endpoint, mut graph_weight) = (blake3::Hasher::new(), blake3::Hasher::new());
    endpoint.update(ENDPOINT_AUDIT_DOMAIN);
    graph_weight.update(GRAPH_WEIGHT_AUDIT_DOMAIN);
    for (index, synapse) in phenotype.synapses().iter().enumerate() {
        let index = u32::try_from(index).map_err(|_| PhenotypeCompile)?;
        for digest in [&mut endpoint, &mut graph_weight] {
            digest.update(&index.to_le_bytes());
            digest.update(&synapse.source().to_le_bytes());
            digest.update(&synapse.target().to_le_bytes());
            digest.update(&synapse.route_index().to_le_bytes());
            digest.update(&synapse.kind().kind_raw().to_le_bytes());
            if let CompiledSynapseKind::Decoder(coordinate) = synapse.kind() {
                digest.update(&coordinate.head().raw().to_le_bytes());
                digest.update(&[coordinate.family().raw()]);
                digest.update(&coordinate.input_lane().to_le_bytes());
                digest.update(&coordinate.motor_index().to_le_bytes());
            }
        }
        graph_weight.update(&synapse.genetic_weight().to_bits().to_le_bytes());
    }
    Ok((Blake3Digest::from_hasher(endpoint), Blake3Digest::from_hasher(graph_weight)))
}
