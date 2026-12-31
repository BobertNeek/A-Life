//! Explicit Nano512 V1 founder projection over frozen coordinates.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    AlleleSide, Blake3Digest, BrainCapacityClass, BrainClassId, BrainGenome, BrainPhenotype, CanonicalDigestBuilder,
    ChromosomeKind, ContractError::PhenotypeCompile, ContractResult, CreaturePhenotype, DevelopmentState,
    FoundationAbiSelection, FoundationCompatibilityFamilyId, FoundationGeneticIdentity, FoundationId,
    FoundationVersion, FoundationWeightAsset, GeneticLineageProvenance, GenomeId,
    LegacyNano512CompatibilityAbiDescriptor, LineageId, MutationRecord, PhenotypeCompiler, PhenotypeCompilerInputs,
    PhenotypeHash, SensorProfile, Tick, Validate,
};

const N512_PROJECTION_SCHEMA_VERSION: u16 = 1;
const N512_COORDINATE_RECIPE_SEED: u64 = 0x4E35_3132_5F00_0001;
const OVERLAY_DOMAIN: &[u8] = b"alife.phenotype.n512-founder-overlay.v1";
const RUNTIME_DEVELOPMENT_DOMAIN: &[u8] = b"alife.phenotype.n512-runtime-development.v1";
const PROVENANCE_DOMAIN: &[u8] = b"alife.phenotype.n512-genetic-provenance.v1";
const RECEIPT_DOMAIN: &[u8] = b"alife.phenotype.n512-founder-receipt.v1";

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct N512FrozenAbiRecipe {
    schema_version: u16,
    coordinate_genome: BrainGenome,
    coordinate_development_state: DevelopmentState,
    foundation_abi: FoundationAbiSelection,
    layout_digest: Blake3Digest,
    address_map_digest: Blake3Digest,
    decoder_digest: [u64; 4],
    route_abi_digest: Blake3Digest,
    plasticity_abi_digest: Blake3Digest,
}

impl N512FrozenAbiRecipe {
    fn from_compiled(
        coordinate_genome: BrainGenome,
        coordinate_development_state: DevelopmentState,
        compiled: &BrainPhenotype,
    ) -> Self {
        let foundation_abi = compiled.foundation_abi().clone();
        let descriptor = foundation_abi
            .legacy_nano512_compatibility_v1()
            .expect("Nano512 founder projection requires the explicit legacy ABI");
        let layout_digest = descriptor.runtime_layout_digest();
        Self {
            schema_version: N512_PROJECTION_SCHEMA_VERSION,
            coordinate_genome,
            coordinate_development_state,
            foundation_abi,
            layout_digest,
            address_map_digest: compiled.persistent_address_map().digest(),
            decoder_digest: compiled.candidate_decoder().canonical_digest(),
            route_abi_digest: compiled.route_abi_digest(),
            plasticity_abi_digest: compiled.plasticity_abi_digest(),
        }
    }
    copy_getters! {
        schema_version: u16, layout_digest: Blake3Digest, address_map_digest: Blake3Digest,
        decoder_digest: [u64; 4], route_abi_digest: Blake3Digest, plasticity_abi_digest: Blake3Digest,
    }
    ref_getters! {
        foundation_abi: &FoundationAbiSelection, coordinate_genome: &BrainGenome,
        coordinate_development_state: &DevelopmentState,
    }
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    pub struct N512FounderProjectionReceipt {
        schema_version: u16,
        source_genome_id: GenomeId,
        lineage_id: LineageId,
        source_inputs_digest: [u64; 4],
        foundation_id: FoundationId,
        foundation_version: FoundationVersion,
        compatibility_family_id: FoundationCompatibilityFamilyId,
        capacity_class_id: BrainClassId,
        sensor_profile: SensorProfile,
        foundation_asset_digest: Blake3Digest,
        coordinate_layout_digest: Blake3Digest,
        coordinate_address_map_digest: Blake3Digest,
        coordinate_decoder_digest: [u64; 4],
        coordinate_route_abi_digest: Blake3Digest,
        coordinate_plasticity_abi_digest: Blake3Digest,
        runtime_development_digest: [u64; 4],
        genetic_provenance_digest: [u64; 4],
        overlay_seed: u64,
        phenotype_hash: PhenotypeHash,
        digest: [u64; 4],
    } => validate
}

impl N512FounderProjectionReceipt {
    #[expect(
        clippy::too_many_arguments,
        reason = "projection receipt binds independently validated genetic and frozen ABI identities"
    )]
    fn new(
        source_genome_id: GenomeId,
        lineage_id: LineageId,
        source_inputs_digest: [u64; 4],
        foundation: FoundationGeneticIdentity,
        sensor_profile: SensorProfile,
        foundation_asset_digest: Blake3Digest,
        frozen_abi: &N512FrozenAbiRecipe,
        runtime_development_digest: [u64; 4],
        genetic_provenance_digest: [u64; 4],
        overlay_seed: u64,
        phenotype_hash: PhenotypeHash,
    ) -> ContractResult<Self> {
        bail_if!(foundation != expected_foundation(), PhenotypeCompile);
        let mut value = Self {
            schema_version: N512_PROJECTION_SCHEMA_VERSION,
            source_genome_id,
            lineage_id,
            source_inputs_digest,
            foundation_id: FoundationId::N512_V1,
            foundation_version: FoundationVersion::V1,
            compatibility_family_id: FoundationCompatibilityFamilyId::N512_FOUNDATION,
            capacity_class_id: foundation.brain_class_id,
            sensor_profile,
            foundation_asset_digest,
            coordinate_layout_digest: frozen_abi.layout_digest,
            coordinate_address_map_digest: frozen_abi.address_map_digest,
            coordinate_decoder_digest: frozen_abi.decoder_digest,
            coordinate_route_abi_digest: frozen_abi.route_abi_digest,
            coordinate_plasticity_abi_digest: frozen_abi.plasticity_abi_digest,
            runtime_development_digest,
            genetic_provenance_digest,
            overlay_seed,
            phenotype_hash,
            digest: [0; 4],
        };
        value.digest = value.recompute_digest();
        value.validate()?;
        Ok(value)
    }
    copy_getters! {
        schema_version: u16,
        source_genome_id: GenomeId,
        lineage_id: LineageId,
        source_inputs_digest: [u64; 4],
        foundation_id: FoundationId,
        foundation_version: FoundationVersion,
        compatibility_family_id: FoundationCompatibilityFamilyId,
        capacity_class_id: BrainClassId,
        sensor_profile: SensorProfile,
        foundation_asset_digest: Blake3Digest,
        overlay_seed: u64,
        runtime_development_digest: [u64; 4],
        genetic_provenance_digest: [u64; 4],
        phenotype_hash: PhenotypeHash,
        digest: [u64; 4],
    }
    pub fn validate(&self) -> ContractResult<()> {
        let foundation =
            FoundationWeightAsset::builtin_nano512_v1(self.sensor_profile).map_err(|_| PhenotypeCompile)?;
        let frozen_abi = canonical_frozen_abi(self.sensor_profile)?;
        crate::reject_if(
            self.schema_version != N512_PROJECTION_SCHEMA_VERSION
                || self.source_genome_id.0 == 0
                || self.lineage_id.0 == 0
                || self.foundation_id != FoundationId::N512_V1
                || self.foundation_version != FoundationVersion::V1
                || self.compatibility_family_id != FoundationCompatibilityFamilyId::N512_FOUNDATION
                || self.capacity_class_id != BrainCapacityClass::N512_ID
                || self.overlay_seed == 0
                || self.foundation_asset_digest.bytes() == &[0; 32]
                || self.foundation_asset_digest != foundation.digest()
                || self.coordinate_layout_digest != frozen_abi.layout_digest
                || self.coordinate_address_map_digest != frozen_abi.address_map_digest
                || self.coordinate_decoder_digest != frozen_abi.decoder_digest
                || self.coordinate_route_abi_digest != frozen_abi.route_abi_digest
                || self.coordinate_plasticity_abi_digest != frozen_abi.plasticity_abi_digest
                || self.digest != self.recompute_digest(),
            PhenotypeCompile,
        )
    }
    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(RECEIPT_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u64s(&[self.source_genome_id.0, self.lineage_id.0]);
        d.write_u64s(&self.source_inputs_digest);
        d.write_u64(self.foundation_id.raw());
        d.write_u32(self.foundation_version.raw());
        d.write_u64(self.compatibility_family_id.raw());
        d.write_u16s(&[self.capacity_class_id.raw(), self.sensor_profile.raw()]);
        for b in [self.foundation_asset_digest, self.coordinate_layout_digest, self.coordinate_address_map_digest] {
            d.write_bytes(b.bytes());
        }
        d.write_u64s(&self.coordinate_decoder_digest);
        for b in [self.coordinate_route_abi_digest, self.coordinate_plasticity_abi_digest] {
            d.write_bytes(b.bytes());
        }
        d.write_u64s(&self.runtime_development_digest);
        d.write_u64s(&self.genetic_provenance_digest);
        d.write_u64(self.overlay_seed);
        d.write_u64s(&self.phenotype_hash.0);
        d.finish256()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct N512FounderFoundationProjection {
    source_brain_genome: BrainGenome,
    source_genome_id: GenomeId,
    lineage_id: LineageId,
    foundation: FoundationGeneticIdentity,
    genetic_provenance: GeneticLineageProvenance,
    runtime_development_state: DevelopmentState,
    frozen_abi: N512FrozenAbiRecipe,
    overlay_seed: u64,
    receipt: N512FounderProjectionReceipt,
    compiled_phenotype: BrainPhenotype,
}

impl N512FounderFoundationProjection {
    pub fn compile(
        phenotype: &CreaturePhenotype,
        sensor_profile: SensorProfile,
        foundation: &FoundationWeightAsset,
    ) -> ContractResult<Self> {
        let capacity = BrainCapacityClass::n512();
        validate_source(phenotype, &capacity)?;
        let foundation = canonical_builtin_foundation(sensor_profile, foundation)?;
        let foundation_descriptor =
            LegacyNano512CompatibilityAbiDescriptor::for_asset(&capacity, sensor_profile, &foundation)?;
        let foundation_abi = FoundationAbiSelection::legacy_nano512(foundation_descriptor.clone());
        let runtime_development_state = phenotype.development_state_at(Tick::ZERO)?;
        let material = projection_material(
            &phenotype.brain_genome,
            phenotype.source_genome_id,
            phenotype.lineage_id,
            phenotype.foundation,
            &phenotype.genetic_provenance,
            &runtime_development_state,
            &capacity,
            sensor_profile,
            &foundation_abi,
        )?;
        let coordinate_genome = BrainGenome::scaffold(N512_COORDINATE_RECIPE_SEED, capacity.id());
        let coordinate_development_state =
            DevelopmentState::new(coordinate_genome.id, Tick::ZERO, crate::NormalizedScalar::new(1.0)?);
        let compiler_inputs = PhenotypeCompilerInputs::try_new_with_nano512_founder_overlay(
            coordinate_genome.clone(),
            &capacity,
            coordinate_development_state.clone(),
            sensor_profile,
            foundation_descriptor.clone(),
            material.overlay_seed,
        )?;
        let compiled_phenotype = PhenotypeCompiler::compile_validated(&compiler_inputs, &capacity)?;
        foundation_descriptor.validate_for_phenotype(&compiled_phenotype)?;
        let frozen_abi =
            N512FrozenAbiRecipe::from_compiled(coordinate_genome, coordinate_development_state, &compiled_phenotype);
        let receipt = N512FounderProjectionReceipt::new(
            phenotype.source_genome_id,
            phenotype.lineage_id,
            material.source_inputs_digest,
            phenotype.foundation,
            sensor_profile,
            foundation.digest(),
            &frozen_abi,
            material.runtime_development_digest,
            material.genetic_provenance_digest,
            material.overlay_seed,
            compiled_phenotype.phenotype_hash(),
        )?;
        let projection = Self {
            source_brain_genome: phenotype.brain_genome.clone(),
            source_genome_id: phenotype.source_genome_id,
            lineage_id: phenotype.lineage_id,
            foundation: phenotype.foundation,
            genetic_provenance: phenotype.genetic_provenance.clone(),
            runtime_development_state,
            frozen_abi,
            overlay_seed: material.overlay_seed,
            receipt,
            compiled_phenotype,
        };
        projection.validate()?;
        Ok(projection)
    }
    pub fn validate(&self) -> ContractResult<()> {
        let capacity = BrainCapacityClass::n512();
        self.source_brain_genome.validate_contract()?;
        bail_if!(
            self.source_genome_id != self.source_brain_genome.id
                || self.source_brain_genome.brain_class_id != capacity.id()
                || self.source_brain_genome.lineage_id != Some(self.lineage_id)
                || self.foundation != expected_foundation()
                || self.runtime_development_state.genome_id != self.source_brain_genome.id
                || self.compiled_phenotype.brain_class_id() != capacity.id()
                || self.compiled_phenotype.sensor_profile() != self.receipt.sensor_profile()
                || self.overlay_seed != self.receipt.overlay_seed()
                || self.compiled_phenotype.phenotype_hash() != self.receipt.phenotype_hash()
                || self.compiled_phenotype.foundation_abi() != self.frozen_abi.foundation_abi(),
            PhenotypeCompile
        );
        self.foundation.validate_contract()?;
        self.runtime_development_state.validate_contract()?;
        self.frozen_abi.validate_against(&capacity, &self.compiled_phenotype)?;
        self.receipt.validate()?;
        let compiler_inputs = self.compiler_inputs()?;
        if PhenotypeCompiler::compile_validated(&compiler_inputs, &capacity)? != self.compiled_phenotype {
            return Err(PhenotypeCompile);
        }
        bail_if!(
            self.receipt.source_genome_id() != self.source_genome_id
                || self.receipt.lineage_id() != self.lineage_id
                || self.receipt.capacity_class_id() != capacity.id()
                || self.receipt.foundation_id() != FoundationId::N512_V1
                || self.receipt.foundation_version() != FoundationVersion::V1
                || self.receipt.compatibility_family_id() != FoundationCompatibilityFamilyId::N512_FOUNDATION
                || self.receipt.foundation_asset_digest()
                    != self.frozen_abi.foundation_abi().foundation_payload_digest().ok_or(PhenotypeCompile)?,
            PhenotypeCompile
        );
        let material = projection_material(
            &self.source_brain_genome,
            self.source_genome_id,
            self.lineage_id,
            self.foundation,
            &self.genetic_provenance,
            &self.runtime_development_state,
            &capacity,
            self.receipt.sensor_profile(),
            self.frozen_abi.foundation_abi(),
        )?;
        crate::reject_if(
            material.source_inputs_digest != self.receipt.source_inputs_digest()
                || material.overlay_seed != self.overlay_seed
                || material.runtime_development_digest != self.receipt.runtime_development_digest()
                || material.genetic_provenance_digest != self.receipt.genetic_provenance_digest(),
            PhenotypeCompile,
        )
    }
    copy_getters! { source_genome_id: GenomeId, lineage_id: LineageId, overlay_seed: u64 }
    ref_getters! {
        foundation: &FoundationGeneticIdentity, source_brain_genome: &BrainGenome,
        genetic_provenance: &GeneticLineageProvenance, runtime_development_state: &DevelopmentState,
        frozen_abi: &N512FrozenAbiRecipe, receipt: &N512FounderProjectionReceipt, compiled_phenotype: &BrainPhenotype,
    }
    delegate_getters! { receipt => sensor_profile: SensorProfile, foundation_asset_digest: Blake3Digest }
    pub fn compiler_inputs(&self) -> ContractResult<PhenotypeCompilerInputs> {
        let descriptor = self.frozen_abi.foundation_abi().legacy_nano512_compatibility_v1().ok_or(PhenotypeCompile)?;
        PhenotypeCompilerInputs::try_new_with_nano512_founder_overlay(
            self.frozen_abi.coordinate_genome().clone(),
            &BrainCapacityClass::n512(),
            self.frozen_abi.coordinate_development_state().clone(),
            self.sensor_profile(),
            descriptor.clone(),
            self.overlay_seed,
        )
    }
}

impl N512FrozenAbiRecipe {
    fn validate_against(&self, capacity: &BrainCapacityClass, compiled: &BrainPhenotype) -> ContractResult<()> {
        let compiled_foundation_abi = compiled.foundation_abi();
        let descriptor = compiled_foundation_abi.legacy_nano512_compatibility_v1().ok_or(PhenotypeCompile)?;
        bail_if!(
            self.schema_version != N512_PROJECTION_SCHEMA_VERSION
                || self.coordinate_genome.brain_class_id != capacity.id()
                || self.coordinate_development_state.genome_id != self.coordinate_genome.id
                || self.coordinate_development_state.maturation.raw() != 1.0
                || &self.foundation_abi != compiled_foundation_abi
                || self.layout_digest != descriptor.runtime_layout_digest()
                || self.address_map_digest != compiled.persistent_address_map().digest()
                || self.decoder_digest != compiled.candidate_decoder().canonical_digest()
                || self.route_abi_digest != compiled.route_abi_digest()
                || self.plasticity_abi_digest != compiled.plasticity_abi_digest(),
            PhenotypeCompile
        );
        descriptor.validate_contract()
    }
}

fn canonical_builtin_foundation(
    sensor_profile: SensorProfile,
    supplied: &FoundationWeightAsset,
) -> ContractResult<FoundationWeightAsset> {
    let builtin = FoundationWeightAsset::builtin_nano512_v1(sensor_profile)?;
    if supplied.digest() != builtin.digest() || supplied.encode_canonical()? != builtin.encode_canonical()? {
        return Err(PhenotypeCompile);
    }
    Ok(builtin)
}

fn canonical_frozen_abi(sensor_profile: SensorProfile) -> ContractResult<N512FrozenAbiRecipe> {
    let capacity = BrainCapacityClass::n512();
    let foundation = FoundationWeightAsset::builtin_nano512_v1(sensor_profile)?;
    let coordinate_genome = BrainGenome::scaffold(N512_COORDINATE_RECIPE_SEED, capacity.id());
    let coordinate_development_state =
        DevelopmentState::new(coordinate_genome.id, Tick::ZERO, crate::NormalizedScalar::new(1.0)?);
    let admission = PhenotypeCompiler::compile_from_legacy_nano512_compatibility_asset(
        &coordinate_genome,
        &capacity,
        &coordinate_development_state,
        sensor_profile,
        &foundation,
    )?;
    let (compiled, _) = admission.into_parts();
    Ok(N512FrozenAbiRecipe::from_compiled(coordinate_genome, coordinate_development_state, &compiled))
}

struct ProjectionMaterial {
    source_inputs_digest: [u64; 4],
    runtime_development_digest: [u64; 4],
    genetic_provenance_digest: [u64; 4],
    overlay_seed: u64,
}

#[expect(
    clippy::too_many_arguments,
    reason = "projection inputs preserve separate source, inheritance, and admission identities"
)]
fn projection_material(
    source_brain_genome: &BrainGenome,
    source_genome_id: GenomeId,
    lineage_id: LineageId,
    foundation: FoundationGeneticIdentity,
    genetic_provenance: &GeneticLineageProvenance,
    runtime_development_state: &DevelopmentState,
    capacity: &BrainCapacityClass,
    sensor_profile: SensorProfile,
    foundation_abi: &FoundationAbiSelection,
) -> ContractResult<ProjectionMaterial> {
    let source_inputs = PhenotypeCompilerInputs::try_new_with_foundation_selection(
        source_brain_genome.clone(),
        capacity,
        runtime_development_state.clone(),
        sensor_profile,
        foundation_abi.clone(),
    )?;
    let runtime_development_digest = digest_development(runtime_development_state)?;
    let mutations = &genetic_provenance.mutations;
    let genetic_provenance_digest = digest_provenance(genetic_provenance, mutations.iter())?;
    // Keep the v1 overlay seed identical for the same conception. Scent
    // substitutions were always applied, but absent from this seed's inputs.
    // The projection receipt still binds the full birth journal.
    let overlay_provenance_digest = if mutations.iter().any(MutationRecord::is_kin_scent) {
        digest_provenance(genetic_provenance, mutations.iter().filter(|m| !m.is_kin_scent()))?
    } else {
        genetic_provenance_digest
    };
    let mut digest = CanonicalDigestBuilder::new(OVERLAY_DOMAIN);
    digest.write_u16(N512_PROJECTION_SCHEMA_VERSION);
    digest.write_u64s(&source_inputs.canonical_digest());
    digest.write_u64s(&[source_genome_id.0, lineage_id.0, foundation.foundation_id]);
    digest.write_u16(foundation.version);
    digest.write_u64(foundation.compatibility_family_id);
    digest.write_u16(foundation.brain_class_id.raw());
    digest.write_u64s(&overlay_provenance_digest);
    digest.write_u64s(&runtime_development_digest);
    digest.write_u16(sensor_profile.raw());
    digest.write_u64s(&foundation_abi.selector_digest());
    digest.write_bytes(foundation_abi.foundation_payload_digest().ok_or(PhenotypeCompile)?.bytes());
    let pd = digest.finish256();
    let overlay_seed = (pd[0] ^ pd[1].rotate_left(17) ^ pd[2].rotate_right(11) ^ pd[3]).max(1);
    Ok(ProjectionMaterial {
        source_inputs_digest: source_inputs.canonical_digest(),
        runtime_development_digest,
        genetic_provenance_digest,
        overlay_seed,
    })
}

fn validate_source(phenotype: &CreaturePhenotype, capacity: &BrainCapacityClass) -> ContractResult<()> {
    let expected = expected_foundation();
    phenotype.brain_genome.validate_contract()?;
    phenotype.foundation.validate_contract()?;
    crate::reject_if(
        phenotype.source_genome_id.0 == 0
            || phenotype.lineage_id.0 == 0
            || phenotype.source_genome_id != phenotype.brain_genome.id
            || phenotype.brain_genome.brain_class_id != capacity.id()
            || phenotype.brain_genome.lineage_id != Some(phenotype.lineage_id)
            || phenotype.foundation != expected,
        PhenotypeCompile,
    )
}

fn expected_foundation() -> FoundationGeneticIdentity {
    FoundationGeneticIdentity {
        foundation_id: FoundationId::N512_V1.raw(),
        version: FoundationVersion::V1.raw() as u16,
        compatibility_family_id: FoundationCompatibilityFamilyId::N512_FOUNDATION.raw(),
        brain_class_id: BrainCapacityClass::N512_ID,
    }
}

#[cfg(test)]
#[test]
fn kin_scent_records_change_the_receipt_without_reseeding_the_nano512_brain() {
    use crate::{ContinuousLocus, CreatureGenome, KinScentLoci, KIN_SCENT_CHANNELS};

    let parent = |seed| {
        let mut genome = CreatureGenome::early_mammal_founder(seed, expected_foundation()).unwrap();
        genome.kin_scent = Some(KinScentLoci::homozygous([0.5; KIN_SCENT_CHANNELS]).unwrap());
        genome.reproduction.mutation_rate = ContinuousLocus::mean(1.0, 1.0).unwrap();
        genome
    };
    let child = CreatureGenome::reproduce(&parent(701), &parent(702), 703).unwrap();
    let mut old = child.clone();
    old.provenance.mutations.retain(|record| !record.is_kin_scent());
    let profile = SensorProfile::GroundedObjectSlotsV1;
    let foundation = FoundationWeightAsset::builtin_nano512_v1(profile).unwrap();
    let project = |genome: &CreatureGenome| {
        N512FounderFoundationProjection::compile(&genome.express().unwrap(), profile, &foundation).unwrap()
    };
    let before = project(&old);
    let after = project(&child);
    assert_eq!(before.overlay_seed(), after.overlay_seed());
    assert_eq!(before.compiled_phenotype(), after.compiled_phenotype());
    assert_ne!(before.receipt().genetic_provenance_digest(), after.receipt().genetic_provenance_digest());
    assert_eq!(after.genetic_provenance(), &child.provenance);
}

fn digest_development(state: &DevelopmentState) -> ContractResult<[u64; 4]> {
    let mut d = CanonicalDigestBuilder::new(RUNTIME_DEVELOPMENT_DOMAIN);
    super::inputs::encode_development(&mut d, state)?;
    Ok(d.finish256())
}

fn write_locus_index(d: &mut CanonicalDigestBuilder, locus_index: u16) {
    if locus_index < 255 {
        d.write_u8(locus_index as u8);
    } else {
        d.write_u8(255);
        d.write_u16(locus_index);
    }
}

fn digest_provenance<'a>(
    provenance: &GeneticLineageProvenance,
    mutations: impl Iterator<Item = &'a MutationRecord> + Clone,
) -> ContractResult<[u64; 4]> {
    let mut d = CanonicalDigestBuilder::new(PROVENANCE_DOMAIN);
    d.write_u64(provenance.conception_seed);
    d.write_bool(provenance.ordinary_birth);
    d.write_seq(&provenance.recombination, |d, r| {
        d.write_u8s(&[chromosome_kind_raw(r.chromosome), r.maternal_segments, r.paternal_segments]);
    });
    d.write_sequence_len(mutations.clone().count());
    for mutation in mutations {
        match *mutation {
            MutationRecord::Continuous { chromosome, locus_index, allele, before, after, lower, upper } => {
                d.write_u8s(&[1, chromosome_kind_raw(chromosome)]);
                write_locus_index(&mut d, locus_index);
                d.write_u8(allele_side_raw(allele));
                d.write_f32s(&[before, after, lower, upper])?;
            }
            MutationRecord::Discrete { chromosome, locus_index, allele, before, after } => {
                d.write_u8s(&[2, chromosome_kind_raw(chromosome)]);
                write_locus_index(&mut d, locus_index);
                d.write_u8(allele_side_raw(allele));
                d.write_u16s(&[before, after]);
            }
            MutationRecord::GeneticWeight { index, before, after } => {
                d.write_u8(3);
                d.write_u16(index);
                d.write_f32s(&[before, after])?;
            }
        }
    }
    Ok(d.finish256())
}

fn chromosome_kind_raw(value: ChromosomeKind) -> u8 {
    match value {
        ChromosomeKind::Body => 1,
        ChromosomeKind::Brain => 2,
        ChromosomeKind::Chemistry => 3,
        ChromosomeKind::Development => 4,
        ChromosomeKind::Reproduction => 5,
        ChromosomeKind::Predisposition => 6,
        ChromosomeKind::KinScent => 7,
    }
}

fn allele_side_raw(value: AlleleSide) -> u8 {
    match value {
        AlleleSide::Maternal => 1,
        AlleleSide::Paternal => 2,
    }
}
