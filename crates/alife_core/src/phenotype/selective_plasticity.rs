//! Compile the opt-in N4096 experiment from a verified growth receipt. All
//! indices here are canonical phenotype coordinates, never device offsets.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use super::{BrainPhenotype, CompiledSynapseKind, DecoderHeadKind, PhenotypeCompilerInputs, PhenotypeGrowthMigration};
use crate::ScaffoldContractError;

mod grounded;
pub use grounded::ReserveInput;

const INVALID: ScaffoldContractError = ScaffoldContractError::PhenotypeCompile;

/// Without an audited source mask the conservative experiment protects the
/// complete inherited foundation. A framework can instead name a subset.
#[derive(Clone, Copy, Debug)]
pub enum SourceProtection<'a> {
    AllInherited,
    FrameworkV1(&'a str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlasticityStratum {
    Protected,
    Inherited,
    Reserve,
}

/// A disposable research phenotype and its exact learning permissions.
/// Neither the ordinary growth result nor any serialized checkpoint is edited.
#[derive(Debug)]
pub struct SelectivePlasticityPlan {
    phenotype: BrainPhenotype,
    strata: Vec<PlasticityStratum>,
    recruited: Vec<u32>,
    source_genome: crate::GenomeId,
    target_genome: crate::GenomeId,
    parameters: crate::PlasticityGenomeParameters,
}

impl SelectivePlasticityPlan {
    /// `recruit` names active N2048 recurrent synapses whose *upper peers*
    /// should inherit the same receptor and alpha. There is no implicit
    /// recruitment. Target framework entries can only add protection.
    pub fn compile(
        source: &BrainPhenotype,
        inputs: &PhenotypeCompilerInputs,
        growth: &PhenotypeGrowthMigration,
        protection: SourceProtection<'_>,
        target_framework: Option<&str>,
        recruit: &[u32],
    ) -> Result<Self, ScaffoldContractError> {
        // Receipts (including both lookup tables) are deserializable and
        // public. Authenticate the complete recipe before indexing through one.
        if &PhenotypeGrowthMigration::compile_n2048_to_n4096(source, inputs)? != growth {
            return Err(INVALID);
        }
        let target = &growth.phenotype;
        let receipt = &growth.receipt;
        let mut strata = vec![PlasticityStratum::Reserve; target.synapses().len()];
        for &mapped in &receipt.source_to_target_synapses {
            strata[mapped as usize] = match protection {
                SourceProtection::AllInherited => PlasticityStratum::Protected,
                SourceProtection::FrameworkV1(_) => PlasticityStratum::Inherited,
            };
        }

        let mut protected = BTreeSet::new();
        if let SourceProtection::FrameworkV1(json) = protection {
            let mask = Framework::read(json, source)?;
            // Match the strict trainer (no approach steering exception).
            for neuron in (1728..1744).chain(1840..1888).chain(mask.neurons()) {
                protected.insert(receipt.source_to_target_neurons[neuron as usize]);
            }
            for edit in mask.protected_decoder_edits {
                strata[receipt.source_to_target_synapses[edit.index as usize] as usize] = PlasticityStratum::Protected;
            }
        }
        if let Some(json) = target_framework {
            let mask = Framework::read(json, target)?;
            protected.extend(mask.neurons());
            for edit in mask.protected_decoder_edits {
                strata[edit.index as usize] = PlasticityStratum::Protected;
            }
        }
        for (row, stratum) in target.synapses().iter().zip(&mut strata) {
            if protected.contains(&row.target())
                || matches!(row.kind(), CompiledSynapseKind::Decoder(c)
                    if c.head() == DecoderHeadKind::SpeechPayload || protected.contains(&row.source()))
            {
                *stratum = PlasticityStratum::Protected;
            }
        }

        let peers = reserve_peers(source, growth, &strata, recruit)?;
        let recruited = peers.iter().map(|&(_, reserve)| reserve as u32).collect();
        let phenotype =
            if peers.is_empty() { target.clone() } else { target.clone().recruit_research_peers(&peers)? };
        // Do not silently run a completely frozen brain when the chosen
        // framework covers all the live receptors and the reserve is dormant.
        if !phenotype.synapses().iter().zip(&strata).any(|(s, stratum)| {
            *stratum != PlasticityStratum::Protected
                && s.alpha() > 0.0
                && phenotype.plasticity_receptors()[s.receptor_index() as usize].learning_rate() > 0.0
        }) {
            return Err(INVALID);
        }
        Ok(Self {
            phenotype,
            strata,
            recruited,
            source_genome: inputs.genome().id,
            target_genome: growth.compiler_inputs.genome().id,
            parameters: *inputs.genome().plasticity_parameters(),
        })
    }

    pub fn phenotype(&self) -> &BrainPhenotype {
        &self.phenotype
    }

    pub fn strata(&self) -> &[PlasticityStratum] {
        &self.strata
    }

    /// Canonical target indices in the same order as the source requests.
    pub fn recruited(&self) -> &[u32] {
        &self.recruited
    }

    /// The transported receptors still use the original individual's ceilings.
    pub fn parameters_for(
        &self,
        genome: crate::GenomeId,
    ) -> Result<&crate::PlasticityGenomeParameters, ScaffoldContractError> {
        if genome != self.source_genome && genome != self.target_genome {
            return Err(INVALID);
        }
        Ok(&self.parameters)
    }
}

fn reserve_peers(
    source: &BrainPhenotype,
    growth: &PhenotypeGrowthMigration,
    strata: &[PlasticityStratum],
    recruit: &[u32],
) -> Result<Vec<(usize, usize)>, ScaffoldContractError> {
    if recruit.is_empty() {
        return Ok(Vec::new());
    }
    let target = &growth.phenotype;
    let addresses = target.persistent_address_map().synapses();
    let mut by_index = vec![None; addresses.len()];
    for row in addresses {
        by_index[row.packed_index() as usize] = Some(row.address());
    }
    let mut selected = BTreeSet::new();
    let mut peers = Vec::new();
    for &index in recruit {
        let inherited = *growth.receipt.source_to_target_synapses.get(index as usize).ok_or(INVALID)? as usize;
        let template = &target.synapses()[inherited];
        if template.kind() != CompiledSynapseKind::Recurrent
            || template.alpha() <= 0.0
            || target.plasticity_receptors()[template.receptor_index() as usize].learning_rate() <= 0.0
        {
            return Err(INVALID);
        }
        // Preserve projection and duplicate ordinal. Each endpoint moves by
        // the length of its own old lobe, even on cross-lobe projections.
        let mut address = by_index[inherited].ok_or(INVALID)?;
        for endpoint in [&mut address.source, &mut address.target] {
            endpoint.ordinal += source.lobe_layout().region(endpoint.lobe).ok_or(INVALID)?.len;
        }
        let position = addresses.binary_search_by_key(&address, |row| row.address()).map_err(|_| INVALID)?;
        let reserve = addresses[position].packed_index() as usize;
        let row = &target.synapses()[reserve];
        if strata[reserve] != PlasticityStratum::Reserve
            || !selected.insert(reserve)
            || row.receptor_index() != 0
            || row.alpha() != 0.0
            || row.genetic_weight() != 0.0
        {
            return Err(INVALID);
        }
        peers.push((inherited, reserve));
    }
    Ok(peers)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Framework {
    schema: String,
    #[serde(default, deserialize_with = "read_groups")]
    protected_neurons: BTreeMap<String, Vec<u32>>,
    #[serde(default)]
    protected_decoder_edits: Vec<Edit>,
}

#[derive(Deserialize)]
struct Edit {
    index: u32,
}

// The normal map deserializer silently replaces a previous group of the
// same name, which could unlock certified neurons.
fn read_groups<'de, D: serde::Deserializer<'de>>(d: D) -> Result<BTreeMap<String, Vec<u32>>, D::Error> {
    struct Groups;
    impl<'de> serde::de::Visitor<'de> for Groups {
        type Value = BTreeMap<String, Vec<u32>>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("named groups of protected neurons")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut groups = BTreeMap::new();
            while let Some((name, ids)) = map.next_entry()? {
                if groups.insert(name, ids).is_some() {
                    return Err(serde::de::Error::custom("duplicate protection group"));
                }
            }
            Ok(groups)
        }
    }
    d.deserialize_map(Groups)
}

impl Framework {
    fn read(json: &str, brain: &BrainPhenotype) -> Result<Self, ScaffoldContractError> {
        let value: Self = serde_json::from_str(json).map_err(|_| INVALID)?;
        if value.schema != "qualia.framework_mask.v1"
            || (value.neurons().next().is_none() && value.protected_decoder_edits.is_empty())
            || value.neurons().any(|id| id >= brain.neuron_count())
            || value.protected_decoder_edits.iter().any(|e| e.index as usize >= brain.synapses().len())
        {
            return Err(INVALID);
        }
        Ok(value)
    }

    fn neurons(&self) -> impl Iterator<Item = u32> + '_ {
        self.protected_neurons.values().flatten().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BrainCapacityClass, PhenotypeCompiler};
    use PlasticityStratum::{Inherited, Protected, Reserve};

    fn fixture() -> (PhenotypeCompilerInputs, BrainPhenotype, PhenotypeGrowthMigration) {
        let inputs: PhenotypeCompilerInputs = serde_json::from_slice(include_bytes!(
            "../../../../assets/founders/standard-n2048-r86/compiler-inputs.json"
        ))
        .unwrap();
        let source = PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048()).unwrap();
        let growth = PhenotypeGrowthMigration::compile_n2048_to_n4096(&source, &inputs).unwrap();
        (inputs, source, growth)
    }

    #[test]
    fn grounded_reserve_preserves_anchors_and_only_opens_verified_body_routes() {
        use crate::SensorEncoderSourceGroup::Homeostasis;
        let (inputs, source, growth) = fixture();
        let base = &growth.phenotype;
        // R86 hunger and fatigue converge on the same cell as brain ATP.
        let templates = [6656, 6704];
        for (id, neuron, lane) in [(6656_usize, 256, 0), (6704, 259, 1), (6768, 263, 6)] {
            let row = &source.synapses()[id];
            assert_eq!((row.source(), row.target()), (neuron, 1968));
            assert!(source.sensor_encoder().assignments().iter().any(|a| {
                a.target_neuron() == neuron && a.source_group() == Homeostasis && a.source_index() == lane
            }));
        }
        let grounded = ReserveInput::Interoceptive { postsynaptic_lane: 6 };
        let compile = |rows: &[u32], mode, mask: Option<&str>| {
            SelectivePlasticityPlan::compile_grounded_reserve(&source, &inputs, &growth, mask, rows, mode)
        };
        let dormant = SelectivePlasticityPlan::compile(
            &source,
            &inputs,
            &growth,
            SourceProtection::AllInherited,
            None,
            &templates,
        )
        .unwrap();
        let gain = compile(&templates, ReserveInput::GainOnlyControl, None).unwrap();
        let plan = compile(&templates, grounded, None).unwrap();
        let brain = plan.phenotype();
        assert_eq!(dormant.phenotype().neuron_dynamics(), base.neuron_dynamics());
        assert_eq!(gain.phenotype().neuron_dynamics(), brain.neuron_dynamics());
        assert_eq!(gain.phenotype().sensor_encoder(), base.sensor_encoder());
        assert_ne!(dormant.phenotype().phenotype_hash(), gain.phenotype().phenotype_hash());
        assert_ne!(gain.phenotype().phenotype_hash(), brain.phenotype_hash());
        for control in [&dormant, &gain] {
            assert_eq!(control.recruited(), plan.recruited());
            assert!(control.strata() == plan.strata());
            assert!(control.phenotype().synapses() == brain.synapses());
        }
        assert_eq!(brain.persistent_address_map(), base.persistent_address_map());
        assert_eq!(brain.replay_capture_plan(), base.replay_capture_plan());
        assert_eq!(brain.plasticity_receptors(), base.plasticity_receptors());
        assert_eq!(brain.candidate_decoder(), base.candidate_decoder());
        for &id in &growth.receipt.source_to_target_synapses {
            assert_eq!(plan.strata()[id as usize], Protected);
            assert_eq!(brain.synapses()[id as usize], base.synapses()[id as usize]);
        }
        assert!(brain
            .synapses()
            .iter()
            .zip(base.synapses())
            .all(|(a, b)| a.genetic_weight().to_bits() == b.genetic_weight().to_bits()));
        let peers = plan.recruited().iter().map(|&id| &brain.synapses()[id as usize]).collect::<Vec<_>>();
        assert_eq!(peers[0].target(), peers[1].target());
        let cells = [(peers[0].source(), 256, 0), (peers[1].source(), 259, 1), (peers[0].target(), 1968, 6)];
        let assignments = brain.sensor_encoder().assignments();
        let original = base.sensor_encoder().assignments();
        assert_eq!(assignments.len(), original.len() + cells.len());
        assert!(original.iter().all(|a| assignments.contains(a)));
        for (id, dynamics) in brain.neuron_dynamics().iter().enumerate() {
            if let Some(&(_, homolog, lane)) = cells.iter().find(|&&(n, _, _)| n == id as u32) {
                assert!(!growth.receipt.source_to_target_neurons.contains(&(id as u32)));
                assert_eq!(base.neuron_dynamics()[id].leak(), 0.0);
                assert_eq!(dynamics.leak(), source.neuron_dynamics()[homolog].leak());
                assert!(dynamics.leak() > 0.0 && dynamics.leak() <= 1.0);
                assert_eq!(dynamics.bias(), 0.0);
                let a = assignments.iter().find(|a| a.target_neuron() == id as u32).unwrap();
                assert_eq!((a.source_group(), a.source_index()), (Homeostasis, lane));
                let sensor =
                    original.iter().find(|s| s.source_group() == Homeostasis && s.source_index() == lane).unwrap();
                assert_eq!(
                    (a.scale(), a.bias(), a.clamp_range()),
                    (sensor.scale(), sensor.bias(), sensor.clamp_range())
                );
            } else {
                assert_eq!(dynamics, &base.neuron_dynamics()[id]);
            }
        }
        let mask = serde_json::json!({
            "schema":"qualia.framework_mask.v1", "protected_neurons":{"afferent":[peers[0].source()]}
        })
        .to_string();
        assert!(compile(&templates, grounded, Some(&mask)).is_err());
        assert!(compile(&[0], grounded, None).is_err()); // different projection
        assert!(compile(&[6656, 6656], grounded, None).is_err());
        for postsynaptic_lane in [0, 1, 10, u16::MAX] {
            assert!(compile(&templates, ReserveInput::Interoceptive { postsynaptic_lane }, None).is_err());
        }
    }

    #[test]
    fn maps_individual_lobes_decoder_endpoints_and_explicit_edits() {
        let (inputs, source, growth) = fixture();
        let receipt = &growth.receipt;
        let mapped = |i: u32| receipt.source_to_target_neurons[i as usize];
        let mut inherited = vec![false; 4096];
        for region in &source.lobe_layout().regions {
            let expanded = growth.phenotype.lobe_layout().region(region.kind).unwrap();
            assert_eq!(expanded.len, 2 * region.len);
            for ordinal in 0..region.len {
                let id = mapped(region.start + ordinal);
                assert_eq!(id, expanded.start + ordinal);
                inherited[id as usize] = true;
            }
        }
        assert_eq!(inherited.iter().filter(|&&yes| yes).count(), 2048);
        assert!(mapped(1728) > 2048 && !inherited[256]);
        let memory = source
            .synapses()
            .iter()
            .position(|s| {
                matches!(
                    s.kind(), CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::MemoryContext
                )
            })
            .unwrap();
        let mask = serde_json::json!({
            "schema": "qualia.framework_mask.v1",
            "protected_neurons": {"motor_protected":[1784,1791], "relays":[288,303]},
            "protected_decoder_edits": [{"index": 12, "lock":"freeze"}, {"index":memory}]
        })
        .to_string();
        let target_only = growth
            .phenotype
            .synapses()
            .iter()
            .position(|s| !inherited[s.source() as usize] && !inherited[s.target() as usize])
            .unwrap();
        let extra = serde_json::json!({
            "schema":"qualia.framework_mask.v1", "protected_decoder_edits":[{"index":target_only}]
        })
        .to_string();
        let plan = SelectivePlasticityPlan::compile(
            &source,
            &inputs,
            &growth,
            SourceProtection::FrameworkV1(&mask),
            Some(&extra),
            &[],
        )
        .unwrap();
        assert_eq!(plan.phenotype(), &growth.phenotype);
        let protected = |n: u32| matches!(n, 1728..=1743 | 1840..=1887 | 1784 | 1791 | 288 | 303);
        for (i, old) in source.synapses().iter().enumerate() {
            let locked = i == 12
                || i == memory
                || protected(old.target())
                || matches!(old.kind(), CompiledSynapseKind::Decoder(c)
                    if c.head() == DecoderHeadKind::SpeechPayload || protected(old.source()));
            let new = receipt.source_to_target_synapses[i] as usize;
            assert_eq!(plan.strata()[new], if locked { Protected } else { Inherited });
        }
        assert_eq!(plan.strata()[target_only], Protected);
        let old_ids = receipt.source_to_target_synapses.iter().copied().collect::<BTreeSet<_>>();
        let locked_neurons = (0u32..2048).filter(|&n| protected(n)).map(mapped).collect::<BTreeSet<_>>();
        for (id, row) in growth.phenotype.synapses().iter().enumerate() {
            if !old_ids.contains(&(id as u32)) {
                let locked = id == target_only
                    || locked_neurons.contains(&row.target())
                    || matches!(row.kind(), CompiledSynapseKind::Decoder(c)
                        if c.head() == DecoderHeadKind::SpeechPayload || locked_neurons.contains(&row.source()));
                assert_eq!(plan.strata()[id], if locked { Protected } else { Reserve });
            }
        }
        // A new memory decoder can still point back at an inherited target.
        assert!(growth.phenotype.synapses().iter().zip(plan.strata()).any(|(s, &stratum)| {
            matches!(s.kind(), CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::MemoryContext)
                && !inherited[s.source() as usize]
                && inherited[s.target() as usize]
                && stratum == Reserve
        }));
    }

    #[test]
    fn audit_every_recruitable_r86_peer_across_the_doubled_lobes() {
        let (inputs, source, growth) = fixture();
        let mut recruit = Vec::new();
        for (i, row) in source.synapses().iter().enumerate() {
            let route = &source.projections()[row.route_index() as usize];
            if row.kind() == CompiledSynapseKind::Recurrent
                && route.projection_type() != crate::ProjectionType::LateralInhibition
                && row.alpha() > 0.0
                && source.plasticity_receptors()[row.receptor_index() as usize].learning_rate() > 0.0
            {
                recruit.push(i as u32);
            }
        }
        let plan =
            SelectivePlasticityPlan::compile(&source, &inputs, &growth, SourceProtection::AllInherited, None, &recruit)
                .unwrap();
        assert_eq!(plan.strata().iter().filter(|&&s| s == Protected).count(), 32_768);
        assert_eq!(plan.strata().iter().filter(|&&s| s == Reserve).count(), 32_768);
        let peers = plan.recruited().iter().copied().collect::<BTreeSet<_>>();
        assert_eq!(peers.len(), recruit.len());
        for (&old, &new) in recruit.iter().zip(plan.recruited()) {
            let lower = &source.synapses()[old as usize];
            let upper = &plan.phenotype().synapses()[new as usize];
            for (a, b) in [(lower.source(), upper.source()), (lower.target(), upper.target())] {
                let region = source.lobe_layout().lobe_by_neuron_index(a).unwrap();
                assert_eq!(b, growth.receipt.source_to_target_neurons[a as usize] + region.len);
            }
            assert_eq!(lower.alpha(), upper.alpha());
            assert_eq!(lower.receptor_index(), upper.receptor_index());
            assert_eq!(lower.route_index(), upper.route_index());
            assert_eq!(upper.genetic_weight(), 0.0);
            assert_eq!(plan.strata()[new as usize], Reserve);
        }
        for (i, (before, after)) in growth.phenotype.synapses().iter().zip(plan.phenotype().synapses()).enumerate() {
            if !peers.contains(&(i as u32)) {
                assert_eq!(before, after);
            }
            if plan.strata()[i] == Reserve {
                assert_eq!((before.receptor_index(), before.alpha()), (0, 0.0));
            }
        }
        for region in &source.lobe_layout().regions {
            let inbound = source.synapses().iter().filter(|s| region.contains_neuron(s.target()));
            let fixed = inbound.clone().filter(|s| s.receptor_index() == 0).count();
            let available =
                recruit.iter().filter(|&&i| region.contains_neuron(source.synapses()[i as usize].target())).count();
            eprintln!(
                "{:?} neurons={} inherited_inbound={} fixed={} recurrent_peers={available}",
                region.kind,
                region.len,
                inbound.count(),
                fixed
            );
        }
        eprintln!("R86 explicitly recruitable recurrent peers={} of 32768 dormant reserve rows", recruit.len());
    }

    #[test]
    fn malformed_masks_and_untrusted_growth_cannot_enable_learning() {
        let (inputs, source, mut growth) = fixture();
        for json in [
            r#"{}"#,
            r#"{"schema":"qualia.framework_mask.v1"}"#,
            r#"{"schema":"qualia.framework_mask.v2","protected_neurons":{"x":[1]}}"#,
            r#"{"schema":"qualia.framework_mask.v1","protected_neurons":{"x":[2,2048]}}"#,
            r#"{"schema":"qualia.framework_mask.v1","protected_neurons":{"x":[3,"4"]}}"#,
            r#"{"schema":"qualia.framework_mask.v1","protected_neurons":{"x":[3],"x":[4]}}"#,
            r#"{"schema":"qualia.framework_mask.v1","protected_decoder_edits":[{"index":32768}]}"#,
            r#"{"schema":"qualia.framework_mask.v1","protected_decoder_edits":[{"index":4294967296}]}"#,
        ] {
            assert!(Framework::read(json, &source).is_err(), "{json}");
        }
        let compile = |g: &PhenotypeGrowthMigration, recruit: &[u32]| {
            SelectivePlasticityPlan::compile(&source, &inputs, g, SourceProtection::AllInherited, None, recruit)
        };
        assert!(compile(&growth, &[]).is_err());
        let active = source
            .synapses()
            .iter()
            .position(|s| s.kind() == CompiledSynapseKind::Recurrent && s.receptor_index() > 0 && s.alpha() > 0.0)
            .unwrap() as u32;
        let plan = compile(&growth, &[active]).unwrap();
        let new = plan.recruited()[0] as usize;
        assert_eq!(plan.strata()[new], Reserve);
        assert_eq!(plan.phenotype().synapses()[new].alpha(), source.synapses()[active as usize].alpha());
        assert_eq!(
            plan.phenotype().synapses()[new].receptor_index(),
            source.synapses()[active as usize].receptor_index()
        );
        assert_eq!(growth.phenotype.synapses()[new].alpha(), 0.0);
        assert_ne!(plan.phenotype().phenotype_hash(), growth.phenotype.phenotype_hash());
        assert_eq!(plan.phenotype().persistent_address_map(), growth.phenotype.persistent_address_map());
        assert_eq!(plan.phenotype().replay_capture_plan(), growth.phenotype.replay_capture_plan());
        // The actual R86 source has no disabled receptor rows. Compile a
        // separate negative control with one genuinely disabled projection.
        assert!(source.synapses().iter().all(|s| s.receptor_index() != 0));
        let route = &source.projections()[source.synapses()[active as usize].route_index() as usize];
        let mut genome = inputs.genome().clone();
        // R86 already has a mask for this projection. Duplicating it would
        // exercise malformed input rejection before testing recruitment.
        let mask = genome
            .plasticity_mask
            .projection_masks
            .iter_mut()
            .find(|row| row.projection == crate::ProjectionKey::new(route.source_lobe(), route.target_lobe()))
            .expect("R86 has an explicit mask for the selected projection");
        assert!(mask.plasticity_enabled);
        mask.plasticity_enabled = false;
        mask.learning_rate_scale = crate::NormalizedScalar::ZERO;
        let capacity = BrainCapacityClass::n2048();
        let fixed_inputs = PhenotypeCompilerInputs::try_new_with_n2048_candidate(
            genome,
            &capacity,
            inputs.development().clone(),
            inputs.sensor_profile(),
            inputs.n2048_candidate_asset().unwrap().clone(),
        )
        .unwrap();
        let fixed = PhenotypeCompiler::compile_validated(&fixed_inputs, &capacity).unwrap();
        assert_eq!(fixed.synapses()[active as usize].receptor_index(), 0);
        assert_eq!(fixed.synapses()[active as usize].alpha(), 0.0);
        let fixed_growth = PhenotypeGrowthMigration::compile_n2048_to_n4096(&fixed, &fixed_inputs).unwrap();
        assert!(SelectivePlasticityPlan::compile(
            &fixed,
            &fixed_inputs,
            &fixed_growth,
            SourceProtection::AllInherited,
            None,
            &[active],
        )
        .is_err());
        assert!(compile(&growth, &[active, active]).is_err());
        assert!(compile(&growth, &[u32::MAX]).is_err());
        let mask = serde_json::json!({
            "schema":"qualia.framework_mask.v1", "protected_decoder_edits":[{"index":new}]
        })
        .to_string();
        assert!(SelectivePlasticityPlan::compile(
            &source,
            &inputs,
            &growth,
            SourceProtection::AllInherited,
            Some(&mask),
            &[active],
        )
        .is_err());
        growth.receipt.source_to_target_synapses.swap(0, 1);
        assert!(compile(&growth, &[active]).is_err());
        growth.receipt.source_to_target_synapses.swap(0, 1);
        growth.receipt.source_to_target_neurons[1784] = 1784;
        assert!(compile(&growth, &[active]).is_err());
    }
}
