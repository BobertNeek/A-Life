//! A separate, disposable recruitment experiment. The source and the ordinary
//! migrated phenotype remain the two authorities for addresses and input lanes.

use super::{BTreeMap, BTreeSet, Framework, SelectivePlasticityPlan, SourceProtection, INVALID};
use crate::{
    phenotype::RecurrentExpression, BrainPhenotype, CompiledSynapseKind, DriveSnapshot, LobeKind,
    PhenotypeCompilerInputs, PhenotypeGrowthMigration, ProjectionType, ScaffoldContractError, SensorEncoderAssignment,
    SensorEncoderPlan, SensorEncoderSourceGroup, DRIVE_EXTENSION_SLOTS,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReserveInput {
    /// Native chemical thresholds and excitability can drive a cell even
    /// without an encoder assignment. Measure that effect separately.
    GainOnlyControl,
    /// Index in DriveSnapshot::to_array(). This drive must already reach
    /// the same lower target through a different interoceptive afferent.
    Interoceptive { postsynaptic_lane: u16 },
}

impl SelectivePlasticityPlan {
    /// Recruit only upper peers of existing interoception -> reserve rows.
    /// Copy the presynaptic cell's own drive and a distinct, converging drive
    /// to the two upper endpoints. No input magnitude or gain is caller-set.
    pub fn compile_grounded_reserve(
        source: &BrainPhenotype,
        inputs: &PhenotypeCompilerInputs,
        growth: &PhenotypeGrowthMigration,
        target_framework: Option<&str>,
        recruit: &[u32],
        input: ReserveInput,
    ) -> Result<Self, ScaffoldContractError> {
        let mut plan =
            Self::compile(source, inputs, growth, SourceProtection::AllInherited, target_framework, recruit)?;
        // Ordinary protection covers incoming rows. A protected source must
        // not acquire a new encoder or update gain either.
        let mask = target_framework.map(|json| Framework::read(json, &growth.phenotype)).transpose()?;
        let protected = mask.iter().flat_map(Framework::neurons).collect::<BTreeSet<_>>();
        let mut drives = BTreeMap::new();
        for &a in source.sensor_encoder().assignments() {
            if a.source_group() != SensorEncoderSourceGroup::Homeostasis
                || usize::from(a.source_index()) >= DriveSnapshot::CHANNEL_COUNT - DRIVE_EXTENSION_SLOTS
            {
                continue;
            }
            if drives.insert(a.target_neuron(), a).is_some() {
                return Err(INVALID);
            }
        }
        let expression = RecurrentExpression::for_brain(source);
        let mut post_inputs = BTreeMap::new();
        if let ReserveInput::Interoceptive { postsynaptic_lane } = input {
            for (id, row) in source.synapses().iter().enumerate() {
                let Some(&a) = drives.get(&row.source()) else { continue };
                if a.source_index() == postsynaptic_lane
                    && row.kind() == CompiledSynapseKind::Recurrent
                    && !expression.withdrawn(id)
                    && row.genetic_weight() != 0.0
                {
                    post_inputs.insert((row.route_index(), row.target()), a);
                }
            }
        }

        let mut gains = BTreeMap::new();
        let mut routes = BTreeMap::new();
        for (&old, &new) in recruit.iter().zip(&plan.recruited) {
            let template = &source.synapses()[old as usize];
            let route = &source.projections()[template.route_index() as usize];
            let upper = &plan.phenotype.synapses()[new as usize];
            if route.source_lobe() != LobeKind::InteroceptiveMotivational
                || route.target_lobe() != LobeKind::FlexibleReserve
                || route.projection_type() != ProjectionType::Homeostatic
                || template.genetic_weight() == 0.0
                || expression.withdrawn(old as usize)
                || protected.contains(&upper.source())
                || protected.contains(&upper.target())
            {
                return Err(INVALID);
            }
            let pre = *drives.get(&template.source()).ok_or(INVALID)?;
            for (lower, higher) in [(template.source(), upper.source()), (template.target(), upper.target())] {
                gains.insert(higher, source.neuron_dynamics()[lower as usize].leak());
            }
            if let ReserveInput::Interoceptive { .. } = input {
                let post = *post_inputs.get(&(template.route_index(), template.target())).ok_or(INVALID)?;
                if pre.source_index() == post.source_index() {
                    return Err(INVALID);
                }
                routes.insert(upper.source(), pre);
                routes.insert(upper.target(), post);
            }
        }

        // Only silent, receptor-free recurrent rows may cross the circuit
        // boundary. No decoder coordinate may touch it, even at zero weight.
        for row in plan.phenotype.synapses() {
            let from = gains.contains_key(&row.source());
            let to = gains.contains_key(&row.target());
            if ((from || to) && row.kind() != CompiledSynapseKind::Recurrent)
                || (from != to && (row.genetic_weight() != 0.0 || row.alpha() != 0.0 || row.receptor_index() != 0))
            {
                return Err(INVALID);
            }
        }
        let mut assignments = growth.phenotype.sensor_encoder().assignments().to_vec();
        // The existing GPU fixed slot reserves two assignment records per
        // neuron in total. Recruitment cannot enlarge that binding.
        if assignments.len() + routes.len() > 2 * plan.phenotype.neuron_count() as usize {
            return Err(INVALID);
        }
        for (neuron, a) in routes {
            let (min, max) = a.clamp_range();
            if a.bias() != 0.0 || a.scale() == 0.0 || min > 0.0 || max <= 0.0 {
                return Err(INVALID);
            }
            assignments.push(SensorEncoderAssignment::new(
                a.source_group(),
                a.source_index(),
                neuron,
                a.scale(),
                a.bias(),
                min,
                max,
            ));
        }
        assignments.sort_by_key(|a| (a.target_neuron(), a.source_group().raw(), a.source_index()));
        let encoder = SensorEncoderPlan::try_new(source.sensor_profile(), assignments)?;
        plan.phenotype = plan.phenotype.with_research_reserve_inputs(encoder, gains)?;
        Ok(plan)
    }
}
