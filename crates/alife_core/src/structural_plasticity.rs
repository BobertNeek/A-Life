//! Bounded core-side structural plasticity used by the neural runtime.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

pub const MAX_CANDIDATES_PER_REGION: usize = 8;
pub const MAX_REGIONS_PER_STATE: usize = 16;
pub const MAX_EVIDENCE_PER_PHASE: usize = 256;
pub const MAX_ACCEPTED_PER_PHASE: usize = 4;
pub const MAX_STRUCTURAL_EDGES: usize = 64;

const RECEIPT_FNV_OFFSET: u64 = 14_695_981_039_346_656_037;
const RECEIPT_FNV_PRIME: u64 = 1_099_511_628_211;
const MAX_WEIGHT_SCORE: u32 = 1_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralPlasticityConfig {
    pub max_candidates_per_region: u16,
    pub max_regions: u16,
    pub max_accepted_per_phase: u16,
    pub max_structural_edges: u16,
    pub min_candidate_score: u32,
    pub prune_score_below: u32,
}

impl Default for StructuralPlasticityConfig {
    fn default() -> Self {
        Self {
            max_candidates_per_region: MAX_CANDIDATES_PER_REGION as u16,
            max_regions: MAX_REGIONS_PER_STATE as u16,
            max_accepted_per_phase: MAX_ACCEPTED_PER_PHASE as u16,
            max_structural_edges: MAX_STRUCTURAL_EDGES as u16,
            min_candidate_score: 2,
            prune_score_below: 1,
        }
    }
}

impl StructuralPlasticityConfig {
    fn validate(self) -> Result<(), StructuralPlasticityError> {
        crate::reject_if(
            self.max_candidates_per_region == 0
                || usize::from(self.max_candidates_per_region) > MAX_CANDIDATES_PER_REGION
                || self.max_regions == 0
                || usize::from(self.max_regions) > MAX_REGIONS_PER_STATE
                || self.max_accepted_per_phase == 0
                || usize::from(self.max_accepted_per_phase) > MAX_ACCEPTED_PER_PHASE
                || self.max_structural_edges == 0
                || usize::from(self.max_structural_edges) > MAX_STRUCTURAL_EDGES,
            StructuralPlasticityError::InvalidConfig,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoactivationEvidence {
    pub region: u16,
    pub source: u32,
    pub target: u32,
    pub coactivation: u32,
    pub eligibility: u32,
    pub concept_gap_support: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralDiscoveryReceipt {
    pub evidence_items: u16,
    pub candidate_comparisons: u32,
    pub candidates_kept: u16,
    pub deterministic_digest: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralWorkReceipt {
    pub candidate_comparisons: u32,
    pub candidates_kept: u16,
    pub accepted_edges: u16,
    pub pruned_edges: u16,
    pub active_edges: u16,
    pub deterministic_digest: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StructuralPlasticityError {
    InvalidConfig,
    EvidenceBudgetExceeded,
    RegionBudgetExceeded,
    NodeOutOfRange,
    InvalidInputLength,
    NonFiniteValue,
    ConnectionNotFound,
    DuplicateConnection,
    StructuralBudgetExhausted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct StructuralCandidate {
    region: u16,
    source: u32,
    target: u32,
    coactivation: u32,
    eligibility: u32,
    concept_gap_support: u32,
    age: u32,
    score: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct SparseConnection {
    source: u32,
    target: u32,
    weight: f32,
    score: u32,
    age: u32,
}

validated_record! { strict
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct StructuralPlasticityState {
        neuron_count: u32,
        config: StructuralPlasticityConfig,
        candidates: BTreeMap<u16, Vec<StructuralCandidate>>,
        connections: BTreeMap<u32, Vec<SparseConnection>>,
        last_candidate_comparisons: u32,
    } => validate_contract
}

impl std::fmt::Display for StructuralPlasticityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl StructuralPlasticityState {
    /// Accepted edges and their pruning scores belong to the learned graph.
    /// Unaccepted proposals carry the previous life's eligibility traces.
    pub fn for_promoted_founder(&self) -> Self {
        Self { candidates: BTreeMap::new(), last_candidate_comparisons: 0, ..self.clone() }
    }
    pub fn new(neuron_count: u32, config: StructuralPlasticityConfig) -> Result<Self, StructuralPlasticityError> {
        bail_if!(neuron_count == 0, StructuralPlasticityError::NodeOutOfRange);
        config.validate()?;
        Ok(Self {
            neuron_count,
            config,
            candidates: BTreeMap::new(),
            connections: BTreeMap::new(),
            last_candidate_comparisons: 0,
        })
    }
    pub fn validate_contract(&self) -> Result<(), StructuralPlasticityError> {
        bail_if!(self.neuron_count == 0, StructuralPlasticityError::NodeOutOfRange);
        self.config.validate()?;
        bail_if!(
            self.candidates.len() > usize::from(self.config.max_regions)
                || self.connection_count() > usize::from(self.config.max_structural_edges)
                || self.last_candidate_comparisons > (MAX_EVIDENCE_PER_PHASE * MAX_CANDIDATES_PER_REGION) as u32,
            StructuralPlasticityError::StructuralBudgetExhausted
        );
        for (&region, candidates) in &self.candidates {
            bail_if!(
                candidates.is_empty() || candidates.len() > usize::from(self.config.max_candidates_per_region),
                StructuralPlasticityError::StructuralBudgetExhausted
            );
            let mut identities = BTreeSet::new();
            for c in candidates {
                bail_if!(
                    c.region != region
                        || c.source >= self.neuron_count
                        || c.target >= self.neuron_count
                        || c.source == c.target
                        || (c.coactivation == 0 && c.eligibility == 0)
                        || c.score != candidate_score(*c)
                        || c.score < self.config.min_candidate_score
                        || !identities.insert((c.source, c.target)),
                    StructuralPlasticityError::NodeOutOfRange
                );
            }
            bail_if!(
                candidates.windows(2).any(|p| candidate_order(&p[0], &p[1]) == Ordering::Greater),
                StructuralPlasticityError::InvalidConfig
            );
        }
        for (&target, edges) in &self.connections {
            bail_if!(target >= self.neuron_count || edges.is_empty(), StructuralPlasticityError::NodeOutOfRange);
            for e in edges {
                bail_if!(
                    e.target != target
                        || e.source >= self.neuron_count
                        || e.source == e.target
                        || !e.weight.is_finite()
                        || e.weight.to_bits() != score_to_weight(e.score).to_bits(),
                    StructuralPlasticityError::NodeOutOfRange
                );
            }
            bail_if!(
                edges.windows(2).any(|p| p[0].source >= p[1].source),
                StructuralPlasticityError::DuplicateConnection
            );
        }
        Ok(())
    }
    pub fn discover_candidates(
        &mut self,
        evidence: &[CoactivationEvidence],
    ) -> Result<StructuralDiscoveryReceipt, StructuralPlasticityError> {
        bail_if!(evidence.len() > MAX_EVIDENCE_PER_PHASE, StructuralPlasticityError::EvidenceBudgetExceeded);
        let incoming_regions: BTreeSet<u16> = evidence.iter().map(|i| i.region).collect();
        let new_regions = incoming_regions.iter().filter(|r| !self.candidates.contains_key(r)).count();
        bail_if!(
            self.candidates.len() + new_regions > usize::from(self.config.max_regions),
            StructuralPlasticityError::RegionBudgetExceeded
        );
        bail_if!(
            evidence.iter().any(|i| i.source >= self.neuron_count || i.target >= self.neuron_count),
            StructuralPlasticityError::NodeOutOfRange
        );
        let mut ordered = evidence.to_vec();
        ordered.sort_unstable_by_key(|i| {
            (i.region, i.source, i.target, i.coactivation, i.eligibility, i.concept_gap_support)
        });
        let mut comparisons = 0_u32;
        for item in ordered {
            if item.source == item.target || (item.coactivation == 0 && item.eligibility == 0) {
                continue;
            }
            let score = item.coactivation.saturating_add(item.eligibility).saturating_add(item.concept_gap_support);
            if score < self.config.min_candidate_score {
                continue;
            }
            let candidates = self.candidates.entry(item.region).or_default();
            comparisons = comparisons.saturating_add(candidates.len() as u32);
            if let Some(c) = candidates.iter_mut().find(|c| c.source == item.source && c.target == item.target) {
                c.coactivation = c.coactivation.saturating_add(item.coactivation);
                c.eligibility = c.eligibility.saturating_add(item.eligibility);
                c.concept_gap_support = c.concept_gap_support.saturating_add(item.concept_gap_support);
                c.age = c.age.saturating_add(1);
                c.score = candidate_score(*c);
            } else {
                candidates.push(StructuralCandidate {
                    region: item.region,
                    source: item.source,
                    target: item.target,
                    coactivation: item.coactivation,
                    eligibility: item.eligibility,
                    concept_gap_support: item.concept_gap_support,
                    age: 0,
                    score,
                });
            }
            candidates.sort_unstable_by(candidate_order);
            candidates.truncate(usize::from(self.config.max_candidates_per_region));
        }
        self.last_candidate_comparisons = comparisons;
        Ok(StructuralDiscoveryReceipt {
            evidence_items: evidence.len() as u16,
            candidate_comparisons: comparisons,
            candidates_kept: self.candidate_count() as u16,
            deterministic_digest: self.deterministic_digest(),
        })
    }
    pub fn apply_structural_phase(&mut self) -> Result<StructuralWorkReceipt, StructuralPlasticityError> {
        self.apply_structural_phase_with_admissions().map(|(work, _)| work)
    }

    /// Return the winning candidates in admission order, including any retained
    /// across phases. Their region identifies the route for the live sparse plan.
    pub fn apply_structural_phase_with_admissions(
        &mut self,
    ) -> Result<(StructuralWorkReceipt, Vec<CoactivationEvidence>), StructuralPlasticityError> {
        let mut candidates: Vec<StructuralCandidate> = self.candidates.values().flatten().copied().collect();
        candidates.sort_unstable_by(candidate_order);
        let candidate_comparisons = self.last_candidate_comparisons;
        let mut accepted = Vec::new();
        for c in candidates {
            if accepted.len() >= usize::from(self.config.max_accepted_per_phase)
                || self.connection_count() >= usize::from(self.config.max_structural_edges)
            {
                break;
            }
            if self.has_connection(c.source, c.target) {
                self.remove_candidate(c);
                continue;
            }
            let weight = score_to_weight(c.score);
            if weight <= 0.0 {
                continue;
            }
            self.insert_connection(SparseConnection {
                source: c.source,
                target: c.target,
                weight,
                score: c.score,
                age: c.age,
            })?;
            self.remove_candidate(c);
            accepted.push(CoactivationEvidence {
                region: c.region,
                source: c.source,
                target: c.target,
                coactivation: c.coactivation,
                eligibility: c.eligibility,
                concept_gap_support: c.concept_gap_support,
            });
        }
        let pruned = self.prune_weak_connections_internal();
        self.last_candidate_comparisons = 0;
        let receipt = StructuralWorkReceipt {
            candidate_comparisons,
            candidates_kept: self.candidate_count() as u16,
            accepted_edges: accepted.len() as u16,
            pruned_edges: pruned as u16,
            active_edges: self.connection_count() as u16,
            deterministic_digest: self.deterministic_digest(),
        };
        Ok((receipt, accepted))
    }
    pub fn record_edge_support(
        &mut self,
        source: u32,
        target: u32,
        support: u32,
    ) -> Result<(), StructuralPlasticityError> {
        bail_if!(source >= self.neuron_count || target >= self.neuron_count, StructuralPlasticityError::NodeOutOfRange);
        let edge = self
            .connections
            .get_mut(&target)
            .and_then(|edges| edges.iter_mut().find(|e| e.source == source))
            .ok_or(StructuralPlasticityError::ConnectionNotFound)?;
        edge.score = support;
        edge.weight = score_to_weight(support);
        Ok(())
    }
    pub fn compute(&self, input: &[f32]) -> Result<Vec<f32>, StructuralPlasticityError> {
        bail_if!(input.len() != self.neuron_count as usize, StructuralPlasticityError::InvalidInputLength);
        bail_if!(input.iter().any(|v| !v.is_finite()), StructuralPlasticityError::NonFiniteValue);
        let mut output = vec![0.0; input.len()];
        for (&target, edges) in &self.connections {
            let acc: f32 = edges.iter().map(|e| input[e.source as usize] * e.weight).sum();
            bail_if!(!acc.is_finite(), StructuralPlasticityError::NonFiniteValue);
            output[target as usize] = acc;
        }
        Ok(output)
    }

    pub fn connections(&self) -> impl Iterator<Item = (u32, u32, f32)> + '_ {
        self.connections.values().flatten().map(|e| (e.source, e.target, e.weight))
    }
    copy_getters! { config: StructuralPlasticityConfig }
    pub fn candidate_count(&self) -> usize {
        self.candidates.values().map(Vec::len).sum()
    }
    pub fn connection_count(&self) -> usize {
        self.connections.values().map(Vec::len).sum()
    }
    fn has_connection(&self, source: u32, target: u32) -> bool {
        self.connections.get(&target).is_some_and(|edges| edges.iter().any(|e| e.source == source))
    }
    fn insert_connection(&mut self, connection: SparseConnection) -> Result<(), StructuralPlasticityError> {
        let edges = self.connections.entry(connection.target).or_default();
        bail_if!(edges.iter().any(|e| e.source == connection.source), StructuralPlasticityError::DuplicateConnection);
        edges.push(connection);
        edges.sort_unstable_by_key(|e| e.source);
        Ok(())
    }
    fn remove_candidate(&mut self, removed: StructuralCandidate) {
        if let Some(candidates) = self.candidates.get_mut(&removed.region) {
            candidates.retain(|c| c.source != removed.source || c.target != removed.target);
            if candidates.is_empty() {
                self.candidates.remove(&removed.region);
            }
        }
    }
    fn prune_weak_connections_internal(&mut self) -> usize {
        let threshold = self.config.prune_score_below;
        let mut pruned = 0_usize;
        self.connections.retain(|_, edges| {
            let before = edges.len();
            edges.retain(|e| e.score >= threshold);
            pruned += before - edges.len();
            !edges.is_empty()
        });
        pruned
    }
    fn deterministic_digest(&self) -> u64 {
        let mut d = mix_digest(RECEIPT_FNV_OFFSET, self.neuron_count as u64);
        for (&region, candidates) in &self.candidates {
            d = mix_digest(d, u64::from(region));
            for c in candidates {
                for v in [c.source as u64, c.target as u64, u64::from(c.score), u64::from(c.age)] {
                    d = mix_digest(d, v);
                }
            }
        }
        for (&target, edges) in &self.connections {
            d = mix_digest(d, target as u64);
            for e in edges {
                for v in [e.source as u64, u64::from(e.score), u64::from(e.age)] {
                    d = mix_digest(d, v);
                }
            }
        }
        d
    }
}

fn candidate_score(c: StructuralCandidate) -> u32 {
    c.coactivation.saturating_add(c.eligibility).saturating_add(c.concept_gap_support)
}
fn candidate_order(l: &StructuralCandidate, r: &StructuralCandidate) -> Ordering {
    r.score.cmp(&l.score).then_with(|| (l.region, l.source, l.target).cmp(&(r.region, r.source, r.target)))
}
fn score_to_weight(score: u32) -> f32 {
    score.min(MAX_WEIGHT_SCORE) as f32 / MAX_WEIGHT_SCORE as f32
}
fn mix_digest(mut digest: u64, value: u64) -> u64 {
    for byte in value.to_le_bytes() {
        digest = (digest ^ u64::from(byte)).wrapping_mul(RECEIPT_FNV_PRIME);
    }
    digest
}
