//! Deterministic validation of legacy architecture transitions.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ScaffoldContractError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArchitectureMigrationKind {
    FounderRegionLayout,
    NeuromodulatoryFrame,
    TypedOrganPhysiology,
    OrganismStateGraph,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ArchitectureMigrationError {
    #[error("unsupported {kind:?} migration from schema {from} to {to}")]
    UnsupportedTransition { kind: ArchitectureMigrationKind, from: u16, to: u16 },
    #[error("legacy state is missing authoritative v3 subsystem data: {field}")]
    MissingAuthoritativeState { field: &'static str },
    #[error("legacy derived scalar does not match its causal components")]
    DerivedScalarMismatch,
    #[error("legacy learned/runtime neural topology requires an explicit index-preserving remap asset")]
    LearnedTopologyRemapRequired,
    #[error(transparent)]
    Contract(#[from] ScaffoldContractError),
}

/// Whole-organism v2 saves did not contain the new authoritative graph fields.
/// Callers must provide those fields through a format-specific decoder; this
/// check refuses to invent them.
pub fn require_complete_v3_organism_state(
    source_schema_version: u16,
    target_schema_version: u16,
    has_genetic_biochemical_graph: bool,
    has_embodiment_state: bool,
    has_subsystem_state_graph: bool,
) -> Result<(), ArchitectureMigrationError> {
    if source_schema_version != 2 || target_schema_version != 3 {
        return Err(ArchitectureMigrationError::UnsupportedTransition {
            kind: ArchitectureMigrationKind::OrganismStateGraph,
            from: source_schema_version,
            to: target_schema_version,
        });
    }
    for (present, field) in [
        (has_genetic_biochemical_graph, "genetic_biochemical_graph"),
        (has_embodiment_state, "embodiment_state"),
        (has_subsystem_state_graph, "organism_subsystem_state_graph"),
    ] {
        if !present {
            return Err(ArchitectureMigrationError::MissingAuthoritativeState { field });
        }
    }
    Ok(())
}
