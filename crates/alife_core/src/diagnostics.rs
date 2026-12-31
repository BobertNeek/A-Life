//! Compact validation diagnostics for logs and tests.

use serde::{Deserialize, Serialize};

use crate::{ContractError, SchemaKind};

pub use crate::error::DiagnosticCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractDiagnostic {
    pub code: DiagnosticCode,
    pub schema: Option<SchemaKind>,
    pub expected: Option<u16>,
    pub actual: Option<u16>,
}

impl ContractDiagnostic {
    pub const fn new(code: DiagnosticCode) -> Self {
        Self { code, schema: None, expected: None, actual: None }
    }
}

impl From<&ContractError> for ContractDiagnostic {
    fn from(error: &ContractError) -> Self {
        let code = error.diagnostic_code();
        let (schema, expected, actual) = match *error {
            ContractError::IncompatibleAbi { kind, expected, actual } => (kind, expected, actual),
            ContractError::PackedLogSchemaMismatch { expected, actual } => (SchemaKind::PackedLog, expected, actual),
            _ => return Self::new(code),
        };
        Self { code, schema: Some(schema), expected: Some(expected), actual: Some(actual) }
    }
}

impl From<ContractError> for ContractDiagnostic {
    fn from(error: ContractError) -> Self {
        Self::from(&error)
    }
}
