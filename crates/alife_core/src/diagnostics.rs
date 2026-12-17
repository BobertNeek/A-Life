//! Compact validation diagnostics for logs and tests.

use serde::{Deserialize, Serialize};

use crate::{ScaffoldContractError, SchemaKind};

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

impl From<&ScaffoldContractError> for ContractDiagnostic {
    fn from(error: &ScaffoldContractError) -> Self {
        let code = error.diagnostic_code();
        let (schema, expected, actual) = match *error {
            ScaffoldContractError::IncompatibleAbi { kind, expected, actual } => (kind, expected, actual),
            ScaffoldContractError::PackedLogSchemaMismatch { expected, actual } => {
                (SchemaKind::PackedLog, expected, actual)
            }
            _ => return Self::new(code),
        };
        Self { code, schema: Some(schema), expected: Some(expected), actual: Some(actual) }
    }
}

impl From<ScaffoldContractError> for ContractDiagnostic {
    fn from(error: ScaffoldContractError) -> Self {
        Self::from(&error)
    }
}
