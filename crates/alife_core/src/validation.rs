//! Shared validation traits, helpers, and boilerplate macros.

use crate::{require_current_version, validate_finite, ScaffoldContractError, SchemaKind};

pub trait Validate {
    fn validate_contract(&self) -> Result<(), ScaffoldContractError>;
}

pub fn ensure_current_version(kind: SchemaKind, actual: u16) -> Result<(), ScaffoldContractError> {
    require_current_version(kind, actual)
}

#[inline]
pub fn validate_finite_all(values: &[f32]) -> Result<(), ScaffoldContractError> {
    for &value in values {
        validate_finite(value)?;
    }
    Ok(())
}

#[inline]
pub fn validate_range_f32(
    value: f32,
    min: f32,
    max: f32,
    err: ScaffoldContractError,
) -> Result<f32, ScaffoldContractError> {
    validate_finite(value)?;
    if (min..=max).contains(&value) {
        Ok(value)
    } else {
        Err(err)
    }
}

#[macro_export]
#[doc(hidden)]
macro_rules! ensure {
    ($cond:expr, $err:expr $(,)?) => {
        if !($cond) {
            return Err($err);
        }
    };
}

#[macro_export]
#[doc(hidden)]
macro_rules! define_nonzero_u64_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
        pub struct $name(pub u64);
        impl $name {
            pub const INVALID: Self = Self(0);
            pub const fn new(raw: u64) -> Option<Self> { if raw == 0 { None } else { Some(Self(raw)) } }
            pub const fn raw(self) -> u64 { self.0 }
            pub const fn is_valid(self) -> bool { self.0 != 0 }
            pub fn validate(self) -> Result<Self, $crate::ScaffoldContractError> {
                if self.is_valid() { Ok(self) } else { Err($crate::ScaffoldContractError::InvalidId) }
            }
        }
    };
}
