//! Shared validation traits and ID boilerplate macro.

use crate::{require_current_version, SchemaKind};

pub trait Validate {
    fn validate_contract(&self) -> crate::ContractResult<()>;

    fn validated(self) -> crate::ContractResult<Self>
    where
        Self: Sized,
    {
        self.validate_contract()?;
        Ok(self)
    }
}

pub fn ensure_current_version(kind: SchemaKind, actual: u16) -> crate::ContractResult<()> {
    require_current_version(kind, actual)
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
            pub fn validate(self) -> Result<Self, $crate::ContractError> {
                if self.is_valid() { Ok(self) } else { Err($crate::ContractError::InvalidId) }
            }
        }
    };
}

/// Return the specified error when the final validation condition fails.
pub fn reject_if<E>(invalid: bool, error: E) -> Result<(), E> {
    if invalid {
        Err(error)
    } else {
        Ok(())
    }
}
