//! Simulation units and bounded scalar wrappers.

use serde::{Deserialize, Serialize};

use crate::{math::validate_finite, ContractError};

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Tick(pub u64);

impl Tick {
    pub const ZERO: Self = Self(0);
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }
    pub const fn raw(self) -> u64 {
        self.0
    }
    pub fn validate_monotonic(previous: Self, current: Self) -> crate::ContractResult<Self> {
        bail_if!(current.0 < previous.0, ContractError::NonMonotonicTick);
        Ok(current)
    }
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DurationTicks(pub u32);

impl DurationTicks {
    pub const ZERO: Self = Self(0);
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }
    pub const fn raw(self) -> u32 {
        self.0
    }
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Seconds(pub f32);

impl Seconds {
    pub fn new(value: f32) -> crate::ContractResult<Self> {
        validate_finite(value)?;
        bail_if!(value < 0.0, ContractError::ScalarOutOfRange);
        Ok(Self(value))
    }
    pub const fn raw(self) -> f32 {
        self.0
    }
}

macro_rules! bounded_scalar {
    ($name:ident, $min:expr, $max:expr) => {
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
        pub struct $name(pub f32);
        impl $name {
            pub const ZERO: Self = Self(0.0);
            pub fn new(value: f32) -> Result<Self, ContractError> {
                validate_finite(value)?;
                bail_if!(!($min..=$max).contains(&value), ContractError::ScalarOutOfRange);
                Ok(Self(value))
            }
            pub const fn raw(self) -> f32 {
                self.0
            }
        }
    };
}

bounded_scalar!(NormalizedScalar, 0.0, 1.0);
bounded_scalar!(Confidence, 0.0, 1.0);
bounded_scalar!(Intensity, 0.0, 1.0);
bounded_scalar!(SignedValence, -1.0, 1.0);
