//! Phenotype-owned layouts and uploads for GPU closed-loop storage.

mod abi;
mod bucket;
mod perception;
mod upload;

pub use abi::*;
#[cfg(feature = "hot-weight-workbench")]
pub(crate) use bucket::pack_dendritic_and_vnext_plan_words;
pub use bucket::*;
pub(crate) use bucket::{
    validate_active_range, GpuFixedClassArenaBuffers, GpuFixedClassArenaPlan, GpuFixedSlotRanges, ReusableReadbackPool,
};
pub use perception::*;
pub use upload::*;

/// Categorized validation failure for closed-loop upload and class-bucket planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuClosedLoopError {
    StaleOrForeignHandle,
    LayoutMismatch,
    CapacityExceeded,
    ArithmeticOverflow,
    MalformedUpload,
    NonFinitePayload,
    InvalidOffsetDomain,
    SubmissionFailed,
}

impl std::fmt::Display for GpuClosedLoopError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GPU closed-loop contract failure: {self:?}")
    }
}

impl std::error::Error for GpuClosedLoopError {}
