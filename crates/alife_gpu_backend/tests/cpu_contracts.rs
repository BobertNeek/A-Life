//! Consolidated CPU-only contract tests for `alife_gpu_backend`.

mod support;

#[path = "cpu_contracts/abi_wgsl.rs"]
mod abi_wgsl;
#[path = "cpu_contracts/activity_memory_api.rs"]
mod activity_memory_api;
#[path = "cpu_contracts/buffers_perception.rs"]
mod buffers_perception;

#[path = "cpu_contracts/expression.rs"]
mod expression;
