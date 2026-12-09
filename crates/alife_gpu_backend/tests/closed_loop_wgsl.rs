//! WGSL sensory encoding, recurrent dynamics and layout checks.

#[cfg(feature = "gpu-tests")]
#[path = "closed_loop_wgsl/hardware.rs"]
mod hardware;
#[cfg(feature = "gpu-tests")]
mod support;

use std::collections::BTreeMap;

use alife_core::SchemaVersions;
use alife_gpu_backend::{
    validate_dispatch_dimensions, GpuBufferAccess, GpuClassBucketBuffers, GpuClosedLoopError,
    GpuClosedLoopPipelines, CLOSED_LOOP_ABI_WGSL, CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL,
    CLOSED_LOOP_DECODE_WGSL, CLOSED_LOOP_ELIGIBILITY_WGSL, CLOSED_LOOP_ENCODE_WGSL,
    CLOSED_LOOP_MEMORY_CONTEXT_WGSL, CLOSED_LOOP_PLASTICITY_WGSL, CLOSED_LOOP_RECURRENT_WGSL,
    GPU_ACTIVE_DISPATCH_ROW_WORDS,
};
use naga::{AddressSpace, Expression, ShaderStage, StorageAccess};

fn validated_module(source: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    validator.validate(&module).unwrap();
    module
}

fn assert_shader_constant(source: &str, name: &str, expected: u32) {
    let module = validated_module(source);
    let (_, value) = module
        .constants
        .iter()
        .find(|(_, c)| c.name.as_deref() == Some(name))
        .expect("required ABI constant");
    assert!(
        matches!(module.global_expressions[value.init], Expression::Literal(naga::Literal::U32(actual)) if actual == expected)
    );
}

#[test]
fn closed_loop_wgsl_parses_validates_and_exposes_only_the_required_entries() {
    for (source, entry, workgroup) in [
        (
            CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL,
            "clear_diagnostics",
            [1, 1, 1],
        ),
        (CLOSED_LOOP_ENCODE_WGSL, "encode_perception", [64, 1, 1]),
        (
            CLOSED_LOOP_RECURRENT_WGSL,
            "recurrent_microstep",
            [64, 1, 1],
        ),
    ] {
        let module = validated_module(source);
        let expected_entry_count = if entry == "recurrent_microstep" {
            let clear = module
                .entry_points
                .iter()
                .find(|point| point.name == "clear_v11_work")
                .expect("recurrent shader must clear v1.1 work counters before microsteps");
            assert_eq!(clear.stage, ShaderStage::Compute);
            assert_eq!(clear.workgroup_size, [1, 1, 1]);
            let kv = module
                .entry_points
                .iter()
                .find(|point| point.name == "update_kv_scratchpad")
                .expect("recurrent shader must expose update_kv_scratchpad");
            assert_eq!(kv.stage, ShaderStage::Compute);
            assert_eq!(kv.workgroup_size, [64, 1, 1]);
            3
        } else {
            1
        };
        assert_eq!(
            module.entry_points.len(),
            expected_entry_count,
            "unexpected entries for {entry}"
        );
        let point = module
            .entry_points
            .iter()
            .find(|point| point.name == entry)
            .expect("required compute entry");
        assert_eq!(point.stage, ShaderStage::Compute);
        assert_eq!(point.workgroup_size, workgroup);
    }
}

#[test]
fn recurrent_shader_has_four_host_specialized_microstep_variants() {
    let module = validated_module(CLOSED_LOOP_RECURRENT_WGSL);
    let overrides = module
        .overrides
        .iter()
        .filter_map(|(_, value)| value.name.as_deref())
        .collect::<Vec<_>>();
    assert!(overrides.contains(&"microstep_index"));
    for count in 2..=8 {
        assert!(GpuClosedLoopPipelines::validate_microstep_count(count).is_ok());
    }
    assert!(GpuClosedLoopPipelines::validate_microstep_count(1).is_err());
    assert!(GpuClosedLoopPipelines::validate_microstep_count(9).is_err());
    let entry_names: Vec<_> = module
        .entry_points
        .iter()
        .map(|ep| ep.name.as_str())
        .collect();
    assert!(entry_names.contains(&"update_kv_scratchpad"));
    let decode_mod = validated_module(CLOSED_LOOP_DECODE_WGSL);
    assert!(decode_mod
        .entry_points
        .iter()
        .any(|ep| ep.name == "consequence_rollout_top2"));
}

#[test]
fn learning_state_schema_matches_the_wgsl_validation_contract() {
    assert_shader_constant(
        CLOSED_LOOP_ABI_WGSL,
        "GPU_LEARNING_SCHEMA_VERSION",
        u32::from(SchemaVersions::CURRENT.learning.raw()),
    );
}

#[test]
fn naga_reflection_matches_the_exact_seven_heap_bindings_and_access_modes() {
    let expected_manifest = GpuClassBucketBuffers::neural_binding_manifest();
    assert_eq!(expected_manifest.len(), 7);
    for source in [
        CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL,
        CLOSED_LOOP_DECODE_WGSL,
        CLOSED_LOOP_ELIGIBILITY_WGSL,
        CLOSED_LOOP_ENCODE_WGSL,
        CLOSED_LOOP_MEMORY_CONTEXT_WGSL,
        CLOSED_LOOP_PLASTICITY_WGSL,
        CLOSED_LOOP_RECURRENT_WGSL,
    ] {
        let module = validated_module(source);
        let mut reflected = BTreeMap::new();
        for (_, global) in module.global_variables.iter() {
            let Some(binding) = global.binding.as_ref() else {
                continue;
            };
            let AddressSpace::Storage { access } = global.space else {
                panic!("bound global must be storage: {:?}", global.name);
            };
            assert!(reflected
                .insert((binding.group, binding.binding), access)
                .is_none());
        }
        assert_eq!(reflected.len(), 7);
        for expected in expected_manifest {
            let reflected_access = reflected
                .get(&(expected.group, expected.binding))
                .expect("missing reflected neural binding");
            let expected_access = match expected.access {
                GpuBufferAccess::ReadOnly => StorageAccess::LOAD,
                GpuBufferAccess::ReadWrite => StorageAccess::LOAD | StorageAccess::STORE,
            };
            assert_eq!(*reflected_access, expected_access, "{:?}", expected.role);
            assert!(!expected.role.is_staging_or_readback());
            assert!(expected.neural_pipeline_bindable);
        }
        assert!(!reflected.values().any(|access| access.is_empty()));
    }
}

#[test]
fn dispatch_dimension_boundaries_are_checked_without_truncation() {
    assert_eq!(
        validate_dispatch_dimensions(512, 65_535, 65_535).unwrap(),
        [8, 65_535, 1]
    );
    assert_eq!(
        validate_dispatch_dimensions(512, 65_536, 65_535),
        Err(GpuClosedLoopError::CapacityExceeded)
    );
    assert_eq!(
        validate_dispatch_dimensions(u32::MAX, 1, 65_535),
        Err(GpuClosedLoopError::CapacityExceeded)
    );
    assert_eq!(GPU_ACTIVE_DISPATCH_ROW_WORDS, 332);
    for source in [
        CLOSED_LOOP_CLEAR_DIAGNOSTICS_WGSL,
        CLOSED_LOOP_DECODE_WGSL,
        CLOSED_LOOP_ELIGIBILITY_WGSL,
        CLOSED_LOOP_ENCODE_WGSL,
        CLOSED_LOOP_MEMORY_CONTEXT_WGSL,
        CLOSED_LOOP_RECURRENT_WGSL,
    ] {
        assert_shader_constant(
            source,
            "ACTIVE_DISPATCH_ROW_WORDS",
            GPU_ACTIVE_DISPATCH_ROW_WORDS as u32,
        );
    }
}
